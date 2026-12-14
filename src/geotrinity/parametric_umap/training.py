# Local training orchestration for the vendored Parametric UMAP implementation.
# Source provenance and local adaptations are documented in UPSTREAM.md.
"""Training execution, independent of the public estimator and GeoTrinity adapter."""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.optim import Adam
from ..report.export import PrintLogger, TrainingProgress
from ..utils.schedulers import build_scheduler

from .edge_sampling import EdgeSampler, NegativeSamplingBuffers, negative_sampling_metadata
from .graph import GRAPH_CACHE, build_fuzzy_graph
from .model import compute_batch_loss


class FeatureStore:
    """Own detached float32 features and support device-local indexed gathers."""

    def __init__(self, values):
        self.values = torch.as_tensor(values, dtype=torch.float32).detach().contiguous()
        self._input_buffer = None

    def __len__(self):
        return len(self.values)

    def to(self, device):
        self.values = self.values.to(device)
        self._input_buffer = None
        return self

    def __getitem__(self, indices):
        return self.values[indices]

    @torch.no_grad()
    def gather(self, indices):
        """Reuse inputs only after the preceding batch has finished backward."""
        if self._input_buffer is None or len(self._input_buffer) < len(indices):
            self._input_buffer = self.values.new_empty((len(indices), self.values.shape[1]))
        values = self._input_buffer[:len(indices)]
        torch.index_select(self.values, 0, indices, out=values)
        return values


@dataclass(frozen=True)
class TrainingOptions:
    device: str | torch.device
    n_neighbors: int
    learning_rate: float
    n_epochs: int
    batch_size: int
    use_batchnorm: bool
    use_dropout: bool
    a: float
    b: float
    correlation_weight: float
    random_state: int | None
    verbose: bool
    negative_diagnostics: bool = False
    sampling_group_size: int = 8
    detailed_timing: bool = False
    cache_graph: bool = True
    graph_epochs: int | None = None
    knn_query_block_size: int = 1024
    knn_ref_block_size: int | None = None
    negative_sampling: str = 'conditional_unique'
    negative_sample_rate: int = 5
    logger: object | None = None


@dataclass(frozen=True)
class PositiveSamplingPlan:
    """A training-input snapshot and one reusable positive-edge pass."""
    features: torch.Tensor
    n_neighbors: int
    sampler: EdgeSampler
    metadata: dict


@dataclass
class TrainingResult:
    """Live diagnostics shared with epoch callbacks and the fitted estimator."""
    history: list = field(default_factory=list)
    training_budget: dict = field(default_factory=dict)
    stage_timings: dict = field(default_factory=lambda: dict(
        knn_seconds=0., scales_and_weights_seconds=0., sampling_setup_seconds=0.,
        sampling_seconds=0., training_loop_seconds=0., callback_seconds=0.))
    experiment_metadata: dict = field(default_factory=dict)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _positive_batch_sizes(count, batch_size, *, use_batchnorm):
    """Keep every edge, adjusting singleton tails only for BatchNorm."""
    if use_batchnorm and count < 2:
        raise ValueError('BatchNorm requires at least two positive edges per training epoch; '
                         'increase graph_epochs, reduce n_epochs or disable BatchNorm.')
    full, tail = divmod(count, batch_size)
    sizes = (batch_size,) * full + ((tail,) if tail else ())
    if use_batchnorm and tail == 1:
        if batch_size >= 3:
            sizes = sizes[:-2] + (batch_size - 1, 2)
        else:
            sizes = sizes[:-2] + (3,)
    return sizes


def _build_training_budget(sampler, *, batch_size, n_epochs, use_batchnorm=False,
                           negative_sample_rate=5):
    if min(sampler.samples_per_epoch) == 0:
        raise ValueError('UMAP edge budget is too small for a positive sample in every training epoch; '
                         'increase graph_epochs or reduce n_epochs.')
    steps = []
    for count in sampler.samples_per_epoch:
        sizes = _positive_batch_sizes(count, batch_size, use_batchnorm=use_batchnorm)
        steps.append(len(sizes))
    return dict(graph_edges=len(sampler.positive_edges),
        epochs=n_epochs, graph_epochs=sampler.graph_epochs,
        total_positive_samples=sampler.total_positive_samples,
        positive_samples_per_epoch_min=min(sampler.samples_per_epoch),
        positive_samples_per_epoch_max=max(sampler.samples_per_epoch), negative_sample_rate=negative_sample_rate,
        steps_per_epoch_min=min(steps), steps_per_epoch_max=max(steps), total_steps=sum(steps),
        positive_passes=1,
        positive_shuffle='within_round')


@torch.no_grad()
def _prepare_endpoint_indices(positive_batches, device):
    """Prepare source-then-destination indices before the optimizer loop."""
    return [torch.cat((edges[:, 0], edges[:, 1])).to(device)
            for edges in positive_batches]


def _encode_edge_endpoints(model, features, positive_edges, device, *, separate_forward,
                           prepared=None):
    indices = (prepared if prepared is not None
               else _prepare_endpoint_indices([positive_edges], device)[0])
    values = features.gather(indices)
    src_values, dst_values = values.chunk(2)
    if separate_forward:
        src_embeddings, dst_embeddings = model(src_values), model(dst_values)
    else:
        src_embeddings, dst_embeddings = model(values).chunk(2)
    return src_values, dst_values, src_embeddings, dst_embeddings


def train(model, X, options, result, *, fit_started, epoch_callback=None, positive_plan=None):
    """Train a network, updating diagnostics before each callback.

    The caller owns model initialization and RNG state protection. Negative
    buffers are reused only after the preceding round has finished backward.
    """
    def sync():
        if options.detailed_timing:
            synchronize(options.device)

    # Features and indexed gathers stay on the selected compute device.
    dataset = FeatureStore(X).to(options.device)
    sync()
    result.stage_timings['fit_prepare_seconds'] = perf_counter()-fit_started
    graph_started = perf_counter()
    graph_timings = result.stage_timings if options.detailed_timing else None
    block_options = dict(query_block_size=options.knn_query_block_size,
                         ref_block_size=options.knn_ref_block_size)
    result.experiment_metadata['knn_blocks'] = dict(query=options.knn_query_block_size,
        reference=options.knn_ref_block_size or options.knn_query_block_size)
    if positive_plan is not None:
        cache_hit = False
    elif options.cache_graph:
        P_sym, cache_hit = GRAPH_CACHE.get_or_build(X, options.n_neighbors, device=options.device,
                                                   builder=build_fuzzy_graph, timings=graph_timings, **block_options)
    else:
        P_sym = build_fuzzy_graph(X, k=options.n_neighbors, device=options.device, timings=graph_timings, **block_options)
        cache_hit = False
    if not options.detailed_timing:
        result.stage_timings['graph_seconds'] = perf_counter() - graph_started
    result.experiment_metadata['graph_cache_hit'] = cache_hit
    result.experiment_metadata['timing_mode'] = 'synchronized_stages' if options.detailed_timing else 'host_stages'
    started = perf_counter()
    if positive_plan is None:
        ed = EdgeSampler(P_sym, n_epochs=options.n_epochs, graph_epochs=options.graph_epochs,
                         random_state=options.random_state)
    else:
        ed = positive_plan.sampler.for_training()
    result.experiment_metadata['positive_plan'] = positive_plan.metadata if positive_plan is not None else None
    result.training_budget = _build_training_budget(ed, batch_size=options.batch_size,
        n_epochs=options.n_epochs, use_batchnorm=options.use_batchnorm,
        negative_sample_rate=options.negative_sample_rate)
    result.experiment_metadata['positive_passes'] = result.training_budget['positive_passes']
    result.experiment_metadata['positive_shuffle'] = result.training_budget['positive_shuffle']
    result.experiment_metadata['sampling_budget'] = dict(
        graph_epochs=ed.graph_epochs, n_epochs=options.n_epochs,
        graph_epochs_configured=options.graph_epochs)
    result.stage_timings['sampling_setup_seconds'] = perf_counter()-started
    dimensions = result.experiment_metadata['network_config']['output_dim']
    active_logger = PrintLogger() if options.logger is None else options.logger
    if options.verbose:
        active_logger.info(
            f'[Layout/Latent] umap ({dimensions}D) budget: samples={len(dataset)}, epochs={options.n_epochs}, '
            f'batch={options.batch_size}')
        active_logger.info(
            f'[Layout/Latent] umap ({dimensions}D) graph: edges={result.training_budget["graph_edges"]}, '
            f'positive_samples={result.training_budget["total_positive_samples"]}, '
            f'steps={result.training_budget["total_steps"]}')

    # Initialize optimizer
    compute_device = torch.device(options.device)
    parameters = list(model.parameters())
    optimizer = Adam(parameters, lr=options.learning_rate, weight_decay=0.,
                     fused=compute_device.type == 'cuda')
    scheduler = build_scheduler(optimizer, "warmup_cosine", total_epochs=options.n_epochs)
    # Explicit state dtypes also protect CPU Adam from a changed global default.
    for parameter in parameters:
        optimizer.state[parameter].update(
            step=torch.zeros((), dtype=torch.float32,
                             device=compute_device if compute_device.type == 'cuda' else 'cpu'),
            exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.zeros_like(parameter))
    grad_clip_norm = 1.0
    result.experiment_metadata['optimizer_config'] = dict(
        name='Adam', fused=compute_device.type == 'cuda', learning_rate=options.learning_rate,
        weight_decay=0., gradient_clip_value=grad_clip_norm)
    result.experiment_metadata['scheduler_config'] = dict(
        strategy='warmup_cosine', warmup_epochs=scheduler.warmup_epochs, min_lr=scheduler.min_lrs[0])
    result.experiment_metadata['finite_check'] = 'foreach_inf_norm_isfinite'
    result.experiment_metadata['nonfinite_update_handling'] = 'skip_update_raise_after_epoch'
    # Fused Adam consumes found_inf on the device, skipping parameters, moments
    # and step counters together. Keep the flag reusable and unscaled (0 or 1).
    found_inf = torch.zeros((), dtype=torch.float32, device=compute_device)
    fused_updates = bool(optimizer.defaults.get('fused'))
    if fused_updates:
        optimizer.found_inf = found_inf
    if options.verbose:
        active_logger.info(
            f'[Layout/Latent] umap ({dimensions}D) optimizer: {"fused " if fused_updates else ""}Adam, '
            f'weight_decay=0, LR=warmup({scheduler.warmup_epochs} epochs)+cosine, '
            f'peak={options.learning_rate:.1e}, min_lr={scheduler.min_lrs[0]:.1e}, '
            f'gradient_clip={grad_clip_norm:g}, '
            f'negative_sample_rate={options.negative_sample_rate}')

    # Training loop
    model.train()

    # Independent local generators avoid changing the caller's RNG state.
    # MPS uses CPU sampling because its Generator support differs.
    sample_device = compute_device if compute_device.type in ('cpu', 'cuda') else torch.device('cpu')
    positive_device = sample_device
    positive_generator = torch.Generator(device=positive_device)
    negative_generator = torch.Generator(device=sample_device)
    if options.random_state is None:
        positive_generator.seed()
        negative_generator.seed()
    else:
        positive_generator.manual_seed(int(options.random_state))
        negative_generator.manual_seed((int(options.random_state) + 1) % (2**64))
    negative_buffers = NegativeSamplingBuffers(compute_device, negative_generator,
        rate=options.negative_sample_rate,
        diagnostics=options.negative_diagnostics, group_size=options.sampling_group_size,
        negative_sampling=options.negative_sampling)
    result.experiment_metadata['negative_diagnostics'] = options.negative_diagnostics
    result.experiment_metadata['sampling_group_size'] = options.sampling_group_size
    result.history = []
    best_loss = float('inf')
    best_state = None

    if epoch_callback is not None:
        sync()
        callback_started = perf_counter()
        epoch_callback(result, 0)
        sync()
        result.stage_timings['callback_seconds'] += perf_counter()-callback_started

    pbar = TrainingProgress(total=options.n_epochs, desc=f'Parametric umap ({dimensions}D)', unit='epoch',
        disable=not options.verbose, dynamic_ncols=True)
    with pbar:
        for epoch in range(options.n_epochs):
            num_batches, num_positive = 0, 0
            epoch_lr = float(optimizer.param_groups[0]['lr'])
            skipped_updates = torch.zeros((), dtype=torch.float32, device=compute_device)

            sync()
            started = perf_counter()
            sampled_edges = ed.sample_positive_edges(
                generator=positive_generator, device=positive_device, epoch=epoch)
            sizes = _positive_batch_sizes(len(sampled_edges), options.batch_size,
                                          use_batchnorm=options.use_batchnorm)
            positive_batches = sampled_edges.split(sizes)
            separate_forward = options.use_batchnorm or options.use_dropout
            endpoint_batches = _prepare_endpoint_indices(
                positive_batches, compute_device)
            raw_statistics = torch.empty((len(positive_batches), 7), dtype=torch.float32, device=compute_device)
            batch_counts = torch.tensor([len(batch) for batch in positive_batches],
                                        device=compute_device, dtype=torch.float32)
            negative_batches = negative_buffers.prepare(positive_batches)
            sync()
            result.stage_timings['sampling_seconds'] += perf_counter()-started
            started = perf_counter()
            for positive_edges, negative_batch in zip(positive_batches, negative_batches):
                optimizer.zero_grad(set_to_none=True)
                src_values, dst_values, src_embeddings, dst_embeddings = _encode_edge_endpoints(
                    model, dataset, positive_edges, compute_device,
                    separate_forward=separate_forward, prepared=endpoint_batches[num_batches])
                loss = compute_batch_loss(src_values, dst_values, src_embeddings,
                    dst_embeddings, negative_batch, a=options.a, b=options.b,
                    correlation_weight=options.correlation_weight,
                    statistics_out=raw_statistics[num_batches])

                loss.backward()
                gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
                # Keep the CUDA decision on-device; only read it in the epoch summary.
                norms = torch._foreach_norm(gradients, float('inf'))
                finite_update = torch.isfinite(torch.stack((*norms, loss.detach()))).all()
                found_inf.copy_(~finite_update)
                skipped_updates.add_(found_inf)
                if gradients:
                    l2_norms = torch._foreach_norm(gradients, 2.0)
                    total_norm = torch.linalg.vector_norm(torch.stack(l2_norms))
                    clip_coef = (grad_clip_norm / (total_norm + 1e-6)).clamp_max(1.0)
                    torch._foreach_mul_(gradients, clip_coef)
                if fused_updates:
                    optimizer.step()
                elif finite_update:
                    # CPU Adam has no device-side found_inf support.
                    optimizer.step()

                num_positive += len(positive_edges)
                num_batches += 1

            # Weight and reduce statistics once per round, outside the step hot path.
            with torch.no_grad():
                sums = raw_statistics.sum(dim=0)
                contributions = (raw_statistics[:, :2] / raw_statistics[:, 2:3] *
                                 batch_counts[:, None]).sum(dim=0)
                summary = torch.stack(((raw_statistics[:, 4] * batch_counts).sum(),
                    sums[0], sums[1], sums[2] - num_positive, contributions[0], contributions[1],
                    (raw_statistics[:, 3] * batch_counts).sum(), sums[5], sums[6], skipped_updates))
            # One host transfer per round for all loss/count diagnostics.
            (total, positive_sum, negative_sum, valid_negatives, positive_part, negative_part,
             auxiliary_part, no_candidate_count, unique_negatives, skipped_count) = (
                summary.tolist())
            avg_loss = total / num_positive
            if skipped_count:
                raise FloatingPointError(
                    f'Non-finite parametric UMAP loss or gradients in epoch {epoch + 1}; '
                    f'{int(skipped_count)} optimizer updates skipped.')
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            scheduler.step(avg_loss)
            next_lr = float(optimizer.param_groups[0]['lr'])
            sync()
            result.stage_timings['training_loop_seconds'] += perf_counter()-started
            result.history.append(dict(epoch=float(epoch + 1), avg_latent_loss=avg_loss,
                                     avg_bce_loss=(positive_sum + negative_sum) / (num_positive + valid_negatives),
                                     avg_positive_loss=positive_sum / num_positive,
                                     avg_negative_loss=negative_sum / max(valid_negatives, 1),
                                     positive_loss_contribution=positive_part / num_positive,
                                     negative_loss_contribution=negative_part / num_positive,
                                     correlation_loss_contribution=auxiliary_part / num_positive,
                                     valid_negative_ratio=valid_negatives / (options.negative_sample_rate * num_positive),
                                     valid_negative_samples=int(valid_negatives),
                                     negative_proposals=options.negative_sample_rate * num_positive,
                                     positive_samples_without_negative_candidates=int(no_candidate_count),
                                     no_negative_candidate_ratio=no_candidate_count / num_positive,
                                     unique_negative_pairs_per_batch_mean=(unique_negatives / num_batches
                                         if options.negative_diagnostics else None),
                                     lr=epoch_lr, next_lr=next_lr,
                                     positive_samples=num_positive, steps=num_batches))
            pbar.set_postfix(loss=f'{avg_loss:.4g}',
                             lr=f'{epoch_lr:.1e}', refresh=False)
            pbar.update(1)
            if epoch_callback is not None:
                sync()
                callback_started = perf_counter()
                epoch_callback(result, epoch + 1)
                sync()
                result.stage_timings['callback_seconds'] += perf_counter()-callback_started


    if best_state is not None:
        model.load_state_dict({k: v.to(compute_device) for k, v in best_state.items()}, strict=True)
    synchronize(options.device)
    fit_total = perf_counter()-fit_started
    result.stage_timings['fit_overhead_seconds'] = max(0., fit_total-sum(result.stage_timings.values()))
    result.stage_timings['backend_fit_seconds'] = fit_total
    return result


def implementation_metadata(network, seed, *, negative_sampling='conditional_unique',
                            negative_sample_rate=5):
    from . import __version__
    from .parametric_umap import VENDOR_COMMIT
    digest = sha256()
    root = Path(__file__).parent
    try:
        for name in ('__init__.py', 'parametric_umap.py', 'model.py',
                     'training.py', 'edge_sampling.py', 'graph.py'):
            digest.update(name.encode())
            digest.update(b'\0')
            digest.update((root/name).read_bytes())
    except OSError:
        source_sha256 = None
    else:
        source_sha256 = digest.hexdigest()
    return dict(
        floating_point_dtype='float32',
        positive_sampling='scheduled',
        sampling_mode='integer_phase_scheduled_within_round_shuffle',
        negative_sample_rate=negative_sample_rate,
        **negative_sampling_metadata(negative_sampling),
        negative_preparation='per_round_reusable_indices_row_masks_counts',
        loss_config=dict(probability='1/(1+a*(squared_distance+eps)**b)',
                         distance_squared_epsilon=1e-12, logit_epsilon=0.,
                         loss='BCEWithLogitsLoss'),
        initialization=network.initialization,
        code_version=dict(package_version=__version__, upstream_commit=VENDOR_COMMIT,
                          source_sha256=source_sha256),
        network_config=dict(input_dim=network.input_dim, hidden_dims=list(network.hidden_dims),
                            output_dim=network.model[-1].out_features, activation=network.activation,
                            use_batchnorm=any(isinstance(layer, nn.BatchNorm1d) for layer in network.model),
                            dropout_probabilities=[layer.p for layer in network.model
                                                   if isinstance(layer, nn.Dropout)]),
        random_state=None if seed is None else int(seed))
