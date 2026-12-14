import os
import time
import json
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from .utils.checkpoint import (
    CHECKPOINT_TENSOR_FIELDS,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from .utils.landmarks import landmark_sampling, parse_landmarks_config
from .utils.labels import assign_cluster_labels, denormalize_labels, normalize_labels
from .utils.kernels import (
    bipartite_landmark_kernel, box_kernel, cknn_kernel, compute_markov_with_clusters,
    gauss_kernel, landmark_sq_bandwidths, phate_kernel, umap_kernel,
)
from .utils.decomposition import (
    pca_torch, parse_graph_pca_config, kernel_decomposition, diffusion_embedding,
    select_spectral_dimension_peak_t, parse_diffusion_time_config,
    initialize_y_with_pca, initialize_y_with_log_similarity, initialize_y_with_classical_mds,
)
from .utils.losses import (
    diffusion_similarity, diffusion_distance_matrix, diffusion_distance_from_roots,
    sqrt_diffusion_probabilities, pairwise_ce_loss, pairwise_distance_loss,
)
from .utils.dataloader import (
    kernel_to_neighbor_table,
    prepare_batch_sampler,
    prepare_uniform_batch_sampler,
)
from .report.plotting import (
    plot_embedding, plot_loss_curve, plot_confusion_matrix,
    plot_landmark_embedding,
    should_plot_epoch,
)
from .report.export import NullLogger, PrintLogger, save_embedding_csv, save_history_csv
from .report.export import TrainingProgress as _TrainingProgress
from .utils.layout import (
    LazyDiffusionProbabilities,
    _resolve_umap_params,
    align_layout_orientation,
    apply_layout_orientation,
    umap_projection,
    project_diffusion_umap,
    transform_umap_embedding,
    normalize_layout_initialization,
    normalize_sampled_layout,
    prepare_distance_loss_parameters,
    latent_ce_affinities,
    project_knn_layout,
)
from .utils.dataloader import isolated_random_state
from .config import DefaultConfig, validate_pipeline_stages
from .utils.schedulers import build_scheduler
from .utils.parametric import LatentProjectionMLP, resolve_hidden_dims, validate_parametric_config
from .transformer import (
    TokenAutoencoder,
    _normalize_image_patch_size,
    batch_transformer_loss,
    pairwise_structure_loss,
)

_KERNEL_BUILDERS = {
    "gauss": lambda points, cfg: gauss_kernel(
        points, k_neighbors=cfg.neighbor_k, delta=cfg.kernel_delta,
        alpha=getattr(cfg, "kernel_alpha", 0.0),
        gamma=getattr(cfg, "kernel_gamma", 1.0),
    ),
    "cknn": lambda points, cfg: cknn_kernel(
        points, k_neighbors=cfg.neighbor_k, delta=cfg.kernel_delta,
        alpha=getattr(cfg, "kernel_alpha", 0.0),
    ),
    "box": lambda points, cfg: box_kernel(
        points, k_neighbors=cfg.neighbor_k,
        alpha=getattr(cfg, "kernel_alpha", 0.0),
    ),
    "umap": lambda points, cfg: umap_kernel(points, k_neighbors=cfg.neighbor_k),
    "phate": lambda points, cfg: phate_kernel(points, k_neighbors=cfg.neighbor_k),
}


_DISTANCE_LAYOUT_METHODS = ("mds", "lmds", "sammon", "mcgee", "logstress")
_LAYOUT_CALIBRATION_SAMPLES = 512


def _derived_seed(seed: int | None, offset: int) -> int | None:
    """Derive a distinct generator seed so monitor draws stay independent of batching."""
    if seed is None:
        return None
    return (int(seed) + offset) & 0x7FFF_FFFF_FFFF_FFFF


_TRANSFORMER_ARCHITECTURE_FIELDS = (
    "emb_dim", "num_heads", "mlp_dim", "num_layers",
    "attention_dropout_rate", "decoder_type", "image_patch_size",
)

_DIFFUSION_CONFIG_FIELDS = (
    "kernel_type", "kernel_delta", "kernel_gamma", "kernel_alpha", "diffusion_metric",
    "neighbor_k", "t",
    "landmarks", "graph_pca",
)


LayoutResult = Tensor | dict[str, Tensor]


class Trinity:
    _prepare_method_name: str = "prepare_diffusion_space()"
    _diffusion_config_fields = _DIFFUSION_CONFIG_FIELDS
    _transformer_architecture_fields = _TRANSFORMER_ARCHITECTURE_FIELDS
    _checkpoint_extra_fields: tuple[str, ...] = ()

    def __init__(
        self,
        train_data: Tensor,
        train_labels: Tensor | None = None,
        test_data: Tensor | None = None,
        test_labels: Tensor | None = None,
        config: DefaultConfig | None = None,
        logger: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = DefaultConfig()
        if kwargs:
            config = config.replace(**kwargs)

        self.config = config

        if logger is not None:
            self.logger = logger
        elif config.verbose >= 1:
            self.logger = PrintLogger()
        else:
            self.logger = NullLogger()

        if config.device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = config.device
        self.device = torch.device(resolved_device)
        self._prepare_input_labels(train_data, train_labels, test_data, test_labels)

        split_parts = [
            f"{split}={tuple(data.shape)}"
            for split, data in (("train", train_data), ("test", test_data))
            if data is not None
        ]
        label_part = (
            f"labels={self.label_metadata['type']}({self.label_metadata['n_unique']})"
            if train_labels is not None
            else "labels=none"
        )
        self._log(
            f"[Init] device={self.device}, seed={config.seed}, {', '.join(split_parts)}, "
            f"{label_part}, out={config.output_dir}",
            level=1,
            cfg=config,
        )

        self.train_data = train_data.to(self.device).float()
        self.test_data = test_data.to(self.device).float() if test_data is not None else None

        self.centroids: Tensor | None = None
        self.cluster_labels: Tensor | None = None

        self.sample_sigmas: Tensor | None = None
        self.landmark_sigmas: Tensor | None = None
        self.R_c: Tensor | None = None
        self.R: Tensor | None = None
        self._sqrt_R: Tensor | None = None
        self._sqrt_R_key: tuple[int, int] | None = None
        self.resolved_diffusion_t: float | tuple[float, float] | None = None
        self.kernel:Tensor | None = None
        self._diffusion_config: DefaultConfig | None = None
        self._diffusion_input_versions: dict[str, tuple[int, int]] | None = None
        self.m_sc: Tensor | None = None
        self._diffusion_layout_initializations: dict[int, Tensor] = {}
        self._distance_layout_initializations: dict[int, Tensor] = {}
        self._distance_landmark_layouts: dict[tuple, Tensor] = {}
        self.Y_diffusion: Tensor | None = None
        self.diffusion_layouts: dict[str, Tensor] = {}
        self._latent_plot_colorings = None
        self._reset_latent_layout()
        self.transformer_model: TokenAutoencoder | None = None
        self.transformer_config: DefaultConfig | None = None
        self._transformer_input_shape: tuple[int, ...] | None = None
        self.kernel_features: Tensor | None = None
        self.pca_mean: Tensor | None = None
        self.pca_components: Tensor | None = None

        self.output_dir = config.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._save_init_config(train_data, train_labels, test_data)

    def _save_init_config(
        self,
        train_data: Tensor,
        train_labels: Tensor | None,
        test_data: Tensor | None,
    ) -> None:
        """Persist model initialization metadata and config to trinity_config.json."""
        payload = {
            "class": type(self).__name__,
            "device": str(self.device),
            "train_shape": list(train_data.shape),
            "train_dtype": str(train_data.dtype),
            "test_shape": list(test_data.shape) if test_data is not None else None,
            "labels": (
                {
                    "type": self.label_metadata["type"],
                    "n_unique": int(self.label_metadata["n_unique"]),
                }
                if train_labels is not None
                else None
            ),
            "config": asdict(self.config),
        }
        config_path = os.path.join(self.output_dir, "trinity_config.json")
        with open(config_path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, default=str)

    @property
    def kernel_type(self) -> str:
        return self.config.kernel_type

    @property
    def neighbor_k(self) -> int:
        return self.config.neighbor_k

    @staticmethod
    def _label_shapes(data: Tensor) -> set[tuple[int, ...]]:
        return {(data.shape[0],)}

    def _validate_input_labels(self, data: Tensor, labels: Tensor | None) -> None:
        if labels is None:
            return
        if not isinstance(labels, Tensor) or labels.numel() == 0 or labels.is_complex():
            raise ValueError("Labels must be a nonempty real Tensor.")
        if tuple(labels.shape) not in self._label_shapes(data):
            raise ValueError("Label shape must match the input samples or time-series trials/timepoints.")
        if not torch.isfinite(labels).all():
            raise ValueError("Labels must contain only finite values.")

    def _prepare_input_labels(
        self, train_data: Tensor, train_labels: Tensor | None,
        test_data: Tensor | None, test_labels: Tensor | None,
    ) -> None:
        """Validate both splits and prepare labels with a shared vocabulary and scale."""
        self._validate_input_labels(train_data, train_labels)
        if test_labels is not None and test_data is None:
            raise ValueError("test_labels requires test_data.")
        if test_data is not None:
            self._validate_input_labels(test_data, test_labels)
        self.train_labels_raw = train_labels.clone() if train_labels is not None else None
        self.test_labels_raw = test_labels.clone() if test_labels is not None else None
        if self.train_labels_raw is None:
            self.train_labels = None
            self.label_metadata = {"type": "discrete", "n_unique": 0, "n_classes": 1}
        else:
            labels, self.label_metadata = normalize_labels(self.train_labels_raw)
            self.train_labels = labels.to(self.device)
        if self.test_labels_raw is None:
            self.test_labels = None
            return
        mapping = (self.label_metadata.get('label_map')
                   if self.label_metadata['type'] == 'discrete' else None)
        labels, metadata = normalize_labels(
            self.test_labels_raw, label_type=self.label_metadata['type'],
            label_map=mapping, normalization=self.label_metadata.get('normalization'))
        self.test_labels = labels.to(self.device)
        if mapping is not None:
            self.label_metadata.update({key: metadata[key] for key in ('label_map', 'inverse_map', 'n_classes')})

    def _resolve_config(
        self,
        config: DefaultConfig | None = None,
        overrides: dict[str, Any] | None = None,
        *,
        stage: str = 'base',
    ) -> DefaultConfig:
        """Resolve stage defaults and overrides without mutating caller arguments.

        base merges configuration; layout/transformer additionally parse epochs.
        pipeline retains global stage settings while reusing the fitted model's
        architecture. Heavy data checks remain exclusive to diffusion preparation.
        """
        if stage not in ('base', 'layout', 'transformer', 'pipeline'):
            raise ValueError(f'Unknown configuration stage: {stage}')
        changes = dict(overrides or {})
        epochs = changes.pop('epochs', None) if stage in ('layout', 'transformer') else None
        if epochs is not None:
            self._validate_int(epochs, 'epochs', minimum=1 if stage == 'transformer' else 0)
        cfg = self.config if config is None else config
        if config is None and stage in ('transformer', 'pipeline') and self.transformer_config is not None:
            cfg = cfg.replace(**{name: getattr(self.transformer_config, name, None)
                                 for name in self._transformer_architecture_fields})
        if changes:
            cfg = cfg.replace(**changes)
        if cfg.samples_per_group is not None:
            self._validate_int(cfg.samples_per_group, 'samples_per_group')
        if (isinstance(cfg.lmds_tau, bool)
                or not torch.isfinite(torch.as_tensor(cfg.lmds_tau, dtype=torch.float64, device='cpu'))
                or cfg.lmds_tau < 0):
            raise ValueError('lmds_tau must be finite and nonnegative.')
        validate_parametric_config(cfg)
        self._validate_fitted_diffusion(cfg)
        if epochs is not None:
            cfg = cfg.replace(**{'transformer_epochs' if stage == 'transformer' else 'layout_epochs': epochs})
        if stage == 'layout':
            self._validate_int(cfg.layout_epochs, 'layout_epochs', minimum=0)
        if stage == 'transformer' or (stage == 'pipeline' and cfg.use_transformer_train):
            _normalize_image_patch_size(getattr(cfg, "image_patch_size", None))
            for name in ('transformer_epochs', 'batch_size'):
                self._validate_int(getattr(cfg, name), name)
            self._validate_int(cfg.resolved_eval_batch_size, 'eval_batch_size')
            self._validate_int(cfg.resolved_mlp_dim, 'mlp_dim')
            if (isinstance(cfg.transformer_lr, bool)
                    or not torch.isfinite(torch.as_tensor(cfg.transformer_lr, dtype=torch.float64, device='cpu'))
                    or cfg.transformer_lr <= 0):
                raise ValueError('transformer_lr must be finite and positive.')
            for name in ('structure_weight', 'recon_weight'):
                value = getattr(cfg, name)
                if not torch.isfinite(torch.as_tensor(value, dtype=torch.float64, device='cpu')) or value < 0:
                    raise ValueError(f'{name} must be finite and nonnegative.')
            if cfg.structure_weight == 0 and cfg.recon_weight == 0:
                raise ValueError('At least one Transformer loss weight must be positive.')
        return cfg

    def _validate_fitted_diffusion(self, cfg: DefaultConfig) -> None:
        """Reject graph overrides until the diffusion space has been rebuilt."""
        fitted = self._diffusion_config
        if fitted is None:
            return
        if self._diffusion_input_versions != self._capture_diffusion_input_versions():
            raise ValueError(
                "Training inputs changed after diffusion preparation. Rebuild the diffusion "
                "space before training, graph-dependent layout or saving."
            )
        ignored: set[str] = set()
        fitted_lm = parse_landmarks_config(fitted.landmarks)
        cfg_lm = parse_landmarks_config(cfg.landmarks)
        self_lm = parse_landmarks_config(self.config.landmarks)
        if (cfg_lm is not None) == (fitted_lm is not None) and (self_lm is not None) == (fitted_lm is not None):
            if fitted_lm is not None:
                ignored = {"kernel_type", "kernel_alpha"}
        differences = []
        field_defaults = {
            "kernel_alpha": 0.0,
            "diffusion_metric": "bhattacharyya",
        }
        for name in self._diffusion_config_fields:
            if name in ignored:
                continue
            default_val = field_defaults.get(name, None)
            previous = getattr(fitted, name, default_val)
            requested = getattr(cfg, name, default_val)
            current = getattr(self.config, name, default_val)
            if requested != previous:
                differences.append(f"{name}: {previous!r} -> {requested!r}")
            elif current != previous:
                differences.append(f"self.config.{name}: {previous!r} -> {current!r}")
        if differences:
            raise ValueError(
                "Configuration differs from the prepared diffusion space: "
                + "; ".join(differences)
                + f". Call {self._prepare_method_name} with the new configuration before training or layout."
            )

    def _diffusion_input_tensors(self) -> dict[str, Tensor]:
        """Return the source tensors whose mutations invalidate fitted geometry."""
        return {"train_data": self.train_data}

    def _capture_diffusion_input_versions(self) -> dict[str, tuple[int, int]]:
        """Track tensor replacement and PyTorch in-place updates without hashing data."""
        return {name: (id(tensor), tensor._version)
                for name, tensor in self._diffusion_input_tensors().items()}

    @staticmethod
    def _validate_int(value: Any, name: str, *, minimum: int = 1) -> int:
        """Validate a Python integer, excluding bool, with a named lower bound."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f'{name} must be an int.')
        if value < minimum:
            requirement = 'positive' if minimum == 1 else 'nonnegative' if minimum == 0 else f'at least {minimum}'
            raise ValueError(f'{name} must be {requirement}.')
        return value

    def _reset_latent_layout(self) -> None:
        """Discard projections fitted to a previous encoder state."""
        self.Y_latent = None
        self.latent_layout_reference = None
        self.latent_layouts = {}
        self._latent_layout_states = {}
        self._latent_layout_multi = False
        self._latent_umap_model = None
        self._latent_label_source = None
        self._latent_label_metadata = None
        self._parametric_latent_models = {}
        self._latent_layout_alignments: dict[str, tuple[Tensor, Tensor, Tensor]] = {}

    def _log(self, msg: str, *, level: int = 1, cfg: DefaultConfig | None = None) -> None:
        """Emit a stage-tagged log message gated by ``verbose >= level``."""
        verbose = self.config.verbose if cfg is None else cfg.verbose
        if verbose >= level:
            self.logger.info(msg)

    def _reset_fitted_state(self) -> None:
        """Discard graph, model and layout state derived from inputs."""
        self._diffusion_config = None
        self._diffusion_input_versions = None
        self._reset_latent_layout()
        self.diffusion_layouts = {}
        self._diffusion_layout_initializations = {}
        self._distance_layout_initializations = {}
        self._distance_landmark_layouts = {}
        for name in CHECKPOINT_TENSOR_FIELDS + (
            "_sqrt_R", "_sqrt_R_key", "resolved_diffusion_t",
            "transformer_model", "transformer_config", "_transformer_input_shape",
        ):
            setattr(self, name, None)

    def _validate_transformer_reuse(self, cfg, input_shape):
        """Reject architecture overrides that an existing model cannot apply."""
        if self.transformer_config is None:
            raise RuntimeError("Existing Transformer has no recorded construction config.")
        differences = []
        for name in self._transformer_architecture_fields:
            previous = getattr(self.transformer_config, name, None)
            requested = getattr(cfg, name, None)
            if name == 'decoder_type':
                previous, requested = previous.lower(), requested.lower()
            elif name == 'mlp_dim':
                previous = self.transformer_config.resolved_mlp_dim
                requested = cfg.resolved_mlp_dim
            elif name == 'image_patch_size':
                previous = _normalize_image_patch_size(previous)
                requested = _normalize_image_patch_size(requested)
            if previous != requested:
                differences.append(f"{name}: {previous!r} -> {requested!r}")
        if tuple(input_shape) != self._transformer_input_shape:
            differences.append(f"input_shape: {self._transformer_input_shape} -> {tuple(input_shape)}")
        if differences:
            raise ValueError("Cannot reuse Transformer with changed architecture: "
                             + "; ".join(differences)
                             + ". Create a new trainer to train a different architecture.")

    def _build_transformer_model(self, cfg: DefaultConfig) -> TokenAutoencoder:
        inputs = self._training_inputs()
        if self.transformer_model is not None:
            self._validate_transformer_reuse(cfg, inputs.shape[1:])
            return self.transformer_model

        model = TokenAutoencoder(
            cfg,
            input_shape=inputs.shape[1:],
            image_patch_size=getattr(cfg, "image_patch_size", None),
            min_val=float(inputs.amin().item()),
            max_val=float(inputs.amax().item()),
        ).to(self.device)
        self.transformer_model = model
        self.transformer_config = cfg.replace()
        self._transformer_input_shape = tuple(inputs.shape[1:])
        return model


    @staticmethod
    def _iter_paired_batches(batches):
        """Rebalance a trailing singleton batch with its predecessor when possible."""
        iterator = iter(batches)
        pending = next(iterator, None)
        if pending is None:
            return
        for current in iterator:
            if len(current) == 1 and len(pending) >= 2:
                nxt = next(iterator, None)
                if nxt is None:
                    if len(pending) >= 3:
                        yield pending[:-1]
                        yield torch.cat((pending[-1:], current))
                    else:
                        yield torch.cat((pending, current))
                    return
                yield pending
                yield current
                pending = nxt
                continue
            yield pending
            pending = current
        yield pending

    def _build_batch_sampler(self, cfg: DefaultConfig):
        """Build uniform or landmark/sample-graph neighborhood batch indices."""
        inputs = self._training_inputs()
        n_samples = len(inputs)
        if cfg.samples_per_group is None:
            return prepare_uniform_batch_sampler(
                n_samples, cfg.batch_size, cfg.seed, device=self.device,
            )
        effective_batch_size = min(cfg.batch_size, n_samples) if n_samples > 0 else cfg.batch_size
        if parse_landmarks_config(cfg.landmarks) is not None:
            if self.cluster_labels is None:
                raise RuntimeError("Grouped batch sampling in landmark mode requires prepared cluster_labels.")
            return prepare_batch_sampler(
                n_samples=n_samples,
                cluster_labels=self.cluster_labels,
                batch_size=effective_batch_size,
                samples_per_group=cfg.samples_per_group,
                drop_last=False,
                seed=cfg.seed,
                device=self.device,
            )
        if self.kernel is None:
            raise RuntimeError("Grouped batch sampling without landmarks requires a prepared kernel.")
        node_neighbors = kernel_to_neighbor_table(
            self.kernel, max(cfg.neighbor_k, cfg.samples_per_group),
        )
        return prepare_batch_sampler(
            n_samples=n_samples,
            node_neighbors=node_neighbors,
            batch_size=effective_batch_size,
            samples_per_group=cfg.samples_per_group,
            drop_last=False,
            seed=cfg.seed,
            device=self.device,
        )

    def _require_prepared_diffusion(self, cfg: DefaultConfig, action: str) -> None:
        if self.sample_sigmas is None or (parse_landmarks_config(cfg.landmarks) is not None and self.cluster_labels is None):
            raise RuntimeError(f"Call {self._prepare_method_name} before {action}.")

    def _build_transformer_batch_sampler(self, cfg: DefaultConfig):
        """Cover every training sample once per epoch using the configured batch policy."""
        self._require_prepared_diffusion(cfg, "training")
        return self._build_batch_sampler(cfg)

    def _make_private_generator(
        self, seed: int | None, offset: int, *, device=None,
    ) -> torch.Generator:
        target_device = self.device if device is None else device
        generator = torch.Generator(device=target_device)
        derived = _derived_seed(seed, offset)
        if derived is None:
            generator.seed()
        else:
            generator.manual_seed(derived)
        return generator

    def _sample_monitor_indices(
        self,
        n_samples: int,
        seed: int | None,
        *,
        device=None,
        max_samples: int = 512,
        offset: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        target_device = self.device if device is None else device
        if generator is None:
            generator = self._make_private_generator(seed, offset, device=target_device)
        return torch.randperm(
            n_samples, generator=generator, device=target_device,
        )[:min(n_samples, max_samples)].sort().values

    def _build_optimizer(
        self,
        parameters,
        *,
        lr: float,
        weight_decay: float = 0.0,
        adamw: bool = False,
    ) -> torch.optim.Optimizer:
        """Build Adam or AdamW, automatically enabling fused kernels on CUDA."""
        cls = torch.optim.AdamW if adamw else torch.optim.Adam
        kwargs: dict[str, Any] = {"lr": lr}
        if adamw or weight_decay != 0.0:
            kwargs["weight_decay"] = weight_decay
        if self.device.type == "cuda":
            kwargs["fused"] = True
        return cls(list(parameters), **kwargs)

    @contextmanager
    def _transformer_eval_context(self, model):
        """Temporarily disable training behavior, restoring the mode on failure too."""
        was_training = model.training
        model.eval()
        try:
            yield
        finally:
            model.train(was_training)

    def _compute_transformer_batch_loss(
        self, model, inputs, target_distances, cfg, *, data_var: float = 1.0,
    ):
        """Compute the shared training/monitor objective in the caller's grad mode."""
        latent = model.encode(inputs)
        decoded = model.decode(latent)
        return batch_transformer_loss(
            inputs, latent, decoded, structure_weight=cfg.structure_weight,
            recon_weight=cfg.recon_weight, target_distances=target_distances,
            data_var=data_var,
        )

    @torch.no_grad()
    def _evaluate_transformer_monitor(self, model, inputs, target_distances, cfg, *, data_var: float = 1.0):
        """Evaluate reconstruction and structure losses with dropout disabled."""
        eval_batch_size = cfg.resolved_eval_batch_size
        with self._transformer_eval_context(model):
            if len(inputs) <= eval_batch_size:
                total, metrics = self._compute_transformer_batch_loss(
                    model, inputs, target_distances, cfg, data_var=data_var,
                )
                values = torch.stack((total, metrics["transformer_structure_loss"],
                                      metrics["transformer_recon_loss"])).detach().cpu()
            else:
                latents: list[Tensor] = []
                recon_sum = torch.zeros((), device=inputs.device, dtype=torch.float64)
                for batch in self._iter_tensor_batches(inputs, eval_batch_size):
                    latent_batch = model.encode(batch)
                    decoded_batch = model.decode(latent_batch)
                    latents.append(latent_batch)
                    recon_sum.add_(F.mse_loss(decoded_batch, batch, reduction="sum").double())
                latent = torch.cat(latents, dim=0)
                structure_loss = pairwise_structure_loss(
                    latent, target_distances=target_distances,
                )
                recon_loss = (recon_sum / (inputs.numel() * data_var)).to(dtype=latent.dtype)
                total = cfg.structure_weight * structure_loss + cfg.recon_weight * recon_loss
                values = torch.stack((total, structure_loss, recon_loss)).detach().cpu()
            if not bool(torch.isfinite(values).all()):
                raise FloatingPointError("Non-finite Transformer monitor loss detected.")
            return values.tolist()

    def _diffusion_probability_source(self) -> Tensor | LazyDiffusionProbabilities:
        """Return lazy landmark-projected probabilities or dense sample probabilities."""
        self._validate_fitted_diffusion(self.config)
        if self.m_sc is not None and self.R_c is not None:
            return LazyDiffusionProbabilities(self.m_sc, self.R_c)
        if self.R is not None:
            return self.R
        raise RuntimeError(f'Diffusion probabilities are missing; call {self._prepare_method_name} first.')

    def _training_diffusion_probabilities(self, indices: Tensor | None = None) -> Tensor:
        """Query training probability rows, projecting landmarks only on demand.

        No indices means all rows and may materialize O(N*C) values. Config
        checks compare fixed metadata and tensor identity/version counters only;
        they do not hash, copy or scan input values on each training batch.
        """
        self._validate_fitted_diffusion(self.config)
        if indices is None:
            indices = torch.arange(self._training_inputs().shape[0], device=self.device)
        else:
            indices = indices.to(device=self.device, dtype=torch.long)
        if self.m_sc is not None and self.R_c is not None:
            membership = torch.index_select(self.m_sc, 0, indices)
            return self._apply_membership_map(membership, self.R_c)
        if self.R is not None:
            return self.R.index_select(0, indices)
        raise RuntimeError(f'Diffusion probabilities are missing; call {self._prepare_method_name} first.')

    def _training_diffusion_roots(
        self,
        indices: Tensor,
        *,
        validate_state: bool = True,
    ) -> Tensor:
        """Return normalized sqrt diffusion probabilities for training indices without per-batch syncs."""
        if validate_state:
            self._validate_fitted_diffusion(self.config)
        indices = indices.to(device=self.device, dtype=torch.long)
        if self.m_sc is not None and self.R_c is not None:
            membership = torch.index_select(self.m_sc, 0, indices)
            probabilities = self._apply_membership_map(membership, self.R_c)
            return sqrt_diffusion_probabilities(probabilities, validate=False)
        if self.R is not None:
            key = (id(self.R), self.R._version)
            if self._sqrt_R is None or self._sqrt_R_key != key:
                self._sqrt_R = sqrt_diffusion_probabilities(self.R)
                self._sqrt_R_key = key
            return self._sqrt_R.index_select(0, indices)
        raise RuntimeError(f'Diffusion probabilities are missing; call {self._prepare_method_name} first.')

    def _training_diffusion_distances(
        self,
        indices: Tensor,
        *,
        validate_state: bool = True,
    ) -> Tensor:
        metric = getattr(self.config, "diffusion_metric", "bhattacharyya")
        return diffusion_distance_from_roots(
            self._training_diffusion_roots(indices, validate_state=validate_state),
            metric=metric,
        )

    @torch.no_grad()
    def query_diffusion_probabilities(
        self,
        data: Tensor,
        *,
        batch_size: int | None = None,
        output_device: torch.device | str = 'cpu',
    ) -> Tensor:
        """Extend training-fitted diffusion probabilities to unseen samples via barycentric projection."""
        self._validate_fitted_diffusion(self.config)
        targets = self.centroids if self.m_sc is not None else self.kernel_features
        coordinates = self.R_c if self.m_sc is not None else self.R
        if targets is None or coordinates is None or self.sample_sigmas is None:
            raise RuntimeError(f'Diffusion projection state is missing; call {self._prepare_method_name} first.')
        chunk_size = self._validate_int(
            self.config.resolved_eval_batch_size if batch_size is None else batch_size,
            'batch_size',
        )
        queries = torch.as_tensor(data)
        if queries.ndim < 2:
            raise ValueError('Query data must have shape (n_samples, *feature_shape).')
        out_device = torch.device(output_device)
        if queries.shape[0] == 0:
            return torch.empty((0, coordinates.shape[1]), device=out_device, dtype=coordinates.dtype)
        expected_dim = self.pca_mean.shape[-1] if self.pca_mean is not None else targets.shape[1]
        flat_dim = queries[0].numel()
        if flat_dim != expected_dim:
            raise ValueError(f'Expected {expected_dim} flattened input features, got {flat_dim}.')

        k = min(self.neighbor_k, len(targets))
        target_sigmas = self.landmark_sigmas if self.m_sc is not None else self.sample_sigmas
        chunks = []
        for start in range(0, queries.shape[0], chunk_size):
            features = queries[start:start + chunk_size].to(
                device=self.device, dtype=targets.dtype,
            ).reshape(-1, flat_dim)
            if self.pca_mean is not None and self.pca_components is not None:
                features = (features - self.pca_mean) @ self.pca_components
            membership = compute_markov_with_clusters(
                features, targets, k_neighbors=k, delta=self.config.kernel_delta,
                gamma=getattr(self.config, "kernel_gamma", 1.0),
                landmark_sigmas=target_sigmas,
            )
            chunks.append(self._apply_membership_map(membership, coordinates).to(out_device))
        return torch.cat(chunks, dim=0)

    def _diffusion_layout_initialization(
        self, output_dim: int, *, landmarks: bool = False, method: str | None = None,
    ) -> Tensor:
        """Cache only low-dimensional graph coordinates; project sample rows on demand."""
        distance_layout = method in _DISTANCE_LAYOUT_METHODS
        cache = self._distance_layout_initializations if distance_layout else self._diffusion_layout_initializations
        coordinates = cache.get(output_dim)
        if coordinates is None:
            probabilities = self.R_c if self.m_sc is not None else self.R
            if probabilities is None:
                raise RuntimeError("Prepare diffusion probabilities before initializing layouts.")
            features = self.centroids if self.m_sc is not None else self.kernel_features
            if features is None:
                features = self._training_inputs()
            if distance_layout:
                landmark_weights = None
                if self.m_sc is not None:
                    landmark_weights = (
                        torch.sparse.sum(self.m_sc, dim=0).to_dense()
                        if self.m_sc.is_sparse
                        else self.m_sc.sum(dim=0)
                    )
                distances = diffusion_distance_matrix(
                    probabilities,
                    block_size=512,
                    metric=getattr(self.config, "diffusion_metric", "bhattacharyya"),
                )
                coordinates = initialize_y_with_classical_mds(
                    distances, output_dim=output_dim, weights=landmark_weights,
                )
            else:
                coordinates = initialize_y_with_log_similarity(
                    probabilities, output_dim=output_dim, fallback_features=features,
                )
            cache[output_dim] = coordinates
        if self.m_sc is not None and not landmarks:
            return self._apply_membership_map(self.m_sc, coordinates)
        return coordinates.clone()

    def _fit_landmark_distance_layout(self, cfg: DefaultConfig) -> Tensor:
        """Fit each distance loss with shared initialization and Adam rules.

        This runs on demand even when preview plotting is disabled. Its optimized
        coordinates initialize all samples through the existing membership map.
        """
        key = (cfg.vis_method, cfg.vis_dim, cfg.layout_epochs, cfg.layout_lr,
               cfg.batch_size, _LAYOUT_CALIBRATION_SAMPLES, cfg.seed)
        cached = self._distance_landmark_layouts.get(key)
        if cached is not None:
            return cached.clone()
        if cfg.vis_method not in _DISTANCE_LAYOUT_METHODS or self.R_c is None:
            raise ValueError("Distance landmark fitting requires a distance method and R_c.")
        with isolated_random_state(cfg.seed):
            distances = diffusion_distance_matrix(
                self.R_c,
                metric=getattr(cfg, "diffusion_metric", "bhattacharyya"),
            )
            initial = self._diffusion_layout_initialization(
                cfg.vis_dim, landmarks=True, method=cfg.vis_method,
            )
            getter = lambda ids: distances[ids[:, None], ids]
            points, scale, floor = self._prepare_distance_layout(
                self.centroids, distance_getter=getter, output_dim=cfg.vis_dim,
                sample_size=_LAYOUT_CALIBRATION_SAMPLES, initial_coordinates=initial,
                log_prefix=f"Landmark/{cfg.vis_method}",
            )
            sampler = prepare_uniform_batch_sampler(len(points), max(2, cfg.batch_size), cfg.seed, device=points.device)

            def batches():
                for ids in self._iter_paired_batches(sampler):
                    if len(ids) >= 2:
                        yield ids

            points = points.requires_grad_(True)
            points = self._optimize_layout(
                points, cfg, stage="landmark", batches=batches,
                loss_fn=lambda ids, y: pairwise_distance_loss(
                    None, y, cfg.vis_method, target_distances=getter(ids) * scale,
                    distance_floor=floor, lmds_tau=cfg.lmds_tau,
                ),
                optimizer=(self._build_optimizer([points], lr=cfg.layout_lr)
                           if cfg.layout_epochs > 0 else None), report=False,
            )
        self._distance_landmark_layouts[key] = points.detach().clone()
        return points.clone()

    def _prepare_layout_loss_parameters(
        self, data, cfg, scale, *, probabilities=False,
        stage, output_dir=None,
    ):
        """Prepare and record fixed parameters for latent CE layouts."""
        if not (cfg.vis_method == "ce" and not probabilities):
            return {}
        parameters = (prepare_distance_loss_parameters(
            data, cfg, scale, probabilities=probabilities,
        ) if cfg.layout_epochs > 0 else {})
        if cfg.verbose >= 3:
            directory = output_dir or (os.path.join(self.output_dir, cfg.vis_method)
                                      if stage == "landmark" else self.output_dir)
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, f"{stage}_loss_parameters.json"), "w") as stream:
                json.dump(dict(method=cfg.vis_method, target_samples=len(data),
                               target_scale=scale, parameters=parameters), stream, indent=2, allow_nan=False)
        return parameters

    def _prepare_distance_layout(
        self,
        features: Tensor,
        *,
        distance_getter: Callable[[Tensor], Tensor],
        output_dim: int,
        sample_size: int,
        initial_coordinates: Tensor | None = None,
        log_prefix: str = "Distance layout",
    ) -> tuple[Tensor, float, float]:
        """Normalize target and initialization distances using fixed sampled scales."""
        with torch.no_grad():
            features = features.detach().reshape(features.shape[0], -1).float()
            n = features.shape[0]
            if n <= 1:
                return features.new_zeros((n, output_dim)), 1.0, 1e-3
            if initial_coordinates is None:
                initial = initialize_y_with_pca(features, output_dim=output_dim)
            else:
                if initial_coordinates.shape != (n, output_dim):
                    raise ValueError("initial_coordinates must match the layout shape.")
                initial = initial_coordinates.detach().to(device=features.device)
            count = min(n, max(2, sample_size))
            indices = torch.randperm(n, device=features.device)[:count]
            rows, cols = torch.triu_indices(count, count, offset=1, device=features.device)
            target = distance_getter(indices)[rows, cols].double()
            if not torch.isfinite(target).all() or (target < 0).any():
                raise ValueError("Layout target distances must be finite and nonnegative.")
            target_mean = target.mean()
            target_scale = float(target_mean.reciprocal()) if target_mean > 0 else 1.0
            scale_tensor = features.new_tensor(target_scale)
            if (not torch.isfinite(scale_tensor) or scale_tensor <= 0
                    or target.max() * target_scale > torch.finfo(features.dtype).max):
                raise ValueError("Layout distance scaling cannot be represented in the training dtype.")
            initial = normalize_layout_initialization(initial, indices).to(features)
            if not torch.isfinite(initial).all():
                raise ValueError("Layout initialization cannot be represented in the training dtype.")
            return initial, target_scale, 1e-3

    @staticmethod
    def _compute_diffusion_distance_scale(raw_distances: Tensor) -> float:
        """Return 1 / std(d_diff) over unordered pairs for variance-normalized MDS stress.

        Matches the unit-variance normalization of reconstruction NMSE so
        ``structure_weight=1`` and ``recon_weight=1`` operate on comparable scales.
        Falls back to ``1 / mean(d_diff)`` for positive constant distances, or ``1.0``.
        """
        n = raw_distances.shape[0]
        if n < 2:
            return 1.0
        rows, cols = torch.triu_indices(n, n, offset=1, device=raw_distances.device)
        pair_dists = raw_distances[rows, cols].double()
        std_diff_dist = float(pair_dists.std(unbiased=False))
        if torch.isfinite(torch.as_tensor(std_diff_dist, dtype=torch.float64)) and std_diff_dist > 1e-12:
            return 1.0 / std_diff_dist
        mean_diff_dist = float(pair_dists.mean())
        if torch.isfinite(torch.as_tensor(mean_diff_dist, dtype=torch.float64)) and mean_diff_dist > 0:
            return 1.0 / mean_diff_dist
        return 1.0

    @torch.no_grad()
    def _compute_data_variance(self, inputs: Tensor) -> float:
        """Return training-set mean feature variance in float64 for dimensionless NMSE."""
        n = inputs.shape[0]
        if n == 0 or inputs.numel() == 0:
            return 1.0
        batch_size = max(1, int(self.config.resolved_eval_batch_size))
        mean_acc = torch.zeros(inputs.shape[1:], device=self.device, dtype=torch.float64)
        for batch in self._iter_tensor_batches(inputs, batch_size):
            mean_acc.add_(batch.double().sum(dim=0))
        mean = mean_acc / n
        sq_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        for batch in self._iter_tensor_batches(inputs, batch_size):
            sq_acc.add_((batch.double() - mean).square().sum())
        var = float(sq_acc / inputs.numel())
        if not torch.isfinite(torch.as_tensor(var, dtype=torch.float64)) or var <= torch.finfo(inputs.dtype).tiny:
            return 1.0
        return var




    @staticmethod
    def _apply_membership_map(membership: Tensor, values: Tensor) -> Tensor:
        """Map node probabilities or coordinates to samples using dense/sparse memberships."""
        if membership.layout == torch.strided:
            return membership @ values
        return torch.sparse.mm(membership, values)




    def _training_inputs(self) -> Tensor:
        """Inputs used to construct training geometry and train the encoder."""
        return self.train_data

    def _training_labels(self) -> Tensor | None:
        """Normalized labels aligned with ``_training_inputs()``."""
        return self.train_labels

    def _training_raw_labels(self) -> Tensor | None:
        """Unnormalized physical labels aligned with ``_training_inputs()``."""
        return self.train_labels_raw

    def _training_label_metadata(self) -> dict[str, Any]:
        """Label metadata aligned with ``_training_inputs()``."""
        return self.label_metadata

    def _iter_tensor_batches(self, data: Tensor, batch_size: int) -> Iterable[Tensor]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        for start in range(0, data.shape[0], batch_size):
            yield data[start:start + batch_size]

    def encode(self, data: Tensor, *, output_device: torch.device | str = 'cpu') -> Tensor:
        """Encode each sample with frozen parameters; return FP32 latents on output_device.

        Inference uses only the fitted encoder parameters. Batching controls
        memory usage. The output device defaults to CPU for public callers.
        """
        if self.transformer_model is None:
            raise RuntimeError("Call train_transformer() before encode().")
        if tuple(data.shape[1:]) != self._transformer_input_shape:
            raise ValueError("Input sample shape differs from the fitted encoder.")
        output_device = torch.device(output_device)
        if data.shape[0] == 0:
            return torch.empty((0, self.transformer_config.emb_dim), dtype=torch.float32, device=output_device)
        self.transformer_model.eval()
        with torch.no_grad():
            return torch.cat([self.transformer_model.encode(batch.to(self.device).float()).detach().to(output_device)
                              for batch in self._iter_tensor_batches(data, self.config.resolved_eval_batch_size)])

    def decode(self, latent: Tensor, *, output_device: torch.device | str = 'cpu') -> Tensor:
        """Decode FP32 samples in the original input shape; output_device defaults to CPU."""
        if self.transformer_model is None:
            raise RuntimeError("Call train_transformer() before decode().")
        output_device = torch.device(output_device)
        if latent.shape[0] == 0:
            return torch.empty((0, *self._transformer_input_shape), dtype=torch.float32, device=output_device)

        self.transformer_model.eval()
        reconstructions: list[Tensor] = []
        with torch.no_grad():
            for batch in self._iter_tensor_batches(latent, self.config.resolved_eval_batch_size):
                batch = batch.to(self.device).float()
                reconstruction = self.transformer_model.decode(batch)
                reconstructions.append(reconstruction.detach().to(output_device))
        return torch.cat(reconstructions, dim=0)

    @staticmethod
    def _validate_interpolation_params(
        weights,
        n_samples: int | None,
        weight_range,
        seed: int,
        *,
        device='cpu',
    ) -> Tensor | None:
        """Validate mutually exclusive weights / n_samples interpolation parameters."""
        if n_samples is None:
            return None
        if weights is not None:
            raise ValueError('weights and n_samples are mutually exclusive.')
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError('n_samples must be a positive integer.')
        bounds = torch.as_tensor(weight_range, dtype=torch.float64, device=device)
        if bounds.shape != (2,) or not torch.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1] <= 1:
            raise ValueError('weight_range must be an ordered finite pair in [0,1].')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError('seed must be an integer in [0, 2**64).')
        return bounds

    @staticmethod
    def interpolate_latent(
        latents: Tensor,
        *,
        weights=None,
        n_samples: int | None = None,
        weight_range=(0.1, 0.9),
        seed: int = 123,
        mode: str = 'vp',
    ) -> dict[str, Any]:
        """Interpolate an aligned (sources,time,latent_dim) bank without decoding.

        Explicit weights require exactly two sources; weight w belongs to the
        second source. Random mode chooses two distinct sources per output and
        one coefficient pair for its entire trajectory. weights and n_samples
        are mutually exclusive. A single sample uses a time dimension of one.
        ``mode='vp'`` (default) applies variance-preserving interpolation around
        the pool mean when interpolating from a pool of at least three sources,
        and falls back to standard linear interpolation for two-source pairs;
        ``mode='linear'`` always uses convex linear interpolation.
        Returns latent, parent_indices (source bank rows), coefficient pairs,
        mode, and seed for random mode. Outputs keep the input device/floating
        dtype; arithmetic uses float64. Temporal alignment belongs to the caller.
        """
        if mode not in ('vp', 'linear'):
            raise ValueError(f"Unsupported interpolation mode {mode!r}; expected 'vp' or 'linear'.")
        if (not isinstance(latents, Tensor) or latents.ndim != 3 or latents.shape[0] < 2
                or min(latents.shape[1:]) < 1 or not latents.is_floating_point()
                or not torch.isfinite(latents).all()):
            raise ValueError('Expected finite floating (sources,time,latent_dim) data with at least two sources.')
        bounds = Trinity._validate_interpolation_params(
            weights, n_samples, weight_range, seed, device=latents.device,
        )
        if n_samples is not None:
            assert bounds is not None
            generator = torch.Generator(device=latents.device).manual_seed(seed)
            first = torch.randint(len(latents), (n_samples,), generator=generator, device=latents.device)
            second = torch.randint(len(latents) - 1, (n_samples,), generator=generator, device=latents.device)
            second += (second >= first).long()
            parents = torch.stack((first, second), dim=1)
            w = (bounds[0] + (bounds[1] - bounds[0]) * torch.rand(
                n_samples, generator=generator, dtype=torch.float64, device=latents.device,
            ))
        else:
            if len(latents) != 2:
                raise ValueError('Explicit weights require exactly two sources.')
            w = torch.as_tensor((0.25, 0.5, 0.75) if weights is None else weights,
                                device=latents.device, dtype=torch.float64)
            if w.ndim != 1 or not len(w) or not torch.isfinite(w).all() or torch.any((w < 0) | (w > 1)):
                raise ValueError('weights must be a nonempty finite vector in [0,1].')
            parents = torch.tensor([0, 1], device=latents.device).repeat(len(w), 1)
        coefficients = torch.stack((1 - w, w), dim=1)
        pair_latents = latents[parents].double()
        effective_mode = 'vp' if (mode == 'vp' and len(latents) > 2) else 'linear'
        if effective_mode == 'vp':
            mean_latent = latents.double().mean(dim=0, keepdim=True)
            residuals = pair_latents - mean_latent.unsqueeze(1)
            vp_scale = torch.sqrt((1.0 - w).square() + w.square()).clamp_min(1e-12)
            interpolated = (
                mean_latent + (residuals * coefficients[:, :, None, None]).sum(1) / vp_scale[:, None, None]
            ).to(latents.dtype)
        else:
            interpolated = (pair_latents * coefficients[:, :, None, None]).sum(1).to(latents.dtype)
        result = dict(latent=interpolated, parent_indices=parents, weights=coefficients, mode=effective_mode)
        if n_samples is not None:
            result['seed'] = seed
        return result

    def interpolate_samples(
        self,
        a: Tensor,
        b: Tensor,
        steps: int = 10,
        save_dir: str | None = None,
        filename: str = "interpolation.png",
        *,
        display_scale: float = 1.0,
        display_offset: float = 0.0,
        display_range: tuple[float, float] | None = None,
    ) -> Tensor:
        """Encode the first sample from each input, interpolate latents, then decode.

        steps includes both endpoints when >=2. Optional affine display conversion
        affects saved previews only; returned decoded values keep model units.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError('steps must be a positive integer.')
        if (not torch.isfinite(torch.as_tensor(display_scale, dtype=torch.float64, device='cpu'))
                or not torch.isfinite(torch.as_tensor(display_offset, dtype=torch.float64, device='cpu'))):
            raise ValueError('Display scale and offset must be finite.')
        self._log(f"[Interpolate] endpoints=2, steps={steps}", level=1)
        z_a = self.encode(a[:1], output_device=self.device).to(self.device)
        z_b = self.encode(b[:1], output_device=self.device).to(self.device)
        alphas = torch.linspace(0.0, 1.0, steps, device=z_a.device)
        result = self.interpolate_latent(torch.stack((z_a, z_b)), weights=alphas)
        decoded = self.decode(result['latent'][:, 0])
        if save_dir is not None:
            from .report.plotting import save_interpolation_plot
            save_interpolation_plot(
                decoded * display_scale + display_offset,
                save_dir,
                filename=filename,
                n_samples=steps,
                display_range=display_range,
            )
        return decoded

    def prepare_diffusion_space(
        self,
        config: DefaultConfig | None = None,
        **kwargs: Any,
    ) -> None:
        cfg = (self.config if config is None else config).replace(**kwargs)
        self._validate_diffusion_config(cfg, self._training_inputs())
        previous = self.__dict__.copy()
        try:
            self.config = cfg
            with isolated_random_state(cfg.seed):
                return self._prepare_diffusion_space(cfg)
        except BaseException:
            self.__dict__ = previous
            raise

    def _validate_diffusion_config(self, cfg: DefaultConfig, data: Tensor) -> None:
        """Check graph parameters before replacing configuration or fitted state."""
        landmarks_spec = parse_landmarks_config(cfg.landmarks)
        if data.ndim < 2 or data.numel() == 0 or not torch.isfinite(data).all():
            raise ValueError("Diffusion inputs must be nonempty finite samples with features.")
        n_samples = len(data)
        neighbor_k = self._validate_int(cfg.neighbor_k, "neighbor_k")
        graph_pca_spec = parse_graph_pca_config(cfg.graph_pca)
        if landmarks_spec is None:
            if cfg.kernel_type not in {"gauss", "cknn", "box", "umap", "phate"}:
                raise ValueError(f"Unsupported kernel_type: {cfg.kernel_type}")
            if neighbor_k > n_samples:
                raise ValueError("neighbor_k must not exceed the graph node count.")
            if cfg.kernel_type == "cknn" and n_samples < 5:
                raise ValueError("cknn requires at least 5 graph nodes for its default min_degree.")
            if graph_pca_spec is not None and cfg.kernel_type not in {"gauss", "cknn", "box"}:
                raise ValueError(
                    "graph_pca requires kernel_type='gauss', 'cknn' or 'box'."
                )
        else:
            _, n_nodes = landmarks_spec
            if n_nodes >= n_samples:
                raise ValueError("landmarks count must be smaller than n_samples.")
            if neighbor_k > n_nodes:
                raise ValueError("neighbor_k must not exceed landmarks count.")
        parse_diffusion_time_config(cfg.t)
        if cfg.seed is not None and (isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int)):
            raise TypeError("seed must be an int or None.")
        if isinstance(cfg.kernel_delta, bool) or not isinstance(
            cfg.kernel_delta, (int, float)
        ):
            raise TypeError("kernel_delta must be a finite positive number.")
        if not torch.isfinite(torch.as_tensor(cfg.kernel_delta, dtype=torch.float64, device='cpu')) or cfg.kernel_delta <= 0:
            raise ValueError("kernel_delta must be a finite positive number.")
        kernel_gamma = getattr(cfg, "kernel_gamma", 1.0)
        if isinstance(kernel_gamma, bool) or not isinstance(kernel_gamma, (int, float)):
            raise TypeError("kernel_gamma must be a finite positive number.")
        if not torch.isfinite(torch.as_tensor(kernel_gamma, dtype=torch.float64, device='cpu')) or kernel_gamma <= 0:
            raise ValueError("kernel_gamma must be a finite positive number.")
        kernel_alpha = getattr(cfg, "kernel_alpha", 0.0)
        if isinstance(kernel_alpha, bool) or not isinstance(kernel_alpha, (int, float)):
            raise TypeError("kernel_alpha must be a finite real number.")
        if not torch.isfinite(torch.as_tensor(kernel_alpha, dtype=torch.float64, device='cpu')):
            raise ValueError("kernel_alpha must be a finite real number.")
        diffusion_metric = getattr(cfg, "diffusion_metric", "bhattacharyya")
        if diffusion_metric not in ("bhattacharyya", "fisher_rao", "hellinger"):
            raise ValueError(
                f"Unsupported diffusion_metric: {diffusion_metric!r}; "
                "expected 'bhattacharyya', 'fisher_rao', or 'hellinger'."
            )
        if graph_pca_spec is not None:
            if n_samples < 2:
                raise ValueError("PCA requires at least two samples.")
            chunk_size = 4096
            n_features = data[0].numel()
            mean_acc = torch.zeros(n_features, device=data.device, dtype=torch.float64)
            for start in range(0, n_samples, chunk_size):
                chunk = data[start : start + chunk_size].reshape(-1, n_features)
                mean_acc.add_(chunk.double().sum(dim=0))
            mean = mean_acc / n_samples
            energy = torch.zeros((), device=data.device, dtype=torch.float64)
            for start in range(0, n_samples, chunk_size):
                chunk = data[start : start + chunk_size].reshape(-1, n_features)
                energy.add_((chunk.double() - mean).square().sum())
            if not torch.isfinite(energy) or energy <= torch.finfo(data.dtype).tiny:
                raise ValueError("PCA requires finite input data with positive total variance.")

    def _prepare_diffusion_space(self, cfg: DefaultConfig) -> None:
        start_time = time.time()
        self._reset_fitted_state()

        inputs = self._training_inputs()
        x = inputs.reshape(inputs.shape[0], -1)
        graph_pca_spec = parse_graph_pca_config(cfg.graph_pca)
        if graph_pca_spec is not None:
            pca_comp, pca_eng = graph_pca_spec
            x, self.pca_mean, self.pca_components = pca_torch(
                x,
                pca_components=pca_comp,
                pca_energy=pca_eng,
            )
        self.kernel_features = x

        landmarks_spec = parse_landmarks_config(cfg.landmarks)
        if landmarks_spec is None:
            self.centroids = None
            self.cluster_labels = None
            builder = _KERNEL_BUILDERS.get(cfg.kernel_type)
            if builder is None:
                raise ValueError(f"Unsupported kernel_type: {cfg.kernel_type}")
            self.kernel, self.sample_sigmas = builder(x, cfg)
            phi, lamb, psi = kernel_decomposition(self.kernel, psd=False)
            R, t_note = self._build_diffusion_embedding(phi, lamb, psi, cfg)
            self.R_c = None
            self.m_sc = None
            self.R = R
            self._sqrt_R = sqrt_diffusion_probabilities(R)
            self._sqrt_R_key = (id(R), R._version)
            self._log(
                f"[Diffusion] done: mode=full, samples={len(x)}, k={cfg.neighbor_k}, "
                f"{t_note}, R={tuple(R.shape)}, elapsed={time.time() - start_time:.2f}s",
                level=1,
                cfg=cfg,
            )
        else:
            lm_method, lm_count = landmarks_spec
            gamma_val = getattr(cfg, "kernel_gamma", 1.0)
            self.centroids, self.cluster_labels = landmark_sampling(
                x,
                method=lm_method,
                n_clusters=lm_count,
                seed=cfg.seed,
            )
            self.landmark_sigmas = landmark_sq_bandwidths(
                self.centroids,
                k_neighbors=cfg.neighbor_k,
            )
            self.kernel, self.m_sc, self.sample_sigmas = bipartite_landmark_kernel(
                x,
                self.centroids,
                k_neighbors=cfg.neighbor_k,
                delta=cfg.kernel_delta,
                gamma=gamma_val,
                landmark_sigmas=self.landmark_sigmas,
            )
            phi, lamb, psi = kernel_decomposition(self.kernel, psd=True)
            self.R = None
            self._sqrt_R = None
            self._sqrt_R_key = None
            self.R_c, t_note = self._build_diffusion_embedding(phi, lamb, psi, cfg)
            self._log(
                f"[Diffusion] done: mode=landmark({lm_method}, M={len(self.centroids)}), "
                f"samples={len(x)}, k={cfg.neighbor_k}, {t_note}, R_c={tuple(self.R_c.shape)}, "
                f"elapsed={time.time() - start_time:.2f}s",
                level=1,
                cfg=cfg,
            )
        self._diffusion_config = cfg
        self._diffusion_input_versions = self._capture_diffusion_input_versions()
        if cfg.use_diffusion_layout and cfg.verbose >= 2 and self.R_c is not None:
            self._plot_landmark_diffusion_layouts(cfg)

    def _build_diffusion_embedding(
        self,
        phi: Tensor,
        lamb: Tensor,
        psi: Tensor,
        cfg: DefaultConfig,
    ) -> tuple[Tensor, str]:
        """Resolve ``cfg.t`` and build the diffusion probability matrix.

        When ``cfg.t == "auto"``, integrates over the manifold scaling interval
        ``(1.0, t*)`` from the 1-hop lower bound to the spectral-dimension peak
        ``t*`` searched on ``[1.0, 200.0]`` (falling back to single-scale ``1.0``
        when ``t* <= 1.0``).
        """
        t_low, t_high = parse_diffusion_time_config(cfg.t)
        if t_low == "auto":
            t_star = select_spectral_dimension_peak_t(lamb)
            if t_star > 1.0:
                t_spec: float | tuple[float, float] = (1.0, t_star)
                t_note = f"t=auto(1, {t_star:.4g})"
            else:
                t_spec = t_star
                t_note = f"t=auto({t_star:.4g})"
            self.resolved_diffusion_t = t_spec
            return diffusion_embedding(phi, lamb, psi, t=t_spec), t_note
        if t_low == t_high:
            self.resolved_diffusion_t = t_low
            return diffusion_embedding(phi, lamb, psi, t=t_low), f"t={t_low:g}"
        t_interval = (t_low, t_high)
        self.resolved_diffusion_t = t_interval
        return diffusion_embedding(phi, lamb, psi, t=t_interval), f"t=({t_low:g}, {t_high:g})"

    def _plot_landmark_diffusion_layouts(self, cfg: DefaultConfig) -> None:
        """Visualize landmark probabilities without constructing spectral features."""
        multi = not isinstance(cfg.vis_method, str)
        methods = list(cfg.vis_method) if multi else [cfg.vis_method]
        train_labels = self._training_labels()
        label_metadata = self._training_label_metadata()
        labels = None if train_labels is None else assign_cluster_labels(
            self.cluster_labels.to(self.device), train_labels.to(self.device), n_clusters=self.R_c.shape[0],
            label_type=label_metadata['type'],
        )
        n = self.R_c.shape[0]
        occupied = torch.bincount(self.cluster_labels, minlength=n) > 0
        # Plotting must not change initialization or sampling in subsequent training.
        with isolated_random_state(cfg.seed):
            for method in methods:
                if method not in _DISTANCE_LAYOUT_METHODS and method not in ("ce", "umap"):
                    continue
                if method in _DISTANCE_LAYOUT_METHODS:
                    points = self._fit_landmark_distance_layout(cfg.replace(vis_method=method))
                elif method == "umap":
                    if n < 3:
                        continue
                    points = project_diffusion_umap(self.R_c, cfg)
                else:  # CE is the only remaining supported method.
                    initial = self._diffusion_layout_initialization(cfg.vis_dim, landmarks=True)
                    points = normalize_sampled_layout(initial.float(), _LAYOUT_CALIBRATION_SAMPLES)
                    points = points.requires_grad_(True)
                    sampler = prepare_uniform_batch_sampler(
                        n, max(2, cfg.batch_size), cfg.seed, device=self.device,
                    )

                    def landmark_loss(indices, coordinates):
                        G = diffusion_similarity(self.R_c.index_select(0, indices))
                        return pairwise_ce_loss(G, coordinates)

                    points = self._optimize_layout(
                        points, cfg, stage="landmark",
                        batches=lambda: self._iter_paired_batches(sampler),
                        loss_fn=landmark_loss, report=False,
                    )
                directory = os.path.join(self.output_dir, method) if multi else self.output_dir
                suffix = "_3d" if cfg.vis_dim == 3 else ""
                plot_landmark_embedding(
                    points, labels, occupied, directory,
                    filename=f"diffusion_landmark{suffix}.png",
                    label_metadata=label_metadata, config=cfg,
                )

    def _plot_layout_embedding(
        self, points, labels, output_dir, *, cfg, stage, filename, epoch=None,
        label_metadata=None,
    ) -> None:
        """Draw fitted coordinates without changing the geometry or training state."""
        if epoch is not None and not should_plot_epoch(cfg, epoch):
            return
        if label_metadata is None and stage == 'latent' and self._latent_plot_colorings is not None:
            label_metadata = self._latent_plot_colorings[0][2]
        plot_embedding(
            points, labels, output_dir, epoch, vis_dim=cfg.vis_dim,
            filename=filename, label_metadata=(
                self._training_label_metadata() if label_metadata is None else label_metadata
            ), config=cfg,
        )

    def _export_training_history(
        self, history, cfg, *, series, title, image_filename,
        csv_filename, output_dir=None,
    ) -> None:
        """Render/export training records without changing their fields or statistics."""
        output_dir = self.output_dir if output_dir is None else output_dir
        if cfg.verbose >= 2:
            plot_loss_curve(
                history, output_dir, series=series, filename=image_filename, title=title,
            )
        if cfg.verbose >= 3:
            save_history_csv(history, output_dir, filename=csv_filename)

    def _export_layout_outputs(
        self, points, labels, cfg, *, stage, split='train', history=None, output_dir=None,
    ) -> None:
        """Save fitted/projected coordinates and optional training history."""
        output_dir = self.output_dir if output_dir is None else output_dir
        suffix = "_3d" if cfg.vis_dim == 3 else ""
        if split == 'train':
            image_filename = f"{stage}_train{suffix}.png"
        elif split == 'test':
            if history is not None:
                raise ValueError('Projected layout outputs do not have training history.')
            image_filename = f"{stage}_test{suffix}.png"
        else:
            raise ValueError('Layout output split must be train or test.')
        if cfg.verbose >= 2:
            self._plot_layout_embedding(
                points.detach().cpu(), labels, output_dir, cfg=cfg, stage=stage,
                filename=image_filename,
            )
        if cfg.verbose >= 3:
            def resolve_view_raw(view):
                _, norm_vals, meta, *rest = view
                raw_vals = rest[0] if rest else None
                if raw_vals is not None:
                    return raw_vals
                if norm_vals is not None and isinstance(meta, dict) and (
                    "inverse_map" in meta or "normalization" in meta
                ):
                    return denormalize_labels(norm_vals, meta)
                if norm_vals is None and split == "train" and labels is self._training_labels():
                    return self._training_raw_labels()
                return norm_vals

            if stage == "latent" and self._latent_plot_colorings is not None:
                primary = next(
                    (view for view in self._latent_plot_colorings
                     if view[0] == getattr(cfg, "color_by", None)),
                    self._latent_plot_colorings[0],
                )
                save_embedding_csv(
                    points, resolve_view_raw(primary), output_dir,
                    filename=f"{stage}_{split}_{cfg.vis_method}{suffix}.csv",
                )
                for view in self._latent_plot_colorings:
                    if view[0] is not None:
                        save_embedding_csv(
                            points, resolve_view_raw(view), output_dir,
                            filename=f"{stage}_{split}_{cfg.vis_method}_by_{view[0]}{suffix}.csv",
                        )
            else:
                if split == "train" and labels is self._training_labels() and self._training_raw_labels() is not None:
                    csv_labels = self._training_raw_labels()
                else:
                    csv_labels = labels
                save_embedding_csv(
                    points, csv_labels, output_dir,
                    filename=f"{stage}_{split}_{cfg.vis_method}{suffix}.csv",
                )
        if history is not None:
            self._export_training_history(
                history, cfg, series=[(f"avg_{stage}_loss", "Total Loss")],
                title=f"{stage.capitalize()} training loss",
                image_filename=f"{stage}_training_loss{suffix}.png",
                csv_filename=f"{stage}_training_loss{suffix}.csv", output_dir=output_dir,
            )

    def _fit_umap_layout(
        self, features, cfg, *, stage, labels, output_dir=None, reference: Tensor | None = None,
    ) -> Tensor:
        started = time.time()
        tag = f"[Layout/{stage.capitalize()}]"
        if stage == "diffusion":
            init = self._diffusion_layout_initialization(cfg.vis_dim, method="lmds")
            result = project_diffusion_umap(features, cfg, init=init)
        else:
            result = umap_projection(
                features, n_components=cfg.vis_dim, config=cfg, random_state=cfg.seed,
                **({"return_model": True} if stage == "latent" else {}),
            )
        if stage == "latent":
            result, self._latent_umap_model = result
        points = torch.as_tensor(result, device=self.device, dtype=features.dtype)
        if reference is not None and reference.shape == points.shape:
            points, rot, src_mean, dst_mean = align_layout_orientation(points, reference)
            if stage == "latent":
                self._latent_layout_alignments[cfg.vis_method] = (rot, src_mean, dst_mean)
        self._export_layout_outputs(points, labels, cfg, stage=stage, output_dir=output_dir)
        self._log(
            f"{tag} umap ({cfg.vis_dim}D): shape={tuple(points.shape)}, elapsed={time.time() - started:.2f}s",
            level=1,
            cfg=cfg,
        )
        return points

    def _unfold_layout_init(
        self,
        initial_hi: Tensor,
        cfg: DefaultConfig,
        *,
        stage: str,
        batches,
        loss_fn,
    ) -> Tensor:
        """Unfold a 2D/3D distance layout briefly in (vis_dim + 1)D, then orthogonally project to vis_dim."""
        target_dim = cfg.vis_dim
        unfold_dim = target_dim + 1
        unfold_epochs = min(40, max(10, cfg.layout_epochs // 6))
        points_hi = normalize_sampled_layout(
            initial_hi.detach().float().to(self.device), _LAYOUT_CALIBRATION_SAMPLES,
        ).requires_grad_(True)
        unfold_cfg = cfg.replace(vis_dim=unfold_dim, layout_epochs=unfold_epochs)
        points_hi = self._optimize_layout(
            points_hi, unfold_cfg, stage=stage, batches=batches, loss_fn=loss_fn, report=False,
        )
        with torch.no_grad():
            centered = points_hi.double() - points_hi.double().mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            projected = (centered @ vh[:target_dim].T).to(dtype=points_hi.dtype)
            return normalize_sampled_layout(projected, _LAYOUT_CALIBRATION_SAMPLES)

    def _optimize_layout(
        self, points, cfg, *, stage, batches, loss_fn,
        labels=None, optimizer=None, report=True, output_dir=None, reference: Tensor | None = None,
    ) -> Tensor:
        """Optimize per-pair mean losses and report pair-weighted epoch statistics."""
        output_dir = self.output_dir if output_dir is None else output_dir
        self._validate_int(cfg.layout_epochs, 'layout_epochs', minimum=0)
        if reference is not None and reference.shape == points.shape:
            with torch.no_grad():
                aligned_init, _, _, _ = align_layout_orientation(points, reference)
                points.copy_(aligned_init)
        suffix = "_3d" if cfg.vis_dim == 3 else ""
        if report and should_plot_epoch(cfg, 0):
            self._plot_layout_embedding(
                points.detach().cpu(), labels, output_dir, cfg=cfg, stage=stage, epoch=0,
                filename=f"{stage}_epoch_000{suffix}.png",
            )
        if cfg.layout_epochs == 0:
            points = points.detach()
            if not bool(torch.isfinite(points).all()):
                raise FloatingPointError(f"Non-finite {stage} layout initialization.")
            self._log(f"[Layout/{stage.capitalize()}] {cfg.vis_method} init only (epochs=0)", level=1, cfg=cfg)
            if report:
                self._export_layout_outputs(points, labels, cfg, stage=stage, output_dir=output_dir)
            return points
        if optimizer is None:
            optimizer = self._build_optimizer([points], lr=cfg.layout_lr)
        scheduler = build_scheduler(optimizer, "cosine", total_epochs=cfg.layout_epochs)
        # A private device-local generator leaves global RNG streams intact.
        monitor_indices = self._sample_monitor_indices(len(points), cfg.seed, device=points.device)
        history = []
        tag = f"[Layout/{stage.capitalize()}]"
        epochs = _TrainingProgress(
            range(1, cfg.layout_epochs + 1), desc=f"{stage.capitalize()} {cfg.vis_method}",
            unit="epoch", dynamic_ncols=True, disable=cfg.verbose == 0,
        ) if report else range(1, cfg.layout_epochs + 1)
        started = time.time()
        for epoch in epochs:
            total_loss = torch.zeros((), device=points.device, dtype=points.dtype)
            pair_count = 0
            optimizer.zero_grad(set_to_none=True)
            for batch_indices in batches():
                indices = torch.as_tensor(batch_indices, device=points.device, dtype=torch.long)
                if len(indices) < 2:
                    continue
                loss = loss_fn(indices, points[indices])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite {stage} layout loss; update aborted.")
                loss.backward()
                n_pairs = len(indices) * (len(indices) - 1) // 2
                if report:
                    total_loss.add_(loss.detach(), alpha=n_pairs)
                pair_count += n_pairs
            if pair_count > 0:
                if points.grad is None or not bool(torch.isfinite(points.grad).all()):
                    raise FloatingPointError(f"Non-finite {stage} layout gradient; update aborted.")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                points.sub_(points.mean(dim=0))
            lr = float(optimizer.param_groups[0]["lr"])
            # Re-evaluate the unchanged objective AFTER all epoch updates.
            with torch.no_grad():
                monitor_loss = float(loss_fn(monitor_indices, points[monitor_indices]).detach().cpu())
            if not torch.isfinite(torch.as_tensor(monitor_loss, dtype=torch.float64, device='cpu')):
                raise FloatingPointError(f"Non-finite {stage} layout monitor loss at epoch {epoch}.")
            scheduler.step(monitor_loss)
            next_lr = float(optimizer.param_groups[0]["lr"])
            if not report:
                continue
            duration = time.time() - started
            average_loss = float((total_loss / max(pair_count, 1)).detach().cpu())
            record = {"epoch": float(epoch), f"avg_{stage}_loss": average_loss,
                      "elapsed_sec": duration, "lr": lr, "next_lr": next_lr,
                      "monitor_loss": monitor_loss}
            postfix = {"loss": f"{average_loss:.4g}", "lr": f"{lr:.1e}",
                       "monitor": f"{monitor_loss:.4g}"}
            history.append(record)
            epochs.set_postfix(postfix, refresh=False)
            if should_plot_epoch(cfg, epoch):
                self._plot_layout_embedding(
                    points, labels, output_dir, cfg=cfg, stage=stage, epoch=epoch,
                    filename=f"{stage}_epoch_{epoch:03d}{suffix}.png",
                )
        points = points.detach()
        if reference is not None and reference.shape == points.shape:
            points, _, _, _ = align_layout_orientation(points, reference)
        if report:
            self._export_layout_outputs(points, labels, cfg, stage=stage, history=history, output_dir=output_dir)
            final_loss = history[-1][f"avg_{stage}_loss"] if history else 0.0
            self._log(
                f"{tag} {cfg.vis_method} ({cfg.vis_dim}D, {cfg.layout_epochs}ep): "
                f"shape={tuple(points.shape)}, loss={final_loss:.4g}, elapsed={time.time() - started:.2f}s",
                level=1,
                cfg=cfg,
            )
        return points

    def _resolve_layout_reference(
        self,
        stage: str,
        method: str,
        results: dict[str, Tensor],
        first_method: str,
        vis_dim: int,
        n_samples: int,
    ) -> Tensor | None:
        """Select a same-shape reference layout for orthogonal orientation alignment."""
        expected = (n_samples, vis_dim)
        candidates: list[Tensor | None] = []
        if stage == "latent":
            candidates.append(self.diffusion_layouts.get(method))
            candidates.append(self.Y_diffusion)
        if method != first_method:
            candidates.append(results.get(first_method))
        for ref in candidates:
            if ref is not None and tuple(ref.shape) == expected:
                return ref
        return None

    def _fit_layout_methods(self, stage, cfg, latent=None, labels=None) -> LayoutResult:
        """Restore fitted state if any method in a layout call fails."""
        previous = self.__dict__.copy()
        for name in ('_diffusion_layout_initializations', '_distance_layout_initializations',
                     '_distance_landmark_layouts', '_latent_layout_alignments'):
            setattr(self, name, dict(getattr(self, name)))
        try:
            if stage == 'latent':
                self._parametric_latent_models = {}
                self._latent_layout_alignments = {}
            methods = cfg.vis_method
            multi = not isinstance(methods, str)
            methods = list(methods) if multi else [methods]
            if not methods or len(set(methods)) != len(methods) or any(
                m not in ('ce', 'umap') and m not in _DISTANCE_LAYOUT_METHODS
                for m in methods
            ):
                raise ValueError('vis_method must contain unique supported layout methods.')
            n_samples = len(latent) if stage == 'latent' and latent is not None else len(self._training_inputs())
            results, states = {}, {}
            for method in methods:
                method_cfg = cfg.replace(vis_method=method)
                output_dir = os.path.join(self.output_dir, method) if multi else self.output_dir
                if multi:
                    os.makedirs(output_dir, exist_ok=True)
                reference = self._resolve_layout_reference(
                    stage, method, results, methods[0], method_cfg.vis_dim, n_samples,
                )
                with isolated_random_state(method_cfg.seed):
                    if stage == 'diffusion':
                        result = self._fit_diffusion_layout_single(
                            config=method_cfg, output_dir=output_dir, reference=reference,
                        )
                    else:
                        self._latent_umap_model = None
                        result = self._fit_latent_layout_single(
                            latent, labels=labels, config=method_cfg,
                            output_dir=output_dir, reference=reference,
                        )
                        states[method] = (method_cfg, self._latent_umap_model)
                results[method] = result
            setattr(self, 'Y_' + stage, results[methods[0]])
            setattr(self, stage + '_layouts', results)
            if stage == 'latent':
                self._latent_layout_states = states
                self._latent_layout_multi = multi
                colorings = self._latent_plot_colorings
                self._latent_label_metadata = next(
                    (view[2] for view in colorings if view[0] == getattr(cfg, 'color_by', None)),
                    colorings[0][2],
                )
            return results if multi else results[methods[0]]
        except BaseException:
            self.__dict__ = previous
            raise

    def fit_diffusion_layout(self, config: DefaultConfig | None = None, **kwargs: Any) -> LayoutResult:
        """Fit diffusion coordinates; return a Tensor or a mapping for multiple methods."""
        cfg = self._resolve_config(config, kwargs, stage='layout')
        return self._fit_layout_methods('diffusion', cfg)

    def _fit_diffusion_layout_single(
        self,
        config: DefaultConfig,
        *,
        output_dir: str | None = None,
        reference: Tensor | None = None,
    ) -> Tensor:
        cfg = config
        self._require_prepared_diffusion(cfg, "fit_diffusion_layout()")

        train_labels = self._training_labels()
        if cfg.vis_method == "umap":
            self.Y_diffusion = self._fit_umap_layout(
                self._diffusion_probability_source(), cfg, stage="diffusion",
                labels=train_labels, output_dir=output_dir, reference=reference,
            )
            return self.Y_diffusion

        train_batch_sampler = self._build_batch_sampler(cfg)

        features = self.kernel_features
        if features is None:
            features = self._training_inputs()
        initial = self._diffusion_layout_initialization(cfg.vis_dim, method=cfg.vis_method)
        if cfg.vis_method == "ce":
            y_init = normalize_sampled_layout(initial.float(), _LAYOUT_CALIBRATION_SAMPLES)
            scale_factor, distance_floor = 1.0, None
        else:
            y_init, scale_factor, distance_floor = self._prepare_distance_layout(
                features, distance_getter=self._training_diffusion_distances,
                output_dim=cfg.vis_dim, sample_size=_LAYOUT_CALIBRATION_SAMPLES,
                initial_coordinates=initial,
                log_prefix=f"Diffusion/{cfg.vis_method}",
            )
        self.Y_diffusion = y_init.clone().detach().to(self.device).requires_grad_(True)

        def batch_loss(indices, points):
            if cfg.vis_method == "ce":
                G = diffusion_similarity(self._training_diffusion_probabilities(indices))
                return pairwise_ce_loss(G, points)
            return pairwise_distance_loss(
                None, points, cfg.vis_method, 1e-6,
                target_distances=self._training_diffusion_distances(indices) * scale_factor,
                distance_floor=distance_floor,
                lmds_tau=cfg.lmds_tau,
            )

        if (
            cfg.vis_dim in (2, 3)
            and cfg.layout_epochs >= 10
            and cfg.vis_method in _DISTANCE_LAYOUT_METHODS
            and len(self.Y_diffusion) >= cfg.vis_dim + 2
        ):
            initial_hi = self._diffusion_layout_initialization(cfg.vis_dim + 1, method=cfg.vis_method)
            unfolded = self._unfold_layout_init(
                initial_hi, cfg, stage="diffusion",
                batches=lambda: self._iter_paired_batches(train_batch_sampler),
                loss_fn=batch_loss,
            )
            self.Y_diffusion = unfolded.detach().to(self.device).requires_grad_(True)

        self.Y_diffusion = self._optimize_layout(
            self.Y_diffusion, cfg, stage="diffusion", labels=train_labels, output_dir=output_dir,
            batches=lambda: self._iter_paired_batches(train_batch_sampler),
            loss_fn=batch_loss, reference=reference,
        )
        return self.Y_diffusion

    def train_transformer(
        self,
        config: DefaultConfig | None = None,
        **kwargs: Any,
    ) -> list[dict[str, float]]:
        cfg = self._resolve_config(config, kwargs, stage='transformer')
        with isolated_random_state(cfg.seed):
            return self._train_transformer(cfg)

    def _train_transformer(self, cfg: DefaultConfig) -> list[dict[str, float]]:
        suffix = "_3d" if cfg.vis_dim == 3 else ""
        training_inputs = self._training_inputs()
        self._require_prepared_diffusion(cfg, "train_transformer()")

        train_batch_sampler = self._build_transformer_batch_sampler(cfg)
        transformer_model = self._build_transformer_model(cfg)
        self._reset_latent_layout()
        data_var = self._compute_data_variance(training_inputs)
        # Fixed training-only monitor; a private generator preserves batch/dropout RNG.
        monitor_indices = self._sample_monitor_indices(len(training_inputs), cfg.seed)
        monitor_inputs = training_inputs.index_select(0, monitor_indices)
        raw_monitor_distances = self._training_diffusion_distances(monitor_indices)
        inv_diff_dist_scale = self._compute_diffusion_distance_scale(raw_monitor_distances)
        monitor_targets = raw_monitor_distances * inv_diff_dist_scale

        transformer_model.train()
        decay_params, no_decay_params = [], []
        for name, param in transformer_model.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim < 2
                or name.endswith(".bias")
                or "position_embedding" in name
                or "pool_query" in name
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        param_groups = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": 1e-3})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
        optimizer = self._build_optimizer(
            param_groups,
            lr=cfg.transformer_lr,
            weight_decay=1e-3,
            adamw=True,
        )
        scheduler = build_scheduler(optimizer, "warmup_cosine", total_epochs=cfg.transformer_epochs)
        epoch_pbar = _TrainingProgress(
            range(1, cfg.transformer_epochs + 1),
            desc="Transformer",
            unit="epoch",
            dynamic_ncols=True,
            disable=cfg.verbose == 0,
        )
        start_time = time.time()
        history: list[dict[str, float]] = []
        best_monitor_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, Tensor] | None = None
        self._validate_fitted_diffusion(cfg)

        for epoch in epoch_pbar:
            epoch_loss_sums = torch.zeros(2, device=self.device, dtype=torch.float32)
            sample_count = 0
            pair_count = 0
            last_lr = float(optimizer.param_groups[0]["lr"])
            for batch_indices in self._iter_paired_batches(train_batch_sampler):
                indices = torch.as_tensor(batch_indices, device=self.device, dtype=torch.long)
                if len(indices) < 2 and cfg.recon_weight == 0:
                    continue
                batch_inputs = training_inputs.index_select(0, indices)
                target_distances = (
                    self._training_diffusion_distances(indices, validate_state=False) * inv_diff_dist_scale
                )

                optimizer.zero_grad(set_to_none=True)
                transformer_batch_loss, transformer_loss_dict = self._compute_transformer_batch_loss(
                    transformer_model, batch_inputs, target_distances, cfg, data_var=data_var,
                )

                transformer_batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    transformer_model.parameters(), max_norm=1.0, error_if_nonfinite=True,
                )
                last_lr = float(optimizer.param_groups[0]["lr"])
                optimizer.step()

                n_samples = len(indices)
                n_pairs = n_samples * (n_samples - 1) // 2
                epoch_loss_sums[0].add_(transformer_loss_dict["transformer_structure_loss"].to(torch.float32), alpha=n_pairs)
                epoch_loss_sums[1].add_(transformer_loss_dict["transformer_recon_loss"].to(torch.float32), alpha=n_samples)
                sample_count += n_samples
                pair_count += n_pairs

            monitor_total, monitor_structure, monitor_recon = self._evaluate_transformer_monitor(
                transformer_model, monitor_inputs, monitor_targets, cfg, data_var=data_var,
            )
            if monitor_total < best_monitor_loss:
                best_monitor_loss = monitor_total
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in transformer_model.state_dict().items()}
            scheduler.step(monitor_total)
            next_lr = float(optimizer.param_groups[0]["lr"])

            duration = time.time() - start_time
            # Aggregate only the samples and within-batch pairs used this epoch.
            avg_structure = epoch_loss_sums[0] / max(pair_count, 1)
            avg_recon = epoch_loss_sums[1] / max(sample_count, 1)
            avg_total = cfg.structure_weight * avg_structure + cfg.recon_weight * avg_recon
            epoch_metrics = torch.stack((avg_total, avg_structure, avg_recon)).detach().cpu()
            if not bool(torch.isfinite(epoch_metrics).all()):
                raise FloatingPointError("Non-finite transformer loss detected.")
            (
                avg_transformer_loss,
                avg_structure_loss,
                avg_recon_loss,
            ) = epoch_metrics.tolist()
            epoch_pbar.set_postfix(
                {
                    "L": f"{avg_transformer_loss:.4g}",
                    "S": f"{avg_structure_loss:.4g}",
                    "R": f"{avg_recon_loss:.4g}",
                    "lr": f"{last_lr:.1e}",
                    "M": f"{monitor_total:.4g}",
                },
                refresh=False,
            )

            history.append(
                {
                    "epoch": float(epoch),
                    "transformer_loss": avg_transformer_loss,
                    "transformer_structure_loss": avg_structure_loss,
                    "transformer_recon_loss": avg_recon_loss,
                    "transformer_lr": last_lr,
                    "transformer_next_lr": next_lr,
                    "transformer_monitor_loss": monitor_total,
                    "transformer_monitor_structure_loss": monitor_structure,
                    "transformer_monitor_recon_loss": monitor_recon,
                    "elapsed_sec": duration,
                }
            )

        if best_state is not None and best_epoch < cfg.transformer_epochs:
            transformer_model.load_state_dict(best_state)

        self._export_training_history(
            history, cfg,
            series=[("transformer_loss", "Total Loss"),
                    ("transformer_structure_loss", "Structure Loss"),
                    ("transformer_recon_loss", "Recon Loss")],
            title="Transformer training loss",
            image_filename=f"transformer_training_loss{suffix}.png",
            csv_filename=f"transformer_training_loss{suffix}.csv",
        )

        self._log(
            f"[Autoencoder] done: samples={len(training_inputs)}, "
            f"best_epoch={best_epoch}/{cfg.transformer_epochs} "
            f"(monitor={best_monitor_loss:.4g}), elapsed={time.time() - start_time:.2f}s",
            level=1,
            cfg=cfg,
        )
        return history


    def _normalize_layout_labels(self, labels, n_points, metadata):
        """Normalize raw aligned labels using the prepared/fitted display vocabulary."""
        if (not isinstance(labels, Tensor) or labels.ndim != 1 or len(labels) != n_points
                or labels.is_complex() or not torch.isfinite(labels).all()):
            raise ValueError('Color labels must have one finite real value per latent sample.')
        if not n_points:
            return labels.to(self.device), metadata
        values, resolved = normalize_labels(
            labels, label_type=metadata['type'] if metadata.get('n_unique', 0) else 'auto',
            label_map=metadata.get('label_map'), normalization=metadata.get('normalization'),
        )
        if 'color_by' in metadata:
            resolved['color_by'] = metadata['color_by']
        return values.to(self.device), resolved

    @contextmanager
    def _layout_color_context(self, labels, n_points, *, split, colorings=None, source=None):
        """Scope color views and commit their source only after a successful layout fit."""
        if colorings is None and self._latent_plot_colorings is not None:
            yield labels
            return
        if colorings is None:
            metadata = (self._latent_label_metadata if split == 'test' and self._latent_label_metadata is not None
                        else self._training_label_metadata())
            source = 'default' if labels is None else 'custom'
            if labels is not None:
                raw_labels = labels.detach()
                labels, metadata = self._normalize_layout_labels(labels, n_points, metadata)
            else:
                raw_labels = self._training_raw_labels() if split == 'train' else None
            colorings = [(None, labels, metadata, raw_labels)]
        for _, values, _, *rest in colorings:
            if values is not None and (values.ndim != 1 or len(values) != n_points):
                raise ValueError('Color labels must have one value per latent sample.')
            raw_values = rest[0] if rest else None
            if raw_values is not None and (raw_values.ndim != 1 or len(raw_values) != n_points):
                raise ValueError('Color labels must have one value per latent sample.')
        previous = self._latent_plot_colorings
        self._latent_plot_colorings = colorings
        try:
            yield colorings[0][1]
            if split == 'train':
                self._latent_label_source = source or self._latent_label_metadata['color_by']
        finally:
            self._latent_plot_colorings = previous

    def _rebind_layout_label_metadata(self) -> None:
        """Rebind default colors to current inputs; keep explicit label mappings."""
        if self._latent_label_source == 'default':
            self._latent_label_metadata = self.label_metadata

    def fit_latent_layout(
        self, latent: Tensor, labels: Tensor | None = None,
        config: DefaultConfig | None = None, **kwargs: Any,
    ) -> LayoutResult:
        """Fit latent coordinates; explicit labels are raw values aligned with latent rows."""
        cfg = self._resolve_config(config, kwargs, stage='layout')
        with self._layout_color_context(labels, len(latent), split='train') as plot_labels:
            return self._fit_layout_methods('latent', cfg, latent, plot_labels)

    def _fit_parametric_latent_layout(
        self, latent, cfg, *, labels=None, output_dir=None, reference: Tensor | None = None,
    ):
        """Fit a pointwise projection using training latents only; never update the encoder."""
        self._validate_int(cfg.layout_epochs, 'layout_epochs', minimum=1)
        self._validate_int(cfg.batch_size, 'batch_size', minimum=2)
        eval_batch_size = self._validate_int(cfg.resolved_eval_batch_size, 'eval_batch_size')
        if len(latent) < 2 or not torch.isfinite(latent).all():
            raise ValueError('Parametric layout requires at least two finite training latent samples.')
        hidden = resolve_hidden_dims(latent.shape[1], cfg.parametric_hidden_dims)
        if cfg.vis_method == 'umap':
            from .parametric_umap.parametric_umap import VendoredParametricUMAP
            neighbors, min_dist = _resolve_umap_params(len(latent), None, None, cfg)
            model = VendoredParametricUMAP(latent.shape[1], hidden, cfg.vis_dim, self.device)
            def snapshot(projection, epoch):
                if should_plot_epoch(cfg, epoch):
                    suffix = '_3d' if cfg.vis_dim == 3 else ''
                    snap = projection.transform(latent, eval_batch_size, output_device=self.device)
                    if reference is not None and reference.shape == snap.shape:
                        snap, _, _, _ = align_layout_orientation(snap, reference)
                    self._plot_layout_embedding(
                        snap.cpu(), labels,
                        output_dir or self.output_dir, cfg=cfg, stage='latent',
                        epoch=epoch, filename=f'latent_epoch_{epoch:03d}{suffix}.png',
                    )

            started_umap = time.time()
            has_snapshots = any(should_plot_epoch(cfg, ep) for ep in range(0, cfg.layout_epochs + 1))
            points = model.fit(
                latent, cfg, neighbors, min_dist, output_device=self.device,
                epoch_callback=snapshot if has_snapshots else None,
                logger=NullLogger(),
            )
            self._log(
                f'[Layout/Latent] umap ({cfg.vis_dim}D, parametric): shape={tuple(points.shape)}, '
                f'steps={model.training_budget["total_steps"]}, elapsed={time.time() - started_umap:.2f}s',
                level=1,
                cfg=cfg,
            )
            if reference is not None and reference.shape == points.shape:
                points, rot, src_mean, dst_mean = align_layout_orientation(points, reference)
                self._latent_layout_alignments[cfg.vis_method] = (rot, src_mean, dst_mean)
            self._parametric_latent_models[cfg.vis_method] = model
            self._export_layout_outputs(points, labels, cfg, stage='latent',
                                        history=model.history, output_dir=output_dir)
            return points

        latent = latent.detach().float()
        generator = self._make_private_generator(cfg.seed, 2)
        scale_ids = torch.randperm(len(latent), generator=generator, device=self.device)[
            :min(len(latent), _LAYOUT_CALIBRATION_SAMPLES)].to(self.device)
        target_mean = float(torch.pdist(latent[scale_ids].double()).mean())
        target_scale = 1. / target_mean if target_mean > 0 else 1.
        floor = 1e-3
        loss_parameters = self._prepare_layout_loss_parameters(
            latent, cfg, target_scale, stage='latent', output_dir=output_dir)

        def _calibrate_output(net: LatentProjectionMLP) -> None:
            with torch.no_grad():
                net.output_mean.zero_()
                net.output_scale.fill_(1.0)
                initial = net(latent[scale_ids])
                net.output_mean.copy_(initial.mean(0))
                mean_distance = float(torch.pdist(initial.double()).mean())
                if mean_distance > 0:
                    net.output_scale.fill_(1. / mean_distance)
                if not torch.isfinite(net(latent[scale_ids])).all():
                    raise FloatingPointError('Parametric layout initialization cannot be represented in FP32.')

        def _build_pca_mlp(out_dim: int) -> LatentProjectionMLP:
            net = LatentProjectionMLP(latent.shape[1], hidden, out_dim).to(self.device)
            with torch.no_grad():
                net.input_mean.copy_(latent.mean(0))
                net.input_scale.fill_(target_scale)
                net.init_pca_residual(latent)
            _calibrate_output(net)
            return net

        model = _build_pca_mlp(cfg.vis_dim)
        if (
            cfg.vis_dim in (2, 3)
            and cfg.layout_epochs >= 10
            and cfg.vis_method in _DISTANCE_LAYOUT_METHODS
            and len(latent) >= cfg.vis_dim + 2
            and latent.shape[1] >= cfg.vis_dim + 1
        ):
            unfold_epochs = min(40, max(10, cfg.layout_epochs // 6))
            model_hi = _build_pca_mlp(cfg.vis_dim + 1)
            unfold_opt = self._build_optimizer(model_hi.parameters(), lr=cfg.parametric_lr)
            unfold_sched = build_scheduler(unfold_opt, "warmup_cosine", total_epochs=unfold_epochs)
            unfold_sampler = self._build_batch_sampler(cfg)
            for _ in range(unfold_epochs):
                model_hi.train()
                for rows in self._iter_paired_batches(unfold_sampler):
                    if len(rows) < 2:
                        continue
                    indices = torch.as_tensor(rows, device=self.device, dtype=torch.long)
                    unfold_opt.zero_grad(set_to_none=True)
                    loss_hi = pairwise_distance_loss(
                        latent[indices] * target_scale,
                        model_hi(latent[indices]),
                        cfg.vis_method,
                        distance_floor=floor,
                        lmds_tau=cfg.lmds_tau,
                        **loss_parameters,
                    )
                    if not torch.isfinite(loss_hi):
                        raise FloatingPointError('Non-finite parametric unfold loss; update aborted.')
                    loss_hi.backward()
                    torch.nn.utils.clip_grad_norm_(model_hi.parameters(), 1., error_if_nonfinite=True)
                    unfold_opt.step()
                if unfold_sched is not None:
                    unfold_sched.step()
            with torch.no_grad():
                pts_hi = model_hi.transform(latent, eval_batch_size, output_device=self.device).double()
                centered_hi = pts_hi - pts_hi.mean(dim=0, keepdim=True)
                _, _, vh = torch.linalg.svd(centered_hi, full_matrices=False)
                proj = vh[:cfg.vis_dim].clone()
                pivot = proj.abs().argmax(dim=1)
                signs = torch.where(proj[torch.arange(cfg.vis_dim, device=proj.device), pivot] < 0, -1.0, 1.0)
                proj = proj * signs[:, None]
            model.init_from_projection(model_hi, proj)
            _calibrate_output(model)
            del model_hi, unfold_opt, unfold_sched

        model.loss_parameters = dict(target_scale=target_scale, distance_floor=floor, **loss_parameters)

        def plot_snapshot(epoch_idx: int) -> None:
            suffix = '_3d' if cfg.vis_dim == 3 else ''
            snap = model.transform(latent, eval_batch_size, output_device=self.device)
            if reference is not None and reference.shape == snap.shape:
                snap, _, _, _ = align_layout_orientation(snap, reference)
            self._plot_layout_embedding(
                snap.cpu(), labels, output_dir or self.output_dir, cfg=cfg, stage='latent',
                epoch=epoch_idx, filename=f'latent_epoch_{epoch_idx:03d}{suffix}.png',
            )

        if should_plot_epoch(cfg, 0):
            plot_snapshot(0)

        def loss_fn(indices):
            targets = latent[indices] * target_scale
            points = (
                model.transform(latent[indices], eval_batch_size)
                if not torch.is_grad_enabled() and len(indices) > eval_batch_size
                else model(latent[indices])
            )
            if cfg.vis_method == 'ce':
                affinities = latent_ce_affinities(targets, loss_parameters["ce_sigma"])
                return pairwise_ce_loss(affinities, points)
            return pairwise_distance_loss(targets, points, cfg.vis_method,
                                          distance_floor=floor,
                                          lmds_tau=cfg.lmds_tau,
                                          **loss_parameters)

        optimizer = self._build_optimizer(model.parameters(), lr=cfg.parametric_lr)
        scheduler = build_scheduler(optimizer, "warmup_cosine", total_epochs=cfg.layout_epochs)
        monitor = self._sample_monitor_indices(len(latent), cfg.seed, generator=generator)
        sampler = self._build_batch_sampler(cfg)
        history, started = [], time.time()
        best_monitor = float('inf')
        best_state = None
        progress = _TrainingProgress(range(1, cfg.layout_epochs + 1),
                                     desc=f'Parametric {cfg.vis_method} ({cfg.vis_dim}D)', unit='epoch',
                                     disable=cfg.verbose == 0, dynamic_ncols=True)
        for epoch in progress:
            model.train()
            total, pairs = 0., 0
            lr = float(optimizer.param_groups[0]['lr'])
            for rows in self._iter_paired_batches(sampler):
                if len(rows) < 2:
                    continue
                indices = torch.as_tensor(rows, device=self.device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(indices)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite parametric layout loss; update aborted.')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                count = len(rows) * (len(rows) - 1) // 2
                total += float(loss.detach()) * count
                pairs += count
            model.eval()
            with torch.no_grad():
                monitor_loss = loss_fn(monitor)
            if not torch.isfinite(monitor_loss):
                raise FloatingPointError('Non-finite parametric layout monitor loss.')
            monitored = float(monitor_loss)
            if monitored < best_monitor:
                best_monitor = monitored
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            scheduler.step(monitored)
            history.append(dict(epoch=float(epoch), avg_latent_loss=total / max(pairs, 1),
                                monitor_loss=monitored, lr=lr,
                                next_lr=float(optimizer.param_groups[0]['lr']),
                                elapsed_sec=time.time() - started))
            progress.set_postfix(loss=f'{history[-1]["avg_latent_loss"]:.4g}', lr=f'{lr:.1e}',
                                 monitor=f'{monitored:.4g}',
                                 refresh=False)
            if should_plot_epoch(cfg, epoch):
                plot_snapshot(epoch)
        if best_state is not None:
            model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()}, strict=True)
        raw_points = model.transform(latent, eval_batch_size, output_device=self.device)
        shift = raw_points.double().mean(dim=0).to(
            device=model.output_mean.device, dtype=model.output_mean.dtype,
        )
        with torch.no_grad():
            model.output_mean.add_(shift / model.output_scale)
        points = model.transform(latent, eval_batch_size, output_device=self.device)
        if reference is not None and reference.shape == points.shape:
            points, rot, src_mean, dst_mean = align_layout_orientation(points, reference)
            self._latent_layout_alignments[cfg.vis_method] = (rot, src_mean, dst_mean)
        self._parametric_latent_models[cfg.vis_method] = model
        self._export_layout_outputs(points, labels, cfg, stage='latent', history=history, output_dir=output_dir)
        self._log(
            f'[Layout/Latent] {cfg.vis_method} ({cfg.vis_dim}D, {cfg.layout_epochs}ep, parametric): '
            f'shape={tuple(points.shape)}, best_monitor={best_monitor:.4g}, elapsed={time.time() - started:.2f}s',
            level=1,
            cfg=cfg,
        )
        return points

    def _fit_latent_layout_single(
        self,
        latent: Tensor,
        config: DefaultConfig,
        labels: Tensor | None = None,
        *,
        output_dir: str | None = None,
        reference: Tensor | None = None,
    ) -> Tensor:
        cfg = config
        if self.transformer_model is None:
            raise RuntimeError("Call train_transformer() before fit_latent_layout().")

        train_latent = latent.detach().to(self.device)
        if train_latent.dim() != 2:
            raise ValueError("Training latent must have shape (n_samples, latent_dim).")
        if train_latent.shape[0] != self._training_inputs().shape[0]:
            raise ValueError(
                "Training latent must contain one row per training sample. "
                "Use transform_latent_layout() for new samples."
            )
        plot_labels = labels if labels is not None else self._training_labels()
        if cfg.parametric_latent_layout:
            self.latent_layout_reference = None
            self.Y_latent = self._fit_parametric_latent_layout(
                train_latent, cfg, labels=plot_labels, output_dir=output_dir, reference=reference)
            return self.Y_latent
        if cfg.vis_method != "umap":
            train_batch_sampler = self._build_batch_sampler(cfg)
        self.latent_layout_reference = train_latent.clone()

        if cfg.vis_method == "umap":
            self.Y_latent = self._fit_umap_layout(
                train_latent.detach().cpu(), cfg, stage="latent",
                labels=plot_labels, output_dir=output_dir, reference=reference,
            )
            return self.Y_latent

        y_init, scale_factor, distance_floor = self._prepare_distance_layout(
            train_latent,
            distance_getter=lambda idx: torch.cdist(train_latent[idx], train_latent[idx]),
            output_dim=cfg.vis_dim, sample_size=_LAYOUT_CALIBRATION_SAMPLES,
            log_prefix=f"Latent/{cfg.vis_method}",
        )
        self.Y_latent = y_init.clone().detach().to(self.device).requires_grad_(True)

        loss_parameters = self._prepare_layout_loss_parameters(
            train_latent, cfg, scale_factor, stage="latent", output_dir=output_dir,
        )
        def batch_loss(indices, points):
            if cfg.vis_method == "ce":
                # Fix the latent distance scale and local bandwidth once; batch membership never sets bandwidth.
                target = train_latent[indices] * scale_factor
                G = latent_ce_affinities(target, loss_parameters["ce_sigma"])
                return pairwise_ce_loss(G, points)
            return pairwise_distance_loss(
                train_latent[indices] * scale_factor, points, cfg.vis_method, 1e-6,
                distance_floor=distance_floor, lmds_tau=cfg.lmds_tau,
                **loss_parameters,
            )

        if (
            cfg.vis_dim in (2, 3)
            and cfg.layout_epochs >= 10
            and cfg.vis_method in _DISTANCE_LAYOUT_METHODS
            and len(self.Y_latent) >= cfg.vis_dim + 2
            and train_latent.shape[1] >= cfg.vis_dim + 1
        ):
            unfold_dim = cfg.vis_dim + 1
            with torch.no_grad():
                centered_z = train_latent.double() - train_latent.double().mean(dim=0, keepdim=True)
                _, _, vh = torch.linalg.svd(centered_z, full_matrices=False)
                initial_hi = (centered_z @ vh[:unfold_dim].T).to(dtype=train_latent.dtype)
            unfolded = self._unfold_layout_init(
                initial_hi, cfg, stage="latent",
                batches=lambda: self._iter_paired_batches(train_batch_sampler),
                loss_fn=batch_loss,
            )
            self.Y_latent = unfolded.detach().to(self.device).requires_grad_(True)

        self.Y_latent = self._optimize_layout(
            self.Y_latent, cfg, stage="latent", labels=plot_labels, output_dir=output_dir,
            batches=lambda: self._iter_paired_batches(train_batch_sampler),
            loss_fn=batch_loss, reference=reference,
        )
        return self.Y_latent

    def transform_latent_layout(
        self, latent: Tensor, labels: Tensor | None = None,
        config: DefaultConfig | None = None, **kwargs: Any,
    ) -> LayoutResult:
        """Project queries; explicit labels are raw values in the fitted display label space."""
        states = self._latent_layout_states
        if not states:
            self._resolve_config(config, kwargs)
            raise RuntimeError("Call fit_latent_layout() before transform_latent_layout().")
        fitted_methods = tuple(states)
        fitted_cfg = next(iter(states.values()))[0]
        base_cfg = fitted_cfg.replace(
            vis_method=fitted_methods if self._latent_layout_multi else fitted_methods[0],
        ) if config is None else config
        requested = self._resolve_config(base_cfg, kwargs)
        self._validate_int(requested.test_projection_k, 'test_projection_k')
        methods = ((requested.vis_method,) if isinstance(requested.vis_method, str)
                   else tuple(requested.vis_method))
        if methods != fitted_methods:
            raise ValueError("vis_method must match the fitted latent layout methods; "
                             "call fit_latent_layout() to change methods.")
        if requested.vis_dim != fitted_cfg.vis_dim:
            raise ValueError("vis_dim must match the fitted latent layout dimension; "
                             "call fit_latent_layout() to change dimension.")
        if requested.parametric_latent_layout != fitted_cfg.parametric_latent_layout:
            raise ValueError('parametric_latent_layout must match the fitted layout; '
                             'call fit_latent_layout() to change projection mode.')
        if requested.parametric_latent_layout:
            for projection in self._parametric_latent_models.values():
                if resolve_hidden_dims(projection.input_dim, requested.parametric_hidden_dims) != projection.hidden_dims:
                    raise ValueError('parametric_hidden_dims must match the fitted network; '
                                     'call fit_latent_layout() to change hidden layers.')
        results = {}
        with self._layout_color_context(labels, len(latent), split='test') as plot_labels:
            for method, (fitted_cfg, model) in states.items():
                cfg = requested.replace(vis_method=method)
                output_dir = os.path.join(self.output_dir, method) if self._latent_layout_multi else self.output_dir
                if self._latent_layout_multi:
                    os.makedirs(output_dir, exist_ok=True)
                results[method] = self._transform_latent_layout_single(
                    latent, labels=plot_labels, config=cfg,
                    fitted_state=(self.latent_layouts[method], model), output_dir=output_dir)
        return results if self._latent_layout_multi else next(iter(results.values()))

    def _transform_latent_layout_single(
        self,
        latent: Tensor,
        config: DefaultConfig,
        labels: Tensor | None = None,
        *,
        fitted_state: tuple[Tensor, Any],
        output_dir: str | None = None,
    ) -> torch.Tensor:
        """Project new latent samples into the fitted training layout by KNN interpolation."""
        cfg = config
        output_dir = self.output_dir if output_dir is None else output_dir
        started = time.time()
        layout, model = fitted_state
        eval_batch_size = cfg.resolved_eval_batch_size
        if cfg.parametric_latent_layout:
            projection = self._parametric_latent_models.get(cfg.vis_method)
            if projection is None:
                raise RuntimeError('Missing fitted parametric latent projection network.')
            projected = projection.transform(latent, eval_batch_size, output_device=self.device)
            alignment = self._latent_layout_alignments.get(cfg.vis_method)
            if alignment is not None:
                projected = apply_layout_orientation(projected, *alignment)
            self._export_layout_outputs(
                projected, labels, cfg, stage='latent', split='test', output_dir=output_dir)
            self._log(
                f'[Layout/Latent] {cfg.vis_method} test: shape={tuple(projected.shape)}, '
                f'elapsed={time.time() - started:.2f}s',
                level=1,
                cfg=cfg,
            )
            return projected
        if layout is None or self.latent_layout_reference is None:
            raise RuntimeError(
                "Call fit_latent_layout() before transform_latent_layout()."
            )
        if cfg.vis_dim != layout.shape[1]:
            raise ValueError("vis_dim must match the fitted latent layout dimension.")

        query_latent = latent.detach().to(self.device)
        train_latent = self.latent_layout_reference.to(self.device)
        if query_latent.dim() != 2:
            raise ValueError("New latent must have shape (n_samples, latent_dim).")
        if query_latent.shape[1] != train_latent.shape[1]:
            raise ValueError(
                "New latent dimensionality must match the fitted training latent."
            )
        if not torch.isfinite(query_latent).all():
            raise ValueError("New latent must contain only finite values (no NaN or Inf).")

        projection_details = ""
        if cfg.vis_method == 'umap' and model is not None:
            projected = transform_umap_embedding(model, query_latent)
            alignment = self._latent_layout_alignments.get(cfg.vis_method)
            if alignment is not None:
                projected = apply_layout_orientation(projected, *alignment)
        else:
            projected, k_actual = project_knn_layout(
                query_latent, train_latent, layout,
                k=cfg.test_projection_k, batch_size=eval_batch_size,
            )
            projection_details = f"k={k_actual}, "

        self._export_layout_outputs(
            projected, labels, cfg, stage="latent", split="test", output_dir=output_dir,
        )
        self._log(
            f"[Layout/Latent] {cfg.vis_method} test: shape={tuple(projected.shape)}, "
            f"{projection_details}elapsed={time.time() - started:.2f}s",
            level=1,
            cfg=cfg,
        )
        return projected


    def _restore_checkpoint_extras(self, checkpoint: dict[str, Any]) -> None:
        """Restore subclass state after config loading and before model construction."""

    def save(
        self, path: str, *, artifacts: dict[str, Any] | None = None,
        stage: str | None = None,
    ) -> None:
        """Save model state and optional result artifacts in one checkpoint."""
        save_checkpoint(self, path, artifacts=artifacts, stage=stage)

    def load(self, path: str) -> None:
        """Restore into separate state and commit only after loading succeeds."""
        load_checkpoint(self, path)

    def _restore_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Validate and restore a checkpoint on a disposable trainer copy."""
        restore_checkpoint(self, checkpoint)

    def train(
        self,
        config: DefaultConfig | None = None,
        **kwargs: Any,
    ) -> list[dict[str, float]]:
        cfg = self._resolve_config(config, kwargs, stage='pipeline')
        validate_pipeline_stages(cfg, encoder_available=self.transformer_model is not None)
        history: list[dict[str, float]] = []
        if cfg.use_diffusion_layout:
            self.fit_diffusion_layout(cfg)
        if cfg.use_transformer_train:
            history.extend(self.train_transformer(cfg))
        if cfg.use_latent_layout:
            self.fit_latent_layout(self.encode(self._training_inputs(), output_device=self.device), config=cfg)
        return history

    def _evaluation_inputs(self) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
        """Return model inputs and aligned labels for each evaluation split."""
        if self.label_metadata['type'] == 'discrete':
            return self.train_data, self.train_labels_raw, self.test_data, self.test_labels_raw
        return self.train_data, None, self.test_data, None

    def _restore_evaluation_reconstruction(self, reconstruction: Tensor, *, split: str) -> Tensor:
        """Restore decoded samples to their original dataset shape."""
        return reconstruction.reshape(getattr(self, f"{split}_data").shape)

    def evaluate(
        self,
        save_dir: str | None = None,
        *,
        classifier_labels: Tensor | None = None,
        sample_size: int = 2000,
        random_state: int | None = None,
    ) -> dict[str, Any]:
        """Score original-data reconstruction and geometry on model inputs.

        TimeTrinity encodes windows and averages overlapping decoded estimates
        back onto each complete sequence before computing reconstruction MSE.
        Every original time bin must be covered by a decoded window.
        Classification runs only with discrete train/test labels.
        classifier_labels, when supplied, must align with encoded training rows
        and requires discrete test labels. By default, evaluation uses config.seed.
        """
        from .report.evaluation import (
            evaluate_classifier,
            evaluate_embedding_correlation,
            reconstruction_mse,
            latent_stats,
        )
        from .report.export import save_eval_report

        save_dir = save_dir or self.output_dir
        random_state = self.config.seed if random_state is None else random_state
        results: dict[str, Any] = {}

        train_inputs, train_labels, test_inputs, test_labels = self._evaluation_inputs()
        if classifier_labels is not None and test_labels is None:
            raise ValueError("classifier_labels requires discrete test labels for classification.")
        # Keep latents on the model device for decoding; CPU metrics convert at their boundary.
        train_latent = self.encode(train_inputs, output_device=self.device)
        test_latent = self.encode(test_inputs, output_device=self.device) if test_inputs is not None else None

        # --- 1. reconstruction report: MSE + latent stats ---
        summary_parts: list[str] = []
        if self.transformer_model is not None:
            for split, original, latent in (('train', self.train_data, train_latent),
                                            ('test', self.test_data, test_latent)):
                if original is None or latent is None:
                    continue
                reconstruction = self._restore_evaluation_reconstruction(
                    self.decode(latent, output_device=self.device), split=split
                )
                results[f'{split}_recon_mse'] = reconstruction_mse(original, reconstruction)
                results[f'{split}_latent_stats'] = latent_stats(latent)
                summary_parts.append(f"{split}_mse={results[f'{split}_recon_mse']:.6f}")

        # --- 2. downstream classifier ---
        train_clf_labels = classifier_labels if classifier_labels is not None else train_labels
        if train_clf_labels is not None and test_latent is not None:
            test_clf_labels = test_labels
            if test_clf_labels is not None:
                classification = evaluate_classifier(
                    train_latent,
                    train_clf_labels,
                    test_latent,
                    test_clf_labels,
                    random_state=random_state,
                )
                plot_confusion_matrix(
                    classification["confusion_matrix"], save_dir,
                    filename="eval_confusion_matrix.png",
                    class_names=classification["class_labels"],
                )
                acc = classification["accuracy"]
                results["classifier_accuracy"] = acc
                summary_parts.append(f"acc={acc:.4f}")

        # --- 3. embedding correlation (distance preservation) ---
        corr = evaluate_embedding_correlation(
            train_inputs,
            train_latent,
            diffusion_distance_getter=lambda idx: self._training_diffusion_distances(
                torch.as_tensor(idx, device=self.device, dtype=torch.long)
            ),
            sample_size=sample_size,
            random_state=random_state,
        )
        results["embedding_correlation"] = corr
        for k, v in corr.items():
            summary_parts.append(f"{k}={'undefined' if v is None else f'{v:.4f}'}")

        # --- save report ---
        report_path = save_eval_report(results, save_dir)
        self._log(f"[Evaluate] {', '.join(summary_parts)} -> {report_path}", level=1)

        return results
