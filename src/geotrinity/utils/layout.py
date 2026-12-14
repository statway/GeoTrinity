"""Stateless helpers for layout geometry and diffusion UMAP projection."""

import time
import warnings
from typing import Any, Callable

import torch
from torch import Tensor

from ..config import DefaultConfig
from .landmarks import parse_landmarks_config
from .decomposition import (
    _standardize_layout_axes,
    initialize_y_with_classical_mds,
    initialize_y_with_pca,
)
from .losses import (
    _block_diffusion_distances,
    diffusion_distance_matrix,
    sqrt_diffusion_probabilities,
)


class LazyDiffusionProbabilities:
    """Blockwise view of ``membership @ landmark_probabilities`` without O(N*C) storage."""

    def __init__(self, membership: Tensor, landmark_probabilities: Tensor) -> None:
        if not isinstance(membership, Tensor) or not isinstance(landmark_probabilities, Tensor):
            raise TypeError("membership and landmark_probabilities must be torch.Tensor instances.")
        if membership.ndim != 2 or landmark_probabilities.ndim != 2:
            raise ValueError("membership and landmark_probabilities must be 2D tensors.")
        if membership.shape[1] != landmark_probabilities.shape[0]:
            raise ValueError("membership columns must match landmark_probabilities rows.")
        self._landmark_probs = landmark_probabilities
        self.device = landmark_probabilities.device
        self.dtype = landmark_probabilities.dtype
        self._num_landmarks = membership.shape[1]
        self.shape = (membership.shape[0], landmark_probabilities.shape[1])

        if membership.layout == torch.strided:
            self._is_sparse = False
            self._membership = membership.to(device=self.device, dtype=self.dtype)
        else:
            self._is_sparse = True
            coalesced = membership.to_sparse_coo().coalesce()
            indices = coalesced.indices()
            self._sparse_rows = indices[0].to(device=self.device)
            self._sparse_cols = indices[1].to(device=self.device)
            self._sparse_vals = coalesced.values().to(device=self.device, dtype=self.dtype)
            counts = torch.bincount(self._sparse_rows, minlength=membership.shape[0])
            self._row_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).cpu().tolist()

    def __len__(self) -> int:
        return self.shape[0]

    def landmark_weights(self) -> Tensor:
        """Return total sample weight per landmark column."""
        if not self._is_sparse:
            return self._membership.sum(dim=0)
        return torch.bincount(
            self._sparse_cols,
            weights=self._sparse_vals,
            minlength=self._num_landmarks,
        ).to(device=self.device, dtype=self.dtype)

    def map_landmarks(self, landmark_values: Tensor, batch_size: int = 4096) -> Tensor:
        """Project landmark coordinates to all samples via ``membership @ landmark_values``."""
        landmark_values = landmark_values.to(device=self.device, dtype=self.dtype)
        if not self._is_sparse:
            return self._membership @ landmark_values
        n = self.shape[0]
        out = torch.empty((n, landmark_values.shape[1]), device=self.device, dtype=self.dtype)
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            p0, p1 = self._row_offsets[start], self._row_offsets[stop]
            sub = torch.sparse_coo_tensor(
                torch.stack((self._sparse_rows[p0:p1] - start, self._sparse_cols[p0:p1])),
                self._sparse_vals[p0:p1],
                size=(stop - start, self._num_landmarks),
                device=self.device,
                dtype=self.dtype,
                is_coalesced=True,
            )
            out[start:stop] = torch.sparse.mm(sub, landmark_values)
        return out

    def slice_rows(self, start: int, stop: int) -> Tensor:
        """Compute dense probability rows in ``[start, stop)``."""
        if not self._is_sparse:
            return self._membership[start:stop] @ self._landmark_probs
        p0, p1 = self._row_offsets[start], self._row_offsets[stop]
        sub = torch.sparse_coo_tensor(
            torch.stack((self._sparse_rows[p0:p1] - start, self._sparse_cols[p0:p1])),
            self._sparse_vals[p0:p1],
            size=(stop - start, self._num_landmarks),
            device=self.device,
            dtype=self.dtype,
            is_coalesced=True,
            check_invariants=False,
        )
        return torch.sparse.mm(sub, self._landmark_probs)


@torch.no_grad()
def _chunked_pca_init(
    get_roots: Callable[[int, int], Tensor],
    n_samples: int,
    n_cols: int,
    output_dim: int,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Randomized blockwise PCA initialization matching ``initialize_y_with_pca``."""
    if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim < 1:
        raise ValueError("output_dim must be a positive integer.")
    if n_samples < 1 or n_cols < 1:
        raise ValueError("PCA initialization requires nonempty samples and features.")
    if n_samples == 1:
        return torch.zeros((1, output_dim), device=device, dtype=dtype)
    rank = min(output_dim, n_samples - 1, n_cols)
    if rank == 0:
        return torch.zeros((n_samples, output_dim), device=device, dtype=dtype)

    mean_sum = torch.zeros(n_cols, device=device, dtype=torch.float64)
    for start in range(0, n_samples, block_size):
        stop = min(start + block_size, n_samples)
        block = get_roots(start, stop)
        if not torch.isfinite(block).all():
            raise ValueError("PCA initialization requires finite features.")
        mean_sum.add_(block.double().sum(dim=0))
    mean = (mean_sum / n_samples).to(dtype=dtype)

    def apply_x(mat: Tensor) -> Tensor:
        out = torch.empty((n_samples, mat.shape[1]), device=device, dtype=dtype)
        for start in range(0, n_samples, block_size):
            stop = min(start + block_size, n_samples)
            out[start:stop] = (get_roots(start, stop) - mean) @ mat
        return out

    def apply_xt(mat: Tensor) -> Tensor:
        out = torch.zeros((n_cols, mat.shape[1]), device=device, dtype=dtype)
        for start in range(0, n_samples, block_size):
            stop = min(start + block_size, n_samples)
            out.add_((get_roots(start, stop) - mean).T @ mat[start:stop])
        return out

    q = min(rank + 4, n_samples - 1, n_cols)
    omega = torch.randn((n_cols, q), device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(apply_x(omega), mode="reduced")
    for _ in range(2):
        Z, _ = torch.linalg.qr(apply_xt(Q), mode="reduced")
        Q, _ = torch.linalg.qr(apply_x(Z), mode="reduced")
    B = apply_xt(Q).T
    U_b, S, _ = torch.linalg.svd(B, full_matrices=False)
    S_k = S[:rank]
    embedding = (Q @ U_b[:, :rank]) * S_k
    cutoff = S_k.max() * (max(n_samples, n_cols) * torch.finfo(dtype).eps)
    embedding[:, S_k <= cutoff] = 0
    y_init = _standardize_layout_axes(embedding)
    return torch.nn.functional.pad(y_init, (0, output_dim - rank))


def _iter_lazy_row_blocks(
    source: LazyDiffusionProbabilities,
    block_size: int,
    *,
    eps: float = 1e-12,
    metric: str = "bhattacharyya",
):
    """Yield row blocks paired with lazy column-block diffusion distance iterators."""
    n = len(source)
    for r_start in range(0, n, block_size):
        r_stop = min(r_start + block_size, n)
        roots_r = sqrt_diffusion_probabilities(source.slice_rows(r_start, r_stop), eps=eps)

        def col_blocks(r_s=r_start, r_e=r_stop, r_roots=roots_r):
            for c_start in range(0, n, block_size):
                c_stop = min(c_start + block_size, n)
                roots_c = (
                    r_roots if (c_start == r_s and c_stop == r_e)
                    else sqrt_diffusion_probabilities(source.slice_rows(c_start, c_stop), eps=eps)
                )
                block_dist = _block_diffusion_distances(r_roots, roots_c, eps=eps, metric=metric)
                ov_start = max(r_s, c_start)
                ov_stop = min(r_e, c_stop)
                yield c_start, c_stop, block_dist, ov_start, ov_stop

        yield r_start, r_stop, roots_r.dtype, col_blocks()


@torch.no_grad()
def prepare_distance_loss_parameters(
    data: Tensor, cfg: DefaultConfig, scale: float, *,
    probabilities: bool = False,
) -> dict[str, float]:
    """Freeze the latent-CE scale before optimization.

    Use the median of positive directed non-self kNN edges on all targets.
    Blocking changes memory use only; no batch-local normalization is used.
    """
    if not (cfg.vis_method == "ce" and not probabilities):
        return {}
    n = len(data)
    if n < 2 or not torch.isfinite(torch.as_tensor(scale, dtype=torch.float64, device="cpu")) or scale <= 0:
        raise ValueError("Distance layouts require at least two samples and a positive finite scale.")
    eval_batch_size = cfg.resolved_eval_batch_size
    if eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive.")
    neighbor_k = cfg.neighbor_k
    if isinstance(neighbor_k, bool) or not isinstance(neighbor_k, int) or neighbor_k < 1:
        raise ValueError("neighbor_k must be a positive integer.")

    edges = []
    k = min(neighbor_k, n - 1)
    for start in range(0, n, eval_batch_size):
        stop = min(start + eval_batch_size, n)
        block = torch.cdist(
            data[start:stop], data, compute_mode='donot_use_mm_for_euclid_dist',
        )
        rows = torch.arange(stop - start, device=data.device)
        block[rows, rows + start] = 0
        block = block * scale
        block.masked_fill_(block <= 0, float('inf'))
        edges.append(block.topk(k, dim=1, largest=False).values.flatten())
    edges = torch.cat(edges)
    edges = edges[torch.isfinite(edges)]
    return dict(ce_sigma=float(torch.quantile(edges, .5)) if len(edges) else 1.0)


def _to_feature_array(data: Any) -> Any:
    """Validate/flatten in Torch; convert only at the sklearn/UMAP boundary."""
    try:
        features = torch.as_tensor(data, dtype=torch.float32, device='cpu').detach()
    except ValueError:
        # NumPy reverse slices may have negative strides, unsupported by Torch.
        if not hasattr(data, 'strides') or not any(stride < 0 for stride in data.strides):
            raise
        features = torch.tensor(data.tolist(), dtype=torch.float32, device='cpu')
    if features.ndim < 2 or features.numel() == 0:
        raise ValueError("features must contain nonempty samples with shape (N, ...).")
    if not torch.isfinite(features).all():
        raise ValueError("features must be finite.")
    return features.reshape(features.shape[0], -1).numpy()


def transform_umap_embedding(model: Any, latent: Tensor) -> Tensor:
    """Adapt a fitted UMAP transform to Tensor input/output with matching dtype/device."""
    points = model.transform(latent.detach().cpu().numpy())
    return torch.as_tensor(points, device=latent.device, dtype=latent.dtype)


def _resolve_umap_params(
    n_points: int,
    n_neighbors: int | None,
    min_dist: float | None,
    config: DefaultConfig | None,
) -> tuple[int, float]:
    if n_points < 3:
        raise ValueError(f'UMAP requires at least 3 samples; got {n_points}.')
    if n_neighbors is None:
        configured_neighbors = (
            config.umap_n_neighbors
            if config is not None
            else None
        )
        if configured_neighbors is not None:
            n_neighbors = configured_neighbors
        elif config is None:
            n_neighbors = 15
        else:
            base = max(15, 3 * config.neighbor_k)
            lm_spec = parse_landmarks_config(config.landmarks)
            if lm_spec is not None and n_points > lm_spec[1]:
                landmark_floor = int(round(1.5 * n_points / lm_spec[1]))
                n_neighbors = min(100, max(base, landmark_floor))
            else:
                n_neighbors = min(100, base)
    n_neighbors = min(max(2, n_neighbors), n_points - 1)
    if min_dist is None:
        min_dist = config.umap_min_dist if config is not None else 0.1
    return n_neighbors, min_dist


def umap_projection(
    features: Any,
    n_components: int = 2,
    n_neighbors: int | None = None,
    min_dist: float | None = None,
    config: DefaultConfig | None = None,
    random_state: int | None = None,
    n_jobs: int | None = -1,
    init: Any = "pca",
    return_model: bool = False,
    metric: str = "euclidean",
    precomputed_knn: tuple | None = None,
) -> Any:
    """Return UMAP coordinates, preserving the supplied random_state for reproducibility."""
    feats_np = _to_feature_array(features)
    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    n_neighbors, min_dist = _resolve_umap_params(feats_np.shape[0], n_neighbors, min_dist, config)

    try:
        import umap as umap_lib
    except ImportError as exc:
        raise ImportError(
            "Non-parametric vis_method='umap' requires the optional 'umap-learn' package. "
            "Install it with `pip install 'geotrinity[umap]'` (or `pip install umap-learn`), "
            "or use a built-in layout method such as 'lmds'."
        ) from exc

    reducer_kwargs = {
        "init": init,
        "metric": metric,
        "n_components": n_components,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "random_state": random_state,
    }
    if config is not None and config.layout_epochs is not None and config.layout_epochs >= 1:
        reducer_kwargs["n_epochs"] = int(config.layout_epochs)
    if precomputed_knn is not None:
        reducer_kwargs["precomputed_knn"] = precomputed_knn
        # Always consume the supplied graph, including for fewer than 4096 rows.
        reducer_kwargs["force_approximation_algorithm"] = True
    if n_jobs is not None:
        # umap-learn requires single-threaded optimization for a seeded,
        # reproducible run and otherwise overrides n_jobs itself with a warning.
        reducer_kwargs["n_jobs"] = 1 if random_state is not None else n_jobs
    with warnings.catch_warnings():
        if precomputed_knn is not None and not return_model and precomputed_knn[2] is None:
            # Diffusion layouts do not use UMAP's out-of-sample transform.
            warnings.filterwarnings(
                "ignore",
                message=r"^precomputed_knn\[2\] \(knn_search_index\) is not an NNDescent object: transforming new data with transform will be unavailable\.$",
                category=UserWarning,
                module=r"^umap\.umap_$",
            )
        if metric == "precomputed":
            # Precomputed diffusion distances intentionally provide no inverse map.
            warnings.filterwarnings(
                "ignore",
                message=r"^using precomputed metric; inverse_transform will be unavailable$",
                category=UserWarning,
                module=r"^umap\.umap_$",
            )
        reducer = umap_lib.UMAP(**reducer_kwargs)
        points = reducer.fit_transform(feats_np)
    return (points, reducer) if return_model else points



def blockwise_diffusion_neighbors(
    roots: Tensor | LazyDiffusionProbabilities,
    n_neighbors: int,
    block_size: int,
    *,
    groups: Tensor | None = None,
    metric: str = "bhattacharyya",
) -> tuple[Any, Any]:
    """Find exact diffusion neighbors on roots.device without an N-by-N output.

    Include self as the first neighbor. Store O(N*k) indices and distances
    on CPU; each device distance block has at most block_size-by-block_size (lazy)
    or block_size-by-N (dense) entries. All pairs are still evaluated, so
    computation remains O(N^2*C). Optional groups forces exact zero distance
    between equal-group rows.
    """
    n = roots.shape[0]
    if not 1 <= n_neighbors <= n or block_size < 1:
        raise ValueError("Invalid neighbor count or block size.")
    indices = torch.empty(n, n_neighbors, dtype=torch.long)
    distances = torch.zeros(n, n_neighbors, dtype=roots.dtype)
    if n_neighbors == 1:
        indices[:, 0] = torch.arange(n, dtype=torch.long)
        return indices.numpy(), distances.numpy()
    if isinstance(roots, LazyDiffusionProbabilities):
        k_other = n_neighbors - 1
        for r_start, r_stop, dtype, col_blocks in _iter_lazy_row_blocks(roots, block_size, eps=1e-12, metric=metric):
            best_vals = torch.full((r_stop - r_start, k_other), torch.inf, device=roots.device, dtype=dtype)
            best_idx = torch.zeros((r_stop - r_start, k_other), device=roots.device, dtype=torch.long)
            for c_start, c_stop, block_dist, ov_start, ov_stop in col_blocks:
                if groups is not None:
                    block_dist.masked_fill_(groups[r_start:r_stop, None] == groups[None, c_start:c_stop], 0)
                if ov_start < ov_stop:
                    diag = torch.arange(ov_start, ov_stop, device=roots.device)
                    block_dist[diag - r_start, diag - c_start] = torch.inf
                block_k = min(k_other, c_stop - c_start)
                cand_vals, cand_local = block_dist.topk(block_k, dim=1, largest=False)
                cand_idx = cand_local + c_start
                merged_vals = torch.cat((best_vals, cand_vals), dim=1)
                merged_idx = torch.cat((best_idx, cand_idx), dim=1)
                best_vals, order = merged_vals.topk(k_other, dim=1, largest=False, sorted=True)
                best_idx = torch.gather(merged_idx, 1, order)
            indices[r_start:r_stop, 0] = torch.arange(r_start, r_stop)
            indices[r_start:r_stop, 1:] = best_idx.cpu()
            distances[r_start:r_stop, 1:] = best_vals.cpu()
        return indices.numpy(), distances.numpy()

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rows = torch.arange(start, stop, device=roots.device)
        block_dist = _block_diffusion_distances(roots[start:stop], roots, eps=1e-12, metric=metric)
        if groups is not None:
            block_dist.masked_fill_(groups[start:stop, None] == groups[None, :], 0)
        block_dist[torch.arange(stop - start, device=roots.device), rows] = torch.inf
        values, neighbors = block_dist.topk(n_neighbors - 1, dim=1, largest=False, sorted=True)
        indices[start:stop, 0] = rows.cpu()
        indices[start:stop, 1:] = neighbors.cpu()
        distances[start:stop, 1:] = values.cpu()
    return indices.numpy(), distances.numpy()


def project_diffusion_umap(
    probabilities: Tensor | LazyDiffusionProbabilities,
    cfg: DefaultConfig,
    *,
    init: Tensor | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> Any:
    """Use device-computed diffusion kNN and Classical MDS of diffusion distances for UMAP."""
    n_samples, _ = probabilities.shape
    device = probabilities.device
    neighbors, _ = _resolve_umap_params(n_samples, None, None, cfg)
    started = time.time()
    eval_batch_size = cfg.resolved_eval_batch_size
    metric = getattr(cfg, "diffusion_metric", "bhattacharyya")
    if isinstance(probabilities, LazyDiffusionProbabilities):
        knn = blockwise_diffusion_neighbors(probabilities, neighbors, eval_batch_size, metric=metric)
        if log_fn is not None:
            log_fn(f"Diffusion UMAP exact kNN: samples={n_samples}, k={neighbors}, "
                   f"device={device}, elapsed={time.time() - started:.2f}s")
        if init is None:
            landmark_distances = diffusion_distance_matrix(
                probabilities._landmark_probs, block_size=512, metric=metric,
            )
            landmark_init = initialize_y_with_classical_mds(
                landmark_distances,
                output_dim=cfg.vis_dim,
                weights=probabilities.landmark_weights(),
            )
            init = probabilities.map_landmarks(landmark_init, batch_size=eval_batch_size)
    else:
        roots = sqrt_diffusion_probabilities(probabilities, eps=1e-12)
        knn = blockwise_diffusion_neighbors(roots, neighbors, eval_batch_size, metric=metric)
        if log_fn is not None:
            log_fn(f"Diffusion UMAP exact kNN: samples={n_samples}, k={neighbors}, "
                   f"device={device}, elapsed={time.time() - started:.2f}s")
        if init is None:
            distances = diffusion_distance_matrix(probabilities, block_size=512, metric=metric)
            init = initialize_y_with_classical_mds(distances, output_dim=cfg.vis_dim)
    init_np = _standardize_layout_axes(init.detach()).cpu().numpy()
    return umap_projection(
        init_np, n_components=cfg.vis_dim, config=cfg, random_state=cfg.seed,
        init=init_np, precomputed_knn=(*knn, None),
    )


@torch.no_grad()
def normalize_sampled_layout(initial: Tensor, sample_size: int) -> Tensor:
    """Normalize coordinates using one random sample, without target distances."""
    initial = initial.detach()
    n = initial.shape[0]
    if n <= 1:
        if not torch.isfinite(initial).all():
            raise ValueError("Layout initialization must contain finite coordinates.")
        return torch.zeros_like(initial)
    count = min(n, max(2, sample_size))
    indices = torch.randperm(n, device=initial.device)[:count]
    return normalize_layout_initialization(initial, indices)


@torch.no_grad()
def normalize_layout_initialization(initial: Tensor, indices: Tensor) -> Tensor:
    """Normalize sampled distances; use a distinct pair when the sample collapses."""
    initial = initial.detach()
    if not torch.isfinite(initial).all():
        raise ValueError("Layout initialization must contain finite coordinates.")
    centered = initial.double() - initial.double().mean(dim=0)
    if not torch.isfinite(centered).all():
        raise ValueError("Centering layout coordinates overflowed.")
    count = len(indices)
    if count <= 1:
        result = centered.to(initial)
    else:
        extent = centered.abs().max()
        if extent == 0:
            centered = torch.randn_like(initial).double()
            centered -= centered.mean(dim=0)
            extent = centered.abs().max()
        if extent == 0:
            raise ValueError("Layout initialization has no nonzero distances.")
        # Remove units before computing norms, avoiding squared-distance underflow.
        centered = centered / extent
        mean_distance = torch.pdist(centered[indices]).mean()
        if mean_distance == 0:
            mean_distance = torch.linalg.vector_norm(centered - centered[0], dim=1).max()
        if not torch.isfinite(mean_distance) or mean_distance <= 0:
            raise ValueError("Layout initialization must have a finite positive distance scale.")
        result = (centered / mean_distance).to(initial)
    if not torch.isfinite(result).all():
        raise ValueError("Normalized layout coordinates cannot be represented in the output dtype.")
    return result


def latent_ce_affinities(targets: Tensor, sigma: float) -> Tensor:
    """Compute row-normalized local Gaussian affinities in log space."""
    n = len(targets)
    if n < 2:
        return targets.new_zeros((n, n))
    scaled_dist = torch.cdist(
        targets, targets, p=2, compute_mode='donot_use_mm_for_euclid_dist',
    ) / sigma
    max_sq = float(torch.finfo(targets.dtype).max) * 0.25
    mask = ~torch.eye(n, device=targets.device, dtype=torch.bool)
    logits = (-0.5 * scaled_dist.square().clamp_max(max_sq)).masked_fill(~mask, -torch.inf)
    return torch.softmax(logits, dim=1)


def project_knn_layout(
    query_latent: Tensor,
    train_latent: Tensor,
    train_layout: Tensor,
    *,
    k: int,
    batch_size: int,
) -> tuple[Tensor, int]:
    """Project query latents into a fitted training layout by inverse-distance kNN."""
    if train_latent.shape[0] < 1 or train_layout.shape[0] != train_latent.shape[0]:
        raise ValueError("A nonempty training layout is required.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    k_actual = min(k, train_latent.shape[0])
    y_train = train_layout.detach().to(query_latent.device)
    train_ref = train_latent.detach().to(query_latent.device)
    projected = torch.empty(
        (len(query_latent), y_train.shape[1]),
        device=query_latent.device,
        dtype=torch.promote_types(query_latent.dtype, y_train.dtype),
    )
    # Direct differences avoid cancellation and preserve exact self-matches.
    for start in range(0, len(query_latent), batch_size):
        queries = query_latent[start:start + batch_size]
        nearest_distances, nearest_indices = torch.cdist(
            queries, train_ref, compute_mode='donot_use_mm_for_euclid_dist',
        ).topk(k_actual, dim=1, largest=False)
        exact = nearest_distances == 0
        safe_distances = torch.where(exact, 1, nearest_distances)
        # Relative inverse distances stay bounded and preserve distance units.
        weights = safe_distances.amin(dim=1, keepdim=True) / safe_distances
        weights = torch.where(exact.any(dim=1, keepdim=True), exact.to(weights.dtype), weights)
        weights = weights / weights.sum(dim=1, keepdim=True)
        projected[start:start + len(queries)] = (
            weights.unsqueeze(-1) * y_train[nearest_indices]
        ).sum(dim=1)
    return projected, k_actual


@torch.no_grad()
def apply_layout_orientation(
    points: Tensor,
    rotation: Tensor,
    source_mean: Tensor,
    target_mean: Tensor,
) -> Tensor:
    """Apply a rigid orthogonal orientation map ``(points - source_mean) @ rotation + target_mean``."""
    pts = points.double()
    rot = rotation.to(device=pts.device, dtype=torch.float64)
    src = source_mean.to(device=pts.device, dtype=torch.float64)
    dst = target_mean.to(device=pts.device, dtype=torch.float64)
    return ((pts - src) @ rot + dst).to(dtype=points.dtype, device=points.device)


@torch.no_grad()
def align_layout_orientation(
    points: Tensor,
    reference: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Orthogonally align ``points`` to ``reference`` via Procrustes (rotation/reflection).

    Preserves all pairwise Euclidean distances identically while eliminating arbitrary
    rotations and axis/mirror flips between layouts.
    """
    if points.ndim != 2 or reference.ndim != 2 or points.shape != reference.shape:
        raise ValueError("points and reference must be 2D tensors with matching shapes.")
    if points.shape[0] < 2:
        eye = torch.eye(points.shape[1], device=points.device, dtype=points.dtype)
        zeros = torch.zeros(points.shape[1], device=points.device, dtype=points.dtype)
        return points.clone(), eye, zeros, zeros
    src = points.detach().double()
    dst = reference.detach().to(device=src.device, dtype=torch.float64)
    src_mean = src.mean(dim=0)
    dst_mean = dst.mean(dim=0)
    cross = (src - src_mean).T @ (dst - dst_mean)
    u, _, vh = torch.linalg.svd(cross)
    rotation = (u @ vh).to(device=points.device, dtype=points.dtype)
    src_mean_out = src_mean.to(device=points.device, dtype=points.dtype)
    dst_mean_out = dst_mean.to(device=points.device, dtype=points.dtype)
    aligned = apply_layout_orientation(points, rotation, src_mean_out, dst_mean_out)
    return aligned, rotation, src_mean_out, dst_mean_out




