"""Graph kernels and bipartite landmark operators with shared notation.

X: data; d: distances; d^2: sq_distances; sigma: bandwidths;
sigma^2: sq_bandwidths; A: affinity; W: symmetric_affinity.
Optional density correction uses q_i = sum_j W_ij and
K_ij = W_ij / (q_i^alpha * q_j^alpha). Without density correction (alpha=0),
K = W. Each sample-graph kernel returns a symmetric affinity matrix K (not
pre-divided by sqrt(s_i * s_j)); bipartite landmark construction builds the
sample-to-landmark affinity A, row-normalized transition R_SC = D_S^{-1} A, and
induced landmark kernel K_C = A^T D_S^{-1} A so kernel_decomposition owns the
Markov transition operator P = D^{-1} K.
"""

import torch
from torch import Tensor


def _validate_real_finite(name: str, value: float, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{name} must be a finite real number.')
    scalar = torch.as_tensor(value, dtype=torch.float64, device='cpu')
    if not torch.isfinite(scalar) or (positive and value <= 0):
        requirement = 'finite and positive' if positive else 'finite'
        raise ValueError(f'{name} must be {requirement}.')


def _validate_kernel_data_and_k(data: Tensor, k_neighbors: int) -> int:
    if not isinstance(data, Tensor):
        raise TypeError('data must be a torch.Tensor.')
    if data.layout != torch.strided or data.ndim != 2 or min(data.shape) == 0:
        raise ValueError('data must be a nonempty dense (samples, features) tensor.')
    if data.dtype not in (torch.float32, torch.float64):
        raise TypeError('data must have float32 or float64 dtype.')
    if not torch.isfinite(data).all():
        raise ValueError('data must contain only finite values.')
    n_samples = data.shape[0]
    if isinstance(k_neighbors, bool) or not isinstance(k_neighbors, int):
        raise TypeError('k_neighbors must be an integer.')
    if not 1 <= k_neighbors <= n_samples:
        raise ValueError(f'k_neighbors must be between 1 and {n_samples}.')
    return n_samples


def _apply_density_correction(symmetric_affinity: Tensor, alpha: float) -> Tensor:
    """Apply Coifman-Lafon density correction W_ij / (q_i^alpha * q_j^alpha)."""
    _validate_real_finite('alpha', alpha)
    affinity = symmetric_affinity.coalesce()
    if alpha == 0:
        return affinity
    degrees = torch.sparse.sum(affinity, dim=1).to_dense()
    inv_density = torch.zeros_like(degrees)
    nonzero = degrees > 0
    inv_density[nonzero] = degrees[nonzero].pow(-alpha)
    indices = affinity.indices()
    corrected_values = inv_density[indices[0]] * affinity.values() * inv_density[indices[1]]
    return torch.sparse_coo_tensor(
        indices, corrected_values, size=affinity.shape, check_invariants=False,
    ).coalesce()


def _pairwise_squared_distances(data: Tensor) -> Tensor:
    """Square in place and reject loss of nonzero distances or overflow."""
    distances = torch.cdist(data, data, p=2, compute_mode='donot_use_mm_for_euclid_dist')
    distances.fill_diagonal_(0)
    zeros = (distances == 0).sum()
    if zeros == distances.numel() and (data != data[0]).any():
        raise ValueError('Distances underflowed; rescale data or use float64.')
    distances.square_()
    if not torch.isfinite(distances).all() or (distances == 0).sum() != zeros:
        raise ValueError('Squared distances overflowed or underflowed; rescale data or use float64.')
    return distances


def _positive_bandwidths(bandwidths: Tensor, distances: Tensor) -> Tensor:
    """Use the nearest positive distance only for zero bandwidths, in matching units."""
    if not torch.isfinite(bandwidths).all():
        raise ValueError('Bandwidths must be finite.')
    zero = bandwidths == 0
    if not zero.any():
        return bandwidths
    rows = distances[zero]
    nearest = rows.masked_fill(rows <= 0, torch.inf).amin(dim=1)
    # Coincident datasets have no length scale; any positive divisor gives unit affinities.
    result = bandwidths.clone()
    result[zero] = torch.where(torch.isfinite(nearest), nearest, torch.ones_like(nearest))
    return result


def box_kernel(
    data: Tensor,
    k_neighbors: int,
    *,
    alpha: float = 0.0,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Return a symmetric binary kNN affinity matrix and squared local radii.

    Matches DTNE's box_kernel with include_self=True: k_neighbors counts self,
    directed binary edges are combined by union, then optionally degree-corrected
    by alpha (default 0.0 returns unnormalized 0/1 union weights).
    Self is explicitly retained even with duplicate points; other distance ties
    are unspecified. Squared radii use the nearest positive squared distance
    when zero, for the separate Gaussian landmark/query projection.
    """
    # 1. Validate inputs.
    _validate_real_finite('alpha', alpha)

    # 2. Chunked exact kNN distances and squared radii: sigma_i^2 = d_i,(k)^2.
    _, knn_indices, sq_bandwidths = _chunked_exact_knn(
        data, k_neighbors, squared=True, chunk_size=chunk_size,
    )
    n_samples = data.shape[0]

    # 3. Binary affinity: A_ij = 1 when j is in N_k(i), else zero.
    rows = torch.arange(n_samples, device=data.device).view(-1, 1).expand_as(knn_indices)
    indices = torch.stack([rows.reshape(-1), knn_indices.reshape(-1)])
    # 4. Symmetric affinity: W is the binary union of A and A.T.
    # Coalesce both directions, then reset values to one: mutual edges and
    # self loops must not receive double weight.
    indices = torch.cat([indices, indices.flip(0)], dim=1)
    symmetric_affinity = torch.sparse_coo_tensor(
        indices, data.new_ones(indices.shape[1]), (n_samples, n_samples),
        check_invariants=False,
    ).coalesce()
    symmetric_affinity = torch.sparse_coo_tensor(
        symmetric_affinity.indices(),
        torch.ones_like(symmetric_affinity.values()),
        (n_samples, n_samples),
        check_invariants=False,
    ).coalesce()
    # 5. Optional density correction; Markov normalization is owned by kernel_decomposition.
    return _apply_density_correction(symmetric_affinity, alpha), sq_bandwidths


def _chunked_exact_knn(
    data: Tensor,
    k_neighbors: int,
    *,
    squared: bool = True,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute row-chunked exact Euclidean kNN (self first) and positive k-th radii."""
    n_samples = _validate_kernel_data_and_k(data, k_neighbors)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer.')
    device, dtype = data.device, data.dtype

    knn_values = torch.empty((n_samples, k_neighbors), device=device, dtype=dtype)
    knn_indices = torch.empty((n_samples, k_neighbors), device=device, dtype=torch.long)
    radii = torch.empty((n_samples,), device=device, dtype=dtype)
    has_distinct_points: bool | None = None

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        sub = data[start:end]
        distances = torch.cdist(sub, data, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        if not torch.isfinite(distances).all():
            raise ValueError('Distances overflowed; rescale data or use float64.')
        local_rows = torch.arange(end - start, device=device)
        global_rows = local_rows + start
        distances[local_rows, global_rows] = 0
        if squared:
            zeros = (distances == 0).sum()
            if zeros == distances.numel():
                if has_distinct_points is None:
                    has_distinct_points = bool((data != data[0]).any().item())
                if has_distinct_points:
                    raise ValueError('Distances underflowed; rescale data or use float64.')
            distances.square_()
            if not torch.isfinite(distances).all() or (distances == 0).sum() != zeros:
                raise ValueError('Squared distances overflowed or underflowed; rescale data or use float64.')

        # Put self first, including when duplicate samples tie at zero distance.
        distances[local_rows, global_rows] = -1
        chunk_vals, chunk_idx = torch.topk(
            distances,
            k_neighbors,
            dim=1,
            largest=False,
            sorted=True,
        )
        chunk_vals[:, 0] = 0

        chunk_radii = chunk_vals[:, -1]
        zero = chunk_radii == 0
        if zero.any():
            rows_zero = distances[zero]
            nearest = rows_zero.masked_fill(rows_zero <= 0, torch.inf).amin(dim=1)
            chunk_radii = chunk_radii.clone()
            chunk_radii[zero] = torch.where(
                torch.isfinite(nearest), nearest, torch.ones_like(nearest),
            )

        knn_values[start:end] = chunk_vals
        knn_indices[start:end] = chunk_idx
        radii[start:end] = chunk_radii

    return knn_values, knn_indices, radii


def _chunked_knn_and_sq_bandwidths(
    data: Tensor,
    k_neighbors: int,
    *,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute row-chunked exact Euclidean kNN (self first) and geometric-mean squared bandwidths."""
    knn_sq_distances, knn_indices, sq_radii = _chunked_exact_knn(
        data, k_neighbors, squared=True, chunk_size=chunk_size,
    )
    dtype = data.dtype
    # Neighborhood geometric mean of squared radii in float64 for numerical stability.
    sq_bandwidths = (
        sq_radii.double().log()[knn_indices].mean(dim=1).exp().to(dtype=dtype)
        .clamp_min(torch.finfo(dtype).tiny)
    )
    if not torch.isfinite(sq_bandwidths).all():
        raise ValueError('Bandwidths must be finite.')
    return knn_sq_distances, knn_indices, sq_bandwidths


def landmark_sq_bandwidths(
    centroids: Tensor,
    k_neighbors: int,
    *,
    chunk_size: int = 2048,
) -> Tensor:
    """Compute landmark-anchored local squared bandwidths via landmark kNN geometric mean."""
    _, _, sq_bandwidths = _chunked_knn_and_sq_bandwidths(
        centroids, k_neighbors, chunk_size=chunk_size,
    )
    return sq_bandwidths


def gauss_kernel(
    data: Tensor,
    k_neighbors: int,
    delta: float = 1.0,
    *,
    alpha: float = 0.0,
    gamma: float = 1.0,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Return a symmetric locally scaled (super-)Gaussian kNN affinity matrix and squared bandwidths.

    k_neighbors includes self. Computes exact Euclidean kNN in row chunks to
    avoid materializing an O(N^2) dense distance matrix. Replaces zero kNN
    squared radii with each node's nearest positive squared distance (or one
    for coincident datasets), then takes the neighborhood geometric mean
    ``rho_i = exp(mean_{j in N_k(i)} log(sigma_j^2))`` as the smoothed squared
    bandwidth. Symmetric locally scaled affinities
    ``W_ij = exp(-(d_ij^2 / (delta * sqrt(rho_i * rho_j)))^gamma)`` are formed on the
    undirected kNN union (without double-counting mutual edges), followed by
    optional alpha degree/hubness correction (default 0.0).
    """
    # 1. Validate inputs and dimensions.
    _validate_real_finite('delta', delta, positive=True)
    _validate_real_finite('alpha', alpha)
    _validate_real_finite('gamma', gamma, positive=True)

    # 2. Chunked exact kNN distances and neighborhood geometric-mean squared bandwidths.
    knn_sq_distances, knn_indices, sq_bandwidths = _chunked_knn_and_sq_bandwidths(
        data, k_neighbors, chunk_size=chunk_size,
    )
    n_samples = data.shape[0]
    device, dtype = data.device, data.dtype

    # 3. Symmetric locally scaled affinities on directed kNN edges:
    #    W_ij = exp(-(d_ij^2 / (delta * sigma_i * sigma_j))^gamma), sigma_i = sqrt(sq_bandwidths_i).
    bandwidths = sq_bandwidths.double().sqrt()
    rows = torch.arange(n_samples, device=device).unsqueeze(1).expand_as(knn_indices)
    flat_rows = rows.reshape(-1)
    flat_cols = knn_indices.reshape(-1)
    scale_denom = (delta * bandwidths[flat_rows] * bandwidths[flat_cols]).clamp_min(
        torch.finfo(torch.float64).tiny
    )
    scaled_d2 = knn_sq_distances.reshape(-1).double() / scale_denom
    if gamma != 1.0:
        scaled_d2 = scaled_d2.pow(gamma)
    weights = torch.exp(-scaled_d2).to(dtype=dtype)
    if not torch.isfinite(weights).all():
        raise ValueError('Non-finite kernel weights; rescale data or kernel parameters.')

    indices = torch.stack([flat_rows, flat_cols])
    affinity = torch.sparse_coo_tensor(
        indices, weights, (n_samples, n_samples), check_invariants=False
    ).coalesce()
    edge_counts = torch.sparse_coo_tensor(
        indices,
        torch.ones_like(weights),
        (n_samples, n_samples),
        check_invariants=False,
    ).coalesce()
    # 4. Symmetrize onto the undirected kNN union without double-counting mutual edges.
    summed_affinity = (affinity + affinity.t()).coalesce()
    summed_counts = (edge_counts + edge_counts.t()).coalesce()
    symmetric_affinity = torch.sparse_coo_tensor(
        summed_affinity.indices(),
        summed_affinity.values() / summed_counts.values(),
        (n_samples, n_samples),
        check_invariants=False,
    ).coalesce()

    # 5. Optional degree/hubness correction; Markov normalization is owned by kernel_decomposition.
    return _apply_density_correction(symmetric_affinity, alpha), sq_bandwidths


def cknn_kernel(
    data: Tensor,
    k_neighbors: int,
    delta: float = 1.0,
    *,
    min_degree: int = 5,
    temperature: float = 1.0,
    include_self: bool = True,
    alpha: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return symmetric weighted cKNN affinity matrix and squared local radii.

    Both neighbor counts include self, even when include_self=False removes
    the final diagonal. min_degree forces up to min_degree-1 non-self edges
    per row before symmetrization; underflow can remove edges, and connectivity
    is not guaranteed. Duplicate-point ties among non-self neighbors are unspecified.
    Zero squared radii use the nearest positive squared distance.
    delta scales both the squared connectivity threshold and weight decay;
    temperature affects weights only. The constructed cKNN support and Gaussian
    weights are already symmetric; optional alpha degree correction (default 0.0)
    is applied directly without a duplicate fuzzy union. Isolated rows remain zero.
    """
    # 1. Validate inputs.
    n_samples = _validate_kernel_data_and_k(data, k_neighbors)
    device = data.device
    if isinstance(min_degree, bool) or not isinstance(min_degree, int):
        raise TypeError('min_degree must be an integer.')
    if not 0 <= min_degree <= n_samples:
        raise ValueError(f'min_degree must be between 0 and {n_samples}.')
    _validate_real_finite('delta', delta, positive=True)
    _validate_real_finite('temperature', temperature, positive=True)
    _validate_real_finite('alpha', alpha)
    if not isinstance(include_self, bool):
        raise TypeError('include_self must be a bool.')

    # 2. Distances and bandwidths: sigma_i^2 = d_i,(k)^2, counting self.
    sq_distances = _pairwise_squared_distances(data)
    # A temporary sentinel places self before zero-distance duplicates.
    sq_distances.fill_diagonal_(-1)

    k_max = max(k_neighbors, min_degree)
    knn_sq_distances, knn_indices = torch.topk(
        sq_distances, k=k_max, dim=1, largest=False, sorted=True
    )
    sq_distances.fill_diagonal_(0)
    knn_sq_distances[:, 0] = 0
    sq_bandwidths = _positive_bandwidths(knn_sq_distances[:, k_neighbors - 1], sq_distances)

    # 3. Affinity support: d_ij^2 < delta * sigma_i * sigma_j, plus forced edges.
    # Take roots first: the product of squared bandwidths can overflow.
    bandwidths = sq_bandwidths.sqrt()
    pair_sq_bandwidths = bandwidths[:, None] * bandwidths[None, :]
    sq_thresholds = delta * pair_sq_bandwidths
    edge_mask = sq_distances < sq_thresholds
    del sq_thresholds, pair_sq_bandwidths

    if min_degree > 0:
        forced_indices = knn_indices[:, :min_degree]
        row_indices = torch.arange(n_samples, device=device).view(-1, 1)

        edge_mask[row_indices, forced_indices] = True
        edge_mask[forced_indices, row_indices] = True

    edge_mask.fill_diagonal_(include_self)
    indices = torch.nonzero(edge_mask, as_tuple=False).t().contiguous()
    del edge_mask

    # A_ij = exp(-d_ij^2 / (delta * temperature * sigma_i * sigma_j)).
    edge_rows, edge_cols = indices
    edge_sq_bandwidths = bandwidths[edge_rows] * bandwidths[edge_cols]
    edge_sq_distances = sq_distances[edge_rows, edge_cols]
    # ``delta`` controls both the cKNN connectivity radius and the Gaussian
    # decay scale, matching the original cKNN/fMRI-kernel interpretation.
    values = torch.exp(
        -edge_sq_distances / (delta * temperature * edge_sq_bandwidths)
    )
    if not torch.isfinite(values).all():
        raise ValueError('Non-finite kernel weights; rescale data or kernel parameters.')
    nonzero_mask = values != 0
    indices = indices[:, nonzero_mask]
    values = values[nonzero_mask]
    del edge_sq_bandwidths, edge_sq_distances, sq_distances

    # 4. Support and weights are already strictly symmetric; no duplicate fuzzy union.
    symmetric_affinity = torch.sparse_coo_tensor(
        indices, values, (n_samples, n_samples), check_invariants=False
    ).coalesce()

    # 5. Optional density correction; Markov normalization is owned by kernel_decomposition.
    return _apply_density_correction(symmetric_affinity, alpha), sq_bandwidths



def phate_kernel(data: Tensor, k_neighbors: int, decay: float = 40,
                 alpha: float = 1.0, thresh: float = 1e-4) -> tuple[Tensor, Tensor]:
    """Build a thresholded PHATE-style alpha-decay affinity matrix with self weights.

    k_neighbors includes self and sets the adaptive distance bandwidth, not a
    maximum edge count. Keep every directed weight >= thresh, symmetrize by
    averaging, then apply Coifman-Lafon alpha density correction. Markov
    normalization is owned by kernel_decomposition.
    Return the symmetric density-corrected affinity matrix and squared
    bandwidths sigma_i^2. Zero distance bandwidths use the nearest positive
    distance; coincident datasets use one.
    """
    # 1. Validate inputs.
    n_samples = _validate_kernel_data_and_k(data, k_neighbors)
    _validate_real_finite('decay', decay, positive=True)
    _validate_real_finite('alpha', alpha)
    _validate_real_finite('thresh', thresh)
    if not 0 < thresh < 1:
        raise ValueError('thresh must be strictly between zero and one.')

    # 2. Distances and bandwidths: sigma_i = d_i,(k).
    distances = torch.cdist(data, data, compute_mode='donot_use_mm_for_euclid_dist')
    distances.fill_diagonal_(0)
    if not torch.isfinite(distances).all():
        raise ValueError('Distances overflowed; rescale data or use float64.')

    # ``k_neighbors`` counts the sample itself as the zero-distance neighbor.
    knn_distances = torch.topk(
        distances,
        k=k_neighbors,
        largest=False,
        sorted=True,
    ).values
    
    bandwidths = _positive_bandwidths(knn_distances[:, -1], distances)

    # 3. Affinity: A_ij = exp(-(d_ij / sigma_i)^decay), retaining A_ij >= thresh.
    # Compare log((d/sigma)**decay) with the threshold before exponentiation.
    # This includes the full threshold radius and avoids overflow for large
    # distance ratios or decay values. Zero distances have unit affinity.
    log_power = distances.log() - bandwidths.log()[:, None]
    if not torch.finfo(data.dtype).tiny <= decay <= torch.finfo(data.dtype).max:
        log_power = log_power.double()
    log_power.mul_(decay)
    log_threshold = torch.as_tensor(thresh, dtype=torch.float64, device="cpu").log().neg().log().item()
    rows, cols = torch.nonzero(log_power <= log_threshold, as_tuple=True)
    values = torch.exp(-torch.exp(log_power[rows, cols])).to(data.dtype)
    values[rows == cols] = 1
    keep = values >= thresh
    rows, cols, values = rows[keep], cols[keep], values[keep]
    
    affinity = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        values,
        size=(n_samples, n_samples),
        check_invariants=False,
    ).coalesce()
    
    # 4. Arithmetic symmetrization: W = (A + A.T) / 2.
    affinity_transpose = affinity.t().coalesce()
    symmetric_affinity = (affinity + affinity_transpose).coalesce() * 0.5

    # 5. Density correction; Markov normalization is owned by kernel_decomposition.
    sq_bandwidths = bandwidths.square().clamp_min(torch.finfo(data.dtype).tiny)
    return _apply_density_correction(symmetric_affinity, alpha), sq_bandwidths


def _smooth_knn_dist(distances: Tensor, tol: float) -> tuple[Tensor, Tensor]:
    """Fit UMAP's default local connectivity and bandwidth, with self in column zero.

    The bandwidth target excludes self. Distance ties can make it unattainable;
    retain the finite bandwidth floor instead of rejecting such neighborhoods.
    """
    target = torch.as_tensor(distances.shape[1], dtype=torch.float64, device="cpu").log2().item()
    positive = distances.masked_fill(distances <= 0, torch.inf).amin(dim=1)
    rho = torch.where(torch.isfinite(positive), positive, torch.zeros_like(positive))
    diff = (distances[:, 1:] - rho[:, None]).clamp_min(0)
    lower = torch.zeros_like(rho)
    upper = torch.full_like(rho, torch.inf)
    bandwidths = torch.ones_like(rho)
    active = torch.ones_like(rho, dtype=torch.bool)
    for _ in range(64):
        mass = torch.exp(-diff / bandwidths[:, None]).sum(dim=1)
        active = active & ((mass - target).abs() >= tol)
        if not active.any():
            break
        too_large = mass > target
        upper = torch.where(active & too_large, bandwidths, upper)
        lower = torch.where(active & ~too_large, bandwidths, lower)
        midpoint = torch.where(torch.isinf(upper), bandwidths * 2, (lower + upper) * .5)
        bandwidths = torch.where(active, midpoint, bandwidths)
    mean_distance = torch.where(rho > 0, distances.mean(dim=1), distances.mean())
    floor = (1e-3 * mean_distance).clamp_min(torch.finfo(distances.dtype).tiny)
    return torch.maximum(bandwidths, floor), rho


def umap_kernel(
    data: Tensor,
    k_neighbors: int,
    alpha: float = 1.0,
    tol: float = 1e-5,
    *,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Return a density-corrected symmetric UMAP affinity matrix with self edges.

    k_neighbors includes self, placed first even with duplicate samples. Match
    umap-learn's default rho, log2(k) non-self target, 64-step bandwidth search
    and relative bandwidth floor. Directed self weights are one; fuzzy union
    preserves them before Coifman-Lafon alpha correction. Markov normalization
    is owned by kernel_decomposition.
    Returned values are the density-corrected affinity matrix and squared
    bandwidths sigma_i^2 for downstream Gaussian landmark/query projection.
    """
    # 1. Validate inputs.
    _validate_real_finite('alpha', alpha)
    _validate_real_finite('tol', tol, positive=True)

    device = data.device
    # 2. Chunked exact kNN distances and bandwidths: fit sigma_i and local connectivity rho_i.
    knn_distances, knn_indices, _ = _chunked_exact_knn(
        data, k_neighbors, squared=False, chunk_size=chunk_size,
    )
    n_samples = data.shape[0]
    bandwidths, rho = _smooth_knn_dist(knn_distances, tol)
    # 3. Affinity: A_ij = exp(-max(d_ij - rho_i, 0) / sigma_i) on kNN edges.
    weights = torch.exp(-(knn_distances - rho[:, None]).clamp_min(0) / bandwidths[:, None])
    weights[:, 0] = 1
    values = weights.reshape(-1)
    rows = torch.arange(n_samples, device=device).repeat_interleave(k_neighbors)
    cols = knn_indices.reshape(-1)
    
    affinity = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        values,
        size=(n_samples, n_samples),
        check_invariants=False,
    ).coalesce()
    # 4. Fuzzy union: W = A + A.T - A * A.T (elementwise product).
    affinity_transpose = affinity.t().coalesce()
    symmetric_affinity = (affinity + affinity_transpose - affinity * affinity_transpose).coalesce()

    # 5. Density correction; Markov normalization is owned by kernel_decomposition.
    sq_bandwidths = bandwidths.square().clamp_min(torch.finfo(data.dtype).tiny)
    return _apply_density_correction(symmetric_affinity, alpha), sq_bandwidths


def _sample_landmark_affinities(
    batch: Tensor,
    centroids: Tensor,
    k_neighbors: int,
    delta: float = 1.0,
    *,
    gamma: float = 1.0,
    landmark_sigmas: Tensor | None = None,
    chunk_size: int = 2048,
    need_bridge: bool = True,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor]:
    """Compute kNN landmark indices, FP64 symmetric bridge factors, row-normalized R_SC, sample scales, and landmark bandwidths."""
    if not isinstance(batch, Tensor) or not isinstance(centroids, Tensor):
        raise TypeError('batch and centroids must be torch.Tensor.')
    if (
        batch.layout != torch.strided
        or centroids.layout != torch.strided
        or batch.ndim != 2
        or centroids.ndim != 2
        or min(batch.shape) == 0
        or min(centroids.shape) == 0
        or batch.shape[1] != centroids.shape[1]
    ):
        raise ValueError('batch and centroids must be nonempty dense 2D tensors with matching feature count.')
    if batch.dtype not in (torch.float32, torch.float64) or centroids.dtype not in (torch.float32, torch.float64):
        raise TypeError('batch and centroids must have float32 or float64 dtype.')
    if batch.device != centroids.device or batch.dtype != centroids.dtype:
        raise ValueError('batch and centroids must share device and dtype.')
    if not torch.isfinite(batch).all() or not torch.isfinite(centroids).all():
        raise ValueError('batch and centroids must contain only finite values.')

    n_samples = batch.shape[0]
    n_clusters = centroids.shape[0]
    if isinstance(k_neighbors, bool) or not isinstance(k_neighbors, int):
        raise TypeError('k_neighbors must be an integer.')
    if not 1 <= k_neighbors <= n_clusters:
        raise ValueError(f'k_neighbors must be between 1 and {n_clusters}.')
    _validate_real_finite('delta', delta, positive=True)
    _validate_real_finite('gamma', gamma, positive=True)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer.')

    device, dtype = batch.device, batch.dtype
    if landmark_sigmas is None:
        lm_sq_bw = landmark_sq_bandwidths(centroids, k_neighbors, chunk_size=chunk_size)
    else:
        if not isinstance(landmark_sigmas, Tensor) or landmark_sigmas.ndim != 1 or landmark_sigmas.shape[0] != n_clusters:
            raise ValueError(f'landmark_sigmas must be a 1D tensor of length {n_clusters}.')
        if not torch.isfinite(landmark_sigmas).all() or (landmark_sigmas <= 0).any():
            raise ValueError('landmark_sigmas must be finite and strictly positive.')
        lm_sq_bw = landmark_sigmas.to(device=device, dtype=dtype)
    lm_sq_bw_d = lm_sq_bw.double().clamp_min(torch.finfo(torch.float64).tiny)

    knn_indices = torch.empty((n_samples, k_neighbors), dtype=torch.long, device=device)
    bridge_factors = (
        torch.empty((n_samples, k_neighbors), dtype=torch.float64, device=device)
        if need_bridge
        else None
    )
    r_sc_weights = torch.empty((n_samples, k_neighbors), dtype=dtype, device=device)
    sample_sigmas = torch.empty((n_samples,), dtype=dtype, device=device)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        sub = batch[start:end]
        distances = torch.cdist(
            sub, centroids, p=2, compute_mode='donot_use_mm_for_euclid_dist',
        )
        if not torch.isfinite(distances).all():
            raise ValueError('Distances overflowed; rescale data or use float64.')
        zeros = (distances == 0).sum()
        if zeros == distances.numel() and (sub[:, None, :] != centroids[None, :, :]).any():
            raise ValueError('Distances underflowed; rescale data or use float64.')
        distances.square_()
        if not torch.isfinite(distances).all() or (distances == 0).sum() != zeros:
            raise ValueError('Squared distances overflowed or underflowed; rescale data or use float64.')

        knn_sq_distances, chunk_indices = torch.topk(
            distances, k_neighbors, dim=1, largest=False, sorted=True,
        )
        scaled_d2 = knn_sq_distances.double() / (delta * lm_sq_bw_d[chunk_indices])
        if gamma != 1.0:
            scaled_d2 = scaled_d2.pow(gamma)
        log_weights = -scaled_d2
        if not torch.isfinite(log_weights).all():
            raise ValueError('Non-finite landmark affinity logits; rescale data or kernel parameters.')
        # Log-domain softmax equals A_im / sum_r A_ir everywhere with full FP64 precision,
        # seamlessly providing valid barycentric rows even when exp(log_weights) underflows.
        probs_d = torch.softmax(log_weights, dim=1)
        if bridge_factors is not None:
            weights_d = torch.exp(log_weights)
            row_sums = weights_d.sum(dim=1, keepdim=True)
            # Symmetric PSD factor b_{i,m} = sqrt(D_{S,ii}) * (R_{SC})_{i,m} so b_{i,l} * b_{i,m}
            # equals A_{i,l} * A_{i,m} / D_{S,ii} without early FP32 underflow or subnormal division.
            bridge_factors[start:end] = row_sums.sqrt() * probs_d

        knn_indices[start:end] = chunk_indices
        r_sc_weights[start:end] = probs_d.to(dtype=dtype)
        sample_sigmas[start:end] = lm_sq_bw[chunk_indices[:, 0]]

    return knn_indices, bridge_factors, r_sc_weights, sample_sigmas, lm_sq_bw


def bipartite_landmark_kernel(
    data: Tensor,
    centroids: Tensor,
    k_neighbors: int,
    delta: float = 1.0,
    *,
    gamma: float = 1.0,
    landmark_sigmas: Tensor | None = None,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build bipartite landmark kernel K_C = A^T D_S^{-1} A, transition R_SC, and sample scales.

    Each sample connects to its ``k_neighbors`` nearest landmarks with
    (super-)Gaussian affinities A_im = exp(-(d_im^2 / (delta * sigma_{C,m}^2))^gamma)
    scaled by each target landmark's own smoothed kNN squared bandwidth
    sigma_{C,m}^2 (computed on ``centroids`` when ``landmark_sigmas`` is None).
    The bipartite walk sample -> landmark -> sample -> landmark induces
    K_C = A^T D_S^{-1} A, accumulated in float64 from symmetric half-factors so
    P_C = D_C^{-1} K_C is strictly PSD under D_C^{1/2}. Any zero-degree landmark
    (e.g., high-dimensional anti-hub or duplicate centroid) is tethered to its
    k nearest landmarks via a tiny-mass rank-1 virtual-sample PSD bridge,
    degenerating to a self-loop only when genuinely disconnected.
    """
    knn_indices, bridge_factors, r_sc_weights, sample_sigmas, lm_sq_bw = _sample_landmark_affinities(
        data, centroids, k_neighbors, delta=delta,
        gamma=gamma, landmark_sigmas=landmark_sigmas, chunk_size=chunk_size,
        need_bridge=True,
    )
    assert bridge_factors is not None
    n_samples = data.shape[0]
    n_clusters = centroids.shape[0]
    device, dtype = data.device, data.dtype

    rows = torch.arange(n_samples, device=device).view(-1, 1).expand(-1, k_neighbors).reshape(-1)
    cols = knn_indices.reshape(-1)
    transition = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        r_sc_weights.reshape(-1),
        (n_samples, n_clusters),
        check_invariants=False,
    ).coalesce()

    pair_chunk = max(1, min(8192, (8 * 1024 * 1024) // max(k_neighbors * k_neighbors, 1)))
    landmark_kernel_d: Tensor | None = None
    for start in range(0, n_samples, pair_chunk):
        end = min(start + pair_chunk, n_samples)
        c = knn_indices[start:end]
        b = bridge_factors[start:end]
        r_idx = c[:, :, None].expand(-1, -1, k_neighbors).reshape(-1)
        c_idx = c[:, None, :].expand(-1, k_neighbors, -1).reshape(-1)
        prod = (b[:, :, None] * b[:, None, :]).reshape(-1)
        nz = prod > 0.0
        chunk_kernel = torch.sparse_coo_tensor(
            torch.stack([r_idx[nz], c_idx[nz]]),
            prod[nz],
            (n_clusters, n_clusters),
            device=device,
            dtype=torch.float64,
            check_invariants=False,
        ).coalesce()
        landmark_kernel_d = (
            chunk_kernel if landmark_kernel_d is None
            else (landmark_kernel_d + chunk_kernel).coalesce()
        )
    assert landmark_kernel_d is not None

    min_safe_deg = max(float(torch.finfo(dtype).tiny) * max(n_clusters, 1) * 64.0, 1e-30)
    if landmark_kernel_d._nnz() > 0:
        d_c = torch.sparse.sum(landmark_kernel_d, dim=1).to_dense()
    else:
        d_c = torch.zeros(n_clusters, device=device, dtype=torch.float64)

    zero_deg = torch.nonzero(d_c <= min_safe_deg, as_tuple=True)[0]
    if zero_deg.numel():
        active_deg = d_c[d_c > min_safe_deg]
        if active_deg.numel():
            eps_iso = max(1e-6 * float(active_deg.median().item()), min_safe_deg * 1e6)
        else:
            eps_iso = 1.0
        lm_sq_bw_d = lm_sq_bw.double().clamp_min(torch.finfo(torch.float64).tiny)
        for s in range(0, zero_deg.numel(), chunk_size):
            iso_ids = zero_deg[s : s + chunk_size]
            iso_centers = centroids.index_select(0, iso_ids)
            iso_sq = torch.cdist(
                iso_centers, centroids, p=2, compute_mode='donot_use_mm_for_euclid_dist',
            ).square()
            # Force self first so duplicate centroids always retain positive diagonal degree.
            iso_local = torch.arange(iso_ids.numel(), device=device)
            iso_sq[iso_local, iso_ids] = -1.0
            iso_knn_sq, iso_knn_idx = torch.topk(
                iso_sq, k_neighbors, dim=1, largest=False, sorted=True,
            )
            iso_knn_sq[:, 0] = 0.0
            iso_scaled = iso_knn_sq.double() / (delta * lm_sq_bw_d[iso_knn_idx])
            if gamma != 1.0:
                iso_scaled = iso_scaled.pow(gamma)
            iso_aff = torch.exp(-iso_scaled)
            iso_mass = iso_aff.sum(dim=1, keepdim=True)
            iso_factor = (eps_iso ** 0.5) * iso_aff / iso_mass.sqrt()
            iso_r = iso_knn_idx[:, :, None].expand(-1, -1, k_neighbors).reshape(-1)
            iso_c = iso_knn_idx[:, None, :].expand(-1, k_neighbors, -1).reshape(-1)
            iso_prod = (iso_factor[:, :, None] * iso_factor[:, None, :]).reshape(-1)
            iso_nz = iso_prod > 0.0
            bridge_chunk = torch.sparse_coo_tensor(
                torch.stack([iso_r[iso_nz], iso_c[iso_nz]]),
                iso_prod[iso_nz],
                (n_clusters, n_clusters),
                device=device,
                dtype=torch.float64,
                check_invariants=False,
            ).coalesce()
            landmark_kernel_d = (landmark_kernel_d + bridge_chunk).coalesce()

    landmark_kernel_d = ((landmark_kernel_d + landmark_kernel_d.t()) * 0.5).coalesce()
    out_vals = landmark_kernel_d.values().to(dtype=dtype)
    keep = out_vals > 0
    landmark_kernel = torch.sparse_coo_tensor(
        landmark_kernel_d.indices()[:, keep],
        out_vals[keep],
        (n_clusters, n_clusters),
        device=device,
        dtype=dtype,
        check_invariants=False,
    ).coalesce()

    return landmark_kernel, transition, sample_sigmas


def compute_markov_with_clusters(
    batch: Tensor,
    centroids: Tensor,
    k_neighbors: int,
    delta: float = 1.0,
    *,
    gamma: float = 1.0,
    landmark_sigmas: Tensor | None = None,
    chunk_size: int = 2048,
) -> Tensor:
    """Return sparse row-normalized query-to-landmark probabilities R_SC = D_S^{-1} A.

    Uses each target landmark's smoothed kNN squared bandwidth sigma_{C,m}^2
    (reusing ``landmark_sigmas`` when provided, or computing it from ``centroids``).
    """
    knn_indices, _, r_sc_weights, _, _ = _sample_landmark_affinities(
        batch, centroids, k_neighbors, delta=delta,
        gamma=gamma, landmark_sigmas=landmark_sigmas, chunk_size=chunk_size,
        need_bridge=False,
    )
    n_samples = batch.shape[0]
    n_clusters = centroids.shape[0]
    device = batch.device

    rows = torch.arange(n_samples, device=device).view(-1, 1).expand(-1, k_neighbors).reshape(-1)
    cols = knn_indices.reshape(-1)
    transition = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        r_sc_weights.reshape(-1),
        (n_samples, n_clusters),
        check_invariants=False,
    ).coalesce()
    return transition
