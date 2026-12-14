import torch
from torch import Tensor

def sqrt_diffusion_probabilities(
    probabilities: Tensor,
    eps: float = 1e-12,
    *,
    validate: bool = True,
) -> Tensor:
    """Validate probability rows and return their normalized square roots."""
    if validate:
        if (isinstance(eps, bool)
                or not torch.isfinite(torch.as_tensor(eps, dtype=torch.float64, device="cpu"))
                or not 0 < eps < 1):
            raise ValueError("eps must be finite and strictly between zero and one.")
        if probabilities.dim() != 2 or 0 in probabilities.shape:
            raise ValueError("probabilities must be a nonempty 2D matrix.")
    rows = probabilities.detach()
    if rows.layout != torch.strided:
        rows = rows.to_dense()
    # Keep double precision for numerical audits; promote low precision to FP32.
    if rows.dtype != torch.float64:
        rows = rows.float()
    if validate:
        if not torch.isfinite(rows).all() or (rows < -eps).any():
            raise ValueError("probabilities must be finite and nonnegative.")
    rows = rows.clamp_min(0)
    mass = rows.sum(dim=1, keepdim=True)
    if validate:
        if (mass <= 0).any():
            raise ValueError("probability rows must have positive mass.")
    else:
        mass = mass.clamp_min(eps)
    return (rows / mass).sqrt()


def _pairwise_squared_differences(
    roots_a: Tensor,
    roots_b: Tensor,
    rows: Tensor,
    cols: Tensor,
    total_entries: int,
) -> Tensor:
    """Compute ||roots_a[rows] - roots_b[cols]||_2^2 without full cdist when sparse."""
    if rows.numel() * 4 > total_entries:
        return torch.cdist(
            roots_a, roots_b, p=2, compute_mode='donot_use_mm_for_euclid_dist',
        ).square()[rows, cols]
    h2 = torch.empty(rows.numel(), device=roots_a.device, dtype=roots_a.dtype)
    for start in range(0, rows.numel(), 4096):
        stop = min(start + 4096, rows.numel())
        h2[start:stop] = (roots_a[rows[start:stop]] - roots_b[cols[start:stop]]).square().sum(dim=1)
    return h2


def diffusion_similarity(probabilities: Tensor, eps: float = 1e-12) -> Tensor:
    """Bhattacharyya similarities between probability rows on one reference set."""
    roots = sqrt_diffusion_probabilities(probabilities, eps)
    similarities = roots @ roots.T
    similarities = (similarities + similarities.T) * 0.5
    close = torch.triu(similarities > 0.99, diagonal=1)
    rows, cols = torch.nonzero(close, as_tuple=True)
    if rows.numel():
        h2 = _pairwise_squared_differences(roots, roots, rows, cols, similarities.numel())
        refined = (1.0 - 0.5 * h2).clamp(0.0, 1.0)
        similarities[rows, cols] = refined
        similarities[cols, rows] = refined
    similarities.clamp_(max=1.0)
    similarities.fill_diagonal_(1.0)
    return similarities


_DIFFUSION_METRICS = ("bhattacharyya", "fisher_rao", "hellinger")


def _validate_diffusion_metric(metric: str) -> str:
    if metric not in _DIFFUSION_METRICS:
        raise ValueError(
            f"Unsupported diffusion_metric {metric!r}; expected one of {_DIFFUSION_METRICS}."
        )
    return metric


def _diffusion_distance_from_similarity(
    similarities: Tensor,
    eps: float = 1e-12,
    *,
    metric: str = "bhattacharyya",
) -> Tensor:
    """Convert Bhattacharyya affinities G to distances without changing shape, device or dtype.

    Callers supply affinities and own symmetry, diagonal and neighbor policies.
    """
    _validate_diffusion_metric(metric)
    if metric == "bhattacharyya":
        # Clipping keeps zero affinities finite and roundoff above one at zero distance.
        return ((-2 * similarities.clamp(eps, 1).log()) + 0.0).sqrt()
    if metric == "fisher_rao":
        return 2.0 * similarities.clamp(0.0, 1.0).acos()
    return (2.0 * (1.0 - similarities.clamp(0.0, 1.0)).clamp_min(0.0)).sqrt()


def _block_diffusion_distances(
    roots_a: Tensor,
    roots_b: Tensor,
    eps: float = 1e-12,
    *,
    symmetric_prefix: int = 0,
    close_threshold: float = 0.99,
    metric: str = "bhattacharyya",
) -> Tensor:
    """Compute diffusion distances from square-root rows with cancellation-free near-1 refinement."""
    _validate_diffusion_metric(metric)
    similarities = roots_a @ roots_b.T
    if symmetric_prefix > 0:
        diagonal = similarities[:, :symmetric_prefix]
        similarities[:, :symmetric_prefix] = (diagonal + diagonal.T) * 0.5
    distances = _diffusion_distance_from_similarity(similarities, eps, metric=metric)
    close = similarities > close_threshold
    if symmetric_prefix > 0:
        close[:, :symmetric_prefix].triu_(diagonal=1)
    rows, cols = torch.nonzero(close, as_tuple=True)
    if rows.numel():
        h2 = _pairwise_squared_differences(roots_a, roots_b, rows, cols, similarities.numel())
        if metric == "bhattacharyya":
            min_arg = max(eps - 1.0, -1.0 + float(torch.finfo(roots_a.dtype).eps))
            refined = ((-2 * torch.log1p((-0.5 * h2).clamp(min=min_arg, max=0.0))) + 0.0).sqrt()
        elif metric == "fisher_rao":
            refined = 2.0 * (0.5 * h2.clamp_min(0.0).sqrt()).clamp(0.0, 1.0).asin()
        else:
            refined = h2.clamp_min(0.0).sqrt()
        distances[rows, cols] = refined
        if symmetric_prefix > 0:
            in_square = cols < symmetric_prefix
            if in_square.any():
                distances[cols[in_square], rows[in_square]] = refined[in_square]
    if symmetric_prefix > 0:
        distances[:, :symmetric_prefix].fill_diagonal_(0)
    return distances


def diffusion_distance_from_roots(
    roots: Tensor,
    eps: float = 1e-12,
    *,
    block_size: int | None = None,
    output_device: torch.device | str | None = None,
    metric: str = "bhattacharyya",
) -> Tensor:
    """Return pairwise diffusion distances from pre-validated normalized square-root probability rows."""
    _validate_diffusion_metric(metric)
    n = roots.shape[0]
    if block_size is not None and (isinstance(block_size, bool) or
                                   not isinstance(block_size, int) or block_size < 1):
        raise ValueError("block_size must be a positive integer.")
    if block_size is None or block_size >= n:
        distances = _block_diffusion_distances(roots, roots, eps, symmetric_prefix=n, metric=metric)
        return distances if output_device is None else distances.to(output_device)
    distances = torch.empty(n, n, dtype=roots.dtype,
                            device=roots.device if output_device is None else output_device)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        # Compute each off-diagonal block once and mirror it. Near G=1,
        # _block_diffusion_distances refines from square-root differences to avoid cancellation.
        block = _block_diffusion_distances(
            roots[start:stop], roots[start:], eps, symmetric_prefix=stop - start, metric=metric,
        ).to(distances.device)
        distances[start:stop, start:] = block
        distances[start:, start:stop] = block.T
    distances.fill_diagonal_(0)
    return distances


def diffusion_distance_matrix(
    probabilities: Tensor,
    eps: float = 1e-12,
    *,
    block_size: int | None = None,
    output_device: torch.device | str | None = None,
    metric: str = "bhattacharyya",
) -> Tensor:
    """Return pairwise diffusion distances, with zero distance between exactly equal input rows.

    block_size limits similarity computation to that many rows at a time.
    output_device selects storage for the full O(N^2) result; by default it
    follows the input device. Normalized roots require O(N*C) input-device memory.
    """
    roots = sqrt_diffusion_probabilities(probabilities, eps)
    return diffusion_distance_from_roots(
        roots, eps, block_size=block_size, output_device=output_device, metric=metric,
    )


def pairwise_distance_loss(
    target_pts: Tensor | None,
    pred_pts: Tensor,
    method: str = "mds",
    eps: float = 1e-6,
    *,
    target_distances: Tensor | None = None,
    distance_floor: float | None = None,
    lmds_tau: float = 10.0,
    logstress_sigma: float = 0.3,
) -> Tensor:
    """Compare pairwise distances in target and predicted layouts.

    Supports ``lmds`` (Ball Hinge Local MDS: squared metric stress on local
    pairs ``d_high <= 0.5 * d_mean`` plus one-sided quadratic hinge repulsion
    ``lmds_tau * mean(ReLU(d_high - d_hat)^2)`` on non-local pairs
    ``d_high > 0.5 * d_mean``) and four concrete Box-Cox Stress cases:
    ``mds`` (1, 0), ``sammon`` (1, -1), ``mcgee`` (1, -2), and shifted
    ``logstress`` (0, 0).
    ``distance_floor`` fixes the shared global floor across batches for
    ``sammon`` and ``mcgee``; if omitted, a batch-relative floor is used.
    ``logstress_sigma`` sets the positive shift in ``logstress``.
    """
    n = pred_pts.size(0)
    if target_pts is not None and target_pts.size(0) != n:
        raise ValueError("target_pts and pred_pts must have the same batch size.")
    if n < 2:
        return pred_pts.sum() * 0.0

    if target_distances is None:
        if target_pts is None:
            raise ValueError("Provide target_pts or target_distances.")
        d_high_matrix = torch.cdist(target_pts, target_pts, p=2)
    else:
        if target_distances.shape != (n, n):
            raise ValueError("target_distances must have shape [B, B].")
        d_high_matrix = target_distances.detach().to(pred_pts)
    d_hat_matrix = torch.cdist(pred_pts, pred_pts, p=2)

    if method == "lmds":
        if isinstance(lmds_tau, bool) or not torch.isfinite(torch.as_tensor(lmds_tau)) or lmds_tau < 0:
            raise ValueError("lmds_tau must be finite and nonnegative.")
        with torch.no_grad():
            n_off = float(n * (n - 1))
            d_mean = (d_high_matrix.sum() - d_high_matrix.diagonal().sum()) / n_off
            is_local = d_high_matrix <= (0.5 * d_mean)
            is_local.fill_diagonal_(False)
            n_loc = is_local.sum()
            n_non = (n * (n - 1)) - n_loc
            zero = pred_pts.new_tensor(0.0)
            inv_loc = torch.where(n_loc > 0, 1.0 / n_loc.clamp_min(1).to(pred_pts.dtype), zero)
            w_non = torch.where(n_non > 0, float(lmds_tau) / n_non.clamp_min(1).to(pred_pts.dtype), zero)
            scale = torch.where(is_local, inv_loc, w_non)
            scale.fill_diagonal_(0.0)
        diff = d_hat_matrix - d_high_matrix
        err = torch.where(is_local, diff, (-diff).clamp_min(0.0))
        return (scale * err.square()).sum()

    indices = torch.triu_indices(n, n, offset=1, device=pred_pts.device)
    d_high = d_high_matrix[indices[0], indices[1]]
    d_hat = d_hat_matrix[indices[0], indices[1]]

    if method == "mds":
        return torch.mean((d_high - d_hat) ** 2)

    if method == "logstress":
        if not torch.isfinite(torch.as_tensor(logstress_sigma)) or logstress_sigma <= 0:
            raise ValueError("logstress_sigma must be finite and positive.")
        sig = float(logstress_sigma)
        scale = (1.0 + sig) ** 2
        w = ((1.0 + sig) / (d_high + sig)).square() * (1.0 - d_high).clamp_min(0.0)
        comp = scale * (torch.log(d_hat + sig) - torch.log(d_high + sig)).square()
        stretch = w * (d_hat - d_high).square()
        return torch.where(d_hat <= d_high, comp, stretch).mean()

    if method in ("sammon", "mcgee"):
        if distance_floor is not None:
            if not torch.isfinite(torch.as_tensor(distance_floor)) or distance_floor <= 0:
                raise ValueError("distance_floor must be finite and positive.")
            floor = torch.as_tensor(distance_floor, device=pred_pts.device, dtype=pred_pts.dtype)
        else:
            floor = d_high.mean() * 0.001
        floor_safe = floor.clamp_min(eps)
        d_safe = torch.clamp(d_high, min=floor_safe)
        if method == "sammon":
            return torch.mean((d_high - d_hat) ** 2 / d_safe)
        return torch.mean(((d_high - d_hat) / d_safe) ** 2)

    raise ValueError(f"pairwise_distance_loss: unsupported method {method!r}")


def pairwise_ce_loss(
    target_similarities: Tensor,
    pred_pts: Tensor,
    *,
    tau: float = 1.0,
    normalize_p: bool = True,
) -> Tensor:
    """Cross entropy against row-normalized Student-t affinities.

    tau > 0 sets the squared-distance scale in w(d)=1/(1+d**2/tau).

    normalize_p controls only P. Q is always normalized over off-diagonal
    entries in each row. With normalize_p=True (default), return the mean
    per-row cross entropy -sum_{j != i} P_ij * log(Q_ij) / n (keeping O(log B)
    scale across batch sizes), omitting the target entropy term because P is
    detached from the predicted coordinates.
    With normalize_p=False, average -P*log(Q) over all off-diagonal entries
    using the raw target affinities as weights.
    """
    n = pred_pts.shape[0]
    if pred_pts.dim() != 2 or target_similarities.shape != (n, n):
        raise ValueError("Expected pred_pts [B, d] and target_similarities [B, B].")
    if not torch.isfinite(torch.as_tensor(tau)) or tau <= 0:
        raise ValueError("tau must be finite and positive.")
    if n < 2:
        return pred_pts.sum() * 0.0
    target = target_similarities.detach().to(device=pred_pts.device, dtype=pred_pts.dtype)
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("target_similarities must be finite and nonnegative.")
    mask = ~torch.eye(n, device=pred_pts.device, dtype=torch.bool)
    weights = target.masked_fill(~mask, 0)
    P = weights
    if normalize_p:
        mass = weights.sum(dim=1, keepdim=True)
        if (mass <= 0).any():
            raise ValueError("Each target row must have positive off-diagonal mass.")
        P = weights / mass
    # Normalize in log space without sqrt+square or MM cancellation.
    if pred_pts.shape[1] <= 16:
        squared_distances = (pred_pts[:, None, :] - pred_pts[None, :, :]).square().sum(dim=-1)
    else:
        squared_distances = torch.cdist(
            pred_pts, pred_pts, p=2, compute_mode='donot_use_mm_for_euclid_dist',
        ).square()
    logits = (-torch.log1p(squared_distances / tau)).masked_fill(~mask, -torch.inf)
    log_Q = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_Q = log_Q[mask]
    P = P[mask]
    if normalize_p:
        return -(P * log_Q).sum() / n
    return -torch.mean(P * log_Q)
