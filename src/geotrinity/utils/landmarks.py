import torch
from torch import Tensor


_LANDMARK_METHODS = ("kmeans", "mbk", "kcentroid", "dams", "pps")


def parse_landmarks_config(
    landmarks: int | tuple[str, int] | list | None,
) -> tuple[str, int] | None:
    """Validate and normalize a ``landmarks`` spec into ``(method, count)`` or ``None``."""
    if landmarks is None:
        return None
    if isinstance(landmarks, bool):
        raise TypeError("landmarks must be None, a positive int, or a (method, count) pair.")
    if isinstance(landmarks, int):
        if landmarks < 1:
            raise ValueError("landmarks count must be a positive integer.")
        return ("kmeans", landmarks)
    if isinstance(landmarks, (tuple, list)):
        if len(landmarks) != 2:
            raise ValueError("landmarks tuple must have length 2: (method, count).")
        method, count = landmarks
        if not isinstance(method, str) or method not in _LANDMARK_METHODS:
            raise ValueError(
                f"Unsupported landmark method: {method!r}. Expected one of: {', '.join(_LANDMARK_METHODS)}."
            )
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("landmarks count must be a positive integer.")
        if count < 1:
            raise ValueError("landmarks count must be a positive integer.")
        return (method, count)
    raise TypeError("landmarks must be None, a positive int, or a (method, count) pair.")


def landmark_sampling(
    data: Tensor,
    method: str,
    n_clusters: int,
    *,
    seed: int | None = None,
    log_fn=None,
) -> tuple[Tensor, Tensor]:
    """Dispatch landmark selection with one method-local random generator."""
    if not isinstance(method, str):
        raise TypeError("method must be a string.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an int or None.")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=data.device)
        generator.manual_seed(seed)

    if method == "kmeans":
        return kmeans_pytorch(data, n_clusters, generator=generator)
    if method == "mbk":
        return minibatch_kmeans_pytorch(data, n_clusters, generator=generator)
    if method == "dams":
        return dams_sampling(data, n_clusters, generator=generator)
    if method == "kcentroid":
        return kcentroid_pytorch(data, n_clusters, generator=generator)
    if method == "pps":
        return pps_sampling(data, n_clusters, log_fn=log_fn)
    raise ValueError(
        "Unsupported landmark method. Expected one of: "
        "mbk, kmeans, kcentroid, dams, pps."
    )


def _validate_n_clusters(n_samples: int, n_clusters: int, message: str = "n_clusters must be smaller than n_samples.") -> None:
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int):
        raise TypeError("n_clusters must be an integer.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive.")
    if n_clusters >= n_samples:
        raise ValueError(message)


def _validate_sampling_ratio(m_ratio: float) -> None:
    if m_ratio <= 0:
        raise ValueError("m_ratio must be positive.")


def _resolve_sampling_target(
    n_samples: int,
    n_clusters: int,
    m_ratio: float,
    *,
    reserve_one_sample: bool,
) -> int:
    """Resolve a bounded micro-cluster budget for landmark selection.

    The sample-ratio target adapts to data size, while the relative bounds
    prevent an excessive micro-cluster count when ``n_clusters`` is large or
    when the dataset is very large.  Two micro-clusters per landmark are the
    minimum useful budget for selection; eight preserves enough candidates for
    the density-aware scoring without reproducing the old fixed
    five-times lower bound at all scales.
    """
    upper = n_samples - 1 if reserve_one_sample else n_samples
    min_target = 2 * n_clusters
    max_target = 8 * n_clusters
    ratio_target = int(m_ratio * n_samples)
    target_m = min(max(ratio_target, min_target), max_target)
    target_m = min(target_m, upper)
    if target_m <= n_clusters:
        target_m = min(upper, max(min_target, n_clusters + 1))
    return target_m


def _scatter_labeled_sums(values: Tensor, labels: Tensor, n_bins: int) -> Tensor:
    n_features = values.size(1)
    sums = torch.zeros(n_bins, n_features, dtype=values.dtype, device=values.device)
    labels_exp = labels.unsqueeze(1).expand(-1, n_features)
    sums.scatter_add_(0, labels_exp, values)
    return sums


def _kmeans_plus_plus_indices(
    data: Tensor, n_clusters: int, chunk_size: int,
    generator: torch.Generator | None,
) -> Tensor:
    """Greedy D-squared seeding with 2 + floor(log(K)) local trials."""
    n_samples = len(data)
    indices = torch.empty(n_clusters, dtype=torch.long, device=data.device)
    indices[0] = torch.randint(n_samples, (), device=data.device, generator=generator)
    closest = (data - data[indices[0]]).square().sum(1)
    n_trials = 2 + int(torch.tensor(n_clusters, dtype=torch.float64).log().item())
    cache_candidates = n_samples * n_trials <= 50_000_000
    cand_closest = (
        torch.empty((n_samples, n_trials), dtype=closest.dtype, device=data.device)
        if cache_candidates
        else None
    )
    for step in range(1, n_clusters):
        if not torch.isfinite(closest).all():
            raise ValueError("Squared distances overflowed; rescale data or use float64.")
        largest = closest.max()
        if largest == 0:
            # No further reduction is possible (fewer unique points than K).
            indices[step:] = indices[0]
            break
        candidates = torch.multinomial(
            closest / largest, n_trials, replacement=True, generator=generator,
        )
        potentials = torch.zeros(n_trials, dtype=torch.float64, device=data.device)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            distances = torch.cdist(data[start:end], data[candidates]).square()
            updated = torch.minimum(distances, closest[start:end, None])
            if cand_closest is not None:
                cand_closest[start:end] = updated
            potentials += updated.double().sum(0)
        best_trial = int(potentials.argmin().item())
        index = candidates[best_trial]
        indices[step] = index
        if cand_closest is not None:
            closest = cand_closest[:, best_trial].clone()
        else:
            for start in range(0, n_samples, chunk_size):
                end = min(start + chunk_size, n_samples)
                squared = (data[start:end] - data[index]).square().sum(1)
                closest[start:end] = torch.minimum(closest[start:end], squared)
    return indices


def _is_same_clustering(labels: Tensor, other: Tensor, n_clusters: int) -> bool:
    """Match sklearn's label mapping check, ignoring cluster numbering.

    Inputs are aligned assignment vectors with labels in [0, n_clusters).
    Unused cluster IDs do not affect the comparison.
    """
    forward = torch.full((n_clusters,), n_clusters, dtype=labels.dtype, device=labels.device)
    forward.scatter_reduce_(0, labels, other, reduce="amin", include_self=True)
    if not torch.equal(forward[labels], other):
        return False
    reverse = torch.full((n_clusters,), n_clusters, dtype=labels.dtype, device=labels.device)
    reverse.scatter_reduce_(0, other, labels, reduce="amin", include_self=True)
    return torch.equal(reverse[other], labels)


@torch.no_grad()
def kmeans_pytorch(
    data: Tensor,
    n_clusters: int,
    max_iter: int = 300,
    *,
    init: str = "kmeans++",
    n_init: int | str = "auto",
    tol: float = 1e-4,
    chunk_size: int = 1024,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Dense, unweighted Lloyd K-means using PyTorch on the input device.

    Follows sklearn's greedy seeding, variance-scaled tolerance and empty-cell
    relocation. ``n_init='auto'`` runs once for kmeans++ and ten times for
    random initialization. A lower-inertia run replaces the best result only
    when its partition differs (ignoring label numbering), as in sklearn. Random
    streams and floating-point reductions differ from sklearn, so identical
    seeds do not imply identical results. The existing K < N contract remains.
    """
    if init not in ("random", "kmeans++"):
        raise ValueError("init must be 'random' or 'kmeans++'.")
    if data.dim() != 2 or data.shape[1] == 0:
        raise ValueError("data must have shape (n_samples, n_features) with features.")
    if data.is_complex():
        raise ValueError("data must be real-valued.")
    if data.dtype not in (torch.float32, torch.float64):
        data = data.float()
    for name, value in (("max_iter", max_iter), ("chunk_size", chunk_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not torch.isfinite(torch.as_tensor(tol, dtype=torch.float64)) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    if n_init == "auto":
        runs = 1 if init == "kmeans++" else 10
    elif isinstance(n_init, int) and not isinstance(n_init, bool) and n_init > 0:
        runs = n_init
    else:
        raise ValueError("n_init must be 'auto' or a positive integer.")
    n_samples, n_features = data.shape
    _validate_n_clusters(n_samples, n_clusters)
    if not torch.isfinite(data).all():
        raise ValueError("data must be finite.")
    mean = data.mean(0)
    x = data - mean
    threshold = x.var(dim=0, unbiased=False).mean() * tol
    best_inertia = float('inf')
    best_centroids = best_labels = None
    for _ in range(runs):
        if init == "kmeans++":
            indices = _kmeans_plus_plus_indices(x, n_clusters, chunk_size, generator)
        else:
            indices = torch.randperm(n_samples, device=x.device, generator=generator)[:n_clusters]
        centroids = x[indices].clone()
        previous_labels = torch.full((n_samples,), -1, dtype=torch.long, device=x.device)
        for _ in range(max_iter):
            labels = _assign_nearest_landmark_labels(x, centroids, chunk_size)
            counts = torch.bincount(labels, minlength=n_clusters)
            sums = torch.zeros((n_clusters, n_features), dtype=x.dtype, device=x.device)
            sums.index_add_(0, labels, x)
            relocated = False
            empty = torch.where(counts == 0)[0]
            if empty.numel():
                distances = (x - centroids[labels]).square().sum(1)
                available_scores = distances.masked_fill(counts[labels] <= 1, -1.0)
                if available_scores.max() > 0:
                    donor_remaining = counts.tolist()
                    empty_list = empty.tolist()
                    empty_cursor = 0
                    n_empty = len(empty_list)
                    moved_points: list[int] = []
                    moved_targets: list[int] = []
                    while empty_cursor < n_empty:
                        candidate_k = min(max(n_empty - empty_cursor, 1) * 2, n_samples)
                        top_vals, top_idx = available_scores.topk(candidate_k)
                        valid_mask = top_vals > 0
                        if not bool(valid_mask.any()):
                            break
                        cand_idx = top_idx[valid_mask]
                        cand_donors = labels[cand_idx]
                        for pt_idx, donor_id in zip(cand_idx.tolist(), cand_donors.tolist()):
                            if empty_cursor >= n_empty:
                                break
                            if donor_remaining[donor_id] > 1:
                                donor_remaining[donor_id] -= 1
                                moved_points.append(pt_idx)
                                moved_targets.append(empty_list[empty_cursor])
                                empty_cursor += 1
                            available_scores[pt_idx] = -1.0
                        if empty_cursor < n_empty:
                            exhausted = torch.tensor(donor_remaining, device=x.device) <= 1
                            available_scores.masked_fill_(exhausted[labels], -1.0)
                            if available_scores.max() <= 0:
                                break
                    if moved_points:
                        relocated = True
                        pts = torch.tensor(moved_points, dtype=torch.long, device=x.device)
                        donors = labels[pts]
                        targets = torch.tensor(moved_targets, dtype=torch.long, device=x.device)
                        sums.index_add_(0, donors, -x[pts])
                        counts.index_add_(0, donors, -torch.ones_like(donors))
                        sums[targets] = x[pts]
                        counts[targets] = 1
                        labels[pts] = targets
            new_centroids = sums / counts.clamp(min=1)[:, None]
            empty = counts == 0
            new_centroids[empty] = new_centroids[counts.argmax()].clone()
            shift = (new_centroids - centroids).square().mean()
            centroids = new_centroids
            if not relocated and (torch.equal(labels, previous_labels) or shift <= threshold):
                break
            previous_labels = labels
        labels = _assign_nearest_landmark_labels(x, centroids, chunk_size)
        inertia = (x - centroids[labels]).square().sum().item()
        if not torch.isfinite(torch.tensor(inertia, dtype=torch.float64)):
            raise ValueError("K-means distances overflowed; rescale data or use float64.")
        if best_labels is None or (
            inertia < best_inertia
            and not _is_same_clustering(labels, best_labels, n_clusters)
        ):
            best_inertia = inertia
            best_centroids, best_labels = centroids + mean, labels
    return best_centroids, best_labels


def minibatch_kmeans_pytorch(
    data: Tensor,
    n_clusters: int,
    max_iter: int = 100,
    batch_size: int = 5120,
    tol: float = 1e-4,
    *,
    assignment_chunk_size: int = 1024,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Use variance-scaled mean squared center shifts for convergence."""
    if data.dim() != 2 or data.shape[1] == 0:
        raise ValueError("data must have shape (n_samples, n_features) with features.")
    if data.is_complex():
        raise ValueError("data must be real-valued.")
    if data.dtype not in (torch.float32, torch.float64):
        data = data.float()
    for name, value in (
        ("max_iter", max_iter),
        ("batch_size", batch_size),
        ("assignment_chunk_size", assignment_chunk_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not torch.isfinite(torch.as_tensor(tol, dtype=torch.float64)) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    n_samples, n_features = data.shape
    _validate_n_clusters(n_samples, n_clusters)
    if not torch.isfinite(data).all():
        raise ValueError("data must be finite.")
    device, dtype = data.device, data.dtype
    threshold = data.double().var(dim=0, unbiased=False).mean() * tol

    init_idx = torch.randperm(
        n_samples,
        device=device,
        generator=generator,
    )[:n_clusters]
    centroids = data[init_idx].clone()

    total_counts = torch.zeros(n_clusters, device=device, dtype=dtype)

    for _ in range(max_iter):
        batch_idx = torch.randint(
            0,
            n_samples,
            (batch_size,),
            device=device,
            generator=generator,
        )
        x_batch = data[batch_idx]

        labels = _assign_nearest_landmark_labels(x_batch, centroids, assignment_chunk_size)

        batch_sums = torch.zeros(n_clusters, n_features, device=device, dtype=dtype)
        batch_counts = torch.zeros(n_clusters, device=device, dtype=dtype)
        ones = torch.ones(batch_size, device=device, dtype=dtype)

        batch_sums.index_add_(0, labels, x_batch)
        batch_counts.index_add_(0, labels, ones)

        mask = batch_counts > 0
        old_centroids = centroids.clone()

        total_counts[mask] += batch_counts[mask]
        eta = (batch_counts[mask] / total_counts[mask]).unsqueeze(1)

        batch_means = batch_sums[mask] / batch_counts[mask].unsqueeze(1)
        centroids[mask] = (1.0 - eta) * centroids[mask] + eta * batch_means

        empty = torch.where(~mask & (total_counts == 0))[0]
        if empty.numel() > 0:
            rand_idx = torch.randint(
                0,
                n_samples,
                (empty.numel(),),
                device=device,
                generator=generator,
            )
            centroids[empty] = data[rand_idx]

        shift = (centroids.double() - old_centroids.double()).square().mean()
        if shift <= threshold:
            break

    labels = _assign_nearest_landmark_labels(
        data,
        centroids,
        assignment_chunk_size,
    )

    return centroids, labels


def _assign_nearest_landmark_labels(data: Tensor, landmarks: Tensor, chunk_size: int) -> Tensor:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")

    labels = torch.empty(data.size(0), device=data.device, dtype=torch.long)
    for s in range(0, data.size(0), chunk_size):
        e = min(s + chunk_size, data.size(0))
        labels[s:e] = torch.argmin(torch.cdist(data[s:e], landmarks, p=2), dim=1)
    return labels


def _refine_landmarks_once(
    data: Tensor,
    landmarks: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Run one Lloyd-style center update and return consistent assignments.

    Empty landmark cells keep their selected center. Labels are recomputed
    after the update so the returned assignments correspond to the refined
    centers rather than to the pre-update centers.
    """
    labels = _assign_nearest_landmark_labels(data, landmarks, chunk_size)
    n_landmarks = landmarks.size(0)
    counts = torch.bincount(labels, minlength=n_landmarks)
    sums = _scatter_labeled_sums(data, labels, n_landmarks)
    nonempty = counts > 0
    refined = landmarks.clone()
    refined[nonempty] = (
        sums[nonempty]
        / counts[nonempty].to(data.dtype).unsqueeze(1)
    )
    refined_labels = _assign_nearest_landmark_labels(data, refined, chunk_size)
    return refined, refined_labels


def _minibatch_microclusters(
    data: Tensor,
    target_m: int,
    max_iter: int,
    batch_size: int,
    assignment_chunk_size: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    n_samples, _ = data.shape
    dtype = data.dtype
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("micro_batch_size must be a positive integer.")

    target_m = min(max(1, target_m), n_samples - 1)
    effective_batch_size = min(n_samples, max(batch_size, 2 * target_m))
    centroids, labels = minibatch_kmeans_pytorch(
        data,
        n_clusters=target_m,
        max_iter=max_iter,
        batch_size=effective_batch_size,
        assignment_chunk_size=assignment_chunk_size,
        generator=generator,
    )

    ns = torch.bincount(labels, minlength=target_m)
    sums = _scatter_labeled_sums(data, labels, target_m)

    mask = ns > 0
    ns_nonempty = ns[mask]
    centroids_nonempty = sums[mask] / ns_nonempty.to(dtype).unsqueeze(1)

    return centroids_nonempty, ns_nonempty


def _dams_select_landmarks_from_microclusters(
    data: Tensor,
    centroids_m: Tensor,
    ns_m: Tensor,
    n_clusters: int,
    aps_knn_k: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    device, dtype = data.device, data.dtype
    m = centroids_m.size(0)

    if m < n_clusters:
        raise ValueError(
            f'DAMS requested {n_clusters} landmarks, but only {m} nonempty microclusters '
            'are available. Reduce n_clusters or use another landmark method.'
        )
    if m == n_clusters:
        return _refine_landmarks_once(data, centroids_m, chunk_size)

    knn_dists, _ = _chunked_knn(centroids_m, aps_knn_k, chunk_size)

    d_local = knn_dists.mean(dim=1)
    sigma = d_local.median()
    if sigma == 0:
        positive = d_local[d_local > 0]
        sigma = positive.median() if positive.numel() else d_local.new_tensor(1)
    aps = ns_m.to(dtype) * torch.exp(-(d_local / sigma).pow(2))

    gmd = knn_dists[:, 0].mean()
    mean_ns = ns_m.to(dtype).mean()

    available = torch.ones(m, dtype=torch.bool, device=device)
    selected_mask = torch.zeros(m, dtype=torch.bool, device=device)
    min_dist_to_L = torch.full((m,), float('inf'), device=device, dtype=dtype)
    neg_inf = torch.tensor(float('-inf'), device=device, dtype=dtype)

    first = int(torch.argmax(aps).item())
    selected = [first]
    selected_mask[first] = True

    d_first = torch.cdist(centroids_m, centroids_m[first:first + 1]).squeeze(1)
    min_dist_to_L = torch.minimum(min_dist_to_L, d_first)
    w_first = ns_m[first].to(dtype) / mean_ns
    R_first = gmd / torch.log1p(w_first)
    available &= ~(d_first <= R_first)
    available[first] = False

    while len(selected) < n_clusters and bool(available.any()):
        score = torch.where(available, aps * min_dist_to_L, neg_inf)
        nxt = int(torch.argmax(score).item())
        selected.append(nxt)
        selected_mask[nxt] = True

        d_nxt = torch.cdist(centroids_m, centroids_m[nxt:nxt + 1]).squeeze(1)
        min_dist_to_L = torch.minimum(min_dist_to_L, d_nxt)
        w_nxt = ns_m[nxt].to(dtype) / mean_ns
        R_nxt = gmd / torch.log1p(w_nxt)
        available &= ~(d_nxt <= R_nxt)
        available[nxt] = False

    while len(selected) < n_clusters:
        candidate_mask = ~selected_mask
        if not bool(candidate_mask.any()):
            break

        score = torch.where(
            candidate_mask,
            aps * min_dist_to_L,
            neg_inf,
        )
        nxt = int(torch.argmax(score).item())
        if not torch.isfinite(score[nxt]):
            break

        selected.append(nxt)
        selected_mask[nxt] = True

        d_nxt = torch.cdist(
            centroids_m,
            centroids_m[nxt:nxt + 1],
        ).squeeze(1)
        min_dist_to_L.copy_(torch.minimum(min_dist_to_L, d_nxt))

    landmarks = centroids_m[torch.tensor(selected, device=device, dtype=torch.long)]
    return _refine_landmarks_once(data, landmarks, chunk_size)


def dams_sampling(
    data: Tensor,
    n_clusters: int,
    m_ratio: float = 0.10,
    micro_batch_size: int = 5120,
    micro_max_iter: int = 100,
    aps_knn_k: int = 10,
    chunk_size: int = 1024,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """DAMS variant using minibatch KMeans micro-clusters."""
    n_samples = data.size(0)

    _validate_n_clusters(n_samples, n_clusters)

    _validate_sampling_ratio(m_ratio)
    target_m = _resolve_sampling_target(
        n_samples,
        n_clusters,
        m_ratio,
        reserve_one_sample=True,
    )

    centroids_m, ns_m = _minibatch_microclusters(
        data,
        target_m=target_m,
        max_iter=micro_max_iter,
        batch_size=micro_batch_size,
        assignment_chunk_size=chunk_size,
        generator=generator,
    )

    return _dams_select_landmarks_from_microclusters(
        data,
        centroids_m,
        ns_m,
        n_clusters=n_clusters,
        aps_knn_k=aps_knn_k,
        chunk_size=chunk_size,
    )


def _chunked_knn(points: Tensor, knn_k: int, chunk_size: int, *,
                 return_distances: bool = True) -> tuple[Tensor | None, Tensor]:
    m = points.size(0)
    if m <= 1:
        return (
            torch.empty((m, 0), device=points.device, dtype=points.dtype) if return_distances else None,
            torch.empty((m, 0), device=points.device, dtype=torch.long),
        )

    k_eff = min(knn_k, m - 1)
    if k_eff < 1:
        raise ValueError("knn_k must be >= 1 when at least two points are available.")

    knn_dists = (torch.empty((m, k_eff), device=points.device, dtype=points.dtype)
                if return_distances else None)
    knn_idx = torch.empty((m, k_eff), device=points.device, dtype=torch.long)

    for s in range(0, m, chunk_size):
        e = min(s + chunk_size, m)
        d = torch.cdist(points[s:e], points, p=2)
        local_rows = torch.arange(e - s, device=points.device)
        global_rows = torch.arange(s, e, device=points.device)
        d[local_rows, global_rows] = float("inf")
        topk_d, topk_idx = torch.topk(
            d,
            k_eff,
            dim=1,
            largest=False,
            sorted=True,
        )
        if knn_dists is not None:
            knn_dists[s:e] = topk_d
        knn_idx[s:e] = topk_idx

    return knn_dists, knn_idx


def _select_landmark_representatives(
    data: Tensor, centroids: Tensor, labels: Tensor, chunk_size: int,
) -> Tensor:
    """Select nearest members; ties use the first sample, empty cells keep centers."""
    n_samples = data.shape[0]
    distances = torch.empty(n_samples, device=data.device, dtype=data.dtype)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        centers = centroids.index_select(0, labels[start:end])
        distances[start:end] = (data[start:end] - centers).square().sum(dim=1)

    minimum = torch.full((len(centroids),), float("inf"), device=data.device, dtype=data.dtype)
    minimum.scatter_reduce_(0, labels, distances, reduce="amin", include_self=True)
    indices = torch.arange(n_samples, device=data.device)
    candidates = torch.where(distances == minimum[labels], indices, n_samples)
    selected = torch.full((len(centroids),), n_samples, device=data.device, dtype=torch.long)
    selected.scatter_reduce_(0, labels, candidates, reduce="amin", include_self=True)
    nonempty = selected < n_samples
    representatives = centroids.clone()
    representatives[nonempty] = data.index_select(0, selected[nonempty])
    return representatives


def kcentroid_pytorch(
    data: Tensor,
    n_clusters: int,
    max_iter: int = 100,
    chunk_size: int = 1024,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Run K-means, then select the observed member nearest each center.

    Empty cells retain their centers. Labels are reassigned to the selected
    representatives; distance ties select the earliest member in input order.
    """
    if not data.is_floating_point():
        data = data.float()
    centroids, final_labels = kmeans_pytorch(
        data, n_clusters, max_iter=max_iter, chunk_size=chunk_size,
        generator=generator,
    )
    representatives = _select_landmark_representatives(
        data, centroids, final_labels, chunk_size,
    )
    labels = _assign_nearest_landmark_labels(data, representatives, chunk_size)
    return representatives, labels


@torch.no_grad()
def pps_sampling(
    data: Tensor,
    n_clusters: int,
    knn_k: int | None = None,
    order: int = 1,
    chunk_size: int = 1024,
    *,
    log_fn=None,
) -> tuple[Tensor, Tensor]:
    """Plum Pudding Sampling (PPS) from SUDE (Peng et al., Nat. Mach. Intell. 2025).

    Greedy landmark selection driven by Reverse-kNN counts with multi-order
    neighborhood suppression. Original author code:
    https://github.com/ZPGuiGroupWhu/sude/blob/master/sude_py/pps.py

    GeoTrinity-specific differences from the paper:
    - Accepts an explicit target K (n_clusters). Native PPS produces a
      data-dependent landmark count; we stop once K landmarks are selected.
      If neighborhood suppression exhausts candidates earlier, we back-fill
      the remaining slots via Farthest-Point Sampling (FPS) relative to all
      already-selected landmarks so new landmarks fill uncovered gaps rather
      than clumping near dense cores.
    - knn_k defaults to None: round(N/K), clamped to [1, min(N-1, 200)].
      This is a heuristic neighborhood budget, not a guaranteed landmark count.
      Passing knn_k=20 selects a fixed neighborhood size.
    - Builds KNN in the feature space supplied by the caller and returns
      landmarks in that same feature space.
    - kNN and label assignment stay on the input device while sequential greedy
      suppression runs on CPU to avoid per-iteration device synchronization.

    PCA is intentionally not performed inside PPS. Feature preprocessing is
    owned by the caller (for example, ``Trinity``), so landmark selection and
    subsequent graph construction use one consistent geometry.
    """
    if data.dim() != 2 or data.shape[1] == 0:
        raise ValueError("data must have shape (n_samples, n_features) with features.")
    if data.is_complex():
        raise ValueError("data must be real-valued.")
    if data.dtype not in (torch.float32, torch.float64):
        data = data.float()
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    device = data.device
    n_samples, _ = data.shape

    _validate_n_clusters(n_samples, n_clusters)
    if not torch.isfinite(data).all():
        raise ValueError("data must be finite.")

    if knn_k is None:
        knn_k_auto = round(n_samples / n_clusters)
        knn_k = max(1, min(n_samples - 1, 200, knn_k_auto))

    if isinstance(knn_k, bool) or not isinstance(knn_k, int) or knn_k < 1:
        raise ValueError("knn_k must be a positive integer.")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer.")

    k_eff = min(knn_k, n_samples - 1)

    _, knn_idx = _chunked_knn(data, k_eff, chunk_size, return_distances=False)

    rnn = torch.bincount(knn_idx.flatten(), minlength=n_samples)

    id_sort = torch.argsort(rnn, descending=True, stable=True)
    knn_cpu = knn_idx.cpu()
    id_sort_list = id_sort.cpu().tolist()
    available = torch.ones(n_samples, dtype=torch.bool, device="cpu")
    rm_mask = torch.zeros(n_samples, dtype=torch.bool, device="cpu") if order > 1 else None
    id_samp: list[int] = []

    for head in id_sort_list:
        if not bool(available[head]):
            continue

        id_samp.append(head)

        if len(id_samp) >= n_clusters:
            break

        if order == 1:
            available[head] = False
            available[knn_cpu[head]] = False
            continue

        assert rm_mask is not None
        rm_mask[head] = True
        frontier = torch.tensor([head], dtype=torch.long)
        touched = [frontier]
        for _ in range(order):
            neighbors = knn_cpu[frontier].reshape(-1)
            if neighbors.numel() == 0:
                break
            new_nodes = torch.unique(neighbors[~rm_mask[neighbors]])
            if new_nodes.numel() == 0:
                break
            rm_mask[new_nodes] = True
            touched.append(new_nodes)
            frontier = new_nodes
        for nodes in touched:
            available[nodes] = False
            rm_mask[nodes] = False

    greedy_count = len(id_samp)
    if greedy_count < n_clusters:
        # Farthest-Point Sampling relative to all selected landmarks fills
        # uncovered gaps without clumping next to dense-core round-1 landmarks.
        base_idx = torch.tensor(id_samp, dtype=torch.long, device=device)
        base_pts = data[base_idx]
        min_dist_sq = torch.empty(n_samples, dtype=data.dtype, device=device)
        for s in range(0, n_samples, chunk_size):
            e = min(s + chunk_size, n_samples)
            min_dist_sq[s:e] = torch.cdist(data[s:e], base_pts, p=2).square().amin(dim=1)
        min_dist_sq[base_idx] = -1.0
        for _ in range(n_clusters - greedy_count):
            nxt = int(torch.argmax(min_dist_sq).item())
            id_samp.append(nxt)
            min_dist_sq[nxt] = -1.0
            nxt_pt = data[nxt]
            for s in range(0, n_samples, chunk_size):
                e = min(s + chunk_size, n_samples)
                d_sq = (data[s:e] - nxt_pt).square().sum(dim=1)
                min_dist_sq[s:e] = torch.minimum(min_dist_sq[s:e], d_sq)

    sel_tensor = torch.tensor(id_samp[:n_clusters], dtype=torch.long, device=device)

    if log_fn is not None:
        fps_backfill = max(0, len(sel_tensor) - greedy_count)
        log_fn(
            f"PPS: knn_k={k_eff}, order={order}, target={n_clusters}, "
            f"greedy={greedy_count}, fps_backfill={fps_backfill} "
            f"({fps_backfill / n_clusters:.1%})"
        )
    landmarks = data[sel_tensor]

    labels = _assign_nearest_landmark_labels(data, landmarks, chunk_size)

    return landmarks, labels
