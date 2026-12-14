# Vendored from https://github.com/fcarli/parametric_umap/tree/main/parametric_umap
# Upstream commit: 8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6
# Local adaptations are documented in UPSTREAM.md; BSD-3-Clause, see LICENSE.
# Smooth-kNN and membership rules adapted from umap-learn 0.5.12, umap/umap_.py.
# Copyright (c) 2017, Leland McInnes; BSD-3-Clause, see LICENSE and UPSTREAM.md.
"""Local Torch exact kNN, smooth scales and fuzzy memberships."""

from collections import OrderedDict
from threading import RLock
from time import perf_counter

import torch


def resolve_device(device=None):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                        if device is None or str(device) == 'auto' else device)


@torch.no_grad()
def exact_knn(X, k, *, device=None, block_size=1024, query_block_size=None, ref_block_size=None):
    """Exact blocked kNN; k includes self in column zero.

    Both query and reference axes are blocked. No N-by-N distance tensor is
    allocated. Direct cdist avoids cancellation in the matrix-product path for
    close/duplicate points. Results and graph operations stay on the selected
    device; default selection prefers CUDA, otherwise CPU. No allocation fallback.
    Legacy block_size sets the query default; ref_block_size=None follows the
    effective query size. Increasing reference size reduces top-k merge calls
    at the cost of query_block_size * ref_block_size distance storage.
    """
    device = resolve_device(device)
    values = torch.as_tensor(X, dtype=torch.float32, device=device).detach().contiguous()
    if values.ndim != 2 or len(values) < 3 or not torch.isfinite(values).all():
        raise ValueError('UMAP graph requires at least three finite input samples.')
    if isinstance(k, bool) or not isinstance(k, int) or not 2 <= k < len(values):
        raise ValueError('UMAP graph k must satisfy 2 <= k < n_samples (including self).')
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError('kNN block_size must be a positive integer.')
    query_block_size = block_size if query_block_size is None else query_block_size
    ref_block_size = query_block_size if ref_block_size is None else ref_block_size
    for name, size in (('query_block_size', query_block_size), ('ref_block_size', ref_block_size)):
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f'{name} must be a positive integer.')
    n = len(values)
    neighbors = torch.empty((n, k), dtype=torch.long, device=values.device)
    distances = torch.zeros((n, k), dtype=torch.float32, device=values.device)
    neighbors[:, 0] = torch.arange(n, device=values.device)
    for start in range(0, n, query_block_size):
        stop = min(start + query_block_size, n)
        query = values[start:stop]
        best_dist = torch.empty((len(query), 0), dtype=torch.float32, device=values.device)
        best_idx = torch.empty((len(query), 0), dtype=torch.long, device=values.device)
        for ref_start in range(0, n, ref_block_size):
            ref_stop = min(ref_start + ref_block_size, n)
            block = torch.cdist(query, values[ref_start:ref_stop], p=2,
                                compute_mode='donot_use_mm_for_euclid_dist')
            # Mask by sample index, retaining different samples at zero distance.
            common_start, common_stop = max(start, ref_start), min(stop, ref_stop)
            if common_stop > common_start:
                diagonal = torch.arange(common_start, common_stop, device=values.device)
                block[diagonal-start, diagonal-ref_start] = float('inf')
            take = min(k-1, block.shape[1])
            local_dist, local_idx = block.topk(take, dim=1, largest=False, sorted=True)
            candidates = torch.cat((best_dist, local_dist), dim=1)
            indices = torch.cat((best_idx, local_idx + ref_start), dim=1)
            best_dist, order = candidates.topk(min(k-1, candidates.shape[1]), dim=1,
                                               largest=False, sorted=True)
            best_idx = indices.gather(1, order)
        distances[start:stop, 1:] = best_dist
        neighbors[start:stop, 1:] = best_idx
    return distances, neighbors


@torch.no_grad()
def smooth_knn_dist(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0,
                    *, block_size=1024):
    """Official smooth-kNN rules in Torch; neighbor column zero is self.

    Per-row convergence is frozen at tolerance 1e-5. Search arithmetic and
    outputs both use float32.
    """
    distances = torch.as_tensor(distances, dtype=torch.float32).detach()
    if distances.ndim != 2 or distances.shape[0] == 0 or distances.shape[1] < 2:
        raise ValueError('distances must have nonempty rows and at least two neighbors.')
    if not torch.isfinite(distances).all() or (distances < 0).any():
        raise ValueError('Neighbor distances must be finite and nonnegative.')
    parameters = torch.tensor([k, local_connectivity, bandwidth], dtype=torch.float32, device=distances.device)
    if not torch.isfinite(parameters[[0, 2]]).all() or k <= 1 or bandwidth <= 0:
        raise ValueError('k must exceed one and bandwidth must be finite and positive.')
    if not torch.isfinite(parameters[1]) or local_connectivity < 0:
        raise ValueError('local_connectivity must be finite and nonnegative.')
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in (n_iter, block_size)):
        raise ValueError('n_iter and block_size must be positive integers.')
    sigmas = torch.empty(len(distances), device=distances.device, dtype=torch.float32)
    rhos = torch.empty_like(sigmas)
    global_mean = distances.mean()
    index = int(parameters[1].floor().item())
    interpolation = local_connectivity - index
    target = (parameters[0].log2() * parameters[2]).item()
    for start in range(0, len(distances), block_size):
        d = distances[start:start+block_size]
        positive = (d > 0).sum(1)
        ordered = d.masked_fill(d == 0, float('inf')).sort(dim=1).values
        if index > 0:
            rho = ordered[:, min(index-1, d.shape[1]-1)]
            if interpolation > 1e-5:
                rho = rho + interpolation * (ordered[:, min(index, d.shape[1]-1)] - rho)
        else:
            rho = ordered[:, 0] * interpolation
        rho = torch.where(positive >= local_connectivity, rho, d.max(dim=1).values)
        rho = torch.where(positive > 0, rho, torch.zeros_like(rho))
        lo = torch.zeros(len(d), dtype=torch.float32, device=d.device)
        hi = torch.full_like(lo, float('inf'))
        mid = torch.ones_like(lo)
        active = torch.ones(len(d), dtype=torch.bool, device=d.device)
        delta = (d[:, 1:] - rho[:, None]).float().clamp_min(0)
        for _ in range(n_iter):
            psum = torch.exp(-delta / mid[:, None]).sum(1)
            active = active & ((psum-target).abs() >= 1e-5)
            above = psum > target
            hi = torch.where(active & above, mid, hi)
            lo = torch.where(active & ~above, mid, lo)
            next_mid = torch.where(torch.isinf(hi), mid*2, (lo+hi)/2)
            mid = torch.where(active, next_mid, mid)
        minimum = 1e-3 * torch.where(rho > 0, d.mean(1), global_mean)
        sigmas[start:start+len(d)] = torch.maximum(mid, minimum)
        rhos[start:start+len(d)] = rho
    return sigmas, rhos


@torch.no_grad()
def compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos,
                                 return_dists=False, bipartite=False):
    """Return flat Torch COO rows/columns/weights with official edge rules."""
    distances = torch.as_tensor(knn_dists, dtype=torch.float32).detach()
    neighbors = torch.as_tensor(knn_indices, dtype=torch.long, device=distances.device)
    sigma = torch.as_tensor(sigmas, dtype=torch.float32, device=distances.device).detach()
    rho = torch.as_tensor(rhos, dtype=torch.float32, device=distances.device).detach()
    if distances.ndim != 2 or neighbors.shape != distances.shape:
        raise ValueError('Neighbor indices and distances must have matching matrices.')
    n, k = distances.shape
    if sigma.shape != (n,) or rho.shape != (n,):
        raise ValueError('sigma and rho must contain one value per row.')
    valid = neighbors >= 0
    if (not (torch.isfinite(distances) | ~valid).all() or not torch.isfinite(sigma).all()
            or not torch.isfinite(rho).all() or ((distances < 0) & valid).any()
            or (sigma < 0).any() or (rho < 0).any() or (neighbors < -1).any()):
        raise ValueError('Invalid neighbor distances, indices or scales.')
    if not bipartite and (neighbors >= n).any():
        raise ValueError('Neighbor index exceeds sample count.')
    rows = torch.arange(n, device=distances.device)[:, None].expand(n, k)
    delta = distances - rho[:, None]
    denominator = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
    weights = torch.exp(-delta.clamp_min(0) / denominator[:, None])
    weights = torch.where((delta <= 0) | (sigma[:, None] == 0), torch.ones_like(weights), weights)
    allowed = valid if bipartite else valid & (neighbors != rows)
    weights = torch.where(allowed, weights, torch.zeros_like(weights))
    # Missing entries retain zero row/column/distance, as official COO output.
    rows = torch.where(valid, rows, torch.zeros_like(rows))
    cols = torch.where(valid, neighbors, torch.zeros_like(neighbors))
    dists = torch.where(valid, distances, torch.zeros_like(distances)).reshape(-1) if return_dists else None
    return rows.reshape(-1), cols.reshape(-1), weights.reshape(-1), dists


def compute_knn_scales(X, k, max_iter=64, *, device=None, block_size=1024,
                       query_block_size=None, ref_block_size=None):
    """Compute exact neighbors and local Torch smooth-kNN scales."""
    distances, neighbors = exact_knn(X, k, device=device, block_size=block_size,
                                     query_block_size=query_block_size, ref_block_size=ref_block_size)
    sigma, rho = smooth_knn_dist(distances, float(k), n_iter=max_iter, block_size=block_size)
    return sigma, rho, distances, neighbors


def build_directed_memberships(sigma, rho, distances, neighbors):
    """Build coalesced directed COO edges without moving data off device."""
    rows, cols, values, _ = compute_membership_strengths(neighbors, distances, sigma, rho)
    keep = values != 0
    return torch.sparse_coo_tensor(torch.stack((rows[keep], cols[keep])), values[keep],
                                   (len(distances), len(distances)), check_invariants=False).coalesce()


def as_sparse_graph(graph):
    """Normalize Torch graphs; accept legacy external SciPy inputs at the boundary."""
    if not isinstance(graph, torch.Tensor):
        graph = graph.tocoo(copy=True)
        graph = torch.sparse_coo_tensor(
            torch.stack((torch.as_tensor(graph.row, dtype=torch.long),
                         torch.as_tensor(graph.col, dtype=torch.long))),
            torch.as_tensor(graph.data, dtype=torch.float32), graph.shape, check_invariants=False)
    return graph.to_sparse_coo().coalesce()


def symmetrize_memberships(P):
    """Fuzzy union P + P.T - P*P.T using only O(E) sparse edge storage."""
    graph = as_sparse_graph(P)
    indices, weights = graph.indices(), graph.values()
    n = graph.shape[0]
    keys = indices[0] * n + indices[1]
    reverse_keys = indices[1] * n + indices[0]
    # Coalesced COO keys are sorted, so find reverse edges without densifying.
    positions = torch.searchsorted(keys, reverse_keys)
    safe = positions.clamp_max(max(0, len(keys) - 1))
    reverse_weights = torch.zeros_like(weights)
    if len(keys):
        reverse_weights = torch.where((positions < len(keys)) & (keys[safe] == reverse_keys),
                                      weights[safe], reverse_weights)
    # Each direction contributes half the product; coalesce combines both.
    contributions = weights - 0.5 * weights * reverse_weights
    union = torch.sparse_coo_tensor(
        torch.cat((indices, indices.flip(0)), dim=1), contributions.repeat(2),
        graph.shape, check_invariants=False).coalesce()
    keep = union.values() != 0
    return torch.sparse_coo_tensor(union.indices()[:, keep], union.values()[keep],
                                   graph.shape, check_invariants=False).coalesce()


def build_fuzzy_graph(X, k, max_iter=64, return_dist_and_neigh=False,
                      *, device=None, block_size=1024, timings=None,
                      query_block_size=None, ref_block_size=None):
    device = resolve_device(device)
    def sync():
        if timings is not None and torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
    sync()
    started = perf_counter()
    distances, neighbors = exact_knn(X, k, device=device, block_size=block_size,
                                     query_block_size=query_block_size, ref_block_size=ref_block_size)
    sync()
    if timings is not None:
        timings['knn_seconds'] = perf_counter()-started
    started = perf_counter()
    sigma, rho = smooth_knn_dist(distances, float(k), n_iter=max_iter, block_size=block_size)
    graph = symmetrize_memberships(build_directed_memberships(sigma, rho, distances, neighbors))
    sync()
    if timings is not None:
        timings['scales_and_weights_seconds'] = perf_counter()-started
    return (graph, distances, neighbors) if return_dist_and_neigh else graph


class FuzzyGraphCache:
    def __init__(self, max_bytes=256 * 1024**2, max_entries=8):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._bytes = 0
        self._serial = 0
        self._lock = RLock()

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def get_or_build(self, values, k, *, device, builder, timings=None,
                     query_block_size=None, ref_block_size=None):
        device = resolve_device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        elif device.type == 'cpu':
            device = torch.device('cpu')
        query_block_size = 1024 if query_block_size is None else query_block_size
        ref_block_size = query_block_size if ref_block_size is None else ref_block_size
        # The builder identity separates implementations, including test doubles.
        key = (tuple(values.shape), values.dtype, k, str(device), builder,
               query_block_size, ref_block_size)
        block_options = dict(query_block_size=query_block_size, ref_block_size=ref_block_size)
        input_bytes = values.numel() * values.element_size()
        if input_bytes > self.max_bytes or self.max_entries < 1:
            return builder(values, k=k, device=device, timings=timings, **block_options), False
        device_values = values.detach().to(device).contiguous()
        with self._lock:
            for serial in reversed(self._entries):
                saved_key, features, graph, size = self._entries[serial]
                if saved_key == key and torch.equal(features, device_values):
                    self._entries.move_to_end(serial)
                    return graph.clone(), True
        graph = builder(values, k=k, device=device, timings=timings, **block_options)
        sparse_graph = as_sparse_graph(graph)
        size = (input_bytes + sparse_graph.values().numel() * sparse_graph.values().element_size() +
                sparse_graph.indices().numel() * sparse_graph.indices().element_size())
        if size <= self.max_bytes:
            with self._lock:
                while self._entries and (self._bytes + size > self.max_bytes or
                                         len(self._entries) >= self.max_entries):
                    _, entry = self._entries.popitem(last=False)
                    self._bytes -= entry[3]
                self._serial += 1
                self._entries[self._serial] = (key, device_values.clone(), sparse_graph.clone(), size)
                self._bytes += size
        return sparse_graph, False


GRAPH_CACHE = FuzzyGraphCache()


def clear_graph_cache():
    """Release cached input snapshots and graphs; fitted networks are unaffected."""
    GRAPH_CACHE.clear()
