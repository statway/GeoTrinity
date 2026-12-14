"""Shared framework-independent helpers for general-data baselines (no geotrinity imports)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.neighbors import NearestNeighbors

BASELINES_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASELINES_ROOT.parent
DEFAULT_GENERAL_DATA_ROOT = PROJECT_ROOT / 'results' / 'general_data'


def file_digest(path: Path | str) -> str:
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def fingerprint(*arrays) -> str:
    sha = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        sha.update(str((contiguous.shape, str(contiguous.dtype))).encode())
        sha.update(contiguous.tobytes())
    return sha.hexdigest()


def write_json(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_npz(path: Path | str, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def knn_rows(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact non-self kNN distances and indices, including duplicate points."""
    if not 1 <= k < len(x):
        raise ValueError('Non-self neighbor count must be between 1 and N-1.')
    distances, indices = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(x).kneighbors(x)
    result_i = np.empty((len(x), k), dtype=np.int64)
    result_d = np.empty((len(x), k), dtype=np.float64)
    for row in range(len(x)):
        other = indices[row] != row
        result_i[row] = indices[row, other][:k]
        result_d[row] = distances[row, other][:k]
    return result_d, result_i


def cached_knn(shared_dir: Path | str, x: np.ndarray, data_sha256: str, k: int = 30) -> tuple[np.ndarray, np.ndarray]:
    directory = Path(shared_dir) / 'reference'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'neighbors_{k}.npz'
    if path.exists():
        with np.load(path) as saved:
            if str(saved['data_sha256'].item()) != data_sha256:
                raise ValueError('Cached neighbor data fingerprint differs.')
            distances, indices = saved['distances'], saved['indices']
        if distances.shape != (len(x), k) or indices.shape != distances.shape:
            raise ValueError('Invalid cached non-self neighbor lists.')
        return distances, indices
    distances, indices = knn_rows(x, k)
    write_npz(path, data_sha256=data_sha256, distances=distances, indices=indices)
    return distances, indices


def diffusion_map_coordinates(
    x: np.ndarray,
    components: int,
    time_steps: int,
    seed: int,
    neighbors: int = 30,
    alpha: float = 0.5,
    neighbor_rows: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Truncated reversible adaptive-Gaussian sparse Diffusion Maps (pure SciPy/sklearn)."""
    if not 2 <= components < len(x) - 1:
        raise ValueError('Diffusion Maps needs 2 <= components < N-1.')
    distances, indices = knn_rows(x, neighbors) if neighbor_rows is None else neighbor_rows
    bandwidth = distances[:, -1]
    positive = bandwidth[bandwidth > 0]
    floor = max(float(positive.min()) * 1e-6 if len(positive) else 1e-12, 1e-12)
    bandwidth = np.maximum(bandwidth, floor)
    rows = np.repeat(np.arange(len(x)), neighbors)
    weights = np.exp(-distances.ravel() ** 2 / (bandwidth[rows] * bandwidth[indices.ravel()]))
    kernel = sparse.csr_matrix((weights, (rows, indices.ravel())), shape=(len(x), len(x)))
    kernel = kernel.maximum(kernel.T).tocsr()
    kernel.setdiag(1.0)
    degree = np.asarray(kernel.sum(1)).ravel()
    density = sparse.diags(degree ** (-alpha))
    kernel = (density @ kernel @ density).tocsr()
    degree = np.asarray(kernel.sum(1)).ravel()
    inverse = sparse.diags(1.0 / np.sqrt(degree))
    operator = (inverse @ kernel @ inverse).tocsr()
    stationary = np.sqrt(degree / degree.sum())

    def deflated_product(vector):
        return operator @ vector - 2.0 * stationary * np.dot(stationary, vector)

    deflated = LinearOperator(operator.shape, matvec=deflated_product, dtype=np.float64)
    eigenvalues, eigenvectors = eigsh(
        deflated,
        k=components + 1,
        which='LM',
        v0=np.random.default_rng(seed).normal(size=len(x)),
    )
    overlaps = np.abs(eigenvectors.T @ stationary)
    trivial = int(np.argmax(overlaps))
    if overlaps[trivial] < 1.0 - 1e-5:
        raise RuntimeError('Diffusion Maps failed to resolve the global stationary eigenvector.')
    order = [i for i in np.argsort(-np.abs(eigenvalues)) if i != trivial][:components]
    coordinates = (eigenvectors[:, order] / stationary[:, None]) * (eigenvalues[order] ** time_steps)
    return coordinates, {
        'eigenvalues': eigenvalues[order].tolist(),
        'graph_components': int(connected_components(kernel, directed=False)[0]),
        'alpha': alpha,
        'diffusion_time': time_steps,
        'neighbors': neighbors,
        'neighbors_exclude_self': True,
        'implementation': 'pure_scipy_adaptive_gaussian',
    }


def export_rows(path: Path | str, shape: tuple[int, int], getter, batch_size: int = 1024) -> None:
    """Write every training row without holding a second full representation in memory."""
    array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
    for start in range(0, shape[0], batch_size):
        stop = min(start + batch_size, shape[0])
        rows = np.asarray(getter(start, stop))
        if rows.shape != (stop - start, shape[1]) or not np.isfinite(rows).all():
            raise ValueError('Invalid high-dimensional representation block.')
        array[start:stop] = rows
    array.flush()


def save_coordinates(path: Path | str, indices: np.ndarray, labels: np.ndarray, xy: np.ndarray) -> None:
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('train_index', 'digit', 'x', 'y'))
        writer.writerows(
            (int(i), int(label), float(a), float(b))
            for i, label, (a, b) in zip(indices, labels, xy)
        )
