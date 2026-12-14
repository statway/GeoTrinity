from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from ..export import PrintLogger
from .metrics import _reconstruction_errors, _spearman, diffusion_pair_distances


@dataclass(frozen=True)
class DemapReference:
    """Reusable high-dimensional quantities for scoring DEMaP embeddings."""

    n_samples: int
    pair_sources: np.ndarray
    pair_targets: np.ndarray
    geodesic_distances: np.ndarray
    finite_mask: np.ndarray
    n_neighbors: int
    n_pairs: int
    source_batch_size: int
    random_state: int | None


def _demap_to_2d_numpy(
    value: torch.Tensor | np.ndarray,
    name: str,
) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().float().numpy()
    else:
        array = np.asarray(value)

    if array.ndim == 0:
        raise ValueError(f"{name} must have a sample dimension.")
    if array.ndim == 1:
        array = array[:, None]
    elif array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values.")

    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def _validate_demap_parameters(
    n_neighbors: int,
    n_pairs: int,
    source_batch_size: int,
) -> None:
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
        raise TypeError("n_neighbors must be an integer.")
    if isinstance(n_pairs, bool) or not isinstance(n_pairs, (int, np.integer)):
        raise TypeError("n_pairs must be an integer.")
    if isinstance(source_batch_size, bool) or not isinstance(
        source_batch_size,
        (int, np.integer),
    ):
        raise TypeError("source_batch_size must be an integer.")
    if n_neighbors <= 0:
        raise ValueError("n_neighbors must be positive.")
    if n_pairs < 2:
        raise ValueError("n_pairs must be at least 2.")
    if source_batch_size <= 0:
        raise ValueError("source_batch_size must be positive.")


def prepare_demap_reference(
    data: torch.Tensor | np.ndarray,
    n_neighbors: int = 30,
    n_pairs: int = 1_000_000,
    random_state: int | None = 0,
    *,
    source_batch_size: int = 64,
    n_jobs: int | None = None,
) -> DemapReference:
    """Precompute the high-dimensional quantities shared by DEMaP scores.

    The returned reference contains the sampled point pairs and their shortest
    path distances on the input-space kNN graph. It can be passed to
    :func:`demap_from_reference` for any number of row-aligned embeddings,
    avoiding repeated kNN construction and Dijkstra computations.

    Parameters
    ----------
    data:
        Original observations. Arrays with more than two dimensions are
        flattened after the sample dimension.
    n_neighbors:
        Number of non-self neighbors used to construct the input-space graph.
        It is capped at ``n_samples - 1``.
    n_pairs:
        Number of distinct-index ordered pairs sampled with replacement.
    random_state:
        Seed used to sample pairs.
    source_batch_size:
        Maximum number of Dijkstra source nodes processed at once. Smaller
        values reduce peak memory usage.
    n_jobs:
        Parallelism passed to :class:`sklearn.neighbors.NearestNeighbors`.

    Notes
    -----
    Pairs crossing disconnected graph components are excluded. At least two
    finite sampled pairs must remain.

    Reference
    ---------
    ``https://www.biorxiv.org/content/10.1101/120378v4.full.pdf``
    """
    _validate_demap_parameters(n_neighbors, n_pairs, source_batch_size)
    x = _demap_to_2d_numpy(data, "data")

    n_samples = x.shape[0]
    if n_samples < 3:
        raise ValueError("DEMaP requires at least three samples.")
    effective_neighbors = min(int(n_neighbors), n_samples - 1)

    neighbors = NearestNeighbors(
        n_neighbors=effective_neighbors,
        algorithm="auto",
        n_jobs=n_jobs,
    ).fit(x)
    # Query fitted rows without X so sklearn excludes each row's own index,
    # including when duplicate observations tie at zero distance.
    neighbor_distances, neighbor_indices = neighbors.kneighbors()
    rows = np.repeat(np.arange(n_samples), effective_neighbors)
    cols = neighbor_indices.reshape(-1)
    values = neighbor_distances.reshape(-1)
    # Form the union by edge indices so explicit zero-distance edges survive.
    # Mutual edges retain their maximum weight; one-way edges are not halved.
    edge_ids = np.concatenate((rows * n_samples + cols, cols * n_samples + rows))
    unique_ids, inverse = np.unique(edge_ids, return_inverse=True)
    weights = np.zeros(len(unique_ids), dtype=values.dtype)
    np.maximum.at(weights, inverse, np.tile(values, 2))
    graph = csr_matrix(
        (weights, (unique_ids // n_samples, unique_ids % n_samples)),
        shape=(n_samples, n_samples),
    )

    rng = np.random.default_rng(random_state)
    pair_sources = rng.integers(0, n_samples, size=n_pairs)
    # Sampling a non-zero cyclic offset produces exactly n_pairs pairs with
    # different endpoints, with each target uniform among the other samples.
    offsets = rng.integers(1, n_samples, size=n_pairs)
    pair_targets = (pair_sources + offsets) % n_samples

    sources, inverse = np.unique(pair_sources, return_inverse=True)
    pair_order = np.argsort(inverse, kind="stable")
    source_counts = np.bincount(inverse, minlength=sources.size)
    source_offsets = np.concatenate(([0], np.cumsum(source_counts)))
    geodesic_distances = np.empty(n_pairs, dtype=np.float64)

    for source_start in range(0, sources.size, source_batch_size):
        source_stop = min(source_start + source_batch_size, sources.size)
        batch_sources = sources[source_start:source_stop]
        batch_distances = dijkstra(
            graph,
            directed=False,
            indices=batch_sources,
        )

        ordered_pair_indices = pair_order[
            source_offsets[source_start]:source_offsets[source_stop]
        ]
        local_source_rows = inverse[ordered_pair_indices] - source_start
        geodesic_distances[ordered_pair_indices] = batch_distances[
            local_source_rows,
            pair_targets[ordered_pair_indices],
        ]

    finite = np.isfinite(geodesic_distances)
    if np.count_nonzero(finite) < 2:
        raise ValueError(
            "Fewer than two sampled pairs are connected in the kNN graph; "
            "increase n_neighbors."
        )

    return DemapReference(
        n_samples=n_samples,
        pair_sources=pair_sources,
        pair_targets=pair_targets,
        geodesic_distances=geodesic_distances,
        finite_mask=finite,
        n_neighbors=effective_neighbors,
        n_pairs=int(n_pairs),
        source_batch_size=int(source_batch_size),
        random_state=random_state,
    )


def demap_from_reference(
    reference: DemapReference,
    embedding: torch.Tensor | np.ndarray,
) -> float:
    """Score a row-aligned embedding using a prepared DEMaP reference."""
    if not isinstance(reference, DemapReference):
        raise TypeError("reference must be a DemapReference.")

    y = _demap_to_2d_numpy(embedding, "embedding")
    if y.shape[0] != reference.n_samples:
        raise ValueError(
            "embedding and DEMaP reference must have the same number of samples, "
            f"got {y.shape[0]} and {reference.n_samples}."
        )

    embedding_distances = np.linalg.norm(
        y[reference.pair_sources] - y[reference.pair_targets],
        axis=1,
    )
    statistic = spearmanr(
        reference.geodesic_distances[reference.finite_mask],
        embedding_distances[reference.finite_mask],
    ).statistic
    return float(statistic)


def evaluate_knn_overlap(train_a, test_a, train_b, test_b, k=15, batch_size=512):
    """Compare test-to-train neighbour index sets in two aligned representations."""
    arrays = [np.asarray(x).reshape(len(x), -1) for x in (train_a, test_a, train_b, test_b)]
    a, qa, b, qb = arrays
    if len(a) != len(b) or len(qa) != len(qb) or not len(qa) or not 1 <= k <= len(a):
        raise ValueError('Aligned nonempty splits and k <= training sample count are required.')
    first = NearestNeighbors(n_neighbors=k, algorithm='brute', metric='euclidean').fit(a)
    second = NearestNeighbors(n_neighbors=k, algorithm='brute', metric='euclidean').fit(b)
    overlaps = []
    for start in range(0, len(qa), batch_size):
        ia = first.kneighbors(qa[start:start+batch_size], return_distance=False)
        ib = second.kneighbors(qb[start:start+batch_size], return_distance=False)
        overlaps.append((ia[:, :, None] == ib[:, None, :]).any(axis=2).mean(axis=1))
    scores = np.concatenate(overlaps)
    return {'mean': float(scores.mean()), 'k': k,
            'reference_samples': len(a), 'query_samples': len(qa)}, scores


def evaluate_autoencoder_neighbourhoods(train_images, test_images, train_latent, test_latent,
                                        train_reconstruction, test_reconstruction, k=15):
    """Measure input-to-latent and latent-to-decoded-pixel neighbourhood retention."""
    encoder, encoder_rows = evaluate_knn_overlap(
        train_images, test_images, train_latent, test_latent, k=k)
    decoder, decoder_rows = evaluate_knn_overlap(
        train_latent, test_latent, train_reconstruction, test_reconstruction, k=k)
    encoder['scope'] = 'Original pixel vs latent Euclidean neighbourhoods; test-to-train; not ground-truth manifold fidelity.'
    decoder['scope'] = 'Latent vs decoded-image raw-pixel Euclidean neighbourhoods; test-to-train.'
    return {'encoder_knn_overlap': encoder, 'decoder_knn_overlap': decoder}, {
        'encoder_overlap': encoder_rows, 'decoder_overlap': decoder_rows}


@torch.no_grad()
def evaluate_split_metrics(
    train_data: torch.Tensor | np.ndarray,
    train_labels: torch.Tensor | np.ndarray,
    test_data: torch.Tensor | np.ndarray,
    test_labels: torch.Tensor | np.ndarray,
    train_latent: torch.Tensor | np.ndarray,
    test_latent: torch.Tensor | np.ndarray,
    *,
    train_reconstruction: torch.Tensor | np.ndarray,
    test_reconstruction: torch.Tensor | np.ndarray,
    reference_features: torch.Tensor | np.ndarray | None = None,
    diffusion_probabilities: torch.Tensor | np.ndarray | None = None,
    random_state: int = 123,
    n_neighbors: int = 15,
) -> dict[str, float | None]:
    """Evaluate held-out k-NN accuracy, reconstruction and distance preservation.

    Each input has samples on axis 0; remaining feature axes are flattened.
    Labels must be discrete. Both NMSEs use the training-mean predictor.
    Correlation uses 10,000 reproducible non-self pairs, not an N x N matrix.
    Returns None for undefined correlation. This function performs no file I/O.
    n_neighbors defaults to 15; 30 requests the 30-NN protocol. Both the latent
    and input classifiers use min(n_neighbors, n_train). Accuracy keys include
    the requested k, preserving the original keys for the default protocol.
    """
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int):
        raise TypeError('n_neighbors must be an integer.')
    if n_neighbors < 1:
        raise ValueError('n_neighbors must be positive.')

    def tensor(value):
        return torch.as_tensor(value).detach().cpu().float()

    x, xt = tensor(train_data), tensor(test_data)
    z, zt = tensor(train_latent), tensor(test_latent)
    if diffusion_probabilities is None and reference_features is None:
        raise ValueError("Provide diffusion probabilities or reference coordinates.")
    f = tensor(diffusion_probabilities if diffusion_probabilities is not None else reference_features)
    rx, rxt = tensor(train_reconstruction), tensor(test_reconstruction)
    y = torch.as_tensor(train_labels).detach().cpu().numpy().reshape(-1)
    yt = torch.as_tensor(test_labels).detach().cpu().numpy().reshape(-1)
    if len(x) < 1 or len(xt) < 1:
        raise ValueError('Training and test splits must be non-empty.')
    if not (len(x) == len(z) == len(f) == len(y)) or not (len(xt) == len(zt) == len(yt)):
        raise ValueError('Data, labels and embeddings must have matching sample counts.')
    if x.shape != rx.shape or xt.shape != rxt.shape or x.shape[1:] != xt.shape[1:]:
        raise ValueError('Reconstruction shapes and train/test feature shapes must match.')
    classifier = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(x)), weights='distance', n_jobs=-1)
    classifier.fit(z.reshape(len(z), -1).numpy(), y)
    accuracy = classifier.score(zt.reshape(len(zt), -1).numpy(), yt)
    classifier.fit(x.reshape(len(x), -1).numpy(), y)
    baseline = classifier.score(xt.reshape(len(xt), -1).numpy(), yt)
    metrics = {f'test_{n_neighbors}nn_accuracy': float(accuracy),
               f'input_test_{n_neighbors}nn_accuracy': float(baseline)}
    mean = x.double().mean(dim=0, keepdim=True)
    for split, data, reconstruction in (('train', x, rx), ('test', xt, rxt)):
        mse, nmse = _reconstruction_errors(data.numpy(), reconstruction.numpy(), mean.numpy())
        metrics[f'{split}_reconstruction_mse'] = mse
        metrics[f'{split}_reconstruction_nmse'] = nmse
    correlation = None
    if len(z) > 1:
        rng = np.random.default_rng(random_state)
        left = rng.integers(len(z), size=10000)
        right = (left + rng.integers(1, len(z), size=10000)) % len(z)
        f, z = f.reshape(len(f), -1), z.reshape(len(z), -1)
        fd = (diffusion_pair_distances(f.numpy(), left, right)
              if diffusion_probabilities is not None else
              torch.linalg.vector_norm(f[left] - f[right], dim=1).numpy())
        zd = torch.linalg.vector_norm(z[left] - z[right], dim=1).numpy()
        if np.ptp(fd) > 0 and np.ptp(zd) > 0:
            value = _spearman(fd, zd)
            correlation = value if np.isfinite(value) else None
    metrics['train_diffusion_latent_distance_spearman'] = correlation
    return metrics


def evaluate_distance_pairs(reference_distances, embedding_distances, scale=None):
    """Score pairs selected by finite references; reject non-finite predictions.

    Unreachable reference pairs are excluded independently of the method being
    scored. Pass a train-fitted scale for held-out scores. Normalized errors are
    undefined for all-zero references; all-zero predictions use fitted scale 0.
    """
    ref = np.asarray(reference_distances, dtype=float).ravel()
    pred = np.asarray(embedding_distances, dtype=float).ravel()
    if ref.shape != pred.shape:
        raise ValueError('Distance arrays must have matching shapes.')
    mask = np.isfinite(ref)
    invalid_predictions = mask & ~np.isfinite(pred)
    if invalid_predictions.any():
        raise ValueError(
            f"Predicted distances contain {int(invalid_predictions.sum())} non-finite "
            "value(s) on pairs with finite reference distances."
        )
    ref, pred = ref[mask], pred[mask]
    fitted_here = scale is None
    if not fitted_here:
        scale = float(scale)
        if not np.isfinite(scale):
            raise ValueError('Distance scale must be finite.')
    if len(ref) < 2:
        return {'spearman': None, 'nrmse': None, 'scale': scale, 'finite_pairs': len(ref),
                'scale_aligned_nrmse': None, 'unaligned_nrmse': None,
                'nrmse_scope': 'Insufficient finite pairs'}
    ref_size, pred_size = np.max(np.abs(ref)), np.max(np.abs(pred))
    ref_unit = ref / ref_size if ref_size else ref
    pred_unit = pred / pred_size if pred_size else pred
    if fitted_here:
        aligned_factor = (float(np.dot(ref_unit, pred_unit) / np.dot(pred_unit, pred_unit))
                          if pred_size else 0.)
        scale = aligned_factor * (ref_size / pred_size) if pred_size else 0.
    else:
        aligned_factor = scale * (pred_size / ref_size) if ref_size else 0.

    def normalized_error(factor):
        if not ref_size:
            return None
        # The norm ratio equals RMS error / reference RMS; hypot avoids squaring overflow.
        return float(np.hypot.reduce(factor * pred_unit - ref_unit)
                     / np.hypot.reduce(ref_unit))

    aligned_error = normalized_error(aligned_factor)
    unaligned_error = normalized_error(pred_size / ref_size if ref_size else 0.)
    correlation = _spearman(ref, pred) if np.ptp(ref) and np.ptp(pred) else float('nan')
    return {'spearman': float(correlation) if np.isfinite(correlation) else None,
            'nrmse': aligned_error,
            'scale': float(scale), 'finite_pairs': len(ref),
            'scale_aligned_nrmse': aligned_error if fitted_here else None,
            'nrmse_scope': ('Scale fitted on evaluated pairs; shape diagnostic' if fitted_here
                            else 'Externally supplied scale; no fitting on evaluated pairs'),
            'unaligned_nrmse': unaligned_error}


def add_train_calibrated_geodesic_error(score, train_data, train_features,
                                        test_reference_distances, test_feature_distances,
                                        cache_path, *, n_neighbors=30, n_pairs=10000,
                                        random_state=123, reference_is_probabilities=False,
                                        logger=None):
    """Calibrate distance scale using only a cached training geodesic reference."""
    from pathlib import Path
    import json
    active_logger = PrintLogger() if logger is None else logger
    x = np.asarray(train_data, dtype=np.float32).reshape(len(train_data), -1)
    features = np.asarray(train_features, dtype=np.float32).reshape(len(train_features), -1)
    if len(x) != len(features):
        raise ValueError('Training geometry and features must have matching rows.')
    protocol = {'training_sha256': hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
                'shape': list(x.shape), 'n_neighbors': n_neighbors,
                'n_pairs': n_pairs, 'random_state': random_state}
    path = Path(cache_path)
    if path.exists():
        with np.load(path) as saved:
            if json.loads(str(saved['protocol'].item())) != protocol:
                raise ValueError('Cached training geodesic protocol/data mismatch.')
            left, right = saved['pair_sources'], saved['pair_targets']
            distances, finite = saved['geodesic_distances'], saved['finite_mask']
    else:
        active_logger.info(f'Building training geodesic scale reference: {path}')
        reference = prepare_demap_reference(x, n_neighbors=n_neighbors, n_pairs=n_pairs,
                                            random_state=random_state)
        left, right = reference.pair_sources, reference.pair_targets
        distances, finite = reference.geodesic_distances, reference.finite_mask
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, protocol=json.dumps(protocol), pair_sources=left,
                            pair_targets=right, geodesic_distances=distances, finite_mask=finite)
    predictions = (diffusion_pair_distances(features, left, right) if reference_is_probabilities
                   else np.linalg.norm(features[left] - features[right], axis=1))
    calibration = evaluate_distance_pairs(distances[finite], predictions[finite])
    if calibration['scale'] is None:
        raise ValueError('Insufficient finite training pairs to calibrate distance scale.')
    held_out = evaluate_distance_pairs(test_reference_distances, test_feature_distances,
                                       scale=calibration['scale'])
    score.update(training_calibrated_nrmse=held_out['nrmse'],
                 training_scale=calibration['scale'], training_scale_protocol=protocol,
                 training_scale_finite_pairs=calibration['finite_pairs'])
    return score


def evaluate_latent_distance_structure(train_data, test_data, train_latent, test_latent,
                                       reference_features=None, n_pairs=100000,
                                       random_state=31415, diffusion_probabilities=None):
    """Compare input/diffusion distances with latent distances on fixed random pairs."""
    def flat(value):
        return np.asarray(value, dtype=np.float32).reshape(len(value), -1)

    x, xt = flat(train_data), flat(test_data)
    z, zt = flat(train_latent), flat(test_latent)
    rng = np.random.default_rng(random_state)
    test_ids = rng.integers(len(xt), size=n_pairs)
    train_ids = rng.integers(len(x), size=n_pairs)
    left = rng.integers(len(x), size=n_pairs)
    right = (left+rng.integers(1, len(x), size=n_pairs)) % len(x)
    train_score = evaluate_distance_pairs(
        np.linalg.norm(x[left]-x[right], axis=1),
        np.linalg.norm(z[left]-z[right], axis=1))
    metrics = {
        'input_train_distance': train_score,
        'input_test_train_distance': evaluate_distance_pairs(
            np.linalg.norm(xt[test_ids]-x[train_ids], axis=1),
            np.linalg.norm(zt[test_ids]-z[train_ids], axis=1),
            scale=train_score['scale']),
    }
    if reference_features is not None or diffusion_probabilities is not None:
        f = flat(diffusion_probabilities if diffusion_probabilities is not None else reference_features)
        metrics['diffusion_train_distance'] = evaluate_distance_pairs(
            (diffusion_pair_distances(f, left, right) if diffusion_probabilities is not None
             else np.linalg.norm(f[left]-f[right], axis=1)),
            np.linalg.norm(z[left]-z[right], axis=1))
    return metrics


def evaluate_target_distances(latent, reference, n_pairs=100000, random_state=31415,
                              *, reference_is_probabilities=False, training_scale=None):
    """Evaluate held-out target geometry, including raw and scale-aligned errors."""
    from scipy.stats import pearsonr
    z, f = np.asarray(latent), np.asarray(reference)
    if len(z) != len(f) or len(z) < 2:
        raise ValueError('Reference and latent must contain the same >=2 samples.')
    rng = np.random.default_rng(random_state)
    left = rng.integers(len(z), size=n_pairs)
    right = (left + rng.integers(1, len(z), size=n_pairs)) % len(z)
    dz = np.linalg.norm(z[left] - z[right], axis=1)
    df = (diffusion_pair_distances(f, left, right) if reference_is_probabilities
          else np.linalg.norm(f[left] - f[right], axis=1))
    result = evaluate_distance_pairs(df, dz)
    result['pearson'] = float(pearsonr(df, dz).statistic) if np.ptp(df) and np.ptp(dz) else None
    result['raw_mse'] = float(np.mean((df-dz)**2))
    result['alignment_scope'] = 'scale fitted on evaluated pairs; nrmse measures shape, raw_mse is unaligned'
    if training_scale is not None:
        held_out = evaluate_distance_pairs(df, dz, scale=training_scale)
        result.update(training_calibrated_nrmse=held_out['nrmse'], training_scale=training_scale)
    return result


def evaluate_test_neighbourhood(train_features, train_labels, test_features, test_labels,
                                n_neighbors=15, batch_size=512):
    """Evaluate held-out queries against training references only, without refitting features."""
    from sklearn.metrics import f1_score
    x = np.asarray(train_features).reshape(len(train_features), -1)
    xt = np.asarray(test_features).reshape(len(test_features), -1)
    y, yt = np.asarray(train_labels).ravel(), np.asarray(test_labels).ravel()
    if len(x) != len(y) or len(xt) != len(yt) or not len(xt):
        raise ValueError('Feature/label counts must match and test queries must be nonempty.')
    if not 1 <= n_neighbors <= len(x):
        raise ValueError('n_neighbors must be between 1 and the training sample count.')
    model = NearestNeighbors(n_neighbors=n_neighbors, algorithm='brute', metric='euclidean').fit(x)
    classes = np.unique(y)
    predictions, purity = [], []
    for start in range(0, len(xt), batch_size):
        ids = model.kneighbors(xt[start:start+batch_size], return_distance=False)
        neighbours = y[ids]
        votes = (neighbours[..., None] == classes).sum(axis=1)
        predictions.append(classes[votes.argmax(axis=1)])
        purity.append((neighbours == yt[start:start+batch_size, None]).mean(axis=1))
    predictions, purity = np.concatenate(predictions), np.concatenate(purity)
    return {
        f'accuracy_{n_neighbors}nn' if n_neighbors in (15, 30) else 'accuracy': float(np.mean(predictions == yt)),
        'macro_f1': float(f1_score(yt, predictions, average='macro', zero_division=0)),
        'neighbour_purity': float(purity.mean()), 'n_neighbors': n_neighbors,
        'reference_samples': len(x), 'query_samples': len(xt),
        'scope': 'Training references only; held-out test queries; native Euclidean feature scale.',
    }, {'predictions': predictions, 'same_class_fraction': purity}
