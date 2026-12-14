from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.distance import pdist
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors

from .metrics import safe_correlation


def regression_prediction_metrics(target, prediction):
    """Finite multioutput errors, with undefined constant-target R² left as None."""
    from sklearn.metrics import r2_score
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if (target.ndim != 2 or target.shape != prediction.shape or not len(target)
            or not np.isfinite(target).all() or not np.isfinite(prediction).all()):
        raise ValueError('Matching nonempty finite (samples, outputs) arrays required')
    scores = [float(r2_score(target[:, i], prediction[:, i]))
              if len(target) > 1 and np.ptp(target[:, i]) > 0 else None
              for i in range(target.shape[1])]
    valid = [score for score in scores if score is not None]
    return dict(r2=float(np.mean(valid)) if valid else None, r2_per_output=scores,
                rmse=float(np.sqrt(np.mean((target-prediction)**2))),
                mae=float(np.mean(np.abs(target-prediction))), samples=len(target))


def knn_behavior_predictions(train_features, test_features, train_targets, train_labels,
                             *, k=30, metric='euclidean', device=None):
    """Fixed uniform kNN regression/classification using training targets only.

    An explicit device uses chunked Torch float64 distances and stable ties by
    training row index. None retains the historical sklearn implementation.
    """
    train, test, targets = [np.asarray(value, dtype=float)
                            for value in (train_features, test_features, train_targets)]
    labels = np.asarray(train_labels)
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
            or targets.ndim != 2 or len(targets) != len(train) or labels.shape != (len(train),)
            or not len(test) or any(not np.isfinite(a).all() for a in (train, test, targets, labels))):
        raise ValueError('Finite aligned train/test features and training targets required')
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(train):
        raise ValueError('Decoder k must be between 1 and the number of training samples')
    if metric not in ('euclidean', 'cosine'):
        raise ValueError('Decoder metric must be euclidean or cosine')
    if device is None:
        indices = NearestNeighbors(n_neighbors=k, metric=metric, algorithm='brute').fit(train).kneighbors(
            test, return_distance=False)
    else:
        a = torch.as_tensor(train, dtype=torch.float64, device=device)
        b = torch.as_tensor(test, dtype=torch.float64, device=device)
        if metric == 'cosine':
            a = a / torch.linalg.vector_norm(a, dim=1, keepdim=True).clamp_min(torch.finfo(a.dtype).tiny)
            b = b / torch.linalg.vector_norm(b, dim=1, keepdim=True).clamp_min(torch.finfo(b.dtype).tiny)
        neighbours = []
        for batch in b.split(128):
            distances = (1 - batch @ a.T if metric == 'cosine' else
                         torch.cdist(batch, a, compute_mode='donot_use_mm_for_euclid_dist'))
            neighbours.append(torch.argsort(distances, dim=1, stable=True)[:, :k].cpu().numpy())
        indices = np.concatenate(neighbours)
    classes, encoded = np.unique(labels, return_inverse=True)
    counts = np.stack([(encoded[indices] == i).sum(1) for i in range(len(classes))], axis=1)
    return targets[indices].mean(1), classes[counts.argmax(1)]


def distance_rsa(reference, embedding):
    """Pearson correlation of Euclidean RDM upper triangles; no diagonal pairs."""
    reference, embedding = np.asarray(reference, dtype=float), np.asarray(embedding, dtype=float)
    if (reference.ndim != 2 or embedding.ndim != 2 or len(reference) != len(embedding)
            or len(reference) < 3 or not np.isfinite(reference).all() or not np.isfinite(embedding).all()):
        raise ValueError('RSA requires aligned finite arrays with at least three observations')
    a, b = pdist(reference), pdist(embedding)
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else None


def evaluate_temporal_embedding(embedding, trial_index, time_index, labels, *, interval=20, k=10, seed=123):
    """Per-sequence descriptive geometry, using exact same-trial time pairs.

    No probe is fitted and no held-out generalization is implied. Input rows must
    already be restricted to a common physical-time grid for method comparison.
    """
    x = np.asarray(embedding, dtype=np.float64)
    trials, times, y = (np.asarray(v) for v in (trial_index, time_index, labels))
    if (x.ndim != 2 or not len(x) or not np.isfinite(x).all()
            or any(v.shape != (len(x),) for v in (trials, times, y)) or interval <= 0 or k < 1):
        raise ValueError('Finite aligned rows, positive interval and k required')
    keys = list(zip(trials.tolist(), times.tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate trial/time rows')
    lookup = dict(zip(keys, range(len(x))))
    pairs = [(i, lookup[(trial, t + interval)]) for i, (trial, t) in enumerate(keys)
             if (trial, t + interval) in lookup]
    actual_k = min(k, len(x) - 1)
    if actual_k:
        neighbours = NearestNeighbors(n_neighbors=actual_k).fit(x).kneighbors(return_distance=False)
        purity = (y[neighbours] == y[:, None]).mean(1)
    else:
        neighbours, purity = np.empty((len(x), 0), dtype=int), np.zeros(len(x))
    if len(x) > 1:
        rng = np.random.default_rng(seed)
        left = rng.integers(len(x), size=min(100000, max(len(x), 100)))
        right = (left + rng.integers(1, len(x), size=len(left))) % len(x)
        scale = float(np.median(np.linalg.norm(x[left] - x[right], axis=1)))
    else:
        scale = 0.0
    rows = []
    for trial in np.unique(trials):
        mask = trials == trial
        selected = [(i, j) for i, j in pairs if trials[i] == trial]
        distances = np.array([np.linalg.norm(x[j] - x[i]) for i, j in selected])
        first_label = y[np.flatnonzero(mask)[0]]
        if (isinstance(first_label, (int, np.integer)) and not isinstance(first_label, (bool, np.bool_))) or (
            isinstance(first_label, (float, np.floating))
            and np.isfinite(first_label)
            and float(first_label).is_integer()
        ):
            direction_value = int(first_label)
        else:
            direction_value = first_label.item() if hasattr(first_label, 'item') else first_label
        rows.append(dict(trial_index=int(trial), direction=direction_value,
                         samples=int(mask.sum()), k=actual_k, interval_bins=int(interval),
                         direction_purity=float(purity[mask].mean()) if actual_k else None,
                         temporal_pairs=len(selected),
                         successor_recall=float(np.mean([j in neighbours[i] for i, j in selected])) if selected and actual_k else None,
                         normalized_jump=float(np.median(distances) / scale) if len(distances) and scale > 0 else None,
                         distance_scale=scale, degenerate=scale <= 0))
    return rows


def evaluate_reconstruction_arrays(real, reconstructed):
    """Per-trial errors; denominator is that trial's RMS deviation from its mean."""
    a, b = np.asarray(real, dtype=np.float64), np.asarray(reconstructed, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected matching finite (trial,time,channel) arrays')
    rows = []
    for i, (x, y) in enumerate(zip(a, b)):
        error = float(np.sqrt(np.mean((x - y) ** 2)))
        scale = float(np.sqrt(np.mean((x - x.mean(0)) ** 2)))
        correlation = float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) if x.std() > 0 and y.std() > 0 else None
        rows.append(dict(trial_index=i, rmse=error, normalized_rmse=error / scale if scale > 0 else None,
                         correlation=correlation))
    return rows


def temporal_activity_statistics(trials, max_lag=50):
    """Within-trial autocorrelation and pooled channel correlation, no boundary links."""
    x = np.asarray(trials, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError('Finite (trial,time,channel) data required')
    centered = x - x.mean(axis=1, keepdims=True)
    variance = np.mean(centered ** 2, axis=(0, 1))
    acf = []
    for lag in range(min(max_lag, x.shape[1] - 1) + 1):
        cross = (centered * centered).mean((0, 1)) if lag == 0 else (
            centered[:, :-lag] * centered[:, lag:]).mean((0, 1))
        acf.append(np.divide(cross, variance, out=np.zeros_like(cross), where=variance > 0))
    flat = x.reshape(-1, x.shape[-1])
    cov = np.atleast_2d(np.cov(flat, rowvar=False)) if len(flat) > 1 else np.zeros((x.shape[-1], x.shape[-1]))
    scale = np.sqrt(np.maximum(np.diag(cov), 0))
    denominator = scale[:, None] * scale[None, :]
    correlation = np.divide(cov, denominator, out=np.zeros_like(cov), where=denominator > 0)
    return dict(mean=x.mean((0, 1)), variance=x.var((0, 1)),
                between_trial_variance=x.var(0).mean(0), autocorrelation=np.asarray(acf),
                channel_correlation=correlation)


# Shared neural-representation metrics. Callers own splits, physical units,
# preprocessing, matching and file I/O; no evaluator fits a representation.
def _metric_array(value, name, ndim):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().double().numpy()
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim or not array.size or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a nonempty finite {ndim}D array.')
    return array


def _metric_correlation(a, b, *, rank=False):
    return safe_correlation(a, b, rank=rank)


def classification_prediction_metrics(target, prediction, *, classes):
    """Score fixed-class predictions; balanced accuracy averages present classes.

    Macro F1 includes every declared class, matching sklearn zero_division=0.
    Recall for a class absent from the targets is None, never a fabricated zero.
    Class order is preserved in the confusion matrix. No decoder is fitted.
    """
    from sklearn.metrics import f1_score

    def labels(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)
    target, prediction, classes = map(labels, (target, prediction, classes))
    if (target.ndim != 1 or not len(target) or prediction.shape != target.shape
            or classes.ndim != 1 or not len(classes) or len(np.unique(classes)) != len(classes)
            or not np.isin(target, classes).all() or not np.isin(prediction, classes).all()):
        raise ValueError('Aligned nonempty labels and unique classes covering all targets/predictions required.')
    if any(a.dtype.kind in 'fc' and not np.isfinite(a).all() for a in (target, prediction, classes)):
        raise ValueError('Labels must be finite.')
    matrix = confusion_matrix(target, prediction, labels=classes)
    support = matrix.sum(axis=1)
    # Avoid sklearn's warning about predicted classes absent from this test split.
    recalls = [float(matrix[i, i] / n) if n else None for i, n in enumerate(support)]
    balanced = float(np.mean([r for r in recalls if r is not None]))
    return dict(accuracy=float(accuracy_score(target, prediction)), balanced_accuracy=balanced,
                macro_f1=float(f1_score(target, prediction, labels=classes, average='macro', zero_division=0)),
                classes=classes.tolist(), confusion_matrix=matrix.tolist(), recall_per_class=recalls,
                support_per_class=support.tolist(), samples=len(target),
                missing_target_classes=classes[support == 0].tolist())


def evaluate_neighborhood_preservation(reference, embedding, *, k=30, sample_indices=None,
                                       metrics=('trustworthiness', 'continuity', 'knn_overlap')):
    """Exact Euclidean geometry on caller-selected common anchors (no sampling).

    Continuity is trustworthiness with the reference and embedding exchanged.
    All three metrics use the same exact Euclidean ranks, excluding self by row
    identity and breaking equal-distance ties by anchor row index. This avoids
    inconsistent tie selection between distance ranking and a separate kNN call.
    Constant representations return undefined metrics rather than tie-driven scores.
    Full rank operations are quadratic: callers should pass a fixed anchor subset.
    """
    x = _metric_array(reference, 'reference', 2)
    z = _metric_array(embedding, 'embedding', 2)
    if len(x) != len(z):
        raise ValueError('Reference and embedding must have matching rows.')
    if sample_indices is not None:
        indices = np.asarray(sample_indices)
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices)
                or len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= len(x)).any()):
            raise ValueError('Sample indices must be unique valid integer row indices.')
        x, z = x[indices], z[indices]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k < len(x) / 2:
        raise ValueError('k must be an integer with 1 <= k < samples/2.')
    allowed = {'trustworthiness', 'continuity', 'knn_overlap'}
    if not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= allowed:
        raise ValueError('Choose unique supported neighborhood metrics.')
    reason = ('constant_reference' if not np.ptp(x, axis=0).any() else
              'constant_embedding' if not np.ptp(z, axis=0).any() else None)
    result = dict(samples=len(x), k=k, distance_metric='euclidean', undefined_reason=reason,
                  tie_policy='distance_then_anchor_row_index')
    if reason:
        return dict(result, **{name: None for name in metrics})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def ranks(values):
        points = torch.as_tensor(values, dtype=torch.float64, device=device)
        distances = torch.cdist(points, points, compute_mode='donot_use_mm_for_euclid_dist')
        distances.fill_diagonal_(float('inf'))
        order = torch.argsort(distances, dim=1, stable=True)
        ranking = torch.empty_like(order, dtype=torch.int32)
        ranking.scatter_(1, order, torch.arange(1, len(points)+1, dtype=torch.int32, device=device).expand_as(order))
        return ranking

    original, embedded = ranks(x), ranks(z)
    near_original, near_embedded = original <= k, embedded <= k
    factor = 2. / (len(x)*k*(2*len(x)-3*k-1))
    scores = torch.stack((
        1 - factor * (original[near_embedded & ~near_original] - k).sum().double(),
        1 - factor * (embedded[near_original & ~near_embedded] - k).sum().double(),
        (near_original & near_embedded).sum().double() / (len(x)*k),
    )).cpu().tolist()
    available = dict(zip(('trustworthiness', 'continuity', 'knn_overlap'), scores))
    result.update({name: available[name] for name in metrics})
    result['rank_backend'] = device.type
    return result


def evaluate_synchronous_direction_geometry(embedding, behavior, directions, time_index):
    """Compare direction-pair mean trial distances separately at every time.

    Arrays are (trials, common_times, features); each trial occurs once. For each
    direction pair use the mean of ALL cross-trial Euclidean distances, not the
    distance between direction centroids. Undefined anchors are explicitly counted.
    """
    x = _metric_array(embedding, 'embedding', 3)
    y = _metric_array(behavior, 'behavior', 3)
    labels = _metric_array(directions, 'directions', 1)
    times = _metric_array(time_index, 'time_index', 1)
    if x.shape[:2] != y.shape[:2] or len(labels) != len(x) or len(times) != x.shape[1] or not (np.diff(times) > 0).all():
        raise ValueError('Aligned trials and a unique increasing common time grid required.')
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError('At least two directions required.')
    left, right = np.triu_indices(len(x), 1)
    masks = [((labels[left] == a) & (labels[right] == b)) | ((labels[left] == b) & (labels[right] == a))
             for i, a in enumerate(classes) for b in classes[i + 1:]]
    rows = []
    for j, time in enumerate(times):
        dx, dy = pdist(x[:, j]), pdist(y[:, j])
        a, b = (np.asarray([values[mask].mean() for mask in masks]) for values in (dx, dy))
        rho = _metric_correlation(a, b, rank=True)
        rows.append(dict(time_index=float(time), geometry_spearman=rho,
                         direction_pairs=len(masks), undefined_reason=None if rho is not None else 'constant_or_insufficient_pair_distances'))
    valid = [r['geometry_spearman'] for r in rows if r['geometry_spearman'] is not None]
    return dict(direction_geometry_all=float(np.mean(valid)) if valid else None,
                per_time=rows, valid_times=len(valid), total_times=len(rows),
                undefined_reason=None if valid else 'no_defined_time_correlations')


def evaluate_radial_behavior_correlation(embedding, behavior, directions, *, embedding_center, behavior_center):
    """Trial-wise radial Pearson r with caller-supplied fixed reference centers.

    Returns a direction-balanced mean of within-direction trial means. Centers
    can be descriptive full-data centers or training-fitted centers; the caller
    must document their provenance. No reference center is fitted here.
    """
    x = _metric_array(embedding, 'embedding', 3)
    y = _metric_array(behavior, 'behavior', 3)
    labels = _metric_array(directions, 'directions', 1)
    cx = _metric_array(embedding_center, 'embedding_center', 1)
    cy = _metric_array(behavior_center, 'behavior_center', 1)
    if (x.shape[:2] != y.shape[:2] or len(labels) != len(x)
            or cx.shape != (x.shape[2],) or cy.shape != (y.shape[2],)):
        raise ValueError('Aligned trials/directions and matching center dimensions required.')
    rx, ry = np.linalg.norm(x - cx, axis=2), np.linalg.norm(y - cy, axis=2)
    rows = []
    for i in range(len(x)):
        r = _metric_correlation(rx[i], ry[i])
        rows.append(dict(trial_index=i, direction=float(labels[i]), hand_radius_pearson=r,
                         undefined_reason=None if r is not None else 'constant_or_insufficient_radius'))
    groups = []
    for direction in np.unique(labels):
        values = [row['hand_radius_pearson'] for row in rows if row['direction'] == direction and row['hand_radius_pearson'] is not None]
        groups.append(dict(direction=float(direction), mean=float(np.mean(values)) if values else None,
                           valid_trials=len(values), total_trials=int((labels == direction).sum())))
    values = [g['mean'] for g in groups if g['mean'] is not None]
    # Missing entire directions must not silently change a direction-balanced score.
    complete = len(values) == len(groups)
    return dict(hand_radius_pearson=float(np.mean(values)) if complete else None,
                per_trial=rows, per_direction=groups,
                undefined_reason=None if complete else 'direction_without_defined_trial_correlation')


def evaluate_template_geometry(source, target, source_conditions, target_conditions, *, minimum_conditions=2):
    """Spearman correlation of matched template RDMs, allowing unequal dimensions.

    Preprocessing, condition bins, minimum per-bin counts and required condition
    coverage are caller responsibilities. Each condition must have one template.
    """
    x, y = _metric_array(source, 'source', 2), _metric_array(target, 'target', 2)
    a, b = np.asarray(source_conditions), np.asarray(target_conditions)
    if (a.ndim != 1 or b.ndim != 1 or len(a) != len(x) or len(b) != len(y)
            or len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b)):
        raise ValueError('Each template requires a unique scalar condition identifier.')
    if any(ids.dtype.kind in 'fc' and not np.isfinite(ids).all() for ids in (a, b)):
        raise ValueError('Condition identifiers must be finite.')
    if isinstance(minimum_conditions, bool) or not isinstance(minimum_conditions, int) or minimum_conditions < 2:
        raise ValueError('minimum_conditions must be an integer >= 2.')
    common, ia, ib = np.intersect1d(a, b, return_indices=True)
    rho = None
    reason = 'insufficient_common_conditions'
    if len(common) >= minimum_conditions:
        rho = _metric_correlation(pdist(x[ia]), pdist(y[ib]), rank=True)
        reason = None if rho is not None else 'constant_or_insufficient_pair_distances'
    return dict(spearman=rho, common_conditions=common.tolist(), n_conditions=len(common),
                n_pairs=len(common) * (len(common) - 1) // 2, undefined_reason=reason)


def evaluate_activity_radius_correlation(activity, radius):
    """Descriptive correlation/OLS of caller-aggregated complete-cycle values.

    Positive correlation is not inherently better. No cycle detection, reference
    center selection, behavior matching or causal interpretation is performed.
    """
    x, y = _metric_array(activity, 'activity', 1), _metric_array(radius, 'radius', 1)
    if x.shape != y.shape or (x < 0).any() or (y < 0).any():
        raise ValueError('Aligned nonnegative activity and radius required.')
    rho = _metric_correlation(x, y, rank=True)
    slope = intercept = None
    if len(x) >= 2 and np.ptp(x) > 0:
        slope, intercept = map(float, np.polyfit(x, y, 1))
    return dict(spearman=rho, slope=slope, intercept=intercept, cycles=len(x),
                undefined_reason=None if rho is not None else 'constant_or_insufficient_cycle_values')


def evaluate_embedding_degeneracy(embedding):
    """Centered SVD diagnostics; no universal pass/fail threshold is imposed.

    total_variance uses the population (1/N) convention. A constant embedding
    has effective dimension 0 and undefined explained-variance ratios.
    """
    x = _metric_array(embedding, 'embedding', 2)
    eigenvalues = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2 / len(x)
    total = float(eigenvalues.sum())
    ratios = eigenvalues / total if total else None
    return dict(samples=len(x), dimensions=x.shape[1], total_variance=total,
                explained_variance_ratio=ratios.tolist() if ratios is not None else None,
                effective_dimension=float(1 / np.sum(ratios ** 2)) if ratios is not None else 0.,
                constant=not bool(total), undefined_reason=None if total else 'constant_embedding')


@dataclass
class RidgeReadout:
    """Standardized multivariate Ridge predictor preserving train mean and scale."""

    mean: Any
    scale: Any
    coef: Any
    bias: Any

    def predict(self, values):
        return ((values - self.mean) / self.scale) @ self.coef + self.bias


def fit_standardized_ridge(x, y, alphas):
    """Fit standardized multi-output Ridge regression (per-output or shared alpha)."""
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        xt = torch.as_tensor(x, dtype=torch.float64)
        yt = torch.as_tensor(y, dtype=torch.float64, device=xt.device)
        alpha_seq = [float(alphas)] * yt.shape[1] if np.isscalar(alphas) else [float(a) for a in alphas]
        if len(alpha_seq) != yt.shape[1]:
            raise ValueError('alphas must be scalar or match target columns.')
        mean, scale = xt.mean(0), xt.std(0, correction=0)
        scale = torch.where(scale > 0, scale, 1.0)
        z, bias = (xt - mean) / scale, yt.mean(0)
        gram, cross = z.T @ z, z.T @ (yt - bias)
        eye = torch.eye(xt.shape[1], dtype=xt.dtype, device=xt.device)
        coefficients = [torch.linalg.solve(gram + alpha * eye, cross[:, j]) for j, alpha in enumerate(alpha_seq)]
        return RidgeReadout(mean, scale, torch.stack(coefficients, dim=1), bias)

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or len(xa) != len(ya) or not len(xa):
        raise ValueError('Aligned non-empty 2D arrays required.')
    alpha_seq = [float(alphas)] * ya.shape[1] if np.isscalar(alphas) else [float(a) for a in alphas]
    if len(alpha_seq) != ya.shape[1]:
        raise ValueError('alphas must be scalar or match target columns.')
    mean = xa.mean(axis=0)
    scale = xa.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    z, bias = (xa - mean) / scale, ya.mean(axis=0)
    gram, cross = z.T @ z, z.T @ (ya - bias)
    eye = np.eye(xa.shape[1], dtype=np.float64)
    coefficients = [np.linalg.solve(gram + alpha * eye, cross[:, j]) for j, alpha in enumerate(alpha_seq)]
    return RidgeReadout(mean, scale, np.column_stack(coefficients), bias)


def knn_prefix_predictions(indices, labels, targets, *, classes, label_max_k=None):
    """Uniform prefix kNN predictions across k=1..K from pre-sorted neighbor indices."""
    idx = np.asarray(indices)
    y_labels = np.asarray(labels)
    y_targets = np.asarray(targets, dtype=np.float64)
    class_values = np.asarray(classes)
    ks = np.arange(1, idx.shape[1] + 1)
    predicted_targets = np.cumsum(y_targets[idx], axis=1) / ks[None, :, None]
    kd = idx.shape[1] if label_max_k is None else int(label_max_k)
    votes = np.cumsum(y_labels[idx[:, :kd], None] == class_values[None, None, :], axis=1)
    predicted_labels = class_values[votes.argmax(axis=2)]
    return predicted_labels, predicted_targets


def circular_angular_mae(true_labels, predicted_labels, *, step_degrees=45.0, period_degrees=360.0):
    """Mean and per-sample wrapped circular angular error for ordered discrete headings."""
    true_arr = np.asarray(true_labels, dtype=np.float64)
    pred_arr = np.asarray(predicted_labels, dtype=np.float64)
    if true_arr.shape != pred_arr.shape or not true_arr.size:
        raise ValueError('Non-empty matching label arrays required.')
    delta = np.abs(true_arr - pred_arr) * float(step_degrees)
    errors = np.minimum(delta, float(period_degrees) - delta)
    return float(errors.mean()), errors


def position_error_metrics(target, predicted, *, scale_factor=1.0):
    """Regression R² plus mean/median L1/Euclidean errors, optionally rescaled."""
    y_raw = np.asarray(target, dtype=np.float64)
    p_raw = np.asarray(predicted, dtype=np.float64)
    if y_raw.shape != p_raw.shape or not y_raw.size:
        raise ValueError('Matching non-empty target and predicted arrays required.')
    y = y_raw.reshape(-1, 1) if y_raw.ndim == 1 else y_raw
    p = p_raw.reshape(-1, 1) if p_raw.ndim == 1 else p_raw
    scores = regression_prediction_metrics(y, p)
    norms = np.linalg.norm(y - p, axis=1)
    scale = float(scale_factor)
    return dict(
        r2=scores['r2'],
        mae=float(scale * scores['mae']),
        medae=float(scale * np.median(norms)),
        rmse=float(scale * scores['rmse']),
        mean_euclidean_error=float(scale * norms.mean()),
        median_euclidean_error=float(scale * np.median(norms)),
    )


def fit_linear_alignment(source, target, *, kind='affine', weights=None, allow_collapsed=False):
    """Fit weighted global affine or orthogonal similarity alignment on training points."""
    x = np.asarray(source, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
        raise ValueError('Expected paired non-empty 2D point arrays.')
    if weights is None:
        w = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (len(x),):
            raise ValueError('Expected one weight per point.')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Nonfinite points or invalid weights')
    w = w / w.sum()
    mx = np.sum(w[:, None] * x, axis=0)
    my = np.sum(w[:, None] * y, axis=0)
    a = x - mx
    b = y - my
    denom = float(np.sum(w[:, None] * a * a))
    if denom <= 0:
        if not allow_collapsed:
            raise ValueError('Collapsed source layout')
        matrix = np.zeros((x.shape[1], y.shape[1]), dtype=np.float64)
        scale = 0.0 if kind in ('procrustes', 'similarity') else None
        return dict(matrix=matrix, offset=my, scale=scale, reflection=None)
    if kind == 'affine':
        matrix = np.linalg.lstsq(a * np.sqrt(w[:, None]), b * np.sqrt(w[:, None]), rcond=None)[0]
        scale = None
        reflection = None
    elif kind in ('procrustes', 'similarity'):
        u, _, vt = np.linalg.svd(a.T @ (w[:, None] * b), full_matrices=False)
        rotation = u @ vt
        scale = float(np.sum((a @ rotation) * (w[:, None] * b)) / denom)
        matrix = scale * rotation
        reflection = bool(np.linalg.det(rotation) < 0) if a.shape[1] == b.shape[1] else None
    else:
        raise ValueError('Mapping kind must be affine, procrustes, or similarity')
    offset = my - mx @ matrix
    return dict(matrix=matrix, offset=offset, scale=scale, reflection=reflection)


def evaluate_linear_alignment(
    train_source,
    train_target,
    test_source,
    test_target,
    *,
    kinds=('affine', 'similarity'),
    device=None,
):
    """Fit global linear/similarity maps on train exclusively and score columnwise test R²."""
    def column_r2_torch(truth, pred):
        error = ((truth - pred) ** 2).sum(0)
        variance = ((truth - truth.mean(0)) ** 2).sum(0)
        return torch.where(variance > 0, 1 - error / variance, torch.nan)

    if device is not None:
        x = torch.as_tensor(train_source, dtype=torch.float64, device=device)
        y = torch.as_tensor(train_target, dtype=torch.float64, device=device)
        xt = torch.as_tensor(test_source, dtype=torch.float64, device=device)
        yt = torch.as_tensor(test_target, dtype=torch.float64, device=device)
        xm, ym = x.mean(0), y.mean(0)
        xc, yc = x - xm, y - ym
        preds = {}
        if 'affine' in kinds:
            affine = torch.linalg.pinv(xc) @ yc
            preds['affine'] = (xt - xm) @ affine + ym
        if any(k in kinds for k in ('procrustes', 'similarity')):
            u, _, vh = torch.linalg.svd(xc.T @ yc, full_matrices=False)
            rotation = u @ vh
            denom = xc.square().sum()
            scale = ((xc @ rotation) * yc).sum() / denom if denom > 0 else torch.zeros((), dtype=xc.dtype, device=xc.device)
            sim_pred = scale * (xt - xm) @ rotation + ym
            for k in kinds:
                if k in ('procrustes', 'similarity'):
                    preds[k] = sim_pred
        output = []
        for name in kinds:
            scores = column_r2_torch(yt, preds[name])
            valid = torch.isfinite(scores)
            output.append(dict(
                alignment=name,
                test_r2=float(scores[valid].mean().cpu()) if bool(valid.any()) else None,
                defined_dimensions=int(valid.sum().cpu()),
            ))
        return output

    xt = np.asarray(test_source, dtype=np.float64)
    yt = np.asarray(test_target, dtype=np.float64)
    output = []
    for name in kinds:
        fit = fit_linear_alignment(train_source, train_target, kind=name, allow_collapsed=True)
        pred = xt @ fit['matrix'] + fit['offset']
        error = np.sum((yt - pred) ** 2, axis=0)
        variance = np.sum((yt - yt.mean(axis=0)) ** 2, axis=0)
        valid = variance > 0
        r2_vals = 1.0 - error[valid] / variance[valid]
        output.append(dict(
            alignment=name,
            test_r2=float(np.mean(r2_vals)) if valid.any() else None,
            defined_dimensions=int(valid.sum()),
        ))
    return output


def partial_distance_rsa(embedding, behavior, time_values):
    """Pearson RSA after OLS residualizing pairwise distances on standardized time distance."""
    x = _metric_array(embedding, 'embedding', 2)
    y = _metric_array(behavior, 'behavior', 2)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError('Partial RSA requires aligned finite arrays with at least three rows.')
    t = _metric_array(time_values, 'time_values', 1)
    if len(t) != len(x):
        raise ValueError('Time values must match embedding row count.')
    time_dist = pdist(t[:, None])
    std_t = float(time_dist.std())
    if std_t == 0:
        return None
    a, b = pdist(x), pdist(y)
    design = np.column_stack([np.ones(len(time_dist)), (time_dist - time_dist.mean()) / std_t])
    values = np.column_stack([a, b])
    residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    scale = np.linalg.norm(values - values.mean(axis=0), axis=0)
    if np.any(scale == 0) or np.any(np.linalg.norm(residual, axis=0) <= 1e-10 * scale):
        return None
    return safe_correlation(residual[:, 0], residual[:, 1])


def lag_shifted_distance_rsa(
    embedding,
    behavior,
    lags,
    *,
    anchors=None,
    pair_indices=None,
    time_index=None,
    min_length=2,
):
    """Time-lagged distance RSA over aligned anchors or pre-sampled (left, right) pairs."""
    if (anchors is None) == (pair_indices is None):
        raise ValueError('Provide exactly one of anchors or pair_indices.')
    x = _metric_array(embedding, 'embedding', 2)
    y_raw = np.asarray(behavior, dtype=np.float64)
    y = y_raw[:, None] if y_raw.ndim == 1 else y_raw
    if y.ndim != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError('behavior must be a nonempty finite 1D or 2D array.')
    lag_list = [int(lag) for lag in lags]
    rows = []

    if anchors is not None:
        idx = np.asarray(anchors, dtype=int)
        if idx.ndim != 1 or not len(idx) or idx.min() + min(lag_list) < 0 or idx.max() + max(lag_list) >= len(y):
            raise ValueError('Lag window crosses behavior boundary.')
        if idx.max() >= len(x) or idx.min() < 0:
            raise ValueError('Anchor index out of range for embedding.')
        neural = pdist(x[idx])
        for lag in lag_list:
            beh = pdist(y[idx + lag])
            r = safe_correlation(neural, beh, min_length=min_length)
            r_s = safe_correlation(neural, beh, rank=True, min_length=min_length) if lag == 0 else None
            rows.append(dict(lag=lag, pearson=r, spearman=r_s, pairs=len(neural)))
        return rows

    if time_index is None:
        raise ValueError('time_index is required when pair_indices is given.')
    left, right = (np.asarray(v, dtype=int) for v in pair_indices)
    times = np.asarray(time_index, dtype=int)
    if left.shape != right.shape or left.ndim != 1 or not len(left):
        raise ValueError('Nonempty matching pair index arrays required.')
    if times[left].min() + min(lag_list) < 0 or times[right].min() + min(lag_list) < 0:
        raise ValueError('Negative lagged behavior index.')
    if times[left].max() + max(lag_list) >= len(y) or times[right].max() + max(lag_list) >= len(y):
        raise ValueError('Lagged behavior index exceeds behavior array.')
    neural = np.linalg.norm(x[left] - x[right], axis=1)
    for lag in lag_list:
        beh = np.linalg.norm(y[times[left] + lag] - y[times[right] + lag], axis=1)
        r = safe_correlation(neural, beh, min_length=min_length)
        r_s = safe_correlation(neural, beh, rank=True, min_length=min_length) if lag == 0 else None
        rows.append(dict(lag=lag, pearson=r, spearman=r_s, pairs=len(left)))
    return rows
