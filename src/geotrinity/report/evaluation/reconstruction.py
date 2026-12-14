from __future__ import annotations

import hashlib
import warnings
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .metrics import _fit_with_convergence_report, _reconstruction_errors


def _training_fingerprint(features, labels):
    x = np.asarray(features, dtype=np.float32).reshape(len(features), -1)
    y = np.asarray(labels).reshape(-1)
    digest = hashlib.sha256()
    digest.update(str((x.shape, y.shape, str(y.dtype))).encode())
    digest.update(np.ascontiguousarray(x).tobytes())
    digest.update(np.ascontiguousarray(y).tobytes())
    return digest.hexdigest()


def _effective_pca_components(features, n_components):
    if isinstance(n_components, (bool, np.bool_)) or not isinstance(n_components, (int, np.integer)):
        raise TypeError('n_components must be a positive integer.')
    if n_components < 1 or len(features) < 2 or features.shape[1] < 1:
        raise ValueError('PCA requires positive n_components, at least two samples and one feature.')
    return min(n_components, features.shape[1], len(features) - 1)


def fit_pca_classifier_evaluator(
    features: np.ndarray, labels: np.ndarray, n_components: int = 50,
    random_state: int | None = 123, classifier_space: str = 'pca',
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit train-only PCA geometry and a logistic classifier in PCA or raw space."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(features, dtype=np.float32).reshape(len(features), -1)
    if classifier_space not in ('pca', 'raw'):
        raise ValueError("classifier_space must be 'pca' or 'raw'.")
    pca = PCA(n_components=_effective_pca_components(x, n_components),
              random_state=random_state)
    reference = pca.fit_transform(x)
    classifier = LogisticRegression(max_iter=1000, random_state=random_state)
    convergence = _fit_with_convergence_report(
        classifier, x if classifier_space == 'raw' else reference, np.asarray(labels).reshape(-1))
    return {'pca': pca, 'classifier': classifier,
            'classifier_space': classifier_space,
            'training_sha256': _training_fingerprint(x, labels),
            'classifier_convergence': convergence}, reference


def load_pixel_evaluator(path, train_images, train_labels, *, n_components,
                         classifier_space, random_state=123, allow_create=False):
    """Validate and reuse one train-only pixel evaluator across comparison methods."""
    from pathlib import Path
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning
    path = Path(path)
    x = np.asarray(train_images, dtype=np.float32).reshape(len(train_images), -1)
    effective_components = _effective_pca_components(x, n_components)
    if classifier_space not in ('pca', 'raw'):
        raise ValueError("classifier_space must be 'pca' or 'raw'.")
    fingerprint = _training_fingerprint(train_images, train_labels)
    if path.exists():
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            evaluator = joblib.load(path)
        required = {'training_sha256', 'classifier_convergence'}
        missing = required.difference(evaluator)
        if missing:
            raise ValueError(f"Evaluator is missing required fields: {', '.join(sorted(missing))}")
        if (evaluator['classifier_space'] != classifier_space
                or evaluator['pca'].n_components_ != effective_components):
            raise ValueError(
                f'Evaluator must use classifier_space={classifier_space!r} and '
                f'{effective_components} PCA components for this training data.')
        recorded = evaluator['training_sha256']
        if recorded != fingerprint:
            raise ValueError('Evaluator training images/labels differ from this experiment.')
    elif allow_create:
        evaluator, _ = fit_pca_classifier_evaluator(
            train_images, train_labels, n_components=n_components,
            random_state=random_state, classifier_space=classifier_space)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(evaluator, path)
    else:
        raise FileNotFoundError(f'Missing common evaluator: {path}')
    return evaluator, {'path': str(path.resolve()),
                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'training_sha256': fingerprint, 'sklearn_version': sklearn.__version__,
                       'classifier_random_state': evaluator['classifier'].random_state,
                       'classifier_convergence': evaluator['classifier_convergence']}


def _classifier_features(
    features: np.ndarray, evaluator: dict[str, Any], transformed: np.ndarray | None = None,
) -> np.ndarray:
    """Select raw or fitted PCA features; transform only when predictions need it."""
    space = evaluator['classifier_space']
    if space not in ('raw', 'pca'):
        raise ValueError("classifier_space must be 'pca' or 'raw'.")
    if space == 'raw':
        return features
    return transformed if transformed is not None else evaluator['pca'].transform(features)


def predict_with_evaluator(features: np.ndarray, evaluator: dict[str, Any]) -> np.ndarray:
    """Predict using the evaluator's declared classifier feature space."""
    x = np.asarray(features, dtype=np.float32).reshape(len(features), -1)
    classifier_features = _classifier_features(x, evaluator)
    return evaluator['classifier'].predict(classifier_features)


def transform_with_evaluator(
    features: np.ndarray, evaluator: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Map samples to a fitted evaluator space and return features and predictions."""
    x = np.asarray(features, dtype=np.float32).reshape(len(features), -1)
    transformed = evaluator['pca'].transform(x)
    classifier_features = _classifier_features(x, evaluator, transformed)
    return transformed, evaluator['classifier'].predict(classifier_features)


def feature_frechet_distance(real_features, generated_features):
    """Gaussian feature distribution distance, using a symmetric PSD eigensolver."""
    a, b = np.asarray(real_features, dtype=np.float64), np.asarray(generated_features, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b)) < 2:
        raise ValueError('Expected two feature matrices with matching dimensions and >=2 samples.')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Feature matrices must be finite.')
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    values, vectors = np.linalg.eigh(ca)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    middle = root @ cb @ root
    cross_trace = np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0)).sum()
    value = np.square(a.mean(0) - b.mean(0)).sum() + np.trace(ca) + np.trace(cb) - 2 * cross_trace
    return float(max(value, 0.))


def evaluate_reconstruction_metrics(original, reconstruction, labels, evaluator,
                                    train_mean):
    """Evaluate reconstruction fidelity and semantics for arbitrary sample arrays."""
    x = np.asarray(original, dtype=np.float64).reshape(len(original), -1)
    recon = np.asarray(reconstruction, dtype=np.float64).reshape(len(reconstruction), -1)
    if x.shape != recon.shape:
        raise ValueError('Original and reconstruction shapes must match.')
    labels = np.asarray(labels).reshape(-1)
    if len(labels) != len(x):
        raise ValueError('Labels must contain one value per reconstructed sample.')
    mean = np.asarray(train_mean, dtype=np.float64).reshape(1, -1)
    if mean.shape[1] != x.shape[1]:
        raise ValueError('Training mean must match the flattened feature dimension.')
    x_features, x_predictions = transform_with_evaluator(x, evaluator)
    recon_features, recon_predictions = transform_with_evaluator(recon, evaluator)
    mse, nmse = _reconstruction_errors(x, recon, mean)
    x_norm = np.hypot.reduce(x, axis=1, keepdims=True)
    recon_norm = np.hypot.reduce(recon, axis=1, keepdims=True)
    valid = (x_norm[:, 0] > 0) & (recon_norm[:, 0] > 0)
    cosine = np.sum((x[valid] / x_norm[valid]) * (recon[valid] / recon_norm[valid]), axis=1)
    return {
        'test_reconstruction_mse': mse,
        'test_reconstruction_nmse': nmse,
        'reconstruction_prediction_consistency': float(np.mean(x_predictions == recon_predictions)),
        'reconstruction_label_accuracy': float(np.mean(recon_predictions == labels)),
        'evaluator_test_accuracy': float(np.mean(x_predictions == labels)),
        'test_reconstruction_cosine': float(np.mean(cosine)) if valid.any() else None,
        'test_reconstruction_cosine_valid_count': int(valid.sum()),
    }


def evaluate_image_reconstruction_metrics(original, reconstruction):
    """Evaluate image fidelity, requiring scikit-image for SSIM."""
    x = np.asarray(original, dtype=np.float32)
    recon = np.asarray(reconstruction, dtype=np.float32)
    if x.shape != recon.shape or x.ndim < 3:
        raise ValueError('Original and reconstruction must be matching image batches.')
    try:
        from skimage.metrics import structural_similarity
    except ModuleNotFoundError as error:
        if error.name.split('.')[0] != 'skimage':
            raise
        raise ModuleNotFoundError(
            "Image reconstruction evaluation requires scikit-image. "
            "Install it with `python -m pip install scikit-image`, "
            "or install GeoTrinity with the evaluation extra: `python -m pip install -e '.[evaluation]'`."
        ) from error
    flat_x, flat_recon = x.reshape(len(x), -1), recon.reshape(len(recon), -1)
    positive = np.maximum(flat_recon, 0)
    x_mass = flat_x/np.maximum(flat_x.sum(1, keepdims=True), 1e-12)
    recon_mass = positive/np.maximum(positive.sum(1, keepdims=True), 1e-12)
    return {
        'test_ssim': float(np.mean([structural_similarity(a, b, data_range=1.)
                                      for a, b in zip(x, recon)])),
        'test_unit_mass_mse': float(np.mean((x_mass-recon_mass)**2)),
        'negative_pixel_fraction': float(np.mean(flat_recon < 0)),
        'above_one_pixel_fraction': float(np.mean(flat_recon > 1)),
        'out_of_range_pixel_fraction': float(np.mean((flat_recon < 0) | (flat_recon > 1))),
        'pixel_preprocessing': {
            'mse_cosine_classification_ssim': 'Unclipped reconstructed pixels in original [0,1] units',
            'unit_mass_mse': 'Negative values set to zero, then normalize each image to unit mass',
            'feature_frechet': 'CNN inputs clipped to [0,1]',
        },
    }


def evaluate_interpolation_paths(features, endpoint_features, reference_features,
                                 predictions=None, endpoint_labels=None):
    """Evaluate decoded paths in a frozen, independently fitted feature space.

    Returns per-path observations as well as means; nearest neighbors exclude
    endpoints in time (t=0 and t=1), not training observations.
    """
    p = np.asarray(features, dtype=np.float64)
    ends = np.asarray(endpoint_features, dtype=np.float64)
    if p.ndim != 3 or p.shape[1] < 3 or ends.shape != (len(p), 2, p.shape[2]):
        raise ValueError('Expected paths (pairs, steps>=3, features) and endpoints (pairs,2,features).')
    steps = np.hypot.reduce(np.diff(p, axis=1), axis=2)
    chord = np.hypot.reduce(ends[:, 1]-ends[:, 0], axis=1)

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                         where=denominator > 0)

    step_scale = steps.max(1, keepdims=True)
    relative_steps = np.divide(steps, step_scale, out=np.zeros_like(steps), where=step_scale > 0)
    observations = {
        'step_cv': ratio(relative_steps.std(1), relative_steps.mean(1)),
        'endpoint_error': np.hypot.reduce(p[:, [0, -1]]-ends, axis=2).mean(1),
        'endpoint_coverage': ratio(np.hypot.reduce(p[:, -1]-p[:, 0], axis=1), chord),
        'path_length_over_endpoint_distance': ratio(steps.sum(1), chord),
    }
    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(reference_features)
    distances = nn.kneighbors(p[:, 1:-1].reshape(-1, p.shape[2]), return_distance=True)[0]
    observations['off_manifold_distance'] = distances.reshape(len(p), -1).mean(1)
    if predictions is not None and endpoint_labels is not None:
        same = np.asarray(endpoint_labels)[:, 0] == np.asarray(endpoint_labels)[:, 1]
        keep = (np.asarray(predictions)[:, 1:-1] == np.asarray(endpoint_labels)[:, :1]).mean(1)
        observations['same_class_retention'] = np.where(same, keep, np.nan)
    summary = {k: float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None
               for k, v in observations.items()}
    summary.update({f'{k}_valid_count': int(np.isfinite(observations[k]).sum())
                    for k in ('step_cv', 'endpoint_coverage', 'path_length_over_endpoint_distance')})
    return summary, observations


def evaluate_decoded_interpolation(paths, endpoints, endpoint_labels, reference_features, evaluator):
    """Score decoded image paths using frozen geometry and raw/PCA classifier settings.

    Pixel bounds assume images in 0-1 units. Generated interiors have no known
    ground truth; these are interpolation diagnostics, not unconditional generation scores.
    """
    paths = np.asarray(paths, dtype=np.float32)
    count, steps = paths.shape[:2]
    flattened = paths.reshape(count * steps, -1)
    features = evaluator['pca'].transform(flattened).reshape(count, steps, -1)
    ends = np.asarray(endpoints).reshape(count * 2, -1)
    end_features = evaluator['pca'].transform(ends).reshape(count, 2, -1)
    predictions = predict_with_evaluator(flattened, evaluator).reshape(count, steps)
    summary, observations = evaluate_interpolation_paths(
        features, end_features, reference_features, predictions, endpoint_labels)
    endpoint_error = (
        paths[:, [0, -1]].reshape(count, 2, -1) - ends.reshape(count, 2, -1)
    )
    observations['endpoint_pixel_mse'] = np.square(endpoint_error).mean(axis=(1, 2))
    interiors = paths[:, 1:-1].reshape(count, -1)
    observations['interior_out_of_range_fraction'] = (
        (interiors < 0) | (interiors > 1)).mean(axis=1)
    observations['endpoint_distance_ratio_error'] = np.abs(observations['endpoint_coverage'] - 1)
    for key in ('endpoint_pixel_mse', 'interior_out_of_range_fraction', 'endpoint_distance_ratio_error'):
        values = observations[key]
        finite = np.isfinite(values)
        summary[key] = float(values[finite].mean()) if finite.any() else None
    return summary, observations, predictions
