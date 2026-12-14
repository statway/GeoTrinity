from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier


def _reconstruction_errors(original, reconstruction, train_mean):
    """Compute MSE and scale-invariant NMSE; zero reference variance is undefined."""
    x, recon, mean = (np.asarray(value, dtype=np.float64)
                      for value in (original, reconstruction, train_mean))
    residual, centered = x - recon, x - mean
    scale = max(float(np.abs(residual).max()), float(np.abs(centered).max()))
    mse = float(np.mean(residual ** 2))
    if not np.isfinite(mse) or not np.isfinite(centered).all():
        raise ValueError('Reconstruction metrics require finite values and finite MSE.')
    if scale == 0:
        return mse, None
    variance = float(np.mean((centered / scale) ** 2))
    nmse = float(np.mean((residual / scale) ** 2) / variance) if variance > 0 else None
    return mse, nmse


def _fit_with_convergence_report(model, features, labels):
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(features, labels)
    messages = [str(item.message) for item in caught
                if issubclass(item.category, ConvergenceWarning)]
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.warn(str(item.message), item.category)
    return {'converged': not messages, 'convergence_warnings': messages,
            'reached_max_iter': bool(np.max(model.n_iter_) >= model.max_iter)}


def _upper_tri_distances(x: np.ndarray) -> np.ndarray:
    """Compute condensed Euclidean distances without an N x N x D temporary."""
    return pdist(x, metric='euclidean')


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    r, _ = spearmanr(a, b)
    return float(r)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    return float(pearsonr(a, b).statistic)


def safe_correlation(a, b, *, rank: bool = False, min_length: int = 2) -> float | None:
    """Pearson or Spearman correlation returning None for short, constant, or nonfinite arrays."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or len(arr_a) != len(arr_b) or len(arr_a) < min_length:
        return None
    if not np.isfinite(arr_a).all() or not np.isfinite(arr_b).all():
        return None
    if any(np.ptp(v) <= 1e-12 * max(float(np.max(np.abs(v))), 1e-12) for v in (arr_a, arr_b)):
        return None
    value = float(spearmanr(arr_a, arr_b).statistic if rank else np.corrcoef(arr_a, arr_b)[0, 1])
    return value if np.isfinite(value) else None


def summarize_seed_records(
    records,
    keys,
    *,
    value_key: str = 'value',
    output_key: str = 'value',
    seed_key: str = 'seed',
) -> list[dict]:
    """One score per seed, then equal-seed mean and sample SD (ddof=1), never pooled."""
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        groups.setdefault(tuple(record[k] for k in keys), []).append(record)
    output = []
    for identity, rows in groups.items():
        if len({int(r[seed_key]) for r in rows}) != len(rows):
            raise ValueError('Duplicate seed in joint score')
        values = [float(r[value_key]) for r in rows if r[value_key] not in (None, '')]
        output.append(
            dict(zip(keys, identity))
            | {
                output_key: float(np.mean(values)) if values else None,
                'seed_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                'seed_min': min(values) if values else None,
                'seed_max': max(values) if values else None,
                'valid_seeds': len(values),
                **{
                    f'seed_{r[seed_key]}': float(r[value_key]) if r[value_key] not in (None, '') else None
                    for r in rows
                },
            }
        )
    return output


def aggregate_seed_fields(
    rows,
    keys,
    fields,
    *,
    seeds=(123, 456, 789),
    seed_key: str = 'seed',
) -> list[dict]:
    """Equal-seed means and sample SD across required seeds; incomplete metrics stay None."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    expected_seeds = set(seeds)
    for identity, group in groups.items():
        if len(group) != len(seeds) or {int(r[seed_key]) for r in group} != expected_seeds:
            raise ValueError(f'Missing or duplicate seed in {identity}')
        row = dict(zip(keys, identity))
        row['seeds'] = len(seeds)
        for field in fields:
            values = []
            for seed in seeds:
                raw = next(r[field] for r in group if int(r[seed_key]) == seed)
                value = float(raw) if raw not in (None, '') and np.isfinite(float(raw)) else None
                row[f'{field}_seed_{seed}'] = value
                if value is not None:
                    values.append(value)
            row[f'{field}_valid_seeds'] = len(values)
            complete = len(values) == len(seeds)
            row[field] = float(np.mean(values)) if complete else None
            row[f'{field}_sd'] = float(np.std(values, ddof=1)) if complete and len(values) > 1 else None
        result.append(row)
    return result


@torch.no_grad()
def diffusion_pair_distances(probabilities, left, right, batch_size=1024):
    """Evaluate sqrt(-2 log G) on selected pairs without an N x N matrix."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        raise ValueError("Pair index arrays must have matching shapes.")
    result = np.empty(left.shape, dtype=np.float64)
    for start in range(0, len(left), batch_size):
        stop = start + batch_size
        a = np.asarray(probabilities[left[start:stop]])
        b = np.asarray(probabilities[right[start:stop]])
        identical = (a == b).all(axis=1)
        a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
        if not np.isfinite(a).all() or not np.isfinite(b).all() or (a < 0).any() or (b < 0).any():
            raise ValueError("Diffusion probability rows must be finite and nonnegative.")
        am, bm = a.sum(axis=1, keepdims=True), b.sum(axis=1, keepdims=True)
        if (am <= 0).any() or (bm <= 0).any():
            raise ValueError("Diffusion probability rows must have positive mass.")
        ra = np.sqrt(a / am)
        rb = np.sqrt(b / bm)
        G = (ra * rb).sum(axis=1).clip(1e-12, 1.0)
        G[identical] = 1.0
        d = np.sqrt(-2.0 * np.log(G) + 0.0)
        close = (G > 0.99) & ~identical
        if close.any():
            h2 = np.square(ra[close] - rb[close]).sum(axis=1)
            d[close] = np.sqrt(-2.0 * np.log1p(np.maximum(-0.5 * h2, 1e-12 - 1.0)) + 0.0)
        result[start:stop] = d
    result[left == right] = 0
    return result


def evaluate_classifier(
    train_encodings: torch.Tensor | np.ndarray,
    train_labels: torch.Tensor | np.ndarray,
    test_encodings: torch.Tensor | np.ndarray,
    test_labels: torch.Tensor | np.ndarray,
    hidden_layer_sizes: tuple[int, ...] = (256, 128),
    max_iter: int = 500,
    random_state: int = 0,
) -> dict:
    """Fit a classifier and return accuracy, normalized confusion matrix and class labels."""
    if isinstance(train_encodings, torch.Tensor):
        train_encodings = train_encodings.detach().cpu().numpy()
    if isinstance(test_encodings, torch.Tensor):
        test_encodings = test_encodings.detach().cpu().numpy()
    if isinstance(train_labels, torch.Tensor):
        train_labels = train_labels.detach().cpu().numpy()
    if isinstance(test_labels, torch.Tensor):
        test_labels = test_labels.detach().cpu().numpy()

    train_labels = np.asarray(train_labels).ravel()
    test_labels = np.asarray(test_labels).ravel()
    if len(train_labels) != len(train_encodings) or len(test_labels) != len(test_encodings):
        raise ValueError('Class labels must align with training and test encodings.')
    # The joint vocabulary only assigns category IDs; probe fitting still uses
    # training rows exclusively. Unseen test categories remain scoreable errors.
    classes, codes = np.unique(np.concatenate((train_labels, test_labels)), return_inverse=True)
    train_codes, test_codes = codes[:len(train_labels)], codes[len(train_labels):]

    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=random_state,
    )
    clf.fit(train_encodings, train_codes)
    preds = clf.predict(test_encodings)
    acc = float(accuracy_score(test_codes, preds))

    labels = np.unique(np.concatenate((test_codes, preds)))
    return {
        "accuracy": acc,
        "confusion_matrix": confusion_matrix(test_codes, preds, labels=labels, normalize="true"),
        "class_labels": classes[labels],
    }


def evaluate_embedding_correlation(
    data: torch.Tensor | np.ndarray,
    latent: torch.Tensor | np.ndarray,
    reference_features: torch.Tensor | np.ndarray | None = None,
    sample_size: int = 2000,
    random_state: int = 0,
    *,
    diffusion_distance_getter=None,
) -> dict[str, float | None]:
    """Compare sampled distances; undefined correlations are returned as None."""
    rng = np.random.default_rng(random_state)

    def to_np(x: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)

    X = to_np(data)
    Z = to_np(latent)

    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    if Z.ndim > 2:
        Z = Z.reshape(Z.shape[0], -1)

    n = X.shape[0]
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    X_sub = X[idx]
    Z_sub = Z[idx]

    d_input = _upper_tri_distances(X_sub)
    d_latent = _upper_tri_distances(Z_sub)

    results: dict[str, float] = {
        "input_latent_spearman": float(_spearman(d_input, d_latent)),
        "input_latent_pearson": float(_pearson(d_input, d_latent)),
    }

    if diffusion_distance_getter is not None:
        matrix = to_np(diffusion_distance_getter(idx))
        if matrix.shape != (len(idx), len(idx)):
            raise ValueError("Diffusion distance getter must return a square sampled matrix.")
        d_diffusion = matrix[np.triu_indices(len(idx), k=1)]
    elif reference_features is not None:
        reference = to_np(reference_features)
        if reference.ndim > 2:
            reference = reference.reshape(reference.shape[0], -1)
        d_diffusion = _upper_tri_distances(reference[idx])
    if diffusion_distance_getter is not None or reference_features is not None:
        results["diffusion_latent_spearman"] = float(_spearman(d_diffusion, d_latent))
        results["diffusion_latent_pearson"] = float(_pearson(d_diffusion, d_latent))
        results["input_diffusion_spearman"] = float(_spearman(d_input, d_diffusion))
        results["input_diffusion_pearson"] = float(_pearson(d_input, d_diffusion))

    return {key: value if np.isfinite(value) else None for key, value in results.items()}


def reconstruction_mse(
    data: torch.Tensor | np.ndarray,
    reconstructions: torch.Tensor | np.ndarray,
) -> float:
    """Return finite FP32 reconstruction MSE for identical, nonempty shapes."""
    import torch.nn.functional as F

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    if isinstance(reconstructions, np.ndarray):
        reconstructions = torch.from_numpy(reconstructions)
    if data.shape != reconstructions.shape:
        raise ValueError("Data and reconstructions must have identical shapes; broadcasting is not allowed.")
    if data.numel() == 0:
        raise ValueError("Data and reconstructions must be nonempty.")
    data = data.to(device=reconstructions.device, dtype=torch.float32)
    reconstructions = reconstructions.float()
    if not torch.isfinite(data).all() or not torch.isfinite(reconstructions).all():
        raise ValueError("Data and reconstructions must contain finite FP32 values.")
    mse = F.mse_loss(reconstructions, data)
    if not torch.isfinite(mse):
        raise ValueError("Reconstruction MSE is not finite; rescale the inputs.")
    return float(mse.item())


def latent_stats(latent: torch.Tensor | np.ndarray) -> dict[str, float]:
    if isinstance(latent, torch.Tensor):
        z = latent.detach().cpu().float().numpy()
    else:
        z = np.asarray(latent, dtype=np.float32)
    return {
        "mean": float(z.mean()),
        "std": float(z.std()),
        "min": float(z.min()),
        "max": float(z.max()),
    }
