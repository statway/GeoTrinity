"""Unified general-data (MNIST) preparation and quantitative evaluation runner.

Usage:
    python general_data_analysis/run_plot_calc.py <task> [args...]
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from types import SimpleNamespace

import joblib
import numpy as np
import torch

# =============================================================================
# Shared Constants, Configs, Dataset Loaders, and I/O Helpers
# =============================================================================

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from torchvision import datasets

from geotrinity import Trinity
from geotrinity.config import DefaultConfig
from geotrinity.report.evaluation import load_pixel_evaluator
from geotrinity.utils.checkpoint import torch_load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
USPS_DATA_ROOT = DATA_ROOT / "usps"
OUTPUT_ROOT = ROOT / "results" / "general_data"

DEFAULT_SEEDS = (123, 456, 789)
MNIST_INTERPOLATION_PCA_COMPONENTS = 200
MNIST_INTERPOLATION_STEPS = 10
MNIST_PAIR_COUNT = 200
DISTANCE_SAMPLE_SEED = 123
GEODESIC_DISTANCE_PAIRS = 10_000
GEODESIC_NEIGHBORS = 30
MNIST_PIXEL_EVALUATOR_PATH = OUTPUT_ROOT / "mnist" / "evaluator.joblib"
MNIST_PIXEL_EVALUATOR_SEED = 123
MNIST_EVALUATOR_DESCRIPTION = (
    "train-fitted raw-pixel logistic regression + PCA200 interpolation geometry"
)
MANIFOLD_METHODS = ("geotrinity", "diffusion_maps", "phate", "dtne", "umap")
MANIFOLD_GRAPH_K = (10, 20, 30)
MANIFOLD_NEIGHBORHOOD_K = (10, 20, 30)
APPENDIX_BASELINES = (
    "diffusion_maps",
    "phate",
    "dtne",
    "tsne",
    "umap",
    "geotrinity_diffusion",
    "geotrinity_latent",
)

MNIST_STANDALONE_CONFIG = DefaultConfig(
    output_dir=str(OUTPUT_ROOT / "mnist" / "geotrinity"),
    neighbor_k=5,
    cmap="jet",
)

USPS_STANDALONE_CONFIG = DefaultConfig(
    output_dir=str(OUTPUT_ROOT / "usps" / "geotrinity"),
    landmarks=None,
    parametric_latent_layout=False,
    cmap="jet",
)

# Evaluation configuration for MNIST Figure 2 (full / no_structure), independent of standalone MNIST run.
MNIST_EVAL_CONFIG = DefaultConfig(
    output_dir=str(OUTPUT_ROOT / "mnist" / "geotrinity"),
    landmarks=3000,
    neighbor_k=6,
    cmap="jet",
    layout_snapshot_every=50,
)

# 2D visualization configuration for USPS multi-seed comparison (diffusion LMDS layout).
USPS_VIS_CONFIG = DefaultConfig(
    output_dir=str(OUTPUT_ROOT / "usps" / "geotrinity"),
    landmarks=None,
    neighbor_k=30,
    cmap="jet",
    vis_method="lmds",
    use_diffusion_layout=True,
    use_transformer_train=False,
    use_latent_layout=False,
)

VIS_2D_METHODS = ("tsne", "umap", "diffusion_maps", "phate", "dtne", "geotrinity")
DIFFUSION_4_METHODS = ("diffusion_maps", "phate", "dtne", "geotrinity")
LATENT_MNIST_METHODS = ("transformer_ae", "wormhole", "full")


def write_json(path: Path | str, obj) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(target)


def write_npz(path: Path | str, **arrays) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(target)


def file_digest(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_fingerprint(*arrays) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype)).encode())
        for start in range(0, len(array), 1024):
            digest.update(np.ascontiguousarray(array[start:start + 1024]).tobytes())
    return digest.hexdigest()


def flat(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(len(x), -1)


def load_mnist_split(
    data_root: Path | str = DATA_ROOT,
    *,
    train: bool,
    data_mean: torch.Tensor | None = None,
    data_std: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (data_mean is None) != (data_std is None):
        raise ValueError("data_mean and data_std must either both be provided or both be omitted.")
    dataset = datasets.MNIST(root=str(data_root), train=train, download=True)
    data = dataset.data.float()
    if data_mean is None or data_std is None:
        data_mean = data.mean()
        data_std = data.std().clamp_min(1e-8)
    return (data - data_mean) / data_std, dataset.targets, data_mean, data_std


def load_usps_split(
    data_root: Path | str = USPS_DATA_ROOT,
    *,
    train: bool,
    data_mean: torch.Tensor | None = None,
    data_std: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (data_mean is None) != (data_std is None):
        raise ValueError("data_mean and data_std must either both be provided or both be omitted.")
    dataset = datasets.USPS(root=str(data_root), train=train, download=True)
    data = torch.tensor(dataset.data, dtype=torch.float32)
    targets = torch.tensor(dataset.targets, dtype=torch.long)
    if data_mean is None or data_std is None:
        data_mean = data.mean()
        data_std = data.std().clamp_min(1e-8)
    return (data - data_mean) / data_std, targets, data_mean, data_std


def save_manifold_coordinates(path: Path | str, indices, labels, coordinates) -> None:
    np.savetxt(
        path,
        np.column_stack((indices, labels, coordinates)),
        delimiter=",",
        fmt=["%d", "%d", "%.17g", "%.17g"],
        header="train_index,digit,x,y",
        comments="",
    )


def export_rows(path: Path | str, shape: tuple[int, int], getter, batch_size: int = 1024) -> None:
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, shape[0], batch_size):
        stop = min(start + batch_size, shape[0])
        rows = np.asarray(getter(start, stop))
        if rows.shape != (stop - start, shape[1]) or not np.isfinite(rows).all():
            raise ValueError("Invalid high-dimensional representation block.")
        array[start:stop] = rows
    array.flush()


def sampled_pairs(n: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(DISTANCE_SAMPLE_SEED)
    left = rng.integers(0, n, size=count)
    right = (left + rng.integers(1, n, size=count)) % n
    return left, right


def plot_indices(n: int, count: int) -> np.ndarray:
    return np.sort(np.random.default_rng(DISTANCE_SAMPLE_SEED).choice(n, count, replace=False))


def manifold_correlations(reference, predicted, mask) -> dict:
    from scipy.stats import pearsonr, spearmanr

    a, b = np.asarray(reference)[mask], np.asarray(predicted)[mask]
    valid = len(a) >= 2 and np.ptp(a) > 0 and np.ptp(b) > 0
    return dict(
        pairs=len(a),
        spearman=float(spearmanr(a, b).statistic) if valid else None,
        pearson=float(pearsonr(a, b).statistic) if valid else None,
    )


def manifold_protocol(args) -> dict:
    return dict(
        scope="official MNIST training split only",
        noise=False,
        graph_k=list(MANIFOLD_GRAPH_K),
        graph="raw-input Euclidean, undirected kNN union, Dijkstra",
        pair_seed=DISTANCE_SAMPLE_SEED,
        pairs=args.pairs,
        plot_samples=args.plot_samples,
        local_k=10,
        landmarks=args.landmarks,
        dm_neighbors=30,
        dm_components=args.dm_components,
        dm_check_components=args.dm_check_components,
        dm_time=args.dm_time,
        dm_alpha=0.5,
        mds_max_iter=args.mds_max_iter,
    )


def pairs(labels, count: int = MNIST_PAIR_COUNT, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = []
    for same in (True, False):
        candidates = [
            i for i in range(len(labels))
            if np.sum(labels == labels[i]) >= 2 and len(np.unique(labels)) >= 2
        ]
        if not candidates:
            raise ValueError("Pair selection needs at least two classes and two samples per eligible class.")
        for _ in range(count):
            a = int(rng.choice(candidates))
            eligible = np.flatnonzero((labels == labels[a]) if same else (labels != labels[a]))
            eligible = eligible[eligible != a]
            result.append((a, int(rng.choice(eligible))))
    return np.asarray(result)


def paths_for(args) -> tuple[Path, Path, Path]:
    base = Path(args.output).resolve() / "mnist"
    return base, base / "shared" / str(args.seed), base / args.method / str(args.seed)


def load_shared(shared: Path) -> dict[str, np.ndarray]:
    with np.load(shared / "data.npz") as data:
        return {k: data[k] for k in data.files}


def config_record(cfg: DefaultConfig, normalization: dict, train_samples: int, test_samples: int) -> dict:
    """Use the same run metadata schema as the standalone MNIST entry point."""
    return {
        **asdict(cfg),
        "preprocessing_version": 1,
        "normalization": "global zscore using training statistics",
        "pixel_scale": "0-255 before normalization",
        "data_mean": normalization["mean"],
        "data_std": normalization["std"],
        "train_samples": train_samples,
        "test_samples": test_samples,
    }


@torch.no_grad()
def save_test_diffusion(shared: Path, trainer: Trinity, test_data) -> None:
    """Extend the fixed training diffusion probabilities; never fit on test inputs."""
    probs = trainer.query_diffusion_probabilities(test_data, output_device="cpu").numpy()
    np.save(shared / "test_diffusion_probabilities.npy", probs)


def prepare_geometry(shared: Path, cfg: DefaultConfig, data: dict) -> Trinity:
    """Keep reusable geometry in memory; persist probabilities and visualization results."""
    trainer = Trinity(
        torch.as_tensor(data["train"]),
        torch.as_tensor(data["train_labels"]),
        test_data=torch.as_tensor(data["test"]),
        test_labels=torch.as_tensor(data["test_labels"]),
        config=cfg,
    )
    trainer.prepare_diffusion_space(config=cfg)
    np.save(
        shared / "diffusion_probabilities.npy",
        trainer._training_diffusion_probabilities().detach().cpu().numpy(),
    )
    layout_path = shared / "diffusion_layouts.npz"
    if not layout_path.exists():
        print("[INFO] Fitting shared diffusion layouts before Transformer training.", flush=True)
        result = trainer.fit_diffusion_layout(config=cfg)
        methods = result if isinstance(result, dict) else {cfg.vis_method: result}
        layouts = {
            f"diffusion_{method}": values.detach().cpu().numpy()
            for method, values in methods.items()
        }
        layouts["diffusion"] = next(iter(layouts.values()))
        np.savez_compressed(layout_path, **layouts)
    else:
        print(f"[INFO] Reusing shared diffusion layouts: {layout_path}", flush=True)
    return trainer


def prepare_mnist_shared(args) -> Trinity:
    """Export shared MNIST Figure 2 splits, pixel evaluator, and diffusion geometry."""
    _, shared, _ = paths_for(args)
    data_root = getattr(args, "data_root", DATA_ROOT)
    limit = getattr(args, "limit", 0)
    if (shared / "complete.json").exists():
        saved = json.loads((shared / "complete.json").read_text(encoding="utf-8"))
        expected = asdict(MNIST_EVAL_CONFIG.replace(output_dir=str(shared), seed=args.seed))
        if not limit and saved.get("config") != json.loads(json.dumps(expected)):
            raise RuntimeError(
                f"Prepared configuration in {shared} differs from the evaluation configuration; "
                "choose a new --output so the existing experiment is preserved."
            )
        expected_protocol = {
            "pair_seed": args.seed,
            "pairs_per_type": MNIST_PAIR_COUNT,
            "steps": MNIST_INTERPOLATION_STEPS,
        }
        if any(saved.get(key) != value for key, value in expected_protocol.items()):
            raise RuntimeError(
                f"Prepared evaluation protocol in {shared} differs from the evaluation configuration; "
                "choose a new --output so the existing experiment is preserved."
            )
        print(f"[INFO] Reusing {shared}")
        cfg = MNIST_EVAL_CONFIG.replace(output_dir=str(shared), seed=args.seed)
        return prepare_geometry(shared, cfg, load_shared(shared))
    if shared.exists() and any(shared.iterdir()):
        raise RuntimeError(f"Incomplete preparation in {shared}; use a new --output to preserve it.")
    shared.mkdir(parents=True, exist_ok=True)
    x, y, mean, std = load_mnist_split(data_root, train=True)
    xt, yt, _, _ = load_mnist_split(data_root, train=False, data_mean=mean, data_std=std)
    raw, raw_test = (x * std + mean) / 255.0, (xt * std + mean) / 255.0
    normalization = {"mean": float(mean), "std": float(std)}
    evaluator, _ = load_pixel_evaluator(
        MNIST_PIXEL_EVALUATOR_PATH,
        raw,
        y.numpy(),
        n_components=MNIST_INTERPOLATION_PCA_COMPONENTS,
        classifier_space="raw",
        random_state=MNIST_PIXEL_EVALUATOR_SEED,
        allow_create=True,
    )
    if limit:
        x, y, raw = x[:limit], y[:limit], raw[:limit]
        xt, yt, raw_test = xt[:limit], yt[:limit], raw_test[:limit]
    np.savez_compressed(
        shared / "data.npz",
        train=x.numpy(),
        test=xt.numpy(),
        train_labels=y.numpy(),
        test_labels=yt.numpy(),
        raw_train=raw.numpy(),
        raw_test=raw_test.numpy(),
        pairs=pairs(yt.numpy(), seed=args.seed),
    )
    cfg = MNIST_EVAL_CONFIG.replace(output_dir=str(shared), seed=args.seed)
    if limit:
        cfg_lm = cfg.landmarks if isinstance(cfg.landmarks, int) else (cfg.landmarks[1] if cfg.landmarks else None)
        cfg = cfg.replace(
            landmarks=(min(cfg_lm, max(2, len(x) // 4)) if cfg_lm is not None else None),
            neighbor_k=min(cfg.neighbor_k, max(1, len(x) // 4 - 1)),
        )
    trainer = prepare_geometry(
        shared,
        cfg,
        {"train": x, "train_labels": y, "test": xt, "test_labels": yt},
    )
    reference = evaluator["pca"].transform(flat(raw))
    copyfile(MNIST_PIXEL_EVALUATOR_PATH, shared / "evaluator.joblib")
    np.save(shared / "reference_features.npy", reference)
    manifest = {
        "train": len(x),
        "test": len(xt),
        "normalization": normalization,
        "pair_seed": args.seed,
        "pairs_per_type": MNIST_PAIR_COUNT,
        "steps": MNIST_INTERPOLATION_STEPS,
        "smoke_subset": limit,
        "config": asdict(cfg),
        "feature_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
        "independent_evaluator": MNIST_EVALUATOR_DESCRIPTION,
    }
    write_json(shared / "complete.json", manifest)
    print(f"[INFO] Preparation complete: {shared}", flush=True)
    return trainer


def prepare_manifold_dataset(args):
    """Export 60k MNIST training split to results/general_data/mnist/manifold_shared/."""
    mnist_root = Path(args.output) / "mnist"
    shared = mnist_root / "manifold_shared"
    shared.mkdir(parents=True, exist_ok=True)
    manifest_path = shared / "config.json"
    protocol = manifold_protocol(args)
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved["preprocessing"]["data_root"] != str(Path(args.data_root).resolve()):
            raise ValueError("Cached data root differs; use a different --output.")
        if saved["protocol"] != protocol:
            raise ValueError("Cached manifold experiment protocol differs; match settings or use another --output.")
        current = json.loads(json.dumps(asdict(MNIST_STANDALONE_CONFIG)))
        if saved.get("geotrinity_config") != current:
            saved["geotrinity_config"] = current
            write_json(manifest_path, saved)
    else:
        if any((shared / name).exists() for name in ("train.npy", "labels.npy")):
            raise RuntimeError(f"Incomplete manifold dataset export in {shared}.")
        train, labels, mean, std = load_mnist_split(args.data_root, train=True)
        x = train.numpy().reshape(len(train), -1)
        y = labels.numpy()
        if x.shape != (60000, 784) or y.shape != (60000,):
            raise ValueError("The complete official 60,000-image MNIST training split is required.")
        np.save(shared / "train.npy", x)
        np.save(shared / "labels.npy", y)
        saved = dict(
            protocol=protocol,
            data_sha256=array_fingerprint(x, y),
            preprocessing=dict(
                data_root=str(Path(args.data_root).resolve()),
                mean=float(mean),
                std=float(std),
                normalization="global training z-score; flattened 28x28 pixels",
            ),
            geotrinity_config=asdict(MNIST_STANDALONE_CONFIG),
            source_sha256=file_digest(__file__),
        )
        write_json(manifest_path, saved)
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    x = np.load(shared / "train.npy", mmap_mode="r")
    y = np.load(shared / "labels.npy", mmap_mode="r")
    if x.shape != (60000, 784) or y.shape != (60000,) or array_fingerprint(x, y) != saved["data_sha256"]:
        raise ValueError("Cached manifold training data, labels, or row order changed.")
    return x, y, saved, mnist_root, shared

# =============================================================================
# Preparation and Evaluation Tasks
# =============================================================================

from geotrinity import Trinity
from geotrinity.report.evaluation import (
    add_train_calibrated_geodesic_error,
    diffusion_pair_distances,
    evaluate_autoencoder_neighbourhoods,
    evaluate_decoded_interpolation,
    evaluate_distance_pairs,
    evaluate_image_reconstruction_metrics,
    evaluate_latent_classification,
    evaluate_latent_distance_structure,
    evaluate_reconstruction_metrics,
    evaluate_saved_downstream,
    evaluate_target_distances,
    evaluate_test_neighbourhood,
    feature_frechet_distance,
    load_pixel_evaluator,
    prepare_demap_reference,
    save_mlp_backend_results,
)
from geotrinity.report.plotting import save_interpolation_plot
from geotrinity.utils import seed_everything


@lru_cache(maxsize=1)
def _mnist_feature_classifier_type():
    """Load the fixed Torch evaluator only when CNN evaluation is requested."""

    class _MNISTFeatureClassifier(torch.nn.Module):
        """Small fixed evaluator; independent of GeoTrinity and trained only on real train images."""

        def __init__(self):
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(1, 16, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(16, 32, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Flatten(),
                torch.nn.Linear(32 * 7 * 7, 64),
                torch.nn.ReLU(),
            )
            self.classifier = torch.nn.Linear(64, 10)

        def forward(self, x):
            return self.classifier(self.features(x))

    return _MNISTFeatureClassifier


def evaluate_mnist_feature_frechet(
    train_images,
    train_labels,
    test_images,
    reconstruction,
    test_labels,
    cache_dir: Path | str,
    device: str = "cpu",
) -> dict:
    """Use one cached train-only CNN per training dataset. No test-based model selection."""
    x = torch.as_tensor(np.asarray(train_images), dtype=torch.float32).reshape(-1, 1, 28, 28).cpu()
    y = torch.as_tensor(np.asarray(train_labels), dtype=torch.long).reshape(-1).cpu()
    if len(x) != len(y):
        raise ValueError("Training images and labels must align.")
    fp = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"mnist_cnn_v1_{fp}.pt"
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(123)
        model = _mnist_feature_classifier_type()().to(dev)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["training_sha256"] != fp:
                raise ValueError("MNIST evaluator training fingerprint mismatch.")
            model.load_state_dict(saved["state_dict"])
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            generator = torch.Generator().manual_seed(123)
            model.train()
            for epoch in range(5):
                order = torch.randperm(len(x), generator=generator)
                for indices in order.split(256):
                    logits = model(x[indices].to(dev).clamp(0, 1))
                    loss = torch.nn.functional.cross_entropy(logits, y[indices].to(dev))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                print(f"[INFO] MNIST feature evaluator epoch {epoch + 1}/5", flush=True)
            saved = {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "training_sha256": fp,
                "epochs": 5,
                "seed": 123,
            }
            temporary = path.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(path)
        model.eval()

        def extract(images):
            tensor = torch.as_tensor(np.asarray(images), dtype=torch.float32).reshape(-1, 1, 28, 28)
            features, predictions = [], []
            with torch.no_grad():
                for batch in tensor.split(512):
                    f = model.features(batch.to(dev).clamp(0, 1))
                    features.append(f.cpu().numpy())
                    predictions.append(model.classifier(f).argmax(1).cpu().numpy())
            return np.concatenate(features), np.concatenate(predictions)

        real, predictions = extract(test_images)
        generated, _ = extract(reconstruction)
    if len(real) != len(generated) or len(real) != len(test_labels):
        raise ValueError("Test images, reconstructions and labels must align.")
    model_hash = hashlib.sha256()
    for value in saved["state_dict"].values():
        model_hash.update(value.numpy().tobytes())
    return {
        "distance": feature_frechet_distance(real, generated),
        "evaluator_test_accuracy": float(np.mean(predictions == np.asarray(test_labels).ravel())),
        "feature_dim": real.shape[1],
        "test_samples": len(real),
        "checkpoint": str(path),
        "checkpoint_weights_sha256": model_hash.hexdigest(),
        "training_sha256": fp,
        "epochs": 5,
        "seed": 123,
        "scope": "Real official test vs reconstructed test; frozen train-only CNN; pixels clipped to [0,1]; not Inception FID.",
        "pixel_preprocessing": "Original and reconstructed CNN inputs clipped to [0,1]",
    }


def evaluate_trinity_run(args) -> dict:
    """Load one saved GeoTrinity experiment, compute reusable metrics, and persist its report."""
    from scipy.stats import pearsonr

    _, shared, out = paths_for(args)
    data = load_shared(shared)
    with np.load(out / "generated.npz") as saved:
        generated = {key: saved[key] for key in saved.files}
    evaluator, evaluator_provenance = load_pixel_evaluator(
        MNIST_PIXEL_EVALUATOR_PATH,
        data["raw_train"],
        data["train_labels"],
        n_components=MNIST_INTERPOLATION_PCA_COMPONENTS,
        classifier_space="raw",
        random_state=MNIST_PIXEL_EVALUATOR_SEED,
        allow_create=True,
    )
    metrics = evaluate_reconstruction_metrics(
        data["raw_test"],
        generated["reconstruction"],
        data["test_labels"],
        evaluator,
        train_mean=flat(data["raw_train"]).mean(0),
    )
    metrics["evaluator_provenance"] = evaluator_provenance
    metrics.update(evaluate_image_reconstruction_metrics(data["raw_test"], generated["reconstruction"]))
    print("[INFO] Evaluating encoder/decoder KNN overlap and MNIST feature Frechet.", flush=True)
    neighbourhoods, overlap_rows = evaluate_autoencoder_neighbourhoods(
        data["raw_train"],
        data["raw_test"],
        generated["train_latent"],
        generated["test_latent"],
        generated["train_reconstruction"],
        generated["reconstruction"],
        k=30,
    )
    metrics.update(neighbourhoods)
    np.savez_compressed(out / "knn_overlap.npz", **overlap_rows)
    eval_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    metrics["mnist_feature_frechet"] = evaluate_mnist_feature_frechet(
        data["raw_train"],
        data["train_labels"],
        data["raw_test"],
        generated["reconstruction"],
        data["test_labels"],
        Path(args.data_root) / "evaluation",
        device=eval_device,
    )
    write_json(out / "metrics_partial.json", {"completed_stage": "reconstruction", "metrics": metrics})
    classification, classifier_arrays = evaluate_latent_classification(
        generated["train_latent"],
        data["train_labels"],
        generated["test_latent"],
        data["test_labels"],
        random_state=args.seed,
        mlp_seeds=(args.seed,),
        full_train=True,
        linear_C=1.0,
        max_epochs=500,
        mlp_backend=args.mlp_backend,
        mlp_device=args.mlp_device,
        mlp_batch_size=args.mlp_batch_size,
    )
    save_mlp_backend_results(out, classification, classifier_arrays)
    metrics["latent_classification"] = classification
    metrics["frozen_mlp"] = dict(
        classification["raw"]["mlp"][str(args.seed)],
        protocol="latent_classification.protocol",
    )
    mlp_predictions = classifier_arrays[f"raw_mlp_{args.seed}"]
    np.savez_compressed(out / "latent_classification.npz", **classifier_arrays)
    np.savez_compressed(
        out / "frozen_mlp_predictions.npz",
        predictions=mlp_predictions,
        test_labels=data["test_labels"],
    )
    write_json(
        out / "metrics_partial.json",
        {"completed_stage": "reconstruction_and_mlp", "metrics": metrics},
    )

    endpoint_pairs = data["pairs"]
    saved_steps = generated["paths"].shape[1]
    reference = evaluator["pca"].transform(flat(data["raw_train"]))
    summary, observations, _ = evaluate_decoded_interpolation(
        generated["paths"],
        data["raw_test"][endpoint_pairs],
        data["test_labels"][endpoint_pairs],
        reference,
        evaluator,
    )
    metrics["interpolation"] = summary
    shared_manifest = json.loads((shared / "complete.json").read_text(encoding="utf-8"))
    metrics["interpolation_protocol"] = {
        "pairs_per_type": shared_manifest["pairs_per_type"],
        "pair_seed": shared_manifest["pair_seed"],
        "steps": saved_steps,
        "scope": "Official test endpoint pairs; train-only evaluator.",
    }
    same = data["test_labels"][endpoint_pairs[:, 0]] == data["test_labels"][endpoint_pairs[:, 1]]
    for name, mask in (("same", same), ("different", ~same)):
        metrics[f"interpolation_{name}"] = {
            key: float(np.nanmean(values[mask])) if np.isfinite(values[mask]).any() else None
            for key, values in observations.items()
        }
    np.savez_compressed(out / "path_metrics.npz", **observations, pairs=endpoint_pairs)
    write_json(out / "metrics_partial.json", {"completed_stage": "interpolation", "metrics": metrics})

    diffusion = None if args.method == "wormhole" else np.load(shared / "diffusion_probabilities.npy", mmap_mode="r")
    test_diffusion = None
    if diffusion is not None:
        target_path = shared / "test_diffusion_probabilities.npy"
        if not target_path.exists():
            trainer = Trinity(
                torch.as_tensor(data["train"]),
                torch.as_tensor(data["train_labels"]),
                config=MNIST_EVAL_CONFIG.replace(seed=args.seed, output_dir=str(out)),
            )
            trainer.load(str(out / "geotrinity.pt"))
            if not np.allclose(trainer._training_diffusion_probabilities().cpu().numpy(), diffusion):
                raise ValueError("Checkpoint diffusion probabilities differ from the shared artifact.")
            save_test_diffusion(shared, trainer, data["test"])
            del trainer
        test_diffusion = np.load(target_path, mmap_mode="r")
    metrics["test_neighbourhood"] = {}
    representations = {
        "input": (data["train"], data["test"]),
        "latent": (generated["train_latent"], generated["test_latent"]),
    }
    if diffusion is not None:
        representations["diffusion"] = tuple(
            np.sqrt(rows / rows.sum(axis=1, keepdims=True))
            for rows in (diffusion, test_diffusion)
        )
    for name, (train_features, test_features) in representations.items():
        print(
            f"[INFO] Official MNIST test 30NN: {name}, references={len(train_features)}, queries={len(test_features)}",
            flush=True,
        )
        score, observations = evaluate_test_neighbourhood(
            train_features,
            data["train_labels"],
            test_features,
            data["test_labels"],
            n_neighbors=30,
        )
        metrics["test_neighbourhood"][name] = score
        np.savez_compressed(out / f"{name}_test_neighbourhood.npz", test_labels=data["test_labels"], **observations)
    write_json(out / "metrics_partial.json", {"completed_stage": "test_neighbourhood", "metrics": metrics})
    metrics.update(
        evaluate_latent_distance_structure(
            data["train"],
            data["test"],
            generated["train_latent"],
            generated["test_latent"],
            random_state=DISTANCE_SAMPLE_SEED,
        )
    )
    if args.method in ("full", "no_structure", "wormhole"):
        print("[INFO] Evaluating latent distance against test kNN geodesics.", flush=True)
        geodesic_reference = prepare_demap_reference(
            data["test"],
            n_neighbors=GEODESIC_NEIGHBORS,
            n_pairs=GEODESIC_DISTANCE_PAIRS,
            random_state=DISTANCE_SAMPLE_SEED,
        )
        finite = geodesic_reference.finite_mask
        sources = geodesic_reference.pair_sources
        targets = geodesic_reference.pair_targets
        test_latent = flat(generated["test_latent"])
        latent_distances = np.linalg.norm(test_latent[sources] - test_latent[targets], axis=1)
        geodesic_distances = geodesic_reference.geodesic_distances
        valid_geodesic = geodesic_distances[finite]
        valid_latent = latent_distances[finite]
        geodesic_score = evaluate_distance_pairs(valid_geodesic, valid_latent)
        geodesic_score.update(
            {
                "pearson": (
                    float(pearsonr(valid_geodesic, valid_latent).statistic)
                    if np.ptp(valid_geodesic) and np.ptp(valid_latent)
                    else None
                ),
                "raw_mse": float(np.mean((valid_geodesic - valid_latent) ** 2)),
                "n_neighbors": geodesic_reference.n_neighbors,
                "sampled_pairs": geodesic_reference.n_pairs,
                "connected_pairs": int(finite.sum()),
                "random_state": DISTANCE_SAMPLE_SEED,
                "scope": "Official test samples; shortest paths on the raw-input kNN graph.",
            }
        )
        add_train_calibrated_geodesic_error(
            geodesic_score,
            data["train"],
            generated["train_latent"],
            valid_geodesic,
            valid_latent,
            shared / "training_geodesic_scale_reference.npz",
            n_neighbors=GEODESIC_NEIGHBORS,
            n_pairs=GEODESIC_DISTANCE_PAIRS,
            random_state=DISTANCE_SAMPLE_SEED,
        )
        geodesic_score["unreachable_fraction"] = float(1 - finite.mean())
        metrics["geodesic_test_distance"] = geodesic_score
        write_json(out / f"graph_metrics_k{GEODESIC_NEIGHBORS}.json", geodesic_score)
        np.savez_compressed(
            out / "geodesic_test_distance.npz",
            pair_sources=sources,
            pair_targets=targets,
            geodesic_distances=geodesic_distances,
            latent_distances=latent_distances,
            finite_mask=finite,
        )
        if test_diffusion is not None:
            diffusion_features = flat(test_diffusion)
            diffusion_distances = diffusion_pair_distances(diffusion_features, sources, targets)
            valid_diffusion = diffusion_distances[finite]
            diffusion_score = {
                **geodesic_score,
                **evaluate_distance_pairs(valid_geodesic, valid_diffusion),
                "pearson": (
                    float(pearsonr(valid_geodesic, valid_diffusion).statistic)
                    if np.ptp(valid_geodesic) and np.ptp(valid_diffusion)
                    else None
                ),
                "raw_mse": float(np.mean((valid_geodesic - valid_diffusion) ** 2)),
                "scope": (
                    "Training-fitted diffusion extension on official test samples "
                    "versus the same input-graph geodesic pairs used for latent scoring."
                ),
            }
            add_train_calibrated_geodesic_error(
                diffusion_score,
                data["train"],
                diffusion,
                valid_geodesic,
                valid_diffusion,
                shared / "training_geodesic_scale_reference.npz",
                n_neighbors=GEODESIC_NEIGHBORS,
                n_pairs=GEODESIC_DISTANCE_PAIRS,
                random_state=DISTANCE_SAMPLE_SEED,
                reference_is_probabilities=True,
            )
            metrics["diffusion_geodesic_test_distance"] = diffusion_score
            np.savez_compressed(
                out / "diffusion_geodesic_test_distance.npz",
                pair_sources=sources,
                pair_targets=targets,
                geodesic_distances=geodesic_distances,
                diffusion_distances=diffusion_distances,
                finite_mask=finite,
            )
    if diffusion is not None:
        metrics["diffusion_train_distance"] = evaluate_target_distances(
            generated["train_latent"],
            diffusion,
            n_pairs=100_000,
            random_state=DISTANCE_SAMPLE_SEED,
            reference_is_probabilities=True,
        )
        target_path = shared / "test_diffusion_probabilities.npy"
        metrics["diffusion_test_distance"] = (
            evaluate_target_distances(
                generated["test_latent"],
                np.load(target_path),
                n_pairs=10000,
                random_state=DISTANCE_SAMPLE_SEED,
                reference_is_probabilities=True,
                training_scale=metrics["diffusion_train_distance"]["scale"],
            )
            if target_path.exists()
            else {
                "status": "not_evaluated",
                "reason": "Training-fitted diffusion extension for test samples is not saved.",
            }
        )
    if "geodesic_test_distance" in metrics:
        metrics["primary_distance_comparison"] = {
            "target": "test_knn_geodesic_shortest_path",
            "metrics": metrics["geodesic_test_distance"],
        }
    runtime = out / "runtime.json"
    metrics["efficiency"] = json.loads(runtime.read_text(encoding="utf-8")) if runtime.exists() else {"status": "not_recorded"}
    metrics["evaluation_scope"] = {
        "reconstruction": "Official test samples; image fidelity, not latent geometry.",
        "test_neighbourhood": "Official training references and official test queries; no internal training split.",
        "diffusion_test_distance": "Official test features extended from the fixed training diffusion probabilities.",
        "input_test_train_distance": "Test-to-train input Euclidean distances, not diffusion distances.",
        "diffusion_train_distance": "Training target geometry; raw MSE is scale-sensitive.",
        "geodesic_test_distance": "Latent Euclidean distance versus shortest paths on the official-test input kNN graph.",
        "primary_distance_comparison": "Test kNN geodesic shortest-path target for GeoTrinity.",
        "frozen_mlp": "MLP fitted on frozen training embeddings and evaluated on official test labels.",
        "interpolation": "Fixed test endpoint pairs; PCA nearest-neighbor distance is a proxy, not true manifold distance.",
        "efficiency": "See the runtime scope saved for each method.",
    }
    write_json(out / "metrics.json", metrics)
    write_json(out / "metrics_partial.json", {"completed_stage": "complete", "metrics": metrics})
    base = out.parent.parent
    comparison = {}
    comparison_methods = ("full", "no_structure", "wormhole")
    for method in comparison_methods:
        path = base / method / str(args.seed) / "metrics.json"
        if path.exists():
            comparison[method] = json.loads(path.read_text(encoding="utf-8"))
    write_json(
        base / "comparison" / f"{args.seed}.json",
        {
            "seed": args.seed,
            "methods": comparison,
            "geotrinity_complete": all(method in comparison for method in ("full", "no_structure")),
            "complete": all(method in comparison for method in comparison_methods),
            "note": "Raw reported metrics; runtime scopes may differ; missing metrics are not imputed.",
        },
    )
    print(json.dumps(metrics, indent=2))
    return metrics


def evaluate_train_geodesic_sweep(output: Path | str, seeds) -> list[dict]:
    """Compare saved diffusion/latent distances on identical pairs and a common reachable mask across k."""
    from scipy.stats import pearsonr, spearmanr

    neighbors = (10, 20, 30, 50, 100)
    base = Path(output) / "mnist"
    directory = base / "comparison" / "train_geodesic"
    directory.mkdir(parents=True, exist_ok=True)
    records, references = [], {}
    expected_fingerprint = None
    common = None
    for seed in seeds:
        shared = base / "shared" / str(seed)
        with np.load(shared / "data.npz") as saved:
            train, labels = flat(saved["train"]), saved["train_labels"]
        digest = hashlib.sha256()
        for array in (train, labels):
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
        fingerprint = digest.hexdigest()
        if expected_fingerprint is not None and fingerprint != expected_fingerprint:
            raise ValueError("Training data/order differs between seeds.")
        expected_fingerprint = fingerprint
        if not references:
            for k in neighbors:
                protocol = {
                    "data_sha256": fingerprint,
                    "n_neighbors": k,
                    "n_pairs": GEODESIC_DISTANCE_PAIRS,
                    "random_state": DISTANCE_SAMPLE_SEED,
                    "scope": "train",
                    "graph": "raw-input Euclidean, undirected kNN union, Dijkstra",
                }
                path = directory / ("reference.npz" if k == 30 else f"reference_k{k}.npz")
                if path.exists():
                    with np.load(path) as saved:
                        if json.loads(str(saved["protocol"].item())) != protocol:
                            raise ValueError(f"Cached reference protocol mismatch: {path}")
                        ref = SimpleNamespace(
                            **{
                                key: saved[key]
                                for key in ("pair_sources", "pair_targets", "geodesic_distances", "finite_mask")
                            }
                        )
                else:
                    print(f"[INFO] Building training {k}NN Dijkstra reference.", flush=True)
                    ref = prepare_demap_reference(
                        train,
                        n_neighbors=k,
                        n_pairs=GEODESIC_DISTANCE_PAIRS,
                        random_state=DISTANCE_SAMPLE_SEED,
                    )
                    np.savez_compressed(
                        path,
                        protocol=json.dumps(protocol),
                        pair_sources=ref.pair_sources,
                        pair_targets=ref.pair_targets,
                        geodesic_distances=ref.geodesic_distances,
                        finite_mask=ref.finite_mask,
                    )
                if references:
                    first = next(iter(references.values()))
                    if not (
                        np.array_equal(first.pair_sources, ref.pair_sources)
                        and np.array_equal(first.pair_targets, ref.pair_targets)
                    ):
                        raise ValueError("Sampled pairs differ across k.")
                references[k] = ref
            common = np.logical_and.reduce([r.finite_mask for r in references.values()])
            if common.sum() < 2:
                raise ValueError("Fewer than two pairs reachable for every k.")
            np.save(directory / "common_finite_mask.npy", common)
        first = next(iter(references.values()))
        diffusion = np.load(shared / "diffusion_probabilities.npy", mmap_mode="r")
        for method in ("full", "no_structure"):
            out = base / method / str(seed)
            with np.load(out / "generated.npz") as saved:
                latent = saved["train_latent"]
            scores_by_k = {str(k): {} for k in neighbors}
            for name, values in (("diffusion", diffusion), ("latent", latent)):
                if len(values) != len(train):
                    raise ValueError(f"{method}/{seed}/{name}: training row count mismatch.")
                features = flat(values)
                distances = (
                    diffusion_pair_distances(features, first.pair_sources, first.pair_targets)
                    if name == "diffusion"
                    else np.linalg.norm(features[first.pair_sources] - features[first.pair_targets], axis=1)
                )
                if not np.isfinite(distances).all():
                    raise ValueError(f"{method}/{seed}/{name}: non-finite distances.")
                pred = distances[common]
                for k, ref in references.items():
                    target = ref.geodesic_distances[common]
                    valid = np.ptp(target) > 0 and np.ptp(pred) > 0
                    scores = {
                        "spearman": float(spearmanr(target, pred).statistic) if valid else None,
                        "pearson": float(pearsonr(target, pred).statistic) if valid else None,
                    }
                    scores_by_k[str(k)][name] = scores
                    records.append(
                        {"seed": seed, "method": method, "representation": name, "k": k, **scores}
                    )
            metrics_path = out / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            metrics["geodesic_train_sweep"] = scores_by_k
            write_json(metrics_path, metrics)
            write_json(out / "geodesic_train_sweep.json", scores_by_k)
            print(f"[INFO] Completed train geodesic sweep: {method}, seed={seed}", flush=True)
    summary = []
    for method in ("full", "no_structure"):
        for representation in ("diffusion", "latent"):
            for k in neighbors:
                row = {"method": method, "representation": representation, "k": k}
                for metric in ("spearman", "pearson"):
                    values = [
                        r[metric]
                        for r in records
                        if r["method"] == method
                        and r["representation"] == representation
                        and r["k"] == k
                        and r[metric] is not None
                    ]
                    row[f"{metric}_mean"] = float(np.mean(values)) if values else None
                    row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                    row[f"{metric}_valid_runs"] = len(values)
                summary.append(row)
    write_json(
        directory / "sweep_summary.json",
        {
            "scope": "train",
            "data_sha256": expected_fingerprint,
            "common_pairs": int(common.sum()),
            "sampled_pairs": GEODESIC_DISTANCE_PAIRS,
            "pair_seed": DISTANCE_SAMPLE_SEED,
            "reachable_pairs": {str(k): int(r.finite_mask.sum()) for k, r in references.items()},
            "note": "All scores use the common reachable pairs across k. Both methods share the same saved diffusion probabilities.",
            "runs": records,
            "summary": summary,
        },
    )
    with (directory / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def classical_mds_init(distances: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Pure NumPy/SciPy classical MDS initialization (no external dtne dependency)."""
    from scipy.linalg import eigh

    d2 = np.asarray(distances, dtype=np.float64) ** 2
    row_mean = d2.mean(axis=1, keepdims=True)
    col_mean = d2.mean(axis=0, keepdims=True)
    gram = -0.5 * (d2 - row_mean - col_mean + d2.mean())
    gram = 0.5 * (gram + gram.T)
    n = gram.shape[0]
    eigvals, eigvecs = eigh(gram, subset_by_index=(max(0, n - n_components), n - 1))
    order = np.argsort(eigvals)[::-1][:n_components]
    pos = np.maximum(eigvals[order], 0.0)
    return eigvecs[:, order] * np.sqrt(pos)[None, :]


def _knn_rows(x, k: int):
    from sklearn.neighbors import NearestNeighbors

    distances, indices = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(x).kneighbors(x)
    result_i = np.empty((len(x), k), dtype=np.int64)
    result_d = np.empty((len(x), k), dtype=np.float64)
    for row in range(len(x)):
        other = indices[row] != row
        result_i[row] = indices[row, other][:k]
        result_d[row] = distances[row, other][:k]
    return result_d, result_i


def _cached_manifold_knn(shared: Path, x, data_sha256: str):
    directory = shared / "reference"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "neighbors_30.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["data_sha256"].item()) != data_sha256:
                raise ValueError("Cached neighbor data fingerprint differs.")
            return saved["distances"], saved["indices"]
    distances, indices = _knn_rows(x, 30)
    write_npz(path, data_sha256=data_sha256, distances=distances, indices=indices)
    return distances, indices


def _union_graph(distances, indices):
    from scipy import sparse

    n, k = indices.shape
    rows = np.repeat(np.arange(n), k)
    cols = indices.ravel()
    rr, cc = np.concatenate((rows, cols)), np.concatenate((cols, rows))
    values = np.tile(distances.ravel(), 2)
    keys, first = np.unique(rr * n + cc, return_index=True)
    return sparse.csr_matrix((values[first], (keys // n, keys % n)), shape=(n, n))


def _dijkstra_pairs(graph, left, right, batch_size: int = 32):
    from scipy.sparse.csgraph import dijkstra

    sources, inverse = np.unique(left, return_inverse=True)
    result = np.empty(len(left), dtype=np.float64)
    for start in range(0, len(sources), batch_size):
        stop = min(start + batch_size, len(sources))
        selected = (inverse >= start) & (inverse < stop)
        block = dijkstra(graph, directed=False, indices=sources[start:stop])
        result[selected] = block[inverse[selected] - start, right[selected]]
    return result


def _load_manifold_reference(path: Path, protocol: dict, left, right):
    with np.load(path) as saved:
        if json.loads(str(saved["protocol"].item())) != protocol:
            raise ValueError(f"Reference protocol differs: {path}")
        if not (np.array_equal(saved["pair_sources"], left) and np.array_equal(saved["pair_targets"], right)):
            raise ValueError(f"Reference sample pairs differ: {path}")
        return saved["geodesic_distances"].copy()


def _prepare_manifold_references(args, x, manifest: dict, mnist_root: Path, shared: Path):
    directory = shared / "reference"
    directory.mkdir(parents=True, exist_ok=True)
    left, right = sampled_pairs(len(x), args.pairs)
    subset = plot_indices(len(x), args.plot_samples)
    pl, pr = sampled_pairs(len(subset), args.pairs)
    result, plot_result, neighbor_rows = {}, {}, None
    ext_ref_dir = Path(args.reference_dir) if args.reference_dir else (mnist_root / "comparison" / "train_geodesic")
    for k in MANIFOLD_GRAPH_K:
        name = "reference.npz" if k == 30 else f"reference_k{k}.npz"
        path = directory / name
        external = ext_ref_dir / name
        protocol = dict(
            data_sha256=manifest["data_sha256"],
            n_neighbors=k,
            n_pairs=args.pairs,
            random_state=DISTANCE_SAMPLE_SEED,
            scope="train",
            graph=manifest["protocol"]["graph"],
        )
        plot_path = directory / f"plot_reference_k{k}.npz"
        plot_protocol = dict(
            protocol,
            scope="fixed plot subset on full training graph",
            subset_sha256=array_fingerprint(subset),
        )
        source = path if path.exists() else external
        distances = _load_manifold_reference(source, protocol, left, right) if source.exists() else None
        plot_distances = (
            _load_manifold_reference(plot_path, plot_protocol, subset[pl], subset[pr])
            if plot_path.exists()
            else None
        )
        if distances is None or plot_distances is None:
            if neighbor_rows is None:
                print("[INFO] Querying 30 non-self neighbors on all training images.", flush=True)
                neighbor_rows = _cached_manifold_knn(shared, x, manifest["data_sha256"])
            ds, ix = neighbor_rows
            graph = _union_graph(ds[:, :k], ix[:, :k])
            need_global, need_plot = distances is None, plot_distances is None
            sources = np.concatenate(([left] if need_global else []) + ([subset[pl]] if need_plot else []))
            targets = np.concatenate(([right] if need_global else []) + ([subset[pr]] if need_plot else []))
            print(f"[INFO] Computing {k}NN Dijkstra distances for {len(sources)} pairs.", flush=True)
            computed = _dijkstra_pairs(graph, sources, targets)
            if need_global:
                distances = computed[: len(left)]
            if need_plot:
                plot_distances = computed[len(left) :] if need_global else computed
        if not path.exists():
            write_npz(
                path,
                protocol=json.dumps(protocol),
                pair_sources=left,
                pair_targets=right,
                geodesic_distances=distances,
                finite_mask=np.isfinite(distances),
            )
        if not plot_path.exists():
            write_npz(
                plot_path,
                protocol=json.dumps(plot_protocol),
                pair_sources=subset[pl],
                pair_targets=subset[pr],
                geodesic_distances=plot_distances,
                finite_mask=np.isfinite(plot_distances),
            )
        result[k], plot_result[k] = distances, plot_distances
    common = np.logical_and.reduce([np.isfinite(v) for v in result.values()])
    plot_common = np.logical_and.reduce([np.isfinite(v) for v in plot_result.values()])
    write_json(
        directory / "coverage.json",
        dict(
            total_pairs=len(left),
            common_pairs=int(common.sum()),
            plot_common_pairs=int(plot_common.sum()),
            unreachable_fraction={str(k): float((~np.isfinite(v)).mean()) for k, v in result.items()},
            reference_scope="Graph geodesic proxies, not known true MNIST geodesics.",
        ),
    )
    return left, right, result, common, (subset, pl, pr, plot_result, plot_common)


def _feature_rows(features, indices, metadata: dict):
    values = np.asarray(features[indices], dtype=np.float64)
    if metadata.get("feature_dim") is not None:
        values = values[:, : metadata["feature_dim"]]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite representation values.")
    if metadata["distance_kind"] == "probability_overlap":
        mass = values.sum(1, keepdims=True)
        if (values < 0).any() or (mass <= 0).any() or not np.allclose(mass, 1, atol=1e-6):
            raise ValueError("Diffusion rows must be nonnegative and have unit mass.")
        values = np.sqrt(values / mass)
    return values


def _pair_distances(features, left, right, metadata: dict, batch_size: int = 256):
    result = np.empty(len(left), dtype=np.float64)
    clipped = 0
    for start in range(0, len(left), batch_size):
        stop = start + batch_size
        a = _feature_rows(features, left[start:stop], metadata)
        b = _feature_rows(features, right[start:stop], metadata)
        if metadata["distance_kind"] == "probability_overlap":
            affinity = np.einsum("ij,ij->i", a, b)
            clipped += int((affinity < metadata["similarity_floor"]).sum())
            result[start:stop] = np.sqrt(-2.0 * np.log(affinity.clip(metadata["similarity_floor"], 1.0)))
        else:
            result[start:stop] = np.linalg.norm(a - b, axis=1)
    result[left == right] = 0.0
    return result, float(clipped / len(left))


def _subset_distances(features, indices, metadata: dict):
    from scipy.spatial.distance import pdist, squareform

    values = _feature_rows(features, indices, metadata)
    if metadata["distance_kind"] == "probability_overlap":
        distances = np.sqrt(-2.0 * np.log((values @ values.T).clip(metadata["similarity_floor"], 1.0)))
        np.fill_diagonal(distances, 0.0)
        return distances
    return squareform(pdist(values))


def _neighbor_recall(reference, predicted, k: int = 10) -> float:
    a, b = reference.copy(), predicted.copy()
    np.fill_diagonal(a, np.inf)
    np.fill_diagonal(b, np.inf)
    ia = np.argsort(a, axis=1, kind="stable")[:, :k]
    ib = np.argsort(b, axis=1, kind="stable")[:, :k]
    return float((ia[:, :, None] == ib[:, None, :]).any(2).mean())


def _manifold_neighborhood_sweep(input_distances, manifold_distances, labels) -> dict:
    n = len(labels)
    orders = []
    for matrix in (input_distances, manifold_distances):
        m = matrix.copy()
        np.fill_diagonal(m, np.inf)
        orders.append(np.argsort(m, axis=1, kind="stable"))
    ranks = np.empty((n, n), dtype=np.int64)
    ranks[np.arange(n)[:, None], orders[0]] = np.arange(1, n + 1)
    result = {}
    for k in MANIFOLD_NEIGHBORHOOD_K:
        neighbors = orders[1][:, :k]
        penalty = np.maximum(ranks[np.arange(n)[:, None], neighbors] - k, 0).sum()
        result[str(k)] = dict(
            class_purity=float((labels[neighbors] == labels[:, None]).mean()),
            trustworthiness=float(1.0 - 2.0 * penalty / (n * k * (2 * n - 3 * k - 1))),
            n_neighbors=k,
            samples=n,
            reference="Raw-input Euclidean distance",
            scope="Fixed training subset; candidates restricted to this subset; self excluded",
            ties="Stable order by subset index",
        )
    return result


def _metric_mds(distances, seed: int, max_iter: int):
    from sklearn.manifold import MDS

    initial = classical_mds_init(distances, n_components=2)
    return MDS(
        n_components=2,
        n_init=1,
        random_state=seed,
        max_iter=max_iter,
        eps=1e-6,
        normalized_stress=False,
        metric_mds=True,
        metric="precomputed",
        init="classical_mds",
    ).fit_transform(distances, init=initial)


def evaluate_manifold_methods(args) -> None:
    """Evaluate GeoTrinity + baselines/general_data manifold exports in the GeoTrinity environment."""
    from scipy.spatial.distance import pdist, squareform

    x, labels, manifest, mnist_root, shared = prepare_manifold_dataset(args)
    left, right, refs, common, plot_reference = _prepare_manifold_references(args, x, manifest, mnist_root, shared)
    subset, pl, pr, plot_refs, plot_common = plot_reference
    same = labels[left] == labels[right]
    masks = {"all": common, "same_digit": common & same, "different_digit": common & ~same}
    raw_distances = squareform(pdist(np.asarray(x[subset], dtype=np.float64)))

    records, reports, vectors = [], {}, {}
    for seed in args.seeds:
        for method in args.methods:
            directory = mnist_root / method / str(seed)
            meta_path = directory / "complete.json"
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Fit {method} before evaluation: missing {meta_path}. "
                    "(Run baselines/general_data/run_mnist_manifold.py in baselines -e dr for external baselines.)"
                )
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                metadata["identity"]["data_sha256"] != manifest["data_sha256"]
                or metadata["identity"]["protocol"] != manifest["protocol"]
            ):
                raise ValueError(f"Method data or protocol differs: {directory}")
            for name, digest in metadata["files"].items():
                if file_digest(directory / name) != digest:
                    raise ValueError(f"Method artifact changed: {directory / name}")
            np.save(directory / "plot_indices.npy", subset)
            native = np.load(directory / "native.npy", mmap_mode="r")
            native_pairs = np.linalg.norm(native[left] - native[right], axis=1)
            m_records = []
            m_vectors = dict(pair_sources=left, pair_targets=right, finite_mask=common, native=native_pairs)
            for k, distances in refs.items():
                m_vectors[f"geodesic_k{k}"] = distances
                for group, mask in masks.items():
                    m_records.append(
                        dict(
                            method=method,
                            seed=seed,
                            graph_k=k,
                            space="native_2d",
                            group=group,
                            **manifold_correlations(distances, native_pairs, mask),
                        )
                    )
            native_matrix = squareform(pdist(native[subset]))
            report = dict(
                distance_scope="Train-only graph references; no true MNIST geodesic ground truth.",
                local_scope="Exact neighbors within the fixed plot subset; reference is raw-input Euclidean.",
                local_k=10,
                local_candidate_samples=len(subset),
                records=m_records,
                native_subset_knn_recall=_neighbor_recall(raw_distances, native_matrix),
                native_subset_30nn_recall=_neighbor_recall(raw_distances, native_matrix, k=30),
            )
            if metadata["distance_kind"] != "embedding_only":
                features = np.load(directory / "features.npy", mmap_mode="r")
                predicted, clipped = _pair_distances(features, left, right, metadata)
                m_vectors["manifold"] = predicted
                distances = _subset_distances(features, subset, metadata)
                report["manifold_neighborhood"] = _manifold_neighborhood_sweep(raw_distances, distances, labels[subset])
                np.save(directory / "subset_distances.npy", distances)
                uniform = _metric_mds(distances, seed, args.mds_max_iter)
                np.save(directory / "uniform_mds.npy", uniform)
                save_manifold_coordinates(directory / "uniform_mds.csv", subset, labels[subset], uniform)
                uniform_pairs = np.linalg.norm(uniform[pl] - uniform[pr], axis=1)
                report.update(
                    similarity_clipped_fraction=clipped,
                    pair_distance_std=float(predicted.std()),
                    manifold_subset_knn_recall=_neighbor_recall(raw_distances, distances),
                    uniform_subset_knn_recall=_neighbor_recall(raw_distances, squareform(pdist(uniform))),
                    manifold_subset_30nn_recall=_neighbor_recall(raw_distances, distances, k=30),
                    uniform_subset_30nn_recall=_neighbor_recall(raw_distances, squareform(pdist(uniform)), k=30),
                    native_distance_fidelity=manifold_correlations(predicted, native_pairs, common),
                    uniform_distance_fidelity=manifold_correlations(distances[pl, pr], uniform_pairs, plot_common),
                )
                plot_same = labels[subset[pl]] == labels[subset[pr]]
                plot_masks = {
                    "all": plot_common,
                    "same_digit": plot_common & plot_same,
                    "different_digit": plot_common & ~plot_same,
                }
                m_vectors.update(
                    uniform_mds=uniform_pairs,
                    plot_pair_sources=subset[pl],
                    plot_pair_targets=subset[pr],
                    plot_finite_mask=plot_common,
                )
                for k, target in plot_refs.items():
                    m_vectors[f"plot_geodesic_k{k}"] = target
                    for group, mask in plot_masks.items():
                        m_records.append(
                            dict(
                                method=method,
                                seed=seed,
                                graph_k=k,
                                space="uniform_mds_2d",
                                group=group,
                                **manifold_correlations(target, uniform_pairs, mask),
                            )
                        )
                for k, target in refs.items():
                    for group, mask in masks.items():
                        m_records.append(
                            dict(
                                method=method,
                                seed=seed,
                                graph_k=k,
                                space="manifold",
                                group=group,
                                **manifold_correlations(target, predicted, mask),
                            )
                        )
                if method == "diffusion_maps":
                    full = dict(metadata, feature_dim=args.dm_check_components)
                    check, _ = _pair_distances(features, left, right, full)
                    m_vectors["manifold_component_check"] = check
                    report["spectral_convergence"] = dict(
                        components=args.dm_components,
                        check_components=args.dm_check_components,
                        **manifold_correlations(predicted, check, common),
                        reference_scores={
                            str(k): {
                                group: manifold_correlations(target, check, mask) for group, mask in masks.items()
                            }
                            for k, target in refs.items()
                        },
                    )
                vectors[(method, seed)] = (predicted, common)
            write_npz(directory / "pair_distances.npz", **m_vectors)
            write_json(directory / "metrics.json", report)
            reports[f"{method}/{seed}"] = report
            records.extend(m_records)
            print(f"[INFO] Evaluated manifold {method}, seed={seed}.", flush=True)

    aggregates, groups = [], {}
    for row in records:
        groups.setdefault(tuple(row[k] for k in ("method", "graph_k", "space", "group")), []).append(row)
    for key, rows in groups.items():
        item = dict(zip(("method", "graph_k", "space", "group"), key))
        item["completed_seeds"] = [r["seed"] for r in rows]
        for metric in ("spearman", "pearson"):
            vals = [r[metric] for r in rows if r[metric] is not None]
            item[metric] = dict(
                mean=float(np.mean(vals)) if vals else None,
                std=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                repetitions=len(vals),
            )
        aggregates.append(item)
    write_json(
        shared / "summary.json",
        dict(
            reports=reports,
            records=records,
            aggregates=aggregates,
            requested_methods=list(args.methods),
            requested_seeds=list(args.seeds),
            complete=len(reports) == len(args.methods) * len(args.seeds),
        ),
    )
    cross = []
    for seed in args.seeds:
        keys = [k for k in vectors if k[1] == seed]
        for i, first in enumerate(keys):
            for second in keys[i + 1 :]:
                a, mask = vectors[first]
                b, other = vectors[second]
                if not np.array_equal(mask, other):
                    raise ValueError("Cross-method reference masks differ.")
                cross.append(
                    dict(seed=seed, first=first[0], second=second[0], **manifold_correlations(a, b, mask))
                )
    write_json(shared / "distance_correlations.json", cross)


def _sampled_evaluation_clouds(images, count: int = 128, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    clouds = []
    for image in images:
        mass = np.maximum(image.ravel(), 0.0).astype(float)
        if mass.sum() == 0:
            raise ValueError("Empty MNIST intensity measure.")
        ids = rng.choice(784, size=count, p=mass / mass.sum())
        clouds.append(np.stack(np.unravel_index(ids, (28, 28)), axis=1) / 27.0)
    return np.asarray(clouds, dtype=np.float32)


def evaluate_saved_baseline_autoencoder(method: str, args) -> None:
    """Evaluate saved Wormhole or Transformer AE exports from baselines/general_data/."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from scipy.stats import pearsonr

    base = Path(args.output) / "mnist"
    eval_device = "cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    for seed in args.seeds:
        shared = base / "shared" / str(seed)
        out = base / method / str(seed)
        if not (out / "generated.npz").is_file():
            raise FileNotFoundError(
                f"Missing {method} export: {out / 'generated.npz'}. "
                f"Run baselines/general_data/run_mnist_{method}.py first."
            )
        data = load_shared(shared)
        with np.load(out / "generated.npz") as saved:
            generated = {key: saved[key] for key in saved.files}
        evaluator, provenance = load_pixel_evaluator(
            MNIST_PIXEL_EVALUATOR_PATH,
            data["raw_train"],
            data["train_labels"],
            n_components=MNIST_INTERPOLATION_PCA_COMPONENTS,
            classifier_space="raw",
            random_state=MNIST_PIXEL_EVALUATOR_SEED,
            allow_create=True,
        )
        metrics = evaluate_reconstruction_metrics(
            data["raw_test"],
            generated["reconstruction"],
            data["test_labels"],
            evaluator,
            flat(data["raw_train"]).mean(0),
        )
        metrics["evaluator_provenance"] = provenance
        metrics.update(evaluate_image_reconstruction_metrics(data["raw_test"], generated["reconstruction"]))
        diff = data["raw_test"] - generated["reconstruction"]
        write_npz(
            out / "reconstruction_per_sample.npz",
            test_indices=np.arange(len(diff)),
            mse=np.square(diff).mean((1, 2)),
            test_labels=data["test_labels"],
        )
        neighbourhoods, overlap_rows = evaluate_autoencoder_neighbourhoods(
            data["raw_train"],
            data["raw_test"],
            generated["train_latent"],
            generated["test_latent"],
            generated["train_reconstruction"],
            generated["reconstruction"],
            k=30,
        )
        metrics.update(neighbourhoods)
        write_npz(out / "knn_overlap.npz", **overlap_rows)
        metrics["mnist_feature_frechet"] = evaluate_mnist_feature_frechet(
            data["raw_train"],
            data["train_labels"],
            data["raw_test"],
            generated["reconstruction"],
            data["test_labels"],
            Path(args.data_root) / "evaluation",
            device=eval_device,
        )
        classification, arrays = evaluate_latent_classification(
            generated["train_latent"],
            data["train_labels"],
            generated["test_latent"],
            data["test_labels"],
            random_state=seed,
            mlp_seeds=(seed,),
            full_train=True,
            linear_C=1.0,
            max_epochs=500,
            mlp_backend=args.mlp_backend,
            mlp_device=args.mlp_device,
            mlp_batch_size=args.mlp_batch_size,
        )
        save_mlp_backend_results(out, classification, arrays)
        metrics["latent_classification"] = classification
        metrics["frozen_mlp"] = dict(
            classification["raw"]["mlp"][str(seed)],
            protocol="latent_classification.protocol",
        )
        write_npz(out / "latent_classification.npz", **arrays)
        write_npz(
            out / "frozen_mlp_predictions.npz",
            predictions=arrays[f"raw_mlp_{seed}"],
            test_labels=data["test_labels"],
        )

        reference = evaluator["pca"].transform(flat(data["raw_train"]))
        endpoint_pairs = data["pairs"]
        summary, observations, predictions = evaluate_decoded_interpolation(
            generated["paths"],
            data["raw_test"][endpoint_pairs],
            data["test_labels"][endpoint_pairs],
            reference,
            evaluator,
        )
        metrics["interpolation"] = summary
        same = data["test_labels"][endpoint_pairs[:, 0]] == data["test_labels"][endpoint_pairs[:, 1]]
        for name, mask in (("same", same), ("different", ~same)):
            metrics[f"interpolation_{name}"] = {
                key: float(np.nanmean(val[mask])) if np.isfinite(val[mask]).any() else None
                for key, val in observations.items()
            }
        metrics["interpolation_protocol"] = {
            "pairs_per_type": MNIST_PAIR_COUNT,
            "pair_seed": seed,
            "steps": MNIST_INTERPOLATION_STEPS,
            "scope": "Shared official test endpoint pairs; train-only evaluator",
        }
        write_npz(out / "path_metrics.npz", **observations, predictions=predictions, pairs=endpoint_pairs)
        if (out / "interpolation_0_to_1.npz").is_file():
            with np.load(out / "interpolation_0_to_1.npz") as demo:
                demo_score, demo_rows, demo_preds = evaluate_decoded_interpolation(
                    demo["decoded_pixels"][None],
                    demo["endpoint_pixels"][None],
                    demo["labels"][None],
                    reference,
                    evaluator,
                )
                metrics["interpolation_0_to_1"] = {
                    **demo_score,
                    "predicted_labels": demo_preds[0].tolist(),
                    "train_indices": demo["train_indices"].tolist(),
                }
                write_npz(out / "interpolation_0_to_1_metrics.npz", **demo_rows, predictions=demo_preds)

        metrics["test_neighbourhood"] = {}
        for name, (tr_f, te_f) in (
            ("input", (data["train"], data["test"])),
            ("latent", (generated["train_latent"], generated["test_latent"])),
        ):
            score, obs = evaluate_test_neighbourhood(tr_f, data["train_labels"], te_f, data["test_labels"], n_neighbors=30)
            metrics["test_neighbourhood"][name] = score
            write_npz(out / f"{name}_test_neighbourhood.npz", test_labels=data["test_labels"], **obs)
        metrics.update(
            evaluate_latent_distance_structure(
                data["train"],
                data["test"],
                generated["train_latent"],
                generated["test_latent"],
                random_state=DISTANCE_SAMPLE_SEED,
            )
        )
        geodesic_ref = prepare_demap_reference(
            data["test"],
            n_neighbors=GEODESIC_NEIGHBORS,
            n_pairs=GEODESIC_DISTANCE_PAIRS,
            random_state=DISTANCE_SAMPLE_SEED,
        )
        finite = geodesic_ref.finite_mask
        sources, targets = geodesic_ref.pair_sources, geodesic_ref.pair_targets
        test_latent = flat(generated["test_latent"])
        predicted = np.linalg.norm(test_latent[sources] - test_latent[targets], axis=1)
        ref_d, pred_d = geodesic_ref.geodesic_distances[finite], predicted[finite]
        g_score = evaluate_distance_pairs(ref_d, pred_d)
        g_score.update(
            pearson=float(pearsonr(ref_d, pred_d).statistic) if np.ptp(ref_d) and np.ptp(pred_d) else None,
            raw_mse=float(np.mean((ref_d - pred_d) ** 2)),
            unreachable_fraction=float(1.0 - finite.mean()),
        )
        add_train_calibrated_geodesic_error(
            g_score,
            data["train"],
            generated["train_latent"],
            ref_d,
            pred_d,
            shared / "training_geodesic_scale_reference.npz",
            n_neighbors=GEODESIC_NEIGHBORS,
            n_pairs=GEODESIC_DISTANCE_PAIRS,
            random_state=DISTANCE_SAMPLE_SEED,
        )
        metrics["geodesic_test_distance"] = g_score
        write_npz(
            out / "geodesic_test_distance.npz",
            pair_sources=sources,
            pair_targets=targets,
            geodesic_distances=geodesic_ref.geodesic_distances,
            latent_distances=predicted,
            finite_mask=finite,
        )
        if method == "wormhole":
            clouds = _sampled_evaluation_clouds(data["raw_test"], count=128, seed=123)
            ot_dists = np.empty(len(sources))
            for idx, (a, b) in enumerate(zip(sources, targets)):
                costs = cdist(clouds[a], clouds[b], metric="sqeuclidean")
                rows, cols = linear_sum_assignment(costs)
                ot_dists[idx] = np.sqrt(costs[rows, cols].mean())
            ot_score = evaluate_distance_pairs(ref_d, ot_dists[finite])
            ot_score.update(
                pearson=(
                    float(pearsonr(ref_d, ot_dists[finite]).statistic)
                    if np.ptp(ref_d) and np.ptp(ot_dists[finite])
                    else None
                ),
                random_state=123,
                points_per_image=int(clouds.shape[1]),
                scope="Empirical unregularized W2 versus input-graph geodesics.",
            )
            metrics["ot_geodesic_distance"] = ot_score
            write_npz(
                out / "ot_geodesic_distance.npz",
                pair_sources=sources,
                pair_targets=targets,
                geodesic_distances=geodesic_ref.geodesic_distances,
                optimal_transport_distances=ot_dists,
                finite_mask=finite,
            )
        runtime_path = out / "runtime.json"
        metrics["efficiency"] = (
            json.loads(runtime_path.read_text(encoding="utf-8"))
            if runtime_path.is_file()
            else {"status": "not_recorded"}
        )
        write_json(out / "metrics.json", metrics)
        write_json(
            out / "experiment_complete.json",
            {
                "seed": seed,
                "method": method,
                "complete": True,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "metrics_sha256": file_digest(out / "metrics.json"),
            },
        )
        print(f"[INFO] Evaluated {method}, seed={seed}: {out / 'metrics.json'}", flush=True)


def evaluate_appendix_methods(args) -> None:
    """Score saved appendix 2D baselines (and export GeoTrinity 2D layouts) against graph geodesics."""
    root = Path(args.output)
    for dataset in args.datasets:
        base = root / dataset
        for seed in args.seeds:
            shared = base / "shared" / str(seed)
            data_path = shared / "data.npz"
            if not data_path.is_file():
                continue
            with np.load(data_path) as saved:
                x = saved["train"].reshape(len(saved["train"]), -1)
            ref_path = shared / f"graph_reference_k{args.graph_k}.joblib"
            if ref_path.is_file():
                reference = joblib.load(ref_path)
            else:
                reference = prepare_demap_reference(
                    x,
                    n_neighbors=args.graph_k,
                    n_pairs=100000,
                    random_state=31415,
                )
                joblib.dump(reference, ref_path)
            for method in APPENDIX_BASELINES:
                out = base / method / str(seed)
                target = out / "baseline.npy"
                if method in ("geotrinity_diffusion", "geotrinity_latent"):
                    source = base / "full" / str(seed) / "layouts.npz"
                    if not source.is_file():
                        continue
                    out.mkdir(parents=True, exist_ok=True)
                    key = "diffusion" if method == "geotrinity_diffusion" else "train"
                    with np.load(source) as layouts:
                        y = np.asarray(layouts[key])
                    np.save(target, y)
                elif not target.is_file():
                    continue
                else:
                    y = np.load(target)
                pred = np.linalg.norm(y[reference.pair_sources] - y[reference.pair_targets], axis=1)
                score = evaluate_distance_pairs(reference.geodesic_distances, pred)
                score.update(
                    {
                        "method": method,
                        "seed": seed,
                        "graph_k": args.graph_k,
                        "total_pairs": len(pred),
                        "unreachable_fraction": float(1.0 - reference.finite_mask.mean()),
                        "scope": "train-only native 2D; no test refit or implicit extension",
                    }
                )
                write_json(out / f"graph_metrics_k{args.graph_k}.json", score)
                print(
                    f"[INFO] Appendix graph score: {dataset}/{method}/seed={seed} -> spearman={score.get('spearman')}",
                    flush=True,
                )


def evaluate_downstream(root: Path | str, datasets_list, seeds, methods) -> None:
    """Recompute saved downstream evaluation metrics on completed general-data runs."""
    base = Path(root)
    for dataset in datasets_list:
        for seed in seeds:
            for method in methods:
                directory = base / dataset / method / str(seed)
                print(f"[INFO] Downstream evaluation: {dataset}/{method}/{seed}", flush=True)
                metrics = evaluate_saved_downstream(
                    base / dataset / "shared" / str(seed),
                    directory,
                    random_state=seed,
                )
                write_json(directory / "downstream_metrics.json", metrics)


def _add_common_args(parser: argparse.ArgumentParser, *, default_seeds=DEFAULT_SEEDS) -> None:
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT, help="General-data results root.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(default_seeds))
    parser.add_argument("--device", default="auto")


def _add_mlp_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mlp-backend", choices=("torch", "sklearn"), default="torch")
    parser.add_argument("--mlp-device", default="auto")
    parser.add_argument("--mlp-batch-size", type=int, default=1024)


def _add_manifold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("all", *MANIFOLD_METHODS),
        default=["geotrinity"],
        help='Manifold methods to evaluate (default: geotrinity; pass "all" for all saved baselines).',
    )
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--plot-samples", type=int, default=5000)
    parser.add_argument("--landmarks", type=int, default=3000)
    parser.add_argument("--dm-components", type=int, default=100)
    parser.add_argument("--dm-check-components", type=int, default=200)
    parser.add_argument("--dm-time", type=int, default=1)
    parser.add_argument("--mds-max-iter", type=int, default=300)
    parser.add_argument("--reference-dir", default=None)


def _resolve_manifold_methods(requested: list[str]) -> list[str]:
    if "all" in requested:
        return list(MANIFOLD_METHODS)
    return list(dict.fromkeys(requested))


def task_prepare(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prepare shared MNIST Figure 2 split, evaluator, and diffusion geometry.")
    _add_common_args(parser)
    args = parser.parse_args(argv)
    task = SimpleNamespace(output=str(args.output), data_root=args.data_root, limit=0, method="full", seed=args.seeds[0])
    for seed in args.seeds:
        task.seed = seed
        seed_everything(seed)
        prepare_mnist_shared(task)


def task_evaluate(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved MNIST GeoTrinity Figure 2 runs (full / no_structure).")
    _add_common_args(parser)
    _add_mlp_args(parser)
    parser.add_argument("--methods", nargs="+", choices=("full", "no_structure"), default=["full", "no_structure"])
    args = parser.parse_args(argv)
    task = SimpleNamespace(
        output=str(args.output),
        data_root=args.data_root,
        device=args.device,
        method="full",
        seed=args.seeds[0],
        mlp_backend=args.mlp_backend,
        mlp_device=args.mlp_device,
        mlp_batch_size=args.mlp_batch_size,
    )
    for seed in args.seeds:
        task.seed = seed
        for method in dict.fromkeys(args.methods):
            task.method = method
            print(f"[INFO] mnist evaluate: {method}, seed={seed}", flush=True)
            evaluate_trinity_run(task)


def task_evaluate_train_sweep(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate training geodesic sweep across k = 10, 20, 30, 50, 100.")
    _add_common_args(parser)
    args = parser.parse_args(argv)
    evaluate_train_geodesic_sweep(args.output, args.seeds)


def task_manifold_prepare(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Export 60k MNIST training split for manifold comparison.")
    _add_common_args(parser, default_seeds=(123,))
    _add_manifold_args(parser)
    args = parser.parse_args(argv)
    prepare_manifold_dataset(args)


def task_manifold_evaluate(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate 60k MNIST manifold comparison exports.")
    _add_common_args(parser, default_seeds=(123,))
    _add_manifold_args(parser)
    args = parser.parse_args(argv)
    args.methods = _resolve_manifold_methods(args.methods)
    evaluate_manifold_methods(args)


def task_evaluate_wormhole(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved MNIST Wasserstein Wormhole exports.")
    _add_common_args(parser)
    _add_mlp_args(parser)
    args = parser.parse_args(argv)
    evaluate_saved_baseline_autoencoder("wormhole", args)


def task_evaluate_transformer_ae(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved MNIST Transformer AE exports.")
    _add_common_args(parser)
    _add_mlp_args(parser)
    args = parser.parse_args(argv)
    evaluate_saved_baseline_autoencoder("transformer_ae", args)


def _write_csv_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _knn_2d_class_metrics(coords: np.ndarray, labels: np.ndarray, k_values: tuple[int, ...] = (10, 30)) -> dict[str, float]:
    from sklearn.neighbors import NearestNeighbors

    max_k = max(k_values)
    nn = NearestNeighbors(n_neighbors=max_k + 1, algorithm="kd_tree", n_jobs=-1).fit(coords)
    _, indices = nn.kneighbors(coords)
    neighbors = indices[:, 1:]
    neighbor_labels = labels[neighbors]
    metrics: dict[str, float] = {}
    for k in k_values:
        nb_k = neighbor_labels[:, :k]
        metrics[f"class_purity_k{k}"] = float((nb_k == labels[:, None]).mean())
    # Leave-one-out k=10 majority-vote accuracy
    k_acc = 10
    nb10 = neighbor_labels[:, :k_acc]
    n_classes = int(labels.max()) + 1
    votes = np.zeros((len(labels), n_classes), dtype=np.int32)
    for col in range(k_acc):
        np.add.at(votes, (np.arange(len(labels)), nb10[:, col]), 1)
    preds = votes.argmax(axis=1)
    metrics["knn_accuracy_k10"] = float((preds == labels).mean())
    return metrics


def _subset_local_metrics(
    x_sub: np.ndarray,
    y_sub: np.ndarray,
    *,
    input_neighbors: np.ndarray,
    trust_k: int = 15,
) -> dict[str, float]:
    from scipy.spatial.distance import pdist, squareform
    from sklearn.manifold import trustworthiness
    from sklearn.neighbors import NearestNeighbors

    n_sub = len(y_sub)
    max_k = input_neighbors.shape[1]
    nn_y = NearestNeighbors(n_neighbors=max_k + 1, algorithm="kd_tree", n_jobs=-1).fit(y_sub)
    _, y_idx = nn_y.kneighbors(y_sub)
    y_nb = y_idx[:, 1:]
    recalls = {}
    for k in (10, 30):
        in_k = input_neighbors[:, :k]
        em_k = y_nb[:, :k]
        overlap = (em_k[:, :, None] == in_k[:, None, :]).any(axis=2).mean()
        recalls[f"knn_recall_k{k}"] = float(overlap)
    tw = float(trustworthiness(x_sub, y_sub, n_neighbors=trust_k))

    # Venna-Kaski Continuity (k=trust_k): penalty for true input neighbors pushed far apart in 2D
    d_emb = squareform(pdist(np.asarray(y_sub, dtype=np.float64)))
    np.fill_diagonal(d_emb, np.inf)
    emb_order = np.argsort(d_emb, axis=1, kind="stable")
    emb_ranks = np.empty((n_sub, n_sub), dtype=np.int64)
    row_idx = np.arange(n_sub)[:, None]
    emb_ranks[row_idx, emb_order] = np.arange(1, n_sub + 1)
    penalty = np.maximum(emb_ranks[row_idx, input_neighbors[:, :trust_k]] - trust_k, 0).sum()
    cont = float(1.0 - 2.0 * penalty / (n_sub * trust_k * (2 * n_sub - 3 * trust_k - 1)))
    return {"trustworthiness": tw, "continuity": cont, **recalls}


def evaluate_2d_comparison(args) -> None:
    """Evaluate 2D visualizations (t-SNE, UMAP, Diffusion Maps, PHATE, DTNE, GeoTrinity) on MNIST & USPS."""
    from scipy.stats import pearsonr
    from sklearn.neighbors import NearestNeighbors

    root = Path(args.output)
    calc_dir = root / "figures" / "calc"
    calc_dir.mkdir(parents=True, exist_ok=True)

    seed_rows: list[dict] = []
    for dataset in args.datasets:
        base = root / dataset
        for seed in args.seeds:
            shared = base / "shared" / str(seed)
            data_path = shared / "data.npz"
            if not data_path.is_file():
                raise FileNotFoundError(f"Missing shared dataset: {data_path}")
            with np.load(data_path) as saved:
                x = np.asarray(saved["train"], dtype=np.float32)
                labels = np.asarray(saved["train_labels"], dtype=np.int64)
            x_flat = x.reshape(len(x), -1)

            ref_path = shared / f"graph_reference_k{args.graph_k}.joblib"
            if ref_path.is_file():
                reference = joblib.load(ref_path)
            else:
                reference = prepare_demap_reference(
                    x_flat,
                    n_neighbors=args.graph_k,
                    n_pairs=100000,
                    random_state=31415,
                )
                joblib.dump(reference, ref_path)
            finite = reference.finite_mask
            ref_d = reference.geodesic_distances[finite]

            # Fixed deterministic subset for trustworthiness & input->2D kNN recall
            n_sub = min(int(args.local_samples), len(x_flat))
            rng = np.random.default_rng(31415)
            sub_idx = np.sort(rng.choice(len(x_flat), size=n_sub, replace=False))
            x_sub = x_flat[sub_idx]
            sub_knn_path = shared / f"local_subset_knn_n{n_sub}.npy"
            if sub_knn_path.is_file():
                input_nb = np.load(sub_knn_path)
            else:
                nn_x = NearestNeighbors(n_neighbors=31, n_jobs=-1).fit(x_sub)
                _, x_idx = nn_x.kneighbors(x_sub)
                input_nb = x_idx[:, 1:].astype(np.int32)
                np.save(sub_knn_path, input_nb)

            for method in args.methods:
                if method == "geotrinity":
                    layout_path = base / "full" / str(seed) / "layouts.npz"
                    if not layout_path.is_file():
                        raise FileNotFoundError(f"Missing GeoTrinity layout: {layout_path}")
                    with np.load(layout_path) as layouts:
                        y = np.asarray(layouts["diffusion"], dtype=np.float32)
                    out_dir = base / "geotrinity" / str(seed)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    np.save(out_dir / "baseline.npy", y)
                else:
                    out_dir = base / method / str(seed)
                    target = out_dir / "baseline.npy"
                    if not target.is_file():
                        raise FileNotFoundError(f"Missing 2D baseline: {target}")
                    y = np.asarray(np.load(target), dtype=np.float32)

                if y.shape != (len(x_flat), 2) or not np.isfinite(y).all():
                    raise ValueError(f"Invalid 2D embedding for {dataset}/{method}/seed={seed}: {y.shape}")

                pred = np.linalg.norm(y[reference.pair_sources] - y[reference.pair_targets], axis=1)
                pred_d = pred[finite]
                g_score = evaluate_distance_pairs(ref_d, pred_d)
                g_pearson = float(pearsonr(ref_d, pred_d).statistic) if np.ptp(ref_d) and np.ptp(pred_d) else None
                local_scores = _subset_local_metrics(x_sub, y[sub_idx], input_neighbors=input_nb)
                class_scores = _knn_2d_class_metrics(y, labels)

                row = {
                    "dataset": dataset,
                    "method": method,
                    "seed": int(seed),
                    "graph_k": int(args.graph_k),
                    "geodesic_spearman": g_score.get("spearman"),
                    "geodesic_pearson": g_pearson,
                    "trustworthiness": local_scores["trustworthiness"],
                    "continuity": local_scores["continuity"],
                    "knn_recall_k10": local_scores["knn_recall_k10"],
                    "knn_recall_k30": local_scores["knn_recall_k30"],
                    "class_purity_k10": class_scores["class_purity_k10"],
                    "class_purity_k30": class_scores["class_purity_k30"],
                    "knn_accuracy_k10": class_scores["knn_accuracy_k10"],
                }
                write_json(out_dir / f"metrics_2d_k{args.graph_k}.json", row)
                seed_rows.append(row)
                print(
                    f"[INFO] 2D eval {dataset}/{method}/seed={seed}: "
                    f"spearman={row['geodesic_spearman']:.4f}, "
                    f"trust={row['trustworthiness']:.4f}, "
                    f"purity10={row['class_purity_k10']:.4f}",
                    flush=True,
                )

    seed_fields = [
        "dataset", "method", "seed", "graph_k",
        "geodesic_spearman", "geodesic_pearson",
        "trustworthiness", "continuity", "knn_recall_k10", "knn_recall_k30",
        "class_purity_k10", "class_purity_k30", "knn_accuracy_k10",
    ]
    _write_csv_rows(calc_dir / "vis_2d_seed_metrics.csv", seed_rows, seed_fields)

    metric_cols = seed_fields[4:]
    summary_rows: list[dict] = []
    for dataset in args.datasets:
        for method in args.methods:
            sub = [r for r in seed_rows if r["dataset"] == dataset and r["method"] == method]
            entry: dict = {"dataset": dataset, "method": method, "n_seeds": len(sub)}
            for col in metric_cols:
                vals = [float(r[col]) for r in sub if r[col] is not None]
                entry[f"{col}_mean"] = float(np.mean(vals)) if vals else None
                entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(entry)
    summary_fields = ["dataset", "method", "n_seeds"] + [
        f"{col}_{stat}" for col in metric_cols for stat in ("mean", "std")
    ]
    _write_csv_rows(calc_dir / "vis_2d_summary.csv", summary_rows, summary_fields)
    write_json(calc_dir / "vis_2d_summary.json", {"seeds": list(args.seeds), "rows": seed_rows, "summary": summary_rows})

    # Also aggregate MNIST latent comparison if metrics.json files exist
    latent_rows: list[dict] = []
    mnist_base = root / "mnist"
    for method in LATENT_MNIST_METHODS:
        for seed in args.seeds:
            mpath = mnist_base / method / str(seed) / "metrics.json"
            if not mpath.is_file():
                continue
            rep = json.loads(mpath.read_text(encoding="utf-8"))
            cls_raw = rep.get("latent_classification", {}).get("raw", {})
            lin_acc = cls_raw.get("linear", {}).get("accuracy")
            mlp_acc = rep.get("frozen_mlp", {}).get("accuracy")
            nb_lat = rep.get("test_neighbourhood", {}).get("latent", {})
            knn_acc = nb_lat.get("accuracy_30nn")
            if knn_acc is None:
                knn_acc = nb_lat.get("knn_accuracy", nb_lat.get("accuracy"))
            knn_purity = nb_lat.get("neighbour_purity")
            latent_rows.append(
                {
                    "method": "geotrinity" if method == "full" else method,
                    "source_method": method,
                    "seed": int(seed),
                    "geodesic_spearman": rep.get("geodesic_test_distance", {}).get("spearman"),
                    "geodesic_pearson": rep.get("geodesic_test_distance", {}).get("pearson"),
                    "linear_accuracy": lin_acc,
                    "mlp_accuracy": mlp_acc,
                    "knn_accuracy": knn_acc,
                    "latent_30nn_purity": knn_purity,
                    "recon_label_accuracy": rep.get("reconstruction_label_accuracy"),
                    "recon_nmse": rep.get("test_reconstruction_nmse"),
                    "recon_ssim": rep.get("test_ssim"),
                    "recon_psnr": rep.get("test_psnr"),
                    "feature_fid": rep.get("mnist_feature_frechet", {}).get("fid"),
                    "interp_same_step_cv": rep.get("interpolation_same", {}).get("step_cv"),
                    "interp_same_off_manifold": rep.get("interpolation_same", {}).get("off_manifold_distance"),
                    "interp_diff_step_cv": rep.get("interpolation_different", {}).get("step_cv"),
                    "interp_diff_off_manifold": rep.get("interpolation_different", {}).get("off_manifold_distance"),
                }
            )
    if latent_rows:
        l_fields = list(latent_rows[0].keys())
        _write_csv_rows(calc_dir / "latent_mnist_seed_metrics.csv", latent_rows, l_fields)
        l_metric_cols = l_fields[3:]
        l_summary: list[dict] = []
        for method in ("transformer_ae", "wormhole", "geotrinity"):
            sub = [r for r in latent_rows if r["method"] == method]
            if not sub:
                continue
            entry = {"method": method, "n_seeds": len(sub)}
            for col in l_metric_cols:
                vals = [float(r[col]) for r in sub if r[col] is not None]
                entry[f"{col}_mean"] = float(np.mean(vals)) if vals else None
                entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            l_summary.append(entry)
        l_sum_fields = ["method", "n_seeds"] + [
            f"{col}_{stat}" for col in l_metric_cols for stat in ("mean", "std")
        ]
        _write_csv_rows(calc_dir / "latent_mnist_summary.csv", l_summary, l_sum_fields)
        write_json(calc_dir / "latent_mnist_summary.json", {"seeds": list(args.seeds), "rows": latent_rows, "summary": l_summary})
        print(f"[INFO] Wrote latent MNIST summary: {calc_dir / 'latent_mnist_summary.csv'}", flush=True)


def evaluate_diffusion_space(args) -> None:
    """Evaluate Diffusion Maps, PHATE, DTNE, and GeoTrinity in their high-dimensional diffusion spaces."""
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import pearsonr

    root = Path(args.output)
    calc_dir = root / "figures" / "calc"
    calc_dir.mkdir(parents=True, exist_ok=True)

    seed_rows: list[dict] = []
    for dataset in args.datasets:
        base = root / dataset
        for seed in args.seeds:
            shared = base / "shared" / str(seed)
            with np.load(shared / "data.npz") as saved:
                x = np.asarray(saved["train"], dtype=np.float32)
                labels = np.asarray(saved["train_labels"], dtype=np.int64)
            x_flat = x.reshape(len(x), -1)

            ref = joblib.load(shared / f"graph_reference_k{args.graph_k}.joblib")
            finite = ref.finite_mask
            left, right = ref.pair_sources, ref.pair_targets
            ref_d = ref.geodesic_distances[finite]
            same_mask = finite & (labels[left] == labels[right])
            diff_mask = finite & (labels[left] != labels[right])

            n_sub = min(int(args.local_samples), len(x_flat))
            sub_idx = np.sort(np.random.default_rng(31415).choice(len(x_flat), size=n_sub, replace=False))
            x_sub = x_flat[sub_idx]
            sub_labels = labels[sub_idx]
            input_nb = np.load(shared / f"local_subset_knn_n{n_sub}.npy")

            # Exact input-space pairwise ranks on the fixed subset for Venna-Kaski trustworthiness
            raw_sub_dists = squareform(pdist(np.asarray(x_sub, dtype=np.float64)))
            np.fill_diagonal(raw_sub_dists, np.inf)
            raw_order = np.argsort(raw_sub_dists, axis=1, kind="stable")
            input_ranks = np.empty((n_sub, n_sub), dtype=np.int64)
            input_ranks[np.arange(n_sub)[:, None], raw_order] = np.arange(1, n_sub + 1)

            for method in args.methods:
                if method == "geotrinity":
                    feat_path = shared / "diffusion_probabilities.npy"
                    if not feat_path.is_file():
                        raise FileNotFoundError(f"Missing GeoTrinity diffusion probabilities: {feat_path}")
                    metadata = {"distance_kind": "probability_overlap", "similarity_floor": 1e-12, "feature_dim": None}
                    out_dir = base / "geotrinity" / str(seed)
                else:
                    out_dir = base / method / str(seed)
                    feat_path = out_dir / "diffusion_features.npy"
                    meta_path = out_dir / "diffusion_meta.json"
                    if not feat_path.is_file() or not meta_path.is_file():
                        raise FileNotFoundError(f"Missing diffusion features for {dataset}/{method}/seed={seed}: {feat_path}")
                    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

                features = np.load(feat_path, mmap_mode="r")
                pred_all, clipped = _pair_distances(features, left, right, metadata, batch_size=512)
                g_all = evaluate_distance_pairs(ref_d, pred_all[finite])
                g_same = evaluate_distance_pairs(ref.geodesic_distances[same_mask], pred_all[same_mask])
                g_diff = evaluate_distance_pairs(ref.geodesic_distances[diff_mask], pred_all[diff_mask])
                p_all = float(pearsonr(ref_d, pred_all[finite]).statistic) if np.ptp(ref_d) and np.ptp(pred_all[finite]) else None

                sub_dists = _subset_distances(features, sub_idx, metadata)
                d_no_self = sub_dists.copy()
                np.fill_diagonal(d_no_self, np.inf)
                max_k = 30
                part = np.argpartition(d_no_self, kth=max_k, axis=1)[:, :max_k]
                row_idx = np.arange(n_sub)[:, None]
                order = np.argsort(d_no_self[row_idx, part], axis=1)
                diff_nb = part[row_idx, order]

                k_tw = 15
                tw_neighbors = diff_nb[:, :k_tw]
                penalty = np.maximum(input_ranks[row_idx, tw_neighbors] - k_tw, 0).sum()
                tw = float(1.0 - 2.0 * penalty / (n_sub * k_tw * (2 * n_sub - 3 * k_tw - 1)))

                recalls = {}
                purities = {}
                for k in (10, 30):
                    in_k = input_nb[:, :k]
                    em_k = diff_nb[:, :k]
                    recalls[f"knn_recall_k{k}"] = float((em_k[:, :, None] == in_k[:, None, :]).any(axis=2).mean())
                    purities[f"class_purity_k{k}"] = float((sub_labels[em_k] == sub_labels[:, None]).mean())

                row = {
                    "dataset": dataset,
                    "method": method,
                    "seed": int(seed),
                    "graph_k": int(args.graph_k),
                    "geodesic_spearman": g_all.get("spearman"),
                    "geodesic_pearson": p_all,
                    "geodesic_spearman_same": g_same.get("spearman"),
                    "geodesic_spearman_diff": g_diff.get("spearman"),
                    "trustworthiness": tw,
                    "knn_recall_k10": recalls["knn_recall_k10"],
                    "knn_recall_k30": recalls["knn_recall_k30"],
                    "class_purity_k10": purities["class_purity_k10"],
                    "class_purity_k30": purities["class_purity_k30"],
                    "similarity_clipped_fraction": float(clipped),
                }
                out_dir.mkdir(parents=True, exist_ok=True)
                write_json(out_dir / f"metrics_diffusion_k{args.graph_k}.json", row)
                seed_rows.append(row)
                print(
                    f"[INFO] Diffusion eval {dataset}/{method}/seed={seed}: "
                    f"spearman={row['geodesic_spearman']:.4f}, trust={row['trustworthiness']:.4f}, "
                    f"recall10={row['knn_recall_k10']:.4f}, purity10={row['class_purity_k10']:.4f}",
                    flush=True,
                )

    seed_fields = list(seed_rows[0].keys())
    _write_csv_rows(calc_dir / "diffusion_space_seed_metrics.csv", seed_rows, seed_fields)

    metric_cols = seed_fields[4:]
    summary_rows: list[dict] = []
    for dataset in args.datasets:
        for method in args.methods:
            sub = [r for r in seed_rows if r["dataset"] == dataset and r["method"] == method]
            entry: dict = {"dataset": dataset, "method": method, "n_seeds": len(sub)}
            for col in metric_cols:
                vals = [float(r[col]) for r in sub if r[col] is not None]
                entry[f"{col}_mean"] = float(np.mean(vals)) if vals else None
                entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(entry)
    summary_fields = ["dataset", "method", "n_seeds"] + [
        f"{col}_{stat}" for col in metric_cols for stat in ("mean", "std")
    ]
    _write_csv_rows(calc_dir / "diffusion_space_summary.csv", summary_rows, summary_fields)
    write_json(calc_dir / "diffusion_space_summary.json", {"seeds": list(args.seeds), "rows": seed_rows, "summary": summary_rows})


def task_evaluate_diffusion(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the 4 diffusion methods in their high-dimensional diffusion spaces on MNIST & USPS."
    )
    _add_common_args(parser)
    parser.add_argument("--graph-k", type=int, default=30)
    parser.add_argument("--local-samples", type=int, default=5000)
    parser.add_argument("--datasets", choices=("mnist", "usps"), nargs="+", default=["mnist", "usps"])
    parser.add_argument("--methods", choices=DIFFUSION_4_METHODS, nargs="+", default=list(DIFFUSION_4_METHODS))
    args = parser.parse_args(argv)
    evaluate_diffusion_space(args)


def task_evaluate_2d(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 2D visualization baselines + GeoTrinity on MNIST & USPS and aggregate latent metrics."
    )
    _add_common_args(parser)
    parser.add_argument("--graph-k", type=int, default=30)
    parser.add_argument("--local-samples", type=int, default=5000)
    parser.add_argument("--datasets", choices=("mnist", "usps"), nargs="+", default=["mnist", "usps"])
    parser.add_argument("--methods", choices=VIS_2D_METHODS, nargs="+", default=list(VIS_2D_METHODS))
    args = parser.parse_args(argv)
    evaluate_2d_comparison(args)


def task_evaluate_appendix(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score saved appendix 2D baselines against graph geodesics.")
    _add_common_args(parser)
    parser.add_argument("--graph-k", type=int, default=30)
    parser.add_argument("--datasets", choices=("mnist", "ag_news"), nargs="+", default=["mnist"])
    args = parser.parse_args(argv)
    evaluate_appendix_methods(args)


def task_evaluate_baselines(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate all saved MNIST baseline exports (Wormhole, Transformer AE, appendix).")
    _add_common_args(parser)
    _add_mlp_args(parser)
    parser.add_argument("--graph-k", type=int, default=30)
    parser.add_argument("--datasets", choices=("mnist", "ag_news"), nargs="+", default=["mnist"])
    args = parser.parse_args(argv)
    base = Path(args.output) / "mnist"
    for name in ("wormhole", "transformer_ae"):
        if any((base / name / str(s) / "generated.npz").is_file() for s in args.seeds):
            evaluate_saved_baseline_autoencoder(name, args)
    evaluate_appendix_methods(args)


def task_downstream(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Recompute saved downstream evaluation metrics.")
    _add_common_args(parser)
    parser.add_argument("--datasets", choices=("mnist", "ag_news"), nargs="+", default=["mnist"])
    parser.add_argument("--methods", choices=("full", "no_structure"), nargs="+", default=["full", "no_structure"])
    args = parser.parse_args(argv)
    evaluate_downstream(args.output, args.datasets, args.seeds, list(dict.fromkeys(args.methods)))


TASKS: dict[str, tuple[object, str]] = {
    "prepare": (task_prepare, "Export shared MNIST Figure 2 splits, pixel evaluator, and diffusion geometry"),
    "evaluate": (task_evaluate, "Evaluate saved GeoTrinity MNIST Figure 2 runs (full / no_structure)"),
    "evaluate-train-sweep": (task_evaluate_train_sweep, "Evaluate training geodesic sweep across k = 10..100"),
    "manifold-prepare": (task_manifold_prepare, "Export 60k MNIST training split to manifold_shared/"),
    "manifold-evaluate": (task_manifold_evaluate, "Evaluate 60k MNIST manifold exports (default --methods geotrinity; use all for baselines)"),
    "evaluate-wormhole": (task_evaluate_wormhole, "Evaluate saved Wasserstein Wormhole exports"),
    "evaluate-transformer-ae": (task_evaluate_transformer_ae, "Evaluate saved Transformer AE exports"),
    "evaluate-2d": (task_evaluate_2d, "Evaluate 2D visualizations (MNIST & USPS, 6 methods) and aggregate latent summary"),
    "evaluate-diffusion": (task_evaluate_diffusion, "Evaluate the 4 diffusion methods in high-dimensional diffusion space (MNIST & USPS)"),
    "evaluate-appendix": (task_evaluate_appendix, "Score saved appendix 2D baselines against graph geodesics"),
    "evaluate-baselines": (task_evaluate_baselines, "Evaluate all available saved baseline exports"),
    "downstream": (task_downstream, "Compute saved downstream evaluation metrics"),
}


def _usage() -> str:
    lines = [
        "usage: python general_data_analysis/run_plot_calc.py <task> [args...]",
        "",
        "Tasks:",
    ]
    for name, (_, desc) in TASKS.items():
        lines.append(f"  {name:<26} {desc}")
    lines.append("")
    lines.append("Run `python general_data_analysis/run_plot_calc.py <task> --help` for task options.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return
    task, rest = args[0], args[1:]
    if task not in TASKS:
        print(f"Unknown task: {task}\n\n{_usage()}", file=sys.stderr)
        raise SystemExit(2)
    func, _ = TASKS[task]
    func(rest)


if __name__ == "__main__":
    main()
