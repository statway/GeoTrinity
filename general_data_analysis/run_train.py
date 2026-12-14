"""Shared GeoTrinity training implementations and CLI for general-data (MNIST & USPS) experiments.

Usage:
    python general_data_analysis/run_train.py <mnist|usps|mnist-eval|mnist-manifold> [args...]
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
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import platform
import random
from shutil import copyfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from run_plot_calc import (
    DATA_ROOT,
    DEFAULT_SEEDS,
    MNIST_EVAL_CONFIG,
    MNIST_EVALUATOR_DESCRIPTION,
    MNIST_INTERPOLATION_PCA_COMPONENTS,
    MNIST_INTERPOLATION_STEPS,
    MNIST_PAIR_COUNT,
    MNIST_PIXEL_EVALUATOR_PATH,
    MNIST_PIXEL_EVALUATOR_SEED,
    MNIST_STANDALONE_CONFIG,
    OUTPUT_ROOT,
    USPS_DATA_ROOT,
    USPS_STANDALONE_CONFIG,
    USPS_VIS_CONFIG,
    config_record,
    export_rows,
    file_digest,
    flat,
    load_mnist_split,
    load_shared,
    load_usps_split,
    pairs,
    paths_for,
    prepare_manifold_dataset,
    prepare_mnist_shared,
    save_manifold_coordinates,
    save_test_diffusion,
    write_json,
)
from geotrinity import Trinity
from geotrinity.config import DefaultConfig, validate_pipeline_stages
from geotrinity.report.evaluation import load_pixel_evaluator
from geotrinity.report.export import save_plot_checkpoint_reference
from geotrinity.report.plotting import save_interpolation_plot
from geotrinity.utils import seed_everything
from geotrinity.utils.checkpoint import torch_load_checkpoint

STANDALONE_LOADERS = {
    "mnist": load_mnist_split,
    "usps": load_usps_split,
}

STANDALONE_DEFAULTS = {
    "mnist": (MNIST_STANDALONE_CONFIG, DATA_ROOT),
    "usps": (USPS_STANDALONE_CONFIG, USPS_DATA_ROOT),
}


def run_standalone_image_experiment(
    dataset: str,
    config: DefaultConfig,
    *,
    data_root: Path | str,
) -> None:
    """Train, visualize, interpolate, and save GeoTrinity on official MNIST or USPS splits."""
    if dataset not in STANDALONE_LOADERS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    validate_pipeline_stages(config)
    loader = STANDALONE_LOADERS[dataset]
    resolved_data_root = Path(data_root).resolve()
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = config.replace(output_dir=str(output))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_everything(config.seed)

    train_data, train_labels, data_mean, data_std = loader(resolved_data_root, train=True)
    test_data, test_labels, _, _ = loader(
        resolved_data_root,
        train=False,
        data_mean=data_mean,
        data_std=data_std,
    )
    write_json(
        output / "config.json",
        {
            **asdict(config),
            "dataset": dataset,
            "data_root": str(resolved_data_root),
            "preprocessing_version": 1,
            "normalization": "global zscore using training statistics",
            "pixel_scale": "0-255 before normalization",
            "data_mean": data_mean.item(),
            "data_std": data_std.item(),
            "train_samples": len(train_data),
            "test_samples": len(test_data),
        },
    )

    checkpoint = output / "geotrinity.pt"
    trainer = Trinity(
        train_data,
        train_labels,
        test_data=test_data,
        test_labels=test_labels,
        config=config,
    )
    artifacts: dict = {}
    trainer.prepare_diffusion_space(config=config)
    if config.use_diffusion_layout:
        trainer.fit_diffusion_layout(config=config)
    trainer.save(str(checkpoint), artifacts=artifacts, stage="diffusion")
    train_latent = test_latent = None
    if config.use_transformer_train:
        trainer.train_transformer(config=config)
        train_latent = trainer.encode(trainer.train_data)
        test_latent = trainer.encode(trainer.test_data)
        artifacts["latent"] = {
            "train_latent": train_latent,
            "test_latent": test_latent,
            "train_labels": trainer.train_labels,
            "test_labels": trainer.test_labels,
        }
        trainer.save(str(checkpoint), artifacts=artifacts, stage="encoder")

    if config.use_latent_layout:
        trainer.fit_latent_layout(train_latent, config=config)
        trainer.transform_latent_layout(
            test_latent,
            labels=trainer.test_labels_raw,
            config=config,
        )
        trainer.save(str(checkpoint), artifacts=artifacts, stage="latent-layout")

    interpolation_path = None
    interpolation_metadata = None
    if trainer.transformer_model is not None:
        idx_a = int((train_labels == 0).nonzero(as_tuple=True)[0][0])
        idx_b = int((train_labels == 1).nonzero(as_tuple=True)[0][0])
        interpolation_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        interpolation_path = output / f"interpolation_0_to_1_{interpolation_stamp}.png"
        display = {
            "scale": data_std.item() / 255.0,
            "offset": data_mean.item() / 255.0,
            "range": [0.0, 1.0],
            "units": "pixel intensity",
        }
        interpolation_metadata = {
            "created_utc": interpolation_stamp,
            "train_indices": [idx_a, idx_b],
            "labels": [0, 1],
            "alphas": torch.linspace(0, 1, 10).tolist(),
            "display": display,
            "config": asdict(config),
            "preprocessing": {
                "mean": data_mean.item(),
                "std": data_std.item(),
                "normalization": "global training z-score on 0-255 pixels",
            },
        }
        interpolated = trainer.interpolate_samples(
            train_data[idx_a:idx_a + 1],
            train_data[idx_b:idx_b + 1],
            steps=10,
            save_dir=str(output),
            filename=interpolation_path.name,
            display_scale=display["scale"],
            display_offset=display["offset"],
            display_range=tuple(display["range"]),
        )
        save_interpolation_plot(
            interpolated * display["scale"] + display["offset"],
            str(output),
            filename=interpolation_path.with_suffix(".pdf").name,
            n_samples=10,
            display_range=tuple(display["range"]),
        )
        artifacts["interpolation_0_to_1"] = {
            "train_indices": [idx_a, idx_b],
            "labels": [0, 1],
            "alphas": torch.linspace(0, 1, 10),
            "decoded_normalized": interpolated,
            "decoded_pixels": (interpolated * data_std + data_mean) / 255.0,
            "image_filename": interpolation_path.name,
            "metadata": interpolation_metadata,
        }
        trainer.save(str(checkpoint), artifacts=artifacts, stage="evaluation")
        save_plot_checkpoint_reference(interpolation_path, checkpoint, metadata=interpolation_metadata)
        save_plot_checkpoint_reference(
            interpolation_path.with_suffix(".pdf"),
            checkpoint,
            metadata=interpolation_metadata,
        )


def run_standalone_cli(
    dataset: str,
    *,
    default_config: DefaultConfig | None = None,
    default_data_root: Path | None = None,
    argv: list[str] | None = None,
) -> None:
    cfg_default, data_default = STANDALONE_DEFAULTS[dataset]
    base_config = default_config or cfg_default
    data_root_default = default_data_root or data_default
    parser = argparse.ArgumentParser(
        description=f"Train and visualize GeoTrinity on official {dataset.upper()} splits."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(base_config.output_dir),
        help=f"Output directory (default: {base_config.output_dir}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        help=f"Dataset root directory (default: {data_root_default}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=base_config.seed,
        help=f"Random seed (default: {base_config.seed}).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Compute device override (default: config value).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved configuration without training.",
    )
    args = parser.parse_args(argv)
    resolved_cfg = base_config.replace(
        output_dir=str(args.output_dir),
        seed=args.seed,
        device=base_config.device if args.device is None else args.device,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "data_root": str(args.data_root.resolve()),
                    "config": asdict(resolved_cfg),
                },
                indent=2,
            )
        )
        return
    run_standalone_image_experiment(dataset, resolved_cfg, data_root=args.data_root)


def select_run_output(output: Path | str, seeds) -> Path:
    """Choose one unused root for all seeds without changing existing experiments."""
    root = Path(output)
    candidate = root
    suffix = 0
    while any(
        path.exists() and (not path.is_dir() or any(path.iterdir()))
        for seed in seeds
        for method in ("shared", "full", "no_structure")
        for path in (candidate / "mnist" / method / str(seed),)
    ):
        suffix += 1
        candidate = root.with_name(f"{root.name}_run{suffix}")
    return candidate


def train_full_reference(args) -> None:
    """Train the full MNIST Figure 2 reference independently, then export benchmark artifacts."""
    _, shared, out = paths_for(args)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Full run requires a fresh directory: {out}; use a new --output.")
    if shared.exists() and any(shared.iterdir()):
        raise RuntimeError(f"Full run requires fresh shared results: {shared}; use a new --output.")
    eval_cfg = getattr(args, "eval_config", None) or MNIST_EVAL_CONFIG
    device = getattr(args, "device", eval_cfg.device)
    cfg = eval_cfg.replace(seed=args.seed, output_dir=str(out), device=device)
    data_root = getattr(args, "data_root", DATA_ROOT)
    started = time.perf_counter()
    seed_everything(cfg.seed)
    train_data, train_labels, mean, std = load_mnist_split(data_root, train=True)
    test_data, test_labels, _, _ = load_mnist_split(
        data_root,
        train=False,
        data_mean=mean,
        data_std=std,
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "config.json",
        config_record(cfg, {"mean": float(mean), "std": float(std)}, len(train_data), len(test_data)),
    )
    checkpoint = out / "geotrinity.pt"
    trainer = Trinity(
        train_data,
        train_labels,
        test_data=test_data,
        test_labels=test_labels,
        config=cfg,
    )
    trainer.prepare_diffusion_space(config=cfg)
    if cfg.use_diffusion_layout:
        trainer.fit_diffusion_layout(config=cfg)
    artifacts: dict = {
        "preprocessing": {"mean": float(mean), "std": float(std)},
    }
    trainer.save(str(checkpoint), artifacts=artifacts, stage="diffusion")
    # Matched ablations restore this exact pre-training random state.
    artifacts["training_rng"] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    trainer.train_transformer(config=cfg)
    z = trainer.encode(trainer.train_data)
    zt = trainer.encode(trainer.test_data)
    artifacts["latent"] = {
        "train_latent": z,
        "test_latent": zt,
        "train_labels": trainer.train_labels,
        "test_labels": trainer.test_labels,
    }
    trainer.save(str(checkpoint), artifacts=artifacts, stage="encoder")
    train_layout = test_layout = None
    if cfg.use_latent_layout:
        train_layout = trainer.fit_latent_layout(z, config=cfg)
        test_layout = trainer.transform_latent_layout(zt, labels=trainer.test_labels_raw, config=cfg)
        trainer.save(str(checkpoint), artifacts=artifacts, stage="latent-layout")
    elapsed = time.perf_counter() - started
    shared.mkdir(parents=True, exist_ok=True)
    mean_f, std_f = float(mean), float(std)
    x, xt = trainer.train_data.cpu().numpy(), trainer.test_data.cpu().numpy()
    y, yt = trainer.train_labels.cpu().numpy(), trainer.test_labels.cpu().numpy()
    raw, raw_test = (x * std_f + mean_f) / 255.0, (xt * std_f + mean_f) / 255.0
    endpoint_pairs = pairs(yt, seed=args.seed)
    np.savez_compressed(
        shared / "data.npz",
        train=x,
        test=xt,
        train_labels=y,
        test_labels=yt,
        raw_train=raw,
        raw_test=raw_test,
        pairs=endpoint_pairs,
    )
    np.save(shared / "diffusion_probabilities.npy", trainer._training_diffusion_probabilities().cpu().numpy())
    save_test_diffusion(shared, trainer, xt)
    evaluator, _ = load_pixel_evaluator(
        MNIST_PIXEL_EVALUATOR_PATH,
        raw,
        y,
        n_components=MNIST_INTERPOLATION_PCA_COMPONENTS,
        classifier_space="raw",
        random_state=MNIST_PIXEL_EVALUATOR_SEED,
        allow_create=True,
    )
    reference = evaluator["pca"].transform(flat(raw))
    copyfile(MNIST_PIXEL_EVALUATOR_PATH, shared / "evaluator.joblib")
    np.save(shared / "reference_features.npy", reference)
    write_json(
        shared / "complete.json",
        dict(
            config=asdict(eval_cfg.replace(output_dir=str(shared), seed=args.seed)),
            normalization=dict(mean=mean_f, std=std_f),
            train=len(x),
            test=len(xt),
            smoke_subset=0,
            pair_seed=args.seed,
            pairs_per_type=MNIST_PAIR_COUNT,
            steps=MNIST_INTERPOLATION_STEPS,
            independent_evaluator=MNIST_EVALUATOR_DESCRIPTION,
        ),
    )
    z, zt = z.detach().cpu(), zt.detach().cpu()
    endpoints = zt[endpoint_pairs]
    t = torch.linspace(0, 1, MNIST_INTERPOLATION_STEPS)[None, :, None]
    interpolated = (1 - t) * endpoints[:, 0, None] + t * endpoints[:, 1, None]
    decoded = trainer.decode(interpolated.reshape(-1, zt.shape[1])).numpy()
    recon = trainer.decode(zt).numpy()
    train_recon = trainer.decode(z).numpy()
    np.savez_compressed(
        out / "generated.npz",
        train_latent=z.numpy(),
        test_latent=zt.numpy(),
        train_reconstruction=(train_recon * std_f + mean_f) / 255.0,
        reconstruction=(recon * std_f + mean_f) / 255.0,
        paths=((decoded * std_f + mean_f) / 255.0).reshape(
            len(endpoint_pairs),
            MNIST_INTERPOLATION_STEPS,
            *recon.shape[1:],
        ),
    )
    layouts = {}
    for stage, values in [
        ("diffusion", getattr(trainer, "diffusion_layouts", {})),
        ("train", train_layout),
        ("test", test_layout),
    ]:
        if values is None:
            continue
        if not isinstance(values, dict):
            values = {str(cfg.vis_method): values}
        for method, coords in values.items():
            layouts[f"{stage}_{method}"] = coords.detach().cpu().numpy()
        if values:
            layouts[stage] = layouts[f"{stage}_{next(iter(values))}"]
    np.savez_compressed(out / "layouts.npz", **layouts)
    np.savez_compressed(
        shared / "diffusion_layouts.npz",
        **{k: v for k, v in layouts.items() if k.startswith("diffusion")},
    )
    # Subsequent ablation reuses exactly the graph produced by this full reference run.
    trainer.config = eval_cfg.replace(output_dir=str(shared), seed=args.seed)
    args.diffusion_trainer = trainer
    write_json(
        out / "runtime.json",
        {
            "pipeline_seconds": elapsed,
            "scope": "Independent full-reference training including diffusion and latent layouts",
        },
    )
    write_json(
        out / "complete.json",
        {
            "stage": "training and layouts",
            "method": "full",
            "seed": args.seed,
            "pipeline": "general_data_analysis.run_train.train_full_reference",
        },
    )


def train_trinity(args) -> None:
    if args.method == "full":
        return train_full_reference(args)
    _, shared, out = paths_for(args)
    if args.method not in ("full", "no_structure"):
        raise ValueError("GeoTrinity method must be full or no_structure.")
    data = load_shared(shared)
    geometry = getattr(args, "diffusion_trainer", None)
    if geometry is None:
        geometry = prepare_mnist_shared(args)
    eval_cfg = getattr(args, "eval_config", None) or MNIST_EVAL_CONFIG
    expected = asdict(eval_cfg.replace(output_dir=str(shared), seed=args.seed))
    if json.loads(json.dumps(asdict(geometry.config))) != json.loads(json.dumps(expected)):
        raise ValueError(
            "Shared geometry uses a different run-script configuration; "
            "prepare again with a new --output before training."
        )
    device = getattr(args, "device", eval_cfg.device)
    cfg = eval_cfg.replace(
        output_dir=str(out),
        seed=args.seed,
        device=device,
        structure_weight=(eval_cfg.structure_weight if args.method == "full" else 0.0),
    )
    out.mkdir(parents=True, exist_ok=True)
    normalization = json.loads((shared / "complete.json").read_text(encoding="utf-8"))["normalization"]
    recorded_config = config_record(cfg, normalization, len(data["train"]), len(data["test"]))
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text(encoding="utf-8")) != recorded_config:
        raise ValueError("Existing run configuration differs; choose another output directory.")
    write_json(out / "config.json", recorded_config)
    trainer = Trinity(
        torch.from_numpy(data["train"]),
        torch.from_numpy(data["train_labels"]),
        test_data=torch.from_numpy(data["test"]),
        test_labels=torch.from_numpy(data["test_labels"]),
        config=cfg,
    )
    checkpoint = out / "geotrinity.pt"
    full_checkpoint = out.parent.parent / "full" / str(args.seed) / "geotrinity.pt"
    full_saved = torch_load_checkpoint(full_checkpoint, map_location="cpu")
    rng = full_saved.get("artifacts", {}).get("training_rng")
    del full_saved
    if rng is None:
        raise RuntimeError(
            "Matched initialization requires training_rng in the full geotrinity.pt; "
            "run a fresh full experiment first."
        )
    if checkpoint.exists():
        raise RuntimeError(
            "Use a fresh no_structure directory for matched initialization; "
            "an existing checkpoint cannot be assumed to use the saved RNG state."
        )
    for key in (
        "R",
        "R_c",
        "m_sc",
        "kernel",
        "kernel_features",
        "centroids",
        "cluster_labels",
        "sample_sigmas",
        "pca_mean",
        "pca_components",
    ):
        value = getattr(geometry, key, None)
        if value is not None:
            setattr(trainer, key, value.to(trainer.device))
    trainer._diffusion_config = trainer.config
    trainer._diffusion_input_versions = trainer._capture_diffusion_input_versions()
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
    started = time.perf_counter()
    trainer.train_transformer(config=cfg)
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
    training_seconds = time.perf_counter() - started
    trainer.save(str(checkpoint), stage="encoder")
    write_json(
        out / "runtime.json",
        {
            "transformer_training_seconds": training_seconds,
            "scope": "Transformer optimization only",
        },
    )
    if not (out / "generated.npz").exists():
        z = trainer.encode(trainer.train_data)
        zt = trainer.encode(trainer.test_data)
        recon = trainer.decode(zt).numpy()
        train_recon = trainer.decode(z).numpy()
        endpoints = zt[data["pairs"]]
        t = torch.linspace(0, 1, MNIST_INTERPOLATION_STEPS)[None, :, None]
        interpolated = (1 - t) * endpoints[:, 0, None] + t * endpoints[:, 1, None]
        decoded = trainer.decode(interpolated.reshape(-1, zt.shape[1])).numpy()
        decoded = (decoded * normalization["std"] + normalization["mean"]) / 255.0
        recon = (recon * normalization["std"] + normalization["mean"]) / 255.0
        np.savez_compressed(
            out / "generated.npz",
            train_latent=z.numpy(),
            test_latent=zt.numpy(),
            train_reconstruction=(train_recon * normalization["std"] + normalization["mean"]) / 255.0,
            reconstruction=recon,
            paths=decoded.reshape(len(endpoints), MNIST_INTERPOLATION_STEPS, *recon.shape[1:]),
        )
    if not (out / "layouts.npz").exists():
        gen = np.load(out / "generated.npz")
        with np.load(shared / "diffusion_layouts.npz") as saved:
            diffusion = {key: saved[key] for key in saved.files}
        latent = trainer.fit_latent_layout(torch.from_numpy(gen["train_latent"]), config=cfg)
        test = trainer.transform_latent_layout(
            torch.from_numpy(gen["test_latent"]),
            labels=trainer.test_labels_raw,
            config=cfg,
        )
        if isinstance(latent, dict):
            methods = list(latent)
            layouts = dict(diffusion)
            for method in methods:
                layouts[f"train_{method}"] = latent[method].detach().cpu().numpy()
                layouts[f"test_{method}"] = test[method].detach().cpu().numpy()
            primary = methods[0]
            layouts.update(
                diffusion=layouts[f"diffusion_{primary}"],
                train=layouts[f"train_{primary}"],
                test=layouts[f"test_{primary}"],
            )
        else:
            layouts = dict(
                diffusion,
                train=latent.detach().cpu().numpy(),
                test=test.detach().cpu().numpy(),
            )
        np.savez_compressed(out / "layouts.npz", **layouts)
    with np.load(out / "generated.npz") as generated:
        artifacts = {
            "latent": {
                "train_latent": torch.from_numpy(generated["train_latent"]),
                "test_latent": torch.from_numpy(generated["test_latent"]),
            },
            "preprocessing": normalization,
        }
    trainer.save(str(out / "geotrinity.pt"), artifacts=artifacts, stage="latent-layout")
    write_json(out / "complete.json", {"stage": "training and layouts", "method": args.method, "seed": args.seed})


def fit_manifold_trinity(seed: int, args, x, labels, manifest: dict, mnist_root: Path) -> dict:
    directory = mnist_root / "geotrinity" / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "complete.json"
    identity = dict(
        method="geotrinity",
        seed=seed,
        data_sha256=manifest["data_sha256"],
        protocol=manifest["protocol"],
        source_sha256=file_digest(__file__),
        geotrinity_config=manifest["geotrinity_config"],
    )
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf-8"))
        cfg = {k: v for k, v in identity.items() if k != "source_sha256"}
        cached = {k: v for k, v in saved["identity"].items() if k != "source_sha256"}
        if cfg == cached and all(file_digest(directory / n) == d for n, d in saved["files"].items()):
            print(f"[INFO] Reusing fitted manifold geotrinity, seed={seed}.", flush=True)
            return saved
        if {k for k in cfg.keys() | cached.keys() if cfg.get(k) != cached.get(k)} == {"geotrinity_config"}:
            target.unlink()
        else:
            raise ValueError(f"GeoTrinity manifold cache differs: {directory}")
    started = time.perf_counter()
    print(f"[INFO] Fitting GeoTrinity manifold on all {len(x)} training images, seed={seed}.", flush=True)
    seed_everything(seed)
    config = DefaultConfig(**manifest["geotrinity_config"]).replace(
        seed=seed,
        device=args.device,
        output_dir=str(directory),
        landmarks=args.landmarks,
        use_transformer_train=False,
        use_latent_layout=False,
        vis_method="mds",
    )
    model = Trinity(torch.from_numpy(np.array(x)), torch.from_numpy(np.array(labels)), config=config)
    model.prepare_diffusion_space(config=config)
    width = model._training_diffusion_probabilities(torch.tensor([0])).shape[1]
    export_rows(
        directory / "features.npy",
        (len(x), width),
        lambda a, b: model._training_diffusion_probabilities(torch.arange(a, b)).detach().cpu().numpy(),
    )
    y = model.fit_diffusion_layout(config=config).detach().cpu().numpy()
    model.save(str(directory / "geotrinity.pt"), stage="diffusion")
    np.save(directory / "native.npy", y)
    save_manifold_coordinates(directory / "native.csv", np.arange(len(x)), labels, y)
    names = ["native.npy", "native.csv", "features.npy"]
    saved = dict(
        identity=identity,
        distance_kind="probability_overlap",
        similarity_floor=1e-12,
        feature_dim=None,
        details=dict(
            config=asdict(config),
            native_projection="GeoTrinity MDS",
            state_sha256=file_digest(directory / "geotrinity.pt"),
        ),
        elapsed_seconds=time.perf_counter() - started,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        files={name: file_digest(directory / name) for name in names},
    )
    write_json(target, saved)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return saved


def build_mnist_eval_train_parser(default_mode: str = "both") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MNIST Figure 2 GeoTrinity models (full / no_structure) or 60k manifold fits."
    )
    parser.add_argument(
        "--mode",
        choices=("both", "full", "no_structure", "manifold"),
        default=default_mode,
        help="Training mode: both (full + no_structure), full, no_structure, or manifold (60k diffusion fit).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds (default: 123 456 789).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output root (default: results/general_data; auto-suffixes if existing full run is present).",
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--plot-samples", type=int, default=5000)
    parser.add_argument("--landmarks", type=int, default=3000)
    parser.add_argument("--dm-components", type=int, default=100)
    parser.add_argument("--dm-check-components", type=int, default=200)
    parser.add_argument("--dm-time", type=int, default=1)
    parser.add_argument("--mds-max-iter", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings without training.")
    return parser


def run_mnist_eval_train_cli(
    argv: list[str] | None = None,
    *,
    default_mode: str = "both",
    default_config: DefaultConfig | None = None,
    data_root: Path = DATA_ROOT,
) -> None:
    eval_cfg = default_config or MNIST_EVAL_CONFIG
    parser = build_mnist_eval_train_parser(default_mode=default_mode)
    parser.set_defaults(data_root=Path(data_root))
    args = parser.parse_args(argv)
    if args.output is None:
        output = OUTPUT_ROOT
        if args.mode in ("both", "full"):
            output = select_run_output(output, args.seeds)
        args.output = output
    else:
        args.output = Path(args.output)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "seeds": args.seeds,
                    "output": str(args.output),
                    "data_root": str(args.data_root.resolve()),
                    "device": args.device,
                    "config": asdict(MNIST_STANDALONE_CONFIG if args.mode == "manifold" else eval_cfg),
                },
                indent=2,
            )
        )
        return

    print(f"[INFO] Experiment output: {args.output}", flush=True)
    if args.mode == "manifold":
        x, labels, manifest, mnist_root, _ = prepare_manifold_dataset(args)
        for seed in args.seeds:
            fit_manifold_trinity(seed, args, x, labels, manifest, mnist_root)
        return

    methods = ("full", "no_structure") if args.mode == "both" else (args.mode,)
    task = SimpleNamespace(
        output=str(args.output),
        data_root=args.data_root,
        device=args.device,
        limit=0,
        method=methods[0],
        seed=args.seeds[0],
        diffusion_trainer=None,
        eval_config=eval_cfg,
    )
    for seed in args.seeds:
        task.seed = seed
        task.diffusion_trainer = None
        seed_everything(seed)
        if args.mode == "no_structure":
            task.diffusion_trainer = prepare_mnist_shared(task)
        for method in methods:
            task.method = method
            print(f"[INFO] mnist: {method}, seed={seed}", flush=True)
            train_trinity(task)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        task.diffusion_trainer = None


def train_usps_vis(argv: list[str] | None = None) -> None:
    """Export shared USPS splits and fit GeoTrinity diffusion 2D layouts across seeds."""
    parser = argparse.ArgumentParser(description="Prepare USPS shared data and fit GeoTrinity 2D layouts.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=USPS_DATA_ROOT)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    base = Path(args.output) / "usps"
    train_data, train_labels, mean, std = load_usps_split(args.data_root, train=True)
    test_data, test_labels, _, _ = load_usps_split(
        args.data_root, train=False, data_mean=mean, data_std=std
    )
    mean_f, std_f = float(mean), float(std)
    x = train_data.cpu().numpy()
    xt = test_data.cpu().numpy()
    y = train_labels.cpu().numpy()
    yt = test_labels.cpu().numpy()
    raw = (x * std_f + mean_f) / 255.0
    raw_test = (xt * std_f + mean_f) / 255.0

    for seed in args.seeds:
        shared = base / "shared" / str(seed)
        out = base / "full" / str(seed)
        shared.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        if not (shared / "data.npz").is_file():
            np.savez_compressed(
                shared / "data.npz",
                train=x,
                test=xt,
                train_labels=y,
                test_labels=yt,
                raw_train=raw,
                raw_test=raw_test,
            )
            write_json(
                shared / "complete.json",
                {
                    "dataset": "usps",
                    "seed": seed,
                    "normalization": {"mean": mean_f, "std": std_f},
                    "train": int(len(x)),
                    "test": int(len(xt)),
                },
            )
        if (out / "complete.json").is_file() and (out / "layouts.npz").is_file():
            print(f"[INFO] Reusing usps/full/seed={seed}: {out}", flush=True)
            continue

        cfg = USPS_VIS_CONFIG.replace(seed=seed, output_dir=str(out), device=args.device)
        seed_everything(seed)
        started = time.perf_counter()
        trainer = Trinity(
            train_data,
            train_labels,
            test_data=test_data,
            test_labels=test_labels,
            config=cfg,
        )
        trainer.prepare_diffusion_space(config=cfg)
        trainer.fit_diffusion_layout(config=cfg)
        elapsed = time.perf_counter() - started

        layouts = {}
        values = getattr(trainer, "diffusion_layouts", {})
        if not isinstance(values, dict):
            values = {str(cfg.vis_method): values}
        for method_name, coords in values.items():
            layouts[f"diffusion_{method_name}"] = coords.detach().cpu().numpy()
        if values:
            layouts["diffusion"] = layouts[f"diffusion_{next(iter(values))}"]
        np.savez_compressed(out / "layouts.npz", **layouts)
        write_json(out / "runtime.json", {"pipeline_seconds": elapsed, "dataset": "usps", "seed": seed})
        write_json(
            out / "complete.json",
            {
                "stage": "diffusion layout",
                "dataset": "usps",
                "method": "full",
                "seed": seed,
                "pipeline": "general_data_analysis.run_train.train_usps_vis",
            },
        )
        print(f"[INFO] Completed usps/full/seed={seed} in {elapsed:.1f}s", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _usage() -> str:
    return "\n".join(
        [
            "usage: python general_data_analysis/run_train.py <target> [args...]",
            "",
            "Targets:",
            "  mnist           Standalone GeoTrinity training and interpolation on official MNIST",
            "  usps            Standalone GeoTrinity training and interpolation on official USPS",
            "  mnist-eval      MNIST Figure 2 training (full / no_structure ablations)",
            "  mnist-manifold  60k MNIST training-split GeoTrinity diffusion manifold fit",
            "  usps-vis        USPS 3-seed shared export and GeoTrinity diffusion 2D layout",
            "",
            "Run `python general_data_analysis/run_train.py <target> --help` for options.",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return
    target, rest = args[0], args[1:]
    if target == "mnist":
        run_standalone_cli("mnist", argv=rest)
    elif target == "usps":
        run_standalone_cli("usps", argv=rest)
    elif target == "mnist-eval":
        run_mnist_eval_train_cli(rest, default_mode="both")
    elif target == "mnist-manifold":
        run_mnist_eval_train_cli(rest, default_mode="manifold")
    elif target == "usps-vis":
        train_usps_vis(rest)
    else:
        print(f"Unknown target: {target}\n\n{_usage()}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
