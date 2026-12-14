"""Shared GeoTrinity training core, 3D-layout export, and CLI for Rat experiments; labels never define geometry.

Usage:
    python rat_analysis/run_train.py <achilles|buddy|cicero|gatsby|all> [args...]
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
from copy import copy
from dataclasses import asdict
import json
import math
import multiprocessing
import os
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
import torch

from run_plot_calc import (
    RATS,
    ROOT,
    SEEDS,
    array_fingerprint,
    file_sha256,
    load_rat_data,
    read_embedding,
    write_column_csv,
    write_json,
)
from geotrinity import TimeTrinity
from geotrinity.config import TimeSeriesConfig, validate_pipeline_stages
from geotrinity.utils import gaussian_smooth, seed_everything
from geotrinity.utils.checkpoint import torch_load_checkpoint

DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "results" / "rat"
DEFAULT_SMOOTH_SIGMA = 2.0

SHARED_CONFIG_KWARGS = {
    "cmap": "jet",
    "color_by": "time",
}

ANIMAL_CONFIG_OVERRIDES = {
    "achilles": {
        "landmarks": None,
        "neighbor_k": 60,
        "time_steps": 60,
    },
    "buddy": {
        "landmarks": None,
        "neighbor_k": 50,
        "time_steps": 120,
        "time_patch_size": 10,
    },
    "cicero": {
        "landmarks": 3000,
        "neighbor_k": 20,
        "time_steps": 150,
        "time_patch_size": 15,
    },
    "gatsby": {
        "landmarks": None,
        "neighbor_k": 50,
        "time_steps": 180,
        "time_patch_size": 10,
    },
}


def build_rat_config(
    rat: str,
    *,
    mode: str = "full",
    seed: int = 123,
    output_root: Path | str = OUTPUT_ROOT,
    **overrides,
) -> TimeSeriesConfig:
    if rat not in ANIMAL_CONFIG_OVERRIDES:
        raise ValueError(f"Unknown rat: {rat}")
    output_dir = Path(output_root) / "geotrinity" / rat / mode / f"seed_{seed}"
    kwargs = {
        **SHARED_CONFIG_KWARGS,
        **ANIMAL_CONFIG_OVERRIDES[rat],
        "output_dir": str(output_dir),
        "seed": seed,
        **overrides,
    }
    return TimeSeriesConfig(**kwargs)


RAT_CONFIGS = {rat: build_rat_config(rat) for rat in RATS}


def window_rows(metadata, offset=0):
    """Use fitted window anchors, never infer alignment from array lengths."""
    return metadata["centers"].detach().cpu().numpy().astype(np.int64) + offset


def export_embedding(path, embedding, metadata, labels, offset=0):
    rows = window_rows(metadata, offset)
    z = embedding.detach().cpu().numpy()
    if z.shape != (len(rows), 2) or not np.isfinite(z).all():
        raise ValueError("Expected finite two-dimensional coordinates aligned to metadata")
    starts = metadata["starts"].cpu().numpy() + offset
    ends = metadata["ends"].cpu().numpy() + offset
    write_column_csv(
        path,
        {
            "trial_index": np.zeros(len(rows), dtype=np.int64),
            "time_index": rows,
            "window_start": starts,
            "window_end": ends,
            "embedding_1": z[:, 0],
            "embedding_2": z[:, 1],
            "position": labels[rows, 0],
            "direction": labels[rows, 1].astype(np.int64),
        },
    )


def behavior_metrics(train_z, test_z, train_labels, test_labels, k):
    if not 1 <= k <= len(train_z):
        raise ValueError(f"decoder k={k} exceeds {len(train_z)} training windows")
    if len(np.unique(train_labels[:, 1])) != 2 or len(np.unique(test_labels[:, 1])) != 2:
        raise ValueError("Direction evaluation requires both directions in train and test")
    reg = KNeighborsRegressor(n_neighbors=k, metric="cosine", algorithm="brute")
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")
    position = reg.fit(train_z, train_labels[:, 0]).predict(test_z)
    direction = clf.fit(train_z, train_labels[:, 1]).predict(test_z)
    errors = np.abs(position - test_labels[:, 0]) * 100
    return {
        "position_mae_cm": float(errors.mean()),
        "direction_balanced_accuracy": float(balanced_accuracy_score(test_labels[:, 1], direction)),
        "n_train": len(train_z),
        "n_test": len(test_z),
        "decoder_k": k,
        "decoder_metric": "cosine",
        "space": "2D",
        "tuning": "none; fixed a priori",
    }, position, direction


def required_output_files(config, mode):
    """Training artifacts expected for a completed run."""
    files = ["config.json", "geotrinity.pt", "metrics.json"]
    if config.use_latent_layout:
        methods = [config.vis_method] if isinstance(config.vis_method, str) else config.vis_method
        names = ["embedding.csv"] if mode == "full" else [
            "train_embedding.csv",
            "test_embedding.csv",
            "predictions.csv",
        ]
        files.extend(f"{method}/{name}" for method in methods for name in names)
    return files


def check_output_files(output, files):
    missing = [name for name in files if not (Path(output) / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing run outputs in {output}: {', '.join(missing)}; "
            "use --evaluate-only if geotrinity.pt and config.json are intact"
        )


def _validate_smooth_sigma(smooth_sigma: float) -> float:
    if (
        isinstance(smooth_sigma, bool)
        or not isinstance(smooth_sigma, (int, float))
        or not math.isfinite(smooth_sigma)
        or smooth_sigma < 0
    ):
        raise ValueError("smooth_sigma must be a finite nonnegative number.")
    return float(smooth_sigma)


def _preprocess_rat_spikes(
    x: torch.Tensor,
    boundary: int,
    mode: str,
    smooth_sigma: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split spikes first, then optionally smooth each split independently."""
    sigma = _validate_smooth_sigma(smooth_sigma)
    train_x = x[:boundary]
    test_x = x[boundary:] if mode == "eval" else None
    if sigma > 0:
        train_x = gaussian_smooth(train_x, sigma)
        if test_x is not None:
            test_x = gaussian_smooth(test_x, sigma)
    return train_x, test_x


def run_once(
    config,
    rat,
    mode,
    *,
    data_root: Path | str = DATA_ROOT,
    loader=load_rat_data,
    evaluate_only=False,
    decoder_k=36,
    smooth_sigma: float = 0.0,
):
    if rat not in RATS or mode not in {"full", "eval"}:
        raise ValueError("Unknown rat or experiment mode")
    if decoder_k < 1:
        raise ValueError("Decoder k must be positive")
    sigma = _validate_smooth_sigma(smooth_sigma)
    if not evaluate_only:
        validate_pipeline_stages(config)
    seed_everything(config.seed)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive = loader(Path(data_root) / "rat" / f"{rat}.jl")
    x = torch.as_tensor(archive["spikes"], dtype=torch.float32)
    labels = archive["position"]
    boundary = len(x) if mode == "full" else int(len(x) * 0.8)
    span = (config.time_steps - 1) * config.tau + 1
    if boundary < span or (mode == "eval" and len(x) - boundary < span):
        raise ValueError("Each data segment must contain a complete window")
    signature = {
        "rat": rat,
        "mode": mode,
        "seed": config.seed,
        "data_sha256": array_fingerprint(archive),
        "config": asdict(config),
    }
    if sigma > 0:
        signature["smooth_sigma"] = sigma
    signature = json.loads(json.dumps(signature))
    checkpoint = output / "geotrinity.pt"
    previous = output / "config.json"
    if evaluate_only:
        if not checkpoint.is_file() or not previous.is_file():
            raise FileNotFoundError("evaluate-only requires this experiment's checkpoint and config")
        saved_signature = json.loads(previous.read_text(encoding="utf-8"))
        if saved_signature != signature:
            raise ValueError("Saved configuration/data differs from requested experiment")
    elif checkpoint.exists() or previous.exists():
        raise FileExistsError(f"Existing run: {output}; use --evaluate-only or another output root")
    if not evaluate_only:
        write_json(previous, signature)
    evaluation = {"decoder_k": decoder_k}
    manifest = {
        "status": "running",
        "method": "geotrinity",
        "rat": rat,
        "mode": mode,
        "seed": config.seed,
        "data_sha256": signature["data_sha256"],
        "raw_samples": len(x),
        "neurons": x.shape[1],
        "split_index": boundary,
        "test_ratio": 0 if mode == "full" else 0.2,
        "position_unit": "m",
        "standardize": False,
        "smooth_sigma": sigma,
        "labels_used_for_training_geometry": False,
        "selection": "fixed configuration and fixed decoder; no validation tuning",
        "schema_version": 3,
        "direction_classes": {"0": "leftward", "1": "rightward"},
        "evaluation": evaluation,
    }
    write_json(output / "manifest.json", manifest)
    train_x, test_x = _preprocess_rat_spikes(x, boundary, mode, sigma)
    trainer = TimeTrinity(
        train_data=train_x,
        train_labels=torch.as_tensor(labels[:boundary, 0]).float(),
        test_data=test_x,
        test_labels=torch.as_tensor(labels[boundary:, 0]).float() if mode == "eval" else None,
        config=config,
    )
    started = time.perf_counter()
    if str(trainer.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(trainer.device)
    artifacts = {
        "preprocessing": {
            "standardize": False,
            "smooth_sigma": sigma,
            "mean": torch.zeros(1, x.shape[1]),
            "std": torch.ones(1, x.shape[1]),
            "split_index": boundary,
            "test_ratio": manifest["test_ratio"],
        }
    }
    history = []
    if evaluate_only:
        trainer.load(str(checkpoint))
        if config.use_latent_layout and trainer.transformer_model is None:
            raise RuntimeError("use_latent_layout=True requires a fitted encoder in the checkpoint.")
    else:
        trainer.prepare_delay_diffusion_space(config=config)
        if config.use_diffusion_layout:
            trainer.fit_diffusion_layout(config)
        trainer.save(str(checkpoint), artifacts=artifacts, stage="diffusion")
        if config.use_transformer_train:
            history = trainer.train_transformer(config)
    if trainer.transformer_model is None:
        manifest["status"] = "geometry_only"
        write_json(output / "manifest.json", manifest)
        return trainer, history
    train_latent = trainer.encode(trainer.train_windows_data)
    latent = {"train_latent": train_latent}
    test_latent = None
    if mode == "eval":
        test_latent = trainer.encode(trainer.test_windows_data)
        latent["test_latent"] = test_latent
    artifacts["latent"] = latent
    # Save learned geometry/model before optional layout and diagnostics.
    if not evaluate_only:
        trainer.save(str(checkpoint), artifacts=artifacts, stage="encoder")
    metrics = {"rat": rat, "seed": config.seed, "mode": mode}
    train_rows = window_rows(trainer.train_window_metadata)
    test_rows = window_rows(trainer.test_window_metadata, boundary) if mode == "eval" else None
    if config.use_latent_layout:
        layouts = trainer.latent_layouts if evaluate_only else {}
        if not layouts:
            result = trainer.fit_latent_layout(train_latent, config=config, color_by=("input", "time"))
            layouts = result if isinstance(result, dict) else {config.vis_method: result}
            # Persist recovered layouts before exports or diagnostics can fail.
            trainer.save(str(checkpoint), artifacts=artifacts, stage="latent-layout")
        elif evaluate_only:
            # Reuse fitted coordinates while refreshing labels in plots/native CSVs.
            trainer.export_latent_layout(config=config, color_by=("input", "time"))
        for method, coordinates in layouts.items():
            folder = output / method
            folder.mkdir(exist_ok=True)
            export_embedding(
                folder / ("embedding.csv" if mode == "full" else "train_embedding.csv"),
                coordinates,
                trainer.train_window_metadata,
                labels,
            )
        if mode == "eval":
            result = trainer.transform_latent_layout(test_latent, config=config, color_by=("input", "time"))
            queries = result if isinstance(result, dict) else {config.vis_method: result}
            metrics["behavior"] = {}
            for method, coordinates in queries.items():
                folder = output / method
                export_embedding(folder / "test_embedding.csv", coordinates, trainer.test_window_metadata, labels, boundary)
                scores, predicted_position, predicted_direction = behavior_metrics(
                    layouts[method].cpu().numpy(),
                    coordinates.cpu().numpy(),
                    labels[train_rows],
                    labels[test_rows],
                    decoder_k,
                )
                metrics["behavior"][method] = scores
                write_column_csv(
                    folder / "predictions.csv",
                    {
                        "trial_index": np.zeros(len(test_rows), dtype=np.int64),
                        "time_index": test_rows,
                        "position_true": labels[test_rows, 0],
                        "position_pred": predicted_position,
                        "direction_true": labels[test_rows, 1],
                        "direction_pred": predicted_direction,
                    },
                )
    # Full-mode exports do not change the model or fitted layout state.
    if not evaluate_only and mode == "eval":
        trainer.save(str(checkpoint), artifacts=artifacts, stage="evaluation")
    metrics["execution_seconds"] = time.perf_counter() - started
    metrics["execution_kind"] = "reevaluation" if evaluate_only else "training_and_export"
    metrics["peak_cuda_bytes"] = (
        torch.cuda.max_memory_allocated(trainer.device)
        if str(trainer.device).startswith("cuda")
        else None
    )
    write_json(output / "metrics.json", metrics)
    files = required_output_files(config, mode)
    check_output_files(output, files)
    manifest.update(
        status="complete",
        files=files,
        train_windows=len(train_rows),
        test_windows=0 if test_rows is None else len(test_rows),
        train_unrepresented_anchors=boundary - len(train_rows),
        test_unrepresented_anchors=0 if test_rows is None else len(x) - boundary - len(test_rows),
    )
    write_json(output / "manifest.json", manifest)
    return trainer, history


def run_seed_process(config, rat, mode, **kwargs):
    """Run one seed in a fresh process and release its CUDA context on exit."""
    process = multiprocessing.get_context("spawn").Process(
        target=run_once,
        args=(config, rat, mode),
        kwargs=kwargs,
    )
    process.start()
    try:
        process.join()
        exitcode = process.exitcode
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        process.close()
    if exitcode != 0:
        raise RuntimeError(
            f"{rat} {mode} seed={config.seed} failed in its worker "
            f"(exit code {exitcode}); later seeds were not started. "
            "See the worker traceback above."
        )


def run_rat_experiment(
    rat: str,
    mode: str,
    base_config,
    *,
    selected_seeds=SEEDS,
    data_root: Path,
    output_root: Path,
    device: str | None = None,
    layout=None,
    transformer_epochs: int | None = None,
    layout_epochs: int | None = None,
    decoder_k: int = 36,
    smooth_sigma: float = 0.0,
    evaluate_only: bool = False,
    skip_complete: bool = False,
    ablation: str = "none",
    dry_run: bool = False,
):
    sigma = _validate_smooth_sigma(smooth_sigma)
    evaluation = {"decoder_k": decoder_k}
    for seed in selected_seeds:
        output = output_root.resolve() / "geotrinity" / rat
        if ablation == "none":
            output = output / mode / f"seed_{seed}"
        else:
            output = output / "ablation" / ablation / f"seed_{seed}"
        resolved_data_root = data_root.resolve()
        cfg = base_config.replace(
            output_dir=str(output),
            seed=seed,
            device=base_config.device if device is None else device,
            vis_method=base_config.vis_method if layout is None else layout,
            transformer_epochs=base_config.transformer_epochs if transformer_epochs is None else transformer_epochs,
            layout_epochs=base_config.layout_epochs if layout_epochs is None else layout_epochs,
            structure_weight=0.0 if ablation == "no-structure" else base_config.structure_weight,
        )
        if dry_run:
            print(
                json.dumps(
                    {
                        "rat": rat,
                        "mode": mode,
                        "seed": seed,
                        "data_path": str(resolved_data_root / "rat" / f"{rat}.jl"),
                        "output_dir": str(output),
                        "ablation": ablation,
                        "decoder_k": decoder_k,
                        "smooth_sigma": sigma,
                        "config": asdict(cfg),
                    },
                    indent=2,
                )
            )
            continue
        if skip_complete and (output / "manifest.json").is_file():
            saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            recorded = json.loads((output / "config.json").read_text(encoding="utf-8"))
            previous_config = dict(recorded["config"])
            requested_config = json.loads(json.dumps(asdict(cfg)))
            if previous_config != requested_config:
                raise ValueError(f"Cannot skip incompatible configuration: {output}")
            if float(recorded.get("smooth_sigma", 0.0)) != sigma:
                raise ValueError(f"Cannot skip incompatible smoothing sigma: {output}")
            if saved.get("schema_version") != 3:
                raise ValueError(f"Run output schema differs; use --evaluate-only: {output}")
            if {"decoder_k": saved.get("evaluation", {}).get("decoder_k")} != evaluation:
                raise ValueError(f"Evaluation options changed; use --evaluate-only: {output}")
            archive = load_rat_data(resolved_data_root / "rat" / f"{rat}.jl")
            if recorded["data_sha256"] != array_fingerprint(archive):
                raise ValueError(f"Cannot skip changed data: {output}")
            if saved["status"] == "complete":
                files = set(required_output_files(cfg, mode)) | set(saved.get("files", []))
                check_output_files(output, sorted(files))
                print(f"Complete, skipping: {output}")
                continue
        print(f"Running {rat} {mode} seed={seed}: {output}", flush=True)
        run = run_seed_process if len(selected_seeds) > 1 else run_once
        run(
            cfg,
            rat,
            mode,
            data_root=resolved_data_root,
            evaluate_only=evaluate_only,
            decoder_k=decoder_k,
            smooth_sigma=sigma,
        )


def load_for_new_layout(trainer: TimeTrinity, path: Path) -> None:
    """Restore the model without requiring obsolete 2D display metadata."""
    checkpoint = torch_load_checkpoint(path, map_location=trainer.device)
    # A fresh 3D layout never uses the previously fitted 2D display state.
    checkpoint.update(
        {
            "latent_layouts": {},
            "_latent_layout_states": {},
            "_latent_layout_multi": False,
            "_latent_umap_model": None,
            "_latent_label_source": None,
            "_latent_label_metadata": None,
            "Y_latent": None,
            "latent_layout_reference": None,
        }
    )
    candidate = copy(trainer)
    candidate._restore_checkpoint(checkpoint)
    trainer.__dict__ = candidate.__dict__


def run_rat_3d(rat: str, root: Path, data_root: Path, device: str, methods: list[str], overwrite: bool) -> None:
    from geotrinity.report.plotting import plot_embedding

    directory = root / "geotrinity" / rat / "full" / "seed_123"
    signature = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (signature.get("rat"), signature.get("mode"), signature.get("seed")) != (rat, "full", 123):
        raise ValueError(f"Unexpected experiment configuration: {directory}")
    archive = load_rat_data(data_root / "rat" / f"{rat}.jl")
    if array_fingerprint(archive) != signature["data_sha256"]:
        raise ValueError(f"Input data differs from the trained experiment: {rat}")

    config = TimeSeriesConfig(**signature["config"]).replace(
        output_dir=str(directory),
        device=device,
    )
    labels = archive["position"]
    smooth_sigma = float(signature.get("smooth_sigma", 0.0))
    x = torch.as_tensor(archive["spikes"], dtype=torch.float32)
    train_x, _ = _preprocess_rat_spikes(x, len(x), "full", smooth_sigma)
    trainer = TimeTrinity(
        train_data=train_x,
        train_labels=torch.as_tensor(labels[:, 0], dtype=torch.float32),
        config=config,
    )
    load_for_new_layout(trainer, directory / "geotrinity.pt")
    latent = trainer.encode(trainer.train_windows_data)
    metadata = trainer.train_window_metadata
    rows = window_rows(metadata)
    starts = metadata["starts"].cpu().numpy()
    ends = metadata["ends"].cpu().numpy()
    if len(latent) != len(rows) or np.any(rows < 0) or np.any(rows >= len(labels)):
        raise ValueError(f"Latent features and window labels are not aligned: {rat}")

    for method in methods:
        folder = directory / method
        folder.mkdir(parents=True, exist_ok=True)
        names = ["embedding_3D.csv", "config_3D.json"] + [
            f"latent_train_by_{color}_3D.{ext}"
            for color in ("input", "time")
            for ext in ("png", "pdf")
        ]
        existing = [name for name in names if (folder / name).exists()]
        if existing and not overwrite:
            raise FileExistsError(f"3D outputs already exist in {folder}: {existing}; use --overwrite")
        cfg = trainer.config.replace(vis_dim=3, vis_method=method, verbose=0)
        seed_everything(123)
        print(f"Fitting {rat} {method} 3D ({len(rows)} windows)", flush=True)
        points = trainer.fit_latent_layout(latent, config=cfg, color_by=("input", "time"))
        z = points.detach().cpu().numpy()
        if z.shape != (len(rows), 3) or not np.isfinite(z).all():
            raise ValueError(f"Invalid 3D coordinates for {rat}/{method}: {z.shape}")
        write_column_csv(
            folder / "embedding_3D.csv",
            {
                "trial_index": np.zeros(len(rows), dtype=np.int64),
                "time_index": rows,
                "window_start": starts,
                "window_end": ends,
                "embedding_1": z[:, 0],
                "embedding_2": z[:, 1],
                "embedding_3": z[:, 2],
                "position": labels[rows, 0],
                "direction": labels[rows, 1].astype(np.int64),
            },
        )
        for color in ("input", "time"):
            values, label_metadata = trainer._window_coloring("train", color)
            for ext in ("png", "pdf"):
                plot_embedding(
                    z,
                    values,
                    str(folder),
                    vis_dim=3,
                    filename=f"latent_train_by_{color}_3D.{ext}",
                    label_metadata=label_metadata,
                    config=cfg,
                )
        write_json(
            folder / "config_3D.json",
            {
                "rat": rat,
                "mode": "full",
                "seed": 123,
                "method": method,
                "source": "geotrinity.pt: re-encoded training windows",
                "data_sha256": signature["data_sha256"],
                "samples": len(rows),
                "label_alignment": "earlier window center",
                "layout_config": asdict(cfg),
            },
        )
        print(f"Saved {folder}/embedding_3D.csv and 3D figures", flush=True)


def run_eval_3d(rat: str, root: Path, data_root: Path, device: str, overwrite: bool, method: str = "lmds") -> None:
    """Fit 3D layout on the saved training latents and project held-out latents."""
    from run_plot_calc import load_position_decoding_latents

    directory = root / "geotrinity" / rat / "eval" / "seed_123"
    folder = directory / method
    outputs = [folder / f"{split}_embedding_3D.csv" for split in ("train", "test")]
    meta_path = folder / "eval_config_3D.json"
    if any(p.exists() for p in [*outputs, meta_path]) and not overwrite:
        raise FileExistsError(f"3D evaluation output exists for {rat}/{method}; use --overwrite")
    signature = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("rat"), manifest.get("mode"), manifest.get("seed"), manifest.get("status")) != (rat, "eval", 123, "complete"):
        raise ValueError(f"Invalid eval manifest: {directory}")
    archive = load_rat_data(data_root / "rat" / f"{rat}.jl")
    if array_fingerprint(archive) != manifest["data_sha256"]:
        raise ValueError(f"Input data differs: {rat}")
    train, test = (read_embedding(folder / f"{split}_embedding.csv") for split in ("train", "test"))
    ztrain, ztest = load_position_decoding_latents({"folder": directory, "manifest": manifest}, train, test)
    boundary = manifest["split_index"]
    x, labels = archive["spikes"], archive["position"]
    smooth_sigma = float(signature.get("smooth_sigma", 0.0))
    config = TimeSeriesConfig(**signature["config"]).replace(
        output_dir=str(directory),
        device=device,
    )
    train_x, test_x = _preprocess_rat_spikes(
        torch.as_tensor(x, dtype=torch.float32),
        boundary,
        "eval",
        smooth_sigma,
    )
    trainer = TimeTrinity(
        train_data=train_x,
        train_labels=torch.as_tensor(labels[:boundary, 0], dtype=torch.float32),
        test_data=test_x,
        test_labels=torch.as_tensor(labels[boundary:, 0], dtype=torch.float32),
        config=config,
    )
    load_for_new_layout(trainer, directory / "geotrinity.pt")
    cfg = trainer.config.replace(vis_dim=3, vis_method=method, verbose=0)
    seed_everything(123)
    print(f"Fitting {rat} eval 3D {method} on {len(train)} training windows", flush=True)
    ytrain = trainer.fit_latent_layout(torch.as_tensor(ztrain.copy()), config=cfg)
    ytest = trainer.transform_latent_layout(torch.as_tensor(ztest.copy()), config=cfg)
    for path, table, points in zip(outputs, (train, test), (ytrain, ytest)):
        z = points.detach().cpu().numpy()
        if z.shape != (len(table), 3) or not np.isfinite(z).all():
            raise ValueError(f"Invalid eval 3D layout: {rat}")
        columns = {name: table[name] for name in ("trial_index", "time_index", "window_start", "window_end")}
        columns.update({f"embedding_{i + 1}": z[:, i] for i in range(3)})
        columns.update(position=table["position"], direction=table["direction"].astype(int))
        write_column_csv(path, columns)
    write_json(
        meta_path,
        {
            "rat": rat,
            "mode": "eval",
            "seed": 123,
            "method": method,
            "data_sha256": manifest["data_sha256"],
            "checkpoint_sha256": file_sha256(directory / "geotrinity.pt"),
            "train_sha256": file_sha256(outputs[0]),
            "test_sha256": file_sha256(outputs[1]),
            "source": (
                f"saved train/test latent; {method} fitted only on training; test projected by "
                + ("frozen parametric MLP" if cfg.parametric_latent_layout else "kNN")
            ),
            "layout_config": asdict(cfg),
        },
    )
    print(f"Saved {rat} eval 3D coordinates", flush=True)


def build_rat_train_parser(
    rat: str,
    *,
    default_config: TimeSeriesConfig,
    data_root: Path = DATA_ROOT,
    output_root: Path = OUTPUT_ROOT,
    seeds=SEEDS,
    smooth_sigma: float = DEFAULT_SMOOTH_SIGMA,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Train GeoTrinity on Rat {rat.capitalize()} (defaults to --mode full)."
    )
    parser.add_argument(
        "--mode",
        choices=("full", "eval", "both", "3d-full", "3d-eval"),
        default="full",
        help="Training/export mode (default: full; pass eval, both, 3d-full, or 3d-eval when needed).",
    )
    parser.add_argument("--data-root", type=Path, default=Path(data_root))
    parser.add_argument("--output-root", type=Path, default=Path(output_root))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument(
        "--layout",
        nargs="+",
        choices=("lmds", "sammon", "umap", "mds", "mcgee", "logstress", "ce"),
        default=None,
        help="Override vis_method layouts for 2D training (default: config vis_method).",
    )
    parser.add_argument("--transformer-epochs", type=int, default=None)
    parser.add_argument("--layout-epochs", type=int, default=None)
    parser.add_argument("--decoder-k", type=int, default=36)
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=float(smooth_sigma),
        help="Gaussian temporal smoothing sigma in bins applied independently per split (0 disables).",
    )
    parser.add_argument("--ablation", choices=("none", "no-structure"), default="none")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("lmds", "sammon", "umap"),
        default=["lmds"],
        help="3D layout methods for --mode 3d-full (default: lmds).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing 3D outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved configuration without training.")
    return parser


def run_rat_cli(
    argv=None,
    *,
    rat: str,
    default_config: TimeSeriesConfig | None = None,
    data_root: Path = DATA_ROOT,
    output_root: Path = OUTPUT_ROOT,
    seeds=SEEDS,
    smooth_sigma: float = DEFAULT_SMOOTH_SIGMA,
) -> None:
    if rat not in RATS:
        raise ValueError(f"Unknown rat: {rat}")
    base_config = default_config or build_rat_config(rat, output_root=output_root)
    parser = build_rat_train_parser(
        rat,
        default_config=base_config,
        data_root=data_root,
        output_root=output_root,
        seeds=seeds,
        smooth_sigma=smooth_sigma,
    )
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Unique nonnegative 32-bit seeds required.")
    if args.decoder_k < 1:
        parser.error("--decoder-k must be positive.")
    if not math.isfinite(args.smooth_sigma) or args.smooth_sigma < 0:
        parser.error("--smooth-sigma must be finite and nonnegative.")

    layout_override = None
    if args.layout is not None:
        layout_override = args.layout[0] if len(args.layout) == 1 else tuple(args.layout)

    if args.mode in ("full", "eval", "both"):
        modes = ("full", "eval") if args.mode == "both" else (args.mode,)
        for mode in modes:
            run_rat_experiment(
                rat,
                mode,
                base_config,
                selected_seeds=tuple(args.seeds),
                data_root=args.data_root,
                output_root=args.output_root,
                device=args.device,
                layout=layout_override,
                transformer_epochs=args.transformer_epochs,
                layout_epochs=args.layout_epochs,
                decoder_k=args.decoder_k,
                smooth_sigma=args.smooth_sigma,
                evaluate_only=args.evaluate_only,
                skip_complete=args.skip_complete,
                ablation=args.ablation,
                dry_run=args.dry_run,
            )
    elif args.mode == "3d-full":
        device = base_config.device if args.device is None else args.device
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "rat": rat,
                        "mode": "3d-full",
                        "output_root": str(args.output_root.resolve()),
                        "data_root": str(args.data_root.resolve()),
                        "device": device,
                        "methods": args.methods,
                        "overwrite": args.overwrite,
                    },
                    indent=2,
                )
            )
            return
        run_rat_3d(rat, args.output_root.resolve(), args.data_root.resolve(), device, args.methods, args.overwrite)
    elif args.mode == "3d-eval":
        device = base_config.device if args.device is None else args.device
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "rat": rat,
                        "mode": "3d-eval",
                        "output_root": str(args.output_root.resolve()),
                        "data_root": str(args.data_root.resolve()),
                        "device": device,
                        "methods": args.methods,
                        "overwrite": args.overwrite,
                    },
                    indent=2,
                )
            )
            return
        for method in args.methods:
            run_eval_3d(rat, args.output_root.resolve(), args.data_root.resolve(), device, args.overwrite, method=method)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: python rat_analysis/run_train.py <achilles|buddy|cicero|gatsby|all> [args...]")
        return
    target, rest = args[0], args[1:]
    if target == "all":
        for rat in RATS:
            run_rat_cli(rest, rat=rat)
        return
    if target not in RATS:
        print(f"Unknown rat target: {target}. Choose from {', '.join(RATS)}, or all.", file=sys.stderr)
        raise SystemExit(2)
    run_rat_cli(rest, rat=target)


if __name__ == "__main__":
    main()
