"""Shared GeoTrinity training implementations and CLI for Monkey experiments."""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

"""Consolidated Monkey training configs, trial/eval/pooled pipelines, and trial-as-sample layout."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time
import numpy as np
import torch

from geotrinity.config import DefaultConfig, TimeSeriesConfig
from geotrinity import TimeTrinity
from geotrinity.config import TimeSeriesConfig, validate_pipeline_stages
from geotrinity.report.plotting import plot_mean_activity
from geotrinity.utils import seed_everything
from geotrinity import Trinity
from geotrinity.report.export import save_embedding_csv
from geotrinity.utils.parametric import validate_parametric_config
from geotrinity.config import validate_pipeline_stages

from run_plot_calc import export_evaluations, monkey_window_behavior
from run_plot_calc import (
    CONDITIONS,
    DIRECTIONS,
    ROOT,
    SEEDS,
    TRIAL_LENGTH,
    as_numpy,
    load_condition,
    monkey_trial_split,
    run_dir,
    sha256,
    write_json,
)

MODES = CONDITIONS
STANDARDIZE = False
DATA_ROOT = ROOT / "data/monkey"

AVERAGED_CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results" / "monkey"),
    landmarks=None,
    neighbor_k=90,
    vis_method="lmds",
    time_steps=3,
    color_by="input",
)

INDIVIDUAL_CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results" / "monkey"),
    landmarks=3000,
    neighbor_k=6,
    vis_method="lmds",
    time_steps=3,
)

EVAL_CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results/monkey/geotrinity/individual_trials/eval"),
    landmarks=3000,
    neighbor_k=6,
    vis_method="lmds",
    time_steps=3,
)

POOLED_CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results" / "monkey"),
    landmarks=5000,
    neighbor_k=10,
    vis_method="lmds",
    time_steps=3,
)

TRIAL_AS_SAMPLE_CONFIG = DefaultConfig(
    output_dir=str(ROOT / "results/monkey/figures/calc/trial_as_sample"),
    landmarks=None,
    neighbor_k=4,
    use_transformer_train=False,
    use_latent_layout=False,
    layout_snapshot_every=0,
    vis_method="mds",
    verbose=0,
)


def load_monkey_trials(
    data_dir: Path,
    mode: str,
    *,
    trial_length: int = TRIAL_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one mode as trials shaped ``(N_trial, T_trial, N_neurons)``."""
    spike_path = data_dir / f"spike_{mode}.npy"
    label_path = data_dir / f"label_{mode}_ang.npy"
    spikes = np.load(spike_path)
    labels = np.asarray(np.load(label_path)).squeeze()

    if spikes.ndim != 2:
        raise ValueError(f"Expected 2-D spikes in {spike_path}, got {spikes.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"Expected 1-D labels in {label_path}, got {labels.shape}.")
    if trial_length < 1:
        raise ValueError("trial_length must be positive.")
    if spikes.shape[0] != labels.size * trial_length:
        raise ValueError(
            f"{spike_path} has {spikes.shape[0]} rows, but {labels.size} labels "
            f"require {labels.size * trial_length} rows."
        )
    if not np.isfinite(spikes).all():
        raise ValueError(f"Non-finite spike values found in {spike_path}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Direction labels in {label_path} must be integers.")

    unique_directions = np.unique(labels)
    expected_directions = np.asarray(DIRECTIONS, dtype=unique_directions.dtype)
    if not np.array_equal(unique_directions, expected_directions):
        raise ValueError(
            f"Direction labels in {label_path} must be exactly 0 through 7; "
            f"found {unique_directions.tolist()}."
        )

    trials = spikes.reshape(labels.size, trial_length, spikes.shape[1])
    trials = np.asarray(trials, dtype=np.float32, order="C")
    labels = np.asarray(labels, dtype=np.int64)
    return torch.from_numpy(trials), torch.from_numpy(labels)


def average_trials_by_direction(
    trials: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, dict[int, int]]:
    """Average raw trials within each of the eight directions."""
    if trials.dim() != 3:
        raise ValueError(f"Expected trials shaped (N, T, C), got {tuple(trials.shape)}.")
    if labels.dim() != 1 or labels.shape[0] != trials.shape[0]:
        raise ValueError("labels must contain one direction per trial.")

    averaged_trials: list[torch.Tensor] = []
    trial_counts: dict[int, int] = {}
    for direction in DIRECTIONS:
        mask = labels == direction
        count = int(mask.sum().item())
        if count == 0:
            raise ValueError(f"Direction {direction} has no trials.")
        trial_counts[direction] = count
        averaged_trials.append(trials[mask].mean(dim=0))
    return torch.stack(averaged_trials).contiguous(), trial_counts


def select_delay_trials(
    trials: torch.Tensor,
    labels: torch.Tensor,
    *,
    label_average: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, int]]:
    """Select raw or direction-averaged trials for delay-window training."""
    if not isinstance(label_average, bool):
        raise TypeError("label_average must be True or False.")

    trial_counts = {
        direction: int((labels == direction).sum().item())
        for direction in DIRECTIONS
    }
    if not label_average:
        return trials, labels, trial_counts

    averaged_trials, trial_counts = average_trials_by_direction(trials, labels)
    averaged_labels = torch.as_tensor(
        DIRECTIONS,
        dtype=labels.dtype,
        device=labels.device,
    )
    return averaged_trials, averaged_labels, trial_counts


def global_neuron_zscore(trials: torch.Tensor) -> torch.Tensor:
    """Z-score each neuron using all trials and time bins in one mode."""
    mu = trials.mean(dim=(0, 1), keepdim=True)
    sd = trials.std(dim=(0, 1), keepdim=True, unbiased=False).clamp_min(1e-8)
    return (trials - mu) / sd


def run_delay_embedding(
    trials: torch.Tensor,
    labels: torch.Tensor,
    output_dir: Path,
    *,
    mode: str,
    label_average: bool,
    config: TimeSeriesConfig,
    with_3d: bool = False,
) -> None:
    """Fit 2D layouts for all seeds; optionally add final-only 3D latent views for seed 123."""
    validate_pipeline_stages(config)
    config = config.replace(
        output_dir=str(output_dir),
        vis_dim=2,
    )
    trainer = TimeTrinity(
        train_data=trials,
        train_labels=labels,
        config=config,
    )
    trainer.prepare_delay_diffusion_space(config=config, go_cue=0)
    if config.use_diffusion_layout:
        diffusion_coords = trainer.fit_diffusion_layout(vis_dim=2)
        if diffusion_coords is None or (
            isinstance(diffusion_coords, dict) and not diffusion_coords
        ):
            raise RuntimeError("Delay-window embedding did not produce coordinates.")
    artifacts = {}
    trainer.save(str(output_dir / "geotrinity.pt"), artifacts=artifacts, stage="diffusion")
    if config.use_transformer_train:
        trainer.train_transformer()
        train_latent = trainer.encode(trainer.train_windows_data)
        artifacts["latent"] = {"train_latent": train_latent}
        trainer.save(str(output_dir / "geotrinity.pt"), artifacts=artifacts, stage="encoder")
    if not config.use_latent_layout:
        return
    if trainer.transformer_model is None:
        raise RuntimeError(
            "use_latent_layout=True requires use_transformer_train=True."
        )
    if with_3d and config.seed == 123:
        # Suppress 3D epoch snapshots/loss exports; export only the final views.
        trainer.fit_latent_layout(
            train_latent, vis_dim=3, verbose=1, layout_snapshot_every=0, color_by=("input", "time"),
        )
        artifacts["latent"]["layouts_3d"] = dict(trainer.latent_layouts)
        trainer.export_latent_layout(
            config=config.replace(vis_dim=3), color_by=("input", "time"),
        )
    # Fit 2D last so the canonical saved layout/projection state stays 2D.
    # Extra 3D coordinates remain in the same checkpoint's latent artifacts.
    trainer.fit_latent_layout(
        train_latent,
        vis_dim=2,
        color_by=("input", "time"),
    )
    trainer.save(str(output_dir / "geotrinity.pt"), artifacts=artifacts, stage="latent-layout")


def process_mode(
    config: TimeSeriesConfig,
    mode: str,
    *,
    label_average: bool,
    output_subdir: str,
    standardize: bool = STANDARDIZE,
    data_dir: Path | None = None,
    with_3d: bool = False,
) -> None:
    mode_output_dir = run_dir(config.output_dir, "geotrinity", output_subdir, mode, config.seed)
    raw_trials, labels = load_monkey_trials(
        data_dir if data_dir is not None else DATA_ROOT,
        mode,
        trial_length=TRIAL_LENGTH,
    )
    delay_trials, delay_labels, trial_counts = select_delay_trials(
        raw_trials,
        labels,
        label_average=label_average,
    )
    model_delay_trials = (
        global_neuron_zscore(delay_trials) if standardize else delay_trials
    )

    mode_output_dir.mkdir(parents=True, exist_ok=True)
    if label_average:
        plot_mean_activity(
            delay_trials,
            mode_output_dir / f"{mode}_direction_average_mean_activity.png",
            series_labels=DIRECTIONS,
            title=f"Monkey {mode.capitalize()} - Averaged trials: mean activity",
            y_label="Mean activity across neurons",
            legend_title="Direction",
            verbose=config.verbose,
        )

    aggregation = "averaged trials" if label_average else "individual trials"
    print(
        f"[INFO] {mode}: trials={tuple(raw_trials.shape)}, "
        f"delay_input={tuple(delay_trials.shape)} ({aggregation}), "
        f"counts={trial_counts}"
    )
    run_delay_embedding(
        model_delay_trials,
        delay_labels,
        mode_output_dir,
        mode=mode,
        label_average=label_average,
        config=config,
        with_3d=with_3d,
    )


def run_trials_cli(
    argv=None,
    *,
    task: str,
    default_config=None,
    data_root=DATA_ROOT,
    seeds=SEEDS,
    conditions=MODES,
    with_3d: bool = False,
):
    """Run all seeds for each condition for averaged or individual trials."""
    if task == "averaged":
        default_config = default_config or AVERAGED_CONFIG
        output_subdir = "averaged_trials"
        label_average = True
        description = "Run the averaged-trial monkey analysis and visualize its delay windows."
    elif task == "individual":
        default_config = default_config or INDIVIDUAL_CONFIG
        output_subdir = "individual_trials"
        label_average = False
        description = "Run the individual-trial monkey analysis and visualize its delay windows."
    else:
        raise ValueError(f"Unknown trials task: {task}")

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=Path(data_root))
    parser.add_argument("--output-root", type=Path, default=Path(default_config.output_dir))
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(seeds),
        help="Run seeds independently (default: 123 456 789).",
    )
    parser.add_argument("--conditions", nargs="+", choices=MODES, default=list(conditions))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=default_config.device)
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument(
        "--with-3d",
        action=argparse.BooleanOptionalAction,
        default=with_3d,
        help="Also fit final-only 3D latent layouts for seed 123 (default: disabled).",
    )
    parser.add_argument("--config-json", type=Path, help="Explicit parameter variants; defaults remain unchanged")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Unique nonnegative 32-bit seeds required")
    overrides = json.loads(args.config_json.read_text()) if args.config_json else {}
    if "vis_dim" in overrides:
        parser.error("Layout dimensions are 2D by default; pass --with-3d to add final-only 3D latent views for seed 123")
    forbidden = {"data_root", "output_dir", "seed", "device"} & overrides.keys()
    if forbidden:
        parser.error(f"Use CLI arguments for {sorted(forbidden)}")
    base_config = default_config.replace(**overrides)
    for mode in args.conditions:
        for seed in args.seeds:
            cfg = base_config.replace(
                output_dir=str(args.output_root),
                seed=seed,
                device=args.device,
                vis_dim=2,
            )
            folder = run_dir(cfg.output_dir, "geotrinity", output_subdir, mode, seed)
            manifest = folder / "run.json"
            _, _, provenance = load_condition(args.data_root, mode)
            expected = dict(
                config=asdict(cfg),
                data=provenance,
                standardize=STANDARDIZE,
                layout_dimensions=dict(
                    diffusion=[2] if cfg.use_diffusion_layout else [],
                    latent=([2, 3] if (args.with_3d and seed == 123) else [2]) if cfg.use_latent_layout else [],
                ),
                layout_epoch_dimensions=[2],
            )
            expected = json.loads(json.dumps(expected))
            if folder.exists():
                previous = json.loads(manifest.read_text()) if manifest.exists() else {}
                if (
                    args.skip_complete
                    and previous.get("status") == "complete"
                    and all(previous.get(k) == v for k, v in expected.items())
                    and (folder / "geotrinity.pt").is_file()
                    and previous.get("checkpoint_sha256") == sha256(folder / "geotrinity.pt")
                ):
                    continue
                raise FileExistsError(f"Existing/incomplete run: {folder}; choose another output root")
            folder.mkdir(parents=True)
            write_json(manifest, dict(expected, status="running"))
            seed_everything(seed, deterministic=True)
            if torch.cuda.is_available() and args.device != "cpu":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            try:
                process_mode(
                    cfg,
                    mode,
                    label_average=label_average,
                    output_subdir=output_subdir,
                    standardize=STANDARDIZE,
                    data_dir=args.data_root,
                    with_3d=args.with_3d,
                )
                write_json(
                    manifest,
                    dict(
                        expected,
                        status="complete",
                        elapsed_seconds=time.perf_counter() - started,
                        checkpoint_sha256=sha256(folder / "geotrinity.pt"),
                        process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                        peak_cuda_allocated_mb=torch.cuda.max_memory_allocated() / 1024**2
                        if torch.cuda.is_initialized()
                        else None,
                        resource_scope="Linux process lifetime peak RSS; CUDA peak since start of this run",
                    ),
                )
            except Exception as error:
                write_json(manifest, dict(expected, status="failed", error=str(error)))
                raise


def run_condition(config, condition, *, data_root):
    """Fit one point per raw trial and prefix flat outputs by condition."""
    output = Path(config.output_dir)
    config = config.replace(
        output_dir=str(output),
        use_diffusion_layout=True,
        use_transformer_train=False,
        use_latent_layout=False,
        vis_method="mds",
        layout_snapshot_every=0,
    )
    trials, labels = load_monkey_trials(Path(data_root), condition)
    seed_everything(config.seed, deterministic=True)
    trainer = Trinity(
        train_data=trials,
        train_labels=labels,
        config=config.replace(verbose=min(config.verbose, 1)),
    )
    trainer.prepare_diffusion_space()
    coordinates = trainer.fit_diffusion_layout()
    if isinstance(coordinates, dict):
        coordinates = coordinates["mds"]
    layouts = {"mds": coordinates}
    for points in layouts.values():
        save_embedding_csv(
            points,
            labels,
            str(output),
            filename=f"{condition}_trial_as_sample.csv",
        )
    write_json(
        output / f"{condition}_config.json",
        dict(
            config=asdict(config),
            input_shape=list(trials.shape),
            samples=len(trials),
            sample_definition="one complete trial, flattened time x neurons",
            standardize=False,
            stage="diffusion_only",
        ),
    )
    return layouts


def run_trial_as_sample_cli(argv=None, *, default_config=None, data_root=DATA_ROOT, conditions=MODES):
    base_config = default_config or TRIAL_AS_SAMPLE_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(data_root))
    parser.add_argument("--results", type=Path, default=ROOT / "results/monkey")
    parser.add_argument("--output-root", type=Path, help="Override the trial-as-sample CSV directory.")
    parser.add_argument("--conditions", nargs="+", choices=MODES, default=list(conditions))
    parser.add_argument("--seed", type=int, default=base_config.seed)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=base_config.device)
    parser.add_argument("--layout-epochs", type=int, default=base_config.layout_epochs)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("A nonnegative 32-bit seed is required.")
    if args.layout_epochs < 1:
        parser.error("--layout-epochs must be positive.")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Conditions must be unique.")
    default_out = Path(base_config.output_dir) if args.results == ROOT / "results/monkey" else args.results / "figures/calc/trial_as_sample"
    config = base_config.replace(
        output_dir=str(args.output_root or default_out),
        seed=args.seed,
        device=args.device,
        layout_epochs=args.layout_epochs,
    )
    for condition in args.conditions:
        run_condition(config, condition, data_root=args.data_root)


OUTPUT_ROOT = ROOT / "results/monkey/geotrinity/individual_trials/eval"
def prepare_inputs(data_root, condition):
    data_root = Path(data_root)
    trials, labels = load_monkey_trials(data_root, condition)
    positions_path = data_root / f"label_{condition}_pos.npy"
    positions = np.load(positions_path, allow_pickle=False)
    if positions.shape != (len(labels) * 600, 2) or not np.isfinite(positions).all():
        raise ValueError("Original hand positions must have shape (trials*600,2) and be finite")
    positions = np.ascontiguousarray(positions.reshape(len(labels), 600, 2), dtype=float)
    split = monkey_trial_split(as_numpy(labels))
    sources = {
        name: sha256(data_root / filename)
        for name, filename in (
            ("spikes_sha256", f"spike_{condition}.npy"),
            ("labels_sha256", f"label_{condition}_ang.npy"),
            ("positions_sha256", f"label_{condition}_pos.npy"),
        )
    }
    return trials, labels, positions, split, sources


def check_complete(folder, manifest):
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "complete"
        or not manifest.get("files_sha256")
    ):
        raise ValueError(f"Incomplete evaluation: {folder}; inspect checkpoint and use --evaluate-only")
    for name, digest in manifest["files_sha256"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Missing or altered evaluation output: {path}; use --evaluate-only")


def run_once(
    config,
    condition,
    *,
    data_root=DATA_ROOT,
    output_root=OUTPUT_ROOT,
    decoder_k=30,
    decoder_metric="euclidean",
    velocity_sigma_ms=5.0,
    bin_width_ms=1.0,
    evaluate_only=False,
    skip_complete=False,
    dry_run=False,
):
    if condition not in MODES:
        raise ValueError(f"Unknown condition: {condition}")
    if evaluate_only and skip_complete:
        raise ValueError("Choose --evaluate-only or --skip-complete")
    if (
        isinstance(decoder_k, bool)
        or not isinstance(decoder_k, int)
        or decoder_k < 1
        or not np.isfinite([velocity_sigma_ms, bin_width_ms]).all()
        or velocity_sigma_ms < 0
        or bin_width_ms <= 0
        or decoder_metric not in ("euclidean", "cosine")
    ):
        raise ValueError("Valid decoder k/metric, velocity smoothing and bin width required")
    if isinstance(config.seed, bool) or not isinstance(config.seed, int) or not 0 <= config.seed < 2**32:
        raise ValueError("A nonnegative 32-bit model seed is required")
    methods = [config.vis_method] if isinstance(config.vis_method, str) else list(config.vis_method)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= {"lmds", "sammon", "umap"}:
        raise ValueError("Choose unique LMDS, Sammon, and/or UMAP layouts")
    if not config.use_transformer_train or not config.use_latent_layout:
        raise ValueError("Held-out evaluation requires Transformer training and latent layouts")
    folder = Path(output_root) / condition / f"seed_{config.seed}"
    config = config.replace(output_dir=str(folder), vis_dim=2)
    trials, labels, positions, split, sources = prepare_inputs(data_root, condition)
    boundary = split["boundary"]
    signature = json.loads(json.dumps(dict(config=asdict(config), data=sources, split=split, standardize=False)))
    evaluation = dict(
        decoder_k=decoder_k,
        decoder_metric=decoder_metric,
        velocity_sigma_ms=velocity_sigma_ms,
        bin_width_ms=bin_width_ms,
    )
    if dry_run:
        return dict(condition=condition, seed=config.seed, output=str(folder), split=split, data=sources)
    if folder.exists():
        if not (folder / "config.json").is_file() or not (folder / "geotrinity.pt").is_file():
            raise FileExistsError(f"Existing/incomplete run: {folder}; choose another output root")
        previous = json.loads((folder / "config.json").read_text())
        if previous != signature:
            raise ValueError(f"Configuration/data/split signature differs: {folder}")
        if skip_complete:
            manifest_path = folder / "manifest.json"
            if not manifest_path.is_file():
                raise FileExistsError(f"Existing/incomplete run: {folder}; choose another output root")
            saved = json.loads(manifest_path.read_text())
            if saved.get("evaluation") != evaluation:
                raise ValueError("Evaluation settings differ; use --evaluate-only")
            check_complete(folder, saved)
            return saved
        if not evaluate_only:
            raise FileExistsError(f"Existing run: {folder}; use --evaluate-only or --skip-complete")
    elif evaluate_only:
        raise FileNotFoundError(f"No evaluation checkpoint: {folder}/geotrinity.pt")
    else:
        folder.mkdir(parents=True)
        write_json(folder / "config.json", signature)
        write_json(folder / "split.json", split)
    seed_everything(config.seed, deterministic=True)
    manifest = dict(
        schema_version=1,
        method="geotrinity",
        condition=condition,
        seed=config.seed,
        status="running",
        split=split,
        evaluation=evaluation,
        evaluation_scope="inductive_unseen_whole_trials",
        selection="fixed a priori; no test-set tuning",
    )
    write_json(folder / "manifest.json", manifest)
    started = time.perf_counter()
    try:
        trainer = TimeTrinity(
            train_data=trials[:boundary],
            train_labels=labels[:boundary],
            test_data=trials[boundary:],
            test_labels=labels[boundary:],
            config=config,
        )
        artifacts = dict(
            evaluation_split=split,
            original_data=sources,
        )
        if evaluate_only:
            trainer.load(str(folder / "geotrinity.pt"))
        else:
            trainer.prepare_delay_diffusion_space(config=config, go_cue=0)
            if config.use_diffusion_layout:
                trainer.fit_diffusion_layout(config=config, vis_dim=2)
            trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="diffusion")
            trainer.train_transformer(config=config)
        train_latent = trainer.encode(trainer.train_windows_data)
        test_latent = trainer.encode(trainer.test_windows_data)
        artifacts["latent"] = dict(train_latent=train_latent, test_latent=test_latent)
        if not evaluate_only:
            trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="encoder")
            trainer.fit_latent_layout(train_latent, config=config, color_by=("input", "time"))
            trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="latent-layout")
        elif set(trainer.latent_layouts) != set(methods):
            raise ValueError("Checkpoint lacks requested fitted training layouts; cannot reevaluate")
        projected = trainer.transform_latent_layout(test_latent, config=config, color_by=("input", "time"))
        if not isinstance(projected, dict):
            projected = {methods[0]: projected}
        all_spaces = dict(latent=(as_numpy(train_latent), as_numpy(test_latent)))
        all_spaces.update(
            {method: (as_numpy(trainer.latent_layouts[method]), as_numpy(projected[method])) for method in methods}
        )
        aligned = []
        arrays = {}
        for name, metadata, values, directions, offset in (
            ("train", trainer.train_window_metadata, positions[:boundary], labels[:boundary], 0),
            ("test", trainer.test_window_metadata, positions[boundary:], labels[boundary:], boundary),
        ):
            behavior = monkey_window_behavior(
                values,
                as_numpy(directions),
                metadata,
                trial_offset=offset,
                velocity_sigma_ms=velocity_sigma_ms,
                bin_width_ms=bin_width_ms,
            )
            aligned.append(behavior)
            for key in ("trial_index", "time_index", "direction", "position", "velocity"):
                arrays[f"{name}_{key}"] = behavior[key]
        spaces = {name: (train[aligned[0]["mask"]], test[aligned[1]["mask"]]) for name, (train, test) in all_spaces.items()}
        for partition, ids in zip(aligned, (split["train_trial_ids"], split["test_trial_ids"])):
            if not np.array_equal(np.unique(partition["trial_index"]), ids):
                raise ValueError("Every original trial must have evaluation anchors")
        if not np.array_equal(np.unique(aligned[0]["time_index"]), np.unique(aligned[1]["time_index"])):
            raise ValueError("Train and test partitions require the same evaluation grid")
        for name, (train, test) in spaces.items():
            arrays[f"train_{name}"], arrays[f"test_{name}"] = train, test
        np.savez_compressed(folder / "embeddings.npz", **arrays)
        protocol = dict(
            evaluation_scope=manifest["evaluation_scope"],
            split=split,
            sources=sources,
            evaluation=evaluation,
            actual_train_grid=np.unique(aligned[0]["time_index"]).tolist(),
            actual_test_grid=np.unique(aligned[1]["time_index"]).tolist(),
            spaces={k: v[0].shape[1] for k, v in spaces.items()},
            preprocessing="raw float32; all learned preprocessing uses training windows only",
            projection="TimeTrinity.transform_latent_layout uses fitted training state; no test layout fitting",
            target_alignment="original within-trial lower-center indices; not forecasting",
            position_unit="original input units",
            velocity_unit="original input units per second",
            velocity_definition="within-trial Gaussian smoothing, then numpy.gradient with declared bin width",
            rsa="Pearson correlation of Euclidean RDM upper triangles, separately per unseen trial",
            shifts="all unique signed circular offsets within each trial; shift_bins are raw sample-index offsets",
            undefined_metrics="constant targets or RDMs yield null/empty entries, never fabricated finite scores",
        )
        write_json(folder / "protocol.json", protocol)
        export_evaluations(
            folder,
            spaces,
            *aligned,
            decoder_k=decoder_k,
            decoder_metric=decoder_metric,
            condition=condition,
            seed=config.seed,
        )
        manifest.update(
            status="complete",
            elapsed_seconds=time.perf_counter() - started,
            train_trials=boundary,
            test_trials=len(labels) - boundary,
            train_windows=len(train_latent),
            test_windows=len(test_latent),
            evaluated_train_samples=len(aligned[0]["time_index"]),
            evaluated_test_samples=len(aligned[1]["time_index"]),
            spaces=protocol["spaces"],
            execution_kind="reevaluation" if evaluate_only else "training_and_evaluation",
            effective_device=str(trainer.device),
        )
        manifest["files_sha256"] = {
            str(path.relative_to(folder)): sha256(path)
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        }
        write_json(folder / "manifest.json", manifest)
        return manifest
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(folder / "manifest.json", manifest)
        raise


def run_eval_cli(argv=None, *, default_config=None, data_root=DATA_ROOT, seeds=SEEDS, conditions=MODES):
    base_default = default_config or EVAL_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(data_root))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(base_default.output_dir),
        help="Evaluation root; appends <condition>/seed_<seed>",
    )
    parser.add_argument("--conditions", nargs="+", choices=MODES, default=list(conditions))
    seeds_group = parser.add_mutually_exclusive_group()
    seeds_group.add_argument("--seed", type=int)
    seeds_group.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=base_default.device)
    parser.add_argument("--layout", nargs="+", choices=("lmds", "sammon", "umap"))
    parser.add_argument(
        "--parametric-latent-layout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Learn a network for latent layouts; diffusion layouts are unaffected",
    )
    parser.add_argument(
        "--parametric-hidden-dims",
        nargs="+",
        type=int,
        help="Two or three positive hidden widths, e.g. 128 128 or 128 128 128",
    )
    parser.add_argument("--config-json", type=Path)
    parser.add_argument("--transformer-epochs", type=int)
    parser.add_argument("--layout-epochs", type=int)
    parser.add_argument("--decoder-k", type=int, default=30)
    parser.add_argument("--decoder-metric", choices=("euclidean", "cosine"), default="euclidean")
    parser.add_argument("--velocity-sigma-ms", type=float, default=5.0)
    parser.add_argument("--bin-width-ms", type=float, default=1.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--skip-complete", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check raw data and chronological coverage; write nothing",
    )
    args = parser.parse_args(argv)
    selected_seeds = args.seeds if args.seeds is not None else ([args.seed] if args.seed is not None else list(seeds))
    if len(set(selected_seeds)) != len(selected_seeds) or any(not 0 <= seed < 2**32 for seed in selected_seeds):
        parser.error("Unique nonnegative 32-bit seeds required")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Conditions must be unique")
    overrides = json.loads(args.config_json.read_text()) if args.config_json else {}
    if {"data_root", "output_dir", "device", "seed", "vis_dim"} & overrides.keys():
        parser.error("Data/output/device/seed use CLI options; evaluation layouts are always 2D")
    for name in ("transformer_epochs", "layout_epochs", "parametric_latent_layout", "parametric_hidden_dims"):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    if isinstance(overrides.get("parametric_hidden_dims"), list):
        overrides["parametric_hidden_dims"] = tuple(overrides["parametric_hidden_dims"])
    if args.layout:
        overrides["vis_method"] = args.layout[0] if len(args.layout) == 1 else tuple(args.layout)
    base = base_default.replace(**overrides)
    try:
        validate_parametric_config(base)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    for condition in args.conditions:
        for seed in selected_seeds:
            result = run_once(
                base.replace(seed=seed, device=args.device),
                condition,
                data_root=args.data_root,
                output_root=args.output_root,
                decoder_k=args.decoder_k,
                decoder_metric=args.decoder_metric,
                velocity_sigma_ms=args.velocity_sigma_ms,
                bin_width_ms=args.bin_width_ms,
                evaluate_only=args.evaluate_only,
                skip_complete=args.skip_complete,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                result["split"] = {
                    key: value for key, value in result["split"].items() if key not in ("train_trial_ids", "test_trial_ids")
                }
                result["split"]["train_trial_range"] = [0, result["split"]["boundary"] - 1]
                result["split"]["test_trial_range"] = [
                    result["split"]["boundary"],
                    sum(result["split"]["train_direction_counts"])
                    + sum(result["split"]["test_direction_counts"])
                    - 1,
                ]
            else:
                result = dict(
                    condition=condition,
                    seed=seed,
                    status=result["status"],
                    output=str(args.output_root / condition / f"seed_{seed}"),
                )
            print(json.dumps(result, indent=2, allow_nan=False))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


COLORMAPS = ("YlOrRd", "YlGnBu")
CONDITION_COLORS = ("#D55E00", "#0072B2")
# Direction IDs 0..7 (0, 45, ..., 315 degrees), Active then Passive.
DIRECTION_COLORS = (
    ("#9E1B24", "#D93829", "#F26B21", "#F59E1D", "#E8C52A", "#C9597A", "#8C3F23", "#F79489"),
    ("#0D4A85", "#1E78C8", "#38A6E8", "#148C82", "#26B893", "#4E54B5", "#7B68D9", "#8CC5E3"),
)
def load_pooled_trials(data_dir: Path):
    """Concatenate complete trials; channel identity/order must match upstream."""
    data, directions, condition, original_ids = [], [], [], []
    for code, name in enumerate(CONDITIONS):
        trials, labels = load_monkey_trials(data_dir, name)
        if data and trials.shape[1:] != data[0].shape[1:]:
            raise ValueError("Active/Passive must have identical time and channel dimensions.")
        data.append(trials)
        directions.append(labels)
        condition.append(torch.full((len(trials),), code, dtype=torch.long))
        original_ids.append(torch.arange(len(trials)))
    labels = torch.cat(directions)
    metadata = dict(
        condition=torch.cat(condition),
        direction=labels.clone(),
        original_trial_id=torch.cat(original_ids),
        pooled_trial_id=torch.arange(len(labels)),
    )
    return torch.cat(data), labels, metadata


def plot_pooled_embedding(
    points,
    metadata,
    output_dir,
    filename,
    *,
    view,
    seed=123,
    final=True,
    title="Pooled",
    limits=None,
    time_range=None,
):
    """All points, shared limits; overlay plus separate condition panels."""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize, to_rgba
    from matplotlib.lines import Line2D

    def array(value):
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    xy = array(points)
    condition = array(metadata["condition"])
    direction = array(metadata["direction"])
    times = array(metadata["centers"])
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not len(xy)
        or not np.isfinite(xy).all()
        or any(values.shape != (len(xy),) for values in (condition, direction, times))
        or not np.isin(condition, (0, 1)).all()
        or not np.isin(direction, np.arange(8)).all()
        or not np.isfinite(times).all()
    ):
        raise ValueError("Finite coordinates and aligned condition/direction/time metadata required.")
    if view not in ("condition", "direction", "time"):
        raise ValueError(f"Unknown coloring: {view}")
    palettes = [ListedColormap(plt.get_cmap(name)(np.linspace(0.35, 0.95, 256))) for name in COLORMAPS]
    norm = Normalize(*(time_range if time_range is not None else (float(times.min()), float(times.max()))))
    colors = np.empty((len(xy), 4))
    for code in (0, 1):
        mask = condition == code
        if view == "direction":
            categorical = np.asarray([to_rgba(color) for color in DIRECTION_COLORS[code]])
            colors[mask] = categorical[direction[mask].astype(np.int64)]
        elif view == "condition":
            colors[mask] = to_rgba(CONDITION_COLORS[code])
        else:
            colors[mask] = palettes[code](norm(times[mask]))
    order = np.random.default_rng(seed).permutation(len(xy))
    low, high = limits if limits is not None else (xy.min(axis=0), xy.max(axis=0))
    span = max(float((high - low).max()), 1e-6)
    middle = (low + high) / 2
    with mpl.rc_context(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"}
    ):
        fig = plt.figure(figsize=(12, 4.9))
        axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
        fig.subplots_adjust(
            left=0.045,
            right=0.77 if view == "direction" else 0.99,
            bottom=0.27,
            top=0.84,
            wspace=0.12,
        )
        fig.suptitle(f"{title} | {view.capitalize()}", y=0.97)
        for ax, code, name in zip(axes, (None, 0, 1), ("Pooled", "Active", "Passive")):
            indices = order if code is None else order[condition[order] == code]
            split = array(metadata["split"]) if "split" in metadata else np.zeros(len(xy), dtype=int)
            for split_id, marker in ((0, "o"), (1, "^")):
                selected = indices[split[indices] == split_id]
                ax.scatter(
                    *xy[selected].T,
                    c=colors[selected],
                    s=2,
                    alpha=0.65,
                    marker=marker,
                    linewidths=0,
                    rasterized=True,
                )
            ax.set_title(f"{name} (n={len(indices):,} windows)", fontsize=9)
            ax.set_xlim(middle[0] - span * 0.53, middle[0] + span * 0.53)
            ax.set_ylim(middle[1] - span * 0.53, middle[1] + span * 0.53)
            ax.set_xlabel("Dimension 1")
            ax.set_ylabel("Dimension 2")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="box")
        if view == "condition":
            handles = [
                Line2D([], [], marker="o", linestyle="", color=CONDITION_COLORS[c], label=name.capitalize())
                for c, name in enumerate(CONDITIONS)
            ]
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.08), ncol=2, frameon=False)
        elif view == "direction":
            handles = [
                Line2D([], [], marker="o", linestyle="", color=color, label=f"{name.capitalize()} {d * 45}°", markersize=5)
                for name, palette in zip(CONDITIONS, DIRECTION_COLORS)
                for d, color in enumerate(palette)
            ]
            fig.legend(
                handles=handles,
                title="Direction by condition",
                loc="center right",
                bbox_to_anchor=(0.995, 0.5),
                ncol=2,
                frameon=False,
                columnspacing=0.8,
                handletextpad=0.4,
            )
        else:
            for code, name in enumerate(CONDITIONS):
                cax = fig.add_axes([0.12 + code * 0.47, 0.12, 0.32, 0.025])
                colorbar = fig.colorbar(
                    mpl.cm.ScalarMappable(norm=norm, cmap=palettes[code]),
                    cax=cax,
                    orientation="horizontal",
                )
                colorbar.set_label(f"{name.capitalize()}: window center (bin)")
        footer = "Identical coordinates and limits in all panels; all windows shown."
        if "split" in metadata:
            footer += " Train: circles; test: triangles."
        fig.text(0.5, 0.015, footer, ha="center", fontsize=7)
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = Path(filename).stem + f"_by_{view}"
        try:
            for extension in (("png", "pdf") if final else ("png",)):
                fig.savefig(directory / f"{stem}.{extension}", dpi=300)
        finally:
            plt.close(fig)


def final_plot_views(stage, split):
    if stage == "latent" and split == "train":
        return ("direction", "time")
    return ("condition", "direction", "time")


class PooledTimeTrinity(TimeTrinity):
    """Keep the training algorithm unchanged; specialize visualization only."""

    def _plot_landmark_diffusion_layouts(self, cfg):
        # A centroid can mix both conditions, so it has no unique condition ID.
        self.logger.info("Pooled: omit condition-ambiguous landmark previews; plot all window coordinates.")

    def _plot_layout_embedding(
        self,
        points,
        labels,
        output_dir,
        *,
        cfg,
        stage,
        filename,
        epoch=None,
        label_metadata=None,
    ):
        if cfg.verbose < 2:
            return
        is_test = filename.startswith("latent_test")
        if epoch is None:
            views = final_plot_views(stage, "test" if is_test else "train")
        else:
            if stage != "latent" or not cfg.layout_snapshot_every or epoch <= 0 or epoch % cfg.layout_snapshot_every:
                return
            views = ("direction",)
        metadata = self.test_window_metadata if is_test else self.train_window_metadata
        if len(points) != len(metadata.get("condition", [])):
            raise ValueError("Pooled coordinates must align with prepared windows.")
        for view in views:
            plot_pooled_embedding(
                points,
                metadata,
                output_dir,
                filename,
                view=view,
                seed=cfg.seed,
                final=epoch is None,
                title=f"{stage.capitalize()} {cfg.vis_method}" + (f" | epoch {epoch}" if epoch is not None else ""),
            )


def trial_split(directions, mode):
    if mode == "pooled":
        return torch.arange(len(directions)), torch.empty(0, dtype=torch.long)
    if mode != "eval_1":
        raise ValueError(f"Unknown mode: {mode}")
    train = torch.where(directions % 2 == 0)[0]
    test = torch.where(directions % 2 == 1)[0]
    if not len(train) or not len(test):
        raise ValueError("eval_1 requires both training and testing directions.")
    return train, test


def window_arrays(metadata):
    arrays = {
        key: metadata[key].detach().cpu().numpy()
        for key in (
            "condition",
            "direction",
            "original_trial_id",
            "pooled_trial_id",
            "starts",
            "centers",
            "ends",
            "split",
        )
    }
    arrays["trial_index"] = arrays["pooled_trial_id"]
    arrays["time_index"] = arrays["centers"]
    return arrays


@torch.no_grad()
def project_diffusion_queries(trainer, config):
    """Barycentric extension through the frozen training graph membership map."""
    references = trainer.centroids if trainer.m_sc is not None else trainer.kernel_features
    if trainer.m_sc is None:
        coordinates = trainer.diffusion_layouts
    else:
        reverse = trainer.m_sc.transpose(0, 1)
        mass = trainer._apply_membership_map(reverse, references.new_ones((len(trainer.train_windows_data), 1)))
        if (mass <= 0).any():
            raise ValueError("Cannot extend a layout with unoccupied training landmarks.")
        coordinates = {
            method: trainer._apply_membership_map(reverse, xy) / mass
            for method, xy in trainer.diffusion_layouts.items()
        }
    from geotrinity.utils.kernels import compute_markov_with_clusters

    result = {method: [] for method in coordinates}
    k = min(config.neighbor_k, len(references))
    for windows in trainer.test_windows_data.split(config.resolved_eval_batch_size):
        features = windows.flatten(1)
        if trainer.pca_components is not None:
            features = (features - trainer.pca_mean) @ trainer.pca_components
        membership = compute_markov_with_clusters(
            features, references, k_neighbors=k, delta=config.kernel_delta,
        )
        for method, xy in coordinates.items():
            result[method].append(trainer._apply_membership_map(membership, xy))
    return {method: torch.cat(parts) for method, parts in result.items()}


def export_eval_views(train, test, train_metadata, test_metadata, config, stage):
    if config.verbose < 2:
        return
    for method in train:
        combined = torch.cat((train[method], test[method])).detach().cpu()
        limits = (combined.numpy().min(0), combined.numpy().max(0))
        joined = {
            key: torch.cat((train_metadata[key].cpu(), test_metadata[key].cpu()))
            for key in ("condition", "direction", "centers", "split")
        }
        time_range = (float(joined["centers"].min()), float(joined["centers"].max()))
        for name, points, metadata in (
            ("train", train[method], train_metadata),
            ("test", test[method], test_metadata),
            ("combined", combined, joined),
        ):
            for view in final_plot_views(stage, name):
                plot_pooled_embedding(
                    points,
                    metadata,
                    Path(config.output_dir) / method,
                    f"{stage}_{name}.png",
                    view=view,
                    seed=config.seed,
                    limits=limits,
                    time_range=time_range,
                    title=f"{stage.capitalize()} {method} | {name}",
                )


def run_pooled(config, data_dir: Path, folder: Path, mode="pooled"):
    validate_pipeline_stages(config)
    if config.vis_dim != 2:
        raise ValueError("Pooled trials support 2D layouts only.")
    if mode == "eval_1" and not (config.use_transformer_train and config.use_latent_layout):
        raise ValueError("eval_1 requires encoder training and latent layouts.")
    trials, directions, metadata = load_pooled_trials(data_dir)
    train_ids, test_ids = trial_split(directions, mode)
    train, test = trials[train_ids], trials[test_ids]
    train_metadata = {key: value[train_ids] for key, value in metadata.items()}
    test_metadata = {key: value[test_ids] for key, value in metadata.items()}
    train_metadata["split"] = torch.zeros(len(train_ids), dtype=torch.long)
    test_metadata["split"] = torch.ones(len(test_ids), dtype=torch.long)
    preprocessing = {"standardize": STANDARDIZE}
    if STANDARDIZE:
        mean = train.mean((0, 1), keepdim=True)
        std = train.std((0, 1), keepdim=True, unbiased=False).clamp_min(1e-8)
        train, test = (train - mean) / std, (test - mean) / std
        preprocessing.update(mean=mean, std=std)
    split = dict(
        mode=mode,
        train_directions=sorted(directions[train_ids].unique().tolist()),
        test_directions=sorted(directions[test_ids].unique().tolist()),
        train_trial_ids=train_ids.tolist(),
        test_trial_ids=test_ids.tolist(),
    )
    write_json(folder / "split.json", dict(split, trials={key: value.tolist() for key, value in metadata.items()}))
    if STANDARDIZE:
        np.savez(folder / "preprocessing.npz", mean=mean.numpy(), std=std.numpy())
    trainer = PooledTimeTrinity(
        train_data=train,
        train_labels=directions[train_ids],
        test_data=test if len(test_ids) else None,
        test_labels=directions[test_ids] if len(test_ids) else None,
        config=config,
    )
    trainer.prepare_delay_diffusion_space(
        config=config,
        metadata=train_metadata,
        test_metadata=test_metadata if len(test_ids) else None,
        go_cue=0,
    )
    arrays = window_arrays(trainer.train_window_metadata)
    test_arrays = window_arrays(trainer.test_window_metadata) if len(test_ids) else {}
    artifacts = dict(split=split, preprocessing=preprocessing)
    if config.use_diffusion_layout:
        trainer.fit_diffusion_layout(vis_dim=2)
        for method, points in trainer.diffusion_layouts.items():
            arrays[f"diffusion_{method}"] = points.detach().cpu().numpy()
        if len(test_ids):
            projected = project_diffusion_queries(trainer, config)
            for method, points in projected.items():
                test_arrays[f"diffusion_{method}"] = points.cpu().numpy()
            export_eval_views(
                trainer.diffusion_layouts,
                projected,
                trainer.train_window_metadata,
                trainer.test_window_metadata,
                config,
                "diffusion",
            )
    trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="diffusion")
    if config.use_transformer_train:
        trainer.train_transformer()
        latent = trainer.encode(trainer.train_windows_data)
        arrays["latent"] = latent.detach().cpu().numpy()
        artifacts["latent"] = {"train_latent": latent}
        if len(test_ids):
            test_latent = trainer.encode(trainer.test_windows_data)
            test_arrays["latent"] = test_latent.detach().cpu().numpy()
            artifacts["latent"]["test_latent"] = test_latent
        trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="encoder")
    if config.use_latent_layout:
        trainer.fit_latent_layout(latent, vis_dim=2, color_by="input")
        for method, points in trainer.latent_layouts.items():
            arrays[f"latent_{method}"] = points.detach().cpu().numpy()
        if len(test_ids):
            projected = trainer.transform_latent_layout(test_latent, config=config.replace(verbose=0), color_by="input")
            if not isinstance(projected, dict):
                projected = {next(iter(trainer.latent_layouts)): projected}
            for method, points in projected.items():
                test_arrays[f"latent_{method}"] = points.detach().cpu().numpy()
            export_eval_views(
                trainer.latent_layouts,
                projected,
                trainer.train_window_metadata,
                trainer.test_window_metadata,
                config,
                "latent",
            )
        trainer.save(str(folder / "geotrinity.pt"), artifacts=artifacts, stage="latent-layout")
    output = (
        arrays
        if not len(test_ids)
        else {**{f"train_{key}": value for key, value in arrays.items()}, **{f"test_{key}": value for key, value in test_arrays.items()}}
    )
    np.savez_compressed(folder / "embeddings.npz", **output)
    return {
        "trials": len(trials),
        "windows": len(arrays["condition"]),
        "train_trials": len(train_ids),
        "test_trials": len(test_ids),
        "test_windows": len(test_arrays.get("condition", [])),
        "condition_trial_counts": {name: int((metadata["condition"] == c).sum()) for c, name in enumerate(CONDITIONS)},
        "condition_direction_trial_counts": {
            name: {str(d): int(((metadata["condition"] == c) & (directions == d)).sum()) for d in range(8)}
            for c, name in enumerate(CONDITIONS)
        },
    }


def run_pooled_cli(argv=None, *, default_config=None, data_root=DATA_ROOT, seeds=SEEDS, mode="pooled"):
    base_default = default_config or POOLED_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(data_root))
    parser.add_argument("--output-root", type=Path, default=Path(base_default.output_dir))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
    parser.add_argument("--mode", choices=("pooled", "eval_1"), default=mode)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=base_default.device)
    parser.add_argument("--config-json", type=Path)
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate pooled data and print configuration without training.")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Unique nonnegative 32-bit seeds required.")
    overrides = json.loads(args.config_json.read_text()) if args.config_json else {}
    if {"data_root", "output_dir", "seed", "device", "vis_dim"} & overrides.keys():
        parser.error("Use CLI arguments for paths/seed/device; all layouts are 2D.")
    base = base_default.replace(**overrides)
    validate_pipeline_stages(base)
    if args.mode == "eval_1" and not (base.use_transformer_train and base.use_latent_layout):
        parser.error("eval_1 requires encoder training and latent layouts.")
    trials, labels, metadata = load_pooled_trials(args.data_root)
    train_ids, test_ids = trial_split(labels, args.mode)
    print(
        f"[INFO] pooled={tuple(trials.shape)}; counts="
        + str({name: int((metadata["condition"] == c).sum()) for c, name in enumerate(CONDITIONS)})
    )
    split_counts = dict(train_trials=len(train_ids), test_trials=len(test_ids))
    print(f"[INFO] mode={args.mode}; split={split_counts}")
    del trials, labels, metadata
    sources = {
        f"{kind}_{name}": sha256(args.data_root / f"{kind}_{name}{suffix}.npy")
        for name in CONDITIONS
        for kind, suffix in (("spike", ""), ("label", "_ang"))
    }
    project = ROOT.resolve()
    implementation_paths = [
        Path(__file__).resolve(),
    ]
    implementation_paths.extend((project / "src" / "geotrinity").rglob("*.py"))
    implementation = {
        str(path.resolve().relative_to(project)): sha256(path)
        for path in implementation_paths
        if not path.is_symlink()
    }
    for seed in args.seeds:
        parent = args.output_root / "geotrinity" / "pooled_trials"
        folder = (parent / "eval_1" if args.mode == "eval_1" else parent) / f"seed_{seed}"
        cfg = base.replace(
            seed=seed,
            device=args.device,
            output_dir=str(folder),
            vis_dim=2,
        )
        signature = json.loads(
            json.dumps(
                dict(
                    config=asdict(cfg),
                    data=sources,
                    implementation=implementation,
                    standardize=STANDARDIZE,
                    averaged=False,
                    mode=args.mode,
                    split=dict(train_trial_ids=train_ids.tolist(), test_trial_ids=test_ids.tolist(), **split_counts),
                    diffusion_test_projection="training membership barycentric coordinate extension",
                    condition_map={"0": "active", "1": "passive"},
                    colormaps=COLORMAPS,
                    direction_colors=DIRECTION_COLORS,
                    condition_colors=CONDITION_COLORS,
                    channel_contract="Same neuron identities and channel order required upstream.",
                    layout_dimensions=dict(
                        diffusion=[2] if cfg.use_diffusion_layout else [],
                        latent=[2] if cfg.use_latent_layout else [],
                    ),
                )
            )
        )
        if args.dry_run:
            print(json.dumps(dict(output=str(folder), **signature), indent=2))
            continue
        manifest = folder / "run.json"
        if folder.exists():
            previous = json.loads(manifest.read_text()) if manifest.is_file() else {}
            if (
                args.skip_complete
                and previous.get("status") == "complete"
                and previous.get("signature") == signature
                and previous.get("files_sha256")
                and all((folder / name).is_file() and sha256(folder / name) == digest for name, digest in previous["files_sha256"].items())
            ):
                continue
            raise FileExistsError(f"Existing or mismatched run: {folder}; choose another output root.")
        folder.mkdir(parents=True)
        write_json(manifest, dict(status="running", signature=signature))
        started = time.perf_counter()
        seed_everything(seed, deterministic=True)
        try:
            counts = run_pooled(cfg, args.data_root, folder, mode=args.mode)
            names = ["geotrinity.pt", "embeddings.npz", "split.json"]
            if STANDARDIZE:
                names.append("preprocessing.npz")
            hashes = {name: sha256(folder / name) for name in names}
            write_json(
                manifest,
                dict(
                    status="complete",
                    signature=signature,
                    **counts,
                    elapsed_seconds=time.perf_counter() - started,
                    files_sha256=hashes,
                ),
            )
        except Exception as error:
            write_json(manifest, dict(status="failed", signature=signature, error=str(error)))
            raise


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    tasks = {
        "individual": lambda rest: run_trials_cli(rest, task="individual"),
        "averaged": lambda rest: run_trials_cli(rest, task="averaged"),
        "pooled": run_pooled_cli,
        "trial-embedding": run_trial_as_sample_cli,
        "eval": run_eval_cli,
    }
    if not args or args[0] in ("-h", "--help"):
        print("usage: python monkey_analysis/run_train.py <individual|averaged|pooled|trial-embedding|eval> [args...]")
        return
    task, rest = args[0], args[1:]
    if task not in tasks:
        print(f"Unknown training task: {task}", file=sys.stderr)
        raise SystemExit(2)
    tasks[task](rest)


if __name__ == "__main__":
    main()
