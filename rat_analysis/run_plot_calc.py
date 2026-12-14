"""Unified Rat analysis I/O and calculation runner.

All tasks default to `--methods geotrinity` and write outputs to `results/rat/figures/calc/`.
Pass `--methods all` when generating multi-method comparison tables for plotting.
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
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import re
import shutil
import tempfile
from types import SimpleNamespace

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from geotrinity.report.evaluation import (
    evaluate_activity_radius_correlation,
    evaluate_linear_alignment,
    evaluate_neighborhood_preservation,
    evaluate_template_geometry,
    fit_standardized_ridge as ridge_fit,
    lag_shifted_distance_rsa,
    position_error_metrics,
    safe_correlation,
)
from geotrinity.report.export import update_marked_markdown_section
from geotrinity.utils.timeseries import savgol_filter
# =============================================================================
# Shared I/O and Constants
# =============================================================================


SEEDS = (123, 456, 789)
ROOT = Path(__file__).resolve().parents[1]
RATS = ("achilles", "buddy", "cicero", "gatsby")
METHODS = ("cebra", "tphate", "marble", "bcne", "geotrinity")
EVAL_METHODS = ("cebra", "marble", "bcne", "geotrinity")

def resolve_methods(requested, available=METHODS, *, default=("geotrinity",)):
    """Resolve CLI --methods argument; defaults to ('geotrinity',) and expands 'all'."""
    if not requested:
        return list(default)
    if "all" in requested:
        return list(available)
    resolved = []
    for method in requested:
        if method not in available:
            raise ValueError(f"Unsupported method {method!r}; available: {', '.join(available)}")
        if method not in resolved:
            resolved.append(method)
    return resolved


def _add_methods_arg(parser, choices=METHODS):
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("all", *choices),
        default=["geotrinity"],
        help='Methods to evaluate (default: geotrinity; use "all" for full baseline comparison).',
    )
LABELS = ("position", "direction")
POSITION_BINS = 20
WINDOWS = {"achilles": 101, "buddy": 101, "cicero": 201, "gatsby": 101}
POLYORDER = 2
BLOCK_SIZE = 1000
TRUST_SAMPLES = 3000
TRUST_K = 30
CONTINUITY_SAMPLES = 1500
CONTINUITY_K = 15
REPORT_NAME = "rat_calc.md"
HEADER = "# Rat quantitative analysis\n"
CYCLE_MODEL_FILES = {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}
S9_PLOT_INPUTS = (
    "rat_cycle_structure_seed_metrics.csv",
    "rat_eval_position_mae_bins.csv",
    "rat_cycle_metrics_protocol.json",
)


def write_json(path, value):
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_column_csv(path, columns):
    names = list(columns)
    arrays = [np.asarray(columns[name]) for name in names]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("CSV columns must have equal lengths")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(zip(*arrays, strict=True))


def write_comparison_csv(path, rows):
    if not rows:
        raise ValueError("Cannot export an empty comparison table")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(folder, name):
    with (Path(folder) / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_activity_trends(path):
    """Read the raw/SG/optional fitted series saved by the activity scripts."""
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    names = data.dtype.names or ()
    smooth = [name for name in names if name.startswith("sg_")]
    required = ["timepoint", "mean_activity", *smooth]
    if not {"timepoint", "mean_activity"} <= set(names) or len(smooth) != 1 or len(data) < 2:
        raise ValueError("Activity CSV requires timepoint, mean_activity and one saved sg_<window> column")
    if "linear_trend" in names:
        required.append("linear_trend")
    if not all(np.isfinite(data[name]).all() for name in required):
        raise ValueError("Activity trends contain nonfinite values")
    if not np.all(np.diff(data["timepoint"]) == 1) or (data["mean_activity"] < 0).any():
        raise ValueError("Activity time bins must be consecutive and activity nonnegative")
    return data, smooth[0]


def read_embedding(path):
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    required = {"trial_index", "time_index", "window_start", "window_end", "embedding_1", "embedding_2", *LABELS}
    if not data.dtype.names or not required <= set(data.dtype.names) or not len(data):
        raise ValueError(f"Invalid embedding CSV: {path}")
    if not all(np.isfinite(data[key]).all() for key in required):
        raise ValueError(f"Nonfinite embedding data: {path}")
    indices = ["trial_index", "time_index", "window_start", "window_end"]
    for key in indices:
        if not (data[key] == data[key].astype(np.int64)).all():
            raise ValueError(f"Noninteger time indices: {path}")
    if len(np.unique(data["time_index"])) != len(data):
        raise ValueError(f"Duplicate source indices: {path}")
    if ((data["window_start"] > data["time_index"]).any()
            or (data["window_end"] < data["time_index"]).any()):
        raise ValueError(f"Source anchors outside context intervals: {path}")
    if not (data["trial_index"] == 0).all():
        raise ValueError(f"Continuous rat recordings require trial_index=0: {path}")
    if not np.isin(data["direction"], [0, 1]).all():
        raise ValueError(f"Invalid direction labels: {path}")
    return np.sort(data, order="time_index")


def run_folder(root, rat, method, mode, seed, *, geotrinity_root=None):
    root = Path(root)
    if method == "geotrinity":
        root = Path(geotrinity_root) if geotrinity_root is not None else root / "geotrinity"
        return root / rat / mode / f"seed_{seed}"
    return root / method / rat / mode / f"seed_{seed}"


def figure_directory(root, layout="lmds", role="main"):
    # Alternative layouts supplement the LMDS main figure, in the same flat folder.
    section = "supp" if layout != "lmds" or role in ("supp", "supplementary") else role
    return Path(root) / "figures" / section


def artifact_name(name, layout="lmds"):
    path = Path(name)
    suffix = "" if layout == "lmds" else f"_{layout}"
    return f"{path.stem}{suffix}{path.suffix}"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eval_embedding_path(run, method, split, layout="lmds"):
    folder = run["folder"] / layout if method == "geotrinity" else run["folder"]
    name = f"{split}_embedding.csv"
    prefixed = folder / f"{method}_{name}"
    return prefixed if method != "geotrinity" and prefixed.is_file() else folder / name


def load_run(root, rat, method, mode, seed, layout, *, geotrinity_root=None):
    folder = run_folder(root, rat, method, mode, seed, geotrinity_root=geotrinity_root)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = (rat, mode, seed)
    if (manifest["rat"], manifest["mode"], manifest["seed"]) != expected:
        raise ValueError(f"Run identity differs from directory: {folder}")
    if manifest["method"] != method or manifest["status"] != "complete":
        raise ValueError(f"Incomplete or misidentified run: {folder}")
    if manifest["position_unit"] != "m":
        raise ValueError("Comparison requires positions in metres")
    if manifest.get("schema_version") != 3:
        raise ValueError(f"Rat result requires schema_version=3: {folder}")
    tables = folder / layout if method == "geotrinity" else folder
    parts = {"full": "embedding.csv"} if mode == "full" else {
        "train": "train_embedding.csv",
        "test": "test_embedding.csv",
    }
    result = {}
    for part, filename in parts.items():
        if method != "geotrinity":
            prefixed = f"{method}_{filename}"
            if (tables / prefixed).is_file():
                filename = prefixed
        table = read_embedding(tables / filename)
        if method == "geotrinity":
            if not np.array_equal(
                    table["time_index"],
                    (table["window_start"].astype(np.int64) + table["window_end"].astype(np.int64)) // 2):
                raise ValueError(f"Center-label metadata disagrees with embedding: {tables / filename}")
        lower = manifest["split_index"] if part == "test" else 0
        upper = manifest["split_index"] if part == "train" else manifest["raw_samples"]
        if table["window_start"].min() < lower or table["window_end"].max() >= upper:
            raise ValueError(f"Context crosses split/recording boundary: {tables / filename}")
        result[part] = table
    return {"folder": folder, "manifest": manifest, **result}


def align_tables(tables):
    """Intersect time anchors and verify physical labels on the selected support."""
    def indices(table):
        values = table["time_index"].astype(np.int64)
        if len(np.unique(values)) != len(values) or (np.diff(values) <= 0).any():
            raise ValueError("Target indices must be strictly increasing")
        return values

    all_indices = [indices(table) for table in tables]
    common = all_indices[0]
    for values in all_indices[1:]:
        common = np.intersect1d(common, values)
    if not len(common):
        raise ValueError("No common source indices across requested runs")
    aligned = [table[np.searchsorted(values, common)] for table, values in zip(tables, all_indices)]
    for table in aligned[1:]:
        if not np.allclose(table["position"], aligned[0]["position"], rtol=0, atol=1e-6):
            raise ValueError("Position labels disagree at common source indices")
        if not np.array_equal(table["direction"], aligned[0]["direction"]):
            raise ValueError("Direction labels disagree at common source indices")
    return common, aligned


def update_report_section(path, key, content):
    """Replace one marked section while retaining all other analysis sections."""
    if not re.fullmatch(r"[a-z0-9_]+", key):
        raise ValueError(f"Invalid report section key: {key}")
    return update_marked_markdown_section(
        path,
        namespace="rat-calc",
        key=key,
        content=content,
        default_header=HEADER,
        nest_headings=True,
        reject_symlink=True,
    )


def stage_report_section(staging, destination, key, content):
    """Stage an update based on the current report without touching it prematurely."""
    source = Path(destination) / REPORT_NAME
    staged = Path(staging) / REPORT_NAME
    if source.is_symlink():
        raise ValueError(f"Refusing symlink report: {source}")
    if source.exists() and not staged.exists():
        staged.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return update_report_section(staged, key, content)


def array_fingerprint(archive):
    digest = hashlib.sha256()
    for key in ("spikes", "position"):
        array = np.ascontiguousarray(archive[key])
        digest.update(str((key, array.shape, str(array.dtype))).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def load_rat_data(path):
    archive = joblib.load(path)
    if not isinstance(archive, dict) or not {"spikes", "position"} <= archive.keys():
        raise ValueError("Rat archive requires spikes and position arrays")
    x, y = np.asarray(archive["spikes"]), np.asarray(archive["position"])
    if x.ndim != 2 or y.ndim != 2 or y.shape[1] < 3 or len(x) != len(y):
        raise ValueError("Expected aligned (time, neuron) and (time, position/right/left) arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any():
        raise ValueError("Rat data must be finite, with nonnegative activity")
    directions = y[:, 1:3]
    if not np.isin(directions, [0, 1]).all() or not (directions.sum(1) == 1).all():
        raise ValueError("Rightward/leftward columns must be mutually exclusive binary labels")
    return {"spikes": np.ascontiguousarray(x), "position": np.ascontiguousarray(y)}


def fingerprint(x, labels):
    digest = hashlib.sha256()
    for key, values in (("spikes", x), ("position", labels)):
        array = np.ascontiguousarray(values)
        digest.update(str((key, array.shape, str(array.dtype))).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def load_raw(path):
    archive = joblib.load(path)
    x, labels = np.asarray(archive["spikes"]), np.asarray(archive["position"])
    if (x.ndim != 2 or not x.size or labels.ndim != 2 or labels.shape[1] < 3
            or len(labels) != len(x) or len(x) < 10):
        raise ValueError(f"Invalid rat archive shapes: {path}")
    if not np.isfinite(x).all() or not np.isfinite(labels).all() or (x < 0).any():
        raise ValueError("Activity/labels must be finite; activity must be nonnegative")
    if not np.isin(labels[:, 1:3], [0, 1]).all() or not (labels[:, 1:3].sum(1) == 1).all():
        raise ValueError("Direction labels must be mutually exclusive binary columns")
    return x, labels, fingerprint(x, labels)


def load_latent(run):
    """Memory-map large checkpoint tensors, align latent rows by saved metadata."""
    import torch

    path = run["folder"] / "geotrinity.pt"
    from geotrinity.utils.checkpoint import torch_load_checkpoint
    checkpoint = torch_load_checkpoint(path, map_location="cpu", mmap=True)
    metadata = checkpoint["train_window_metadata"]
    starts = np.asarray(metadata["starts"].cpu(), dtype=np.int64)
    ends = np.asarray(metadata["ends"].cpu(), dtype=np.int64)
    times = (starts + ends) // 2
    latent = checkpoint["artifacts"]["latent"]["train_latent"].detach().cpu().numpy()
    table = run["full"]
    if (latent.ndim != 2 or latent.shape[1] < 1 or len(latent) != len(times) or not np.isfinite(latent).all()
            or len(np.unique(times)) != len(times)):
        raise ValueError(f"Invalid latent artifact: {path}")
    order = np.argsort(times)
    if (not np.array_equal(times[order], table["time_index"])
            or not np.array_equal(starts[order], table["window_start"])
            or not np.array_equal(ends[order], table["window_end"])):
        raise ValueError(f"Checkpoint metadata and embedding source indices differ: {path}")
    return latent[order]


def publish_outputs(staging, destination, previous_files):
    """Preserve unrelated files; publish the complete manifest last."""
    new_files = {p.relative_to(staging) for p in staging.rglob("*") if p.is_file()}
    previous_files = {Path(name) for name in previous_files}
    root = destination.resolve()
    for relative in new_files | previous_files:
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in calc output manifest")
        target = destination / relative
        if not target.resolve().is_relative_to(root) or target.is_symlink():
            raise ValueError(f"Refusing to overwrite a symlink/outside output: {target}")
        if target.exists() and (not target.is_file() or relative not in previous_files):
            raise FileExistsError(f"Unmanaged output collision: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for relative in sorted(new_files - {Path("manifest.json")}):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        (staging / relative).replace(target)
    for relative in previous_files - new_files:
        (destination / relative).unlink(missing_ok=True)
    (staging / "manifest.json").replace(destination / "manifest.json")


def merge_seed_csv(paths, destination):
    """Stream seed files into a single table without duplicate headers."""
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer, header = None, None
        for path in paths:
            with Path(path).open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if writer is None:
                    header = reader.fieldnames
                    writer = csv.DictWriter(output, header)
                    writer.writeheader()
                elif reader.fieldnames != header:
                    raise ValueError(f"Incompatible seed CSV: {path}")
                writer.writerows(reader)
    temporary.replace(destination)


def register_calculation_files(calc, names):
    path = Path(calc) / "manifest.json"
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["files"] = sorted(set(meta.get("files", [])) | set(names))
        write_json(path, meta)


def cycle_tables_readiness(folder):
    folder = Path(folder)
    missing = [str(folder / name) for name in S9_PLOT_INPUTS if not (folder / name).is_file()]
    return dict(ready=not missing, missing=missing)


def s9_readiness(folder):
    folder = Path(folder)
    required = (*S9_PLOT_INPUTS, "rat_eval_decoding_seed_metrics.csv")
    missing = [str(folder / name) for name in required if not (folder / name).is_file()]
    return dict(ready=not missing, missing=missing)


# =============================================================================
# Geometry, Activity, and Cycle Calculations
# =============================================================================


def windows_inside(table, lower, upper):
    return (table["window_start"] >= lower) & (table["window_end"] < upper)


def ratio(late, early):
    return float(late / early) if early is not None and late is not None and early != 0 else None


def block_moments(values, times, block_bins, origin):
    ids = (times - origin) // block_bins
    groups = [values[ids == group].astype(np.float64) for group in np.unique(ids)]
    return (
        np.array([len(group) for group in groups]),
        np.stack([group.sum(0) for group in groups]),
        np.array([np.sum(group**2) for group in groups]),
    )


def sampled_value(moments, draws, metric):
    counts, sums, squares = moments
    count = counts[draws].sum()
    mean = sums[draws].sum(0) / count
    if metric == "mean_activity":
        return float(mean.mean())
    return float(np.sqrt(max(0.0, squares[draws].sum() / count - mean @ mean)))


def bootstrap_ratio(early, late, early_times, late_times, metric, args, rng):
    moments = [
        block_moments(values, times, args.block_bins, origin)
        for values, times, origin in ((early, early_times, getattr(args, "_reference_start", 0)), (late, late_times, args._half))
    ]
    sizes = [len(item[0]) for item in moments]
    base = dict(
        unit="raw_time_block",
        block_bins=args.block_bins,
        n_early_units=sizes[0],
        n_late_units=sizes[1],
        repetitions=args.bootstrap,
        interval="percentile_95_conditional",
    )
    if min(sizes) < args.min_units or args.bootstrap == 0:
        return {**base, "status": "insufficient_units" if args.bootstrap else "disabled", "ci_low": None, "ci_high": None}
    results = []
    for _ in range(args.bootstrap):
        values = [sampled_value(item, rng.integers(0, count, count), metric) for item, count in zip(moments, sizes)]
        value = ratio(values[1], values[0])
        if value is not None:
            results.append(value)
    if len(results) < 0.9 * args.bootstrap:
        return {**base, "status": "degenerate_resamples", "ci_low": None, "ci_high": None}
    lower, upper = np.quantile(results, [0.025, 0.975])
    return {**base, "status": "ok", "ci_low": float(lower), "ci_high": float(upper)}


def activity_slope(activity, times):
    time = np.asarray(times, dtype=float) / 1000
    centered = time - time.mean()
    denominator = centered @ centered
    return float(centered @ (activity - activity.mean()) / denominator) if denominator > 0 else None


def bootstrap_slope(activity, args, rng, times=None):
    """Cluster-pairs resampling of original contiguous blocks with their times."""
    raw_time = np.arange(len(activity), dtype=float) if times is None else np.asarray(times, dtype=float)
    time = raw_time / 1000
    units = []
    block_ids = ((raw_time - raw_time[0]) // args.block_bins).astype(int)
    for block in np.unique(block_ids):
        selected = block_ids == block
        t, y = time[selected], np.asarray(activity)[selected]
        units.append([len(t), t.sum(), y.sum(), t @ t, t @ y])
    units = np.asarray(units)
    base = dict(
        unit="raw_time_block_pairs",
        block_bins=args.block_bins,
        n_units=len(units),
        repetitions=args.bootstrap,
        interval="percentile_95_conditional",
    )
    if len(units) < args.min_units or args.bootstrap == 0:
        return {**base, "status": "disabled" if not args.bootstrap else "insufficient_units", "ci_low": None, "ci_high": None}
    estimates = []
    for _ in range(args.bootstrap):
        count, sx, sy, sxx, sxy = units[rng.integers(0, len(units), len(units))].sum(0)
        denominator = sxx - sx * sx / count
        if denominator > 0:
            estimates.append((sxy - sx * sy / count) / denominator)
    if len(estimates) < 0.9 * args.bootstrap:
        return {**base, "status": "degenerate_resamples", "ci_low": None, "ci_high": None}
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {**base, "status": "ok", "ci_low": float(lower), "ci_high": float(upper)}


def consistency_stat(activity, radius, times, mode):
    """Spearman association; detrending is recomputed in each resample."""
    from scipy.stats import rankdata

    a, r, t = (np.asarray(v, dtype=float) for v in (activity, radius, times))
    if mode == "detrended":
        design = np.column_stack([np.ones(len(t)), t - t.mean()])
        a = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
        r = r - design @ np.linalg.lstsq(design, r, rcond=None)[0]
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(r) < 1e-12:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(r))[0, 1])


CYCLE_DIRECTIONS = (0, 1)


def behavior_strata(labels, position_bins=20, speed_bins=3, reference_start=0, reference_stop=None):
    position = labels[:, 0]
    retained_position = position[reference_start:reference_stop]
    span = float(np.ptp(retained_position))
    if span <= 0:
        raise ValueError("Track position must vary")
    # Backward difference does not consult future behavior; units are m/raw bin.
    speed = np.abs(np.diff(position, prepend=position[0]))
    position_id = np.clip(((position - retained_position.min()) / span * position_bins).astype(int), 0, position_bins - 1)
    boundaries = np.unique(np.quantile(speed[reference_start:reference_stop], np.linspace(0, 1, speed_bins + 1)[1:-1]))
    speed_id = np.searchsorted(boundaries, speed, side="right")
    strata = (position_id * 2 + labels[:, 1].astype(int)) * (len(boundaries) + 1) + speed_id
    return strata, speed, boundaries


def match_groups(groups, strata, rng, min_samples=30, min_coverage=0.0, audit=None, context=""):
    """Equal counts in every shared stratum; no duplication, fixed original indices."""
    audit = audit if audit is not None else []
    support = set(np.unique(strata[groups[0]])) if groups else set()
    for group in groups[1:]:
        support &= set(np.unique(strata[group]))
    selected = [[] for _ in groups]
    for value in sorted(support):
        pools = [group[strata[group] == value] for group in groups]
        count = min(map(len, pools))
        for output, pool in zip(selected, pools):
            output.extend(rng.choice(pool, count, replace=False).tolist())
    selected = [np.sort(np.asarray(group, dtype=np.int64)) for group in selected]
    okay = bool(selected) and all(
        len(new) >= min_samples and len(new) / max(1, len(old)) >= min_coverage
        for old, new in zip(groups, selected)
    )
    for index, (old, new) in enumerate(zip(groups, selected)):
        audit.append(
            dict(
                context=context,
                group=index,
                original_samples=len(old),
                common_support_samples=len(new),
                retained_samples=len(new) if okay else 0,
                retained_fraction=len(new) / max(1, len(old)),
                shared_strata=len(support),
                status="ok" if okay else "insufficient_behavior_coverage",
                excluded_samples=len(old) - (len(new) if okay else 0),
            )
        )
    return selected if okay else None


def geometry(values):
    """Within-period centered dispersion; no per-period scaling or layout refit."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("At least two samples are required for RMS radius")
    centered = values - values.mean(0)
    return dict(
        rms_radius=float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))),
        n_features=values.shape[1],
    )


def find_cycles(labels, speed, endpoint_fraction=0.05, stop_threshold=0.001):
    """Nonoverlapping adjacent opposite endpoint-to-endpoint legs, in raw bins."""
    position, direction = labels[:, 0], labels[:, 1].astype(int)
    low, high = float(position.min()), float(position.max())
    lower, upper = low + endpoint_fraction * (high - low), high - endpoint_fraction * (high - low)
    boundaries = np.r_[0, np.flatnonzero(np.diff(direction)) + 1, len(labels)]
    legs, cycles, pending = [], [], None
    cycle_id = np.full(len(labels), -1, dtype=int)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        start, stop = int(start), int(stop)
        first, last = position[start], position[stop - 1]
        complete = bool((first <= lower and last >= upper) or (first >= upper and last <= lower))
        leg = dict(
            kind="leg",
            unit_id=len(legs),
            start=start,
            stop=stop,
            duration_bins=stop - start,
            direction=int(direction[start]),
            complete=complete,
            stop_fraction=float(np.mean(speed[start:stop] <= stop_threshold)),
            speed_mean=float(speed[start:stop].mean()),
            speed_sd=float(speed[start:stop].std()),
            speed_cv=float(speed[start:stop].std() / speed[start:stop].mean()) if speed[start:stop].mean() > 0 else None,
            cycle_id=-1,
            exclusion_reason="" if complete else "does_not_connect_opposite_endpoint_zones",
        )
        legs.append(leg)
        if not complete:
            pending = None
            continue
        if pending is None:
            pending = leg
            continue
        adjacent = pending["stop"] == start and pending["direction"] != leg["direction"]
        same_endpoint = (position[pending["stop"] - 1] <= lower) == (first <= lower)
        if not adjacent or not same_endpoint:
            pending = leg
            continue
        index, begin = len(cycles), pending["start"]
        cycle = dict(
            kind="cycle",
            unit_id=index,
            start=begin,
            stop=stop,
            duration_bins=stop - begin,
            complete=True,
            stop_fraction=float(np.mean(speed[begin:stop] <= stop_threshold)),
            speed_mean=float(speed[begin:stop].mean()),
            speed_sd=float(speed[begin:stop].std()),
            speed_cv=float(speed[begin:stop].std() / speed[begin:stop].mean()) if speed[begin:stop].mean() > 0 else None,
        )
        cycles.append(cycle)
        pending["cycle_id"] = leg["cycle_id"] = index
        cycle_id[begin:stop] = index
        pending = None
    for leg in legs:
        if leg["complete"] and leg["cycle_id"] < 0:
            leg["exclusion_reason"] = "no_adjacent_complete_return_leg"
    return cycles, legs, cycle_id, dict(lower=lower, upper=upper, endpoint_fraction=endpoint_fraction)


def radial_values(features):
    """Fixed full-recording mean center, never a phase-specific center."""
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid radial features")
    center = values.mean(0)
    return np.linalg.norm(values - center, axis=1), center


def coordinates(table):
    return np.column_stack((table["embedding_1"], table["embedding_2"]))


def groups_for_cycles(table, cycles):
    starts, ends = table["window_start"], table["window_end"]
    groups = np.full(len(table), -1, dtype=int)
    for cycle in cycles:
        inside = (starts >= cycle["start"]) & (ends < cycle["stop"])
        groups[inside] = cycle["unit_id"]
    return groups


def behavior_bin(position):
    # Known 1.6 m linear track; bounds are fixed across methods and animals.
    return np.clip(np.floor(position / 1.6 * POSITION_BINS).astype(int), 0, POSITION_BINS - 1)


def templates(table, cycles, parity, context):
    groups = groups_for_cycles(context, cycles)
    keep = (groups >= 0) & (groups % 2 == parity)
    bin_id = behavior_bin(table["position"])
    direction = table["direction"].astype(int)
    z = coordinates(table)
    result = {}
    for d in (0, 1):
        for b in range(POSITION_BINS):
            mask = keep & (direction == d) & (bin_id == b)
            if mask.any():
                result[d, b] = z[mask].mean(axis=0)
    return result


def position_consistency_templates(embeddings, positions, n_edges=100):
    """Position-only bin means and unit norms, matching CEBRA's public helper."""
    if len(embeddings) != len(positions) or len(embeddings) < 2 or n_edges < 2:
        raise ValueError("Consistency requires matched embeddings and labels")
    edges = np.linspace(
        min(float(p.min()) for p in positions),
        max(float(p.max()) for p in positions),
        n_edges,
    )
    if edges[0] >= edges[-1]:
        raise ValueError("Position range must be nonconstant")
    templates_out, details = [], []
    for z, position in zip(embeddings, positions):
        if (
            z.ndim != 2
            or z.shape[0] != len(position)
            or z.shape[1] not in (2, 3)
            or not np.isfinite(z).all()
            or not np.isfinite(position).all()
        ):
            raise ValueError("Expected finite, matched 2D or 3D embeddings and positions")
        ids = np.digitize(position, edges)
        values, occupancy = [], []
        for bin_id in range(1, n_edges):
            for radius in (0, 1, 2):
                mask = np.abs(ids - bin_id) <= radius
                if mask.any():
                    mean = z[mask].mean(axis=0)
                    norm = float(np.linalg.norm(mean))
                    if norm <= 0 or not np.isfinite(norm):
                        raise ValueError("Cannot normalize zero or nonfinite position template")
                    values.append(mean / norm)
                    occupancy.append(dict(bin_id=bin_id, count=int(mask.sum()), neighbor_radius=radius, norm=norm))
                    break
            else:
                raise ValueError(f"No nearby observations for position bin {bin_id}")
        templates_out.append(np.asarray(values))
        details.append(occupancy)
    return templates_out, edges, details


def neighborhood_rank_matrix(data):
    """Euclidean neighbor ranks; break exact distance ties by sample index."""
    from sklearn.metrics import pairwise_distances

    dist = pairwise_distances(np.asarray(data, dtype=np.float64), metric="euclidean")
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1, kind="stable")
    ranks = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, len(order) + 1), order.shape), axis=1)
    return ranks


def neighborhood_continuity_scores(original_ranks, embedded_ranks, k):
    """Standard trustworthiness and continuity with common deterministic ranks."""
    n = len(original_ranks)
    if original_ranks.shape != (n, n) or embedded_ranks.shape != (n, n) or not 0 < k < n / 2:
        raise ValueError("Invalid neighborhood ranks or k")
    original = original_ranks <= k
    embedded = embedded_ranks <= k
    factor = 2.0 / (n * k * (2 * n - 3 * k - 1))
    trust = 1.0 - factor * np.maximum(original_ranks[embedded & ~original] - k, 0).sum()
    continuity = 1.0 - factor * np.maximum(embedded_ranks[original & ~embedded] - k, 0).sum()
    return float(trust), float(continuity)


def cycle_geometry(table, cycles, context):
    """Use one centroid per observed cycle, direction, and position bin."""
    groups = groups_for_cycles(context, cycles)
    bins = behavior_bin(table["position"])
    z = coordinates(table)
    ids = np.unique(groups[groups >= 0])
    cycle_templates = np.full((len(ids), 2, POSITION_BINS, 2), np.nan)
    for i, cycle in enumerate(ids):
        for direction in CYCLE_DIRECTIONS:
            for bin_id in range(POSITION_BINS):
                take = (groups == cycle) & (table["direction"] == direction) & (bins == bin_id)
                if take.any():
                    cycle_templates[i, direction, bin_id] = z[take].mean(axis=0)

    separation, deviations = [], []
    for bin_id in range(POSITION_BINS):
        matched = cycle_templates[:, :, bin_id]
        paired = matched[np.isfinite(matched).all(axis=(1, 2))]
        i, j = np.triu_indices(len(paired), k=1)
        if len(i):
            left, right = paired[i], paired[j]
            same = np.linalg.norm(left - right, axis=-1)
            opposite = np.linalg.norm(left - right[:, ::-1], axis=-1)
            delta = opposite[:, None, :] - same[:, :, None]
            auc = np.mean((delta > 0) + 0.5 * (delta == 0))
        else:
            auc = None
        separation.append(
            dict(metric="direction_auc", direction="", position_bin=bin_id, n_cycles=len(paired), n_cycle_pairs=len(i), value=auc)
        )

    for direction in CYCLE_DIRECTIONS:
        points = cycle_templates[:, direction]
        counts = np.isfinite(points).all(axis=2).sum(axis=0)
        supported = counts >= 3
        mean = points[:, supported]
        centers = np.nanmean(mean, axis=0) if supported.any() else np.empty((0, 2))
        scale = np.sqrt(np.mean(np.sum((centers - centers.mean(axis=0)) ** 2, axis=1))) if len(centers) >= 2 else 0
        normalized = {}
        if scale > 0:
            error = np.sum((mean - centers) ** 2, axis=2)
            normalized = dict(zip(np.flatnonzero(supported), np.sqrt(np.nanmean(error, axis=0)) / scale))
        for bin_id, count in enumerate(counts):
            deviations.append(
                dict(
                    metric="cycle_nrmse",
                    direction=direction,
                    position_bin=bin_id,
                    n_cycles=count,
                    n_cycle_pairs="",
                    value=normalized.get(bin_id),
                )
            )
    valid_auc = [r["value"] for r in separation if r["value"] is not None]
    per_direction = [
        [r["value"] ** 2 for r in deviations if r["direction"] == d and r["value"] is not None]
        for d in CYCLE_DIRECTIONS
    ]
    if not valid_auc or not all(per_direction):
        raise ValueError("Insufficient complete-cycle support")
    return separation + deviations, float(np.mean(valid_auc)), float(np.mean([np.sqrt(np.mean(v)) for v in per_direction]))


def calculate_neighborhood_continuity(root, data_root, methods=METHODS):
    """Calculate input-space neighborhood scores for 2D embeddings."""
    methods = tuple(methods)

    root = Path(root)
    calc = root / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    runs, records, missing = load_full(root, Path(data_root), methods=methods)
    rows, samples, sources = [], {}, {}
    for rat in RATS:
        rec = records[rat]
        common = rec["common"]
        chosen = np.sort(np.random.default_rng(123).choice(len(common), min(CONTINUITY_SAMPLES, len(common)), replace=False))
        times = common[chosen].astype(int)
        samples[rat] = times
        raw_ranks = neighborhood_rank_matrix(rec["raw"][times])
        for method in methods:
            for seed in SEEDS:
                run = runs.get((rat, method, seed))
                if run is None:
                    continue
                table = run["aligned"][chosen]
                if not np.array_equal(table["time_index"], times):
                    raise ValueError(f"{rat}/{method}/{seed}: samples differ")
                if not np.allclose(table["position"], rec["labels"][times, 0], rtol=0, atol=1e-6):
                    raise ValueError(f"{rat}/{method}/{seed}: position labels differ")
                z = coordinates(table)
                trust, continuity = neighborhood_continuity_scores(raw_ranks, neighborhood_rank_matrix(z), CONTINUITY_K)
                if not np.isfinite([trust, continuity]).all():
                    raise ValueError(f"{rat}/{method}/{seed}: invalid neighborhood continuity score")
                rows.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        n_samples=len(times),
                        k=CONTINUITY_K,
                        continuity=continuity,
                        trustworthiness=trust,
                    )
                )
                folder = run["folder"] / "lmds" if method == "geotrinity" else run["folder"]
                path = folder / ("embedding.csv" if method == "geotrinity" else f"{method}_embedding.csv")
                if not path.exists():
                    path = folder / "embedding.csv"
                sources[f"{rat}/{method}/{seed}"] = dict(path=str(path.relative_to(root)), sha256=file_sha256(path))
                print(f"Neighborhood {rat}/{method}/{seed}: continuity={continuity:.3f} trust={trust:.3f}", flush=True)
    write_csv(calc / "rat_neighborhood_continuity_metrics.csv", rows)
    np.savez_compressed(calc / "rat_neighborhood_continuity_sample_indices.npz", **samples)
    write_json(
        calc / "rat_neighborhood_continuity_metadata.json",
        dict(
            mode="full",
            rats=list(RATS),
            methods=list(methods),
            seeds=list(SEEDS),
            samples_per_rat={rat: len(times) for rat, times in samples.items()},
            sampling="shared anchors randomly sampled without replacement",
            sample_seed=123,
            max_samples=CONTINUITY_SAMPLES,
            k=CONTINUITY_K,
            distance="euclidean",
            tie_policy="stable time-index order",
            neighborhood_reference="raw neuron activity at anchor time; not delay embedded",
            missing_runs=missing,
            sources=sources,
        ),
    )
    manifest_path = calc / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"] = sorted(
            set(manifest.get("files", []))
            | {"rat_neighborhood_continuity_metrics.csv", "rat_neighborhood_continuity_sample_indices.npz", "rat_neighborhood_continuity_metadata.json"}
        )
        write_json(manifest_path, manifest)


def calculate_supp_metrics(root, data_root, methods=METHODS):
    """Calculate S6/S7 tables from existing representations and predictions."""
    methods = tuple(methods)
    eval_methods = tuple(m for m in EVAL_METHODS if m in methods)

    root, data_root = Path(root), Path(data_root)
    predictions = read_predictions(root, methods=eval_methods)
    runs, records, missing = load_full(root, data_root, methods=methods)
    rsa, seed, cross, stage, trust = compute_metrics(runs, records, methods=methods)
    errors, confusion = [], []
    for (rat, method, model_seed), table in predictions.items():
        bins = behavior_bin(table["position_true"])
        for bin_index in range(POSITION_BINS):
            mask = bins == bin_index
            if mask.any():
                errors.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=model_seed,
                        position_bin=bin_index,
                        n=int(mask.sum()),
                        mae_cm=float(np.abs(table["position_true"][mask] - table["position_pred"][mask]).mean() * 100),
                    )
                )
        if rat == "achilles" and model_seed == 123:
            for actual in (0, 1):
                mask = table["direction_true"] == actual
                if not mask.any():
                    raise ValueError(f"Missing direction {actual}: {method}")
                for predicted in (0, 1):
                    confusion.append(
                        dict(
                            method=method,
                            actual=actual,
                            predicted=predicted,
                            value=float(np.mean(table["direction_pred"][mask] == predicted)),
                        )
                    )
    calc = root / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    names = (
        "rat_position_rsa",
        "rat_seed_linear_consistency",
        "rat_cross_animal_template_alignment",
        "rat_recording_stage_decoding",
        "rat_neighborhood_trustworthiness",
        "rat_position_binned_decoding_errors",
        "rat_direction_decoding_confusion",
    )
    for name, rows in zip(names, (rsa, seed, cross, stage, trust, errors, confusion)):
        if not rows:
            raise ValueError(f"No results for {name}")
        write_csv(calc / f"{name}.csv", rows)
    metadata = dict(
        seed_values=list(SEEDS),
        scope="full-recording 2D embeddings except held-out decoding",
        position_bins=POSITION_BINS,
        missing_runs=missing,
        common_samples={rat: len(records[rat]["common"]) for rat in RATS},
        runs=[
            dict(rat=rat, method=method, seed=model_seed, folder=str(run["folder"]), exported_samples=len(run["full"]))
            for (rat, method, model_seed), run in runs.items()
        ],
        complete_cycles={rat: len(records[rat]["cycles"]) for rat in RATS},
        trust_samples=TRUST_SAMPLES,
        trust_neighbors=TRUST_K,
        trust_sample_seed=123,
        trust_tie_policy="distance_then_anchor_row_index",
        trust_rank_convention="same stable ranks for reference and embedding",
    )
    write_json(calc / "rat_representation_analysis_metadata.json", metadata)
    manifest_path = calc / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or manifest.get("biological_unit") != "rat":
            raise ValueError("Rat calculation manifest is not complete")
        manifest["files"] = sorted(
            set(manifest.get("files", [])) | {f"{name}.csv" for name in names} | {"rat_representation_analysis_metadata.json"}
        )
        write_json(manifest_path, manifest)
    print(f"S6/S7 source tables: {calc}", flush=True)


def calculate_cross_animal_geometry(root, methods=EVAL_METHODS):
    """Cross-rat held-out hidden geometry, with train-only feature standardization."""
    from sklearn.preprocessing import StandardScaler

    root = Path(root)
    calc = root / "figures/calc"
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    threshold = 5
    minimum_conditions = 8
    runs_by_rat, aligned_by_rat = {}, {}
    for rat in RATS:
        runs_by_rat[rat], aligned_by_rat[rat] = load_eval_runs(root, rat, methods=methods)
    all_results, coverage, provenance = [], [], []
    for seed in SEEDS:
        templates_map = {}
        for rat in RATS:
            runs, aligned = runs_by_rat[rat], aligned_by_rat[rat]
            for method in methods:
                run = runs[method, seed]
                model = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5", "geotrinity": "geotrinity.pt"}[method]
                path = calc / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz"
                if method == "geotrinity":
                    ztrain, ztest = load_position_decoding_latents(run, run["train"], run["test"])
                    arrays = {
                        "train_latent": ztrain,
                        "test_latent": ztest,
                        "train_time_index": run["train"]["time_index"],
                        "test_time_index": run["test"]["time_index"],
                    }
                    feature_hash = None
                else:
                    path = stage_baseline_eval_hidden(root, rat, method, seed, run)
                    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    if (
                        (meta.get("rat"), meta.get("method"), meta.get("seed")) != (rat, method, seed)
                        or meta.get("data_sha256") != run["manifest"]["data_sha256"]
                        or meta.get("model_sha256") != file_sha256(model)
                        or meta.get("feature_sha256") != file_sha256(path)
                    ):
                        raise ValueError(f"{rat}/{method}/{seed}: invalid or stale hidden features")
                    with np.load(path) as stored:
                        arrays = {key: stored[key] for key in stored.files}
                    feature_hash = meta["feature_sha256"]
                selected = {}
                for split in ("train", "test"):
                    times, z = arrays[f"{split}_time_index"], arrays[f"{split}_latent"]
                    if (
                        z.ndim != 2
                        or len(z) != len(times)
                        or not np.isfinite(z).all()
                        or not np.array_equal(times, run[split]["time_index"])
                    ):
                        raise ValueError(f"{rat}/{method}/{seed}/{split}: hidden feature alignment mismatch")
                    common = aligned[split][0]
                    ix = np.searchsorted(times, common)
                    if (ix >= len(times)).any() or not np.array_equal(times[ix], common):
                        raise ValueError(f"{rat}/{method}/{seed}/{split}: missing common anchors")
                    selected[split] = np.asarray(z[ix], dtype=np.float64)
                table = aligned["test"][1][method, seed]
                bins = behavior_bin(table["position"])
                direction = table["direction"].astype(int)
                standardized = StandardScaler().fit(selected["train"]).transform(selected["test"])
                conditions = direction * POSITION_BINS + bins
                for cond in range(2 * POSITION_BINS):
                    mask = conditions == cond
                    n = int(mask.sum())
                    coverage.append(
                        dict(
                            rat=rat,
                            method=method,
                            seed=seed,
                            direction=cond // POSITION_BINS,
                            position_bin=cond % POSITION_BINS,
                            n_samples=n,
                            included=n >= threshold,
                        )
                    )
                    if n >= threshold:
                        for scale, z in (("standardized", standardized), ("raw", selected["test"])):
                            templates_map.setdefault((method, rat, scale), {})[cond] = z[mask].mean(axis=0)
                provenance.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        model_sha256=file_sha256(model),
                        feature_sha256=feature_hash,
                        data_sha256=run["manifest"]["data_sha256"],
                        n_train=len(selected["train"]),
                        n_test=len(selected["test"]),
                        dimensions=selected["train"].shape[1],
                    )
                )
        for method in methods:
            for source, target in itertools.combinations(RATS, 2):
                for scale in ("standardized", "raw"):
                    x = templates_map.get((method, source, scale), {})
                    y = templates_map.get((method, target, scale), {})
                    common = sorted(set(x) & set(y))
                    value = np.nan
                    if len(common) >= minimum_conditions and len({key // POSITION_BINS for key in common}) == 2:
                        score = evaluate_template_geometry(
                            np.stack([x[key] for key in common]),
                            np.stack([y[key] for key in common]),
                            common,
                            common,
                            minimum_conditions=minimum_conditions,
                        )
                        if score["spearman"] is not None:
                            value = score["spearman"]
                    all_results.append(
                        dict(
                            method=method,
                            seed=seed,
                            source=source,
                            target=target,
                            scaling=scale,
                            n_conditions=len(common),
                            n_pairs=len(common) * (len(common) - 1) // 2,
                            rho=value,
                        )
                    )
        print(f"S9 geometry seed {seed} complete", flush=True)
    summary = []
    for method in methods:
        for source, target in itertools.combinations(RATS, 2):
            for scale in ("standardized", "raw"):
                selected = [
                    row
                    for row in all_results
                    if (row["method"], row["source"], row["target"], row["scaling"]) == (method, source, target, scale)
                ]
                values = np.asarray([r["rho"] for r in selected])
                valid = np.isfinite(values)
                summary.append(
                    dict(
                        method=method,
                        source=source,
                        target=target,
                        scaling=scale,
                        n_seeds=int(valid.sum()),
                        rho_mean=float(values.mean()) if valid.all() else np.nan,
                        rho_sd=float(values.std(ddof=1)) if valid.all() else np.nan,
                        n_conditions_min=min(r["n_conditions"] for r in selected),
                    )
                )
    names = [
        "rat_cross_animal_geometry_seed_metrics.csv",
        "rat_cross_animal_geometry_summary.csv",
        "rat_cross_animal_geometry_coverage.csv",
        "rat_cross_animal_geometry_metadata.json",
    ]
    write_csv(calc / names[0], all_results)
    write_csv(calc / names[1], summary)
    write_csv(calc / names[2], coverage)
    write_json(
        calc / names[3],
        dict(
            mode="eval",
            split="chronological 80:20",
            methods=list(methods),
            rats=list(RATS),
            seeds=list(SEEDS),
            standardization="per feature using matched training anchors, held-out test transformed; raw sensitivity also saved",
            conditions="20 fixed position bins 0–1.6m times direction",
            min_samples_per_condition=threshold,
            min_shared_conditions=minimum_conditions,
            require_both_directions=True,
            distance="Euclidean; Spearman correlation of upper triangle distance matrices",
            train_test_anchors="S8 matched common anchors within rat across methods and seeds",
            sample_unit="time bin; adjacent bins are not independent",
            biological_unit="rat",
            pair_dependence="rat pairs are not independent",
            provenance=provenance,
        ),
    )
    register_calculation_files(calc, names)


def cycle_full_scores(root, data_root, methods=METHODS):
    methods = tuple(methods)

    runs, records, missing = load_full(root, data_root, methods=methods)
    full_bins, scores = [], []
    missing_runs = {(run["rat"], run["method"], run["seed"]) for run in missing}
    expected_missing = {("cicero", "tphate", seed) for seed in SEEDS} if "tphate" in methods else set()
    if missing_runs - expected_missing:
        raise FileNotFoundError(f"Unexpected missing Full embeddings: {sorted(missing_runs - expected_missing)}")
    for (rat, method, seed), run in runs.items():
        rec = records[rat]
        data, auc, nrmse = cycle_geometry(run["aligned"], rec["cycles"], rec["context"])
        full_bins.extend(dict(rat=rat, method=method, seed=seed, **row) for row in data)
        scores.append(dict(rat=rat, method=method, seed=seed, direction_auc=auc, cycle_nrmse=nrmse, n_common_anchors=len(rec["common"])))
    return full_bins, scores, records, missing


def cycle_eval_scores(root, calc, records, methods=EVAL_METHODS):
    """Use matched Eval indices and the same unstandardized cosine kNN as main h."""
    from sklearn.neighbors import KNeighborsRegressor

    eval_methods = tuple(m for m in EVAL_METHODS if m in methods)

    with (calc / "rat_eval_decoding_seed_metrics.csv").open(newline="", encoding="utf-8") as stream:
        main = {(r["rat"], r["method"], int(r["seed"])): r for r in csv.DictReader(stream) if r["representation"] == "hidden"}
    rows, audit = [], []
    for rat in RATS:
        runs, aligned = load_eval_runs(root, rat, methods=eval_methods)
        train_times, train_tables = aligned["train"]
        test_times, test_tables = aligned["test"]
        plan = calc / "eval_anchors" / f"{rat}.npz"
        with np.load(plan) as indices:
            if not np.array_equal(indices["train"], train_times) or not np.array_equal(indices["test"], test_times):
                raise ValueError(f"{rat}: saved prediction plan differs from Eval anchors")
        plan_hash = file_sha256(plan)
        test_position, test_direction = records[rat]["labels"][test_times, :2].T
        bins = behavior_bin(test_position)
        boundary = next(iter(runs.values()))["manifest"]["split_index"]
        cycles = [c for c in records[rat]["cycles"] if c["start"] >= boundary]
        group = np.full(len(test_times), -1, dtype=int)
        for cycle in cycles:
            inside = (test_times >= cycle["start"]) & (test_times < cycle["stop"])
            group[inside] = cycle["unit_id"]
        for (method, seed), run in runs.items():
            train = train_tables[method, seed]
            test = test_tables[method, seed]
            if not np.allclose(test["position"], test_position, atol=1e-6, rtol=0) or not np.array_equal(test["direction"], test_direction):
                raise ValueError(f"{rat}/{method}/{seed}: Eval labels differ from raw behavior")
            if method == "geotrinity":
                ztrain, ztest = load_position_decoding_latents(run, run["train"], run["test"])
                xtrain = ztrain[np.searchsorted(run["train"]["time_index"], train_times)]
                xtest = ztest[np.searchsorted(run["test"]["time_index"], test_times)]
                pred = KNeighborsRegressor(n_neighbors=36, metric="cosine", algorithm="brute").fit(xtrain, train["position"]).predict(xtest)
                source_hash = file_sha256(run["folder"] / "geotrinity.pt")
                extraction_note = "Cached checkpoint latents"
            else:
                path = calc / "eval_predictions" / rat / method / f"seed_{seed}.csv"
                info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                table = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
                if (
                    info["indices_sha256"] != plan_hash
                    or info["model_sha256"] != file_sha256(run["folder"] / CYCLE_MODEL_FILES[method])
                    or info["data_sha256"] != run["manifest"]["data_sha256"]
                    or info["decoder_k"] != 36
                    or info["decoder_metric"] != "cosine"
                    or not np.array_equal(table["time_index"], test_times)
                    or not np.allclose(table["position_true"], test["position"], atol=1e-6, rtol=0)
                    or not np.array_equal(table["direction_true"], test["direction"])
                ):
                    raise ValueError(f"{rat}/{method}/{seed}: stale or mismatched Eval predictions")
                pred = table["position_pred"]
                source_hash = file_sha256(path)
                extraction_note = info.get("spectral_precomputation", "Saved-model inference")
            error = 100 * np.abs(pred - test["position"])
            if not np.isfinite(error).all():
                raise ValueError(f"{rat}/{method}/{seed}: nonfinite Eval error")
            reference = main[rat, method, seed]
            expected = float(reference["position_mae_cm"])
            audit.append(
                dict(
                    rat=rat,
                    method=method,
                    seed=seed,
                    n_test=len(test),
                    main_source_n_test=int(reference["n_test"]),
                    mae_cm=float(error.mean()),
                    main_source_mae_cm=expected,
                    difference_cm=float(error.mean()) - expected,
                    source_sha256=source_hash,
                    extraction_note=extraction_note,
                )
            )
            for d in CYCLE_DIRECTIONS:
                for bin_id in range(POSITION_BINS):
                    take = (test_direction == d) & (bins == bin_id)
                    n = int(take.sum())
                    n_cycles = len(np.unique(group[take & (group >= 0)]))
                    rows.append(
                        dict(
                            rat=rat,
                            method=method,
                            seed=seed,
                            direction=d,
                            position_bin=bin_id,
                            n_test_anchors=n,
                            n_complete_cycles=n_cycles,
                            mae_cm=float(error[take].mean()) if n else None,
                        )
                    )
        print(f"Eval position profiles: {rat}, {len(test_times)} matched anchors", flush=True)
    return rows, audit


def calculate_cycle_metrics(root, data_root, destination=None, methods=METHODS):
    """Prepare the Full cycle geometry and Eval position-error tables for S9."""
    methods = tuple(methods)
    eval_methods = tuple(m for m in EVAL_METHODS if m in methods)
    calc = Path(root) / "figures/calc"
    destination = calc if destination is None else Path(destination)
    full_bins, scores, records, missing = cycle_full_scores(root, data_root, methods=methods)
    eval_rows, audit = cycle_eval_scores(root, calc, records, methods=eval_methods)
    protocol = dict(
        seeds=SEEDS,
        methods=list(methods),
        eval_methods=list(eval_methods),
        position_bins=POSITION_BINS,
        track_length_cm=160,
        missing_full=missing,
        animals={
            rat: dict(raw_sha256=rec["digest"], complete_cycles=len(rec["cycles"]), full_common_anchors=len(rec["common"]))
            for rat, rec in records.items()
        },
        full_direction_auc="Compare both same-direction distances with both opposite-direction distances within each distinct cycle pair and position bin. Give ties half credit. Average pairs then bins equally.",
        full_repeatability="One centroid per cycle, direction and position bin. At least three cycles per bin. Divide cycle RMS deviation from the bin centroid by the RMS spatial spread of the direction mean path. Weight bins within direction and both directions equally.",
        eval="All common test anchors. Unscaled hidden features, cosine 36-NN and original train/test split. Coverage counts complete cycles wholly inside Eval test with at least one matched anchor in the bin and direction.",
        max_abs_difference_from_main_cm=max(abs(row["difference_cm"]) for row in audit),
    )
    tables = {
        "rat_cycle_structure_bins.csv": full_bins,
        "rat_cycle_structure_seed_metrics.csv": scores,
        "rat_eval_position_mae_bins.csv": eval_rows,
        "rat_eval_position_mae_audit.csv": audit,
    }
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cycle-metrics-", dir=destination) as staging:
        staging = Path(staging)
        for name, rows in tables.items():
            write_csv(staging / name, rows)
        protocol_name = "rat_cycle_metrics_protocol.json"
        write_json(staging / protocol_name, protocol)
        for name in (*tables, protocol_name):
            (staging / name).replace(destination / name)
    if destination == calc:
        register_calculation_files(calc, [*tables, protocol_name])
    print(f"Rat S9 cycle metrics: {destination}", flush=True)
    return destination


def load_activity(path):
    path = Path(path)
    if path.suffix == ".jl":
        archive = joblib.load(path)
        if not isinstance(archive, dict) or "spikes" not in archive:
            raise ValueError("Rat archive must contain a spikes matrix.")
        spikes = torch.as_tensor(archive["spikes"], dtype=torch.float64)
        if spikes.ndim != 2 or 0 in spikes.shape:
            raise ValueError("Spikes must be a nonempty time-by-neuron matrix.")
        if not torch.isfinite(spikes).all() or (spikes < 0).any():
            raise ValueError("Spike counts must be finite and nonnegative.")
        return torch.arange(len(spikes), dtype=torch.float64), spikes.mean(dim=1)
    if path.suffix != ".csv":
        raise ValueError("Input must be a rat .jl archive or an activity .csv file.")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"timepoint", "mean_activity"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain timepoint and mean_activity columns.")
        rows = [(float(row["timepoint"]), float(row["mean_activity"])) for row in reader]
    if not rows:
        raise ValueError("Activity CSV must not be empty.")
    values = torch.tensor(rows, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("Time points and activity must be finite.")
    times, activity = values.unbind(dim=1)
    if not torch.equal(times, times.round()) or not torch.all(torch.diff(times) == 1):
        raise ValueError("Time points must be consecutive integer time bins.")
    if (activity < 0).any():
        raise ValueError("Mean spike counts must be nonnegative.")
    return times, activity


def smooth_in_chunks(activity, window_length, *, chunk_size=2048):
    """Match full-series SG filtering, including the two global edge fits."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if activity.ndim != 1 or len(activity) < window_length:
        raise ValueError("Activity must be one-dimensional and at least one window long.")
    output = torch.empty_like(activity, dtype=torch.float64)
    radius = window_length // 2
    for start in range(0, len(activity), chunk_size):
        stop = min(start + chunk_size, len(activity))
        left = max(0, min(start - radius, len(activity) - window_length))
        right = min(len(activity), max(stop + radius, window_length))
        segment = activity[left:right, None]
        valid = torch.ones(len(segment), dtype=torch.bool, device=activity.device)
        _, smooth, _ = savgol_filter(segment, valid, window_length=window_length, polyorder=POLYORDER)
        output[start:stop] = smooth[start - left : stop - left, 0]
    if not torch.isfinite(output).all():
        raise ValueError("SG filtering produced non-finite values.")
    return output


def block_means(times, activity, block_size=BLOCK_SIZE):
    rows = []
    for start in range(0, len(activity), block_size):
        stop = min(start + block_size, len(activity))
        rows.append(
            dict(
                start_timepoint=int(times[start]),
                end_timepoint=int(times[stop - 1]),
                center_timepoint=float(times[start:stop].mean()),
                n_bins=stop - start,
                mean_activity=float(activity[start:stop].mean()),
            )
        )
    return rows


def fit_activity_trend(activity):
    """Fit raw mean activity versus time in units of 1,000 bins."""
    times = activity["timepoint"] / 1000
    observed = activity["mean_activity"]
    centered_time = times - times.mean()
    centered_activity = observed - observed.mean()
    slope = np.dot(centered_time, centered_activity) / np.dot(centered_time, centered_time)
    fitted = observed.mean() + slope * centered_time
    total = np.dot(centered_activity, centered_activity)
    r_squared = float(1 - np.sum((observed - fitted) ** 2) / total) if total > 0 else None
    return fitted, {"slope_per_1000_time_bins": float(slope), "r_squared": r_squared}


def calculate_activity(input_path, output_dir, *, rat, chunk_size=2048):
    if rat not in WINDOWS:
        raise ValueError(f"Unknown rat: {rat}")
    input_path, output_dir = Path(input_path), Path(output_dir)
    times, activity = load_activity(input_path)
    window = WINDOWS[rat]
    if len(activity) < window:
        raise ValueError(f"At least {window} time bins are required for this comparison.")
    print(f"[INFO] Activity: {len(activity)} time bins; no normalization or frame removal.")
    print(f"[INFO] SG trend: window={window}, order={POLYORDER}, chunk_size={chunk_size}", flush=True)
    trend = smooth_in_chunks(activity, window, chunk_size=chunk_size)
    blocks = block_means(times, activity)
    output_dir.mkdir(parents=True, exist_ok=True)
    fitted, fit_statistics = fit_activity_trend(dict(timepoint=times.cpu().numpy(), mean_activity=activity.cpu().numpy()))
    with (output_dir / "activity_trends.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timepoint", "mean_activity", f"sg_{window}", "linear_trend"])
        for row in zip(times.tolist(), activity.tolist(), trend.tolist(), fitted.tolist(), strict=True):
            writer.writerow([int(row[0]), *row[1:]])
    with (output_dir / "block_means.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(blocks[0]))
        writer.writeheader()
        writer.writerows(blocks)
    summary = dict(
        source=str(input_path.resolve()),
        source_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        samples=len(activity),
        time_start=int(times[0]),
        time_end=int(times[-1]),
        time_unit="time bin",
        signal="Mean spike count across recorded neurons",
        scope="Full recording" if input_path.suffix == ".jl" else "Provided activity CSV",
        preprocessing="No normalization, downsampling, imputation or frame removal",
        smoothing=dict(
            method="Savitzky-Golay",
            windows=[window],
            polyorder=POLYORDER,
            chunk_size=chunk_size,
            edges="Polynomial fit to first/last window",
        ),
        overall=dict(
            mean=float(activity.mean()),
            std=float(activity.std(unbiased=False)),
            min=float(activity.min()),
            max=float(activity.max()),
            zero_fraction=float((activity == 0).double().mean()),
        ),
        blocks=dict(
            size=BLOCK_SIZE,
            count=len(blocks),
            final_block_samples=blocks[-1]["n_bins"],
            min_mean=min(row["mean_activity"] for row in blocks),
            max_mean=max(row["mean_activity"] for row in blocks),
        ),
        linear_fit=fit_statistics,
        trends={str(window): dict(mean=float(trend.mean()), min=float(trend.min()), max=float(trend.max()))},
    )
    summary["activity_trends_sha256"] = file_sha256(output_dir / "activity_trends.csv")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[INFO] Saved activity trends to {output_dir}")
    return summary


def calculate_main_cycle_radial(calc_folder, identity, seed):
    """Read the same Achilles full-cycle source and fit used by radial panel a."""
    folder = Path(calc_folder)
    source = folder / "rat_cycle_radial_activity.csv"
    metric_path = folder / "rat_cycle_radial_metrics.csv"
    metadata_path = folder / "rat_cycle_radial_metadata.json"
    info = json.loads(metadata_path.read_text(encoding="utf-8"))
    animal = info["rats"]["achilles"]
    if any(animal[key] != identity[key] for key in ("data_sha256", "raw_samples", "neurons")):
        raise ValueError("Cycle radial and main comparison recordings differ")
    with source.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["rat"] == "achilles" and int(r["seed"]) == seed]
    with metric_path.open(newline="", encoding="utf-8") as stream:
        metrics = [
            r
            for r in csv.DictReader(stream)
            if r["rat"] == "achilles" and int(r["seed"]) == seed and r["representation"] == "lmds" and r["mode"] == "raw" and r["status"] == "ok"
        ]
    if len(rows) != animal["included_cycles"] or len(rows) < 4 or not metrics:
        raise ValueError("Achilles cycle radial source is incomplete")
    rows.sort(key=lambda r: int(r["cycle_id"]))
    ids = np.array([int(r["cycle_id"]) for r in rows])
    x = np.array([float(r["mean_activity"]) for r in rows])
    y = np.array([float(r["lmds_radial_distance"]) for r in rows])
    time = np.array([float(r["recording_fraction"]) for r in rows])
    if (
        len(np.unique(ids)) != len(ids)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(time).all()
        or (x < 0).any()
        or (y < 0).any()
        or (time < 0).any()
        or (time > 1).any()
        or np.ptp(x) <= 0
    ):
        raise ValueError("Invalid Achilles cycle radial plot data")
    score = evaluate_activity_radius_correlation(x, y)
    slope, intercept, rho = score["slope"], score["intercept"], score["spearman"]
    if rho is None:
        raise ValueError("Achilles cycle radial correlation is undefined")
    for row in metrics:
        if (
            not np.isclose(float(row["linear_slope"]), slope, rtol=1e-6, atol=1e-8)
            or not np.isclose(float(row["linear_intercept"]), intercept, rtol=1e-6, atol=1e-8)
            or not np.isclose(float(row["spearman_rho"]), rho, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Cycle radial metrics disagree with plotted source data")
    return dict(
        activity=x,
        radial=y,
        time=time,
        slope=slope,
        intercept=intercept,
        rho=rho,
        cycles=len(rows),
        seed=seed,
        source=str(source),
        metrics=str(metric_path),
        metadata=str(metadata_path),
    )


def cycle_radial_summary(activity, distance, midpoint, cycle_ids, block, args):
    """Cycle-wise association; bootstrap neighboring original cycle IDs in blocks."""
    x, y, t, ids = map(np.asarray, (activity, distance, midpoint, cycle_ids))
    raw = consistency_stat(x, y, t, "raw")
    detrended = consistency_stat(x, y, t, "detrended")
    association = evaluate_activity_radius_correlation(x, y)
    slope, intercept = association["slope"], association["intercept"]
    eligible = np.arange(max(0, len(ids) - block + 1))
    eligible = eligible[ids[eligible + block - 1] - ids[eligible] == block - 1]
    output = []
    for mode, estimate in (("raw", raw), ("detrended", detrended)):
        rng = np.random.default_rng(args.match_seed + block)
        draws = []
        if len(ids) // block >= args.min_units and len(eligible) and estimate is not None:
            for _ in range(args.bootstrap):
                beginnings = rng.choice(eligible, int(np.ceil(len(ids) / block)), replace=True)
                chosen = (beginnings[:, None] + np.arange(block)).ravel()[: len(ids)]
                value = consistency_stat(x[chosen], y[chosen], t[chosen], mode)
                if value is not None:
                    draws.append(value)
        valid = len(draws) >= max(20, args.bootstrap // 2)
        low, high = np.percentile(draws, [2.5, 97.5]) if valid else (None, None)
        output.append(
            dict(
                mode=mode,
                cycles=len(ids),
                spearman_rho=estimate,
                block_cycles=block,
                bootstrap=args.bootstrap,
                valid_resamples=len(draws),
                ci_low=low,
                ci_high=high,
                interval_status="ok" if valid else "disabled" if not args.bootstrap else "insufficient_blocks_or_resamples",
                linear_slope=float(slope) if mode == "raw" and slope is not None else None,
                linear_intercept=float(intercept) if mode == "raw" and intercept is not None else None,
                status="ok" if estimate is not None else "constant_or_insufficient_series",
            )
        )
    return output


def calculate_cycle_radial(args, destination):
    """Four-animal analysis with one observation per full endpoint-to-endpoint return cycle."""
    points, metrics, audit, metadata = [], [], [], {}
    for rat in args.rats:
        print(f"Analyzing complete cycles for {rat}; no training", flush=True)
        x, labels, digest = load_raw(args.data_root / "rat" / f"{rat}.jl")
        n = len(x)
        speed = np.abs(np.diff(labels[:, 0], prepend=labels[0, 0]))
        cycles, _, _, endpoints = find_cycles(labels, speed, args.endpoint_fraction, args.stop_threshold)
        runs = [load_run(args.results_root, rat, "geotrinity", "full", seed, "lmds") for seed in args.seeds]
        common = None
        for run in runs:
            manifest, table = run["manifest"], run["full"]
            if manifest["data_sha256"] != digest or manifest["raw_samples"] != n or manifest["neurons"] != x.shape[1]:
                raise ValueError(f"{rat}: raw/source mismatch")
            times = table["time_index"].astype(int)
            for key, column in (("position", 0), ("direction", 1)):
                if not np.allclose(table[key], labels[times, column], rtol=0, atol=1e-6):
                    raise ValueError(f"{rat}: behavior labels mismatch")
            common = times if common is None else np.intersect1d(common, times)
        first = runs[0]["full"]
        first = first[np.searchsorted(first["time_index"], common)]
        for run in runs[1:]:
            other = run["full"][np.searchsorted(run["full"]["time_index"], common)]
            if any(not np.array_equal(first[key], other[key]) for key in ("window_start", "window_end")):
                raise ValueError(f"{rat}: seed window support differs")
        mean_activity = x.mean(1)
        cumulative = np.r_[0.0, np.cumsum(mean_activity, dtype=float)]
        starts, ends = first["window_start"].astype(int), first["window_end"].astype(int)
        if (starts < 0).any() or (ends >= n).any() or (starts > ends).any() or not np.array_equal((starts + ends) // 2, common):
            raise ValueError(f"{rat}: invalid window endpoints")
        history_mean = (cumulative[ends + 1] - cumulative[starts]) / (ends - starts + 1)
        groups = []
        for cycle in cycles:
            group = np.flatnonzero(windows_inside(first, cycle["start"], cycle["stop"]))
            audit.append(
                dict(
                    rat=rat,
                    cycle_id=cycle["unit_id"],
                    start=cycle["start"],
                    stop=cycle["stop"],
                    duration_bins=cycle["duration_bins"],
                    eligible_anchors=len(group),
                    status="ok" if len(group) else "no_complete_delay_window",
                )
            )
            if len(group):
                groups.append((cycle, group))
        if len(groups) < 4:
            raise ValueError(f"{rat}: fewer than four complete cycles with valid delay support")
        centers = []
        for seed, run in zip(args.seeds, runs):
            print(f"Calculating {rat} seed={seed}", flush=True)
            table = run["full"]
            idx = np.searchsorted(table["time_index"], common)
            latent = load_latent(run)
            coordinates = np.column_stack([table["embedding_1"], table["embedding_2"]])
            distances = {}
            for representation, features in (("latent", latent), ("lmds", coordinates)):
                radial, center = radial_values(features)
                distances[representation] = radial[idx]
                centers.append(
                    dict(seed=seed, representation=representation, center=center.tolist(), full_center_samples=len(features), source_run=str(run["folder"]))
                )
            cycle_rows = []
            for cycle, group in groups:
                start, stop = cycle["start"], cycle["stop"]
                cycle_rows.append(
                    dict(
                        rat=rat,
                        seed=seed,
                        cycle_id=cycle["unit_id"],
                        start=start,
                        stop=stop,
                        duration_bins=stop - start,
                        eligible_anchors=len(group),
                        midpoint=(start + stop) / 2,
                        recording_fraction=(start + stop) / (2 * n),
                        mean_activity=float(x[start:stop].mean()),
                        matched_history_mean_activity=float(history_mean[group].mean()),
                        latent_radial_distance=float(distances["latent"][group].mean()),
                        lmds_radial_distance=float(distances["lmds"][group].mean()),
                    )
                )
            points.extend(cycle_rows)
            for representation in ("latent", "lmds"):
                for block in args.cycle_block_cycles:
                    rows = cycle_radial_summary(
                        [r["mean_activity"] for r in cycle_rows],
                        [r[representation + "_radial_distance"] for r in cycle_rows],
                        [r["midpoint"] for r in cycle_rows],
                        [r["cycle_id"] for r in cycle_rows],
                        block,
                        args,
                    )
                    metrics.extend(dict(rat=rat, seed=seed, representation=representation, **row) for row in rows)
            del latent
        metadata[rat] = dict(
            data_sha256=digest,
            raw_samples=n,
            neurons=x.shape[1],
            complete_cycles=len(cycles),
            included_cycles=len(groups),
            excluded_cycles=len(cycles) - len(groups),
            endpoints=endpoints,
            seeds=args.seeds,
            centers=centers,
        )
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else dict(status="complete", biological_unit="rat", files=[])
    if existing.get("biological_unit") != "rat":
        raise ValueError("Expected rat-calc manifest")
    names = ["rat_cycle_radial_activity.csv", "rat_cycle_radial_metrics.csv", "rat_cycle_radial_audit.csv", "rat_cycle_radial_metadata.json", REPORT_NAME]
    for name in names + ["manifest.json"]:
        if (destination / name).is_symlink():
            raise ValueError("Refusing symlink output")
    if not args.overwrite and any((destination / name).exists() for name in names if name != REPORT_NAME):
        raise FileExistsError("Cycle radial results exist; use --overwrite")
    info = dict(
        scope="full_recording_complete_return_cycles",
        rats=metadata,
        activity_definition="Mean spike count across all neurons and raw bins of each complete return cycle",
        distance_definition="Mean of fixed-center state radial distances for aligned delay windows wholly inside each cycle",
        center_definition="Arithmetic mean of all full-run valid coordinates separately per animal, representation and seed",
        selection="Adjacent complete opposite-direction endpoint-to-endpoint legs; matching is not applied",
        excluded_rule="No complete delay window inside cycle; at least one valid window required",
        linear_fit="Ordinary least-squares distance versus activity on cycle means; descriptive only",
        bootstrap="Conditional moving blocks of neighboring complete-cycle IDs; centers/model fixed",
        endpoint_fraction=args.endpoint_fraction,
        bootstrap_repetitions=args.bootstrap,
        cycle_block_cycles=args.cycle_block_cycles,
        technical_seeds=args.seeds,
    )
    lines = [
        "# Rat complete-cycle activity and radial distance",
        "",
        "Each point represents one complete return cycle. Activity is the mean across all neurons and raw bins within the cycle; radial distance is the mean Euclidean distance from delay-window states fully contained in that cycle to the fixed full-recording mean center. The center is not a fitted circle center, and radial distance is not a within-phase RMS radius. No behavioral matching is applied.",
        "",
        "| Rat | Complete cycles | Included | Excluded |",
        "|---|---:|---:|---:|",
    ]
    for rat, data in metadata.items():
        lines.append(f"| {rat.capitalize()} | {data['complete_cycles']} | {data['included_cycles']} | {data['excluded_cycles']} |")
    lines += ["", "| Rat | Seed | Representation | Mode | Block cycles | Spearman ρ | Conditional 95% interval |", "|---|---:|---|---|---:|---:|---|"]
    for row in metrics:
        rho = f"{row['spearman_rho']:.4f}" if row["spearman_rho"] is not None else "Unavailable"
        ci = f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]" if row["ci_low"] is not None else row["interval_status"]
        lines.append(f"| {row['rat']} | {row['seed']} | {row['representation']} | {row['mode']} | {row['block_cycles']} | {rho} | {ci} |")
    lines += [
        "",
        "Spearman correlation and ordinary least-squares lines are descriptive. Detrending fits linear time trends on original cycle midpoints. Intervals resample adjacent complete-cycle IDs in blocks; fixed centers, cycle detection and fitted representations are conditioned on. Cycles can remain time-dependent. Seeds are technical repeats; no independent-bin p value, causal inference or population significance is claimed.",
    ]
    with tempfile.TemporaryDirectory(prefix=".rat-cycles-", dir=destination.parent) as staging:
        staging = Path(staging)
        for name, rows in zip(names[:3], (points, metrics, audit)):
            write_csv(staging / name, rows)
        write_json(staging / names[3], info)
        stage_report_section(staging, destination, "cycle_radial", "\n".join(lines) + "\n")
        for name in names:
            (staging / name).replace(destination / name)
        existing["files"] = sorted(set(existing.get("files", [])) | set(names) | {"manifest.json"})
        existing["cycle_radial_analysis"] = dict(scope=info["scope"], rats=args.rats, seeds=args.seeds)
        write_json(staging / "manifest.json", existing)
        (staging / "manifest.json").replace(manifest_path)
    print(f"Cycle radial summary: {destination / names[4]}")
    return destination / names[4]


def calculate_activity_inputs(args):
    if args.activity_input is not None and len(args.rats) != 1:
        raise ValueError("--activity-input requires exactly one rat.")
    destination = args.output_dir or args.results_root / "figures/calc"
    for rat in args.rats:
        source = args.activity_input or args.data_root / "rat" / f"{rat}.jl"
        calculate_activity(source, destination / "activity" / rat, rat=rat, chunk_size=args.activity_chunk_size)


def prepare_main_cycle_sources(args):
    folder = args.output_dir or args.results_root / "figures/calc"
    metadata = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    if "achilles" not in metadata["animal_data"]:
        raise ValueError("Achilles identity is missing from comparison.json")
    identity = metadata["animal_data"]["achilles"]
    registered = []
    for seed in args.seeds:
        values = calculate_main_cycle_radial(folder, identity, seed)
        arrays = {key: values.pop(key) for key in ("activity", "radial", "time")}
        path = folder / f"main_cycle_radial_seed_{seed}.npz"
        np.savez_compressed(path, **arrays)
        meta_path = path.with_suffix(".json")
        write_json(
            meta_path,
            dict(
                identity=identity,
                statistics=values,
                arrays_sha256=file_sha256(path),
                source_sha256={
                    name: file_sha256(folder / name)
                    for name in ("rat_cycle_radial_activity.csv", "rat_cycle_radial_metrics.csv", "rat_cycle_radial_metadata.json")
                },
            ),
        )
        registered.extend([path.name, meta_path.name])
    register_calculation_files(folder, registered)


# =============================================================================
# Comparison, Stage Audits, and Cross-Animal Consistency
# =============================================================================


CONSISTENCY_COLUMNS = (
    ("cebra", "cebra", "lmds", "CEBRA (behavior)"),
    ("marble", "marble", "lmds", "MARBLE"),
    ("bcne", "bcne", "lmds", "BCNE"),
    ("geotrinity_lmds", "geotrinity", "lmds", "GeoTrinity"),
)


def compare(root, rats=RATS, methods=METHODS, seeds=SEEDS, layout="lmds", k=36, allow_partial=False, *, geotrinity_root=None):
    from sklearn.neighbors import KNeighborsRegressor

    if len(set(methods)) != len(methods) or len(set(rats)) != len(rats) or len(set(seeds)) != len(seeds):
        raise ValueError("Methods, rats and seeds must be unique")
    if not seeds or k < 1:
        raise ValueError("At least one seed and a positive k are required")
    evaluable = [m for m in methods if m != "tphate"]
    if not evaluable:
        raise ValueError("T-PHATE has no eval workflow; select an evaluable method")
    blocks, missing, fingerprints = {}, [], {}
    for rat in rats:
        blocks[rat] = []
        for seed in seeds:
            block = []
            for method in evaluable:
                try:
                    run = load_run(root, rat, method, "eval", seed, layout, geotrinity_root=geotrinity_root)
                except FileNotFoundError:
                    missing.append(f"{rat}/{method}/eval/seed_{seed}")
                    continue
                identity = tuple(run["manifest"][key] for key in ("data_sha256", "raw_samples", "split_index", "neurons"))
                if rat in fingerprints and fingerprints[rat] != identity:
                    raise ValueError(f"Different data/split for {rat}")
                fingerprints[rat] = identity
                block.append((method, seed, run))
            if len(block) == len(evaluable):
                blocks[rat].extend(block)
        if not blocks[rat] and not allow_partial:
            raise FileNotFoundError(f"No complete comparison block for {rat}")
    if missing and not allow_partial:
        raise FileNotFoundError("Missing eval exports: " + ", ".join(missing))
    output = Path(root) / "figures/calc"
    metrics, summaries, predictions, matched = [], [], [], {}
    for rat, runs in blocks.items():
        if not runs:
            continue
        train_indices, trains = align_tables([run["train"] for _, _, run in runs])
        test_indices, tests = align_tables([run["test"] for _, _, run in runs])
        if len(train_indices) < k:
            raise ValueError(f"{rat}: k={k} exceeds {len(train_indices)} matched training samples")
        if len(np.unique(trains[0]["direction"])) != 2 or len(np.unique(tests[0]["direction"])) != 2:
            raise ValueError(f"{rat}: both directions must occur in matched train and test samples")
        matched[rat] = (train_indices, test_indices)
        for (method, seed, run), train, test in zip(runs, trains, tests):
            train_z = np.column_stack([train["embedding_1"], train["embedding_2"]])
            test_z = np.column_stack([test["embedding_1"], test["embedding_2"]])
            position = KNeighborsRegressor(n_neighbors=k, metric="cosine", algorithm="brute").fit(train_z, train["position"]).predict(test_z)
            direction = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute").fit(train_z, train["direction"]).predict(test_z)
            metrics.append(
                {
                    "rat": rat,
                    "method": method,
                    "seed": seed,
                    "position_mae_cm": float(np.abs(position - test["position"]).mean() * 100),
                    "direction_balanced_accuracy": float(balanced_accuracy_score(test["direction"], direction)),
                    "n_train": len(train),
                    "n_test": len(test),
                    "excluded_train": len(run["train"]) - len(train),
                    "excluded_test": len(run["test"]) - len(test),
                }
            )
            predictions.append((rat, method, seed, test_indices, test["position"], position, test["direction"], direction))
        for method in evaluable:
            values = [row for row in metrics if row["rat"] == rat and row["method"] == method]
            row = {"rat": rat, "method": method, "n_seeds": len(values)}
            for metric in ("position_mae_cm", "direction_balanced_accuracy"):
                scores = np.array([value[metric] for value in values])
                row[metric + "_mean"] = float(scores.mean())
                row[metric + "_seed_sd"] = float(scores.std(ddof=1)) if len(scores) > 1 else None
            summaries.append(row)
    if not metrics:
        raise FileNotFoundError("No complete matched comparison blocks")
    output.mkdir(parents=True, exist_ok=True)
    write_comparison_csv(output / artifact_name("comparison_seed_metrics.csv", layout), metrics)
    write_comparison_csv(output / artifact_name("comparison_animal_summary.csv", layout), summaries)
    for rat, (train, test) in matched.items():
        np.savez_compressed(output / artifact_name(f"comparison_{rat}_matched_indices.npz", layout), train=train, test=test)
    for rat, method, seed, indices, truth, position, labels, direction in predictions:
        folder = output / "comparison_predictions" / rat / method
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / artifact_name(f"seed_{seed}.csv", layout)).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["trial_index", "time_index", "position_true", "position_pred", "direction_true", "direction_pred"])
            writer.writerows(zip(np.zeros(len(indices), dtype=int), indices, truth, position, labels, direction))
    metadata = {
        "rats": list(rats),
        "methods": list(methods),
        "evaluable_methods": evaluable,
        "seeds": list(seeds),
        "layout": layout,
        "decoder_k": k,
        "decoder_metric": "cosine",
        "position_unit": "cm",
        "space": "2D",
        "missing_runs": missing,
        "matching": "common train/test behavior target indices across all retained methods and seeds within each rat",
        "schema_version": 3,
        "partial_policy": "omit entire rat/seed blocks if any evaluated method is missing",
        "animal_data": {
            rat: dict(zip(("data_sha256", "raw_samples", "split_index", "neurons"), identity))
            for rat, identity in fingerprints.items()
        },
        "uncertainty": "within-animal sample SD across seeds, ddof=1; animals are biological units",
    }
    metadata["source_sha256"] = {
        f"{rat}/{method}/{seed}/{split}": file_sha256(eval_embedding_path(run, method, split, layout))
        for rat, runs in blocks.items()
        for method, seed, run in runs
        for split in ("train", "test")
    }
    metadata["metrics_sha256"] = file_sha256(output / artifact_name("comparison_seed_metrics.csv", layout))
    (output / artifact_name("comparison.json", layout)).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = {artifact_name(name, layout) for name in ("comparison_seed_metrics.csv", "comparison_animal_summary.csv", "comparison.json")}
        files.update(artifact_name(f"comparison_{rat}_matched_indices.npz", layout) for rat in matched)
        files.update(
            str(Path("comparison_predictions") / rat / method / artifact_name(f"seed_{seed}.csv", layout))
            for rat, method, seed, *_ in predictions
        )
        manifest["files"] = sorted(set(manifest.get("files", [])) | files)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def add_period_metrics(store, identity, representation, features, times, groups, selection, periods):
    for period, (lower, upper), rows in zip(periods, groups["bounds"], groups["rows"]):
        if len(rows) < 2:
            store.append(
                {**identity, "representation": representation, "selection": selection, "period": period, "status": "insufficient_samples", "samples": len(rows)}
            )
            continue
        values = features[rows]
        item = {
            **identity,
            "representation": representation,
            "selection": selection,
            "period": period,
            "lower_raw_bin": int(lower),
            "upper_raw_bin_exclusive": int(upper),
            "samples": len(rows),
            "status": "ok",
            **geometry(values),
        }
        if representation == "raw":
            item.update(mean_activity=float(values.mean()), slope_per_1000_bins=activity_slope(values.mean(1), times[rows]))
        store.append(item)


def early_late(store, uncertainty, identity, representation, features, times, groups, selection, args, rng):
    early, late = groups
    if min(len(early), len(late)) < 2:
        return
    before, after = geometry(features[early]), geometry(features[late])
    reference = getattr(args, "_reference_name", "early")
    for metric in ("rms_radius", "mean_activity"):
        if metric == "mean_activity" and representation != "raw":
            continue
        a = float(features[early].mean()) if metric == "mean_activity" else before[metric]
        b = float(features[late].mean()) if metric == "mean_activity" else after[metric]
        value = ratio(b, a)
        row = {
            **identity,
            "representation": representation,
            "selection": selection,
            "metric": metric,
            "reference_period": reference,
            "reference_start": getattr(args, "_reference_start", 0),
            "reference_stop": args._half,
            "late_over_reference": value,
            "reference_value": a,
            "late_value": b,
            "early_samples": len(early),
            "late_samples": len(late),
        }
        store.append(row)
        if metric in ("mean_activity", "rms_radius"):
            interval = bootstrap_ratio(features[early], features[late], times[early], times[late], metric, args, rng)
            uncertainty.append(
                {
                    **identity,
                    "representation": representation,
                    "selection": selection,
                    "reference_period": reference,
                    "metric": metric + f"_late_over_{reference}",
                    "estimate": value,
                    **interval,
                }
            )
    center_shift = float(np.linalg.norm(features[late].mean(0) - features[early].mean(0)))
    store.append(
        {
            **identity,
            "representation": representation,
            "selection": selection,
            "metric": "centroid_displacement",
            "distance": center_shift,
            "reference_period": reference,
            "distance_over_reference_radius": ratio(center_shift, before["rms_radius"]),
        }
    )


def consistency_groups(table, strata, start, stop, args, rng, audit, indices):
    output = []
    for count in args.consistency_windows:
        edges = np.linspace(start, stop, count + 1, dtype=int)
        groups = [np.flatnonzero(windows_inside(table, a, b)) for a, b in zip(edges[:-1], edges[1:])]
        matched = match_groups(groups, strata, rng, args.min_samples, args.min_coverage, audit, f"consistency_{count}_windows")
        for selection, selected in (("unmatched", groups), ("matched_windows", matched)):
            if selected is not None:
                for i, ids in enumerate(selected):
                    indices[f"consistency_{count}_{selection}_{i}"] = table["time_index"][ids]
            output.append((count, selection, edges, selected))
    return output


def add_consistency(features, x, table, setups, identity, representation, args, stores):
    mean_activity = x.mean(1)
    cumulative = np.r_[0.0, np.cumsum(mean_activity, dtype=float)]
    starts, ends = table["window_start"].astype(int), table["window_end"].astype(int)
    label_times = table["time_index"].astype(int)
    activity = dict(anchor=mean_activity[label_times], delay_mean=(cumulative[ends + 1] - cumulative[starts]) / (ends - starts + 1))
    for count, selection, edges, groups in setups:
        base = {**identity, "representation": representation, "selection": selection, "windows": count}
        if groups is None or any(len(ids) < args.min_samples for ids in groups):
            stores["consistency_metrics"].append({**base, "status": "insufficient_window_samples_or_behavior_coverage"})
            continue
        times = (edges[:-1] + edges[1:]) / 2
        radii = np.asarray([np.sqrt(np.mean(np.sum((features[ids] - features[ids].mean(0)) ** 2, axis=1))) for ids in groups])
        for i, ids in enumerate(groups):
            stores["consistency_windows"].append(
                {
                    **base,
                    "window": i,
                    "start": int(edges[i]),
                    "stop": int(edges[i + 1]),
                    "samples": len(ids),
                    "rms_radius": float(radii[i]),
                    "anchor_activity": float(activity["anchor"][ids].mean()),
                    "delay_mean_activity": float(activity["delay_mean"][ids].mean()),
                }
            )
        for activity_name, values in activity.items():
            means = np.asarray([values[ids].mean() for ids in groups])
            for mode in ("raw", "detrended", "difference"):
                a, r, t = (np.diff(means), np.diff(radii), times[1:]) if mode == "difference" else (means, radii, times)
                estimate = consistency_stat(a, r, t, mode)
                for block in args.consistency_blocks:
                    rng = np.random.default_rng(args.match_seed + count * 100 + block)
                    draws = []
                    enough = len(a) // block >= args.min_units
                    if estimate is not None and enough:
                        for _ in range(args.bootstrap):
                            beginnings = rng.integers(0, len(a) - block + 1, int(np.ceil(len(a) / block)))
                            ids = np.concatenate([np.arange(j, j + block) for j in beginnings])[: len(a)]
                            value = consistency_stat(a[ids], r[ids], t[ids], mode)
                            if value is not None:
                                draws.append(value)
                    valid = len(draws) >= max(20, args.bootstrap // 2)
                    ci = np.percentile(draws, [2.5, 97.5]) if valid else [None, None]
                    stores["consistency_metrics"].append(
                        {
                            **base,
                            "activity": activity_name,
                            "mode": mode,
                            "spearman_rho": estimate,
                            "block_windows": block,
                            "repetitions": args.bootstrap,
                            "valid_resamples": len(draws),
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                            "status": "ok" if estimate is not None else "constant_or_insufficient_series",
                            "interval_status": "ok" if valid else "disabled" if not args.bootstrap else "insufficient_blocks_or_resamples",
                            "interval": "conditional_moving_block_percentile_95",
                        }
                    )


def reference_period(args, rat):
    if rat in args.window_rats:
        return "window_reference"
    if rat in args.last_half_rats:
        return "late_reference"
    return "middle" if rat in args.middle_late_rats else "early"


def calculate_animal(rat, args, output, stores, provenance):
    raw_path = args.data_root / "rat" / f"{rat}.jl"
    x, labels, digest = load_raw(raw_path)
    n = len(x)
    middle_late = rat in args.middle_late_rats
    last_half = rat in args.last_half_rats
    reference_start, half = (
        (n // 2, n // 2 + (n - n // 2) // 2)
        if last_half
        else (n // 3, 2 * n // 3)
        if middle_late
        else (0, n // 2)
    )
    windowed = rat in args.window_rats
    analysis_stop = int(n * args.window_range[1]) if windowed else n
    if windowed:
        reference_start = int(n * args.window_range[0])
        half = reference_start + (analysis_stop - reference_start) // 2
    reference = reference_period(args, rat)
    restricted = middle_late or last_half or windowed
    pair_selection = "matched_comparison" if restricted else "matched_halves"
    if (analysis_stop - reference_start) // args.stages < 2:
        raise ValueError(f"{rat}: too few time bins for {args.stages} stages")
    args._half = half
    args._reference_start, args._reference_name = reference_start, reference
    rng = np.random.default_rng(args.match_seed)
    strata, speed, speed_edges = behavior_strata(labels, args.position_bins, args.speed_bins, reference_start, analysis_stop)
    cycles, legs, cycle_ids_raw, endpoints = find_cycles(labels, speed, args.endpoint_fraction, args.stop_threshold)
    bounds = [
        (int(a), int(b))
        for a, b in zip(
            np.linspace(reference_start, analysis_stop, args.stages + 1, dtype=int)[:-1],
            np.linspace(reference_start, analysis_stop, args.stages + 1, dtype=int)[1:],
        )
    ]
    periods = [f"stage_{i + 1}" for i in range(args.stages)] + [reference, "late"]
    all_bounds = bounds + [(reference_start, half), (half, analysis_stop)]
    raw_groups = [np.arange(a, b) for a, b in all_bounds]
    identity = dict(rat=rat, seed=None)
    add_period_metrics(
        stores["stage_metrics"],
        identity,
        "raw",
        x,
        np.arange(n),
        dict(bounds=[(reference_start, analysis_stop)], rows=[np.arange(reference_start, analysis_stop)]),
        "unmatched",
        ["retained" if restricted else "full"],
    )
    stores["uncertainty"].append(
        {
            **identity,
            "representation": "raw",
            "selection": "unmatched",
            "metric": "mean_activity_slope_per_1000_bins",
            "reference_period": reference,
            "estimate": activity_slope(x[reference_start:analysis_stop].mean(1), np.arange(reference_start, analysis_stop)),
            **bootstrap_slope(x[reference_start:analysis_stop].mean(1), args, rng, times=np.arange(reference_start, analysis_stop)),
        }
    )
    add_period_metrics(stores["stage_metrics"], identity, "raw", x, np.arange(n), dict(bounds=all_bounds, rows=raw_groups), "unmatched", periods)
    early_late(stores["early_late_metrics"], stores["uncertainty"], identity, "raw", x, np.arange(n), raw_groups[-2:], "unmatched", args, rng)
    stores["behavior_metrics"].extend(
        {"rat": rat, **unit} for unit in legs + cycles if unit["start"] >= reference_start and unit["stop"] <= analysis_stop
    )
    for period, (a, b) in zip(periods, all_bounds):
        stores["behavior_metrics"].append(
            dict(
                rat=rat,
                kind="period",
                period=period,
                start=a,
                stop=b,
                speed_mean=float(speed[a:b].mean()),
                speed_sd=float(speed[a:b].std()),
                stop_fraction=float(np.mean(speed[a:b] <= args.stop_threshold)),
                rightward_fraction=float(labels[a:b, 1].mean()),
                complete_cycles=sum(c["start"] >= a and c["stop"] <= b for c in cycles),
            )
        )
    runs = []
    for seed in args.seeds:
        try:
            run = load_run(args.results_root, rat, "geotrinity", "full", seed, args.layout)
            if not (run["folder"] / "geotrinity.pt").is_file():
                raise FileNotFoundError(run["folder"] / "geotrinity.pt")
        except FileNotFoundError as error:
            if not args.allow_partial:
                raise
            provenance["missing_runs"].append(dict(rat=rat, seed=seed, reason=str(error)))
            continue
        manifest = run["manifest"]
        if manifest["data_sha256"] != digest or manifest["raw_samples"] != n or manifest["neurons"] != x.shape[1]:
            raise ValueError(f"Source fingerprint/sample/neuron mismatch: {run['folder']}")
        times = run["full"]["time_index"].astype(int)
        for key, column in (("position", 0), ("direction", 1)):
            if not np.allclose(run["full"][key], labels[times, column], rtol=0, atol=1e-6):
                raise ValueError(f"Behavior labels disagree with raw archive: {run['folder']}")
        runs.append((seed, run))
    provenance["animals"][rat] = dict(
        data_path=str(raw_path),
        data_sha256=digest,
        raw_samples=n,
        neurons=x.shape[1],
        retained_seeds=[seed for seed, _ in runs],
        stage_bounds=bounds,
        half_boundary=half,
        endpoint_zones=endpoints,
        speed_unit="m/raw_bin",
        complete_cycles=sum(c["start"] >= reference_start and c["stop"] <= analysis_stop for c in cycles),
        sources=[str(run["folder"]) for _, run in runs],
        analysis_start=reference_start,
        analysis_stop=analysis_stop,
        reference_period=reference,
        reference_bounds=[reference_start, half],
        late_bounds=[half, analysis_stop],
        time_window_selection="exploratory_after_inspecting_full_recording" if restricted else "original_halves",
    )
    if not runs:
        return
    common = runs[0][1]["full"]["time_index"].astype(int)
    for _, run in runs[1:]:
        common = np.intersect1d(common, run["full"]["time_index"].astype(int))
    if len(common) < args.min_samples:
        raise ValueError(f"Too few common source indices for {rat}")
    table = runs[0][1]["full"]
    table = table[np.searchsorted(table["time_index"], common)]
    consistency_table = table.copy()
    consistency_common = common.copy()
    for _, run in runs[1:]:
        full_part = run["full"][np.searchsorted(run["full"]["time_index"], consistency_common)]
        if any(not np.array_equal(consistency_table[key], full_part[key]) for key in ("window_start", "window_end")):
            raise ValueError(f"Full-recording consistency contexts differ across seeds: {rat}")
    retained = windows_inside(table, reference_start, analysis_stop)
    table, common = table[retained], common[retained]
    if len(common) < args.min_samples:
        raise ValueError(f"Too few retained common source indices for {rat}")
    for _, run in runs[1:]:
        part = run["full"][np.searchsorted(run["full"]["time_index"], common)]
        if any(not np.array_equal(table[key], part[key]) for key in ("window_start", "window_end")):
            raise ValueError(f"Delay contexts differ across model seeds: {rat}")
    local_strata = strata[common]
    groups = [np.flatnonzero(windows_inside(table, a, b)) for a, b in all_bounds]
    audit = []
    matched_stages = match_groups(groups[: args.stages], local_strata, rng, args.min_samples, args.min_coverage, audit, "all_stages")
    matched_halves = match_groups(groups[-2:], local_strata, rng, args.min_samples, args.min_coverage, audit, f"{reference}_late")
    stores["matching_audit"].append(
        dict(
            rat=rat,
            context="window_support",
            original_samples=analysis_stop - reference_start,
            common_support_samples=len(common),
            retained_samples=len(common),
            excluded_samples=analysis_stop - reference_start - len(common),
            status="ok",
            shared_strata=len(np.unique(local_strata)),
        )
    )
    index_data = dict(
        common_time_indices=common,
        cycle_id=cycle_ids_raw,
        speed=speed,
        speed_quantile_boundaries=speed_edges,
        position=labels[:, 0],
        direction=labels[:, 1].astype(int),
    )
    for period, ids, (a, b) in zip(periods, groups, all_bounds):
        index_data[f"{period}_unmatched"] = common[ids]
        stores["matching_audit"].append(
            dict(
                rat=rat,
                context="stage_boundary",
                period=period,
                original_samples=int(np.sum((common >= a) & (common < b))),
                retained_samples=len(ids),
                excluded_samples=int(np.sum((common >= a) & (common < b))) - len(ids),
                status="ok",
            )
        )
    selections = [("unmatched", groups, periods, all_bounds)]
    if matched_stages is not None:
        selections.append(("matched_stages", matched_stages, periods[: args.stages], bounds))
    if matched_halves is not None:
        selections.append((pair_selection, matched_halves, periods[-2:], all_bounds[-2:]))
    for selection, selected, names, ranges in selections[1:]:
        for name, ids in zip(names, selected):
            index_data[f"{name}_{selection}"] = common[ids]
        add_period_metrics(stores["stage_metrics"], identity, "raw", x[common], common, dict(rows=selected, bounds=ranges), selection, names)
    if matched_halves is not None:
        early_late(stores["early_late_metrics"], stores["uncertainty"], identity, "raw", x[common], common, matched_halves, pair_selection, args, rng)
    stores["matching_audit"].extend({"rat": rat, **row} for row in audit)
    consistency_strata, _, consistency_speed_edges = behavior_strata(labels, args.position_bins, args.speed_bins)
    index_data["consistency_speed_quantile_boundaries"] = consistency_speed_edges
    index_data["consistency_common_time_indices"] = consistency_common
    audit_consistency = []
    setups = consistency_groups(
        consistency_table,
        consistency_strata[consistency_common],
        0,
        n,
        args,
        np.random.default_rng(args.match_seed),
        audit_consistency,
        index_data,
    )
    stores["matching_audit"].extend({"rat": rat, **row} for row in audit_consistency)
    add_consistency(x[consistency_common], x, consistency_table, setups, identity, "raw", args, stores)
    np.savez_compressed(output / "indices" / f"{rat}.npz", **index_data)
    provenance["animals"][rat].update(
        dict(
            data_path=str(raw_path),
            data_sha256=digest,
            raw_samples=n,
            neurons=x.shape[1],
            retained_seeds=[seed for seed, _ in runs],
            common_windows=len(common),
            stage_bounds=bounds,
            half_boundary=half,
            endpoint_zones=endpoints,
            speed_unit="m/raw_bin",
            matching_reused_across_model_seeds=True,
            consistency_bounds=[0, n],
            consistency_common_windows=len(consistency_common),
            complete_cycles=sum(c["start"] >= reference_start and c["stop"] <= analysis_stop for c in cycles),
            sources=[str(run["folder"]) for _, run in runs],
        )
    )
    latent_dimension = None
    for seed, run in runs:
        print(f"Calculating {rat} seed={seed}: existing latent artifacts", flush=True)
        latent = load_latent(run)
        if latent_dimension is not None and latent.shape[1] != latent_dimension:
            raise ValueError(f"Latent dimensions differ across model seeds: {rat}")
        latent_dimension = latent.shape[1]
        consistency_indices = np.searchsorted(run["full"]["time_index"], consistency_common)
        consistency_latent = latent[consistency_indices]
        consistency_coordinates = np.column_stack([run["full"]["embedding_1"], run["full"]["embedding_2"]])[consistency_indices]
        for representation, values in (("latent", consistency_latent), (args.layout, consistency_coordinates)):
            add_consistency(values, x, consistency_table, setups, dict(rat=rat, seed=seed), representation, args, stores)
        del consistency_latent
        indices = np.searchsorted(run["full"]["time_index"], common)
        latent = latent[indices]
        coordinates_arr = np.column_stack([run["full"]["embedding_1"], run["full"]["embedding_2"]])[indices]
        for representation, features in (("latent", latent), (args.layout, coordinates_arr)):
            ident = dict(rat=rat, seed=seed)
            add_period_metrics(
                stores["stage_metrics"],
                ident,
                representation,
                features,
                common,
                dict(bounds=[(reference_start, analysis_stop)], rows=[np.arange(len(common))]),
                "unmatched",
                ["retained" if restricted else "full"],
            )
            for selection, selected, names, ranges in selections:
                add_period_metrics(stores["stage_metrics"], ident, representation, features, common, dict(rows=selected, bounds=ranges), selection, names)
            for selection, selected in (("unmatched", groups[-2:]), (pair_selection, matched_halves)):
                if selected is not None:
                    early_late(stores["early_late_metrics"], stores["uncertainty"], ident, representation, features, common, selected, selection, args, rng)
        del latent


def comparison_seed_summaries(rows):
    groups = {}
    for row in rows:
        if row.get("status") != "ok" or row.get("seed") is None:
            continue
        key = tuple(row[k] for k in ("rat", "representation", "selection", "period"))
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        item = dict(zip(("rat", "representation", "selection", "period"), key))
        item["n_technical_seeds"] = len(group)
        for metric in ("rms_radius",):
            values = [row[metric] for row in group if row[metric] is not None]
            item[metric + "_mean"] = float(np.mean(values)) if values else None
            item[metric + "_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(item)
    return output


def write_summary(output, stores, args, provenance):
    lines = [
        "# Rat activity and representation audit",
        "",
        "## Time windows",
        "",
        "| Rat | Reference | Reference raw bins [start, stop) | Late raw bins [start, stop) | Excluded initial bins |",
        "|---|---|---|---|---:|",
    ]
    for rat, info in provenance["animals"].items():
        lines.append(f"| {rat.capitalize()} | {info['reference_period']} | {info['reference_bounds']} | {info['late_bounds']} | {info['analysis_start']} |")
    if args.middle_late_rats or args.last_half_rats or args.window_rats:
        lines += [
            "",
            "Animals selected by --middle-late-rats compare middle/last thirds; --last-half-rats compares the two equal parts of the retained second half; --window-rats splits the specified range equally. Stages and behavior matching are recomputed within each retained interval. Actual periods are in the table above; they can differ between animals. This is a post-hoc exploratory analysis, not a preregistered confirmation.",
        ]
    lines += [
        "",
        "## Descriptive results",
        "",
        "| Rat | Selection | Activity late/reference | Within-recording 95% block interval |",
        "|---|---|---:|---|",
    ]
    for row in stores["early_late_metrics"]:
        if row["representation"] != "raw" or row["metric"] != "mean_activity":
            continue
        interval = next(
            (
                i
                for i in stores["uncertainty"]
                if i["rat"] == row["rat"]
                and i["representation"] == "raw"
                and i["selection"] == row["selection"]
                and i["metric"] == f"mean_activity_late_over_{row.get('reference_period', 'early')}"
            ),
            {},
        )
        ci = f"{interval['ci_low']:.3f}–{interval['ci_high']:.3f}" if interval.get("status") == "ok" else "Unavailable"
        value = row["late_over_reference"]
        lines.append(
            f"| {row['rat'].capitalize()} | {row['selection']} | {value:.4f} | {ci} |"
            if value is not None
            else f"| {row['rat'].capitalize()} | {row['selection']} | Undefined | {ci} |"
        )
    lines += [
        "",
        "## Representation changes",
        "",
        "Values are model-seed means ± seed SD where multiple seeds exist; raw activity is counted once.",
        "",
        "| Rat | Selection | Representation | Seeds | Radius late/reference |",
        "|---|---|---|---:|---:|",
    ]
    groups = {}
    for row in stores["early_late_metrics"]:
        if row["metric"] == "rms_radius" and row.get("late_over_reference") is not None:
            key = tuple(row[name] for name in ("rat", "selection", "representation"))
            groups.setdefault(key, {}).setdefault(row["metric"], []).append(row["late_over_reference"])

    def display(values):
        if not values:
            return "Unavailable"
        return f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}" if len(values) > 1 else f"{values[0]:.4f}"

    for (rat, selection, representation), values in groups.items():
        radius = values.get("rms_radius", [])
        count = "—" if representation == "raw" else str(len(radius))
        lines.append(f"| {rat.capitalize()} | {selection} | {representation} | {count} | {display(radius)} |")
    lines += [
        "",
        "## Interpretation contract",
        "",
        "- Read stage_metrics.csv and early_late_metrics.csv jointly: centered RMS radius measures within-period spread; centroid displacement measures translation.",
        "- Matching uses the intersection of position × direction × backward-speed strata. Stage and early/late matching are performed separately; indices are frozen across model seeds. Matching restricts conclusions to shared behavior support.",
        "- Raw unmatched means use all original bins within the declared retained period, including those without a valid delay anchor. Matched raw/model metrics use common valid anchors; windows cannot cross retained-period, stage or comparison-period edges.",
        "- Radius comparisons use fixed full-recording coordinates with within-period centering and no phase-wise scaling/refitting. Raw features are current-bin activity; latent features encode delay windows, so these representations have different temporal contexts.",
        "- Conditional percentile intervals resample original contiguous time blocks for activity/radius ratios; these are not significance tests and exclude model and matching uncertainty.",
        "- Four rats are biological units; seeds are technical repeats. Seed means/SD are in seed_summary.csv. Raw/activity/behavior rows are not duplicated per seed. No time-bin/seed pseudoreplication or automatic population-significance claim is made.",
        "- Speed and duration are in m/raw bin and raw bins; a stop is defined by the configured threshold, not inferred task proficiency. Track endpoints come from observed position extrema.",
        "- reference_period and late_over_reference explicitly distinguish early from middle. Stage 1 is the first stage of the retained interval, not necessarily the recording start.",
        "",
        "## Availability",
        "",
    ]
    for row in stores["matching_audit"]:
        if row["status"] != "ok":
            lines.append(f"- {row['rat']} / {row['context']} / group {row['group']}: {row['status']}")
    for missing in provenance["missing_runs"]:
        lines.append(f"- Missing: {missing}")
    lines += [
        "",
        "## Activity–radius consistency",
        "",
        "Consistency covers the FULL recording for every animal, independent of the retained interval used for the reference/late comparisons.",
        "Activity and radius use the same saved delay windows; time_index is always floor((window_start + window_end) / 2). Delay-mean activity averages every original bin within each window; anchor activity and raw-feature radius use its lower-center behavior target. Radius is centered within each analysis window.",
        f"Nonoverlapping window counts 6/10/14 assess scale sensitivity (10 primary). Behavioral matching equalizes position/direction/speed strata across all windows and is frozen across seeds. Minimum matched samples per group: {args.min_samples}; minimum retained fraction: {args.min_coverage:g}. Insufficient shared strata or samples are reported as unavailable.",
        "Raw, linearly detrended and adjacent-difference Spearman correlations are distinct analyses. Conditional moving-block intervals resample window pairs (differences are computed before resampling); detrending is refitted in each resample. Short sequences and block-length sensitivity limit inference. No p values or cross-animal pooled significance are calculated.",
        "These analyses describe activity–representation association only; they do not infer mechanisms. Full-recording representations remain fixed, and temporal contexts differ from the raw-feature baseline.",
        "",
        "| Rat | Selection | Representation | Activity | Raw rho | Detrended rho | Difference rho |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for rat in args.rats:
        for selection in ("unmatched", "matched_windows"):
            for representation in ("raw", "latent", args.layout):
                rows = [
                    r
                    for r in stores["consistency_metrics"]
                    if r["rat"] == rat
                    and r["windows"] == 10
                    and r["selection"] == selection
                    and r["representation"] == representation
                    and r.get("activity") == "delay_mean"
                    and r.get("block_windows") == 2
                ]
                cells = [
                    display([r["spearman_rho"] for r in rows if r.get("mode") == mode and r.get("spearman_rho") is not None])
                    for mode in ("raw", "detrended", "difference")
                ]
                lines.append(f"| {rat.capitalize()} | {selection} | {representation} | delay_mean | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Outputs",
        "",
        "Tables, original source indices and matching audits are saved alongside this report. Config and manifest record analysis parameters and original run paths. No GeoTrinity models were trained or checkpoint files rewritten.",
        "",
        "Seed SD describes technical variation within each animal, not biological uncertainty.",
    ]
    update_report_section(output / REPORT_NAME, "main_summary", "\n".join(lines) + "\n")


def load_full(root, data_root, methods=METHODS):
    methods = tuple(methods)
    runs, records, missing = {}, {}, []
    for rat in RATS:
        raw, labels, digest = load_raw(Path(data_root) / "rat" / f"{rat}.jl")
        speed = np.abs(np.diff(labels[:, 0], prepend=labels[0, 0]))
        cycles, _, _, _ = find_cycles(labels, speed)
        records[rat] = dict(raw=raw, labels=labels, digest=digest, cycles=cycles)
        for method in methods:
            for seed in SEEDS:
                try:
                    run = load_run(root, rat, method, "full", seed, "lmds")
                except FileNotFoundError as error:
                    missing.append(dict(rat=rat, method=method, seed=seed, file=str(error.filename)))
                    continue
                meta = run["manifest"]
                if meta["data_sha256"] != digest or meta["raw_samples"] != len(raw) or meta["neurons"] != raw.shape[1]:
                    raise ValueError(f"Raw data mismatch for {rat}/{method}/{seed}")
                runs[rat, method, seed] = run
        available = [run for (r, _, _), run in runs.items() if r == rat]
        if not available:
            raise FileNotFoundError(f"No full embeddings for {rat}")
        common, aligned = align_tables([run["full"] for run in available])
        if len(common) < 30:
            raise ValueError(f"Insufficient shared full-run samples for {rat}")
        for run, table in zip(available, aligned):
            run["aligned"] = table
        records[rat]["common"] = common
        reference = runs.get((rat, "geotrinity", 123)) or available[0]
        records[rat]["context"] = reference["aligned"]
        print(f"{rat}: {len(common)} common anchors, {len(cycles)} complete cycles", flush=True)
    return runs, records, missing


def compute_metrics(runs, records, methods=METHODS):
    methods = tuple(methods)
    rsa, seed_rows, cross, stage, trust = [], [], [], [], []
    for rat in RATS:
        rec = records[rat]
        raw, common = rec["raw"], rec["common"]
        rng = np.random.default_rng(123)
        chosen = np.sort(rng.choice(len(common), min(TRUST_SAMPLES, len(common)), replace=False))
        x = raw[common[chosen].astype(int)]
        if len(chosen) <= 2 * TRUST_K:
            raise ValueError(f"Too few shared anchors for trustworthiness: {rat}")
        for method in methods:
            for seed in SEEDS:
                run = runs.get((rat, method, seed))
                if run is None:
                    continue
                table = run["aligned"]
                z = coordinates(table)
                for direction in (0, 1):
                    bins = behavior_bin(table["position"])
                    centers, physical = [], []
                    for b in range(POSITION_BINS):
                        mask = (bins == b) & (table["direction"] == direction)
                        if mask.any():
                            centers.append(z[mask].mean(axis=0))
                            physical.append(table["position"][mask].mean())
                    rho = np.nan
                    if len(centers) >= 4:
                        rho = float(spearmanr(pdist(np.asarray(centers)), pdist(np.asarray(physical)[:, None])).statistic)
                    rsa.append(dict(rat=rat, method=method, seed=seed, direction=direction, n_bins=len(centers), rsa=rho))
                trust.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        n=len(chosen),
                        k=TRUST_K,
                        trustworthiness=evaluate_neighborhood_preservation(x, z[chosen], k=TRUST_K, metrics=("trustworthiness",))["trustworthiness"],
                    )
                )
                context = rec["context"]
                groups = groups_for_cycles(context, rec["cycles"])
                valid = groups >= 0
                target_times = table["time_index"]
                stage_labels = np.minimum((target_times / len(raw) * 3).astype(int), 2)
                stage_start = np.minimum((context["window_start"] / len(raw) * 3).astype(int), 2)
                stage_end = np.minimum((context["window_end"] / len(raw) * 3).astype(int), 2)
                valid &= (stage_start == stage_labels) & (stage_end == stage_labels)
                unique_groups = np.unique(groups[valid])
                y, X, group = stage_labels[valid], z[valid], groups[valid]
                pred = np.full(len(y), -1, dtype=int)
                folds = min(5, len(unique_groups))
                if folds >= 2 and len(np.unique(y)) == 3:
                    for train, test in GroupKFold(folds).split(X, y, group):
                        if len(np.unique(y[train])) < 2 or len(train) < 36:
                            continue
                        pred[test] = KNeighborsClassifier(n_neighbors=36, metric="euclidean", algorithm="kd_tree").fit(X[train], y[train]).predict(X[test])
                keep = pred >= 0
                score = float(balanced_accuracy_score(y[keep], pred[keep])) if keep.any() and len(np.unique(y[keep])) == 3 else np.nan
                stage.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        balanced_accuracy=score,
                        scored_samples=int(keep.sum()),
                        complete_cycles=len(unique_groups),
                        folds=folds,
                    )
                )
            for a, b in itertools.combinations(SEEDS, 2):
                ra, rb = runs.get((rat, method, a)), runs.get((rat, method, b))
                if ra is None or rb is None:
                    continue
                ta, tb = ra["aligned"], rb["aligned"]
                train = rec["context"]["window_end"] < len(raw) * 0.7
                test = rec["context"]["window_start"] >= len(raw) * 0.8
                za, zb = coordinates(ta), coordinates(tb)
                score = float(r2_score(zb[test], LinearRegression().fit(za[train], zb[train]).predict(za[test]))) if train.sum() >= 3 and test.sum() >= 3 else np.nan
                seed_rows.append(dict(rat=rat, method=method, seed_source=a, seed_target=b, r2=score, n_train=int(train.sum()), n_test=int(test.sum())))
        print(f"{rat}: RSA, seed alignment, stage and trustworthiness complete", flush=True)
    for method in methods:
        for seed in SEEDS:
            for source, target in itertools.combinations(RATS, 2):
                a, b = runs.get((source, method, seed)), runs.get((target, method, seed))
                if a is None or b is None:
                    continue
                for src, dst, source_run, target_run in ((source, target, a, b), (target, source, b, a)):
                    tr1 = templates(source_run["aligned"], records[src]["cycles"], 0, records[src]["context"])
                    tr2 = templates(target_run["aligned"], records[dst]["cycles"], 0, records[dst]["context"])
                    te1 = templates(source_run["aligned"], records[src]["cycles"], 1, records[src]["context"])
                    te2 = templates(target_run["aligned"], records[dst]["cycles"], 1, records[dst]["context"])
                    keys = sorted(set(tr1) & set(tr2) & set(te1) & set(te2))
                    score = np.nan
                    if len(keys) >= 8 and len({k[0] for k in keys}) == 2:
                        xtr = np.array([tr1[k] for k in keys])
                        ytr = np.array([tr2[k] for k in keys])
                        xte = np.array([te1[k] for k in keys])
                        yte = np.array([te2[k] for k in keys])
                        score = float(r2_score(yte, LinearRegression().fit(xtr, ytr).predict(xte)))
                    cross.append(dict(method=method, seed=seed, source=src, target=dst, common_bins=len(keys), r2=score))
    return rsa, seed_rows, cross, stage, trust


def read_predictions(root, methods=EVAL_METHODS):
    methods = tuple(methods)
    base = Path(root) / "figures/calc"
    meta = json.loads((base / "comparison.json").read_text(encoding="utf-8"))
    if meta["layout"] != "lmds":
        raise ValueError("Expected LMDS main comparison predictions")
    predictions = {}
    for rat in RATS:
        canonical = None
        for method in methods:
            for seed in SEEDS:
                path = base / "comparison_predictions" / rat / method / f"seed_{seed}.csv"
                rows = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
                names = ("time_index", "position_true", "position_pred", "direction_true", "direction_pred")
                if not set(names) <= set(rows.dtype.names or ()) or not all(np.isfinite(rows[n]).all() for n in names):
                    raise ValueError(f"Invalid prediction file: {path}")
                if canonical is None:
                    canonical = rows
                elif (
                    not np.array_equal(canonical["time_index"], rows["time_index"])
                    or not np.allclose(canonical["position_true"], rows["position_true"], atol=1e-6, rtol=0)
                    or not np.array_equal(canonical["direction_true"], rows["direction_true"])
                ):
                    raise ValueError(f"Prediction source indices/labels differ: {path}")
                predictions[rat, method, seed] = rows
    return predictions


def calculate_position_consistency(root, dimensions=2, runs_3d=None, seed=123, separate_seed=False, methods=METHODS):
    """S8 row 3: the MARBLE notebook consistency protocol on saved 2D/3D layouts."""
    root = Path(root)
    selected_methods = set(methods)
    columns = [col for col in CONSISTENCY_COLUMNS if col[1] in selected_methods]
    if not columns:
        raise ValueError(f"No consistency columns match requested methods: {methods}")
    scores, source, provenance, ranges = [], [], [], {}
    recording_ids = {}
    if dimensions not in (2, 3) or (dimensions == 3 and runs_3d is None):
        raise ValueError("3D consistency requires validated 3D runs")
    suffix = f"{dimensions}d" + (f"_seed{seed}" if separate_seed else "")
    for key, method, layout, _title in columns:
        runs = [load_run(root, rat, method, "full", seed, layout) for rat in RATS] if dimensions == 2 else [runs_3d[rat, key] for rat in RATS]
        for rat, run in zip(RATS, runs):
            manifest = run["manifest"]
            identity = tuple(manifest[field] for field in ("data_sha256", "raw_samples", "neurons"))
            if rat in recording_ids and recording_ids[rat] != identity:
                raise ValueError(f"Inconsistent S8 recording identity: {rat}")
            recording_ids[rat] = identity
            if dimensions == 3:
                path = run["path"]
            else:
                folder = run["folder"] / layout if method == "geotrinity" else run["folder"]
                path = folder / ("embedding.csv" if method == "geotrinity" else f"{method}_embedding.csv")
                if not path.exists():
                    path = folder / "embedding.csv"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = manifest.get("file_sha256", {}).get(path.name)
            if expected and digest != expected:
                raise ValueError(f"Embedding hash mismatch: {path}")
            provenance.append(
                dict(
                    method=key,
                    rat=rat,
                    seed=seed,
                    path=str(path),
                    sha256=digest,
                    data_sha256=manifest["data_sha256"],
                    samples=len(run["full"]),
                )
            )
        z = [np.column_stack([run["full"][f"embedding_{i}"] for i in range(1, dimensions + 1)]) for run in runs]
        positions = [run["full"]["position"] for run in runs]
        templates_out, edges, details = position_consistency_templates(z, positions)
        ranges[key] = edges.tolist()
        for rat, template, occupancy in zip(RATS, templates_out, details):
            for value, info in zip(template, occupancy):
                source.append(dict(method=key, rat=rat, seed=seed, **info, **{f"embedding_{i + 1}": float(v) for i, v in enumerate(value)}))
        for i, src in enumerate(RATS):
            for j, dst in enumerate(RATS):
                if i == j:
                    continue
                model = LinearRegression().fit(templates_out[i], templates_out[j])
                scores.append(dict(method=key, source=src, target=dst, seed=seed, n_templates=len(templates_out[i]), r2=float(model.score(templates_out[i], templates_out[j]))))
    calc = root / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    write_csv(calc / f"rat_cross_animal_position_consistency_{suffix}.csv", scores)
    write_csv(calc / f"rat_cross_animal_position_templates_{suffix}.csv", source)
    write_json(
        calc / f"rat_cross_animal_position_consistency_{suffix}_metadata.json",
        dict(
            figure="rat_supp_S8",
            seed=seed,
            embedding_dim=dimensions,
            mode="full",
            protocol="MARBLE public multianimal_consistency notebook / CEBRA position-only consistency",
            position_edges=100,
            templates_per_animal=99,
            normalize="L2 norm of each bin mean",
            direction_used=False,
            empty_bin_neighbor_radii=[0, 1, 2],
            fit="ordinary least squares with intercept",
            scoring="same templates used for fitting; no holdout",
            procrustes=False,
            bins_by_method=ranges,
            runs=provenance,
            methods=[dict(key=k, title=t) for k, _, _, t in columns],
            deviations=[
                *(["2D instead of the paper 3D"] if dimensions == 2 else []),
                "existing trained models; original training settings not reproduced",
                "CEBRA-Time unavailable; BCNE and GeoTrinity added",
                "T-PHATE excluded because the Cicero full run is unavailable",
                "public notebook scoring path, not an added Procrustes step",
            ],
            reference_notebook="https://github.com/Dynamics-of-Neural-Systems-Lab/MARBLE/blob/main/examples/rat_hippocampus/multianimal_consistency.ipynb",
            reference_metrics="https://github.com/AdaptiveMotorControlLab/CEBRA/blob/main/cebra/integrations/sklearn/metrics.py",
            reference_helpers="https://github.com/AdaptiveMotorControlLab/CEBRA/blob/main/cebra/integrations/sklearn/helpers.py",
        ),
    )
    manifest_path = calc / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = {
            f"rat_cross_animal_position_consistency_{suffix}.csv",
            f"rat_cross_animal_position_templates_{suffix}.csv",
            f"rat_cross_animal_position_consistency_{suffix}_metadata.json",
        }
        manifest["files"] = sorted(set(manifest.get("files", [])) | files)
        write_json(manifest_path, manifest)
    return scores


def calculate_position_consistency_multiseed(root, methods=METHODS):
    """S8 row 3: independent 2D consistency calculations for all three seeds."""
    calc = Path(root) / "figures/calc"
    rows, per_seed = [], []
    for seed in SEEDS:
        rows.extend(calculate_position_consistency(root, seed=seed, separate_seed=True, methods=methods))
        per_seed.append(json.loads((calc / f"rat_cross_animal_position_consistency_2d_seed{seed}_metadata.json").read_text(encoding="utf-8")))
        print(f"S8 2D consistency: seed {seed} complete", flush=True)
    summary = summarize_seed_scores(rows, ("r2",), ("method", "source", "target"))
    write_csv(calc / "rat_cross_animal_position_consistency_2d.csv", rows)
    write_csv(calc / "rat_cross_animal_position_consistency_2d_summary.csv", summary)
    merge_seed_csv([calc / f"rat_cross_animal_position_templates_2d_seed{seed}.csv" for seed in SEEDS], calc / "rat_cross_animal_position_templates_2d.csv")
    metadata = dict(per_seed[0])
    metadata.pop("seed", None)
    metadata.update(
        seeds=list(SEEDS),
        runs=[run for meta in per_seed for run in meta["runs"]],
        bins_by_seed={str(seed): meta["bins_by_method"] for seed, meta in zip(SEEDS, per_seed)},
        aggregation="equal-weight mean and sample SD (ddof=1) of three independent seed scores",
        figure_row=3,
    )
    metadata.pop("bins_by_method", None)
    names = [
        "rat_cross_animal_position_consistency_2d.csv",
        "rat_cross_animal_position_consistency_2d_summary.csv",
        "rat_cross_animal_position_templates_2d.csv",
    ]
    metadata["output_sha256"] = {name: file_sha256(calc / name) for name in names}
    write_json(calc / "rat_cross_animal_position_consistency_2d_metadata.json", metadata)
    register_calculation_files(calc, names + ["rat_cross_animal_position_consistency_2d_metadata.json"])
    return summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--core-only", action="store_true", help="Calculate only the original activity/geometry audit.")
    result.add_argument("--activity-only", action="store_true", help="Calculate raw activity and SG/linear trends only.")
    result.add_argument("--activity-input", type=Path, help="Explicit .jl or activity CSV; requires one rat.")
    result.add_argument("--activity-chunk-size", type=int, default=2048)
    result.add_argument("--data-root", type=Path, default=ROOT / "data")
    result.add_argument("--results-root", type=Path, default=ROOT / "results/rat")
    result.add_argument("--output-dir", type=Path, default=None)
    result.add_argument("--device", default="auto")
    result.add_argument("--cross-rat-geometry", action="store_true", help="Calculate held-out cross-rat hidden geometry")
    result.add_argument("--neighborhood-only", action="store_true", help="Calculate 2D continuity and trustworthiness")
    result.add_argument("--supp-metrics-only", action="store_true", help="Calculate S6/S7 source tables")
    result.add_argument("--cross-rat-hidden-only", action="store_true", help="Calculate S8 row 2 behavior-calibrated hidden-space transfer")
    result.add_argument("--position-consistency-2d-multiseed-only", action="store_true", help="Recalculate S8 row 3 using three full-run seeds")
    result.add_argument("--eval-prepare", dest="prepare_eval_anchors", action="store_true", help="Create common train/test anchors for held-out decoding")
    result.add_argument("--eval-decoding", dest="calculate_eval_decoding", action="store_true", help="Calculate aligned hidden and 2D held-out decoding metrics")
    result.add_argument(
        "--position-decoding-cycles-only",
        action="store_true",
        help="Calculate the Achilles hidden-space decoding source for the main figure",
    )
    result.add_argument("--comparison-only", action="store_true", help="Recompute cross-method held-out decoding")
    result.add_argument("--cycle-metrics-only", action="store_true", help="Calculate Full cycle structure and Eval position-error tables for S9.")
    result.add_argument("--cycle-radial-only", action="store_true", help="Compute one activity/radial point per complete return cycle for selected rats")
    result.add_argument("--cycle-block-cycles", nargs="+", type=int, default=[2, 3])
    result.add_argument("--overwrite", action="store_true", help="Recompute in staging, then replace only files declared by the previous calc manifest")
    result.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    _add_methods_arg(result, choices=METHODS)
    result.add_argument(
        "--middle-late-rats",
        nargs="*",
        choices=RATS,
        default=[],
        help="Exploratory: exclude first third for these rats, compare middle and last thirds",
    )
    result.add_argument(
        "--last-half-rats",
        nargs="*",
        choices=RATS,
        default=[],
        help="Exploratory: exclude first half, compare the two halves of the retained interval",
    )
    result.add_argument(
        "--window-rats",
        nargs="*",
        choices=RATS,
        default=[],
        help="Exploratory: retain --window-range for these rats and compare its equal halves",
    )
    result.add_argument("--window-range", nargs=2, type=float, default=[0.5, 0.8], metavar=("START", "STOP"))
    result.add_argument(
        "--consistency-windows",
        nargs="+",
        type=int,
        default=[6, 10, 14],
        help="Nonoverlapping equal-width window counts; 10 is the primary descriptive scale",
    )
    result.add_argument("--consistency-blocks", nargs="+", type=int, default=[2, 3])
    result.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    result.add_argument("--layout", choices=("lmds",), default="lmds")
    result.add_argument("--stages", type=int, default=5)
    result.add_argument("--position-bins", type=int, default=20)
    result.add_argument("--speed-bins", type=int, default=3)
    result.add_argument("--match-seed", type=int, default=123)
    result.add_argument("--min-samples", type=int, default=30)
    result.add_argument("--min-coverage", type=float, default=0.0, help="Optional retained-fraction cutoff; default 0 disables this cutoff")
    result.add_argument("--endpoint-fraction", type=float, default=0.05)
    result.add_argument("--stop-threshold", type=float, default=0.001, help="Operational stop threshold in m/raw bin")
    result.add_argument("--bootstrap", type=int, default=200)
    result.add_argument("--block-bins", type=int, default=256)
    result.add_argument("--min-units", type=int, default=4)
    result.add_argument("--allow-partial", action="store_true")
    return result


def run_stage(argv=None, *, args=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv) if args is None else args
    methods = resolve_methods(getattr(args, "methods", None), METHODS)
    eval_methods = [m for m in EVAL_METHODS if m in methods]
    if args.cycle_metrics_only:
        if set(args.rats) != set(RATS) or set(args.seeds) != set(SEEDS) or args.layout != "lmds":
            argument_parser.error("S9 cycle metrics require all four rats, seeds 123/456/789 and LMDS.")
        return calculate_cycle_metrics(args.results_root, args.data_root, args.output_dir, methods=methods)
    if args.activity_only:
        return calculate_activity_inputs(args)
    if args.cross_rat_geometry:
        return calculate_cross_animal_geometry(args.results_root, methods=eval_methods)
    if args.neighborhood_only:
        return calculate_neighborhood_continuity(args.results_root, args.data_root, methods=methods)
    if args.position_consistency_2d_multiseed_only:
        return calculate_position_consistency_multiseed(args.results_root, methods=methods)
    if args.cross_rat_hidden_only:
        return calculate_cross_rat_hidden_decoding(args.results_root, methods=eval_methods)
    if args.supp_metrics_only:
        return calculate_supp_metrics(args.results_root, args.data_root, methods=methods)
    if args.prepare_eval_anchors and args.calculate_eval_decoding:
        argument_parser.error("Choose --eval-prepare or --eval-decoding")
    if args.prepare_eval_anchors:
        return prepare_eval_anchors(args.results_root, args.data_root, methods=eval_methods)
    if args.calculate_eval_decoding:
        return calculate_eval_decoding(args.results_root, methods=eval_methods)
    if args.position_decoding_cycles_only:
        return position_decoding_cycles(args.results_root, args.data_root, layout=args.layout, methods=eval_methods)
    if args.comparison_only:
        return compare(args.results_root, args.rats, methods, args.seeds, args.layout, 36, args.allow_partial)
    if len(set(args.rats)) != len(args.rats) or len(set(args.seeds)) != len(args.seeds):
        argument_parser.error("Animals and seeds must be unique")
    if len(set(args.middle_late_rats)) != len(args.middle_late_rats) or not set(args.middle_late_rats) <= set(args.rats):
        argument_parser.error("--middle-late-rats must be unique and included in --rats")
    if len(set(args.last_half_rats)) != len(args.last_half_rats) or not set(args.last_half_rats) <= set(args.rats):
        argument_parser.error("--last-half-rats must be unique and included in --rats")
    if set(args.last_half_rats) & set(args.middle_late_rats):
        argument_parser.error("--last-half-rats and --middle-late-rats must not overlap")
    if len(set(args.window_rats)) != len(args.window_rats) or not set(args.window_rats) <= set(args.rats):
        argument_parser.error("--window-rats must be unique and included in --rats")
    if set(args.window_rats) & (set(args.last_half_rats) | set(args.middle_late_rats)):
        argument_parser.error("Window selections must not overlap")
    if not 0 <= args.window_range[0] < args.window_range[1] <= 1:
        argument_parser.error("--window-range requires 0 <= START < STOP <= 1")
    if any(getattr(args, key) < 1 for key in ("position_bins", "speed_bins", "min_samples", "block_bins", "min_units")):
        argument_parser.error("Bin counts, min-samples, block-bins and min-units must be positive")
    if (
        args.stages < 2
        or args.bootstrap < 0
        or args.min_units < 2
        or args.match_seed < 0
        or args.stop_threshold < 0
        or not np.isfinite(args.stop_threshold)
        or not 0 <= args.min_coverage <= 1
        or not 0 < args.endpoint_fraction < 0.5
    ):
        argument_parser.error("Invalid analysis parameters")
    if (
        len(set(args.consistency_windows)) != len(args.consistency_windows)
        or any(v < 5 for v in args.consistency_windows)
        or len(set(args.consistency_blocks)) != len(args.consistency_blocks)
        or any(v < 1 for v in args.consistency_blocks)
    ):
        argument_parser.error("Consistency window counts must be unique and >=5; blocks unique and positive")
    if len(set(args.cycle_block_cycles)) != len(args.cycle_block_cycles) or any(b < 1 for b in args.cycle_block_cycles):
        argument_parser.error("--cycle-block-cycles must be unique positive integers")
    destination = args.output_dir or args.results_root / "figures/calc"
    if args.cycle_radial_only:
        if args.middle_late_rats or args.last_half_rats or args.window_rats or args.layout != "lmds":
            argument_parser.error("Cycle radial analysis uses full recordings with LMDS and no time overrides")
        return calculate_cycle_radial(args, destination)
    previous_files = []
    previous = {}
    if destination.exists() and any(destination.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Output is not empty: {destination}; use --overwrite or another --output-dir")
        if (destination / "manifest.json").is_file():
            previous = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            if previous.get("biological_unit") != "rat" or not previous.get("files"):
                raise ValueError("--overwrite requires a previous rat-calc manifest with a managed file list")
            core_names = {
                "manifest.json",
                REPORT_NAME,
                "config.json",
                "stage_metrics.csv",
                "early_late_metrics.csv",
                "behavior_metrics.csv",
                "uncertainty.csv",
                "matching_audit.csv",
                "consistency_windows.csv",
                "consistency_metrics.csv",
                "seed_summary.csv",
                "decoding_metrics.csv",
                "predictions.csv",
                "neuron_metrics.csv",
            }
            previous_files = [name for name in previous["files"] if name in core_names or name.startswith("indices/")]
    temporary = None
    if args.overwrite:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent)
    output = Path(temporary.name) if temporary else destination
    output.mkdir(parents=True, exist_ok=True)
    (output / "indices").mkdir(exist_ok=True)
    if temporary:
        source_report = destination / REPORT_NAME
        if source_report.is_symlink():
            raise ValueError(f"Refusing symlink report: {source_report}")
        if source_report.is_file():
            shutil.copy2(source_report, output / REPORT_NAME)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["output_dir"] = str(destination)
    write_json(output / "config.json", config)
    stores = {
        name: []
        for name in (
            "stage_metrics",
            "early_late_metrics",
            "behavior_metrics",
            "uncertainty",
            "matching_audit",
            "consistency_windows",
            "consistency_metrics",
        )
    }
    provenance = dict(
        status="running",
        schema_version=3,
        animals={},
        missing_runs=[],
        biological_unit="rat",
        technical_repeat="model_seed",
        bootstrap_units="original_time_blocks",
        consistency_scope="full_recording_all_stages",
        information_preservation_claim="not_automatically_tested",
        metabolic_claim="not_measured",
    )
    write_json(output / "manifest.json", provenance)
    try:
        for rat in args.rats:
            print(f"Analyzing {rat}; no GeoTrinity training", flush=True)
            try:
                calculate_animal(rat, args, output, stores, provenance)
            except FileNotFoundError as error:
                if not args.allow_partial:
                    raise
                provenance["missing_runs"].append(dict(rat=rat, reason=str(error)))
        if not stores["stage_metrics"]:
            raise FileNotFoundError("No rat activity data available")
        for name, rows in stores.items():
            write_csv(output / f"{name}.csv", rows)
        write_csv(output / "seed_summary.csv", comparison_seed_summaries(stores["stage_metrics"]))
        write_summary(output, stores, args, provenance)
        provenance.update(
            status="complete",
            partial=bool(provenance["missing_runs"]),
            files=[str(p.relative_to(output)) for p in sorted(output.rglob("*")) if p.is_file()],
        )
        if temporary:
            preserved = set(previous.get("files", [])) - set(previous_files)
            for key, value in previous.items():
                if key not in provenance and key != "files":
                    provenance[key] = value
            provenance["files"] = sorted(set(provenance["files"]) | preserved)
        write_json(output / "manifest.json", provenance)
        if temporary:
            publish_outputs(output, destination, previous_files)
    except Exception as error:
        provenance.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(output / "manifest.json", provenance)
        raise
    finally:
        if temporary:
            temporary.cleanup()
    print(f"Rat calculation outputs: {destination}")
    return destination


def figure_readiness(args):
    """Check saved prerequisites without fitting or rendering any layout."""
    root = args.results_root
    calc = args.output_dir or root / "figures/calc"
    requested_methods = getattr(args, "methods", None)
    checked_methods = (
        resolve_methods(requested_methods, METHODS)
        if requested_methods is not None
        else list(METHODS)
    )

    def files(paths):
        missing = [str(path) for path in paths if not path.is_file()]
        return dict(ready=not missing, missing=missing)

    figures = {}
    for rat in args.rats:
        figures[f"activity/{rat}"] = files([calc / "activity" / rat / name for name in ("activity_trends.csv", "summary.json")])
    for figure, mode, filename in [("S1", "full", "embedding.csv"), ("S4", "eval", "test_embedding.csv")]:
        inputs = []
        for rat in args.rats:
            if figure == "S1":
                inputs.append(calc / "activity" / rat / "activity_trends.csv")
            for seed in args.seeds:
                folder = run_folder(root, rat, "geotrinity", mode, seed)
                inputs += [folder / "manifest.json", folder / "metrics.json", folder / args.layout / filename]
                if figure == "S4":
                    inputs.append(folder / args.layout / "train_embedding.csv")
        figures[figure] = files(inputs)
    methods_2d, methods_3d = [], []
    for rat in args.rats:
        for method in checked_methods:
            if (rat, method) == ("cicero", "tphate"):
                continue
            folder = run_folder(root, rat, method, "full", 123)
            if method == "geotrinity":
                for layout in ("lmds",):
                    methods_2d += [folder / "manifest.json", folder / layout / "embedding.csv"]
                    methods_3d += [folder / layout / "embedding_3D.csv", folder / layout / "config_3D.json", folder / "manifest.json"]
            else:
                path = folder / f"{method}_embedding.csv"
                methods_2d += [folder / "manifest.json", path if path.exists() else folder / "embedding.csv"]
                methods_3d += [folder / f"{method}_embedding_3D.csv", folder / "manifest_3D.json"]
    figures["S2"], figures["S3"] = files(methods_2d), files(methods_3d)
    requirements = {
        "S5": ("manifest.json", "rat_cycle_radial_activity.csv", "rat_cycle_radial_metrics.csv", "rat_cycle_radial_metadata.json"),
        "S6": (
            "rat_neighborhood_trustworthiness.csv",
            *S9_PLOT_INPUTS,
            "representation_metrics/2D/seed_consistency.csv",
            "representation_metrics/2D/roll_shift.csv",
        ),
        "S7": (
            "representation_metrics/hidden/decoding.csv",
            "representation_metrics/hidden/cycle_consistency.csv",
            "representation_metrics/hidden/roll_shift.csv",
            "representation_metrics/hidden/calibration.csv",
        ),
        "S8": (
            "rat_cross_animal_template_alignment.csv",
            "rat_cross_animal_hidden_position_summary.csv",
            "rat_cross_animal_position_consistency_2d_summary.csv",
            "rat_cross_animal_hidden_position_metadata.json",
            "rat_cross_animal_position_consistency_2d_metadata.json",
        ),
        "main": (
            artifact_name("comparison.json", args.layout),
            "rat_eval_decoding_seed_metrics.csv",
            "rat_position_rsa.csv",
            "rat_cross_animal_geometry_summary.csv",
            "main_cycle_radial_seed_123.npz",
            "main_cycle_radial_seed_123.json",
            artifact_name("rat_position_decoding_cycles_source.csv", args.layout),
            artifact_name("rat_position_decoding_cycles_metadata.json", args.layout),
        ),
    }
    for figure, names in requirements.items():
        figures[figure] = files([calc / name for name in names])
    figures["S9"] = s9_readiness(calc)
    main_embeddings = []
    for method in checked_methods:
        folder = run_folder(root, "achilles", method, "full", 123)
        if method == "geotrinity":
            diff_path = folder / f"diffusion_train_{args.layout}.csv"
            if not diff_path.is_file() and (folder / args.layout / f"diffusion_train_{args.layout}.csv").is_file():
                diff_path = folder / args.layout / f"diffusion_train_{args.layout}.csv"
            main_embeddings += [
                folder / "manifest.json",
                folder / args.layout / "embedding.csv",
                diff_path,
            ]
        else:
            path = folder / f"{method}_embedding.csv"
            main_embeddings += [folder / "manifest.json", path if path.exists() else folder / "embedding.csv"]
    figures["main"]["missing"] += files(main_embeddings)["missing"] + files(
        [calc / "activity" / "achilles" / name for name in ("activity_trends.csv", "summary.json")]
    )["missing"]
    figures["main"]["ready"] = not figures["main"]["missing"]
    return figures


def calculate_representation_metrics(root, data_root, *, rats=RATS, seeds=SEEDS, device="auto", methods=("geotrinity",)):
    representation_metrics_main(
        [
            "--results-root",
            str(root),
            "--data-root",
            str(data_root),
            "--rats",
            *rats,
            "--seeds",
            *map(str, seeds),
            "--methods",
            *methods,
            "--device",
            device,
        ]
    )


def run_all_calculations(args):
    """Prepare numerical sources for main/supp figures; leave 3D fitting separate."""
    methods = resolve_methods(getattr(args, "methods", None), METHODS)
    eval_methods = [m for m in EVAL_METHODS if m in methods]
    destination = args.output_dir or args.results_root / "figures/calc"
    report = dict(rats=args.rats, seeds=args.seeds, methods=methods, completed=[], reused=[], failed=[])

    def perform(name, work):
        try:
            work()
        except Exception as error:
            report["failed"].append(dict(stage=name, error=f"{type(error).__name__}: {error}"))
        else:
            report["completed"].append(name)

    manifest = destination / "manifest.json"
    if manifest.is_file() and not args.overwrite and json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
        report["reused"].append("core audit; use --overwrite to refresh its managed files")
    else:
        perform("core audit", lambda: run_stage(args=args))
    for rat in args.rats:
        job = SimpleNamespace(**vars(args))
        job.rats = [rat]
        perform(f"activity/{rat}", lambda job=job: calculate_activity_inputs(job))
    perform("comparison", lambda: compare(args.results_root, args.rats, methods, args.seeds, args.layout, 36, args.allow_partial))
    cycle_files = ("rat_cycle_radial_activity.csv", "rat_cycle_radial_metrics.csv", "rat_cycle_radial_metadata.json")
    if all((destination / name).is_file() for name in cycle_files) and not args.overwrite:
        report["reused"].append("cycle radial tables; use --overwrite to refresh")
    else:
        perform("cycle radial", lambda: calculate_cycle_radial(args, destination))
    if "achilles" in args.rats:
        perform("main cycle sources", lambda: prepare_main_cycle_sources(args))
    stages = [
        ("representation metrics", lambda: calculate_supp_metrics(args.results_root, args.data_root, methods=methods)),
        ("neighborhood metrics", lambda: calculate_neighborhood_continuity(args.results_root, args.data_root, methods=methods)),
        ("common eval anchors", lambda: prepare_eval_anchors(args.results_root, args.data_root, methods=eval_methods)),
        ("held-out decoding", lambda: calculate_eval_decoding(args.results_root, methods=eval_methods)),
        ("position decoding cycles", lambda: position_decoding_cycles(args.results_root, args.data_root, layout=args.layout, methods=eval_methods)),
        ("cross-rat hidden decoding", lambda: calculate_cross_rat_hidden_decoding(args.results_root, methods=eval_methods)),
        ("cross-rat geometry", lambda: calculate_cross_animal_geometry(args.results_root, methods=eval_methods)),
        ("cross-rat 2D consistency", lambda: calculate_position_consistency_multiseed(args.results_root, methods=methods)),
        (
            "supplementary representation metrics",
            lambda: calculate_representation_metrics(args.results_root, args.data_root, rats=args.rats, seeds=args.seeds, device=args.device, methods=eval_methods),
        ),
    ]
    for name, work in stages:
        perform(name, work)
    if set(args.rats) == set(RATS) and set(args.seeds) == set(SEEDS) and args.layout == "lmds":
        if cycle_tables_readiness(destination)["ready"] and not args.overwrite:
            report["reused"].append("cycle metrics tables; use --overwrite to refresh")
        else:
            perform("cycle metrics", lambda: calculate_cycle_metrics(args.results_root, args.data_root, destination, methods=methods))
    report["figures"] = figure_readiness(args)
    report["status"] = "partial" if report["failed"] or any(not row["ready"] for row in report["figures"].values()) else "complete"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "preparation_report.json", report)
    print(
        f'Rat calculations: {report["status"]}; completed={len(report["completed"])}, '
        f'failed={len(report["failed"])}; {destination / "preparation_report.json"}'
    )
    return destination


def calc_comparison_main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if len(set(args.rats)) != len(args.rats) or len(set(args.seeds)) != len(args.seeds):
        argument_parser.error("Animals and seeds must be unique.")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds) or args.activity_chunk_size < 1:
        argument_parser.error("Seeds must be 32-bit nonnegative integers; activity chunks must be positive.")
    if args.activity_input is not None and len(args.rats) != 1:
        argument_parser.error("--activity-input requires exactly one rat.")
    modes = (
        "core_only",
        "activity_only",
        "cross_rat_geometry",
        "neighborhood_only",
        "position_consistency_2d_multiseed_only",
        "cross_rat_hidden_only",
        "supp_metrics_only",
        "prepare_eval_anchors",
        "calculate_eval_decoding",
        "position_decoding_cycles_only",
        "comparison_only",
        "cycle_metrics_only",
        "cycle_radial_only",
    )
    if any(getattr(args, name) for name in modes):
        return run_stage(args=args)
    if args.output_dir is not None:
        argument_parser.error("For full preparation use --results-root; --output-dir is for individual stages.")
    return run_all_calculations(args)


# =============================================================================
# Held-Out Evaluation and Representation Metrics
# =============================================================================


def load_position_decoding_latents(reference, train, test):
    """Load cached encoder outputs, validating chronological window alignment."""
    import torch

    path = reference["folder"] / "geotrinity.pt"
    from geotrinity.utils.checkpoint import torch_load_checkpoint
    checkpoint = torch_load_checkpoint(path, map_location="cpu", mmap=True)
    stored = checkpoint["artifacts"]["latent"]
    train_z = stored["train_latent"].detach().cpu().numpy()
    test_z = stored["test_latent"].detach().cpu().numpy()
    if (
        train_z.ndim != 2
        or test_z.ndim != 2
        or train_z.shape[1] != test_z.shape[1]
        or len(train_z) != len(train)
        or len(test_z) != len(test)
        or not np.isfinite(train_z).all()
        or not np.isfinite(test_z).all()
    ):
        raise ValueError("Latent decoding: invalid cached train/test encoder outputs")
    metadata = checkpoint["train_window_metadata"]
    starts = metadata["starts"].cpu().numpy()
    ends = metadata["ends"].cpu().numpy()
    if (
        not np.array_equal(starts, train["window_start"])
        or not np.array_equal(ends, train["window_end"])
        or not np.array_equal((starts + ends) // 2, train["time_index"])
    ):
        raise ValueError("Latent decoding: checkpoint training windows differ from exported rows")
    span = int(ends[0] - starts[0] + 1)
    stride = int(metadata["stride"])
    boundary = reference["manifest"]["split_index"]
    total = reference["manifest"]["raw_samples"]
    expected = np.arange(boundary, total - span + 1, stride)
    if bool(metadata["ensure_full_coverage"]) and (not len(expected) or expected[-1] != total - span):
        expected = np.r_[expected, total - span]
    if (
        not np.array_equal(expected, test["window_start"])
        or not np.array_equal(expected + span - 1, test["window_end"])
        or not np.array_equal((2 * expected + span - 1) // 2, test["time_index"])
    ):
        raise ValueError("Latent decoding: test exports differ from chronological window schedule")
    return train_z, test_z


def cross_rat_template_mapping(source_features, target_features, source_labels, target_labels, alpha=1.0):
    """Fit target-to-source Ridge using training-only position/direction means."""
    from sklearn.linear_model import Ridge

    def means(features, labels):
        bins = behavior_bin(labels[:, 0])
        return {
            (direction, bin_id): features[mask].mean(axis=0)
            for direction in (0, 1)
            for bin_id in range(POSITION_BINS)
            if (mask := ((labels[:, 1] == direction) & (bins == bin_id))).any()
        }

    source = means(source_features, source_labels)
    target = means(target_features, target_labels)
    keys = sorted(set(source) & set(target))
    if len(keys) < 8 or len({key[0] for key in keys}) != 2:
        raise ValueError("Insufficient shared training position/direction templates")
    mapping = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(
        np.array([target[key] for key in keys]),
        np.array([source[key] for key in keys]),
    )
    return mapping, keys


def summarize_seed_scores(rows, metrics, group_keys, seeds=SEEDS):
    """Equal-weight seed means and sample SDs; reject missing or duplicate seeds."""
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_keys)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, values in groups.items():
        if len(values) != len(seeds) or {int(row["seed"]) for row in values} != set(seeds):
            raise ValueError(f"Incomplete or duplicate seed scores: {key}")
        item = {name: value for name, value in values[0].items() if name != "seed"}
        item["n_seeds"] = len(values)
        for name in metrics:
            data = np.array([float(row[name]) for row in values])
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite seed score: {key}/{name}")
            item[name] = float(data.mean())
            item[name + "_sd"] = float(data.std(ddof=1))
        if "common_templates" in item:
            counts = [int(row["common_templates"]) for row in values]
            item["common_templates_min"], item["common_templates_max"] = min(counts), max(counts)
        summary.append(item)
    return summary


def position_decoding_cycles(root, data_root=ROOT / "data", *, layout="lmds", geotrinity_root=None, methods=EVAL_METHODS):
    """Compare native representations on common held-out position targets."""
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    if not methods:
        raise ValueError("No evaluable methods requested for position_decoding_cycles")
    ref_method = "geotrinity" if "geotrinity" in methods else methods[0]
    folder = run_folder(root, "achilles", ref_method, "eval", 123, geotrinity_root=geotrinity_root)
    reference = {"folder": folder, "manifest": json.loads((folder / "manifest.json").read_text(encoding="utf-8"))}
    raw, labels, raw_digest = load_raw(Path(data_root) / "rat/achilles.jl")
    manifest = reference["manifest"]
    if raw.shape != (manifest["raw_samples"], manifest["neurons"]) or raw_digest != manifest["data_sha256"]:
        raise ValueError("Position decoding: raw data shape differs from the saved run")
    cycles, _, _, _ = find_cycles(labels, np.abs(np.diff(labels[:, 0], prepend=labels[0, 0])))
    cycles = [cycle for cycle in cycles if cycle["start"] >= manifest["split_index"]]
    if not cycles:
        return
    runs = []
    for method in methods:
        if method == "geotrinity":
            tfolder = run_folder(root, "achilles", "geotrinity", "eval", 123, geotrinity_root=geotrinity_root)
            tmanifest = json.loads((tfolder / "manifest.json").read_text(encoding="utf-8"))
            runs.append(
                dict(
                    folder=tfolder,
                    manifest=tmanifest,
                    train=read_embedding(tfolder / layout / "train_embedding.csv"),
                    test=read_embedding(tfolder / layout / "test_embedding.csv"),
                )
            )
        else:
            runs.append(load_run(root, "achilles", method, "eval", 123, layout))
    identity = ("data_sha256", "raw_samples", "split_index", "neurons")
    for run in runs:
        if any(run["manifest"][key] != manifest[key] for key in identity):
            raise ValueError("Position decoding: methods use different data or chronological splits")
    train_indices, trains = align_tables([run["train"] for run in runs])
    test_indices, tests = align_tables([run["test"] for run in runs])
    calc_dir = Path(root) / "figures/calc"
    index_path = calc_dir / "eval_anchors/achilles.npz"
    with np.load(index_path) as saved:
        if not np.array_equal(saved["train"], train_indices) or not np.array_equal(saved["test"], test_indices):
            raise ValueError("Main figure and S8 hidden decoding use different anchors; recompute with consistent inputs")
    index_hash = file_sha256(index_path)
    if (
        (train_indices < 0).any()
        or (train_indices >= manifest["split_index"]).any()
        or (test_indices < manifest["split_index"]).any()
        or (test_indices >= len(raw)).any()
    ):
        raise ValueError("Position decoding: common target indices cross the train/test split")
    for indices, tables in ((train_indices, trains), (test_indices, tests)):
        if not np.allclose(tables[0]["position"], labels[indices, 0], rtol=0, atol=1e-6):
            raise ValueError("Position decoding: common labels differ from the raw recording")
    decoder_k = 36
    begin, end = cycles[0]["start"], cycles[-1]["stop"]
    ticks = np.arange(begin, end)
    cycle_ids = np.full(len(ticks), -1, dtype=int)
    for number, cycle in enumerate(cycles, 1):
        cycle_ids[cycle["start"] - begin : cycle["stop"] - begin] = number
    truth = np.where(cycle_ids > 0, labels[begin:end, 0], np.nan)
    keep = (test_indices >= begin) & (test_indices < end)
    decoded_by_method, details = {}, {}
    for method, run, train, test in zip(methods, runs, trains, tests):
        prediction_file = calc_dir / "eval_predictions" / "achilles" / method / "seed_123.csv"
        prediction_metadata = json.loads(prediction_file.with_suffix(".json").read_text(encoding="utf-8"))
        prediction_table = np.atleast_1d(np.genfromtxt(prediction_file, delimiter=",", names=True))
        if (
            not all(np.isfinite(prediction_table[key]).all() for key in ("time_index", "position_true", "position_pred"))
            or not np.array_equal(prediction_table["time_index"], test_indices)
            or not np.allclose(prediction_table["position_true"], test["position"], rtol=0, atol=1e-6)
            or not np.array_equal(prediction_table["direction_true"], test["direction"])
        ):
            raise ValueError(f"Invalid S8 prediction indices or labels for {method}")
        model_path = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5", "geotrinity": "geotrinity.pt"}[method]
        if (
            prediction_metadata["model_sha256"] != file_sha256(model_path)
            or prediction_metadata["data_sha256"] != manifest["data_sha256"]
            or prediction_metadata["indices_sha256"] != index_hash
            or prediction_metadata["n_common_train"] != len(train_indices)
            or prediction_metadata["n_common_test"] != len(test_indices)
            or prediction_metadata["decoder_k"] != decoder_k
            or prediction_metadata["decoder_metric"] != "cosine"
        ):
            raise ValueError(f"Stale S8 hidden decoding results for {method}; rerun S8 calculation")
        predicted = prediction_table["position_pred"]
        dimensions = int(prediction_metadata["dimensions"])
        feature_source = str(model_path)
        representation = "Transformer latent" if method == "geotrinity" else "Pre-projection hidden features"
        decoded = np.full(len(ticks), np.nan)
        decoded[test_indices[keep] - begin] = predicted[keep]
        decoded[cycle_ids < 0] = np.nan
        covered = np.isfinite(decoded)
        if not covered.any():
            raise ValueError(f"Position decoding: no complete-cycle predictions for {method}")
        decoded_by_method[method] = decoded
        details[method] = dict(
            representation=representation,
            dimensions=int(dimensions),
            folder=str(run["folder"]),
            n_train=len(train_indices),
            n_test=len(test_indices),
            feature_source=feature_source,
            plotted_prediction_samples=int(covered.sum()),
            mae_cm=float(np.abs(decoded[covered] - truth[covered]).mean() * 100),
        )
    bin_seconds = 0.025
    time = (ticks - begin) * bin_seconds
    name = "rat_position_decoding_cycles"
    calc = Path(root) / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    source = artifact_name(f"{name}_source.csv", layout)
    with (calc / source).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "time_index", "time_seconds", "cycle_number", "position_true_m", "position_decoded_m", "prediction_available"])
        for method in methods:
            decoded = decoded_by_method[method]
            for index in np.flatnonzero(cycle_ids > 0):
                valid = bool(np.isfinite(decoded[index]))
                writer.writerow([method, ticks[index], time[index], cycle_ids[index], truth[index], decoded[index] if valid else "", valid])
    metadata = dict(
        rat="achilles",
        seed=123,
        task="heldout_position_decoding",
        methods=details,
        data_identity={key: manifest[key] for key in ("data_sha256", "raw_samples", "split_index", "neurons")},
        decoder_k=decoder_k,
        decoder_metric="cosine",
        decoder_weights="uniform",
        decoder_fit="common training samples only",
        bin_seconds=bin_seconds,
        complete_cycles=cycles,
        plotted_truth_samples=int(np.isfinite(truth).sum()),
        common_train_samples=len(train_indices),
        common_test_samples=len(test_indices),
        missing_prediction_policy="gaps; no interpolation or extrapolation",
        comparison_note="All methods use hidden features; baseline features are immediately before the final 2D projection; GeoTrinity uses encoder output; dimensions are not matched",
    )
    metadata_name = artifact_name(f"{name}_metadata.json", layout)
    write_json(calc / metadata_name, metadata)
    register_calculation_files(calc, [source, metadata_name])


def load_eval_runs(root, rat, methods=EVAL_METHODS):
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    if not methods:
        raise ValueError("No evaluable methods requested for load_eval_runs")
    runs = {(method, seed): load_run(root, rat, method, "eval", seed, "lmds") for method in methods for seed in SEEDS}
    identities = {tuple(r["manifest"][k] for k in ("data_sha256", "raw_samples", "split_index", "neurons")) for r in runs.values()}
    if len(identities) != 1:
        raise ValueError(f"{rat}: data identities or train/test splits differ")
    aligned = {}
    for split in ("train", "test"):
        times, tables = align_tables([r[split] for r in runs.values()])
        if len(times) < (36 if split == "train" else 1):
            raise ValueError(f"{rat}: insufficient common {split} samples")
        if len(np.unique(tables[0]["direction"])) != 2:
            raise ValueError(f"{rat}: both directions must occur in common {split} samples")
        aligned[split] = (times, dict(zip(runs, tables)))
    return runs, aligned


def prepare_eval_anchors(root, data_root=ROOT / "data", methods=EVAL_METHODS):
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    folder = Path(root) / "figures/calc/eval_anchors"
    folder.mkdir(parents=True, exist_ok=True)
    for rat in RATS:
        runs, aligned = load_eval_runs(root, rat, methods=methods)
        _, labels, digest = load_raw(Path(data_root) / "rat" / f"{rat}.jl")
        if any(run["manifest"]["data_sha256"] != digest for run in runs.values()):
            raise ValueError(f"{rat}: source data fingerprint differs")
        for split in ("train", "test"):
            times, tables = aligned[split]
            table = next(iter(tables.values()))
            if not np.allclose(table["position"], labels[times, 0], rtol=0, atol=1e-6) or not np.array_equal(table["direction"], labels[times, 1]):
                raise ValueError(f"{rat}: {split} labels differ from source data")
        np.savez_compressed(folder / f"{rat}.npz", train=aligned["train"][0], test=aligned["test"][0])
        print(f"{rat}: {len(aligned['train'][0])} training, {len(aligned['test'][0])} test anchors", flush=True)


def eval_decoding_comparison_rows(root, methods=EVAL_METHODS):
    """Validate that the saved 2D comparison is exactly the requested S8 input."""
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    root = Path(root)
    folder = root / "figures/calc"
    meta = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    if (
        meta.get("rats") != list(RATS)
        or not set(methods) <= set(meta.get("evaluable_methods", ()))
        or meta.get("seeds") != list(SEEDS)
        or meta.get("layout") != "lmds"
        or meta.get("decoder_k") != 36
        or meta.get("decoder_metric") != "cosine"
        or meta.get("missing_runs")
        or meta.get("space") != "2D"
    ):
        raise ValueError("2D comparison settings differ; rerun comparison")
    path = folder / "comparison_seed_metrics.csv"
    if meta.get("metrics_sha256") != file_sha256(path):
        raise ValueError("2D comparison metrics lack valid provenance; rerun comparison")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] in methods]
    lookup = {(row["rat"], row["method"], int(row["seed"])): row for row in rows}
    if len(rows) != len(RATS) * len(methods) * len(SEEDS) or len(lookup) != len(rows):
        raise ValueError("Incomplete or duplicate 2D comparison metrics")
    for rat in RATS:
        runs, aligned = load_eval_runs(root, rat, methods=methods)
        with np.load(folder / f"comparison_{rat}_matched_indices.npz") as saved:
            if any(not np.array_equal(saved[split], aligned[split][0]) for split in ("train", "test")):
                raise ValueError(f"{rat}: S8 and 2D comparison indices differ; rerun --comparison-only")
        for (method, seed), run in runs.items():
            identity = tuple(run["manifest"][key] for key in ("data_sha256", "raw_samples", "split_index", "neurons"))
            recorded = meta["animal_data"][rat]
            if identity != tuple(recorded[key] for key in ("data_sha256", "raw_samples", "split_index", "neurons")):
                raise ValueError(f"{rat}: comparison data identity changed")
            for split in ("train", "test"):
                key = f"{rat}/{method}/{seed}/{split}"
                if meta.get("source_sha256", {}).get(key) != file_sha256(eval_embedding_path(run, method, split)):
                    raise ValueError(f"{key}: 2D embedding changed; rerun --comparison-only")
            row = lookup[rat, method, seed]
            if (
                int(row["n_train"]) != len(aligned["train"][0])
                or int(row["n_test"]) != len(aligned["test"][0])
                or not np.isfinite([float(row["position_mae_cm"]), float(row["direction_balanced_accuracy"])]).all()
            ):
                raise ValueError(f"{rat}/{method}/{seed}: invalid saved 2D metric")
    return lookup


def stage_baseline_eval_hidden(root, rat, method, seed, run):
    """Stage verified baseline eval hidden_features.npz into figures/calc if not already present."""
    import shutil

    calc = Path(root) / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    target = calc / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz"
    meta_target = target.with_suffix(".json")
    model = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}[method]
    if target.is_file() and meta_target.is_file():
        return target
    source = run["folder"] / "hidden_features.npz"
    source_meta_path = run["folder"] / "hidden_features_metadata.json"
    if not source.is_file() or not source_meta_path.is_file():
        return target
    info = json.loads(source_meta_path.read_text(encoding="utf-8"))
    if info.get("method") != method or info.get("mode") != "eval" or info.get("split_index") != run["manifest"]["split_index"]:
        raise ValueError(f"Hidden cache identity mismatch: {source}")
    model_hash = file_sha256(model)
    source_hash = file_sha256(source)
    if "data_sha256" in info and info["data_sha256"] != run["manifest"]["data_sha256"]:
        raise ValueError(f"Hidden cache data_sha256 mismatch: {source}")
    if "model_sha256" in info and info["model_sha256"] != model_hash:
        raise ValueError(f"Hidden cache model_sha256 mismatch: {source}")
    if "feature_sha256" in info and info["feature_sha256"] != source_hash:
        raise ValueError(f"Hidden cache feature_sha256 mismatch: {source}")
    with np.load(source) as archive:
        dims = int(archive["train_latent"].shape[1])
    shutil.copy2(source, target)
    write_json(
        meta_target,
        dict(
            rat=rat,
            method=method,
            seed=seed,
            data_sha256=run["manifest"]["data_sha256"],
            model_sha256=model_hash,
            feature_sha256=file_sha256(target),
            extraction=info.get("extraction", "saved model hidden features"),
            dimensions=dims,
        ),
    )
    return target


def calculate_eval_decoding(root, methods=EVAL_METHODS):
    from sklearn.metrics import r2_score
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from geotrinity.report.evaluation import classification_prediction_metrics

    methods = tuple(m for m in EVAL_METHODS if m in methods)
    calc = Path(root) / "figures/calc"
    comparison = eval_decoding_comparison_rows(root, methods=methods)
    rows = []
    for rat in RATS:
        runs, aligned = load_eval_runs(root, rat, methods=methods)
        index_path = calc / "eval_anchors" / f"{rat}.npz"
        with np.load(index_path) as index:
            for split in ("train", "test"):
                if not np.array_equal(index[split], aligned[split][0]):
                    raise ValueError(f"{rat}: S8 common indices changed; rerun prepare and extraction")
        index_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()
        for (method, seed), run in runs.items():
            train, test = (aligned[split][1][method, seed] for split in ("train", "test"))
            truth_position, truth_direction = test["position"], test["direction"].astype(int)
            for representation in ("2D", "hidden"):
                if representation == "2D":
                    metric = comparison[rat, method, seed]
                    rows.append(
                        dict(
                            rat=rat,
                            method=method,
                            seed=seed,
                            representation="2D",
                            dimensions=2,
                            n_train=len(train),
                            n_test=len(test),
                            position_mae_cm=float(metric["position_mae_cm"]),
                            direction_balanced_accuracy=float(metric["direction_balanced_accuracy"]),
                        )
                    )
                    continue
                if representation == "hidden" and method != "geotrinity":
                    path = calc / "eval_predictions" / rat / method / f"seed_{seed}.csv"
                    model = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}[method]
                    if not (path.is_file() and path.with_suffix(".json").is_file()):
                        hidden_path = stage_baseline_eval_hidden(root, rat, method, seed, run)
                        if not hidden_path.is_file():
                            raise FileNotFoundError(f"Missing S8 baseline predictions and hidden features: {path}")
                        with np.load(hidden_path) as stored:
                            xtrain = select_rows(stored["train_latent"], stored["train_time_index"], aligned["train"][0])
                            xtest = select_rows(stored["test_latent"], stored["test_time_index"], aligned["test"][0])
                        p = KNeighborsRegressor(n_neighbors=36, metric="cosine", algorithm="brute").fit(xtrain, train["position"]).predict(xtest)
                        d = KNeighborsClassifier(n_neighbors=36, metric="cosine", algorithm="brute").fit(xtrain, train["direction"].astype(int)).predict(xtest)
                        dimensions = int(xtrain.shape[1])
                        path.parent.mkdir(parents=True, exist_ok=True)
                        write_csv(
                            path,
                            [
                                dict(time_index=int(i), position_true=float(y), position_pred=float(yp), direction_true=int(t), direction_pred=int(dp))
                                for i, y, yp, t, dp in zip(aligned["test"][0], truth_position, p, truth_direction, d)
                            ],
                        )
                        write_json(
                            path.with_suffix(".json"),
                            dict(
                                rat=rat,
                                method=method,
                                seed=seed,
                                dimensions=dimensions,
                                data_sha256=run["manifest"]["data_sha256"],
                                indices_sha256=index_hash,
                                model_sha256=file_sha256(model),
                                decoder_k=36,
                                decoder_metric="cosine",
                                n_common_train=len(train),
                                n_common_test=len(test),
                            ),
                        )
                    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    table = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
                    if (
                        meta["indices_sha256"] != index_hash
                        or meta["model_sha256"] != file_sha256(model)
                        or meta["data_sha256"] != run["manifest"]["data_sha256"]
                        or meta["decoder_k"] != 36
                        or meta["decoder_metric"] != "cosine"
                        or not np.array_equal(table["time_index"], aligned["test"][0])
                        or not np.allclose(table["position_true"], truth_position, rtol=0, atol=1e-6)
                        or not np.array_equal(table["direction_true"], truth_direction)
                    ):
                        raise ValueError(f"{rat}/{method}/{seed}: invalid or stale S8 prediction")
                    p, d, dimensions = table["position_pred"], table["direction_pred"], meta["dimensions"]
                else:
                    full_train = read_embedding(run["folder"] / "lmds/train_embedding.csv")
                    full_test = read_embedding(run["folder"] / "lmds/test_embedding.csv")
                    ztrain, ztest = load_position_decoding_latents(run, full_train, full_test)
                    xtrain = ztrain[np.searchsorted(full_train["time_index"], aligned["train"][0])]
                    xtest = ztest[np.searchsorted(full_test["time_index"], aligned["test"][0])]
                    p = KNeighborsRegressor(n_neighbors=36, metric="cosine", algorithm="brute").fit(xtrain, train["position"]).predict(xtest)
                    d = KNeighborsClassifier(n_neighbors=36, metric="cosine", algorithm="brute").fit(xtrain, train["direction"].astype(int)).predict(xtest)
                    dimensions = xtrain.shape[1]
                    destination = calc / "eval_predictions" / rat / method
                    destination.mkdir(parents=True, exist_ok=True)
                    path = destination / f"seed_{seed}.csv"
                    write_csv(
                        path,
                        [
                            dict(time_index=int(i), position_true=float(y), position_pred=float(yp), direction_true=int(t), direction_pred=int(dp))
                            for i, y, yp, t, dp in zip(aligned["test"][0], truth_position, p, truth_direction, d)
                        ],
                    )
                    write_json(
                        path.with_suffix(".json"),
                        dict(
                            rat=rat,
                            method=method,
                            seed=seed,
                            dimensions=int(dimensions),
                            data_sha256=run["manifest"]["data_sha256"],
                            indices_sha256=index_hash,
                            model_sha256=file_sha256(run["folder"] / "geotrinity.pt"),
                            decoder_k=36,
                            decoder_metric="cosine",
                            n_common_train=len(train),
                            n_common_test=len(test),
                        ),
                    )
                if not np.isfinite(p).all() or not np.isin(d, [0, 1]).all():
                    raise ValueError(f"{rat}/{method}/{seed}: nonfinite or invalid predictions")
                rows.append(
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        representation=representation,
                        dimensions=int(dimensions),
                        n_train=len(train),
                        n_test=len(test),
                        position_mae_cm=float(np.mean(np.abs(p - truth_position)) * 100),
                        position_medae_cm=float(np.median(np.abs(p - truth_position)) * 100),
                        position_r2=float(r2_score(truth_position, p, force_finite=False)),
                        direction_balanced_accuracy=classification_prediction_metrics(truth_direction, d, classes=(0, 1))["balanced_accuracy"],
                    )
                )
            print(f"S8 metrics: {rat}/{method}/{seed}", flush=True)
    summary = []
    for rat in RATS:
        for method in methods:
            for representation in ("hidden", "2D"):
                group = [r for r in rows if (r["rat"], r["method"], r["representation"]) == (rat, method, representation)]
                if len(group) != 3:
                    raise ValueError("S8 requires all three seeds")
                item = dict(rat=rat, method=method, representation=representation, n_seeds=len(group))
                for key in ("position_mae_cm", "position_medae_cm", "position_r2", "direction_balanced_accuracy"):
                    if key not in group[0]:
                        continue
                    values = np.array([r[key] for r in group])
                    item[key + "_mean"] = float(values.mean())
                    item[key + "_sd"] = float(values.std(ddof=1))
                summary.append(item)
    write_csv(calc / "rat_eval_decoding_seed_metrics.csv", rows)
    write_csv(calc / "rat_eval_decoding_summary.csv", summary)
    write_json(
        calc / "rat_eval_decoding_metadata.json",
        dict(
            rats=list(RATS),
            methods=list(methods),
            seeds=list(SEEDS),
            decoder="cosine kNN k=36",
            alignment="common train and test anchors across methods and seeds within each animal",
            split="chronological 80:20",
            hidden="baseline pre-output features; GeoTrinity Transformer latent",
            uncertainty="sample SD across technical seeds",
            biological_unit="rat",
            two_dimensional_source="figures/calc/comparison_seed_metrics.csv",
            two_dimensional_sha256=file_sha256(Path(root) / "figures/calc/comparison_seed_metrics.csv"),
        ),
    )
    manifest_path = calc / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or manifest.get("biological_unit") != "rat":
            raise ValueError("Rat calculation manifest is not complete")
        files = {"rat_eval_decoding_seed_metrics.csv", "rat_eval_decoding_summary.csv", "rat_eval_decoding_metadata.json"}
        files.update(
            str(path.relative_to(calc))
            for subdir in ("eval_anchors", "eval_predictions")
            for path in (calc / subdir).rglob("*")
            if path.is_file()
        )
        manifest["files"] = sorted(set(manifest.get("files", [])) | files)
        write_json(manifest_path, manifest)


def calculate_cross_rat_hidden_decoding_seed(root, seed, methods=EVAL_METHODS):
    """S8 row 2: calibrated transfer on fixed eval hidden features, for one seed."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    methods = tuple(m for m in EVAL_METHODS if m in methods)
    root = Path(root)
    calc = root / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)

    def artifact(name):
        path = Path(name)
        return calc / f"{path.stem}_seed{seed}{path.suffix}"

    features, decoders, truth, scalers, provenance = {}, {}, {}, {}, []
    matched_indices = {}
    for rat in RATS:
        runs, aligned = load_eval_runs(root, rat, methods=methods)
        for split in ("train", "test"):
            matched_indices[f"{rat}_{split}"] = aligned[split][0]
        for method in methods:
            run = runs[method, seed]
            train_table, test_table = (aligned[split][1][method, seed] for split in ("train", "test"))
            model_path = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5", "geotrinity": "geotrinity.pt"}[method]
            path = calc / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz"
            if method == "geotrinity":
                ztrain, ztest = load_position_decoding_latents(run, run["train"], run["test"])
                np.savez_compressed(
                    path,
                    train_latent=ztrain,
                    test_latent=ztest,
                    train_time_index=run["train"]["time_index"],
                    test_time_index=run["test"]["time_index"],
                )
                write_json(
                    path.with_suffix(".json"),
                    dict(
                        rat=rat,
                        method=method,
                        seed=seed,
                        data_sha256=run["manifest"]["data_sha256"],
                        model_sha256=file_sha256(model_path),
                        feature_sha256=file_sha256(path),
                        extraction="cached eval encoder outputs",
                        dimensions=ztrain.shape[1],
                    ),
                )
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if (
                (meta.get("rat"), meta.get("method"), meta.get("seed")) != (rat, method, seed)
                or meta.get("data_sha256") != run["manifest"]["data_sha256"]
                or meta.get("model_sha256") != file_sha256(model_path)
                or meta.get("feature_sha256") != file_sha256(path)
            ):
                raise ValueError(f"Invalid or stale cross-rat hidden features: {rat}/{method}")
            selected = {}
            with np.load(path) as stored:
                for split in ("train", "test"):
                    times = stored[f"{split}_time_index"]
                    latent = stored[f"{split}_latent"]
                    if latent.ndim != 2 or len(latent) != len(times) or not np.isfinite(latent).all() or not np.all(np.diff(times) > 0):
                        raise ValueError(f"Invalid cross-rat hidden feature order: {rat}/{method}/{split}")
                    full_table = run[split]
                    if not np.array_equal(times, full_table["time_index"]):
                        raise ValueError(f"Hidden features and eval export differ: {rat}/{method}/{split}")
                    indices = np.searchsorted(times, aligned[split][0])
                    if (indices >= len(times)).any() or not np.array_equal(times[indices], aligned[split][0]):
                        raise ValueError(f"Missing cross-rat hidden common anchors: {rat}/{method}/{split}")
                    selected[split] = np.asarray(latent[indices], dtype=np.float64)
            scaler = StandardScaler().fit(selected["train"])
            key = rat, method
            scalers[key] = scaler
            features[key] = {split: scaler.transform(selected[split]) for split in ("train", "test")}
            truth[key] = dict(
                train_labels=np.column_stack((train_table["position"], train_table["direction"])),
                test_position=test_table["position"],
                test_times=test_table["time_index"],
            )
            decoders[key] = KNeighborsRegressor(
                n_neighbors=36, metric="cosine", algorithm="brute", weights="uniform", n_jobs=1
            ).fit(features[key]["train"], train_table["position"])
            provenance.append(
                dict(
                    rat=rat,
                    method=method,
                    seed=seed,
                    model_path=model_path.relative_to(root).as_posix(),
                    model_sha256=meta["model_sha256"],
                    feature_path=path.relative_to(calc).as_posix(),
                    feature_sha256=meta["feature_sha256"],
                    data_sha256=meta["data_sha256"],
                    dimensions=selected["train"].shape[1],
                    n_train=len(train_table),
                    n_test=len(test_table),
                    split_index=run["manifest"]["split_index"],
                )
            )
        print(f"S8 hidden features validated: {rat}/seed {seed}", flush=True)
    np.savez_compressed(artifact("rat_cross_animal_hidden_matched_indices.npz"), **matched_indices)
    rows, templates_rows, models = [], [], {}
    prediction_path = artifact("rat_cross_animal_hidden_position_predictions.csv")
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["method", "seed", "source", "target", "kind", "time_index", "position_true_m", "position_pred_m"])
        writer.writeheader()
        for method in methods:
            controls = {}
            for target in RATS:
                y = truth[target, method]["test_position"]
                prediction = decoders[target, method].predict(features[target, method]["test"])
                controls[target] = float(np.abs(prediction - y).mean() * 100)
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        source=target,
                        target=target,
                        kind="within_animal",
                        mae_cm=controls[target],
                        target_control_mae_cm=controls[target],
                        delta_mae_cm=0.0,
                        common_templates=0,
                        n_test=len(y),
                    )
                )
                writer.writerows(
                    dict(
                        method=method,
                        seed=seed,
                        source=target,
                        target=target,
                        kind="within_animal",
                        time_index=int(i),
                        position_true_m=float(t),
                        position_pred_m=float(p),
                    )
                    for i, t, p in zip(truth[target, method]["test_times"], y, prediction)
                )
            for source in RATS:
                for target in RATS:
                    if source == target:
                        continue
                    mapping, keys = cross_rat_template_mapping(
                        features[source, method]["train"],
                        features[target, method]["train"],
                        truth[source, method]["train_labels"],
                        truth[target, method]["train_labels"],
                    )
                    mapped = mapping.predict(features[target, method]["test"])
                    prediction = decoders[source, method].predict(mapped)
                    y = truth[target, method]["test_position"]
                    if not np.isfinite(prediction).all():
                        raise ValueError("Nonfinite cross-rat prediction")
                    error = float(np.abs(prediction - y).mean() * 100)
                    rows.append(
                        dict(
                            method=method,
                            seed=seed,
                            source=source,
                            target=target,
                            kind="cross_animal",
                            mae_cm=error,
                            target_control_mae_cm=controls[target],
                            delta_mae_cm=error - controls[target],
                            common_templates=len(keys),
                            n_test=len(y),
                        )
                    )
                    writer.writerows(
                        dict(
                            method=method,
                            seed=seed,
                            source=source,
                            target=target,
                            kind="cross_animal",
                            time_index=int(i),
                            position_true_m=float(t),
                            position_pred_m=float(p),
                        )
                        for i, t, p in zip(truth[target, method]["test_times"], y, prediction)
                    )
                    prefix = f"{method}_{source}_to_{target}"
                    models[prefix + "_coef"] = mapping.coef_
                    models[prefix + "_intercept"] = mapping.intercept_
                    for role, rat in (("source", source), ("target", target)):
                        models[prefix + f"_{role}_mean"] = scalers[rat, method].mean_
                        models[prefix + f"_{role}_scale"] = scalers[rat, method].scale_
                    for direction, bin_id in keys:
                        templates_rows.append(
                            dict(
                                method=method,
                                seed=seed,
                                source=source,
                                target=target,
                                direction=direction,
                                position_bin=bin_id,
                                source_n=int(
                                    np.sum(
                                        (truth[source, method]["train_labels"][:, 1] == direction)
                                        & (behavior_bin(truth[source, method]["train_labels"][:, 0]) == bin_id)
                                    )
                                ),
                                target_n=int(
                                    np.sum(
                                        (truth[target, method]["train_labels"][:, 1] == direction)
                                        & (behavior_bin(truth[target, method]["train_labels"][:, 0]) == bin_id)
                                    )
                                ),
                            )
                        )
                    print(f"S8 seed {seed} {method}: {source} -> {target}, MAE {error:.2f} cm", flush=True)
    write_csv(artifact("rat_cross_animal_hidden_position_metrics.csv"), rows)
    write_csv(artifact("rat_cross_animal_hidden_alignment_bins.csv"), templates_rows)
    np.savez_compressed(artifact("rat_cross_animal_hidden_ridge_mappings.npz"), **models)
    metadata = dict(
        figure="rat_supp_S8",
        figure_row=2,
        protocol_version=2,
        rats=list(RATS),
        methods=list(methods),
        seed=seed,
        mode="eval",
        split="existing chronological 80:20; common anchors across methods and seeds",
        representation="baseline pre-output hidden features; GeoTrinity cached encoder latent",
        mapping="target to source; Ridge(alpha=1, fit_intercept=True, solver=svd)",
        calibration="20 fixed position bins over 0–1.6 m, crossed with direction; shared occupied training bins only",
        standardization="each animal/algorithm StandardScaler fit on its selected training features only",
        pca=False,
        decoder="source training samples; cosine kNN, 36 neighbors, uniform weights",
        control="same target training anchors and decoder protocol, without cross-animal mapping",
        scoring="per-timepoint target test MAE (cm); no test labels used for training, scaling or alignment",
        alpha_selection="fixed a priori at 1; no target test tuning",
        limitations=[
            "behavior-calibrated transfer, not zero-shot decoding",
            "single technical seed; four animals; no inferential statistics",
            "existing eval preprocessing reused; not a causal online forecasting protocol",
            "matching templates use the full target training segment; not a few-shot claim",
        ],
        runs=provenance,
        output_sha256={
            artifact(name).name: file_sha256(artifact(name))
            for name in (
                "rat_cross_animal_hidden_position_predictions.csv",
                "rat_cross_animal_hidden_position_metrics.csv",
                "rat_cross_animal_hidden_alignment_bins.csv",
                "rat_cross_animal_hidden_ridge_mappings.npz",
                "rat_cross_animal_hidden_matched_indices.npz",
            )
        },
    )
    write_json(artifact("rat_cross_animal_hidden_position_metadata.json"), metadata)
    manifest_path = calc / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"] = sorted(
            set(manifest.get("files", []))
            | set(metadata["output_sha256"])
            | {artifact("rat_cross_animal_hidden_position_metadata.json").name}
            | {Path(r["feature_path"]).name for r in provenance}
            | {Path(r["feature_path"]).with_suffix(".json").name for r in provenance}
        )
        write_json(manifest_path, manifest)
    return rows


def calculate_cross_rat_hidden_decoding(root, methods=EVAL_METHODS):
    """S8 row 2: independently align/decode each seed, then summarize errors."""
    methods = tuple(m for m in EVAL_METHODS if m in methods)
    root = Path(root)
    calc = root / "figures/calc"
    for rat in RATS:
        runs, _ = load_eval_runs(root, rat, methods=methods)
        for seed in SEEDS:
            for method in methods:
                if method != "geotrinity":
                    stage_baseline_eval_hidden(root, rat, method, seed, runs[method, seed])
    missing = [
        str(calc / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz")
        for seed in SEEDS
        for rat in RATS
        for method in methods
        if method != "geotrinity" and not (calc / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz").exists()
    ]
    if missing:
        raise FileNotFoundError("Extract baseline hidden features first: " + ", ".join(missing))
    rows, per_seed, models, common_indices = [], [], {}, None
    for seed in SEEDS:
        seed_meta_path = calc / f"rat_cross_animal_hidden_position_metadata_seed{seed}.json"
        seed_meta = json.loads(seed_meta_path.read_text(encoding="utf-8")) if seed_meta_path.exists() else {}
        valid = (
            seed_meta.get("protocol_version") == 2
            and seed_meta.get("seed") == seed
            and seed_meta.get("methods") == list(methods)
            and len(seed_meta.get("runs", [])) == len(RATS) * len(methods)
        )
        if valid:
            valid = all((calc / name).exists() and file_sha256(calc / name) == digest for name, digest in seed_meta["output_sha256"].items())
        if valid:

            def matches_hashes(entry):
                m = root / entry["model_path"]
                f = calc / entry["feature_path"]
                return m.is_file() and f.is_file() and file_sha256(m) == entry["model_sha256"] and file_sha256(f) == entry["feature_sha256"]

            valid = all(matches_hashes(entry) for entry in seed_meta["runs"])
        if valid:
            with (calc / f"rat_cross_animal_hidden_position_metrics_seed{seed}.csv").open(encoding="utf-8") as stream:
                rows.extend(csv.DictReader(stream))
            print(f"S8 hidden seed {seed}: verified cached calculation", flush=True)
        else:
            rows.extend(calculate_cross_rat_hidden_decoding_seed(root, seed, methods=methods))
        per_seed.append(json.loads((calc / f"rat_cross_animal_hidden_position_metadata_seed{seed}.json").read_text(encoding="utf-8")))
        with np.load(calc / f"rat_cross_animal_hidden_ridge_mappings_seed{seed}.npz") as archive:
            models.update({f"seed{seed}_{key}": archive[key] for key in archive.files})
        with np.load(calc / f"rat_cross_animal_hidden_matched_indices_seed{seed}.npz") as archive:
            indices = {key: archive[key] for key in archive.files}
        if common_indices is None:
            common_indices = indices
        elif set(indices) != set(common_indices) or any(not np.array_equal(indices[k], common_indices[k]) for k in indices):
            raise ValueError("Matched train/test anchors changed between seeds")
    summary = summarize_seed_scores(rows, ("mae_cm", "target_control_mae_cm", "delta_mae_cm"), ("method", "source", "target", "kind"))
    write_csv(calc / "rat_cross_animal_hidden_position_metrics.csv", rows)
    write_csv(calc / "rat_cross_animal_hidden_position_summary.csv", summary)
    for stem in ("rat_cross_animal_hidden_position_predictions", "rat_cross_animal_hidden_alignment_bins"):
        merge_seed_csv([calc / f"{stem}_seed{seed}.csv" for seed in SEEDS], calc / f"{stem}.csv")
    np.savez_compressed(calc / "rat_cross_animal_hidden_ridge_mappings.npz", **models)
    np.savez_compressed(calc / "rat_cross_animal_hidden_matched_indices.npz", **common_indices)
    metadata = dict(per_seed[0])
    metadata.pop("seed", None)
    metadata.update(
        seeds=list(SEEDS),
        runs=[run for meta in per_seed for run in meta["runs"]],
        aggregation="equal-weight seed means; sample SD across technical seeds, ddof=1",
        limitations=[
            "behavior-calibrated transfer, not zero-shot decoding",
            "three technical seeds and four animals; no inferential statistics",
            "existing eval preprocessing reused; not causal online prediction",
            "full target training segment supplies calibration; not a few-shot claim",
        ],
    )
    names = [
        "rat_cross_animal_hidden_position_predictions.csv",
        "rat_cross_animal_hidden_position_metrics.csv",
        "rat_cross_animal_hidden_position_summary.csv",
        "rat_cross_animal_hidden_alignment_bins.csv",
        "rat_cross_animal_hidden_ridge_mappings.npz",
        "rat_cross_animal_hidden_matched_indices.npz",
    ]
    metadata["output_sha256"] = {name: file_sha256(calc / name) for name in names}
    write_json(calc / "rat_cross_animal_hidden_position_metadata.json", metadata)
    register_calculation_files(calc, names + ["rat_cross_animal_hidden_position_metadata.json"])
    return summary


def select_rows(values, times, selected):
    """Exact chronology, never nearest-index matching or implicit reordering."""
    times = np.asarray(times)
    if len(values) != len(times) or not (np.diff(times) > 0).all():
        raise ValueError("Features must have strictly increasing aligned times")
    indices = np.searchsorted(times, selected)
    if (indices >= len(times)).any() or not np.array_equal(times[indices], selected):
        raise ValueError("Features do not cover the common anchors")
    result = np.asarray(values[indices], dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Finite 2D feature arrays required")
    return result


def cached_native(root, rat, method, seed, run, mode):
    if method == "geotrinity":
        if mode == "eval":
            train, test = load_position_decoding_latents(run, run["train"], run["test"])
            return {"train": train, "test": test}, "checkpoint_latent_with_window_validation"
        return {"full": load_latent(run)}, "checkpoint_latent_with_window_validation"
    canonical = root / "figures/calc" / f"rat_{rat}_{method}_eval_hidden_seed{seed}.npz"
    if mode == "eval" and canonical.is_file():
        info = json.loads(canonical.with_suffix(".json").read_text(encoding="utf-8"))
        model = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}[method]
        if (
            info["data_sha256"] != run["manifest"]["data_sha256"]
            or info["model_sha256"] != file_sha256(model)
            or info["feature_sha256"] != file_sha256(canonical)
        ):
            raise ValueError(f"Stale hidden cache: {canonical}")
        path, quality = canonical, "model_data_feature_hash_validated"
    else:
        path = run["folder"] / "hidden_features.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Native cache absent: {path}; use saved-model hidden extraction, not 32D-model exports"
            )
        info = json.loads((run["folder"] / "hidden_features_metadata.json").read_text(encoding="utf-8"))
        if info.get("method") != method or info.get("mode") != mode or info.get("split_index") != run["manifest"]["split_index"]:
            raise ValueError(f"Hidden cache identity mismatch: {path}")
        if "model_sha256" not in info:
            raise ValueError(f"Missing model_sha256 in hidden cache metadata: {path}")
        model = run["folder"] / {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}[method]
        if (
            info.get("data_sha256") != run["manifest"]["data_sha256"]
            or info["model_sha256"] != file_sha256(model)
            or info.get("feature_sha256") != file_sha256(path)
        ):
            raise ValueError(f"Stale hidden cache: {path}")
        quality = "model_data_feature_hash_validated"
    arrays = {}
    with np.load(path, allow_pickle=False) as stored:
        for split in ("train", "test") if mode == "eval" else ("full",):
            prefix = "train" if split == "full" else split
            table = run[split]
            arrays[split] = select_rows(stored[f"{prefix}_latent"], stored[f"{prefix}_time_index"], table["time_index"].astype(int))
            if arrays[split].shape[1] != info.get("dimensions"):
                raise ValueError(f"Hidden cache dimensions differ: {path}")
    return arrays, quality


def blocked_folds(times, starts, ends, direction):
    """Expanding decoder-only CV with purging of finite local input windows."""
    chunks = np.array_split(np.arange(len(times)), 4)
    result = []
    for validation in chunks[1:]:
        if not len(validation):
            raise ValueError("Not enough rows for three blocked folds")
        train = np.flatnonzero((times < times[validation[0]]) & (ends < starts[validation].min()))
        if len(train) < 36 or any(len(np.unique(direction[ids])) != 2 for ids in (train, validation)):
            raise ValueError("Three purged expanding folds with both directions required")
        result.append((train, validation))
    return result


FAMILIES = ("rsa", "roll_shift", "consistency", "decoding", "calibration")
SPACES = ("hidden", "2D")
K_VALUES = (5, 10, 20, 36, 60, 100, 200)
ALPHAS = (0.1, 1.0, 10.0, 100.0)
LAGS = (-160, -80, -40, -20, -10, 0, 10, 20, 40, 80, 160)
BUDGETS = (0.1, 0.25, 0.5, 1.0)
BIN_SECONDS = 0.025


def digest_arrays(*arrays):
    value = hashlib.sha256()
    for array in arrays:
        x = np.ascontiguousarray(array)
        value.update(str((x.shape, x.dtype)).encode())
        value.update(memoryview(x).cast("B"))
    return value.hexdigest()


def position_scores(target, predicted, *, factor=100.0):
    """One-dimensional position/velocity errors, never a pooled 2D error."""
    y, p = np.asarray(target, float).reshape(-1, 1), np.asarray(predicted, float).reshape(-1, 1)
    scores = position_error_metrics(y, p, scale_factor=factor)
    return dict(mae=scores["mae"], medae=scores["medae"], r2=scores["r2"])


def torch_r2(target, predicted):
    error = ((target - predicted) ** 2).sum(0)
    variance = ((target - target.mean(0)) ** 2).sum(0)
    return torch.where(variance > 0, 1 - error / variance, torch.nan)


def nearest(train, query, k):
    """Exact Euclidean neighbors, stable ties by training row index."""
    for batch in query.split(128):
        distances = torch.cdist(batch, train)
        yield torch.argsort(distances, dim=1, stable=True)[:, :k]


def knn_predict(train, query, targets, ks):
    values = []
    for ids in nearest(train, query, max(ks)):
        cumulative = targets[ids].cumsum(1)
        values.append(torch.stack([cumulative[:, k - 1, j] / k for j, k in enumerate(ks)], dim=1))
    return torch.cat(values)


def select_readouts(train, targets, folds):
    """Decoder-only expanding CV; all preprocessing is fit within each fold."""
    ks = [k for k in K_VALUES if k <= min(len(fit) for fit, _ in folds)]
    if not ks:
        raise ValueError("No k candidate fits the training folds")
    k_scores, a_scores = [], []
    for fit, valid in folds:
        x, v, y, truth = train[fit], train[valid], targets[fit], targets[valid]
        sums = torch.zeros((len(ks), 2), dtype=train.dtype, device=train.device)
        offset = 0
        for indices in nearest(x, v, max(ks)):
            count = len(indices)
            means = y[indices].cumsum(1)[:, torch.tensor(ks, device=train.device) - 1]
            means = means / torch.tensor(ks, dtype=train.dtype, device=train.device)[None, :, None]
            sums += ((means - truth[offset : offset + count, None]) ** 2).sum(0)
            offset += count
        variance = ((truth - truth.mean(0)) ** 2).sum(0)
        if not bool((variance > 0).all()):
            raise ValueError("R² is undefined in a decoder validation fold")
        k_scores.append((1 - sums / variance).cpu().numpy())
        a_scores.append(np.stack([torch_r2(truth, ridge_fit(x, y, (a, a)).predict(v)).cpu().numpy() for a in ALPHAS]))
    k_mean, a_mean = np.mean(k_scores, axis=0), np.mean(a_scores, axis=0)
    if not np.isfinite(k_mean).all() or not np.isfinite(a_mean).all():
        raise ValueError("Nonfinite inner-validation scores")
    selected_k = tuple(ks[int(np.argmax(k_mean[:, j]))] for j in range(2))
    selected_a = tuple(ALPHAS[int(np.argmax(a_mean[:, j]))] for j in range(2))
    rows = [
        dict(target=("position", "velocity")[j], parameter=name, value=value, validation_r2=float(scores[i, j]))
        for name, candidates, scores in (("k", ks, k_mean), ("alpha", ALPHAS, a_mean))
        for i, value in enumerate(candidates)
        for j in range(2)
    ]
    return selected_k, selected_a, rows


def velocity(position, boundary):
    """Fixed 25ms smoothing; differentiate independently within each split."""
    return np.concatenate(
        [np.gradient(gaussian_filter1d(part, sigma=1.0, mode="nearest"), BIN_SECONDS) for part in (position[:boundary], position[boundary:])]
    )


def load_inputs(args):
    records, cohorts, provenance = {}, {}, []
    for rat in args.rats:
        raw, labels, raw_hash = load_raw(args.data_root / "rat" / f"{rat}.jl")
        runs = {(m, s): load_run(args.results_root, rat, m, "eval", s, "lmds") for m in args.methods for s in args.seeds}
        if any(r["manifest"]["data_sha256"] != raw_hash for r in runs.values()):
            raise ValueError(f"{rat}: models and raw data differ")
        boundaries = {r["manifest"]["split_index"] for r in runs.values()}
        if len(boundaries) != 1:
            raise ValueError(f"{rat}: inconsistent outer train/test split")
        boundary = boundaries.pop()
        aligned = {part: align_tables([r[part] for r in runs.values()]) for part in ("train", "test")}
        v = velocity(labels[:, 0], boundary)
        cycles, _, _, _ = find_cycles(labels, np.abs(np.diff(labels[:, 0], prepend=labels[0, 0])))
        cohort = dict(raw_hash=raw_hash, boundary=boundary, raw_labels=labels, cycles=cycles)
        for part, (times, tables) in aligned.items():
            finite = [t for t in tables if np.ptp(t["window_start"]) > 0]
            context = dict(
                window_start=np.stack([t["window_start"] for t in finite]).min(0).astype(int),
                window_end=np.stack([t["window_end"] for t in finite]).max(0).astype(int),
            )
            cohort[part] = dict(
                times=times,
                direction=labels[times, 1].astype(int),
                targets=np.column_stack((labels[times, 0], v[times])),
                **context,
                cycles=groups_for_cycles(np.rec.fromarrays([context["window_start"], context["window_end"]], names="window_start,window_end"), cycles),
            )
        cohorts[rat] = cohort
        for (method, seed), run in runs.items():
            arrays, quality = cached_native(args.results_root, rat, method, seed, run, "eval")
            for space in SPACES:
                features = {
                    part: select_rows(
                        arrays[part] if space == "hidden" else np.column_stack((run[part]["embedding_1"], run[part]["embedding_2"])),
                        run[part]["time_index"],
                        aligned[part][0],
                    )
                    for part in ("train", "test")
                }
                records[rat, method, seed, space] = features
            model = run["folder"] / {"geotrinity": "geotrinity.pt", "cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}[method]
            provenance.append(
                dict(
                    rat=rat,
                    method=method,
                    seed=seed,
                    model=str(model),
                    model_sha256=file_sha256(model),
                    features_sha256=digest_arrays(arrays["train"], arrays["test"]),
                    native_provenance=quality,
                    train_export_sha256=digest_arrays(run["train"]),
                    test_export_sha256=digest_arrays(run["test"]),
                )
            )
        print(f"Loaded {rat}: train={len(cohort['train']['times'])}, test={len(cohort['test']['times'])}", flush=True)
    return records, cohorts, provenance


def pair_plan(times, directions, boundary, total, seed=123, maximum=20000):
    """Same pairs for every lag/algorithm/seed; never wrap across recording ends."""
    valid = (times >= boundary + max(LAGS)) & (times < total - max(LAGS))
    rng = np.random.default_rng(seed)
    output = []
    for direction in (0, 1):
        ids = np.flatnonzero(valid & (directions == direction))
        count = min(maximum, len(ids) * (len(ids) - 1) // 2)
        if count < 3:
            raise ValueError("Too few same-direction pairs for shift-controlled RSA")
        if count < maximum:
            left, right = np.triu_indices(len(ids), 1)
        else:
            selected = set()
            while len(selected) < count:
                for a, b in rng.integers(len(ids), size=(count, 2)):
                    if a != b:
                        selected.add((min(int(a), int(b)), max(int(a), int(b))))
                    if len(selected) == count:
                        break
            pairs = np.asarray(sorted(selected))
            left, right = pairs.T
        output.append((direction, ids[left], ids[right]))
    return output


def rsa_rows(features, cohort, plan):
    rows, curves = [], []
    part = cohort["test"]
    labels = cohort["raw_labels"]
    times = part["times"]
    for direction, left, right in plan:
        neural = np.linalg.norm(features[left] - features[right], axis=1)
        time_distance = np.abs(times[left] - times[right])
        lag_scores = {}
        for row in lag_shifted_distance_rsa(
            features,
            labels[:, 0],
            LAGS,
            pair_indices=(left, right),
            time_index=times,
            min_length=3,
        ):
            lag = row["lag"]
            r = row["pearson"]
            lag_scores[lag] = r
            curves.append(dict(direction=direction, shift_bins=lag, shift_seconds=lag * BIN_SECONDS, pearson=r, pairs=row["pairs"]))
            if lag == 0:
                rows.append(
                    dict(
                        direction=direction,
                        pearson=r,
                        spearman=row["spearman"],
                        time_only_pearson=safe_correlation(time_distance, neural, min_length=3),
                        pairs=row["pairs"],
                    )
                )
        distant = [lag_scores[lag] for lag in LAGS if abs(lag) >= 80 and lag_scores[lag] is not None]
        rows[-1]["zero_shift_advantage"] = lag_scores[0] - float(np.mean(distant)) if distant and lag_scores[0] is not None else None
    return rows, curves


def conditional_templates(features, part, mask, minimum=3):
    cond = part["direction"] * 20 + behavior_bin(part["targets"][:, 0])
    return {int(c): features[take].mean(0) for c in np.unique(cond[mask]) if (take := mask & (cond == c)).sum() >= minimum}


def cycle_rows(features, cohort):
    train, test = cohort["train"], cohort["test"]
    reference = conditional_templates(features["train"], train, train["cycles"] >= 0)
    rows = []
    for cycle in cohort["cycles"]:
        if cycle["start"] < cohort["boundary"]:
            continue
        candidate = conditional_templates(features["test"], test, test["cycles"] == cycle["unit_id"])
        shared = sorted(set(reference) & set(candidate))
        defined = len(shared) >= 8 and len({c // 20 for c in shared}) == 2
        r = None
        if defined:
            a, b = pdist(np.stack([reference[c] for c in shared])), pdist(np.stack([candidate[c] for c in shared]))
            r = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
        rows.append(
            dict(
                cycle=cycle["unit_id"],
                common_conditions=len(shared),
                geometry_spearman=r,
                undefined_reason=None if r is not None else "insufficient_conditions_or_constant_geometry",
            )
        )
    return rows


def seed_scores(source, target, device):
    """Fit alignment exclusively on training anchors, evaluate held-out anchors."""
    return evaluate_linear_alignment(
        source["train"],
        target["train"],
        source["test"],
        target["test"],
        kinds=("affine", "similarity"),
        device=device,
    )


def decode_case(features, cohort, device):
    part = cohort["train"]
    folds = blocked_folds(part["times"], part["window_start"], part["window_end"], part["direction"])
    x, xt, y = [torch.as_tensor(v, dtype=torch.float64, device=device) for v in (features["train"], features["test"], part["targets"])]
    ks, alphas, validation = select_readouts(x, y, folds)
    ridge = ridge_fit(x, y, alphas)
    predictions = dict(knn=knn_predict(x, xt, y, ks).cpu().numpy(), ridge=ridge.predict(xt).cpu().numpy())
    rows = []
    for readout, predicted in predictions.items():
        for j, target in enumerate(("position", "velocity")):
            rows.append(
                dict(
                    readout=readout,
                    target=target,
                    error_unit="cm" if j == 0 else "cm/s",
                    **position_scores(cohort["test"]["targets"][:, j], predicted[:, j]),
                    selected_parameter=ks[j] if readout == "knn" else alphas[j],
                )
            )
    artifacts = {name: value for name, value in predictions.items()}
    artifacts.update({name: getattr(ridge, name).cpu().numpy() for name in ("mean", "scale", "coef", "bias")})
    return rows, validation, artifacts


def calibration_rows(records, cohorts, selected, args, device):
    """Labeled target-training cycle templates map to a frozen source decoder."""
    rows = []
    for source, target in itertools.permutations(args.rats, 2):
        sc, tc = cohorts[source], cohorts[target]
        eligible = np.unique(tc["train"]["cycles"])
        eligible = eligible[eligible >= 0]
        for method, seed in itertools.product(args.methods, args.seeds):
            sf, tf = records[source, method, seed, "hidden"], records[target, method, seed, "hidden"]
            sx, tx = sf["train"], tf["train"]
            sm, tm = sx.mean(0), tx.mean(0)
            ss, ts = sx.std(0), tx.std(0)
            ss[ss == 0] = 1
            ts[ts == 0] = 1
            source_labels = np.column_stack((sc["train"]["targets"][:, 0], sc["train"]["direction"]))
            target_labels = np.column_stack((tc["train"]["targets"][:, 0], tc["train"]["direction"]))
            x = torch.as_tensor(sx, dtype=torch.float64, device=device)
            y = torch.as_tensor(sc["train"]["targets"][:, :1], dtype=torch.float64, device=device)
            params = selected[source, method, seed, "hidden"]
            k_pos = next(int(r["selected_parameter"]) for r in params if r["readout"] == "knn" and r["target"] == "position")
            alpha_pos = next(float(r["selected_parameter"]) for r in params if r["readout"] == "ridge" and r["target"] == "position")
            ridge = ridge_fit(x, y, (alpha_pos,))
            for fraction in BUDGETS:
                n_cycles = max(1, int(np.ceil(fraction * len(eligible))))
                mask = np.isin(tc["train"]["cycles"], eligible[:n_cycles])
                base = dict(
                    source_rat=source,
                    rat=target,
                    method=method,
                    seed=seed,
                    space="hidden",
                    fraction=fraction,
                    labeled_cycles=int(len(eligible[:n_cycles])),
                    labeled_samples=int(mask.sum()),
                )
                try:
                    mapping, keys = cross_rat_template_mapping((sx - sm) / ss, (tx[mask] - tm) / ts, source_labels, target_labels[mask])
                except ValueError as error:
                    if "Insufficient shared" not in str(error):
                        raise
                    rows.extend(
                        dict(base, readout=r, shared_conditions=0, error_unit="cm", mae=None, medae=None, r2=None, undefined_reason=str(error))
                        for r in ("knn", "ridge")
                    )
                    continue
                mapped = mapping.predict((tf["test"] - tm) / ts) * ss + sm
                query = torch.as_tensor(mapped, dtype=torch.float64, device=device)
                predictions = dict(knn=knn_predict(x, query, y, (k_pos,)), ridge=ridge.predict(query))
                for readout, prediction in predictions.items():
                    rows.append(
                        dict(
                            base,
                            readout=readout,
                            shared_conditions=len(keys),
                            error_unit="cm",
                            **position_scores(tc["test"]["targets"][:, 0], prediction[:, 0].cpu().numpy()),
                            undefined_reason=None,
                        )
                    )
            print(f"Calibration {source}->{target}/{method}/{seed}", flush=True)
    return rows


def build_representation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Supplementary Rat metrics on saved eval representations; no encoder training.")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/rat")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to <results-root>/figures/calc/representation_metrics.")
    parser.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    _add_methods_arg(parser, choices=EVAL_METHODS)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    return parser


def representation_metrics_main(argv=None):
    with threadpool_limits(limits=1), torch.no_grad():
        parser = build_representation_parser()
        args = parser.parse_args(argv)
        args.methods = resolve_methods(args.methods, EVAL_METHODS)
        if args.output is None:
            args.output = args.results_root / "figures/calc/representation_metrics"
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
        args.output.mkdir(parents=True, exist_ok=True)
        script_hash = file_sha256(Path(__file__))
        records, cohorts, provenance = load_inputs(args)
        write_json(
            args.output / "protocol.json",
            dict(
                status="running",
                script_sha256=script_hash,
                device=str(device),
                rats=args.rats,
                methods=args.methods,
                seeds=args.seeds,
                families=args.families,
                sources=provenance,
                position_metrics=["MAE (cm)", "MedAE (cm)", "R²"],
                velocity_metrics=["MAE (cm/s)", "MedAE (cm/s)", "R²"],
                validation="Three purged expanding decoder folds; encoder remains fit on outer training data.",
                global_context="MARBLE graphs and BCNE temporal projection use whole-segment neural context. Only finite local input windows are purged; cycle groups do not isolate global graph context. Offline comparison, not pointwise causal.",
                knn=dict(metric="euclidean", candidates=K_VALUES, selection="mean validation R²"),
                ridge=dict(alphas=ALPHAS, standardization="training-only population mean/std", selection="mean validation R²"),
                calibration="Nested chronological target training cycles; target-to-source labeled position/direction templates; frozen source probes. Unlabeled target training data fit scaling.",
                rsa="Same-direction held-out anchor pairs; identical pairs across algorithms/seeds/lags; no circular wrapping.",
                uncertainty="Seeds are technical replicates, not independent animals. Undefined metrics are empty, never zero.",
            ),
        )
        tables = {name: [] for name in ("rsa", "roll_shift", "cycle_consistency", "seed_consistency", "decoding", "validation", "calibration")}
        selected = {}
        for key, features in records.items():
            rat, method, seed, space = key
            cohort = cohorts[rat]
            identity = dict(rat=rat, method=method, seed=seed, space=space)
            case = args.output / space / "cases" / f"{rat}_{method}_{seed}_{space}"
            case.parent.mkdir(parents=True, exist_ok=True)
            fingerprint = digest_arrays(
                features["train"],
                features["test"],
                cohort["train"]["targets"],
                cohort["test"]["targets"],
                cohort["train"]["times"],
                cohort["test"]["times"],
                cohort["train"]["window_start"],
                cohort["train"]["window_end"],
            )
            cache_file = case.with_suffix(".json")
            cached = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
            if cached.get("script_sha256") != script_hash or cached.get("fingerprint") != fingerprint:
                cached = dict(script_sha256=script_hash, fingerprint=fingerprint)
            if "rsa" in args.families or "roll_shift" in args.families:
                if "rsa" not in cached:
                    plan = pair_plan(cohort["test"]["times"], cohort["test"]["direction"], cohort["boundary"], len(cohort["raw_labels"]))
                    cached["rsa"], cached["roll_shift"] = rsa_rows(features["test"], cohort, plan)
                    np.savez_compressed(
                        case.with_name(case.name + "_pairs.npz"),
                        **{f"direction_{d}": np.stack((a, b)) for d, a, b in plan},
                    )
                for name in ("rsa", "roll_shift"):
                    if name in args.families:
                        tables[name].extend(dict(identity, **row) for row in cached[name])
            if "consistency" in args.families:
                cached.setdefault("cycle_consistency", cycle_rows(features, cohort))
                tables["cycle_consistency"].extend(dict(identity, **row) for row in cached["cycle_consistency"])
            if "decoding" in args.families or "calibration" in args.families:
                if "decoding" not in cached:
                    cached["decoding"], cached["validation"], artifacts = decode_case(features, cohort, device)
                    np.savez_compressed(
                        case.with_suffix(".npz"),
                        **artifacts,
                        test_times=cohort["test"]["times"],
                        targets=cohort["test"]["targets"],
                    )
                selected[key] = cached["decoding"]
                if "decoding" in args.families:
                    for name in ("decoding", "validation"):
                        tables[name].extend(dict(identity, **row) for row in cached[name])
            write_json(cache_file, cached)
            print(f"Completed {rat}/{method}/{seed}/{space}", flush=True)
        if "consistency" in args.families:
            for rat, method, space in itertools.product(args.rats, args.methods, SPACES):
                for source, target in itertools.permutations(args.seeds, 2):
                    tables["seed_consistency"].extend(
                        dict(rat=rat, method=method, space=space, source_seed=source, seed=target, **row)
                        for row in seed_scores(records[rat, method, source, space], records[rat, method, target, space], device)
                    )
        if "calibration" in args.families:
            tables["calibration"] = calibration_rows(records, cohorts, selected, args, device)
        table_family = {
            "rsa": "rsa",
            "roll_shift": "roll_shift",
            "cycle_consistency": "consistency",
            "seed_consistency": "consistency",
            "decoding": "decoding",
            "validation": "decoding",
            "calibration": "calibration",
        }
        counts = {}
        for space in SPACES:
            counts[space] = {}
            for name, rows in tables.items():
                space_rows = [row for row in rows if row["space"] == space]
                path = args.output / space / f"{name}.csv"
                if space_rows:
                    write_csv(path, space_rows)
                    counts[space][name] = len(space_rows)
                elif table_family[name] not in args.families and path.is_file():
                    with path.open(newline="", encoding="utf-8") as stream:
                        existing_count = sum(1 for _ in csv.DictReader(stream))
                    if existing_count:
                        counts[space][name] = existing_count
        protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
        merged_families = [
            family
            for family in FAMILIES
            if family in args.families
            or any(table_family[name] == family and counts[space].get(name, 0) > 0 for space in SPACES for name in table_family)
        ]
        protocol.update(
            status="complete",
            families=merged_families,
            rows={name: sum(counts[s].get(name, 0) for s in SPACES) for name in tables},
            rows_by_space=counts,
        )
        write_json(args.output / "protocol.json", protocol)
        (args.output / "README.md").write_text(
            "# Rat supplementary representation metrics\n\n"
            "Position: MAE and MedAE in cm; R² is retained even when negative. Velocity errors are in cm/s. "
            "All algorithms use common held-out anchors. kNN and standardized Ridge are selected only within training data. "
            "These are decoder-only validation folds, not retrained encoder folds.\n\n"
            "Purging covers finite local input windows. MARBLE graphs and BCNE temporal projection use whole-segment neural context; cycle groups do not isolate this global context. This is an offline comparison.\n\n"
            "RSA uses same-direction pairs; shift curves use the same pairs without wrapping. "
            "Seed alignment is trained on training anchors and evaluated on test anchors. "
            "Cross-cycle scores compare conditional distance geometry. "
            "Calibration uses labeled target training cycles, with a frozen source decoder; it is not zero-shot transfer. "
            "Seeds are technical replicates. See protocol.json for sources and settings.\n\n"
            + "\n\n".join(
                f"## {space}\n\n" + "\n".join(f"- [{name}]({space}/{name}.csv): {count} rows" for name, count in counts[space].items())
                for space in SPACES
            )
            + "\n",
            encoding="utf-8",
        )


# =============================================================================
# Unified CLI Dispatcher
# =============================================================================


def _stage_task(flag: str):
    def _runner(argv=None):
        rest = list(argv or [])
        if any(a in ("-h", "--help") for a in rest):
            calc_comparison_main(rest)
            return
        calc_comparison_main([flag, *rest])

    return _runner


def main_cycle_sources_main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    return prepare_main_cycle_sources(args)


PRIMARY_TASKS = (
    "all",
    "core",
    "activity",
    "comparison",
    "cycle-radial",
    "cycle-metrics",
    "eval-decoding",
    "representation-metrics",
)

TASKS: dict[str, tuple[object, str]] = {
    # Primary calculation tasks
    "all": (calc_comparison_main, "Full Rat offline calculation pipeline (all figure stages, writes preparation_report.json)"),
    "core": (_stage_task("--core-only"), "Stage activity/geometry audit and period consistency (S5/evidence)"),
    "activity": (_stage_task("--activity-only"), "Raw neural activity and Savitzky-Golay/linear trends (main/S1/activity)"),
    "comparison": (_stage_task("--comparison-only"), "Held-out 2D decoding comparison table (main)"),
    "cycle-radial": (_stage_task("--cycle-radial-only"), "Complete return-cycle activity vs. radial distance (S5)"),
    "cycle-metrics": (_stage_task("--cycle-metrics-only"), "Full cycle structure and eval position-error bins (S6/S9)"),
    "eval-decoding": (_stage_task("--eval-decoding"), "Aligned hidden and 2D held-out decoding metrics (main/S9)"),
    "representation-metrics": (representation_metrics_main, "Supplementary Rat eval metrics (S6/S7: position, velocity, calibration, RSA, seed alignment)"),
    # Granular figure calculation tasks
    "main-cycle-sources": (main_cycle_sources_main, "Achilles main-figure cycle radial source arrays (main)"),
    "supp-metrics": (_stage_task("--supp-metrics-only"), "Full-recording 2D RSA, seed alignment, template alignment, trustworthiness (main/S6/S8)"),
    "neighborhood": (_stage_task("--neighborhood-only"), "Full-recording 2D continuity and trustworthiness (S6/S8)"),
    "eval-prepare": (_stage_task("--eval-prepare"), "Create common train/test anchors for held-out decoding (eval_anchors/)"),
    "position-decoding-cycles": (_stage_task("--position-decoding-cycles-only"), "Achilles held-out hidden position-decoding cycles (main)"),
    "cross-rat-geometry": (_stage_task("--cross-rat-geometry"), "Cross-animal held-out hidden template geometry (main)"),
    "cross-rat-hidden": (_stage_task("--cross-rat-hidden-only"), "Cross-animal behavior-calibrated hidden-space transfer (S8 row 2)"),
    "cross-rat-2d": (_stage_task("--position-consistency-2d-multiseed-only"), "Cross-animal 2D position-aligned consistency across seeds (S8 row 3)"),
}


def _usage() -> str:
    lines = [
        "usage: python rat_analysis/run_plot_calc.py <task> [args...]",
        "",
        "All tasks default to `--methods geotrinity` and write to `results/rat/figures/calc/`.",
        "Pass `--methods all` to include baseline methods for comparison figures.",
        "",
        "Primary tasks:",
    ]
    for name in PRIMARY_TASKS:
        lines.append(f"  {name:<28} {TASKS[name][1]}")
    lines.append("")
    lines.append("Additional tasks:")
    for name, (_, desc) in TASKS.items():
        if name not in PRIMARY_TASKS:
            lines.append(f"  {name:<28} {desc}")
    lines.append("")
    lines.append("Run `python rat_analysis/run_plot_calc.py <task> --help` for task options.")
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
