"""Render Rat supplementary figures (compares GeoTrinity against baselines).

Usage:
    python rat_analysis/run_plot_supp.py [args...]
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
import hashlib
import json
import re
from types import SimpleNamespace

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from run_plot_calc import (
    CONSISTENCY_COLUMNS,
    CYCLE_DIRECTIONS,
    EVAL_METHODS,
    METHODS,
    POLYORDER,
    POSITION_BINS,
    RATS,
    ROOT,
    S9_PLOT_INPUTS,
    SEEDS,
    align_tables,
    cycle_tables_readiness,
    figure_readiness,
    file_sha256,
    load_run,
    read_activity_trends,
    read_embedding,
    read_rows,
    run_folder,
    s9_readiness,
    write_csv,
    write_json,
)
from run_plot_main import (
    COLORS,
    LEFT_POSITION_CMAP,
    METHOD_COLORS as SUPP_METHOD_COLORS,
    Normalize,
    POSITION_LIMITS_M,
    POSITION_STYLES,
    RIGHT_POSITION_CMAP,
    TIME_CMAP,
    draw_eval_overview,
    plt,
    save,
    save_figure,
    style,
    summarize,
)
from geotrinity.report.export import update_marked_markdown_section
# =============================================================================
# Supplementary Embedding Views (S1, S2, S3, S4, Activity)
# =============================================================================


S2_COLUMNS = (
    ("cebra", "cebra", "lmds", "CEBRA (behavior)"),
    ("tphate", "tphate", "lmds", "T-PHATE"),
    ("marble", "marble", "lmds", "MARBLE"),
    ("bcne", "bcne", "lmds", "BCNE"),
    ("geotrinity_lmds", "geotrinity", "lmds", "GeoTrinity"),
)
METHOD_SEED = 123


def update_supp_report(output, key, content):
    """Update one supplementary report section while retaining the others."""
    body = content.strip()
    if body.startswith("# "):
        body = "#" + body
    return update_marked_markdown_section(
        Path(output) / "rat_supp.md",
        namespace="rat-supp",
        key=key,
        content=body,
        default_header="# Rat supplementary figures\n",
        nest_headings=False,
        reject_symlink=False,
    )


def plot_trends(times, activity, trend, path, *, rat, window_length):
    figure, axis = plt.subplots(figsize=(12, 4), layout="constrained")
    t = times.cpu().numpy() / 1000
    axis.plot(t, activity.cpu().numpy(), color="#8d969f", linewidth=0.45, alpha=0.5, label="Original activity", rasterized=True)
    axis.plot(t, trend.cpu().numpy(), color="#2575a8", linewidth=1.4, label=f"SG trend (window={window_length}, order={POLYORDER})", zorder=3)
    axis.set_title(f"{rat.capitalize()} recorded population activity", loc="left")
    maximum = max(activity.max(), trend.max()) if rat == "achilles" else activity.max()
    axis.set_ylim(0, max(float(maximum) * 1.05, 0.001))
    axis.set_xlim(float(t[0]), float(t[-1]))
    axis.set_ylabel("Mean spike count (per neuron)")
    axis.set_xlabel("Time (per 10³ bins)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.5)
    axis.legend(loc="upper right", fontsize=8)
    for extension in ("pdf", "png"):
        figure.savefig(Path(path).with_suffix(f".{extension}"), dpi=160)
    plt.close(figure)


def plot_activity_panel(axis, rat, data, smooth_column):
    """Draw saved raw activity and SG trend without a linear fit."""
    time = data["timepoint"] / 1000
    axis.set_gid(f"{rat}_activity")
    axis.plot(time, data["mean_activity"], color="#8d969f", linewidth=0.45, alpha=0.5, label="Raw", rasterized=True)
    axis.plot(time, data[smooth_column], color="#2575a8", linewidth=0.5, label=f"SG ({smooth_column.removeprefix('sg_')})", zorder=3)
    axis.set_title(f"{rat.capitalize()} activity", fontsize=7)
    axis.set_xlim(time[0], time[-1])
    axis.set_ylim(0, max(float(max(data["mean_activity"].max(), data[smooth_column].max())) * 1.05, 0.001))
    axis.set_xlabel("Time (10³ bins)", fontsize=6)
    axis.set_ylabel("Mean spike count\n(per neuron)", fontsize=6)
    axis.tick_params(labelsize=5.5, length=2, pad=1)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.5)
    axis.legend(loc="upper right", fontsize=5, frameon=False, handlelength=1.3)


def collect(root, rats, seeds, layout, allow_partial=False, *, geotrinity_root=None, modes=("full", "eval")):
    records, missing = [], []
    fingerprints = {}
    for rat in rats:
        for seed in seeds:
            for mode in modes:
                folder = run_folder(root, rat, "geotrinity", mode, seed, geotrinity_root=geotrinity_root)
                required = [
                    folder / "manifest.json",
                    folder / "metrics.json",
                    folder / layout / ("embedding.csv" if mode == "full" else "test_embedding.csv"),
                ]
                if not all(p.is_file() for p in required):
                    missing.append(f"{rat}/{mode}/seed_{seed}")
                    continue
                manifest = json.loads(required[0].read_text(encoding="utf-8"))
                if (manifest["rat"], manifest["mode"], manifest["seed"]) != (rat, mode, seed):
                    raise ValueError(f"Run identity does not match directory: {folder}")
                if manifest["status"] != "complete":
                    missing.append(f"{rat}/{mode}/seed_{seed}: incomplete")
                    continue
                fingerprint = manifest["data_sha256"]
                if rat in fingerprints and fingerprints[rat] != fingerprint:
                    raise ValueError(f"Inconsistent source data across runs for {rat}")
                fingerprints[rat] = fingerprint
                metrics = json.loads(required[1].read_text(encoding="utf-8"))
                records.append({"rat": rat, "seed": seed, "mode": mode, "folder": folder, "embedding": required[2], "metrics": metrics, "manifest": manifest})
    if missing and not allow_partial:
        raise FileNotFoundError("Missing completed runs (or use --allow-partial): " + ", ".join(missing))
    return records, missing


def full_embedding_grid(records, rats, seeds, output, *, layout="lmds"):
    """Animal columns, activity row, then all time rows followed by position rows."""
    style()
    selected = {(r["rat"], r["seed"]): r for r in records if r["mode"] == "full"}
    if not selected:
        return
    tables = {key: read_embedding(record["embedding"]) for key, record in selected.items()}
    activities = {}
    for rat in rats:
        expected = {r["manifest"]["raw_samples"] for (animal, _), r in selected.items() if animal == rat}
        if not expected:
            continue
        path = Path(output).parent / "calc" / "activity" / rat / "activity_trends.csv"
        data, smooth = read_activity_trends(path)
        if len(expected) != 1 or len(data) != next(iter(expected)) or data["timepoint"][0] != 0:
            raise ValueError(f"{rat}: activity trends do not match the full recording")
        activities[rat] = (data, smooth)
    fig = plt.figure(figsize=(2 * len(rats) + 1, 1.5 + 3.1 * len(seeds)))
    grid = fig.add_gridspec(
        1 + 2 * len(seeds),
        len(rats),
        height_ratios=[0.7, *([1] * (2 * len(seeds)))],
        left=0.14,
        right=0.93,
        bottom=0.04,
        top=0.97,
        wspace=0.26,
        hspace=0.32,
    )
    for label, row in (("a", 0), ("b", 1), ("c", 1 + len(seeds))):
        fig.text(0.015, grid[row, 0].get_position(fig).y1 + 0.008, label, fontsize=10, fontweight="bold", ha="left", va="bottom")
    block_bounds = {}
    for label, first in (("Time", 1), ("Position", 1 + len(seeds))):
        top = grid[first, 0].get_position(fig).y1
        bottom = grid[first + len(seeds) - 1, 0].get_position(fig).y0
        block_bounds[label] = (bottom, top)
    position_norm = Normalize(*POSITION_LIMITS_M)
    time_norm = Normalize(0, 1)
    for column, rat in enumerate(rats):
        activity_axis = fig.add_subplot(grid[0, column])
        if rat in activities:
            plot_activity_panel(activity_axis, rat, *activities[rat])
        else:
            activity_axis.text(0.5, 0.5, "Missing", ha="center", transform=activity_axis.transAxes)
        activity_axis.set_title(rat.capitalize(), fontsize=8)
        if column:
            activity_axis.set_ylabel("")
        for index, seed in enumerate(seeds):
            pair = [fig.add_subplot(grid[1 + index + offset * len(seeds), column]) for offset in (1, 0)]
            for axis, color in zip(pair, ("position", "time")):
                axis.set_gid(f"{rat}_{seed}_{color}")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_aspect("equal", adjustable="box")
                if column == 0:
                    axis.set_ylabel(f"Seed {seed}", fontsize=7)
            if (rat, seed) not in tables:
                for axis in pair:
                    axis.text(0.5, 0.5, "Missing", ha="center", transform=axis.transAxes)
                continue
            data = tables[rat, seed]
            data = data[np.random.default_rng(0).permutation(len(data))]
            for direction, marker, cmap in POSITION_STYLES:
                mask = data["direction"] == direction
                pair[0].scatter(
                    data["embedding_1"][mask],
                    data["embedding_2"][mask],
                    c=data["position"][mask],
                    norm=position_norm,
                    cmap=cmap,
                    marker=marker,
                    s=1,
                    linewidths=0,
                    rasterized=True,
                )
            relative_time = data["time_index"] / (len(activities[rat][0]) - 1)
            pair[1].scatter(data["embedding_1"], data["embedding_2"], c=relative_time, norm=time_norm, cmap=TIME_CMAP, s=1, linewidths=0, rasterized=True)
            for axis in pair:
                for coordinate, setter in (("embedding_1", axis.set_xlim), ("embedding_2", axis.set_ylim)):
                    low, high = float(data[coordinate].min()), float(data[coordinate].max())
                    pad = max((high - low) * 0.04, 1e-6)
                    setter(low - pad, high + pad)
    bottom, top = block_bounds["Time"]
    height = (top - bottom) * 0.45
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=time_norm, cmap=TIME_CMAP),
        cax=fig.add_axes([0.053, (top + bottom - height) / 2, 0.006, height]),
        orientation="vertical",
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    bar.set_label("Time(normalized)", fontsize=6)
    bar.ax.tick_params(labelsize=5, length=2)
    bottom, top = block_bounds["Position"]
    height = (top - bottom) * 0.45
    for index, (cmap, label) in enumerate(((RIGHT_POSITION_CMAP, "R"), (LEFT_POSITION_CMAP, "L"))):
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=position_norm, cmap=cmap),
            cax=fig.add_axes([0.035 + index * 0.018, (top + bottom - height) / 2, 0.006, height]),
            orientation="vertical",
            ticks=[] if label == "R" else [0, 0.4, 0.8, 1.2, 1.6],
        )
        bar.ax.set_title(label, fontsize=6, pad=4)
        if label == "L":
            bar.set_label("Position (m)", fontsize=6)
        bar.ax.tick_params(labelsize=5, length=2)
    save(fig, output, "rat_supp_S1", layout=layout)


def test_embedding_grid(records, rats, seeds, output, *, layout="lmds"):
    """Position-colored eval embeddings: training rows above held-out test rows."""
    if layout != "lmds":
        return
    style()
    selected = {(r["rat"], r["seed"]): r for r in records if r["mode"] == "eval" and r["rat"] in rats}
    if not selected:
        return
    tables = {
        key: {split: read_embedding(record["embedding"].parent / f"{split}_embedding.csv") for split in ("train", "test")}
        for key, record in selected.items()
    }
    rows = [(split, seed) for split in ("train", "test") for seed in seeds]
    fig = plt.figure(figsize=(2 * len(rats) + 1, 0.5 + 1.55 * len(rows)))
    sections = fig.add_gridspec(2, 1, left=0.14, right=0.98, bottom=0.035, top=0.94, hspace=0.18)
    grids = [section.subgridspec(len(seeds), len(rats), wspace=0.26, hspace=0.22) for section in sections]
    position_norm = Normalize(*POSITION_LIMITS_M)
    for column, rat in enumerate(rats):
        for index, (split, seed) in enumerate(rows):
            axis = fig.add_subplot(grids[index // len(seeds)][index % len(seeds), column])
            if index % len(seeds) == 0:
                axis.set_title(rat.capitalize(), fontsize=8)
            if column == 0:
                label = "Train (80%)" if split == "train" else "Test (20%)"
                axis.set_ylabel(f"{label}\nSeed {seed}", fontsize=7)
            axis.set_gid(f"{rat}_{seed}_{split}_position")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_aspect("equal", adjustable="box")
            if (rat, seed) not in selected:
                axis.text(0.5, 0.5, "Missing", ha="center", transform=axis.transAxes)
                continue
            data = tables[rat, seed][split]
            data = data[np.random.default_rng(0).permutation(len(data))]
            for direction, marker, cmap in POSITION_STYLES:
                mask = data["direction"] == direction
                axis.scatter(
                    data["embedding_1"][mask],
                    data["embedding_2"][mask],
                    c=data["position"][mask],
                    norm=position_norm,
                    cmap=cmap,
                    marker=marker,
                    s=1,
                    linewidths=0,
                    rasterized=True,
                )
            for coordinate, setter in (("embedding_1", axis.set_xlim), ("embedding_2", axis.set_ylim)):
                paired = tables[rat, seed]
                low = min(float(part[coordinate].min()) for part in paired.values())
                high = max(float(part[coordinate].max()) for part in paired.values())
                pad = max((high - low) * 0.04, 1e-6)
                setter(low - pad, high + pad)
    top = sections[0].get_position(fig).y1
    lower = sections[1].get_position(fig).y0
    height = (top - lower) * 0.45
    bottom = (lower + top - height) / 2
    for index, (cmap, label) in enumerate(((RIGHT_POSITION_CMAP, "R"), (LEFT_POSITION_CMAP, "L"))):
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=position_norm, cmap=cmap),
            cax=fig.add_axes([0.035 + index * 0.018, bottom, 0.006, height]),
            ticks=[] if label == "R" else [0, 0.4, 0.8, 1.2, 1.6],
        )
        bar.ax.set_title(label, fontsize=6, pad=4)
        if label == "L":
            bar.set_label("Position (m)", fontsize=6)
        bar.ax.tick_params(labelsize=5, length=2)
    for section, title in zip(sections, ("Training set (80%) · LMDS · Position", "Held-out test set (20%) · LMDS · Position")):
        bounds = section.get_position(fig)
        fig.text((bounds.x0 + bounds.x1) / 2, bounds.y1 + 0.038, title, fontsize=9, ha="center", va="bottom")
    save(fig, output, "rat_supp_S4", layout=layout)
    for name in ("rat_supp_S2_position", "rat_supp_S2_time"):
        for extension in ("pdf", "png"):
            (output / f"{name}.{extension}").unlink(missing_ok=True)


def update_embedding_notes(output, rats, seeds, *, layout="lmds"):
    animals = ", ".join(rat.capitalize() for rat in rats)
    seed_list = ", ".join(map(str, seeds))
    stem = "rat_supp_S1" if layout == "lmds" else f"rat_supp_S1_{layout}"
    layout_name = "LMDS" if layout == "lmds" else layout.upper()
    update_supp_report(
        output,
        "geotrinity_full_embeddings",
        f"# S1 · GeoTrinity full-recording embeddings\n\n"
        f"[Figure]({stem}.png) · [PDF]({stem}.pdf)\n\n"
        f"Animal columns: {animals}. a: raw population mean activity and its saved Savitzky–Golay trend. "
        f"b: time-colored {layout_name} embeddings; c: position/direction-colored embeddings, with seed rows {seed_list}. "
        "Time is window-center time_index / (raw_samples - 1), normalized per animal. "
        "Position and time views for each run use identical coordinates and limits. "
        "All exported observations are shown; seeds are technical repeats.",
    )


def update_test_embedding_notes(output, rats, seeds):
    animals = ", ".join(rat.capitalize() for rat in rats)
    seed_list = ", ".join(map(str, seeds))
    update_supp_report(
        output,
        "geotrinity_test_embeddings",
        "# S4 · GeoTrinity train/test embeddings\n\n"
        "[Figure](rat_supp_S4.png) · [PDF](rat_supp_S4.pdf)\n\n"
        f"Animal columns: {animals}; seed rows within each split: {seed_list}. Training rows (top) and held-out "
        "test rows (bottom) show all exported LMDS coordinates from the same chronological 80:20 evaluation. "
        "Train/test panels share axis limits within each animal and seed. Position/direction colors match S1. "
        "These are descriptive test visualizations, not additional independent animals.",
    )


def load_baselines(root):
    """Load all available full runs and verify recording and shared behavior labels."""
    runs, missing = {}, []
    for rat in RATS:
        for key, method, layout, _ in S2_COLUMNS:
            try:
                runs[rat, key] = load_run(root, rat, method, "full", METHOD_SEED, layout)
            except FileNotFoundError as error:
                if method == "geotrinity":
                    raise
                missing.append({"rat": rat, "method": method, "missing_file": str(error.filename)})
        available = [runs[rat, key] for key, _, _, _ in S2_COLUMNS if (rat, key) in runs]
        if not available:
            raise FileNotFoundError(f"No full seed {METHOD_SEED} baseline embeddings for {rat}")
        first = available[0]["manifest"]
        for run in available[1:]:
            manifest = run["manifest"]
            if any(manifest[key] != first[key] for key in ("data_sha256", "raw_samples", "neurons")):
                raise ValueError(f"Recording metadata differs among methods for {rat}")
        align_tables([run["full"] for run in available])
    return runs, missing


def plot_methods(runs):
    """Six layout columns; four animal rows in each time/position block."""
    style()
    figure = plt.figure(figsize=(12, 12.9))
    grid = figure.add_gridspec(
        2 * len(RATS) + 1,
        len(S2_COLUMNS),
        left=0.14,
        right=0.95,
        height_ratios=[*([1] * len(RATS)), 0.35, *([1] * len(RATS))],
        bottom=0.035,
        top=0.97,
        hspace=0.25,
        wspace=0.25,
    )
    bounds = {}
    for label, mode, first in (("a", "time", 0), ("b", "position", len(RATS) + 1)):
        top = grid[first, 0].get_position(figure).y1
        bottom = grid[first + len(RATS) - 1, 0].get_position(figure).y0
        bounds[mode] = (bottom, top)
        figure.text(0.015, top + 0.009, label, fontsize=10, fontweight="bold", va="bottom")
    position_norm, time_norm = Normalize(*POSITION_LIMITS_M), Normalize(0, 1)
    for row, rat in enumerate(RATS):
        for column, (method, _, _, name) in enumerate(S2_COLUMNS):
            axes = [figure.add_subplot(grid[row + offset * (len(RATS) + 1), column]) for offset in (0, 1)]
            for axis, mode in zip(axes, ("time", "position")):
                axis.set_gid(f"{rat}_{method}_{mode}")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_aspect("equal", adjustable="box")
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if column == 0:
                    axis.set_ylabel(rat.capitalize(), fontsize=7)
            if row == 0:
                for axis in axes:
                    axis.set_title(name, fontsize=7)
            if (rat, method) not in runs:
                for axis in axes:
                    axis.text(0.5, 0.5, "Not available", ha="center", va="center", fontsize=6, transform=axis.transAxes)
                continue
            run = runs[rat, method]
            table = run["full"]
            table = table[np.random.default_rng(0).permutation(len(table))]
            duration = run["manifest"]["raw_samples"] - 1
            if duration <= 0:
                raise ValueError(f"Recording must contain at least two bins: {rat}/{method}")
            axes[0].scatter(
                table["embedding_1"], table["embedding_2"], c=table["time_index"] / duration, cmap=TIME_CMAP, norm=time_norm, s=1, linewidths=0, alpha=0.8, rasterized=True
            )
            for direction, marker, cmap in POSITION_STYLES:
                mask = table["direction"] == direction
                axes[1].scatter(
                    table["embedding_1"][mask],
                    table["embedding_2"][mask],
                    c=table["position"][mask],
                    cmap=cmap,
                    norm=position_norm,
                    marker=marker,
                    s=1,
                    linewidths=0,
                    alpha=0.8,
                    rasterized=True,
                )
            coords = np.column_stack((table["embedding_1"], table["embedding_2"]))
            low, high = coords.min(axis=0), coords.max(axis=0)
            padding = np.maximum((high - low) * 0.04, 1e-9)
            for axis in axes:
                axis.set_xlim(low[0] - padding[0], high[0] + padding[0])
                axis.set_ylim(low[1] - padding[1], high[1] + padding[1])
    bottom, top = bounds["time"]
    height = (top - bottom) * 0.45
    bar = figure.colorbar(
        plt.cm.ScalarMappable(norm=time_norm, cmap=TIME_CMAP),
        cax=figure.add_axes([0.053, (top + bottom - height) / 2, 0.006, height]),
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    bar.set_label("Time(normalized)", fontsize=6)
    bar.ax.tick_params(labelsize=5, length=2)
    bottom, top = bounds["position"]
    height = (top - bottom) * 0.45
    for index, (cmap, label) in enumerate(((RIGHT_POSITION_CMAP, "R"), (LEFT_POSITION_CMAP, "L"))):
        bar = figure.colorbar(
            plt.cm.ScalarMappable(norm=position_norm, cmap=cmap),
            cax=figure.add_axes([0.035 + index * 0.018, (top + bottom - height) / 2, 0.006, height]),
            ticks=[] if label == "R" else [0, 0.4, 0.8, 1.2, 1.6],
        )
        bar.ax.set_title(label, fontsize=6, pad=4)
        if label == "L":
            bar.set_label("Position (m)", fontsize=6)
        bar.ax.tick_params(labelsize=5, length=2)
    return figure


def export_methods(results_root):
    results_root = Path(results_root)
    runs, missing = load_baselines(results_root)
    output = results_root / "figures/supp"
    output.mkdir(parents=True, exist_ok=True)
    save(plot_methods(runs), output, "rat_supp_S2")
    provenance = {
        "seed": METHOD_SEED,
        "scope": "full recording",
        "methods": list(METHODS),
        "rats": list(RATS),
        "position_colormaps": {"1": RIGHT_POSITION_CMAP, "0": LEFT_POSITION_CMAP},
        "position_limits_m": list(POSITION_LIMITS_M),
        "time_coloring": {"cmap": TIME_CMAP, "cmap_interval": [0.0, 1.0], "normalization": "time_index / (raw_samples - 1), within each animal"},
        "panels": {"a": "time", "b": "position"},
        "columns": [key for key, _, _, _ in S2_COLUMNS],
        "rows_per_panel": list(RATS),
        "missing": missing,
        "runs": [
            {
                "rat": rat,
                "method": method,
                "folder": str(run["folder"]),
                "samples": len(run["full"]),
                "raw_samples": run["manifest"]["raw_samples"],
                "data_sha256": run["manifest"]["data_sha256"],
                "layout": layout if method == "geotrinity" else "native",
            }
            for rat in RATS
            for key, method, layout, _ in S2_COLUMNS
            if (run := runs.get((rat, key))) is not None
        ],
    }
    calc = results_root / "figures/calc"
    calc.mkdir(parents=True, exist_ok=True)
    (calc / "rat_baseline_embedding_provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = (
        "# S2 · Rat baseline embeddings\n\n"
        "[Figure](rat_supp_S2.png) · [PDF](rat_supp_S2.pdf) · "
        "[Provenance](../calc/rat_baseline_embedding_provenance.json)\n\n"
        "Columns: behavior-assisted CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity. Panel a: recording time; panel b: position and direction. "
        "Each panel has four rows: Achilles, Buddy, Cicero, Gatsby. "
        "Full-recording seed 123 embeddings display all exported observations. "
        "Paired position/time views share coordinates and limits. Time uses full-range plasma and "
        "time_index / (raw_samples - 1), normalized within each animal to a shared 0–1 scale. "
        "Rightward circles use reversed cool; leftward triangles use reversed viridis, with a shared 0–1.6 m position scale. "
        "Color bars appear on the left. Missing runs are labeled Not available; methods may differ in supervision, "
        "temporal context and exported sample count. No models are trained and no test embeddings are shown.\n"
    )
    if any(entry["rat"] == "cicero" and entry["method"] == "tphate" for entry in missing):
        report += (
            "\nThe full-recording T-PHATE calculation for Cicero could not be completed due to excessive memory requirements.\n"
        )
    update_supp_report(output, "baseline_embeddings", report)
    for suffix in ("_position.pdf", "_position.png", "_time.pdf", "_time.png", ".json", ".md"):
        (output / f"rat_supp_S1_methods{suffix}").unlink(missing_ok=True)
    for extension in ("pdf", "png", "json", "md"):
        (output / f"rat_supp_S3_methods.{extension}").unlink(missing_ok=True)
    print(f"Baseline figures: {output}")
    for entry in missing:
        print(f"Missing: {entry['rat']} / {entry['method']}: {entry['missing_file']}")
    return output


def load_s3(root):
    """Load seed-123 3D coordinates and validate their provenance and labels."""
    root = Path(root)
    runs, missing = {}, []
    for rat in RATS:
        for key, method, layout, _ in S2_COLUMNS:
            folder = root / method / rat / "full" / f"seed_{METHOD_SEED}"
            if method == "geotrinity":
                path = folder / layout / "embedding_3D.csv"
                meta_path = folder / layout / "config_3D.json"
                manifest_path = folder / "manifest.json"
            else:
                path = folder / f"{method}_embedding_3D.csv"
                meta_path = manifest_path = folder / "manifest_3D.json"
            if not path.is_file() or not meta_path.is_file() or not manifest_path.is_file():
                if (rat, method) == ("cicero", "tphate"):
                    missing.append({"rat": rat, "method": method, "reason": "full 3D calculation exceeded available memory"})
                    continue
                raise FileNotFoundError(f"Missing 3D input or metadata: {rat}/{key} ({path})")
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("rat"), manifest.get("method"), manifest.get("mode"), manifest.get("seed"), manifest.get("status")) != (
                rat,
                method,
                "full",
                METHOD_SEED,
                "complete",
            ):
                raise ValueError(f"Invalid 3D run manifest: {manifest_path}")
            if method == "geotrinity":
                if (metadata.get("rat"), metadata.get("method"), metadata.get("mode"), metadata.get("seed")) != (
                    rat,
                    layout,
                    "full",
                    METHOD_SEED,
                ) or metadata.get("data_sha256") != manifest.get("data_sha256"):
                    raise ValueError(f"Invalid GeoTrinity 3D metadata: {meta_path}")
            elif manifest.get("embedding_dim") != 3:
                raise ValueError(f"Expected three-dimensional output: {manifest_path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = manifest.get("file_sha256", {}).get(path.name)
            if expected and digest != expected:
                raise ValueError(f"3D embedding hash mismatch: {path}")
            table = read_embedding(path)
            required = ("time_index", "window_start", "window_end", "embedding_1", "embedding_2", "embedding_3", "position", "direction")
            if not set(required).issubset(table.dtype.names or ()) or len(table) == 0 or not all(np.isfinite(table[name]).all() for name in required):
                raise ValueError(f"Invalid 3D embedding fields: {path}")
            n = manifest["raw_samples"]
            if n < 2 or (table["time_index"] < 0).any() or (table["time_index"] >= n).any() or not np.isin(table["direction"], (0, 1)).all():
                raise ValueError(f"Invalid behavior labels or time indices: {path}")
            if method == "geotrinity" and not np.array_equal(table["time_index"], (table["window_start"] + table["window_end"]) // 2):
                raise ValueError(f"GeoTrinity window centers do not match labels: {path}")
            runs[rat, key] = {"full": table, "manifest": manifest, "path": path, "sha256": digest, "layout": layout}
        available = [runs[rat, key] for key, _, _, _ in S2_COLUMNS if (rat, key) in runs]
        first = available[0]["manifest"]
        if any(any(r["manifest"][field] != first[field] for field in ("data_sha256", "raw_samples", "neurons")) for r in available[1:]):
            raise ValueError(f"Inconsistent recording metadata: {rat}")
        align_tables([r["full"] for r in available])
    return runs, missing


def add_s3_direction_axes(ax):
    """Draw a scale-free orientation key using the subplot's camera angles."""
    elevation, azimuth = np.deg2rad([ax.elev, ax.azim])
    directions = (
        (-np.sin(azimuth), -np.sin(elevation) * np.cos(azimuth)),
        (np.cos(azimuth), -np.sin(elevation) * np.sin(azimuth)),
        (0, np.cos(elevation)),
    )
    origin = np.array([-0.10, 0.16])
    for label, direction in zip(("x", "y", "z"), directions):
        direction = np.asarray(direction)
        endpoint = origin + 0.20 * direction
        ax.annotate(
            "",
            xy=endpoint,
            xytext=origin,
            xycoords=ax.transAxes,
            arrowprops={"arrowstyle": "-|>", "color": "#555555", "linewidth": 0.5, "mutation_scale": 4, "shrinkA": 0, "shrinkB": 0},
            annotation_clip=False,
        )
        text_position = endpoint + 0.045 * direction / np.linalg.norm(direction)
        ax.text2D(*text_position, label, transform=ax.transAxes, fontsize=6, color="#555555", ha="center", va="center", clip_on=False)


def plot_s3(runs):
    """Show all exported points with matching 3D views for both colorings."""
    style()
    fig = plt.figure(figsize=(12, 12.9))
    grid = fig.add_gridspec(
        2 * len(RATS) + 1,
        len(S2_COLUMNS),
        left=0.14,
        right=0.96,
        height_ratios=[*([1] * len(RATS)), 0.35, *([1] * len(RATS))],
        bottom=0.035,
        top=0.97,
        hspace=0.20,
        wspace=0.16,
    )
    norms = {"time": Normalize(0, 1), "position": Normalize(*POSITION_LIMITS_M)}
    bounds = {}
    for label, mode, first in (("a", "time", 0), ("b", "position", len(RATS) + 1)):
        top = grid[first, 0].get_position(fig).y1
        bottom = grid[first + len(RATS) - 1, 0].get_position(fig).y0
        bounds[mode] = bottom, top
        fig.text(0.015, top + 0.009, label, fontsize=10, fontweight="bold", va="bottom")
    for row, rat in enumerate(RATS):
        for col, (key, _, _, name) in enumerate(S2_COLUMNS):
            for offset, mode in enumerate(("time", "position")):
                ax = fig.add_subplot(grid[row + offset * (len(RATS) + 1), col], projection="3d")
                ax.set_gid(f"{rat}_{key}_{mode}")
                ax.set_axis_off()
                ax.view_init(elev=22, azim=-60)
                ax.set_box_aspect((1, 1, 1))
                if row == 0:
                    ax.set_title(name, fontsize=7, pad=1)
                if col == 0:
                    ax.text2D(-0.42, 0.5, rat.capitalize(), rotation=90, fontsize=7, ha="center", va="center", transform=ax.transAxes)
                    add_s3_direction_axes(ax)
                if (rat, key) not in runs:
                    continue
                run = runs[rat, key]
                table = run["full"][np.random.default_rng(0).permutation(len(run["full"]))]
                xyz = [table[f"embedding_{i}"] for i in (1, 2, 3)]
                if mode == "time":
                    ax.scatter(
                        *xyz,
                        c=table["time_index"] / (run["manifest"]["raw_samples"] - 1),
                        cmap=TIME_CMAP,
                        norm=norms[mode],
                        s=0.5,
                        linewidths=0,
                        alpha=0.8,
                        rasterized=True,
                        depthshade=False,
                    )
                else:
                    for direction, marker, cmap in POSITION_STYLES:
                        mask = table["direction"] == direction
                        ax.scatter(
                            *(v[mask] for v in xyz),
                            c=table["position"][mask],
                            cmap=cmap,
                            norm=norms[mode],
                            marker=marker,
                            s=0.5,
                            linewidths=0,
                            alpha=0.8,
                            rasterized=True,
                            depthshade=False,
                        )
                for values, setter in zip(xyz, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                    lo, hi = values.min(), values.max()
                    pad = max((hi - lo) * 0.04, 1e-9)
                    setter(lo - pad, hi + pad)
    bottom, top = bounds["time"]
    height = (top - bottom) * 0.45
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norms["time"], cmap=TIME_CMAP),
        cax=fig.add_axes([0.053, (top + bottom - height) / 2, 0.006, height]),
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    bar.set_label("Time(normalized)", fontsize=6)
    bar.ax.tick_params(labelsize=5, length=2)
    bottom, top = bounds["position"]
    height = (top - bottom) * 0.45
    for index, (cmap, label) in enumerate(((RIGHT_POSITION_CMAP, "R"), (LEFT_POSITION_CMAP, "L"))):
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norms["position"], cmap=cmap),
            cax=fig.add_axes([0.035 + index * 0.018, (top + bottom - height) / 2, 0.006, height]),
            ticks=[] if label == "R" else [0, 0.4, 0.8, 1.2, 1.6],
        )
        bar.ax.set_title(label, fontsize=6, pad=4)
        if label == "L":
            bar.set_label("Position (m)", fontsize=6)
        bar.ax.tick_params(labelsize=5, length=2)
    return fig


def export_s3(root):
    root = Path(root)
    runs, missing = load_s3(root)
    output = root / "figures/supp"
    calc = root / "figures/calc"
    output.mkdir(parents=True, exist_ok=True)
    calc.mkdir(parents=True, exist_ok=True)
    save(plot_s3(runs), output, "rat_supp_S3")
    provenance = {
        "seed": METHOD_SEED,
        "scope": "full recording",
        "columns": [x[0] for x in S2_COLUMNS],
        "rows": list(RATS),
        "view": {"elevation": 22, "azimuth": -60},
        "missing": missing,
        "runs": [
            {"rat": rat, "column": key, "path": str(run["path"]), "sha256": run["sha256"], "samples": len(run["full"]), "data_sha256": run["manifest"]["data_sha256"]}
            for (rat, key), run in runs.items()
        ],
    }
    (calc / "rat_supp_S3_provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_supp_report(
        output,
        "s3_3d_embeddings",
        """# S3 · Three-dimensional full-recording embeddings

[Figure](rat_supp_S3.png) · [PDF](rat_supp_S3.pdf) · [Provenance](../calc/rat_supp_S3_provenance.json)

Columns are CEBRA (behavior-assisted), T-PHATE, MARBLE, BCNE, and GeoTrinity; rows are Achilles, Buddy, Cicero and Gatsby. Panel a colors normalized recording time; panel b colors position and travel direction as in S2. All exported seed 123 points are shown; paired views use the same coordinates, bounds and camera. The x, y, z arrows at the left of each row indicate embedding coordinate directions, without a numerical scale. Each 3D embedding uses its own coordinate scale. Cicero T-PHATE is blank because the full-recording computation exceeded available memory. CEBRA, MARBLE and BCNE use independently trained 3D output models; T-PHATE computes a 3D embedding; GeoTrinity fits 3D layouts to latent features from the existing model. Visual geometry does not establish decoding accuracy or method superiority.""",
    )
    report_path = output / "rat_supp.md"
    report = report_path.read_text(encoding="utf-8")
    index_line = "- [S3](rat_supp_S3.png): three-dimensional full-recording embeddings."
    if index_line not in report and "<!-- rat-supp:index:end -->" in report:
        report = report.replace("<!-- rat-supp:index:end -->", index_line + "\n\n<!-- rat-supp:index:end -->", 1)
        report_path.write_text(report, encoding="utf-8")
    print(f"S3 figure: {output}", flush=True)


def render_activity(root, rats):
    """Render saved activity/SG values; never smooth or load raw spikes here."""
    import torch

    for rat in rats:
        folder = Path(root) / "figures/calc/activity" / rat
        path = folder / "activity_trends.csv"
        data, column = read_activity_trends(path)
        metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if metadata.get("activity_trends_sha256") != file_sha256(path):
            raise ValueError(f"Changed activity calculation: {path}")
        output = Path(root) / "figures/supp/activity" / rat
        output.mkdir(parents=True, exist_ok=True)
        plot_trends(*(torch.as_tensor(data[key].copy(), dtype=torch.float64) for key in ("timepoint", "mean_activity", column)), output / "multiscale_activity", rat=rat, window_length=int(column[3:]))


# =============================================================================
# Supplementary Metric Views (S5, S6, S7, S8, S9)
# =============================================================================


DISPLAY = {"cebra": "CEBRA", "tphate": "T-PHATE", "marble": "MARBLE", "bcne": "BCNE", "geotrinity": "GeoTrinity"}
S7_STEM = "rat_supp_S7"
S9_STEM = "rat_supp_S9"


def radar_seed_summary(grouped, methods, representation, metric):
    values = np.array([[[float(grouped[rat, method, representation][seed][metric]) for seed in SEEDS] for rat in RATS] for method in methods])
    if (
        not np.isfinite(values).all()
        or (metric.endswith("_cm") and (values < 0).any())
        or (metric == "direction_balanced_accuracy" and ((values < 0) | (values > 1)).any())
    ):
        raise ValueError(f"Invalid {representation} {metric}")
    return values.mean(axis=-1), values.std(axis=-1, ddof=1)


def draw_animal_radar(ax, methods, means, errors, label, letter, *, lower, upper, ticks, reverse=False):
    """One spoke per animal, with radial tick labels in the original units."""
    angles = np.arange(len(RATS)) * (2 * np.pi / len(RATS))
    closed_angles = np.r_[angles, angles[0]]
    radii = upper - means if reverse else means - lower
    tick_radii = upper - ticks if reverse else ticks - lower
    ax.set_ylim(0, upper - lower)
    ax.set_yticks(tick_radii, [f"{tick:g}".replace("-", "−") for tick in ticks], fontsize=6)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(35)
    ax.set_xticks(angles, [rat.capitalize() for rat in RATS], fontsize=7)
    ax.grid(color="#d0d0d0", linewidth=0.5)
    ax.set_title(label, fontsize=8, pad=17)
    ax.text(-0.055, 1.19, letter, transform=ax.transAxes, fontweight="bold", ha="right", va="center")
    for method, radius, error in zip(methods, radii, errors):
        color = SUPP_METHOD_COLORS[method]
        ax.plot(closed_angles, np.r_[radius, radius[0]], color=color, lw=1.1)
        ax.errorbar(angles, radius, yerr=error, fmt="o", color=color, ms=2.8, lw=0.8, capsize=2)


def load_decoding_groups(calc):
    """Read one row per animal, model seed and representation."""
    with (calc / "rat_eval_decoding_seed_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    methods = ("cebra", "marble", "bcne", "geotrinity")
    grouped = {}
    for row in rows:
        key = (row["rat"], row["method"], row["representation"])
        seed = int(row["seed"])
        if key[0] not in RATS or key[1] not in methods or key[2] not in ("hidden", "2D") or seed not in SEEDS:
            raise ValueError(f"Unexpected S8 row: {key}/{seed}")
        bucket = grouped.setdefault(key, {})
        if seed in bucket:
            raise ValueError(f"Duplicate S8 seed: {key}/{seed}")
        bucket[seed] = row
    for rat in RATS:
        for method in methods:
            for representation in ("hidden", "2D"):
                if set(grouped.get((rat, method, representation), {})) != set(SEEDS):
                    raise ValueError(f"Missing S8 seeds: {rat}/{method}/{representation}")
    return grouped, methods


def plot_s7(root):
    root = Path(root)
    output = root / "figures/supp"
    folder = root / "figures/calc/representation_metrics/hidden"
    style()
    figure = plt.figure(figsize=(10, 8.6), layout="constrained")
    draw_eval_overview(figure, folder, summarize(folder))
    save_figure(figure, output, S7_STEM)
    update_supp_report(
        output,
        "s7_representation_metrics",
        f"""# S7 · Hidden representation

[PNG]({S7_STEM}.png) · [PDF]({S7_STEM}.pdf) · [Held-out evaluation summary](../calc/representation_metrics/hidden/summary.csv)

Held-out hidden-space evaluation displays velocity R² (Euclidean kNN and Ridge), cross-cycle geometric consistency, time-lagged RSA, and cross-animal calibration. Calibration uses labeled cycles from the target animal's training segment, with separate rows for kNN and Ridge. Single-point position RSA corresponds to the zero-lag point of the time-lagged curve. Fixed cosine 36-NN position R² and MedAE (cm) are shown in [S9]({S9_STEM}.pdf).""",
    )


def draw_decoding_radar(figure, grouped, methods):
    """Compare animals on three hidden-space decoding metrics."""
    figure.suptitle("Held-out hidden-space decoding · fixed cosine 36-NN", fontsize=10, fontweight="bold")
    specs = (
        ("direction_balanced_accuracy", "Direction BA ↑"),
        ("position_r2", "Position R² ↑"),
        ("position_medae_cm", "Position MedAE (cm) ↓"),
    )
    source = []
    grid = figure.add_gridspec(2, len(specs), height_ratios=[1, 0.12])
    for index, (metric, label) in enumerate(specs):
        ax = figure.add_subplot(grid[0, index], projection="polar")
        means, errors = radar_seed_summary(grouped, methods, "hidden", metric)
        for method_index, method in enumerate(methods):
            for rat_index, rat in enumerate(RATS):
                source.append(
                    dict(
                        rat=rat,
                        method=method,
                        representation="hidden",
                        metric=metric,
                        mean=float(means[method_index, rat_index]),
                        seed_sd=float(errors[method_index, rat_index]),
                        n_seeds=len(SEEDS),
                    )
                )
        reverse = metric.endswith("_cm")
        lower, upper = 0.0, 1.0
        ticks = np.arange(0, 1.01, 0.25)
        if reverse:
            upper = max(20.0, np.ceil(np.max(means + errors) / 20) * 20)
            ticks = np.arange(upper, -1, -20)
        elif metric == "position_r2":
            lower = min(0.0, np.floor(2 * np.min(means - errors)) / 2)
            upper = max(1.0, float(np.max(means + errors)))
            ticks = np.arange(lower, 1.01, 0.5)
            if lower < 0:
                ticks = np.unique(np.r_[ticks, lower / 2])
        draw_animal_radar(ax, methods, means, errors, label, chr(ord("a") + index), lower=lower, upper=upper, ticks=ticks, reverse=reverse)
    legend = figure.add_subplot(grid[1, :])
    legend.set_axis_off()
    handles = [Line2D([], [], color=SUPP_METHOD_COLORS[method], lw=1.1, marker="o", ms=2.5, label=DISPLAY[method]) for method in methods]
    legend.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, fontsize=7)
    return source


def write_radar_source(calc, source):
    write_csv(calc / "rat_supp_S9_radar_source.csv", source)
    manifest_path = calc / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"] = sorted(set(manifest.get("files", [])) | {"rat_supp_S9_radar_source.csv"})
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_s8_cross_animal_tables(root):
    """Read preserved calculation tables; combining figures never recalculates."""
    calc = Path(root) / "figures/calc"
    names = (
        "rat_cross_animal_template_alignment",
        "rat_cross_animal_hidden_position_summary",
        "rat_cross_animal_position_consistency_2d_summary",
    )
    tables = []
    for name in names:
        with (calc / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Empty S8 source: {name}")
        tables.append(rows)
    metadata = json.loads((calc / "rat_cross_animal_hidden_position_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("seeds") != list(SEEDS):
        raise ValueError("S8 hidden transfer requires seeds 123, 456, 789")
    for name, expected in metadata["output_sha256"].items():
        if file_sha256(calc / name) != expected:
            raise ValueError(f"Hidden transfer calculation file changed: {name}")
    if len(tables[1]) != 64 or len({(r["method"], r["source"], r["target"]) for r in tables[1]}) != 64:
        raise ValueError("S8 transfer row requires 48 transfers and 16 controls")
    consistency_meta = json.loads((calc / "rat_cross_animal_position_consistency_2d_metadata.json").read_text(encoding="utf-8"))
    if consistency_meta.get("seeds") != list(SEEDS):
        raise ValueError("S8 2D consistency requires three seeds")
    for name, expected in consistency_meta["output_sha256"].items():
        if file_sha256(calc / name) != expected:
            raise ValueError(f"2D consistency calculation changed: {name}")
    if len(tables[2]) != len(CONSISTENCY_COLUMNS) * 12 or any(int(r.get("n_seeds", 0)) != 3 for rows in tables[1:3] for r in rows):
        raise ValueError("Incomplete three-seed S8 summary")
    return tables


def plot_s8_cross_animal_combined(tables):
    """Three cross-animal comparisons with separate row scales."""
    methods = ("cebra", "marble", "bcne", "geotrinity")
    columns = [(method, "CEBRA (behavior)" if method == "cebra" else DISPLAY[method]) for method in methods]
    full_columns = [(key, DISPLAY["geotrinity"] if key == "geotrinity_lmds" else title) for key, _, _, title in CONSISTENCY_COLUMNS]
    titles = (
        "Cycle-held-out 2D template consistency",
        "Behavior-calibrated hidden-space transfer decoding",
        "In-sample 2D position-aligned consistency",
    )
    selected = [float(r["r2"]) for r in tables[0] if r["method"] in methods and np.isfinite(float(r["r2"]))]
    transfer_max = max(5.0, np.ceil(max(float(r["mae_cm"]) for r in tables[1]) / 5) * 5)
    ranges = ((min(-0.5, min(selected)), 1), (0, transfer_max), (0, 1))
    labels = ("Held-out template R²", "Mean position MAE (cm)", "Mean in-sample R²")
    style()
    fig = plt.figure(figsize=(12, 9))
    grid = fig.add_gridspec(3, 1, left=0.085, right=0.91, bottom=0.065, top=0.94, hspace=0.80)
    for row, rows in enumerate(tables):
        row_columns = columns if row < 2 else full_columns
        cells = grid[row].subgridspec(1, len(row_columns), wspace=0.30)
        region = grid[row].get_position(fig)
        fig.text(0.045, region.y1 + 0.045, chr(ord("a") + row), fontsize=10, fontweight="bold", va="bottom")
        fig.text(0.498, region.y1 + 0.045, titles[row], fontsize=8.5, fontweight="normal", ha="center", va="bottom")
        lower, upper = ranges[row]
        norm = Normalize(lower, upper)
        for col, (key, title) in enumerate(row_columns):
            ax = fig.add_subplot(cells[col])
            ax.set_gid(f"s8_row{row + 1}_{key}")
            matrix = np.full((4, 4), np.nan)
            for i, src in enumerate(RATS):
                for j, dst in enumerate(RATS):
                    if i == j and row != 1:
                        continue
                    values = [float(r["mae_cm"] if row == 1 else r["r2"]) for r in rows if (r["method"], r["source"], r["target"]) == (key, src, dst)]
                    values = [v for v in values if np.isfinite(v)]
                    if not values:
                        raise ValueError(f"Missing S8 cell: row {row + 1}, {key}, {src}, {dst}")
                    if row != 0 and len(values) != 1:
                        raise ValueError("Duplicate S8 score")
                    matrix[i, j] = np.mean(values)
            image = ax.imshow(matrix, norm=norm, cmap="viridis_r" if row == 1 else "viridis", interpolation="nearest")
            for i in range(4):
                for j in range(4):
                    if np.isfinite(matrix[i, j]):
                        value = matrix[i, j]
                        dark = norm(value) > 0.5 if row == 1 else norm(value) < 0.55
                        ax.text(j, i, f"{value:.1f}" if row == 1 else f"{value:.2f}", ha="center", va="center", fontsize=6, color="white" if dark else "black")
                if row == 1:
                    ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#666666", linewidth=0.7))
            ax.set_title(title, fontsize=7, pad=16)
            ax.set_xticks(range(4), [r[:3].capitalize() for r in RATS], rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
            ax.set_yticks(range(4), [r[:3].capitalize() for r in RATS] if col == 0 else [], fontsize=6)
            ax.tick_params(length=0)
            ax.set_xlabel("Target animal", fontsize=6)
            if col == 0:
                ax.set_ylabel("Source animal", fontsize=6)
        bar = fig.colorbar(image, cax=fig.add_axes([0.94, region.y0 + 0.12 * region.height, 0.008, 0.76 * region.height]))
        bar.set_label(labels[row], fontsize=6)
        bar.ax.tick_params(labelsize=6)
    fig.text(0.085, 0.015, "Row 2 outlined diagonal: within-animal control. R²: higher is better; MAE: lower is better.", fontsize=6)
    return fig


def export_s8(root):
    """Assemble S8 cross-animal template alignment, hidden-space transfer, and 2D consistency rows."""
    root = Path(root)
    output = root / "figures/supp"
    tables = load_s8_cross_animal_tables(root)
    save(plot_s8_cross_animal_combined(tables), output, "rat_supp_S8")
    update_supp_report(
        output,
        "s8_cross_animal",
        """# S8 · Cross-animal representation and decoding

[PNG](rat_supp_S8.png) · [PDF](rat_supp_S8.pdf)

The three rows show cycle-held-out templates, behavior-calibrated hidden decoding, and 2D position-aligned consistency. In each matrix, rows identify source animals and columns target animals. No representation models are retrained. Rows 2 and 3 independently recompute seeds 123, 456, 789 and display equal-weight seed means; sample SDs (ddof=1) remain in the summary tables. Row 1 retains its previous calculation. Each row has one shared panel label, a–c from top to bottom.

| Row | Panels | Methods | Score |
|---|---|---|---|
| 1 | a | CEBRA (behavior), MARBLE, BCNE, GeoTrinity | Cycle-held-out template R² |
| 2 | b | CEBRA (behavior), MARBLE, BCNE, GeoTrinity hidden | Target-test position MAE (cm) |
| 3 | c | CEBRA (behavior), MARBLE, BCNE, GeoTrinity | 2D in-sample consistency R² |

## Row 1 · Cycle-held-out templates

[Source](../calc/rat_cross_animal_template_alignment.csv). Former S6a, restricted to the four methods with hidden-space transfer results; T-PHATE calculation data remain preserved. Full-recording 2D representations are averaged into 20 fixed position bins × two travel directions. Even-numbered complete-cycle IDs fit source-to-target linear regression; odd IDs evaluate R². Both animals and both parity sets must occupy a bin for it to be included. Cells average available seed-specific scores over seeds 123, 456, 789. GeoTrinity uses LMDS coordinates. R² can be negative. Embeddings themselves were fitted to full recordings, so the cycle split holds out the mapping evaluation, not representation learning. Position/direction labels provide correspondence; this is not unsupervised cross-animal alignment.

## Row 2 · Hidden-space transfer

[Seed metrics](../calc/rat_cross_animal_hidden_position_metrics.csv) · [Mean and SD](../calc/rat_cross_animal_hidden_position_summary.csv) · [Predictions](../calc/rat_cross_animal_hidden_position_predictions.csv) · [Training bins](../calc/rat_cross_animal_hidden_alignment_bins.csv) · [Mappings](../calc/rat_cross_animal_hidden_ridge_mappings.npz) · [Matched indices](../calc/rat_cross_animal_hidden_matched_indices.npz) · [Metadata](../calc/rat_cross_animal_hidden_position_metadata.json).

Existing eval hidden representations, independently evaluated for seeds 123, 456, 789. Each displayed cell is the mean of three seed-specific MAEs; sample SDs are provided in the summary CSV. Neither features nor predictions are pooled before fitting or scoring. For each animal/method a StandardScaler is fitted only to selected training vectors, without PCA. Training vectors are averaged in 20 fixed position bins over 0–1.6 m crossed with direction. Target-to-source Ridge (alpha=1, intercept, SVD solver) uses shared occupied training bins only. A cosine-distance 36-neighbor uniform-weight position decoder fits the source training vectors and positions. Frozen target scaling, Ridge mapping and source decoder predict every matched target test point. No target test labels enter scaling, calibration, training or parameter selection. Off-diagonal cells show MAE in cm; outlined diagonal cells show within-target controls using the same target training samples and decoder protocol. Compare transfer with the diagonal control in the same column. This is behavior-calibrated transfer using the full target training segment, not zero-shot or few-shot transfer. Existing eval neural preprocessing is reused, so this is an offline comparison rather than causal online decoding. Three technical seeds are not independent biological replicates; no statistical significance is inferred.

## Row 3 · MARBLE notebook consistency

[2D seed scores](../calc/rat_cross_animal_position_consistency_2d.csv) · [2D mean and SD](../calc/rat_cross_animal_position_consistency_2d_summary.csv) · [3D scores](../calc/rat_cross_animal_position_consistency_3d.csv) · [2D templates](../calc/rat_cross_animal_position_templates_2d.csv) · [3D templates](../calc/rat_cross_animal_position_templates_3d.csv) · [2D metadata](../calc/rat_cross_animal_position_consistency_2d_metadata.json) · [3D metadata](../calc/rat_cross_animal_position_consistency_3d_metadata.json).

Row 3 shows CEBRA, MARBLE, BCNE and GeoTrinity; 3D results remain in the source tables. It uses the public MARBLE Fig. 5e notebook scoring protocol on full-recording embeddings. Row 3 independently computes 2D scores for seeds 123, 456, 789, displaying mean R² and retaining sample SD in its summary table. Within each method, 100 edges spanning the four animals' global observed position range generate bin IDs 1–99. Each bin gives a mean embedding; empty bins expand by neighboring bin-ID radius 1 then 2. Bin means are L2-normalized. Directions are pooled. Ordinary linear regression with intercept fits source templates to target templates and evaluates R² on those same 99 templates, with uniform averaging over target coordinates. The row retains a 0–1 scale and blank diagonal. These are in-sample template scores, not held-out decoding. The paper describes Procrustes; the public notebook calls CEBRA consistency_score, whose helper uses position-bin means, unit normalization and in-sample regression without an explicit Procrustes step. Existing training configurations are retained, so this is not an exact reproduction of published values. CEBRA-Time is unavailable; T-PHATE is excluded because Cicero full results are missing. BCNE and GeoTrinity are additional comparisons. CEBRA uses behavior supervision; scoring uses position labels for every method.

Recalculate rows 2 and 3: `python rat_analysis/run_plot_calc.py cross-rat-hidden --methods all` and `python rat_analysis/run_plot_calc.py cross-rat-2d --methods all`; baseline hidden arrays must first be extracted for all three seeds. Reproduce the combined figure: `python rat_analysis/run_plot_supp.py --figure S8`. Continuity scores remain in `../calc/rat_neighborhood_continuity_metrics.csv`.

References: [MARBLE notebook](https://github.com/Dynamics-of-Neural-Systems-Lab/MARBLE/blob/main/examples/rat_hippocampus/multianimal_consistency.ipynb), [CEBRA metrics](https://github.com/AdaptiveMotorControlLab/CEBRA/blob/main/cebra/integrations/sklearn/metrics.py), [CEBRA helpers](https://github.com/AdaptiveMotorControlLab/CEBRA/blob/main/cebra/integrations/sklearn/helpers.py).
""",
    )
    report_path = output / "rat_supp.md"
    report = report_path.read_text(encoding="utf-8")
    report = re.sub(r"^- \[S8\].*$", "- [S8](rat_supp_S8.png): cross-animal template consistency and decoding.", report, flags=re.M)
    report_path.write_text(report, encoding="utf-8")
    print(f"Combined S8 figure: {output}", flush=True)


def cycle_score_spread(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    return mean, (values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean))


def draw_position_error_profile(figure, eval_rows):
    figure.suptitle("Hidden-space position error by direction and track position", fontsize=10, fontweight="bold")
    grid = figure.add_gridspec(5, len(RATS), height_ratios=(0.20, 1, 0.24, 1, 0.24))
    colors = SUPP_METHOD_COLORS
    centers = (np.arange(POSITION_BINS) + 0.5) * 160 / POSITION_BINS
    eval_axes = {}
    max_error = 0.0
    for col, rat in enumerate(RATS):
        for direction, row in zip(CYCLE_DIRECTIONS, (1, 3)):
            ax = figure.add_subplot(grid[row, col], sharey=eval_axes.get((direction, 0)))
            eval_axes[direction, col] = ax
            coverage = figure.add_subplot(grid[row + 1, col], sharex=ax)
            ax.tick_params(axis="x", labelbottom=False)
            if direction == 0:
                ax.set_title(rat.capitalize(), fontsize=8)
            for method in EVAL_METHODS:
                values = []
                for seed in SEEDS:
                    data = sorted(
                        (r for r in eval_rows if (r["rat"], r["method"], r["seed"], r["direction"]) == (rat, method, seed, direction)),
                        key=lambda r: r["position_bin"],
                    )
                    values.append([r["mae_cm"] for r in data])
                mean, sd = cycle_score_spread(values)
                max_error = max(max_error, float(np.nanmax(mean + sd)))
                ax.plot(centers, mean, color=colors[method], marker="o", ms=1.8, lw=0.9)
                ax.fill_between(centers, np.maximum(mean - sd, 0), mean + sd, color=colors[method], alpha=0.13, linewidth=0)
            bars = sorted(
                (r for r in eval_rows if (r["rat"], r["method"], r["seed"], r["direction"]) == (rat, "geotrinity", 123, direction)),
                key=lambda r: r["position_bin"],
            )
            counts = [r["n_complete_cycles"] for r in bars]
            coverage.bar(centers, counts, width=7, color=".68")
            max_count = max(counts)
            coverage.set_ylim(0, max(1, max_count) * 1.08)
            coverage.set_yticks([0, max_count] if max_count else [0])
            coverage.set_xticks([0, 40, 80, 120, 160])
            coverage.set_xlim(0, 160)
            coverage.tick_params(length=2, labelsize=5)
            if direction == 0:
                coverage.tick_params(axis="x", labelbottom=False)
            else:
                coverage.set_xlabel("True position (cm)", labelpad=2)
            if col == 0:
                ax.set_ylabel(f"Direction {direction}\nMAE (cm)")
                coverage.set_ylabel("Cycles", fontsize=5, labelpad=2)
            ax.grid(axis="y", alpha=0.16)
    for ax in eval_axes.values():
        ax.set_ylim(0, max_error * 1.06)
    legend = figure.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles = [Line2D([], [], color=colors[m], marker="o", lw=1, label=DISPLAY[m]) for m in EVAL_METHODS]
    legend.legend(handles=handles, loc="center", ncol=len(handles), frameon=False)


def load_cycle_plot_tables(calc):
    """Validate and load the saved direction AUC and decoding profiles."""
    readiness = cycle_tables_readiness(calc)
    if not readiness["ready"]:
        raise FileNotFoundError(
            f"Missing cycle table inputs: {', '.join(readiness['missing'])}. Run python rat_analysis/run_plot_calc.py cycle-metrics --methods all first."
        )
    scores_name, eval_name, protocol_name = S9_PLOT_INPUTS
    protocol = json.loads((calc / protocol_name).read_text(encoding="utf-8"))
    if protocol["seeds"] != list(SEEDS) or protocol["position_bins"] != POSITION_BINS or protocol["track_length_cm"] != 160 or set(protocol["animals"]) != set(RATS):
        raise ValueError("Unexpected S9 cycle metrics protocol")
    scores = read_rows(calc, scores_name)
    eval_rows = read_rows(calc, eval_name)
    full_keys = [(r["rat"], r["method"], int(r["seed"])) for r in scores]
    eval_keys = [(r["rat"], r["method"], int(r["seed"]), int(r["direction"]), int(r["position_bin"])) for r in eval_rows]
    missing = {(r["rat"], r["method"], int(r["seed"])) for r in protocol["missing_full"]}
    allowed_missing = {("cicero", "tphate", seed) for seed in SEEDS}
    expected_full = {(rat, method, seed) for rat in RATS for method in METHODS for seed in SEEDS}
    expected_eval = {(rat, method, seed, direction, bin_id) for rat in RATS for method in EVAL_METHODS for seed in SEEDS for direction in CYCLE_DIRECTIONS for bin_id in range(POSITION_BINS)}
    if missing - allowed_missing or set(full_keys) != expected_full - missing or len(set(full_keys)) != len(full_keys) or set(eval_keys) != expected_eval or len(set(eval_keys)) != len(eval_keys):
        raise ValueError("Incomplete or duplicate S9 cycle metrics")
    for row in scores:
        row["direction_auc"] = float(row["direction_auc"])
    for row in eval_rows:
        for field in ("seed", "direction", "position_bin", "n_complete_cycles"):
            row[field] = int(row[field])
        row["mae_cm"] = float(row["mae_cm"]) if row["mae_cm"] else np.nan
    return scores, eval_rows, protocol


def export_s9(root):
    """Draw the behavior radars and held-out hidden position profiles."""
    calc = Path(root) / "figures/calc"
    readiness = s9_readiness(calc)
    if not readiness["ready"]:
        raise FileNotFoundError(
            f"Missing S9 inputs: {', '.join(readiness['missing'])}. Run python rat_analysis/run_plot_calc.py cycle-metrics --methods all and eval-decoding --methods all first."
        )
    output = Path(root) / "figures/supp"
    _, eval_rows, protocol = load_cycle_plot_tables(calc)
    grouped, methods = load_decoding_groups(calc)
    output.mkdir(parents=True, exist_ok=True)
    style()
    figure = plt.figure(figsize=(10, 8.4), layout="constrained")
    radar, profile = figure.subfigures(2, 1, height_ratios=[0.37, 0.63])
    source = draw_decoding_radar(radar, grouped, methods)
    draw_position_error_profile(profile, eval_rows)
    save_figure(figure, output, S9_STEM)
    write_radar_source(calc, source)
    maximum_difference = protocol["max_abs_difference_from_main_cm"]
    update_supp_report(
        output,
        "s9_cycle_metrics",
        f"""# S9 · Behavior decoding and position error

[PNG]({S9_STEM}.png) · [PDF]({S9_STEM}.pdf) · [Radar source](../calc/rat_supp_S9_radar_source.csv) · [R² and MedAE seed metrics](../calc/rat_eval_decoding_seed_metrics.csv) · [Position error and coverage](../calc/rat_eval_position_mae_bins.csv)

Top row a–c shows hidden-space direction balanced accuracy (BA), position R², and position MedAE. Overall position MAE comparison appears in main figure panel h. All three radar plots use fixed cosine 36-NN hidden-space predictions on shared test time points. The four axes correspond to Achilles, Buddy, Cicero, and Gatsby; markers and radial error bars show means and sample SDs across three seeds. BA uses a 0–1 scale; R² uses raw values including negative scores; MedAE uses an inverted cm scale where outward means lower error. Polygon area is not a composite score.

Bottom panels show held-out hidden-space position error. Fixed cosine 36-NN is fitted on shared training time points; position and direction bins summarize MAE (cm) over shared test points only. Shaded bands show sample SD across three seeds. Gray bars count complete held-out return cycles observed per bin; errors include incomplete boundary cycles. Maximum absolute difference between full-segment MAE and the main figure source table is {maximum_difference:.6g} cm.

Compute source tables: `pixi run --frozen --no-install -e gpu python rat_analysis/run_plot_calc.py cycle-metrics --methods all`.
Reproduce figure: `pixi run --frozen --no-install -e gpu python rat_analysis/run_plot_supp.py --figure S9`.""",
    )


S6_STEM = "rat_supp_S6"


def paired_ratios(folder, output, manifest):
    rows = read_rows(folder, "early_late_metrics.csv")
    intervals = read_rows(folder, "uncertainty.csv")
    layout = json.loads((folder / "config.json").read_text(encoding="utf-8"))["layout"]
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.105, right=0.985, bottom=0.30, top=0.83, wspace=0.18)
    source = []
    specs = (
        ("raw", "mean_activity", "Population activity"),
        ("latent", "rms_radius", "Latent RMS radius"),
        (layout, "rms_radius", f"{layout.upper() if layout == 'lmds' else layout.capitalize()} RMS radius"),
    )
    minimum, maximum = 1.0, 1.0
    for column, (representation, metric, title) in enumerate(specs):
        axis = axes[column]
        for index, rat in enumerate(RATS):
            info = manifest["animals"][rat]
            selection = "matched_halves" if info["analysis_start"] == 0 else "matched_comparison"
            chosen = [r for r in rows if r["rat"] == rat and r["selection"] == selection and r["representation"] == representation and r["metric"] == metric]
            if not chosen:
                raise ValueError(f"Missing matched ratio: {rat}/{representation}")
            values = np.asarray([float(r["late_over_reference"]) for r in chosen])
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite ratio")
            mean = float(values.mean())
            y = len(RATS) - 1 - index
            color = COLORS[index]
            minimum, maximum = min(minimum, values.min()), max(maximum, values.max())
            if representation == "raw":
                interval = [
                    r
                    for r in intervals
                    if r["rat"] == rat
                    and r["selection"] == selection
                    and r["representation"] == "raw"
                    and r["metric"] == f"mean_activity_late_over_{info['reference_period']}"
                ]
                if len(interval) != 1 or not interval[0]["ci_low"] or not interval[0]["ci_high"]:
                    raise ValueError(f"Missing activity interval: {rat}")
                lower, upper = float(interval[0]["ci_low"]), float(interval[0]["ci_high"])
                axis.hlines(y, lower, upper, color=color, lw=1.2)
                axis.plot([lower, upper], [y, y], "|", color=color, ms=5)
                axis.scatter(mean, y, s=22, color=color, zorder=3)
                minimum, maximum = min(minimum, lower), max(maximum, upper)
            else:
                for repeat, (offset, value) in enumerate(zip(np.linspace(-0.1, 0.1, len(values)), values)):
                    marker = ("o", "s", "^")[repeat % 3]
                    axis.scatter(value, y + offset, s=16, marker=marker, color=color, alpha=0.8, zorder=3)
                axis.plot([mean, mean], [y - 0.17, y + 0.17], color="black", lw=1.2, zorder=4)
            for row in chosen:
                source.append({**row, "display_mean_ratio": mean})
            axis.text(1.0, y, f"{mean:.3f}", transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=6)
        axis.axvline(1.0, color=".55", lw=0.8, ls="--", zorder=0)
        axis.set_title(title, pad=9)
        axis.set_yticks(range(4), [rat.capitalize() for rat in reversed(RATS)])
        axis.set_ylim(-0.55, 3.55)
        axis.set_xlabel("Later / reference")
        axis.text(-0.10, 1.12, "abc"[column], transform=axis.transAxes, fontsize=9, fontweight="bold")
    axes[0].set_xlim(minimum - 0.06, maximum + 0.14)
    all_second_half = all(v["analysis_start"] == v["raw_samples"] // 2 for v in manifest["animals"].values())
    figure.suptitle("Behavior-matched second half: 75–100% / 50–75%" if all_second_half else "Behavior-matched interval comparison", fontsize=8, y=0.98)
    figure.text(0.105, 0.055, "Activity: 95% within-recording block interval. Radius: individual seeds (123, 456, 789); black tick = seed mean.", fontsize=6)
    save_figure(figure, output, "rat_matched_activity_radius", facecolor="white")
    write_csv(folder / "rat_matched_activity_radius_source.csv", source)


def plot_cycle_radial(folder):
    """Plot existing per-cycle aggregates; one point is one complete return."""
    folder = Path(folder)
    output = folder.parent / "supp"
    output.mkdir(parents=True, exist_ok=True)
    data = read_rows(folder, "rat_cycle_radial_activity.csv")
    metrics = read_rows(folder, "rat_cycle_radial_metrics.csv")
    metadata = json.loads((folder / "rat_cycle_radial_metadata.json").read_text(encoding="utf-8"))
    rats = [rat for rat in RATS if rat in metadata["rats"]]
    if not rats:
        raise ValueError("No cycle radial animals available")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
        }
    )
    figure, axes = plt.subplots(2, len(rats), figsize=(7.2, 5.3), squeeze=False, sharex="col")
    figure.subplots_adjust(left=0.095, right=0.90, bottom=0.19, top=0.87, hspace=0.65, wspace=0.46)
    plotted = []
    representative = {}
    for column, rat in enumerate(rats):
        meta = metadata["rats"][rat]
        seed = 123 if 123 in meta["seeds"] else meta["seeds"][0]
        representative[rat] = seed
        selected = sorted([r for r in data if r["rat"] == rat and int(r["seed"]) == seed], key=lambda r: int(r["cycle_id"]))
        if len(selected) != meta["included_cycles"]:
            raise ValueError(f"{rat}: cycle plot input count mismatch")
        plotted.extend(selected)
        activity = np.asarray([float(r["mean_activity"]) for r in selected])
        time = np.asarray([float(r["recording_fraction"]) for r in selected])
        if not np.isfinite(activity).all() or len(set(int(r["cycle_id"]) for r in selected)) != len(selected):
            raise ValueError(f"{rat}: invalid activity or duplicate cycles")
        for row_index, representation in enumerate(("latent", "lmds")):
            axis = axes[row_index, column]
            distance = np.asarray([float(r[representation + "_radial_distance"]) for r in selected])
            matches = [r for r in metrics if r["rat"] == rat and int(r["seed"]) == seed and r["representation"] == representation and r["mode"] == "raw"]
            if not matches or not np.isfinite(distance).all() or (distance < 0).any():
                raise ValueError(f"{rat}: missing radial metrics")
            result = matches[0]
            axis.scatter(activity, distance, c=time, cmap=TIME_CMAP, norm=Normalize(0, 1), s=15, edgecolors=".25", linewidths=0.3, alpha=0.85, zorder=3)
            if result.get("linear_slope") and result.get("linear_intercept"):
                x_line = np.array([activity.min(), activity.max()])
                axis.plot(x_line, float(result["linear_intercept"]) + float(result["linear_slope"]) * x_line, color="black", lw=1.0, zorder=2)
            rho = f"{float(result['spearman_rho']):.2f}" if result.get("spearman_rho") else "NA"
            axis.set_title(f"{rat.capitalize()} (n={len(selected)})\nρ = {rho}", fontsize=7, pad=6)
            if row_index == 1:
                axis.set_xlabel("Mean cycle activity", fontsize=6)
            if column == 0:
                axis.set_ylabel("Latent distance" if row_index == 0 else "local mds distance", fontsize=7)
            axis.text(-0.14, 1.12, "abcdefgh"[row_index * len(rats) + column], transform=axis.transAxes, fontsize=9, fontweight="bold")
    figure.suptitle("Mean activity and radial distance per complete return", fontsize=8, y=0.98)
    color_axis = figure.add_axes([0.935, 0.32, 0.015, 0.40])
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=TIME_CMAP), cax=color_axis, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.set_label("Recording time", fontsize=6)
    figure.text(
        0.095,
        0.045,
        "Each point = one complete return; color = cycle midpoint. Black line = descriptive linear fit.\nDistances average valid within-cycle latent states about fixed full-recording centers; representative seed 123.",
        fontsize=6,
    )
    save_figure(figure, output, "rat_supp_S5", facecolor="white")
    write_csv(folder / "rat_cycle_radial_activity_source.csv", plotted)
    notes = """# Complete-cycle activity and radial distance

Two rows × four columns correspond to Achilles, Buddy, Cicero, and Gatsby; top row shows high-dimensional latent radial distance and bottom row shows 2D LMDS radial distance. Each point represents one complete return cycle: the x-axis is mean neural activity across all raw bins and neurons within the cycle, and the y-axis is the mean Euclidean distance from valid delay-window latent states fully contained in the cycle to their respective fixed full-recording mean center. A cycle is excluded only when it contains no complete delay window. Color indicates cycle midpoint position in the full recording. Black lines show OLS linear fits over cycle points and title rho shows Spearman rank correlation (distinct statistics).

Points show preselected seed 123; other seeds are computed and saved in rat_cycle_radial_metrics.csv. Absolute distance scales differ across animals and representations; the x-axis is mean spike count per neuron per raw bin. Centers are full-recording coordinate means rather than fitted circle centers, and mean radial distance is not a local RMS radius. Valid window counts per cycle are recorded in the source and audit CSVs. No behavioral matching is applied; activity and radial distance may co-vary with behavior or recording time. Adjacent cycles may be autocorrelated; lines and correlations are descriptive and do not establish causality or independent-sample significance.

Raw and linearly detrended correlations, conditional block-resampled intervals over adjacent complete cycles, other preselected seeds, and full cycle ranges are saved in the calculation outputs. Resampling holds cycle detection, representations, and centers fixed, excluding model-training and center-estimation uncertainty. Cycles are temporal observation units, four animals are biological units, and seeds are technical repeats.

Figure panel mapping: a–d latent, e–h LMDS; each column is an animal. All included cycles are shown without aesthetic subsampling. PDF text is editable; PNG is a 600-dpi preview. The [figure source CSV](../calc/rat_cycle_radial_activity_source.csv) preserves the actual plotted cycle rows. Source and PDF text audits plus visual inspection are required before submission.
"""
    update_supp_report(output, "cycle_radial_activity", notes)
    print(f"Complete-cycle figure: {output / 'rat_supp_S5.pdf'}")
    return output


def plot_evidence(folder):
    folder = Path(folder)
    if not (folder / "rat_cycle_radial_activity.csv").exists():
        raise FileNotFoundError("Run python rat_analysis/run_plot_calc.py cycle-radial first")
    plot_cycle_radial(folder)
    output = folder.parent / "supp"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest.get("animals", {})) == set(RATS):
        paired_ratios(folder, output, manifest)
    return output


def draw_by_animal(axes, rows, field, label, *, reference=None):
    """Draw individual observations and means with shared animal scales."""
    for ax, rat in zip(axes, RATS):
        for index, method in enumerate(METHODS):
            vals = np.array([float(r[field]) for r in rows if r["rat"] == rat and r["method"] == method])
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                ax.text(index, 0.05, "NA", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5)
                continue
            offsets = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(index + offsets, vals, s=9, color=SUPP_METHOD_COLORS[method], alpha=0.75, zorder=3)
            ax.plot([index - 0.15, index + 0.15], [vals.mean(), vals.mean()], color="black", lw=0.8)
        if reference is not None:
            ax.axhline(reference, lw=0.6, color=".5", ls=":")
        ax.set_title(rat.capitalize(), fontsize=7)
        ax.set_xticks(range(len(METHODS)), [DISPLAY[m] for m in METHODS], rotation=55, ha="right", rotation_mode="anchor", fontsize=5)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel(label)


def draw_full_representation_metrics(figure, trust, direction_scores):
    """Draw the full-recording section on the same four animal columns."""
    figure.suptitle("Full-recording 2D geometry", fontsize=10, fontweight="bold")
    specs = (
        (direction_scores, "direction_auc", "Direction AUC", 0.5),
        (trust, "trustworthiness", "Trustworthiness", None),
    )
    grid = figure.add_gridspec(len(specs), len(RATS))
    for i, (rows, field, label, reference) in enumerate(specs):
        axes = grid[i, :].subgridspec(1, len(RATS)).subplots(sharey=True).ravel()
        draw_by_animal(axes, rows, field, label, reference=reference)
        for ax in axes:
            if i < len(specs) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            if i:
                ax.set_title("")
            if field == "direction_auc":
                ax.set_ylim(0, 1.05)
        if field == "direction_auc":
            for ax, rat in zip(axes, RATS):
                for index, method in enumerate(METHODS):
                    values = [row[field] for row in rows if (row["rat"], row["method"]) == (rat, method)]
                    if values:
                        mean, sd = cycle_score_spread(values)
                        ax.errorbar(index, mean, yerr=sd, color=SUPP_METHOD_COLORS[method], fmt="none", lw=0.8, capsize=2)


def plot_s6(root):
    root = Path(root)
    calc = root / "figures/calc"
    output = root / "figures/supp"
    output.mkdir(parents=True, exist_ok=True)
    with (calc / "rat_neighborhood_trustworthiness.csv").open(newline="", encoding="utf-8") as stream:
        trust = list(csv.DictReader(stream))
    if not trust:
        raise ValueError("Empty full-recording Trustworthiness table")
    direction_scores, _, _ = load_cycle_plot_tables(calc)
    folder = calc / "representation_metrics/2D"
    style()
    figure = plt.figure(figsize=(10, 8), layout="constrained")
    full, held_out = figure.subfigures(2, 1)
    draw_full_representation_metrics(full, trust, direction_scores)
    draw_eval_overview(held_out, folder, summarize(folder))
    save_figure(figure, output, S6_STEM)
    update_s6_notes(output)


def update_s6_notes(output):
    update_supp_report(
        output,
        "supplementary_metrics",
        f"""# S6 · 2D representation

[PNG]({S6_STEM}.png) · [PDF]({S6_STEM}.pdf) · [Held-out evaluation summary](../calc/representation_metrics/2D/summary.csv)

**Full-recording 2D geometry.** Direction AUC compares position-matched same-direction and opposite-direction centroid distances using reference windows in complete return cycles, with ties scored 0.5 and equal bin weighting. Trustworthiness references raw single-bin neural activity using sampling seed 123, up to 3,000 shared points, and k=30. Cicero T-PHATE is marked NA. Full-recording position RSA appears in main figure panel j.

[Position RSA](../calc/rat_position_rsa.csv) · [Direction AUC](../calc/rat_cycle_structure_seed_metrics.csv) · [Cross-seed alignment](../calc/rat_seed_linear_consistency.csv) · [Continuity](../calc/rat_neighborhood_continuity_metrics.csv) · [Trustworthiness](../calc/rat_neighborhood_trustworthiness.csv)

**Held-out 2D evaluation.** Cross-seed consistency fits alignment on the training segment and scores R² on the test segment. Time-lagged RSA computes Pearson correlation on same-direction pairs, with the zero-lag point matching held-out position RSA. Error bars and shaded bands show sample SD across three seeds. Remaining held-out metrics are summarized in the table above.""",
    )


# =============================================================================
# CLI & Batch Renderer
# =============================================================================


FORMAL_FIGURES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
ALL_FIGURES = (*FORMAL_FIGURES, "activity", "evidence")


def render_s1(args):
    records, _ = collect(
        args.results_root,
        args.rats,
        args.seeds,
        args.layout,
        allow_partial=args.allow_partial,
        geotrinity_root=args.geotrinity_root,
        modes=("full",),
    )
    output = args.results_root / "figures/supp"
    output.mkdir(parents=True, exist_ok=True)
    full_embedding_grid(records, args.rats, args.seeds, output, layout=args.layout)
    update_embedding_notes(output, args.rats, args.seeds, layout=args.layout)
    print(f"S1 figure: {output}", flush=True)


def render_s4(args):
    records, _ = collect(
        args.results_root,
        args.rats,
        args.seeds,
        args.layout,
        allow_partial=args.allow_partial,
        geotrinity_root=args.geotrinity_root,
        modes=("eval",),
    )
    output = args.results_root / "figures/supp"
    output.mkdir(parents=True, exist_ok=True)
    test_embedding_grid(records, args.rats, args.seeds, output, layout=args.layout)
    update_test_embedding_notes(output, args.rats, args.seeds)
    print(f"S4 figure: {output}", flush=True)


def render_selected_figure(args):
    fig = args.figure
    if fig == "S1":
        return render_s1(args)
    if fig == "S2":
        return export_methods(args.results_root)
    if fig == "S3":
        return export_s3(args.results_root)
    if fig == "S4":
        return render_s4(args)
    if fig == "S5":
        return plot_cycle_radial(args.results_root / "figures/calc")
    if fig == "evidence":
        return plot_evidence(args.results_root / "figures/calc")
    if fig == "S6":
        return plot_s6(args.results_root)
    if fig == "S7":
        return plot_s7(args.results_root)
    if fig == "S8":
        return export_s8(args.results_root)
    if fig == "S9":
        return export_s9(args.results_root)
    if fig == "activity":
        return render_activity(args.results_root, args.rats)
    raise ValueError(f"Unsupported supplementary figure: {fig}")


def render_ready_figures(args):
    readiness = figure_readiness(
        SimpleNamespace(
            results_root=args.results_root,
            output_dir=None,
            rats=args.rats,
            methods=list(METHODS),
            seeds=args.seeds,
            layout=args.layout,
        )
    )
    output = args.results_root / "figures/supp"
    output.mkdir(parents=True, exist_ok=True)
    summary = {"results_root": str(args.results_root), "layout": args.layout, "rendered": [], "skipped": [], "failed": []}

    # Activity panels per animal
    ready_activity_rats = [rat for rat in args.rats if readiness.get(f"activity/{rat}", {}).get("ready")]
    if ready_activity_rats:
        try:
            render_activity(args.results_root, ready_activity_rats)
        except Exception as error:
            summary["failed"].append({"figure": "activity", "error": f"{type(error).__name__}: {error}"})
        else:
            summary["rendered"].append("activity")
    else:
        summary["skipped"].append({"figure": "activity", "reason": "No ready activity calculation outputs"})

    for figure in FORMAL_FIGURES:
        info = readiness.get(figure, {"ready": False, "missing": []})
        if not info["ready"]:
            summary["skipped"].append({"figure": figure, "missing": info["missing"]})
            continue
        before = set(plt.get_fignums())
        try:
            job = SimpleNamespace(**{**vars(args), "figure": figure})
            render_selected_figure(job)
        except Exception as error:
            summary["failed"].append({"figure": figure, "error": f"{type(error).__name__}: {error}"})
        else:
            summary["rendered"].append(figure)
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)

    summary["status"] = "partial" if summary["skipped"] or summary["failed"] else "complete"
    destination = output / "batch_report.json"
    write_json(destination, summary)
    print(
        f'Supplementary figures: rendered={len(summary["rendered"])}, '
        f'skipped={len(summary["skipped"])}, failed={len(summary["failed"])}; {destination}'
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure",
        choices=ALL_FIGURES,
        default=None,
        help="Selected figure; omitted: render every ready supplementary figure.",
    )
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/rat")
    parser.add_argument("--geotrinity-root", type=Path, default=None)
    parser.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--layout", choices=("lmds",), default="lmds")
    parser.add_argument("--allow-partial", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(set(args.rats)) != len(args.rats) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Animals and seeds must be unique.")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be nonnegative 32-bit integers.")
    if args.figure is None:
        render_ready_figures(args)
        return
    render_selected_figure(args)


if __name__ == "__main__":
    main()
