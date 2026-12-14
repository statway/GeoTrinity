"""Render the Rat main figure (compares GeoTrinity against baselines).

Usage:
    python rat_analysis/run_plot_main.py [args...]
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
import json
from math import isfinite
import os
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")

from matplotlib.axes import Axes
from matplotlib.colors import Normalize, is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, PathPatch
from matplotlib.path import Path as DrawingPath
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
import numpy as np

from run_plot_calc import (
    EVAL_METHODS,
    METHODS,
    RATS,
    ROOT,
    SEEDS,
    artifact_name,
    figure_directory,
    figure_readiness,
    file_sha256,
    load_run,
    read_activity_trends,
    run_folder,
    write_csv,
)
from geotrinity.report.plotting import apply_publication_style, save_publication_figure
# =============================================================================
# Shared Plot Style Helpers
# =============================================================================


METHOD_COLORS = {
    "cebra": "#4477aa",
    "tphate": "#999933",
    "marble": "#228833",
    "bcne": "#aa3377",
    "geotrinity": "#bb7711",
}


COLORS = ("#4477AA", "#228833", "#AA3377", "#BB7711")
RIGHT_POSITION_CMAP = "cool_r"
LEFT_POSITION_CMAP = "viridis_r"
POSITION_LIMITS_M = (0.0, 1.6)
POSITION_STYLES = ((1, "o", RIGHT_POSITION_CMAP), (0, "^", LEFT_POSITION_CMAP))
TIME_CMAP = "plasma"


def style():
    apply_publication_style(
        font_size=7,
        overrides={
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
        },
    )


def save_figure(fig, folder, name, *, tight=True, facecolor=None):
    save_publication_figure(
        fig,
        folder / name,
        dpi=600,
        formats=("pdf", "png"),
        bbox_inches="tight" if tight else None,
        facecolor=facecolor,
        transparent=None,
        align_rotated_xticks=False,
        close=True,
    )


def save(fig, folder, name, *, layout="lmds"):
    """Save a supplementary figure with optional non-LMDS layout suffix."""
    save_figure(fig, folder, name if layout == "lmds" else f"{name}_{layout}")


GROUP = ("rat", "method", "space", "readout", "target", "alignment", "fraction")
METRICS = dict(
    rsa=("pearson", "spearman", "zero_shift_advantage"),
    cycle_consistency=("geometry_spearman",),
    seed_consistency=("test_r2",),
    decoding=("mae", "medae", "r2"),
    calibration=("mae", "medae", "r2"),
)


def summarize(folder):
    rows = []
    for family, names in METRICS.items():
        path = folder / f"{family}.csv"
        if not path.exists():
            continue
        groups = defaultdict(lambda: defaultdict(list))
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                group = tuple(row.get(k, "") for k in GROUP)
                for metric in names:
                    if row.get(metric, "") not in ("", None):
                        groups[group, metric][int(row["seed"])].append(float(row[metric]))
        for (group, metric), seeds in groups.items():
            values = np.array([np.mean(v) for v in seeds.values()])
            rows.append(
                dict(
                    zip(GROUP, group),
                    family=family,
                    metric=metric,
                    mean=float(values.mean()),
                    sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                    n_seeds=len(values),
                    within_seed_values=sum(map(len, seeds.values())),
                )
            )
    write_csv(folder / "summary.csv", rows)
    return rows


READOUTS = (("knn", "kNN", "o"), ("ridge", "Ridge", "s"))
METHOD_NAMES = ("CEBRA", "MARBLE", "BCNE", "GeoTrinity")


def plot_score(ax, rows, family, metric):
    for k, method in enumerate(EVAL_METHODS):
        matches = [
            row
            for row in rows
            if row["method"] == method and row["metric"] == metric and (family != "seed_consistency" or row["alignment"] == "similarity")
        ]
        if family == "decoding":
            for offset, (key, _, marker) in zip((-0.15, 0.15), READOUTS):
                for row in matches:
                    if row["readout"] == key:
                        ax.errorbar(k + offset, row["mean"], yerr=row["sd"], fmt=marker, color=METHOD_COLORS[method], capsize=2, ms=3.5)
        elif matches:
            if len(matches) != 1:
                raise ValueError(f"Ambiguous score: {family}/{method}/{metric}")
            row = matches[0]
            ax.errorbar(k, row["mean"], yerr=row["sd"], fmt="o", color=METHOD_COLORS[method], capsize=2, ms=3.5)
    ax.set_xlim(-0.5, len(EVAL_METHODS) - 0.5)
    ax.set_xticks([])
    ax.axhline(0, color=".85", lw=0.5, zorder=0)


def plot_calibration(ax, rows, readout):
    for method in EVAL_METHODS:
        values = sorted(
            [r for r in rows if r["method"] == method and r["readout"] == readout and r["metric"] == "mae"],
            key=lambda r: float(r["fraction"]),
        )
        sds = [r["sd"] for r in values]
        yerr = None if all(v is None for v in sds) else [0.0 if v is None else v for v in sds]
        ax.errorbar(
            [100 * float(r["fraction"]) for r in values],
            [r["mean"] for r in values],
            yerr=yerr,
            marker="o",
            ms=2.5,
            lw=1,
            capsize=2,
            color=METHOD_COLORS[method],
        )
    ax.set_xlabel("Target training cycles (%)")


def plot_roll_shift(ax, rows):
    for method in EVAL_METHODS:
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row["method"] == method and row["pearson"]:
                groups[float(row["shift_seconds"])][row["seed"]].append(float(row["pearson"]))
        lags = sorted(groups)
        values = [[np.mean(v) for v in groups[lag].values()] for lag in lags]
        means = np.array([np.mean(v) for v in values])
        errors = np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in values])
        ax.plot(lags, means, color=METHOD_COLORS[method], lw=1)
        ax.fill_between(lags, means - errors, means + errors, color=METHOD_COLORS[method], alpha=0.12)
    ax.set_xlabel("Behavior shift (s)")
    ax.axvline(0, lw=0.5, color=".65")


def draw_eval_overview(fig, folder, rows):
    shift = ("roll_shift", "", "", "Shifted position RSA")
    specs = {
        "2D": [
            ("seed_consistency", "", "test_r2", "Seed similarity R²"),
            shift,
        ],
        "hidden": [
            ("decoding", "velocity", "r2", "Velocity R²"),
            ("cycle_consistency", "", "geometry_spearman", "Cycle geometry (Spearman)"),
            shift,
            ("calibration", "knn", "mae", "Calibration kNN\nPosition MAE (cm)"),
            ("calibration", "ridge", "mae", "Calibration Ridge\nPosition MAE (cm)"),
        ],
    }[folder.name]
    specs = [spec for spec in specs if (folder / f"{spec[0]}.csv").is_file()]
    if not specs:
        raise ValueError(f"No metrics to plot in {folder}")
    shifts = []
    if (folder / "roll_shift.csv").is_file():
        with (folder / "roll_shift.csv").open(encoding="utf-8") as stream:
            shifts = list(csv.DictReader(stream))

    fig.suptitle("Held-out evaluation", fontsize=10, fontweight="bold")
    grid = fig.add_gridspec(len(specs) + 1, len(RATS), height_ratios=[0.24] + [1] * len(specs))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles = [Line2D([], [], color=METHOD_COLORS[method], lw=1.5, label=name) for method, name in zip(EVAL_METHODS, METHOD_NAMES)]
    if any(family == "decoding" for family, *_ in specs):
        handles.extend(Line2D([], [], color=".25", marker=marker, linestyle="none", ms=4, label=label) for _, label, marker in READOUTS)
    legend.legend(handles=handles, loc="center", ncol=len(handles), frameon=False)

    for i, (family, variant, metric, label) in enumerate(specs):
        first = None
        for j, rat in enumerate(RATS):
            ax = fig.add_subplot(grid[i + 1, j], sharey=first)
            subset = [row for row in rows if row["family"] == family and row["rat"] == rat]
            if family == "roll_shift":
                plot_roll_shift(ax, [row for row in shifts if row["rat"] == rat])
            elif family == "calibration":
                plot_calibration(ax, subset, variant)
            else:
                if family == "decoding":
                    subset = [row for row in subset if row["target"] == variant]
                plot_score(ax, subset, family, metric)
            if j == 0:
                first = ax
                ax.set_ylabel(label)
            else:
                ax.tick_params(labelleft=False)
            if i == 0:
                ax.set_title(rat.capitalize(), fontsize=8)


# =============================================================================
# Main Figure Assembly
# =============================================================================


DATA_FILE = ROOT / "data/rat/achilles.jl"
CANVAS_WIDTH = 1916.0
CANVAS_HEIGHT = 821.0
RIGHT_CMAP = RIGHT_POSITION_CMAP
LEFT_CMAP = LEFT_POSITION_CMAP
SAMPLE_RATE_HZ = 25.0
DURATION_S = 40.0
EXPORT_DPI = 300

# Preserve the previous composite's physical sizes and panel alignment.
TOP_SOURCE_WIDTH_PT = 1437.0
TOP_SOURCE_HEIGHT_PT = 615.75
BOTTOM_SOURCE_WIDTH_PT = 627.84
BOTTOM_SOURCE_HEIGHT_PT = 281.52
VERTICAL_GAP_PT = 10.0
TOP_BOX_LEFT = 35.0
TOP_BOX_RIGHT = 1400.0
BOTTOM_AXES_LEFT = 91.0368
BOTTOM_AXES_RIGHT = 586.40256
# The original vector schematic used a 12-inch-wide figure.
SCHEMATIC_REFERENCE_WIDTH_PT = 12.0 * 72.0


def load_spikes(path: Path = DATA_FILE) -> np.ndarray:
    """Load and validate the time-bin-by-neuron spike-count matrix."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The memmapped array.*")
        data = joblib.load(path)

    if not isinstance(data, dict) or "spikes" not in data:
        raise ValueError(f"{path} does not contain a 'spikes' array")

    spikes = np.asarray(data["spikes"])
    if spikes.ndim != 2:
        raise ValueError(f"Expected a 2-D spikes array, got shape {spikes.shape}")
    if not np.all(np.isfinite(spikes)) or np.any(spikes < 0):
        raise ValueError("Spike counts must be finite and non-negative")
    return spikes


def layout_geometry(width: float = TOP_SOURCE_WIDTH_PT / 72, vertical_gap: float = VERTICAL_GAP_PT) -> dict[str, float]:
    """Return the common-canvas geometry in physical points."""
    canvas_width = width * 72.0
    bottom_scale = canvas_width / BOTTOM_SOURCE_WIDTH_PT
    aligned_left = BOTTOM_AXES_LEFT * bottom_scale
    aligned_right = BOTTOM_AXES_RIGHT * bottom_scale
    top_scale = (aligned_right - aligned_left) / (TOP_BOX_RIGHT - TOP_BOX_LEFT)

    top_width = TOP_SOURCE_WIDTH_PT * top_scale
    top_height = TOP_SOURCE_HEIGHT_PT * top_scale
    bottom_height = BOTTOM_SOURCE_HEIGHT_PT * bottom_scale
    top_x = aligned_left - TOP_BOX_LEFT * top_scale
    canvas_height = top_height + vertical_gap + bottom_height

    return {
        "canvas_width": canvas_width,
        "canvas_height": canvas_height,
        "top_x": top_x,
        "top_width": top_width,
        "top_height": top_height,
        "top_scale": top_scale,
        "bottom_height": bottom_height,
        "bottom_scale": bottom_scale,
    }


def draw_curve(
    axis,
    start,
    segments,
    *,
    color="black",
    facecolor="none",
    linewidth=0.65,
    closed=False,
    zorder=4,
    name=None,
):
    """Draw cubic Bezier segments, each specified by two controls and an end."""
    vertices = [start]
    codes = [DrawingPath.MOVETO]
    for x1, y1, x2, y2, x3, y3 in segments:
        vertices.extend(((x1, y1), (x2, y2), (x3, y3)))
        codes.extend((DrawingPath.CURVE4,) * 3)
    if closed:
        vertices.append(start)
        codes.append(DrawingPath.CLOSEPOLY)
    patch = PathPatch(
        DrawingPath(vertices, codes),
        facecolor=facecolor,
        edgecolor=color,
        linewidth=linewidth,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
        gid=name,
    )
    axis.add_patch(patch)
    return patch


def draw_track(axis, *, foreground=False, color="black", back_color="#666666", linewidth=1.3):
    """Draw the rear edges before the rat and the front frame afterward."""
    if foreground:
        axis.plot(
            (48, 1784, 1784, 48, 48),
            (334, 334, 591, 591, 334),
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=8,
            gid="track-front-frame",
        )
        for index, (xs, ys) in enumerate(
            (
                ((48, 131), (334, 266)),
                ((1784, 1866), (334, 266)),
                ((1784, 1866), (591, 520)),
            )
        ):
            axis.plot(
                xs,
                ys,
                color=color,
                linewidth=linewidth,
                solid_capstyle="round",
                zorder=8,
                gid=f"track-front-connector-{index}",
            )
        return

    axis.plot(
        (131, 1866, 1866),
        (266, 266, 520),
        color=color,
        linewidth=linewidth,
        zorder=1,
        solid_capstyle="round",
        solid_joinstyle="round",
        gid="track-rear-top-right",
    )
    axis.plot(
        (131, 131, 1866),
        (266, 520, 520),
        color=back_color,
        linewidth=linewidth,
        zorder=1,
        solid_capstyle="round",
        solid_joinstyle="round",
        gid="track-rear-left-floor",
    )
    axis.plot(
        (48, 131),
        (591, 520),
        color=back_color,
        linewidth=linewidth,
        zorder=1,
        solid_capstyle="round",
        gid="track-left-floor-connector",
    )


def draw_rat(axis, *, facecolor="#969696", color="black", linewidth=0.65):
    """Draw a right-facing rat, layering distant limbs behind its silhouette."""
    filled = {"color": color, "facecolor": facecolor, "linewidth": linewidth}
    detail = {"color": color, "linewidth": linewidth * 0.7, "zorder": 5}

    draw_curve(
        axis,
        (532, 426),
        [
            (529, 417, 528, 404, 536, 403),
            (547, 400, 554, 414, 550, 428),
            (544, 432, 537, 430, 532, 426),
        ],
        closed=True,
        zorder=2,
        name="rat-far-ear",
        **filled,
    )
    draw_curve(
        axis,
        (346, 504),
        [
            (352, 520, 378, 525, 394, 527),
            (405, 529, 415, 530, 419, 533),
            (422, 537, 411, 537, 404, 535),
            (390, 534, 377, 535, 363, 533),
            (350, 531, 340, 520, 334, 513),
            (335, 508, 340, 506, 346, 504),
        ],
        closed=True,
        zorder=3,
        name="rat-far-hind-paw",
        **filled,
    )
    draw_curve(
        axis,
        (514, 492),
        [
            (525, 505, 533, 518, 550, 522),
            (563, 524, 570, 525, 572, 529),
            (571, 533, 561, 530, 548, 528),
            (530, 524, 518, 511, 506, 500),
            (507, 496, 511, 494, 514, 492),
        ],
        closed=True,
        zorder=3,
        name="rat-far-front-paw",
        **filled,
    )
    draw_curve(
        axis,
        (397, 530),
        [(405, 531, 412, 533, 415, 535)],
        color=color,
        linewidth=linewidth * 0.7,
        zorder=3,
        name="rat-far-hind-toes",
    )
    draw_curve(
        axis,
        (552, 525),
        [(558, 526, 563, 528, 566, 530)],
        color=color,
        linewidth=linewidth * 0.7,
        zorder=3,
        name="rat-far-front-toes",
    )

    draw_curve(
        axis,
        (469, 416),
        [
            (435, 400, 413, 392, 386, 400),
            (347, 405, 327, 425, 310, 460),
            (301, 476, 300, 488, 291, 494),
            (271, 512, 248, 524, 215, 529),
            (180, 535, 146, 537, 121, 556),
            (160, 545, 197, 544, 228, 541),
            (259, 538, 284, 526, 299, 510),
            (305, 507, 308, 510, 313, 513),
            (320, 518, 326, 518, 332, 514),
            (326, 523, 328, 529, 339, 532),
            (350, 538, 362, 540, 376, 540),
            (391, 541, 395, 537, 389, 534),
            (376, 529, 368, 530, 357, 526),
            (347, 522, 349, 518, 357, 517),
            (385, 507, 414, 507, 449, 513),
            (456, 526, 472, 539, 491, 541),
            (509, 545, 519, 547, 526, 543),
            (531, 539, 519, 535, 509, 534),
            (499, 529, 494, 521, 491, 509),
            (510, 500, 527, 493, 541, 487),
            (561, 481, 587, 488, 600, 479),
            (609, 477, 614, 472, 613, 466),
            (608, 460, 603, 459, 596, 451),
            (585, 438, 572, 426, 550, 422),
            (529, 415, 506, 423, 489, 419),
            (482, 418, 476, 417, 469, 416),
        ],
        closed=True,
        name="rat-silhouette",
        **filled,
    )

    draw_curve(
        axis,
        (523, 442),
        [
            (511, 438, 506, 421, 513, 413),
            (520, 401, 535, 409, 538, 425),
        ],
        facecolor=facecolor,
        name="rat-near-ear",
        **detail,
    )
    draw_curve(
        axis,
        (524, 434),
        [
            (518, 429, 516, 418, 520, 416),
            (525, 411, 531, 418, 532, 426),
        ],
        name="rat-ear-inner",
        **detail,
    )
    draw_curve(axis, (363, 495), [(352, 499, 344, 505, 339, 512)], name="rat-hind-leg-fold", **detail)
    draw_curve(axis, (449, 499), [(450, 511, 459, 519, 469, 526)], name="rat-front-leg-fold", **detail)
    for name, start, segment in (
        ("rat-hind-toe-1", (368, 532), (374, 533, 380, 535, 383, 538)),
        ("rat-hind-toe-2", (360, 534), (366, 535, 372, 537, 375, 540)),
        ("rat-front-toe-1", (505, 537), (511, 538, 516, 540, 519, 543)),
        ("rat-front-toe-2", (499, 538), (503, 539, 508, 541, 511, 544)),
    ):
        draw_curve(axis, start, [segment], name=name, **detail)

    axis.add_patch(Ellipse((567, 447), 12.0, 10.0, facecolor=color, edgecolor="none", zorder=6, gid="rat-eye"))
    axis.add_patch(Circle((565.5, 445.5), 1.3, facecolor="white", edgecolor="none", zorder=7, gid="rat-eye-highlight"))
    axis.add_patch(Ellipse((611, 467), 7.0, 6.0, angle=-20, facecolor=color, edgecolor="none", zorder=6, gid="rat-nose"))
    for index, (start, end) in enumerate(
        (
            ((607, 464), (620, 451)),
            ((609, 466), (625, 457)),
            ((609, 469), (625, 466)),
            ((590, 475), (563, 488)),
            ((591, 478), (569, 497)),
            ((596, 479), (580, 496)),
        )
    ):
        axis.plot(
            (start[0], end[0]),
            (start[1], end[1]),
            color=color,
            linewidth=linewidth * 0.55,
            solid_capstyle="round",
            zorder=6,
            gid=f"rat-whisker-{index}",
        )


def add_gradient_bar(ax: plt.Axes, cmap: str, x0: float, x1: float, y0: float, height: float) -> None:
    """Draw one smooth horizontal colour strip in behavior-canvas coordinates."""
    gradient = np.linspace(0.0, 1.0, 1024, dtype=float)[None, :]
    ax.imshow(
        gradient,
        cmap=cmap,
        interpolation="bicubic",
        aspect="auto",
        extent=(x0, x1, y0 + height, y0),
        zorder=2,
    )


def draw_behavior_panel(
    fig: plt.Figure,
    geometry: dict[str, float],
    *,
    line_width: float = 1.3,
    rat_color: str = "#969696",
    line_color: str = "black",
    back_color: str = "#666666",
    title_size: float = 48.0,
    label_size: float = 39.0,
) -> None:
    """Draw vectors and direction strips directly on the composite canvas."""
    canvas_width = geometry["canvas_width"]
    canvas_height = geometry["canvas_height"]
    top_scale = geometry["top_scale"]
    drawing_scale = geometry["top_width"] / SCHEMATIC_REFERENCE_WIDTH_PT
    ax = fig.add_axes(
        (
            geometry["top_x"] / canvas_width,
            1.0 - geometry["top_height"] / canvas_height,
            geometry["top_width"] / canvas_width,
            geometry["top_height"] / canvas_height,
        )
    )
    ax.set_xlim(0.0, CANVAS_WIDTH)
    ax.set_ylim(CANVAS_HEIGHT, 0.0)
    ax.set_axis_off()
    draw_track(ax, color=line_color, back_color=back_color, linewidth=line_width * drawing_scale)
    draw_rat(ax, facecolor=rat_color, color=line_color, linewidth=line_width * 0.5 * drawing_scale)
    draw_track(ax, foreground=True, color=line_color, linewidth=line_width * drawing_scale)

    for text, x, y, size, align, name in (
        ("Behavior", CANVAS_WIDTH / 2, 155, title_size, "center", "behavior-title"),
        ("0", 40, 654, label_size, "left", "track-start-label"),
        ("1.6 m", CANVAS_WIDTH - 48, 654, label_size, "right", "track-end-label"),
    ):
        ax.text(x, y, text, color=line_color, fontsize=size * top_scale, ha=align, va="center", zorder=9, gid=name)

    bar_x0 = 48
    bar_x1 = CANVAS_WIDTH - 130
    bar_height = 40
    upper_y = 716
    lower_y = 770
    add_gradient_bar(ax, RIGHT_CMAP, bar_x0, bar_x1, upper_y, bar_height)
    add_gradient_bar(ax, LEFT_CMAP, bar_x0, bar_x1, lower_y, bar_height)
    ax.set_aspect("equal")

    arrow_x0 = bar_x1 + 18
    arrow_x1 = CANVAS_WIDTH - 35
    arrow_style = {
        "arrowstyle": "-|>",
        "color": "#111111",
        "linewidth": 2.8 * top_scale,
        "mutation_scale": 22 * top_scale,
        "shrinkA": 0,
        "shrinkB": 0,
        "joinstyle": "miter",
    }
    for start_x, end_x, y in (
        (arrow_x0, arrow_x1, upper_y + bar_height / 2),
        (arrow_x1, arrow_x0, lower_y + bar_height / 2),
    ):
        ax.annotate("", xy=(end_x, y), xytext=(start_x, y), arrowprops=arrow_style, zorder=3)


def draw_neural_panel(fig: plt.Figure, spikes: np.ndarray, geometry: dict[str, float]) -> None:
    """Draw the first 40 seconds of the spike raster on the shared canvas."""
    sample_count = int(round(DURATION_S * SAMPLE_RATE_HZ))
    if spikes.shape[0] < sample_count:
        raise ValueError(f"Need {sample_count} samples for {DURATION_S:g} s, but only {spikes.shape[0]} are available")

    window = spikes[:sample_count]
    neuron_count = window.shape[1]
    time_s = np.arange(sample_count, dtype=float) / SAMPLE_RATE_HZ
    events = [time_s[window[:, neuron] > 0] for neuron in range(neuron_count)]

    canvas_height = geometry["canvas_height"]
    bottom_height = geometry["bottom_height"]
    bottom_scale = geometry["bottom_scale"]

    left = 0.145
    right = 0.934
    bottom = 0.28
    top = 0.85
    ax = fig.add_axes((left, bottom * bottom_height / canvas_height, right - left, (top - bottom) * bottom_height / canvas_height))

    ax.eventplot(
        events,
        orientation="horizontal",
        lineoffsets=np.arange(neuron_count),
        linelengths=0.72,
        linewidths=1.0 * bottom_scale,
        colors="#111111",
        alpha=0.72,
    )

    text_size = 15 * bottom_scale
    ax.set_title("Neural data", fontsize=text_size, pad=12 * bottom_scale)
    ax.set_xlabel("Time (s)", fontsize=text_size, labelpad=10 * bottom_scale)
    ax.set_ylabel("Neurons", fontsize=text_size, labelpad=9 * bottom_scale)
    ax.set_xlim(0, DURATION_S)
    ax.set_ylim(0, neuron_count)
    ax.set_xticks(np.arange(0, DURATION_S + 0.1, 10))
    ax.set_yticks([tick for tick in (0, 50, 100) if tick < neuron_count])
    ax.tick_params(axis="both", which="major", labelsize=text_size, width=2.4 * bottom_scale, length=6 * bottom_scale)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(2.4 * bottom_scale)
    ax.spines["bottom"].set_linewidth(2.4 * bottom_scale)


def build_behavior_figure(
    spikes: np.ndarray,
    *,
    width: float = TOP_SOURCE_WIDTH_PT / 72,
    dpi: int = EXPORT_DPI,
    vertical_gap: float = VERTICAL_GAP_PT,
    line_width: float = 1.3,
    rat_color: str = "#969696",
    line_color: str = "black",
    back_color: str = "#666666",
    title_size: float = 48.0,
    label_size: float = 39.0,
) -> plt.Figure:
    """Build only the complete two-panel figure; no intermediate exports."""
    geometry = layout_geometry(width, vertical_gap)
    fig = plt.figure(figsize=(geometry["canvas_width"] / 72, geometry["canvas_height"] / 72), dpi=dpi, facecolor="white", frameon=True)
    try:
        draw_behavior_panel(
            fig,
            geometry,
            line_width=line_width,
            rat_color=rat_color,
            line_color=line_color,
            back_color=back_color,
            title_size=title_size,
            label_size=label_size,
        )
        draw_neural_panel(fig, spikes, geometry)
    except Exception:
        plt.close(fig)
        raise
    return fig


def build_behavior_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=DATA_FILE, help="Achilles joblib file containing the spikes matrix.")
    parser.add_argument("--output-stem", type=Path, required=True, help="Figure path without an extension; matching files are replaced.")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png"), default=("pdf", "png"))
    parser.add_argument("--dpi", type=int, default=EXPORT_DPI, help="PNG and embedded-gradient resolution (default: 300).")
    parser.add_argument("--width", type=float, default=TOP_SOURCE_WIDTH_PT / 72, help="Complete figure width in inches; all panels scale together.")
    parser.add_argument("--vertical-gap", type=float, default=VERTICAL_GAP_PT, help="Vertical gap in source points.")
    parser.add_argument("--line-width", type=float, default=1.3, help="Track line width at the schematic's 12-inch reference size.")
    parser.add_argument("--title-size", type=float, default=48.0, help="Behavior title size before panel scaling.")
    parser.add_argument("--label-size", type=float, default=39.0, help="Track label size before panel scaling.")
    parser.add_argument("--rat-color", default="#969696")
    parser.add_argument("--line-color", default="black")
    parser.add_argument("--back-color", default="#666666")
    return parser


def render_behavior(argv=None) -> None:
    parser = build_behavior_parser()
    args = parser.parse_args(argv)
    for name in ("dpi", "width", "vertical_gap", "line_width", "title_size", "label_size"):
        value = getattr(args, name)
        if not isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("rat_color", "line_color", "back_color"):
        if not is_color_like(getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be a Matplotlib color")
    if not args.data_file.is_file():
        raise FileNotFoundError(f"Missing input file: {args.data_file}")

    spikes = load_spikes(args.data_file)
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig = build_behavior_figure(
            spikes,
            width=args.width,
            dpi=args.dpi,
            vertical_gap=args.vertical_gap,
            line_width=args.line_width,
            rat_color=args.rat_color,
            line_color=args.line_color,
            back_color=args.back_color,
            title_size=args.title_size,
            label_size=args.label_size,
        )
        try:
            args.output_stem.parent.mkdir(parents=True, exist_ok=True)
            for extension in dict.fromkeys(args.formats):
                output = args.output_stem.with_suffix(f".{extension}")
                fig.savefig(
                    output,
                    format=extension,
                    dpi=args.dpi,
                    facecolor="white",
                    edgecolor="none",
                    transparent=False,
                    bbox_inches=None,
                    metadata={"Creator": "rat_analysis/run_plot_main.py"},
                )
                print(f"Created {output.resolve()}")
        finally:
            plt.close(fig)


def render_behavior_pdf(path):
    """Render the first PDF page; trim only white margins, preserving its aspect."""
    renderer = shutil.which("pdftocairo")
    if renderer is None:
        raise RuntimeError("pdftocairo is required to render --rat-behavior")
    with tempfile.TemporaryDirectory(prefix="rat-behavior-") as temporary:
        prefix = Path(temporary) / "behavior"
        subprocess.run([renderer, "-png", "-singlefile", "-r", "150", str(path), str(prefix)], check=True, capture_output=True)
        pixels = plt.imread(prefix.with_suffix(".png"))
    rgb = pixels[..., :3]
    rows, columns = np.where(np.any(rgb < 0.98, axis=2))
    if not len(rows):
        raise ValueError(f"Blank behavior PDF: {path}")
    margin = 10
    return pixels[max(0, rows.min() - margin) : rows.max() + margin + 1, max(0, columns.min() - margin) : columns.max() + margin + 1]


NAMES = {"cebra": "CEBRA (behavior)", "tphate": "T-PHATE", "marble": "MARBLE", "bcne": "BCNE", "geotrinity": "GeoTrinity"}


def read_diffusion_diagnostics(folder, layout, full_table):
    diffusion_path = folder / f"diffusion_train_{layout}.csv"
    if not diffusion_path.is_file():
        diffusion_path = folder / layout / f"diffusion_train_{layout}.csv"
    diffusion = np.genfromtxt(diffusion_path, delimiter=",", names=True, ndmin=1)
    if not {"index", "y0", "y1"} <= set(diffusion.dtype.names or ()):
        raise ValueError(f"Diffusion CSV requires index, y0, y1: {diffusion_path}")
    indices = diffusion["index"]
    if not all(np.isfinite(diffusion[name]).all() for name in ("index", "y0", "y1")) or not np.array_equal(
        np.sort(indices), np.arange(len(full_table))
    ):
        raise ValueError("Diffusion row indices must cover every full-window embedding row exactly once")
    return diffusion, full_table[indices.astype(np.int64)], diffusion_path


def read_cycle_radial(calc_folder, identity, seed):
    """Read the fitted cycle values prepared by calc; preserve the main panel."""
    folder = Path(calc_folder)
    path = folder / f"main_cycle_radial_seed_{seed}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if any(metadata["identity"][key] != identity[key] for key in ("data_sha256", "raw_samples", "neurons")):
        raise ValueError("Prepared cycle data and main comparison recordings differ")
    if file_sha256(path) != metadata["arrays_sha256"]:
        raise ValueError("Prepared main cycle arrays changed; rerun calc.")
    for source, digest in metadata["source_sha256"].items():
        if file_sha256(folder / source) != digest:
            raise ValueError("Cycle source tables changed; rerun calc.")
    with np.load(path, allow_pickle=False) as data:
        return dict(metadata["statistics"], **dict(data))


def read_hidden_position_cycles(folder, identity, layout):
    source = folder / artifact_name("rat_position_decoding_cycles_source.csv", layout)
    metadata_path = folder / artifact_name("rat_position_decoding_cycles_metadata.json", layout)
    details = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        details["rat"] != "achilles"
        or details["seed"] != 123
        or details["decoder_metric"] != "cosine"
        or details["decoder_k"] != 36
        or details.get("data_identity") != {key: identity[key] for key in ("data_sha256", "raw_samples", "split_index", "neurons")}
    ):
        raise ValueError("Hidden position decoding source or settings differ from the main comparison")
    with source.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    curves = {}
    for method in ("cebra", "marble", "bcne", "geotrinity"):
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            raise ValueError(f"Missing hidden position decoding curve: {method}")
        time = np.array([float(row["time_seconds"]) for row in selected])
        truth = np.array([float(row["position_true_m"]) for row in selected])
        decoded = np.array([float(row["position_decoded_m"]) if row["prediction_available"] == "True" else np.nan for row in selected])
        if not np.isfinite(time).all() or not np.isfinite(truth).all() or (np.diff(time) <= 0).any():
            raise ValueError("Invalid hidden position decoding time/truth")
        if curves:
            first = next(iter(curves.values()))
            if not np.array_equal(time, first["time"]) or not np.allclose(truth, first["truth"]) or not np.array_equal(
                np.isfinite(decoded), np.isfinite(first["decoded"])
            ):
                raise ValueError("Hidden position decoding curves use different target samples")
        curves[method] = dict(time=time, truth=truth, decoded=decoded)
    return curves, dict(
        source=str(source),
        metadata=str(metadata_path),
        rat="achilles",
        seed=123,
        decoder_k=36,
        decoder_metric="cosine",
        representation="hidden features",
        quantitative_panel_representation="hidden features",
    )


def panel_label(ax, letter, *, x=-0.15, y=1.06, va="bottom"):
    transform = ax.transAxes
    if letter in {"a", "e", "f", "g", "h", "k"}:
        x = 0.012
        transform = blended_transform_factory(ax.figure.transFigure, ax.transAxes)
    ax.text(x, y, letter, transform=transform, fontsize=8, fontweight="bold", ha="left", va=va)


def unavailable(ax, title):
    ax.set_title(title)
    ax.text(0.5, 0.5, "Result unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def read_main_position_rsa(path, rats, methods, seeds):
    """Average the two directional RSA scores within each seed."""
    groups = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rat, method, seed = row["rat"], row["method"], int(row["seed"])
            if rat not in rats or method not in methods or seed not in seeds:
                continue
            direction, score = int(row["direction"]), float(row["rsa"])
            group = groups.setdefault((rat, method, seed), {})
            if direction not in (0, 1) or direction in group or not -1 <= score <= 1:
                raise ValueError(f"Invalid or duplicate position RSA: {rat}/{method}/{seed}")
            group[direction] = score
    expected = {(rat, method, seed) for rat in rats for method in methods for seed in seeds if (rat, method) != ("cicero", "tphate")}
    if not expected <= groups.keys() or any(len(group) != 2 for group in groups.values()):
        raise ValueError("Incomplete two-direction position RSA scores")
    return [dict(rat=rat, method=method, seed=seed, rsa=float(np.mean(list(group.values())))) for (rat, method, seed), group in groups.items()]


def build_figure(
    root,
    rats,
    methods,
    seeds,
    layout,
    representative_rat,
    representative_seed,
    allow_partial=False,
    *,
    geotrinity_root=None,
    rat_behavior=None,
    activity_trends=None,
    data_root=ROOT / "data",
):
    summary = Path(root) / "figures/calc"
    metadata = json.loads((summary / artifact_name("comparison.json", layout)).read_text(encoding="utf-8"))
    for key, requested in (("rats", rats), ("methods", methods), ("seeds", seeds)):
        if metadata[key] != list(requested):
            raise ValueError(f"Comparison {key} differ; rerun `python rat_analysis/run_plot_calc.py comparison` with the same selection")
    if metadata["missing_runs"] and not allow_partial:
        raise ValueError("Comparison is partial; complete the runs or use --allow-partial")
    missing = []
    scores = []
    eval_decoding_path = summary / "rat_eval_decoding_seed_metrics.csv"
    try:
        with eval_decoding_path.open(newline="", encoding="utf-8") as stream:
            scores = [row for row in csv.DictReader(stream) if row["representation"] == "hidden"]
        expected = {(rat, method, seed) for rat in rats for method in metadata["evaluable_methods"] for seed in seeds}
        actual = [
            (row["rat"], row["method"], int(row["seed"]))
            for row in scores
            if row["rat"] in rats and row["method"] in metadata["evaluable_methods"] and int(row["seed"]) in seeds
        ]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("Incomplete or duplicate hidden decoding results")
        if any(not np.isfinite(float(row["position_mae_cm"])) or float(row["position_mae_cm"]) < 0 for row in scores):
            raise ValueError("Invalid hidden-space position MAE")
    except FileNotFoundError:
        missing.append(f"Hidden decoding source: {eval_decoding_path}")
    if representative_rat not in rats or representative_seed not in seeds:
        raise ValueError("Representative animal and seed must be in the requested comparison")
    full = {}
    for method in methods:
        try:
            run = load_run(root, representative_rat, method, "full", representative_seed, layout, geotrinity_root=geotrinity_root)
        except FileNotFoundError:
            missing.append(f"{method} full embedding")
            continue
        identity = metadata["animal_data"].get(representative_rat)
        if identity is None or any(run["manifest"][key] != identity[key] for key in ("data_sha256", "raw_samples", "neurons")):
            raise ValueError("Full embedding and evaluated data differ")
        full[method] = run["full"]
    rsa_rows = []
    rsa_path = summary / "rat_position_rsa.csv"
    try:
        rsa_rows = read_main_position_rsa(rsa_path, rats, methods, seeds)
    except FileNotFoundError:
        missing.append(f"Position RSA source: {rsa_path}")
    rat_behavior = Path(rat_behavior) if rat_behavior is not None else None
    activity_trends = (
        Path(activity_trends) if activity_trends is not None else Path(root) / "figures/calc/activity/achilles/activity_trends.csv"
    )
    activity, smooth_column = None, None
    if rat_behavior is not None and not rat_behavior.is_file():
        missing.append(f"Behavior PDF: {rat_behavior}")
    if not activity_trends.is_file():
        missing.append(f"Achilles activity trends: {activity_trends}")
    else:
        activity, smooth_column = read_activity_trends(activity_trends)
        identity = metadata["animal_data"].get("achilles")
        if identity is not None and len(activity) != identity["raw_samples"]:
            raise ValueError("Activity trends and Achilles comparison recording lengths differ")
    diagnostics = None
    if "geotrinity" in full:
        diagnostic_folder = run_folder(root, representative_rat, "geotrinity", "full", representative_seed, geotrinity_root=geotrinity_root)
        try:
            diagnostics = read_diffusion_diagnostics(diagnostic_folder, layout, full["geotrinity"])
        except FileNotFoundError as error:
            missing.append(f"Training diagnostics: {error.filename}")
    else:
        missing.append("GeoTrinity full training diagnostics")
    radial = None
    identity = metadata["animal_data"].get("achilles")
    if identity is None:
        missing.append("Achilles cycle radial recording identity")
    else:
        try:
            radial = read_cycle_radial(Path(root) / "figures/calc", identity, representative_seed)
        except FileNotFoundError as error:
            missing.append(f"Achilles cycle radial input: {error.filename}")
    hidden_curves, hidden_notes = None, None
    if identity is not None:
        try:
            hidden_curves, hidden_notes = read_hidden_position_cycles(Path(root) / "figures/calc", identity, layout)
        except FileNotFoundError as error:
            missing.append(f"Hidden position decoding input: {error.filename}")
    else:
        missing.append("Achilles hidden position decoding recording identity")
    eval_methods = [m for m in ("cebra", "marble", "bcne", "geotrinity") if m in methods]
    geometry_path = summary / "rat_cross_animal_geometry_summary.csv"
    geometry_rows = None
    try:
        with geometry_path.open(newline="", encoding="utf-8") as stream:
            geometry_rows = [r for r in csv.DictReader(stream) if r["scaling"] == "standardized"]
        for method in eval_methods:
            for i, source in enumerate(rats):
                for target in rats[i + 1 :]:
                    found = [r for r in geometry_rows if (r["method"], r["source"], r["target"]) == (method, source, target)]
                    if len(found) != 1 or int(found[0]["n_seeds"]) != len(seeds) or not np.isfinite(float(found[0]["rho_mean"])):
                        raise ValueError(f"Incomplete geometry result: {method}/{source}/{target}")
    except FileNotFoundError:
        missing.append(f"Hidden geometry source: {geometry_path}")
    data_file = Path(data_root) / "rat/achilles.jl"
    if rat_behavior is None and not data_file.is_file():
        missing.append(f"Behavior spikes: {data_file}")
    if missing and not allow_partial:
        raise FileNotFoundError("Missing main-figure inputs: " + ", ".join(missing))
    style()
    fig = plt.figure(figsize=(9.1, 14.8), layout="constrained")
    grid = fig.add_gridspec(5, 6, height_ratios=(2.4, 3.9, 1.85, 1.45, 1.95))
    top = fig.add_subplot(grid[0, :])
    top.axis("off")
    behavior_axis = top.inset_axes([-0.025, 0.02, 0.46, 0.94])
    behavior_axis.axis("off")
    panel_label(behavior_axis, "a")
    if (rat_behavior is None and data_file.is_file()) or (rat_behavior is not None and rat_behavior.is_file()):
        behavior_image = behavior_axis.inset_axes(
            [0.04, 0, 1, 1],
            transform=behavior_axis.transAxes + ScaledTranslation(3.9 / 25.4, 0, fig.dpi_scale_trans),
        )
        if rat_behavior is None:
            with tempfile.TemporaryDirectory(prefix="rat-behavior-source-") as temporary:
                stem = Path(temporary) / "behavior"
                render_behavior(["--data-file", str(data_file), "--output-stem", str(stem), "--formats", "pdf", "--vertical-gap", "70"])
                pixels = render_behavior_pdf(stem.with_suffix(".pdf"))
        else:
            pixels = render_behavior_pdf(rat_behavior)
        behavior_image.imshow(pixels, aspect="equal")
        behavior_image.set_anchor("NW")
        behavior_image.axis("off")
    else:
        unavailable(behavior_axis, "Behavior schematic")
    activity_axis = top.inset_axes([0.53, 0.62, 0.46, 0.32])
    panel_label(activity_axis, "b", x=-0.04 / 0.46, y=(0.02 + 0.94 * 1.06 - 0.62) / 0.32)
    activity_axis.set_title("Achilles population activity", fontsize=7, pad=13)
    activity_fit_statistics = None
    if activity is not None:
        times = activity["timepoint"] / 1000
        activity_axis.plot(times, activity["mean_activity"], color="#a6a6a6", lw=0.35, alpha=0.6, rasterized=True, label="Recorded activity")
        activity_axis.plot(
            times, activity[smooth_column], color="#2575a8", lw=0.8, label=f"SG trend ({smooth_column.removeprefix('sg_')}-bin window)"
        )
        if "linear_trend" not in activity.dtype.names:
            raise ValueError("Missing saved linear trend; run `python rat_analysis/run_plot_calc.py activity` first")
        fitted = activity["linear_trend"]
        activity_summary = json.loads(activity_trends.with_name("summary.json").read_text(encoding="utf-8"))
        if activity_summary["activity_trends_sha256"] != file_sha256(activity_trends):
            raise ValueError("Activity calculation changed; rerun calc.")
        activity_fit_statistics = activity_summary["linear_fit"]
        beta = f"{activity_fit_statistics['slope_per_1000_time_bins']:.5f}".replace("-", "−")
        r_squared = activity_fit_statistics["r_squared"]
        r_label = f"{r_squared:.3f}" if r_squared is not None else "N/A"
        activity_axis.plot(times, fitted, color="#d55e00", lw=1, label="Linear fit")
        activity_axis.set_xlim(times[0], times[-1])
        handles, labels = activity_axis.get_legend_handles_labels()
        labels[:2] = ["Raw", "SG"]
        legend_order = [0, 2, 1] if len(handles) == 3 else list(range(len(handles)))
        activity_axis.legend(
            [handles[i] for i in legend_order],
            [labels[i] for i in legend_order],
            fontsize=6,
            frameon=False,
            loc="upper right",
            bbox_to_anchor=(1, 1.14),
            ncol=2,
            handlelength=1,
            columnspacing=0.8,
            borderaxespad=0,
        )
        if len(handles) == 3:
            activity_axis.text(0.976, 0.82, f"(β = {beta}, R² = {r_label})", transform=activity_axis.transAxes, ha="right", va="top", fontsize=5)
    else:
        unavailable(activity_axis, "Achilles population activity")
    activity_axis.set_xlabel("Time (per 10³ bins)", fontsize=6)
    activity_axis.set_ylabel("Mean spike count\n(per neuron)", fontsize=6)
    diffusion_axis = top.inset_axes(
        [0.80, 0.08, 0.19, 0.32],
        transform=top.transAxes + ScaledTranslation(5.539 / 25.4, 0, fig.dpi_scale_trans),
    )
    radial_axis = top.inset_axes([0.53, 0.08, 0.20, 0.32])
    radial_axis.set_gid("achilles_activity_radial")
    panel_label(diffusion_axis, "d", x=-0.04 / 0.19)
    panel_label(radial_axis, "c", x=-0.04 / 0.20)
    diffusion_axis.set_title("Diffusion layout", fontsize=7)
    radial_axis.set_title("Activity and local mds distance", fontsize=6)
    if diagnostics is not None:
        diffusion, labels, _ = diagnostics
        for direction, marker, cmap in POSITION_STYLES:
            mask = labels["direction"] == direction
            diffusion_axis.scatter(
                diffusion["y0"][mask],
                diffusion["y1"][mask],
                c=labels["position"][mask],
                cmap=cmap,
                norm=Normalize(*POSITION_LIMITS_M),
                marker=marker,
                s=1,
                linewidths=0,
                alpha=0.8,
                rasterized=True,
            )
        diffusion_axis.set_aspect("equal", adjustable="box", anchor="W")
    else:
        unavailable(diffusion_axis, "Diffusion layout")
    if radial is not None:
        radial_axis.scatter(radial["activity"], radial["radial"], c=radial["time"], cmap=TIME_CMAP, norm=Normalize(0, 1), s=8, edgecolors=".25", linewidths=0.25, alpha=0.85)
        fit_x = np.array([radial["activity"].min(), radial["activity"].max()])
        radial_axis.plot(fit_x, radial["intercept"] + radial["slope"] * fit_x, color="black", lw=0.7)
        radial_axis.text(0.04, 0.95, f"ρ = {radial['rho']:.2f}", transform=radial_axis.transAxes, fontsize=6, va="top")
        radial_axis.tick_params(labelsize=6)
    else:
        unavailable(radial_axis, "Activity and local mds distance")
    diffusion_axis.set_xticks([])
    diffusion_axis.set_yticks([])
    for spine in diffusion_axis.spines.values():
        spine.set_visible(False)
    radial_axis.set(xlabel="Mean activity", ylabel="local mds distance")
    radial_axis.xaxis.label.set_size(6)
    radial_axis.yaxis.label.set_size(6)
    embedding_block = grid[1, :].subgridspec(1, 2, width_ratios=(0.001, 0.999), wspace=0)
    embedding_grid = embedding_block[0, 1].subgridspec(
        3, len(methods) + 2, height_ratios=(0.16, 1, 1), width_ratios=[1] * len(methods) + [0.05, 0.05], wspace=0.12, hspace=0
    )
    embedding_axes = []
    norm = Normalize(*POSITION_LIMITS_M)
    recording_length = metadata["animal_data"][representative_rat]["raw_samples"]
    time_norm = Normalize(0, (recording_length - 1) / 1000)
    for column, method in enumerate(methods):
        heading = fig.add_subplot(embedding_grid[0, column])
        heading.set_axis_off()
        heading.set_gid(f"{method}_embedding_heading")
        ax = fig.add_subplot(embedding_grid[1, column])
        heading.text(
            0.5,
            1.06,
            NAMES[method],
            transform=blended_transform_factory(ax.transAxes, (embedding_axes[0] if embedding_axes else ax).transAxes),
            ha="center",
            va="bottom",
            fontsize=7,
        )
        embedding_axes.append(ax)
        time_ax = fig.add_subplot(embedding_grid[2, column])
        ax.set_gid(f"{method}_position")
        time_ax.set_gid(f"{method}_time")
        if column == 0:
            panel_label(ax, "e")
            panel_label(time_ax, "f")
            ax.set_ylabel("Position", fontsize=6)
            time_ax.set_ylabel("Time", fontsize=6)
        if method not in full:
            unavailable(ax, NAMES[method])
            unavailable(time_ax, NAMES[method])
            continue
        table = full[method]
        table = table[np.random.default_rng(0).permutation(len(table))]
        for direction, marker, cmap in POSITION_STYLES:
            mask = table["direction"] == direction
            ax.scatter(
                table["embedding_1"][mask],
                table["embedding_2"][mask],
                c=table["position"][mask],
                norm=norm,
                cmap=cmap,
                marker=marker,
                s=1,
                linewidths=0,
                alpha=0.8,
                rasterized=True,
            )
        time_ax.scatter(
            table["embedding_1"], table["embedding_2"], c=table["time_index"] / 1000, norm=time_norm, cmap=TIME_CMAP, s=1, linewidths=0, alpha=0.8, rasterized=True
        )
        coordinates = np.column_stack([table["embedding_1"], table["embedding_2"]])
        lower, upper = coordinates.min(0), coordinates.max(0)
        padding = np.maximum((upper - lower) * 0.04, 1e-9)
        for view in (ax, time_ax):
            view.set_xticks([])
            view.set_yticks([])
            view.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
            view.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
            view.set_aspect("equal", adjustable="box")
            for spine in view.spines.values():
                spine.set_visible(False)
    embedding_colorbars = []
    for column, cmap, title in ((len(methods), RIGHT_POSITION_CMAP, "R"), (len(methods) + 1, LEFT_POSITION_CMAP, "L")):
        cax = fig.add_subplot(embedding_grid[1, column])
        embedding_colorbars.append(cax)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cax.set_title(title, fontsize=6)
        if title == "R":
            bar.set_ticks([])
        else:
            bar.set_label("Position (m)", fontsize=6)
            bar.set_ticks(np.linspace(norm.vmin, norm.vmax, 5))
    time_cax = fig.add_subplot(embedding_grid[2, len(methods) + 1])
    embedding_colorbars.append(time_cax)
    time_bar = fig.colorbar(plt.cm.ScalarMappable(norm=time_norm, cmap=TIME_CMAP), cax=time_cax)
    time_bar.set_label("Time (10³ bins)", fontsize=6)
    time_bar.set_ticks(np.linspace(time_norm.vmin, time_norm.vmax, 5))
    hidden_grid = grid[2, :].subgridspec(2, 5, height_ratios=(0.12, 1), width_ratios=(1, 1, 1, 1, 0.6), hspace=0, wspace=0.15)
    hidden_heading = fig.add_subplot(hidden_grid[0, :])
    hidden_heading.axis("off")
    panel_label(hidden_heading, "g", y=0.5, va="center")
    hidden_axes = []
    for column, method in enumerate(eval_methods):
        axis = fig.add_subplot(hidden_grid[1, column], sharex=hidden_axes[0] if hidden_axes else None, sharey=hidden_axes[0] if hidden_axes else None)
        hidden_axes.append(axis)
        axis.set_gid(f"{method}_hidden_position_decoding")
        axis.set_title(NAMES[method], fontsize=7)
        if hidden_curves is None:
            unavailable(axis, "Hidden position decoding")
        else:
            curve = hidden_curves[method]
            axis.plot(curve["time"], curve["truth"], color="#619b68", lw=0.8, label="Ground truth")
            axis.plot(curve["time"], curve["decoded"], color="#71529c", lw=0.6, label="Decoded position")
            axis.set_xlim(curve["time"][0], curve["time"][-1])
        axis.set_ylim(0, 1.6)
        axis.set_yticks(np.arange(0, 1.61, 0.4))
        axis.tick_params(labelsize=5)
        axis.set_xlabel("Time (s)", fontsize=6)
        if column == 0:
            axis.set_ylabel("Position (m)", fontsize=6)
        else:
            axis.tick_params(labelleft=False)
    if not hidden_axes:
        axis = fig.add_subplot(hidden_grid[1, 0])
        hidden_axes.append(axis)
        axis.set_gid("unavailable_hidden_position_decoding")
        unavailable(axis, "Hidden position decoding")
    hidden_legend_axis = fig.add_subplot(hidden_grid[1, 4])
    hidden_legend_axis.set_gid("g_legend")
    hidden_legend_axis.axis("off")
    if hidden_curves is not None and eval_methods:
        handles, labels = hidden_axes[0].get_legend_handles_labels()
        for x, handle, label in zip((0, 1), handles, labels):
            hidden_legend_axis.plot([x, x], [0.02, 0.22], transform=hidden_legend_axis.transAxes, color=handle.get_color(), lw=1.5, clip_on=False)
            hidden_legend_axis.text(x, 0.26, label, rotation=90, transform=hidden_legend_axis.transAxes, fontsize=5.5, ha="center", va="bottom")
    summary_axes = []
    for ax, letter, values_by_run, algorithms, metric, label, title in (
        (fig.add_subplot(grid[3, :2]), "h", scores, metadata["evaluable_methods"], "position_mae_cm", "Test position MAE (cm)", "Position decoding"),
        (fig.add_subplot(grid[3, 2:4]), "i", scores, metadata["evaluable_methods"], "direction_balanced_accuracy", "Balanced accuracy", "Direction decoding"),
        (fig.add_subplot(grid[3, 4:]), "j", rsa_rows, methods, "rsa", "Spearman ρ", "2D position RSA"),
    ):
        summary_axes.append(ax)
        panel_label(ax, letter)
        if not values_by_run or not algorithms:
            unavailable(ax, title)
            continue
        spacing = 0.72 / len(algorithms)
        labeled = set()
        for method_index, method in enumerate(algorithms):
            color = METHOD_COLORS[method]
            for rat_index, rat in enumerate(rats):
                values = np.array(
                    [float(row[metric]) for row in values_by_run if row["rat"] == rat and row["method"] == method and int(row["seed"]) in seeds]
                )
                x = rat_index + (method_index - (len(algorithms) - 1) / 2) * spacing
                if not len(values):
                    ax.text(x, 0.025, "NA", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5, rotation=90)
                    continue
                jitter = np.linspace(-0.025, 0.025, len(values)) if len(values) > 1 else np.zeros(1)
                ax.scatter(x + jitter, values, s=6, color=color, alpha=0.5, linewidths=0, zorder=2)
                deviation = values.std(ddof=1) if len(values) > 1 else None
                label_text = "_nolegend_"
                if method not in labeled:
                    label_text = NAMES[method].replace(" (behavior)", "")
                    labeled.add(method)
                ax.errorbar(x, values.mean(), yerr=deviation, fmt="o", ms=3, lw=0.8, capsize=2, color=color, zorder=3, label=label_text)
        ax.set_xticks(range(len(rats)), [rat.capitalize() for rat in rats])
        ax.set_xlim(-0.55, len(rats) - 0.45)
        ax.set_ylabel(label)
        ax.legend(fontsize=5, ncol=2, frameon=False, loc="upper left", handlelength=1, columnspacing=0.6, handletextpad=0.4)
        if letter == "i":
            ax.axhline(0.5, color=".5", lw=0.6, ls=":", zorder=1)
            ax.set_ylim(0.3, 1.2)
            ax.set_yticks(np.linspace(0.3, 1, 8))
        else:
            ax.margins(y=0.22)
        if letter == "h":
            ax.set_ylim(bottom=0)
        elif letter == "j":
            ax.set_ylim(top=1.3)
            first_tick = int(np.ceil(ax.get_ylim()[0] * 5))
            ax.set_yticks(np.arange(first_tick, 6) / 5)
        ax.set_title(title, fontsize=7)
    geometry_anchor = fig.add_subplot(grid[4, :])
    geometry_anchor.axis("off")
    title_gap_pt = 1.8 / 25.4 * 72
    for view in fig.findobj(match=lambda obj: isinstance(obj, Axes)):
        if view.get_title():
            view.set_title(view.get_title(), fontsize=8, y=1, pad=title_gap_pt, va="bottom")
        if view.xaxis.label.get_text():
            view.xaxis.label.set_fontsize(7)
        if view.yaxis.label.get_text():
            view.yaxis.label.set_fontsize(7)
        view.tick_params(axis="both", labelsize=6)
    for heading in fig.axes:
        if str(heading.get_gid()).endswith("_embedding_heading"):
            heading.texts[0].set_fontsize(8)
    fig.canvas.draw()
    if rat_behavior is None and data_file.is_file():
        with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]}):
            source = build_behavior_figure(load_spikes(data_file), vertical_gap=70)
        display_width_in = behavior_image.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        source_scale = display_width_in / (pixels.shape[1] / 150)
        schematic, neural = source.axes
        for text in schematic.texts:
            if text.get_gid() == "behavior-title":
                text.set_fontsize(8 / source_scale)
                text.set_va("bottom")
                track_top = schematic.transData.transform((0, 266))[1]
                title_bottom = track_top + 1.8 / 25.4 * source.dpi / source_scale
                text.set_y(schematic.transData.inverted().transform((0, title_bottom))[1])
            elif text.get_gid() in {"track-start-label", "track-end-label"}:
                text.set_fontsize(6 / source_scale)
        neural.set_title("Neural data", fontsize=8 / source_scale, y=1, pad=title_gap_pt / source_scale, va="bottom")
        neural.xaxis.label.set_fontsize(7 / source_scale)
        neural.yaxis.label.set_fontsize(7 / source_scale)
        neural.tick_params(axis="both", labelsize=6 / source_scale)
        with tempfile.TemporaryDirectory(prefix="rat-behavior-main-") as temporary:
            source_path = Path(temporary) / "behavior.pdf"
            source.savefig(source_path, format="pdf", bbox_inches=None)
            source_pixels = render_behavior_pdf(source_path)
            behavior_image.images[0].set_data(source_pixels)
            height, width = source_pixels.shape[:2]
            behavior_image.images[0].set_extent((-0.5, width - 0.5, height - 0.5, -0.5))
            behavior_image.set_xlim(-0.5, width - 0.5)
            behavior_image.set_ylim(height - 0.5, -0.5)
        plt.close(source)
    region = geometry_anchor.get_position()
    figure_width, figure_height = fig.get_size_inches() * 25.4
    for view in summary_axes:
        bounds = view.get_position()
        center_x = (bounds.x0 + bounds.x1) / 2
        center_y = (bounds.y0 + bounds.y1) / 2
        width = 60.0 / figure_width
        height = 45.0 / figure_height
        view.set_position([center_x - width / 2, center_y - height / 2, width, height])
    first_bounds = embedding_axes[0].get_position()
    last_bounds = embedding_axes[-1].get_position()
    group_center = (first_bounds.x0 + first_bounds.x1 + last_bounds.x0 + last_bounds.x1) / 4
    last_center = (last_bounds.x0 + last_bounds.x1) / 2
    colorbar_shift = group_center + (len(methods) - 1) * 20.0 / figure_width - last_center
    for method_index, method in enumerate(methods):
        for suffix in ("position", "time"):
            view = next(axis for axis in fig.axes if axis.get_gid() == f"{method}_{suffix}")
            bounds = view.get_position()
            x_range = abs(np.diff(view.get_xlim())[0])
            y_range = abs(np.diff(view.get_ylim())[0])
            width = (30.0 * x_range / y_range) / figure_width
            height = 30.0 / figure_height
            center_x = group_center + (method_index - (len(methods) - 1) / 2) * 40.0 / figure_width
            center_y = (bounds.y0 + bounds.y1) / 2 + 10.0 / figure_height
            view.set_position([center_x - width / 2, center_y - height / 2, width, height])
    for colorbar_axis in embedding_colorbars:
        bounds = colorbar_axis.get_position()
        colorbar_height = 20.0 / figure_height
        center_y = (bounds.y0 + bounds.y1) / 2 + 10.0 / figure_height
        colorbar_axis.set_position([bounds.x0 + colorbar_shift, center_y - colorbar_height / 2, bounds.width, colorbar_height])
    panel_width = 45.0 / figure_width
    panel_height = 45.0 / figure_height
    panel_gap = 10.0 / figure_width
    panel_left = 0.055
    for column, view in enumerate(hidden_axes):
        bounds = view.get_position()
        width = 40.0 / figure_width
        height = 30.0 / figure_height
        center_x = panel_left + column * (panel_width + panel_gap) + panel_width / 2
        center_y = (bounds.y0 + bounds.y1) / 2
        view.set_position([center_x - width / 2, center_y - height / 2, width, height])
    graph_bounds = hidden_axes[0].get_position()
    legend_width = 2.5 / figure_width
    geometry_bar_center = panel_left + 4 * panel_width + 3 * panel_gap + 5.6 / figure_width
    hidden_legend_axis.set_position([geometry_bar_center - legend_width / 2, graph_bounds.y0, legend_width, graph_bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heading_top = max(axis.texts[0].get_window_extent(renderer).y1 for axis in fig.axes if str(axis.get_gid()).endswith("_embedding_heading"))
    gap_mm = (radial_axis.get_tightbbox(renderer).y0 - heading_top) * 25.4 / fig.dpi
    shift = (gap_mm - 15.0) / figure_height
    for method in methods:
        for suffix in ("position", "time"):
            view = next(axis for axis in fig.axes if axis.get_gid() == f"{method}_{suffix}")
            bounds = view.get_position()
            view.set_position([bounds.x0, bounds.y0 + shift, bounds.width, bounds.height])
    for colorbar_axis in embedding_colorbars:
        bounds = colorbar_axis.get_position()
        colorbar_axis.set_position([bounds.x0, bounds.y0 + shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    position_views = [next(axis for axis in fig.axes if axis.get_gid() == f"{method}_position") for method in methods]
    time_views = [next(axis for axis in fig.axes if axis.get_gid() == f"{method}_time") for method in methods]
    e_bottom = min(axis.get_tightbbox(renderer).y0 for axis in [*position_views, *embedding_colorbars[:2]])
    f_top = max(axis.get_tightbbox(renderer).y1 for axis in [*time_views, time_cax])
    f_shift = ((e_bottom - f_top) * 25.4 / fig.dpi - 15.0) / figure_height
    for view in [*time_views, time_cax]:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y0 + f_shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    time_views = [next(axis for axis in fig.axes if axis.get_gid() == f"{method}_time") for method in methods]
    f_bottom = min([axis.get_tightbbox(renderer).y0 for axis in time_views] + [time_cax.get_tightbbox(renderer).y0])
    g_top = max(axis.get_tightbbox(renderer).y1 for axis in hidden_axes)
    legend = hidden_legend_axis.get_legend()
    if legend is not None:
        g_top = max(g_top, legend.get_window_extent(renderer).y1)
    g_shift = ((f_bottom - g_top) * 25.4 / fig.dpi - 15.0) / figure_height
    for view in [*hidden_axes, hidden_heading, hidden_legend_axis]:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y0 + g_shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    g_bottom = min(axis.get_tightbbox(renderer).y0 for axis in hidden_axes)
    summary_top = max(axis.get_tightbbox(renderer).y1 for axis in summary_axes)
    summary_shift = ((g_bottom - summary_top) * 25.4 / fig.dpi - 15.0) / figure_height
    for view in summary_axes:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y0 + summary_shift, bounds.width, bounds.height])
    panel_bottom = (region.y0 + region.y1 - panel_height) / 2
    geometry_axes = []
    for column, method in enumerate(eval_methods):
        ax = fig.add_axes([panel_left + column * (panel_width + panel_gap), panel_bottom, panel_width, panel_height])
        ax.set_gid(f"geometry_{method}")
        geometry_axes.append(ax)
        if column == 0:
            panel_label(ax, "k")
        if geometry_rows is None:
            unavailable(ax, "Hidden geometry")
            continue
        matrix = np.full((len(rats), len(rats)), np.nan)
        for row in geometry_rows:
            if row["method"] != method or row["source"] not in rats or row["target"] not in rats:
                continue
            i, j = rats.index(row["source"]), rats.index(row["target"])
            value = float(row["rho_mean"]) if int(row["n_seeds"]) == len(seeds) else np.nan
            matrix[i, j] = matrix[j, i] = value
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap="coolwarm", vmin=-1, vmax=1)
        for i in range(len(rats)):
            for j in range(len(rats)):
                if i != j:
                    value = matrix[i, j]
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}" if np.isfinite(value) else "NA",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if np.isfinite(value) and abs(value) > 0.6 else "black",
                    )
        ax.set_title(NAMES[method], fontsize=8, y=1, pad=title_gap_pt, va="bottom")
        ax.set_xticks(range(len(rats)), [rat[:3].capitalize() for rat in rats], rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(rats)), [rat[:3].capitalize() for rat in rats] if column == 0 else [], fontsize=6)
        ax.tick_params(length=0)
    if not eval_methods:
        ax = fig.add_axes([panel_left, panel_bottom, panel_width, panel_height])
        ax.set_gid("geometry_unavailable")
        panel_label(ax, "k")
        unavailable(ax, "Hidden geometry")
        geometry_axes.append(ax)
    if geometry_rows is not None and eval_methods:
        cax = fig.add_axes(
            [
                panel_left + len(eval_methods) * panel_width + max(len(eval_methods) - 1, 0) * panel_gap + 5.0 / figure_width,
                panel_bottom + 7.5 / figure_height,
                1.2 / figure_width,
                30.0 / figure_height,
            ]
        )
        colorbar = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
        colorbar.set_label("Spearman ρ", fontsize=7)
        colorbar.ax.tick_params(labelsize=6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    summary_bottom = min(axis.get_tightbbox(renderer).y0 for axis in summary_axes)
    geometry_views = [*geometry_axes] + ([cax] if geometry_rows is not None and eval_methods else [])
    geometry_top = max(axis.get_tightbbox(renderer).y1 for axis in geometry_views)
    geometry_shift = ((summary_bottom - geometry_top) * 25.4 / fig.dpi - 15.0) / figure_height
    for view in geometry_views:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y0 + geometry_shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for view, letter in ((activity_axis, "b"), (radial_axis, "c"), (diffusion_axis, "d")):
        panel_text = next(text for text in view.texts if text.get_text() == letter)
        letter_box = panel_text.get_window_extent(renderer)
        title_box = view.title.get_window_extent(renderer)
        shift_pixels = letter_box.y0 + letter_box.height / 2 - title_box.y0 - title_box.height / 2 - 2.0 / 25.4 * fig.dpi
        if letter == "b":
            view.title.set_transform(view.title.get_transform() + ScaledTranslation(0, shift_pixels / fig.dpi, fig.dpi_scale_trans))
        else:
            panel_text.set_transform(panel_text.get_transform() + ScaledTranslation(0, -shift_pixels / fig.dpi, fig.dpi_scale_trans))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heading_top = max(axis.texts[0].get_window_extent(renderer).y1 for axis in fig.axes if str(axis.get_gid()).endswith("_embedding_heading"))
    current_gap = (radial_axis.get_tightbbox(renderer).y0 - heading_top) * 25.4 / fig.dpi
    final_shift = (current_gap - 15.0) / figure_height
    lower_views = [
        *position_views,
        *time_views,
        *embedding_colorbars,
        *hidden_axes,
        hidden_heading,
        hidden_legend_axis,
        *summary_axes,
        *geometry_views,
    ]
    for view in lower_views:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y0 + final_shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    embedding_heading = next(view for view in fig.axes if view.get_gid() == f"{methods[0]}_embedding_heading")
    letter_titles = [
        (position_views[0], "e", embedding_heading.texts[0]),
        (hidden_heading, "g", hidden_axes[0].title),
        *[(view, letter, view.title) for view, letter in zip(summary_axes, ("h", "i", "j"))],
        (geometry_axes[0], "k", geometry_axes[0].title),
    ]
    for view, letter, title in letter_titles:
        panel_text = next(text for text in view.texts if text.get_text() == letter)
        letter_box = panel_text.get_window_extent(renderer)
        title_box = title.get_window_extent(renderer)
        shift_pixels = title_box.y0 + title_box.height / 2 + 2.0 / 25.4 * fig.dpi - letter_box.y0 - letter_box.height / 2
        panel_text.set_transform(panel_text.get_transform() + ScaledTranslation(0, shift_pixels / fig.dpi, fig.dpi_scale_trans))
    embedding_titles = [view.texts[0] for view in fig.axes if str(view.get_gid()).endswith("_embedding_heading")]
    row_layout = [
        (6.0, [*position_views, *embedding_colorbars[:2]], [*position_views, *embedding_colorbars[:2], *embedding_titles]),
        (4.0, [*time_views, time_cax], [*time_views, time_cax]),
        (
            6.0,
            [*hidden_axes, hidden_heading, hidden_legend_axis],
            [*hidden_axes, *hidden_heading.texts, *hidden_legend_axis.texts, *hidden_legend_axis.lines],
        ),
        (6.0, summary_axes, summary_axes),
        (6.0, geometry_views, geometry_views),
    ]

    def visible_row_bounds(artists):
        boxes = [artist.get_tightbbox(renderer) if isinstance(artist, Axes) else artist.get_window_extent(renderer) for artist in artists]
        return min(box.y0 for box in boxes), max(box.y1 for box in boxes)

    fig.set_layout_engine(None)
    geometry_anchor.remove()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for view, letter, axis_gap in zip(summary_axes, ("h", "i", "j"), (7.0, 7.0, 8.0)):
        panel_text = next(text for text in view.texts if text.get_text() == letter)
        letter_box = panel_text.get_window_extent(renderer)
        label_x = fig.transFigure.inverted().transform((letter_box.x0 + letter_box.width / 2, 0))[0] + 2.0 / figure_width
        view.yaxis.set_label_coords(label_x, 0.5, transform=blended_transform_factory(fig.transFigure, view.transAxes))
        view.yaxis.label.set_va("center")
        view.yaxis.label.set_ha("center")
        letter_anchor = panel_text.get_transform().transform(panel_text.get_position())
        panel_text.set_position(fig.transFigure.inverted().transform(letter_anchor))
        panel_text.set_transform(fig.transFigure)
        label_box = view.yaxis.label.get_window_extent(renderer)
        plot_box = view.get_window_extent(renderer)
        shift_x = (label_box.x1 + axis_gap / 25.4 * fig.dpi - plot_box.x0) / fig.bbox.width
        bounds = view.get_position()
        view.set_position([bounds.x0 + shift_x, bounds.y0, bounds.width, bounds.height])
        if letter in ("i", "j"):
            shift = -5.0 / figure_width
            bounds = view.get_position()
            view.set_position([bounds.x0 + shift, bounds.y0, bounds.width, bounds.height])
            x, y = panel_text.get_position()
            panel_text.set_position((x + shift, y))
            view.yaxis.set_label_coords(label_x + shift, 0.5, transform=blended_transform_factory(fig.transFigure, view.transAxes))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    export_width = (fig.get_tightbbox(renderer).width + 2 * plt.rcParams["savefig.pad_inches"]) * 25.4
    export_scale = 210.0 / export_width
    for title in [*embedding_titles, *[view.title for view in (*hidden_axes, *summary_axes, *geometry_axes)]]:
        title.set_fontsize(7.0 / export_scale)
    for text in fig.findobj(Text):
        text.set_fontsize(max(text.get_fontsize(), 5.1 / export_scale))
    summary_height = 36.0 / export_scale / figure_height
    for view in summary_axes:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y1 - summary_height, bounds.width, summary_height])
    geometry_width = 36.0 / export_scale / figure_width
    geometry_height = 36.0 / export_scale / figure_height
    for column, view in enumerate(geometry_axes):
        bounds = view.get_position()
        reference = hidden_axes[column].get_position()
        center_x = (reference.x0 + reference.x1) / 2
        view.set_position([center_x - geometry_width / 2, bounds.y1 - geometry_height, geometry_width, geometry_height])
    if geometry_rows is not None:
        bounds = cax.get_position()
        heatmap_bounds = geometry_axes[0].get_position()
        cax.set_position([bounds.x0, (heatmap_bounds.y0 + heatmap_bounds.y1 - bounds.height) / 2, bounds.width, bounds.height])
    hidden_height = 23.0 / export_scale / figure_height
    for view in hidden_axes:
        bounds = view.get_position()
        view.set_position([bounds.x0, bounds.y1 - hidden_height, bounds.width, hidden_height])
    legend_bounds = hidden_legend_axis.get_position()
    hidden_legend_axis.set_position([legend_bounds.x0, hidden_axes[0].get_position().y0, legend_bounds.width, hidden_height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    b_bottom, _ = visible_row_bounds([activity_axis])
    _, cd_top = visible_row_bounds([radial_axis, diffusion_axis])
    cd_shift = ((b_bottom - cd_top) / fig.dpi * 25.4 - 1.5 / export_scale) / figure_height
    for view in (radial_axis, diffusion_axis):
        bounds = view.get_position()
        view.set_axes_locator(None)
        view.set_position([bounds.x0, bounds.y0 + cd_shift, bounds.width, bounds.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    previous_bottom, _ = visible_row_bounds([radial_axis, diffusion_axis])
    for target_gap, moving_axes, visible_artists in row_layout:
        _, row_top = visible_row_bounds(visible_artists)
        shift = ((previous_bottom - row_top) / fig.dpi * 25.4 - target_gap / export_scale) / figure_height
        for view in moving_axes:
            bounds = view.get_position()
            view.set_position([bounds.x0, bounds.y0 + shift, bounds.width, bounds.height])
            if view in summary_axes:
                letter = ("h", "i", "j")[summary_axes.index(view)]
                panel_text = next(text for text in view.texts if text.get_text() == letter)
                x, y = panel_text.get_position()
                panel_text.set_position((x, y + shift))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        previous_bottom, _ = visible_row_bounds(visible_artists)
    partial = bool(missing or metadata["missing_runs"])
    if partial:
        fig.suptitle("PARTIAL RESULTS", fontsize=8)
    return fig, {
        "missing_inputs": missing,
        "partial": partial,
        "native_export_width_mm": export_width,
        "comparison_source": str(summary / artifact_name("comparison.json", layout)),
        "representative_rat": representative_rat,
        "representative_seed": representative_seed,
        "embedding_policy": "full data only; all points shown; position/time views share coordinates and limits",
        "time_coloring": {
            "source": "time_index (GeoTrinity window center)",
            "cmap": TIME_CMAP,
            "unit": "10³ raw bins",
            "range": [0, (recording_length - 1) / 1000],
        },
        "uncertainty": "within-animal sample SD across seeds; no significance test",
        "decoding_plot": {
            "x": "rat",
            "color": "method",
            "points": "individual seeds",
            "summary": "mean ± sample SD (ddof=1)",
            "source": str(summary / "rat_eval_decoding_seed_metrics.csv"),
            "representation": "hidden",
            "position_metric": "held-out position MAE (cm)",
        },
        "activity_source": str(activity_trends),
        "behavior_source": str(rat_behavior) if rat_behavior else str(data_file),
        "activity_processing": (
            "Unavailable"
            if activity is None
            else "Saved raw and SG trends; OLS fit of raw activity versus time/1000; no downsampling"
        ),
        "activity_fit_statistics": activity_fit_statistics,
        "position_colormaps": {"1": RIGHT_POSITION_CMAP, "0": LEFT_POSITION_CMAP},
        "position_limits_m": list(POSITION_LIMITS_M),
        "evaluation": "b/c/d/e/f/j: full data; g/h/i/k: chronological 80:20 held-out evaluation",
        "hidden_geometry": {"source": str(geometry_path), "summary": "three-seed mean Spearman correlation", "mode": "eval test"},
        "position_rsa": {
            "source": str(rsa_path),
            "representation": "full-recording 2D LMDS for GeoTrinity",
            "metric": "Spearman correlation of pairwise position-bin centroid distances",
            "summary": "equal mean of both directions per seed, then mean ± sample SD across seeds",
            "missing": ["Cicero T-PHATE"] if "cicero" in rats and "tphate" in methods else [],
        },
        "hidden_position_decoding": hidden_notes,
        "training_diagnostics": (
            {
                "diffusion_source": str(diagnostics[2]),
                "alignment": "diffusion CSV index maps to full-window row; physical labels use time_index (window center)",
                "rat": representative_rat,
                "seed": representative_seed,
            }
            if diagnostics is not None
            else None
        ),
        "cycle_radial": (
            {key: radial[key] for key in ("source", "metrics", "metadata", "cycles", "seed", "rho", "slope", "intercept")}
            if radial is not None
            else None
        ),
        "panels": {
            "a": "Behavior schematic",
            "b": "Achilles population activity",
            "c": "Achilles complete-cycle activity and LMDS radial distance",
            "d": "Diffusion layout",
            "e": "Full embeddings: position/direction",
            "f": "Full embeddings: time",
            "g": "Hidden representation position decoding trajectories",
            "h": "Held-out position decoding MAE (cm)",
            "i": "Held-out direction decoding",
            "j": "Full-recording 2D position RSA",
            "k": "Held-out cross-animal hidden geometry",
        },
    }


def resize_main_outputs(folder, name, layout, width_mm=210.0):
    """Scale the complete exported figure uniformly, including text and strokes."""
    from PIL import Image

    for binary in ("pdfinfo", "gs"):
        if shutil.which(binary) is None:
            raise FileNotFoundError(f"Required external binary not found on PATH: {binary}")
    stem = name if layout == "lmds" else f"{name}_{layout}"
    pdf_path = Path(folder) / f"{stem}.pdf"
    info = subprocess.run(["pdfinfo", str(pdf_path)], check=True, capture_output=True, text=True)
    match = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info.stdout)
    if match is None:
        raise ValueError(f"Cannot read exported PDF dimensions: {pdf_path}")
    source_width, source_height = map(float, match.groups())
    target_width = width_mm / 25.4 * 72
    target_height = source_height * target_width / source_width
    with tempfile.TemporaryDirectory(prefix="rat-main-scale-") as temporary:
        scaled_pdf = Path(temporary) / "scaled.pdf"
        subprocess.run(
            [
                "gs",
                "-q",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=pdfwrite",
                "-dFIXEDMEDIA",
                "-dPDFFitPage",
                f"-dDEVICEWIDTHPOINTS={target_width}",
                f"-dDEVICEHEIGHTPOINTS={target_height}",
                f"-sOutputFile={scaled_pdf}",
                str(pdf_path),
            ],
            check=True,
            capture_output=True,
            env={**os.environ, "TMPDIR": temporary},
        )
        shutil.copyfile(scaled_pdf, pdf_path)
    png_path = Path(folder) / f"{stem}.png"
    with Image.open(png_path) as pixels:
        size = (round(width_mm / 25.4 * 600), round(target_height / 72 * 600))
        scaled = pixels.resize(size, Image.Resampling.LANCZOS)
    scaled.save(png_path, dpi=(600, 600))
    return {"width_mm": width_mm, "height_mm": target_height / 72 * 25.4, "dpi": 600, "scaling": "uniform whole-figure scaling"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assemble the rat main figure from matched comparison tables and full embeddings.")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "rat")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--geotrinity-root", type=Path, default=None)
    parser.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--layout", choices=("lmds",), default="lmds")
    parser.add_argument("--representative-rat", choices=RATS, default="achilles")
    parser.add_argument("--representative-seed", type=int, default=123)
    parser.add_argument("--rat-behavior", type=Path, default=None, help="Optional existing behavior PDF; generated temporarily by default")
    parser.add_argument("--behavior-only", action="store_true", help="Only generate the behavior schematic")
    parser.add_argument(
        "--activity-trends",
        type=Path,
        default=None,
        help="Saved Achilles activity CSV; defaults to <results-root>/figures/calc/activity/achilles/activity_trends.csv",
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate main-figure inputs without rendering.")
    return parser


def main(argv=None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.behavior_only:
        behavior_args = list(extra)
        if args.rat_behavior is not None and "--output-stem" not in behavior_args:
            behavior_args += ["--output-stem", str(args.rat_behavior.with_suffix(""))]
        return render_behavior(behavior_args)
    if extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    if args.dry_run:
        status = figure_readiness(
            SimpleNamespace(
                results_root=args.results_root,
                output_dir=None,
                rats=args.rats,
                methods=args.methods,
                seeds=args.seeds,
                layout=args.layout,
            )
        )["main"]
        print(json.dumps(status, indent=2))
        if not status["ready"] and not args.allow_partial:
            raise SystemExit(1)
        return
    fig, notes = build_figure(
        args.results_root,
        args.rats,
        args.methods,
        args.seeds,
        args.layout,
        args.representative_rat,
        args.representative_seed,
        args.allow_partial,
        geotrinity_root=args.geotrinity_root,
        rat_behavior=args.rat_behavior,
        activity_trends=args.activity_trends,
        data_root=args.data_root,
    )
    output = figure_directory(args.results_root, args.layout)
    output.mkdir(parents=True, exist_ok=True)
    name = "rat_main_partial" if notes["partial"] else "rat_main"
    fig.canvas.draw()
    export_box = fig.get_tightbbox(fig.canvas.get_renderer()).padded(plt.rcParams["savefig.pad_inches"])
    export_box.x1 = export_box.x0 + notes["native_export_width_mm"] / 25.4
    stem = name if args.layout == "lmds" else f"{name}_{args.layout}"
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{extension}", dpi=600, bbox_inches=export_box, pad_inches=0)
    plt.close(fig)
    notes["export_size"] = resize_main_outputs(output, name, args.layout)
    notes.setdefault("output_dir", str(output))
    notes_name = artifact_name("figure_notes.json" if args.layout == "lmds" else "rat_main_notes.json", args.layout)
    (output / notes_name).write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(f"Main figure: {output}")


if __name__ == "__main__":
    main()
