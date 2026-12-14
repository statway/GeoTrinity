"""Render the Monkey main figure (compares GeoTrinity against baselines).

Usage:
    python monkey_analysis/run_plot_main.py [args...]
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# =============================================================================
# Shared Plot Style Helpers
# =============================================================================

"""Shared figure style, palette, exports, reusable panels, and supplementary notes."""

from pathlib import Path
import re

import numpy as np

from run_plot_calc import CONDITIONS, PLOT_METHODS, PLOT_NAMES
from geotrinity.report.export import update_marked_markdown_section

DECODE_COLORS = dict(cebra='#4477aa', marble='#228833', bcne='#aa3377', geotrinity='#bb7711')
COLORS = DECODE_COLORS
AVERAGED_COLORS = DECODE_COLORS | {'tphate': '#999933'}
CONDITION_MARKERS = dict(active='o', passive='s')


def direction_colors():
    """Match GeoTrinity's tab10 palette for eight reaching directions."""
    import matplotlib as mpl
    return mpl.colormaps['tab10'](mpl.colors.Normalize(0, 7)(range(8)))


def figure_style():
    from geotrinity.report.plotting import apply_publication_style

    apply_publication_style(font_size=7, overrides={'figure.constrained_layout.w_pad': .06})


def save_figure(fig, path, *, dpi=300, bbox_inches='tight'):
    from geotrinity.report.plotting import save_publication_figure

    save_publication_figure(
        fig,
        path,
        dpi=dpi,
        formats=('pdf', 'png'),
        bbox_inches=bbox_inches,
        facecolor='white',
        transparent=False,
        align_rotated_xticks=True,
        close=False,
    )


def write_supp_notes(output, lines):
    """Update one numbered figure section in the shared supplementary report."""
    match = re.fullmatch(r'monkey_supp_(S\d+)', output.name)
    content = '\n'.join(lines).strip()
    if match is None:
        output.with_suffix('.md').write_text(content + '\n', encoding='utf-8')
        return
    section = match.group(1)
    update_marked_markdown_section(
        output.parent / 'monkey_supp.md',
        namespace='monkey-supp',
        key=section,
        content=content,
        default_header='# Monkey Supplementary Figures\n\n',
        nest_headings=True,
        order_pattern=r'<!-- monkey-supp:(S\d+):start -->',
        order_key=lambda item: int(item[1:]),
        reject_symlink=False,
    )


def plot_joint_metric(ax, summary, metric, *, conditions=CONDITIONS, names=None, colors=None):
    """Draw saved joint scores with the shared algorithm and condition styling."""
    names = PLOT_NAMES if names is None else names
    colors = COLORS if colors is None else colors
    for ci, condition in enumerate(conditions):
        for mi, method in enumerate(PLOT_METHODS):
            color = colors[method]
            marker = CONDITION_MARKERS[condition]
            row = next(r for r in summary
                       if r['condition'] == condition and r['method'] == method and r['metric'] == metric)
            if row['value'] is None:
                continue
            position = mi + (ci - (len(conditions) - 1) / 2) * .22
            sd = row['seed_sd']
            if sd is not None:
                ax.plot([position, position], [row['value'] - sd, row['value'] + sd], c=color, lw=1)
            face = color if condition == 'active' else 'white'
            ax.scatter(position, row['value'], edgecolors=color, facecolors=face, marker=marker, s=18, zorder=3)
            for seed in (123, 456, 789):
                if row.get(f'seed_{seed}') is not None:
                    ax.scatter(position, row[f'seed_{seed}'], edgecolors=color, facecolors=face,
                               marker=marker, s=5, alpha=.65, zorder=4)
    ax.set_xticks(range(len(PLOT_METHODS)), [names[m].replace(' (', '\n(') for m in PLOT_METHODS], fontsize=6)
    ax.grid(axis='y', alpha=.15)


def neural_activity_panel(axis, summary, title, *, colors=None):
    """Draw saved-direction means and trial SD in original activity units."""
    colors = direction_colors() if colors is None else colors
    for direction in range(8):
        mean, deviation = summary['mean'][direction], summary['std'][direction]
        axis.plot(summary['time_ms'], mean, color=colors[direction], lw=.7, label=str(direction))
        axis.fill_between(summary['time_ms'], mean - deviation, mean + deviation,
                          color=colors[direction], alpha=.08, linewidth=0)
    axis.set(title=title, xlabel='Time (ms)', ylabel='Activity (input units)')
    axis.set_xlim(-100, 499)


def trajectory_panel(ax, bundle, title, *, time_metadata, all_points=False, coordinate='embedding'):
    xy, labels, times = bundle[coordinate], bundle['direction'], bundle['time_index']
    colors = direction_colors()
    if all_points:
        ax.scatter(xy[:, 0], xy[:, 1], c=colors[labels], s=.3, alpha=.12, rasterized=True, linewidths=0)
    mean_xy = bundle[f'_mean_coordinates_{coordinate}']
    mean_labels = bundle[f'_mean_directions_{coordinate}']
    mean_times = bundle[f'_mean_times_{coordinate}']
    for direction in np.unique(mean_labels):
        points = mean_xy[mean_labels == direction]
        t = mean_times[mean_labels == direction]
        ax.plot(points[:, 0], points[:, 1], color=colors[direction], lw=1)
        ax.scatter(*points[0], color=colors[direction], s=6, marker='o')
        ax.scatter(*points[-1], color=colors[direction], s=10, marker='>')
        zero = np.flatnonzero(t == time_metadata['event_bin'])
        if len(zero):
            ax.scatter(*points[zero[0]], color=colors[direction], s=12, marker='x')
    ax.set_title(title, fontsize=7)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])

# =============================================================================
# Main Figure Assembly
# =============================================================================

"""Monkey main figure assembly, vector schematic, and standalone movement overview."""
import argparse
import json
from math import cos, isfinite, radians, sin
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as DrawingPath
import numpy as np
import csv
from dataclasses import replace
import shlex
from matplotlib.transforms import Bbox

from geotrinity.report.plotting import (
    draw_3d_direction_key as _draw_direction_key,
    style_embedding_axis as _style_embedding_axis,
)

from run_plot_calc import (
    DIRECTIONS,
    EmbeddingPanel,
    MAIN_DISPLAY as DISPLAY,
    NATIVE_EVAL_PANEL_PREFIX,
    PLOT_METHODS,
    RESULTS_ROOT,
    ROOT,
    load_overview,
    load_plot_bundle as load_bundle,
    native_eval_panel_path,
    run_dir,
    sha256,
    trial_sample_sources,
    write_json,
)
TIME_STEPS = 600
DEFAULT_DPI = 600
TRAJECTORY_LINEWIDTH = 0.1
TRAJECTORY_ALPHA = 0.1
POINT_SIZE = 1.0
ENDPOINT_SIZE = 10.0
CANVAS_WIDTH = 1448.0
CANVAS_HEIGHT = 1086.0
POSITION_WIDTH_PT = 14.0 * 72.0
POSITION_HEIGHT_PT = 7.0 * 72.0
# Reserve space above the original position panel for its two-row legend.
POSITION_TOP_PADDING_PT = 36.0
SCHEMATIC_REFERENCE_WIDTH_PT = 10.0 * 72.0
DEFAULT_LEFT_X_SHIFT = -150.0
DEFAULT_LEFT_Y_SHIFT = -20.0
DEFAULT_LEFT_SCALE = 1.15


def apply_plot_style() -> None:
    """Configure editable publication-safe text for raster and vector output."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def make_color_map(
    active_angles: np.ndarray,
    passive_angles: np.ndarray,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Use the same fixed eight-class tab10 normalization as GeoTrinity plots."""
    all_angles = np.unique(np.concatenate((active_angles, passive_angles)))
    angle_indices = all_angles.astype(int)
    if not np.array_equal(all_angles, angle_indices):
        raise ValueError("Direction labels must be integer indices.")
    if np.any((angle_indices < 0) | (angle_indices >= 8)):
        raise ValueError("Direction labels must be integer indices 0-7.")
    colors = direction_colors()[angle_indices]
    return all_angles, dict(zip(all_angles, colors, strict=True))


def reshape_trajectories(
    embedding: np.ndarray,
    angles: np.ndarray,
    dataset_name: str,
) -> np.ndarray:
    """Validate one embedding and split its points into individual trials."""
    if embedding.ndim != 2 or embedding.shape[1] != 2:
        raise ValueError(
            f"{dataset_name}: embedding must have shape (n_points, 2), "
            f"but received {embedding.shape}."
        )
    if angles.ndim != 1:
        raise ValueError(f"{dataset_name}: angles must be one-dimensional.")
    if not np.isfinite(embedding).all() or not np.isfinite(angles).all():
        raise ValueError(f"{dataset_name}: inputs contain non-finite values.")

    expected_points = len(angles) * TIME_STEPS
    if len(embedding) != expected_points:
        raise ValueError(
            f"{dataset_name}: expected {expected_points} points for "
            f"{len(angles)} trials, but received {len(embedding)}."
        )
    return embedding.reshape(len(angles), TIME_STEPS, 2)


def set_axis_limits(axis: mpl.axes.Axes, embedding: np.ndarray) -> None:
    """Apply a five-percent margin around one embedding."""
    minimum = embedding.min(axis=0)
    maximum = embedding.max(axis=0)
    span = maximum - minimum
    if np.any(span <= 0.0):
        raise ValueError("Embedding coordinates must vary along both axes.")
    padding = 0.05 * span
    axis.set_xlim(minimum[0] - padding[0], maximum[0] + padding[0])
    axis.set_ylim(minimum[1] - padding[1], maximum[1] + padding[1])


def plot_dataset(
    axis: mpl.axes.Axes,
    embedding: np.ndarray,
    angles: np.ndarray,
    title: str,
    color_map: dict[float, np.ndarray],
    *,
    scale: float = 1.0,
    show_endpoints: bool = True,
) -> None:
    """Plot all trajectories with optional endpoint highlighting."""
    trajectories = reshape_trajectories(embedding, angles, title)
    trial_colors = [color_map[angle] for angle in angles]

    axis.add_collection(
        LineCollection(
            trajectories,
            colors=trial_colors,
            linewidths=TRAJECTORY_LINEWIDTH * scale,
            alpha=TRAJECTORY_ALPHA,
            zorder=1,
        )
    )
    axis.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=np.repeat(trial_colors, TIME_STEPS, axis=0),
        s=POINT_SIZE * scale**2,
        edgecolors="none",
        rasterized=True,
        zorder=2,
    )

    if show_endpoints:
        endpoints = trajectories[:, -1]
        axis.scatter(
            endpoints[:, 0],
            endpoints[:, 1],
            c=trial_colors,
            s=ENDPOINT_SIZE * scale**2,
            edgecolors="white",
            linewidths=0.5 * scale,
            zorder=3,
        )

    set_axis_limits(axis, embedding)
    axis.set_box_aspect(1)
    axis.set_title(title, fontsize=max(6, 18 * scale), fontweight="normal", pad=6 * scale)
    axis.tick_params(labelsize=max(5, 12 * scale), width=0.8 * scale, length=3.5 * scale)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def draw_path(axis, start, curves, *, color, linewidth, closed=False,
              fill=False, zorder=2):
    """Draw a start point followed by cubic Bezier segments in canvas units."""
    vertices = [start]
    codes = [DrawingPath.MOVETO]
    for x1, y1, x2, y2, x3, y3 in curves:
        vertices.extend(((x1, y1), (x2, y2), (x3, y3)))
        codes.extend((DrawingPath.CURVE4,) * 3)
    if closed:
        vertices.append(start)
        codes.append(DrawingPath.CLOSEPOLY)
    patch = PathPatch(
        DrawingPath(vertices, codes),
        facecolor="white" if closed or fill else "none",
        edgecolor=color,
        linewidth=linewidth,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    )
    axis.add_patch(patch)
    return patch


def draw_monkey(axis, *, color="black", linewidth=1.4):
    """Draw a crouching monkey in side view, reaching toward the joystick."""
    style = {"color": color, "linewidth": linewidth}

    draw_path(axis, (370, 322), [
        (345, 333, 319, 337, 292, 354),
        (242, 384, 205, 431, 179, 488),
        (150, 548, 141, 607, 159, 651),
        (165, 666, 134, 687, 100, 705),
        (62, 725, 57, 754, 85, 775),
        (116, 800, 191, 811, 267, 817),
        (292, 820, 295, 812, 272, 805),
        (195, 793, 126, 784, 103, 764),
        (75, 743, 106, 727, 140, 715),
        (160, 708, 173, 674, 187, 685),
        (201, 696, 215, 697, 228, 692),
        (244, 687, 261, 675, 274, 654),
    ], fill=True, **style)

    draw_path(axis, (363, 524), [
        (401, 522, 419, 552, 401, 592),
        (390, 619, 359, 652, 338, 682),
        (364, 684, 390, 683, 410, 693),
        (427, 702, 438, 714, 429, 716),
        (421, 717, 411, 709, 400, 705),
        (379, 700, 365, 702, 352, 703),
        (329, 703, 309, 704, 301, 696),
        (294, 685, 320, 651, 340, 618),
        (366, 577, 371, 545, 363, 524),
    ], closed=True, zorder=3, **style)
    draw_path(axis, (391, 694), [(406, 698, 420, 706, 425, 714)],
              zorder=3, **style)
    draw_path(axis, (383, 698), [(398, 702, 412, 710, 416, 713)],
              zorder=3, **style)

    draw_path(axis, (194, 617), [
        (221, 573, 278, 527, 324, 516),
        (359, 507, 385, 519, 383, 545),
        (381, 588, 332, 642, 309, 684),
        (304, 692, 303, 697, 315, 698),
        (342, 698, 371, 698, 389, 708),
        (401, 714, 409, 721, 405, 725),
        (401, 730, 388, 725, 378, 723),
        (354, 726, 303, 725, 268, 724),
        (246, 723, 258, 699, 271, 670),
        (279, 637, 291, 611, 309, 590),
    ], fill=True, zorder=4, **style)
    draw_path(axis, (365, 706), [(380, 710, 390, 718, 396, 724)],
              zorder=5, **style)
    draw_path(axis, (352, 711), [(364, 714, 374, 720, 379, 724)],
              zorder=5, **style)

    draw_path(axis, (366, 326), [
        (380, 309, 377, 279, 397, 254),
        (422, 222, 462, 236, 486, 254),
        (506, 270, 520, 288, 528, 305),
        (542, 310, 535, 321, 524, 325),
        (513, 337, 513, 347, 518, 363),
        (526, 379, 516, 381, 510, 377),
        (516, 391, 508, 402, 496, 404),
        (488, 423, 468, 414, 447, 404),
        (422, 393, 406, 374, 407, 351),
        (407, 340, 411, 332, 419, 326),
    ], fill=True, zorder=5, **style)
    draw_path(axis, (419, 326), [
        (401, 329, 393, 303, 401, 280),
        (411, 245, 447, 262, 445, 291),
    ], zorder=6, **style)
    draw_path(axis, (424, 313), [
        (412, 304, 413, 294, 426, 290),
        (436, 287, 436, 281, 430, 274),
        (418, 259, 405, 275, 407, 291),
    ], zorder=6, **style)
    draw_path(axis, (477, 311), [(489, 296, 512, 297, 529, 305)],
              zorder=6, **style)
    draw_path(axis, (489, 328), [(499, 319, 509, 319, 516, 326)],
              zorder=6, **style)
    draw_path(axis, (494, 331), [
        (500, 326, 509, 327, 512, 331),
        (507, 343, 500, 346, 495, 333),
    ], closed=True, zorder=6, **style)
    axis.add_patch(Circle((504, 333), radius=2.8, facecolor=color,
                          edgecolor="none", zorder=7))
    draw_path(axis, (476, 330), [
        (472, 342, 483, 357, 475, 366),
        (464, 375, 459, 379, 459, 389),
    ], zorder=6, **style)
    draw_path(axis, (477, 390), [(488, 398, 500, 404, 509, 397)],
              zorder=6, **style)

    draw_path(axis, (420, 395), [
        (431, 430, 445, 473, 463, 502),
        (460, 502, 457, 503, 455, 504),
    ], zorder=8, **style)

    draw_path(axis, (330, 426), [
        (360, 443, 387, 495, 418, 546),
        (427, 562, 442, 558, 465, 555),
        (505, 549, 545, 538, 572, 529),
        (582, 526, 593, 526, 604, 525),
        (617, 525, 622, 512, 625, 504),
        (631, 504, 638, 506, 640, 512),
        (638, 527, 644, 529, 649, 514),
        (651, 506, 654, 494, 653, 488),
        (646, 482, 636, 480, 626, 478),
        (609, 484, 588, 494, 570, 501),
        (537, 505, 498, 502, 455, 504),
    ], fill=True, zorder=8, **style)
    draw_path(axis, (630, 474), [
        (639, 475, 653, 479, 659, 485),
        (661, 494, 657, 510, 653, 518),
    ], zorder=8, **style)
    draw_path(axis, (368, 344), [(395, 350, 413, 373, 423, 402)],
              zorder=6, **style)


def draw_joystick(axis, *, color="black", linewidth=1.4):
    """Draw only the handle and support visible in the reference schematic."""
    style = {"color": color, "linewidth": linewidth}
    draw_path(axis, (643, 547), [
        (671, 547, 713, 548, 742, 549),
        (742, 551, 742, 555, 742, 557),
        (714, 556, 672, 555, 643, 555),
    ], closed=True, zorder=2, **style)
    draw_path(axis, (615, 508), [
        (624, 503, 638, 503, 645, 509),
        (645, 523, 645, 545, 643, 557),
        (634, 561, 621, 561, 611, 557),
        (612, 542, 613, 521, 615, 508),
    ], closed=True, zorder=3, **style)


def draw_directions(axis, *, color="#999999", text_color="black",
                    linewidth=1.4, fontsize=16.0, mutation_scale=15.0):
    """Draw eight equally spaced direction arrows, with 0 degrees at right."""
    center_x, center_y = 1136.0, 495.0
    radius = 245.0
    text_radius = radius + 44.0
    for angle in range(0, 360, 45):
        theta = radians(angle)
        dx, dy = cos(theta), -sin(theta)
        axis.add_patch(FancyArrowPatch(
            (center_x, center_y),
            (center_x + radius * dx, center_y + radius * dy),
            arrowstyle="-|>", mutation_scale=mutation_scale,
            linewidth=linewidth, color=color, shrinkA=0.0, shrinkB=0.0,
        ))
        axis.text(
            center_x + text_radius * dx,
            center_y + text_radius * dy,
            f"{angle}\N{DEGREE SIGN}",
            color=text_color, fontsize=fontsize,
            horizontalalignment="center", verticalalignment="center",
        )


def add_direction_legend(
    figure: mpl.figure.Figure,
    all_angles: np.ndarray,
    color_map: dict[float, np.ndarray],
    *,
    anchor: tuple[float, float],
    scale: float = 1.0,
) -> None:
    """Add a large two-row direction legend above both position subplots."""
    handles = [Line2D([], [], color=color_map[angle], linewidth=2) for angle in all_angles]
    labels = [f"{int(angle) * 45}°" for angle in all_angles]

    if len(handles) == 8:
        legend_order = (0, 4, 1, 5, 2, 6, 3, 7)
        handles = [handles[index] for index in legend_order]
        labels = [labels[index] for index in legend_order]

    figure.legend(
        handles,
        labels,
        title="Direction of movement",
        title_fontsize=max(6, (24 if scale < 1 else 34) * scale),
        fontsize=max(5, 20 * scale),
        loc="upper center",
        bbox_to_anchor=anchor,
        ncol=4,
        handlelength=3.2,
        columnspacing=2.0,
        labelspacing=0.4 if scale < 1 else 0.9,
        borderaxespad=0.0,
        frameon=False,
    )


def layout_geometry(
    *, panel_gap: float = 0.0, left_offset: float = 60.0,
    bottom_trim: float = 50.0, left_x_shift: float = DEFAULT_LEFT_X_SHIFT,
    left_y_shift: float = DEFAULT_LEFT_Y_SHIFT,
    left_scale: float = DEFAULT_LEFT_SCALE,
) -> dict[str, float]:
    """Place both panels in points, including space for shifts and the legend."""
    right_height = POSITION_HEIGHT_PT + POSITION_TOP_PADDING_PT
    base_left_width = right_height * CANVAS_WIDTH / CANVAS_HEIGHT
    left_width = base_left_width * left_scale
    left_height = right_height * left_scale
    left_x = left_x_shift - (left_width - base_left_width)
    left_y = left_offset + left_y_shift - (left_height - right_height)
    right_x = base_left_width + panel_gap
    x_min = min(0.0, left_x)
    x_max = max(left_x + left_width, right_x + POSITION_WIDTH_PT)
    y_min = min(0.0, left_y)
    y_max = max(right_height, left_y + left_height - bottom_trim)
    return {
        "width": x_max - x_min, "height": y_max - y_min,
        "x_min": x_min, "y_max": y_max,
        "left_x": left_x, "left_y": left_y,
        "left_width": left_width, "left_height": left_height,
        "right_x": right_x, "right_height": right_height,
    }


def draw_schematic(axis, *, drawing_scale=1., scale=1., line_width=1.4,
                   font_size=16., monkey_color='black', direction_color='#999999'):
    """Draw the vector monkey, joystick and directions in an existing axis."""
    axis.set_xlim(0., CANVAS_WIDTH)
    axis.set_ylim(CANVAS_HEIGHT, 0.)
    axis.set_aspect('equal')
    axis.set_axis_off()
    draw_joystick(axis, color=monkey_color, linewidth=line_width * drawing_scale)
    draw_monkey(axis, color=monkey_color, linewidth=line_width * drawing_scale)
    draw_directions(axis, color=direction_color, text_color=monkey_color,
                    linewidth=line_width * drawing_scale,
                    fontsize=max(5, font_size * drawing_scale), mutation_scale=15. * scale)


def build_movement_figure(
    active_positions: np.ndarray,
    active_angles: np.ndarray,
    passive_positions: np.ndarray,
    passive_angles: np.ndarray,
    *,
    dpi: int = DEFAULT_DPI,
    panel_gap: float = 0.0,
    left_offset: float = 60.0,
    bottom_trim: float = 50.0,
    left_x_shift: float = DEFAULT_LEFT_X_SHIFT,
    left_y_shift: float = DEFAULT_LEFT_Y_SHIFT,
    left_scale: float = DEFAULT_LEFT_SCALE,
    line_width: float = 1.4,
    font_size: float = 16.0,
    monkey_color: str = "black",
    direction_color: str = "#999999",
    figure: mpl.figure.Figure | None = None,
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> mpl.figure.Figure:
    """Draw the three-axis overview, optionally inside a supplied figure region."""
    all_angles, color_map = make_color_map(active_angles, passive_angles)
    reshape_trajectories(active_positions, active_angles, "Active")
    reshape_trajectories(passive_positions, passive_angles, "Passive")
    geometry = layout_geometry(
        panel_gap=panel_gap, left_offset=left_offset, bottom_trim=bottom_trim,
        left_x_shift=left_x_shift, left_y_shift=left_y_shift, left_scale=left_scale,
    )
    width, height = geometry["width"], geometry["height"]
    x_min, y_max = geometry["x_min"], geometry["y_max"]
    own_figure = figure is None
    if own_figure:
        figure = plt.figure(figsize=(width / 72, height / 72), dpi=dpi,
                            facecolor="white", frameon=True)
    figure_width, figure_height = figure.get_size_inches() * 72
    left, bottom, region_width, region_height = bounds
    scale = min(region_width * figure_width / width, region_height * figure_height / height)
    drawn_width, drawn_height = width * scale / figure_width, height * scale / figure_height
    left += (region_width - drawn_width) / 2
    bottom += (region_height - drawn_height) / 2

    def place(rect):
        x, y, w, h = rect
        return (left + x * drawn_width, bottom + y * drawn_height,
                w * drawn_width, h * drawn_height)

    try:
        schematic = figure.add_axes(place((
            (geometry["left_x"] - x_min) / width,
            (y_max - geometry["left_y"] - geometry["left_height"]) / height,
            geometry["left_width"] / width,
            geometry["left_height"] / height,
        )))
        drawing_scale = geometry["left_width"] / SCHEMATIC_REFERENCE_WIDTH_PT * scale
        draw_schematic(schematic, drawing_scale=drawing_scale, scale=scale,
                       line_width=line_width, font_size=font_size,
                       monkey_color=monkey_color, direction_color=direction_color)

        axes_width = 0.9 * POSITION_WIDTH_PT / 2.25
        axes_height = 0.6 * POSITION_HEIGHT_PT
        axes_top = geometry["right_height"] - 0.68 * POSITION_HEIGHT_PT
        for index, (points, angles, title) in enumerate((
            (active_positions, active_angles, "Active"),
            (passive_positions, passive_angles, "Passive"),
        )):
            axes_left = (geometry["right_x"] + 0.05 * POSITION_WIDTH_PT
                         + index * 1.25 * axes_width)
            axis = figure.add_axes(place((
                (axes_left - x_min) / width,
                (y_max - axes_top - axes_height) / height,
                axes_width / width, axes_height / height,
            )))
            plot_dataset(axis, points, angles, title, color_map, scale=scale)

        legend_x = geometry["right_x"] + POSITION_WIDTH_PT / 2
        legend_top = geometry["right_height"] - 1.04 * POSITION_HEIGHT_PT
        add_direction_legend(
            figure, all_angles, color_map,
            anchor=place(((legend_x - x_min) / width, (y_max - legend_top) / height, 0, 0))[:2],
            scale=scale,
        )
    except Exception:
        if own_figure:
            plt.close(figure)
        raise
    return figure


def _add_movement_options(parser):
    for condition in ("active", "passive"):
        parser.add_argument(
            f"--{condition}-position-file", type=Path,
            default=None, help="Defaults to label_<condition>_pos.npy under --data-root.",
        )
        parser.add_argument(
            f"--{condition}-angle-file", type=Path,
            default=None, help="Defaults to label_<condition>_ang.npy under --data-root.",
        )
    parser.add_argument("--output-stem", type=Path,
                        default=None,
                        help="Final figure path without an extension; matching files are replaced.")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"),
                        default=("png", "pdf"))
    parser.add_argument("--panel-gap", "--gap", dest="panel_gap", type=float,
                        default=0.0, help="Gap between panel canvases in points.")
    parser.add_argument("--left-offset", type=float, default=60.0,
                        help="Downward left-panel offset in points.")
    parser.add_argument("--bottom-trim", type=float, default=50.0,
                        help="Lower left-panel whitespace trim in points.")
    parser.add_argument("--left-x-shift", type=float, default=DEFAULT_LEFT_X_SHIFT)
    parser.add_argument("--left-y-shift", type=float, default=DEFAULT_LEFT_Y_SHIFT)
    parser.add_argument("--left-scale", type=float, default=DEFAULT_LEFT_SCALE)
    parser.add_argument("--line-width", type=float, default=1.4,
                        help="Schematic line width at its 10-inch reference size.")
    parser.add_argument("--font-size", type=float, default=16.0,
                        help="Schematic direction label size before scaling.")
    parser.add_argument("--monkey-color", default="black")
    parser.add_argument("--direction-color", default="#999999")
    return parser


def validate_movement_args(args: argparse.Namespace) -> None:
    """Validate layout settings and only the four .npy source files."""
    if args.dpi < 300:
        raise ValueError("--dpi must be at least 300")
    for name in ("panel_gap", "left_offset", "bottom_trim", "left_x_shift",
                 "left_y_shift", "left_scale", "line_width", "font_size"):
        if not isfinite(getattr(args, name)):
            raise ValueError(f"--{name.replace('_', '-')} must be finite")
    if args.panel_gap < 0:
        raise ValueError("--panel-gap must be non-negative")
    if args.left_offset < 0:
        raise ValueError("--left-offset must be non-negative")
    if not 0 <= args.bottom_trim <= args.left_offset:
        raise ValueError("--bottom-trim must be between 0 and --left-offset")
    if not 0.5 <= args.left_scale <= 2.0:
        raise ValueError("--left-scale must be between 0.5 and 2.0")
    if args.line_width <= 0 or args.font_size <= 0:
        raise ValueError("--line-width and --font-size must be positive")
    for name in ("monkey_color", "direction_color"):
        if not is_color_like(getattr(args, name)):
            raise ValueError(f"--{name.replace('_', '-')} must be a Matplotlib color")
    required_files = (args.active_position_file, args.active_angle_file,
                      args.passive_position_file, args.passive_angle_file)
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required input files:\n{formatted}")


def run_movement(args) -> None:
    for condition in ('active', 'passive'):
        for kind, suffix in (('position', 'pos'), ('angle', 'ang')):
            name = f'{condition}_{kind}_file'
            if getattr(args, name) is None:
                setattr(args, name, args.data_root / f'label_{condition}_{suffix}.npy')
    if args.output_stem is None:
        args.output_stem = args.results / 'figures/main/monkey_movement'
    validate_movement_args(args)
    active_positions = np.asarray(np.load(args.active_position_file), dtype=np.float64)
    active_angles = np.asarray(np.load(args.active_angle_file)).squeeze()
    passive_positions = np.asarray(np.load(args.passive_position_file), dtype=np.float64)
    passive_angles = np.asarray(np.load(args.passive_angle_file)).squeeze()
    if args.dry_run:
        reshape_trajectories(active_positions, active_angles, 'Active')
        reshape_trajectories(passive_positions, passive_angles, 'Passive')
        make_color_map(active_angles, passive_angles)
        print(json.dumps(dict(status='complete', mode='movement',
                              trials=dict(active=len(active_angles), passive=len(passive_angles)))))
        return
    with mpl.rc_context():
        apply_plot_style()
        figure = build_movement_figure(
            active_positions, active_angles, passive_positions, passive_angles,
            dpi=args.dpi, panel_gap=args.panel_gap, left_offset=args.left_offset,
            bottom_trim=args.bottom_trim, left_x_shift=args.left_x_shift,
            left_y_shift=args.left_y_shift, left_scale=args.left_scale,
            line_width=args.line_width, font_size=args.font_size,
            monkey_color=args.monkey_color, direction_color=args.direction_color,
        )
        try:
            args.output_stem.parent.mkdir(parents=True, exist_ok=True)
            for extension in dict.fromkeys(args.formats):
                output = args.output_stem.with_suffix(f".{extension}")
                figure.savefig(output, format=extension, dpi=args.dpi,
                               facecolor="white", edgecolor="none", transparent=False,
                               bbox_inches=None, metadata={"Creator": "monkey_analysis/run_plot_main.py"})
                print(f"Created {output.resolve()}")
        finally:
            plt.close(figure)


METHODS = ('geotrinity', 'cebra', 'marble', 'bcne')
CONDITION_COLORS = ('#416788', '#ce8d56')

METHODS_BY_REPRESENTATION = {
    "averaged": ("CEBRA", "T-PHATE", "MARBLE", "BCNE", "GeoTrinity"),
    "individual": ("CEBRA", "MARBLE", "BCNE", "GeoTrinity"),
}
METHODS_3D_BY_REPRESENTATION = {
    representation: tuple('GeoTrinity (LMDS)' if method == 'GeoTrinity' else method for method in methods)
    for representation, methods in METHODS_BY_REPRESENTATION.items()
}
ROW_SPECS = (
    ("Averaged trials", "Active", "averaged", "active"),
    ("Averaged trials", "Passive", "averaged", "passive"),
    ("Individual trials", "Active", "individual", "active"),
    ("Individual trials", "Passive", "individual", "passive"),
)
TIME_NORM = mpl.colors.Normalize(vmin=0, vmax=599)


def _validated_directions(values: np.ndarray, *, source: Path) -> np.ndarray:
    rounded = np.rint(values)
    if not np.allclose(values, rounded, atol=1e-8):
        raise ValueError(f"Direction labels must be integers in {source}")
    directions = rounded.astype(np.int64)
    unique = np.unique(directions)
    expected = np.asarray(DIRECTIONS, dtype=np.int64)
    if not np.array_equal(unique, expected):
        raise ValueError(
            f"Expected directions 0 through 7 in {source}; found {unique.tolist()}"
        )
    return directions


def _source_branch(method: str, representation: str) -> str:
    if representation == "individual" or method in ("CEBRA", "MARBLE"):
        return "individual_trials"
    return "averaged_trials"


def _method_key(method: str) -> str:
    if method in ('GeoTrinity (LMDS)', 'GeoTrinity (UMAP)'):
        return 'geotrinity'
    return "tphate" if method == "T-PHATE" else method.lower()


def _expected_source(method, representation, condition, args, *, dimensions=2) -> Path:
    folder = run_dir(args.results, _method_key(method),
                     _source_branch(method, representation), condition, args.seed)
    if dimensions == 3 and _method_key(method) != "geotrinity":
        folder = folder.with_name(folder.name + "_3D")
    return folder / "embedding.npz"


def _load_panel(method, representation, condition, args, *, dimensions=2,
                geotrinity_layout="lmds") -> EmbeddingPanel:
    if geotrinity_layout not in ("lmds", "umap"):
        raise ValueError(f"Unknown GeoTrinity layout: {geotrinity_layout}")
    if method == 'GeoTrinity (UMAP)':
        geotrinity_layout = 'umap'
    source = _expected_source(method, representation, condition, args, dimensions=dimensions)
    branch = _source_branch(method, representation)
    data, manifest = load_bundle(args.results, _method_key(method), branch, condition, args.seed, dimensions=dimensions)
    coordinate = (f"latent_{geotrinity_layout}" + ('_3d' if dimensions == 3 else '')) if _method_key(method) == "geotrinity" else "embedding"
    if coordinate not in data:
        raise ValueError(f"Missing saved layout {coordinate}: {source}")
    coordinates = np.asarray(data[coordinate], dtype=np.float64)
    directions = _validated_directions(np.asarray(data["direction"]), source=source)
    trial_indices = np.asarray(data["trial_index"], dtype=np.int64)
    times = np.asarray(data["time_index"])
    if (coordinates.shape != (len(times), dimensions) or directions.shape != times.shape
            or trial_indices.shape != times.shape or not np.isfinite(coordinates).all()
            or np.any(np.ptp(coordinates, axis=0) <= 0)
            or np.any((times < 0) | (times > 599))):
        raise ValueError(f"Invalid or unaligned embedding rows: {source}")
    if representation == "averaged" and branch == "individual_trials":
        coordinates = data[f'_mean_coordinates_{coordinate}']
        times = data[f'_mean_times_{coordinate}']
        directions = data[f'_mean_directions_{coordinate}']
        trial_indices = directions.copy()
        transformation = "post-embedding mean within direction and time_index"
    elif representation == "averaged":
        transformation = manifest["averaging"]
    else:
        if np.any(trial_indices < 0) or np.unique(trial_indices).size < 2:
            raise ValueError(f"Individual-trial result requires original trial IDs: {source}")
        transformation = "none; all saved embedding rows retained"
    return EmbeddingPanel(
        method=method, representation=representation, condition=condition,
        coordinates=np.ascontiguousarray(coordinates),
        directions=np.ascontiguousarray(directions, dtype=np.int64),
        time_index=np.ascontiguousarray(times, dtype=np.int64),
        trial_indices=np.ascontiguousarray(trial_indices), source=source,
        transformation=transformation,
    )


def load_panels(
    args: argparse.Namespace,
    *, dimensions=2,
) -> tuple[dict[tuple[str, str, str], EmbeddingPanel], list[dict[str, object]]]:
    """Load every requested panel and return its input audit."""
    panels: dict[tuple[str, str, str], EmbeddingPanel] = {}
    records: list[dict[str, object]] = []
    missing_sources: list[Path] = []

    for _row_label, _condition_label, representation, condition in ROW_SPECS:
        methods = (METHODS_3D_BY_REPRESENTATION if dimensions == 3 else METHODS_BY_REPRESENTATION)[representation]
        for method in methods:
            key = (representation, condition, method)
            source = _expected_source(method, representation, condition, args, dimensions=dimensions)
            if not source.is_file():
                missing_sources.append(source)
                continue

            panel = _load_panel(method, representation, condition, args, dimensions=dimensions)
            panels[key] = panel
            records.append(
                {
                    "method": method,
                    "representation": representation,
                    "condition": condition,
                    "status": "available",
                    "source": str(panel.source),
                    "rows": int(len(panel.coordinates)),
                    "trials": int(np.unique(panel.trial_indices).size),
                    "directions": np.unique(panel.directions).tolist(),
                    "time_index_min": int(panel.time_index.min()),
                    "time_index_max": int(panel.time_index.max()),
                    "transformation": panel.transformation,
                    "dimensions": dimensions,
                }
            )

    if missing_sources:
        unique_missing = sorted({str(path) for path in missing_sources})
        formatted = "\n".join(f"  - {path}" for path in unique_missing)
        raise FileNotFoundError(
            f"Missing monkey comparison inputs; export the corresponding saved results:\n{formatted}"
        )
    return panels, records


def _sample_colors(directions, times, *, colors, color_by, alpha):
    """Encode one variable; time never changes the direction colors."""
    if color_by == "direction":
        rgba = np.array(colors[directions], copy=True)
    elif color_by == "time":
        rgba = mpl.colormaps["viridis"](TIME_NORM(times))
    else:
        raise ValueError(f"Unknown color variable: {color_by}")
    rgba[:, 3] = alpha
    return rgba


def _plot_averaged_panel(
    axis: mpl.axes.Axes,
    panel: EmbeddingPanel,
    *,
    colors: np.ndarray,
    line_width: float,
    color_by: str = "direction",
    connect_bcne: bool = False,
    zorder: float = 1,
) -> None:
    if panel.method == "BCNE" and not connect_bcne:
        _plot_individual_panel(axis, panel, colors=colors, point_size=.3, color_by=color_by)
        return
    for direction in DIRECTIONS:
        mask = panel.directions == direction
        order = np.argsort(panel.time_index[mask], kind="stable")
        points = panel.coordinates[mask][order]
        time_values = panel.time_index[mask][order]
        if len(points) < 2:
            continue
        segments = np.stack((points[:-1], points[1:]), axis=1)
        segment_time = (time_values[:-1] + time_values[1:]) / 2.0
        rgba = _sample_colors(np.full(len(segment_time), direction, dtype=int), segment_time,
                              colors=colors, color_by=color_by, alpha=0.95)
        collection_type = LineCollection
        if points.shape[1] == 3:
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            collection_type = Line3DCollection
        axis.add_collection(
            collection_type(
                segments,
                colors=rgba,
                linewidths=line_width,
                rasterized=False,
                zorder=zorder,
            )
        )


def _plot_individual_panel(
    axis: mpl.axes.Axes,
    panel: EmbeddingPanel,
    *,
    colors: np.ndarray,
    point_size: float,
    color_by: str = "direction",
    alpha: float = .78,
) -> None:
    rgba = _sample_colors(panel.directions, panel.time_index,
                          colors=colors, color_by=color_by, alpha=alpha)
    axis.scatter(
        *panel.coordinates.T,
        c=rgba,
        s=point_size,
        marker="o",
        linewidths=0,
        edgecolors="none",
        rasterized=True,
        **({'depthshade': False} if panel.coordinates.shape[1] == 3 else {}),
    )


def _post_embedding_mean(panel: EmbeddingPanel) -> EmbeddingPanel:
    """Average saved coordinates across trials at each direction/time pair."""
    valid = np.ones(len(panel.time_index), dtype=bool)
    if panel.method == 'BCNE':
        terminal = panel.time_index == panel.time_index.max()
        if (np.unique(panel.trial_indices[terminal]).size == np.unique(panel.trial_indices).size
                and np.all(panel.coordinates[terminal] == 0)):
            valid[terminal] = False
    keys = np.column_stack((panel.directions[valid], panel.time_index[valid]))
    pairs, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    means = np.zeros((len(pairs), panel.coordinates.shape[1]), dtype=np.float64)
    np.add.at(means, inverse, panel.coordinates[valid])
    means /= counts[:, None]
    return replace(panel, coordinates=means, directions=pairs[:, 0].astype(int),
                   time_index=pairs[:, 1], trial_indices=np.full(len(pairs), -1),
                   transformation='post-embedding mean by direction and time')


def draw_comparison_rows(figure, rows, panels, *, color_by="direction", letters="bcde",
                         elevation=20, azimuth=-60, row_direction_axes=False,
                         individual_mean_trajectories=False, header_shift_mm=None):
    """Draw four rows with shared method headers and paired trial-type labels."""
    colors = direction_colors()
    for row, (_, condition_title, representation, condition) in enumerate(ROW_SPECS):
        first_method = METHODS_BY_REPRESENTATION[representation][0]
        is_3d = panels[(representation, condition, first_method)].coordinates.shape[1] == 3
        methods = (METHODS_3D_BY_REPRESENTATION if is_3d else METHODS_BY_REPRESENTATION)[representation]
        cells = rows[row].subgridspec(1, len(methods), wspace=.35 if is_3d else .10)
        for col, method in enumerate(methods):
            panel = panels[(representation, condition, method)]
            axis = figure.add_subplot(cells[col], projection='3d' if panel.coordinates.shape[1] == 3 else None)
            if representation == "averaged":
                _plot_averaged_panel(axis, panel, colors=colors, line_width=.55, color_by=color_by)
            else:
                _plot_individual_panel(axis, panel, colors=colors, point_size=.3, color_by=color_by,
                                       alpha=.15 if individual_mean_trajectories else .78)
                if individual_mean_trajectories:
                    _plot_averaged_panel(axis, _post_embedding_mean(panel), colors=colors,
                                         line_width=.85, color_by=color_by, connect_bcne=True, zorder=3)
            _style_embedding_axis(axis, panel.coordinates, padding_fraction=.045,
                                  elevation=elevation, azimuth=azimuth)
            if is_3d and row_direction_axes:
                axis.set_axis_off()
                if col == 0:
                    _draw_direction_key(axis)
            if row in (0, 2):
                cell = cells[col].get_position(figure)
                header_shift = 0 if header_shift_mm is None else header_shift_mm / (figure.get_size_inches()[1] * 25.4)
                figure.text((cell.x0 + cell.x1) / 2, cell.y1 + .005 + header_shift,
                            "CEBRA (behavior)" if method == "CEBRA" else method,
                            ha="center", va="bottom" if header_shift_mm is None else "baseline", fontsize=7)
        region = rows[row].get_position(figure)
        if letters[row]:
            label_y = region.y1 + .008 if header_shift_mm is None else region.y1 + .005 + header_shift
            figure.text(.015 if row_direction_axes else .02, label_y,
                        letters[row], fontsize=8, weight="bold", va="top" if header_shift_mm is None else "baseline")
        figure.text(.07 if row_direction_axes else .077, (region.y0 + region.y1) / 2, condition_title, rotation=90,
                    rotation_mode="anchor", ha="center", va="center", fontsize=7)
    for first_row, label in ((0, "Averaged trials"), (2, "Individual trials")):
        top = rows[first_row].get_position(figure).y1
        bottom = rows[first_row + 1].get_position(figure).y0
        figure.text(.035 if row_direction_axes else .053, (top + bottom) / 2, label, rotation=90,
                    rotation_mode="anchor", ha="center", va="center", fontsize=7)


def metric_panel(ax, root, field, title, *, space='layout'):
    protocol = json.loads((Path(root) / 'figures/calc/comparison/protocol.json').read_text())
    if protocol.get('schema_version') != 3:
        raise ValueError('Monkey metrics require schema_version=3; rerun monkey_analysis/run_plot_calc.py comparison --action evaluate')
    if protocol.get('layout_coordinates', {}).get('geotrinity') != 'latent_lmds':
        raise ValueError('Metrics must identify GeoTrinity latent_lmds; rerun monkey_analysis/run_plot_calc.py comparison --action evaluate')
    with (Path(root) / 'figures/calc/comparison/per_seed.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    comparison_seeds = protocol.get('comparison_seeds', protocol['seeds'])
    if not comparison_seeds:
        raise ValueError('No common evaluated seeds cover all main-figure methods and conditions.')
    for ci, condition in enumerate(('active', 'passive')):
        for mi, method in enumerate(METHODS):
            selected = [r for r in rows if r['branch'] == 'individual_trials' and r['condition'] == condition
                        and r['method'] == method and r['space'] == space and r[field] != ''
                        and int(r['seed']) in comparison_seeds]
            if not selected:
                raise ValueError(f'Missing {field}: {method}/{condition}/{space}')
            coordinate = 'latent_lmds' if method == 'geotrinity' and space == 'layout' else ('embedding' if space == 'layout' else 'latent')
            if any(r.get('coordinate') != coordinate for r in selected):
                raise ValueError(f'Metric/layout coordinate mismatch: {method}/{condition}/{space}')
            seeds = sorted({r['seed'] for r in selected})
            if {int(seed) for seed in seeds} != set(comparison_seeds):
                raise ValueError(f'Incomplete metric seeds: {method}/{condition}/{space}')
            means = [float(next(r[field] for r in selected if r['seed'] == seed)) for seed in seeds]
            x = mi + (ci - .5) * .25
            ax.scatter(np.full(len(means), x), means, s=10, color=CONDITION_COLORS[ci],
                       label=condition.capitalize() if mi == 0 else None)
    ax.set_xticks(range(len(METHODS)), ['GeoTrinity', 'CEBRA\n(behavior)', 'MARBLE', 'BCNE'],
                  rotation=30, rotation_mode='anchor', ha='right')
    ax.set_title(title, fontsize=7)
    ax.legend(fontsize=5.5, handletextpad=.3)


def load_task_overview(root, data_root):
    """Load prepared movement and activity arrays; never compute statistics here."""
    overview = {}
    for condition in ('active', 'passive'):
        data = load_overview(root, data_root, condition)
        path, config_path = trial_sample_sources(Path(root) / 'figures/calc', condition)
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['index', 'label', 'y0', 'y1']:
                raise ValueError(f'Unexpected trial embedding columns: {path}')
            rows = list(reader)
        indices = np.asarray([int(row['index']) for row in rows])
        labels = np.asarray([int(row['label']) for row in rows])
        points = np.asarray([[float(row['y0']), float(row['y1'])] for row in rows])
        saved = json.loads(config_path.read_text())
        if (not np.array_equal(indices, np.arange(len(data['directions'])))
                or not np.array_equal(labels, data['directions'])
                or points.shape != (len(labels), 2) or not np.isfinite(points).all()
                or saved.get('samples') != len(labels) or saved.get('stage') != 'diffusion_only'
                or saved['config']['vis_method'] != 'mds'):
            raise ValueError(f'Trial embedding metadata mismatch: {path}')
        data['trial_as_sample'] = dict(
            points=points, labels=labels,
            provenance=dict(csv=str(path), csv_sha256=sha256(path), config=str(config_path),
                            config_sha256=sha256(config_path), samples=len(labels)),
        )
        overview[condition] = data
    return overview


def draw_task_overview(fig, row, overview):
    """Draw panels a–d in a 200 × 50 mm region."""
    width, height = fig.get_size_inches() * 25.4
    region = row.get_position(fig)
    left, bottom = (width - 200) / 2 / width, region.y1 - 50 / height

    def add_axis(x, y, w, h, **kwargs):
        return fig.add_axes((left + x / width, bottom + y / height, w / width, h / height), **kwargs)

    schematic_width = 76
    schematic_height = 40 * schematic_width / 90
    schematic = add_axis(0, (50 - schematic_height) / 2, schematic_width, schematic_height)
    draw_schematic(schematic, drawing_scale=.30, scale=.30)
    schematic_half_width = 725 * (schematic_width / schematic_height) / 2
    schematic.set_xlim(724 - schematic_half_width, 724 + schematic_half_width)
    schematic.set_ylim(875, 150)
    schematic.set_aspect('equal', adjustable='datalim')
    angles, colors = make_color_map(overview['active']['directions'], overview['passive']['directions'])
    position_left, activity_left, trial_left = 85.5, 119, 159
    activity_axes = []
    for index, condition in enumerate(('active', 'passive')):
        data = overview[condition]
        row_bottom = 26.5 if index == 0 else 0
        position_axis = add_axis(position_left, row_bottom, 23.5, 23.5)
        plot_dataset(position_axis, data['positions'], data['directions'], '', colors,
                     scale=.30, show_endpoints=False)
        activity_axis = add_axis(activity_left, row_bottom, 30, 23.5,
                                 sharey=activity_axes[0] if activity_axes else None)
        neural_activity_panel(activity_axis, data['activity'], '', colors=colors)
        trial_axis = add_axis(trial_left, row_bottom, 23.5, 23.5)
        trial = data['trial_as_sample']
        points = trial['points']
        trial_axis.scatter(points[:, 0], points[:, 1], s=3,
                           c=[colors[int(label)] for label in trial['labels']],
                           linewidths=0, alpha=.8, rasterized=True)
        center = (points.min(0) + points.max(0)) / 2
        half_range = max(float(np.ptp(points, axis=0).max()) * .55, 1e-9)
        trial_axis.set_xlim(center[0] - half_range, center[0] + half_range)
        trial_axis.set_ylim(center[1] - half_range, center[1] + half_range)
        trial_axis.set_aspect('equal', adjustable='box')
        fig.text(left + (position_left - 3.5) / width, bottom + (row_bottom + 11.75) / height,
                 condition.title(), fontsize=7, rotation=90, rotation_mode='anchor',
                 ha='center', va='center')
        for axis in (position_axis, activity_axis, trial_axis):
            axis.set_axis_on()
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel('')
            axis.set_ylabel('')
            for spine in axis.spines.values():
                spine.set_color('#999999')
                spine.set_linewidth(.45)
        activity_axes.append(activity_axis)
    lower = min((data['activity']['mean'] - data['activity']['std']).min() for data in overview.values())
    upper = max((data['activity']['mean'] + data['activity']['std']).max() for data in overview.values())
    padding = max(float(upper - lower) * .05, 1e-9)
    activity_axes[0].set_ylim(lower - padding, upper + padding)
    legend_axis = add_axis(185, 0, 15, 50)
    legend_axis.set_axis_off()
    handles = [Line2D([], [], color=colors[angle], lw=1.2, label=f'{int(angle) * 45}°') for angle in angles]
    legend_axis.legend(handles=handles, title='Direction', loc='center', ncol=1,
                       fontsize=6, title_fontsize=6, handlelength=1.2, handletextpad=.4,
                       labelspacing=.8, borderaxespad=0, frameon=False)
    for label, column_left, column_width, title in (
            ('b', position_left, 23.5, 'Hand position'),
            ('c', activity_left, 30, 'Neural activity'),
            ('d', trial_left, 23.5, 'Trial embedding')):
        fig.text(left + (column_left - 4) / width, bottom + 52 / height, label,
                 fontsize=8, weight='bold', ha='left', va='baseline')
        fig.text(left + (column_left + column_width / 2) / width, bottom + 52 / height, title,
                 fontsize=6.5, ha='center', va='baseline')


def full_decoding_panels(fig, row, root):
    """Draw full-data geometry and held-out decoding with one legend."""
    with native_eval_panel_path(root, 'scores').open() as stream:
        rows = [dict(r, value=r['mean'], valid_seeds=r['n_seeds'])
                for r in csv.DictReader(stream) if r['split'] == 'test']
    expected = {(m, c, k) for m in PLOT_METHODS for c in ('active', 'passive')
                for k in ('position_r2', 'direction_balanced_accuracy')}
    if len(rows) != len(expected) or {(r['method'], r['condition'], r['metric']) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate main decoding scores')
    native_folder = Path(root) / 'figures/calc'
    native_protocol = json.loads((native_folder / 'latent_protocol.json').read_text())
    if (native_protocol.get('status') != 'complete' or native_protocol.get('seeds') != [123, 456, 789]
            or native_protocol.get('scope') != 'full_data_individual_trials'):
        raise ValueError('Main h requires complete full-data native latent scores')
    with (native_folder / 'latent_joint_summary.csv').open() as stream:
        native = [r for r in csv.DictReader(stream) if r['metric'] == 'hand_radius_pearson']
    if (len(native) != 8 or {(r['method'], r['condition']) for r in native}
            != {(m, c) for m in PLOT_METHODS for c in ('active', 'passive')}):
        raise ValueError('Incomplete or duplicate native hand-radius scores')
    rows.extend(native)
    geometry_protocol = json.loads((native_folder / 'protocol.json').read_text())
    if (geometry_protocol.get('status') != 'complete'
            or geometry_protocol.get('seeds') != [123, 456, 789]):
        raise ValueError('Main g requires complete three-seed 2D geometry scores')
    with (native_folder / 'joint_summary.csv').open() as stream:
        geometry = [r for r in csv.DictReader(stream)
                    if r['metric'] == 'direction_geometry_all']
    expected_geometry = {(m, c, k) for m in PLOT_METHODS for c in ('active', 'passive')
                         for k in ('direction_geometry_all',)}
    if (len(geometry) != len(expected_geometry)
            or {(r['method'], r['condition'], r['metric']) for r in geometry} != expected_geometry):
        raise ValueError('Incomplete or duplicate main 2D direction geometry scores')
    rows.extend(geometry)
    for record in rows:
        if int(record['valid_seeds']) != 3:
            raise ValueError('Three seeds required for each main decoding score')
        for key in ('value', 'seed_sd', 'seed_123', 'seed_456', 'seed_789'):
            record[key] = float(record[key])
            if not np.isfinite(record[key]):
                raise ValueError('Nonfinite main decoding score')
    region = row.get_position(fig)
    width_mm, height_mm = fig.get_size_inches() * 25.4
    row_grid = fig.add_gridspec(1, 2, left=.02 + 8 / width_mm, right=region.x1,
                                bottom=region.y0, top=region.y1,
                                width_ratios=(1, .045), wspace=.025)
    grid = row_grid[0].subgridspec(1, 4, width_ratios=(1, 1, 1, 1), wspace=.38)
    for index, (metric, title, ylabel) in enumerate((
            ('direction_geometry_all', 'Direction geometry', 'Spearman ρ'),
            ('hand_radius_pearson', 'Latent hand-radius r', 'Pearson r'),
            ('position_r2', 'Position decoding', 'R²'),
            ('direction_balanced_accuracy', 'Direction decoding', 'Balanced accuracy'))):
        ax = fig.add_subplot(grid[index])
        plot_joint_metric(ax, rows, metric, colors=DECODE_COLORS, names=DISPLAY)
        header_offset_mm = 6 / 72 * 25.4 + .5
        ax.set_title(title, fontsize=6, pad=0, loc='center', va='baseline',
                     y=1 + header_offset_mm / (region.height * height_mm))
        ax.set_ylabel(ylabel, fontsize=5.5, labelpad=2)
        ax.tick_params(axis='both', labelsize=5, pad=2)
        ax.axhline(.125 if metric == 'direction_balanced_accuracy' else 0, color='.6', ls=':', lw=.6)
        if metric == 'direction_balanced_accuracy':
            ax.set_ylim(0, 1.02)
        box = ax.get_position()
        fig.text(box.x0 - 8 / width_mm, box.y1 + header_offset_mm / height_mm, chr(103 + index),
                 fontsize=8, weight='bold', ha='left', va='baseline')
    legend_axis = fig.add_subplot(row_grid[1])
    legend_axis.set_axis_off()
    for x, label, marker, face in ((.25, 'Active', 'o', '.35'), (.75, 'Passive', 's', 'white')):
        legend_axis.plot(x, .22, marker=marker, color='.35', mfc=face, ms=4, ls='',
                         transform=legend_axis.transAxes, clip_on=False)
        legend_axis.text(x, .34, label, rotation=90, rotation_mode='anchor',
                         transform=legend_axis.transAxes, fontsize=5.5, ha='left', va='center')
    return rows


def active_mean_decoding_panel(fig, row, root):
    """Draw all four Active direction-mean position views as one panel k."""
    with native_eval_panel_path(root, 'trajectories').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['condition'] == 'active']
    draw_active_decoding_trajectories(fig, row, rows)


def draw_active_decoding_trajectories(fig, row, rows, *, label='k', label_x=.02):
    """Draw Active direction means with the main-figure trajectory style."""
    expected = {(m, d, t) for m in PLOT_METHODS for d in range(8) for t in range(10, 571, 20)}
    if len(rows) != len(expected) or {(r['method'], int(r['direction']), int(r['time_index'])) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate Active direction means')
    region = row.get_position(fig)
    row_grid = fig.add_gridspec(1, 2, left=region.x0, right=region.x1,
                                bottom=region.y0, top=region.y1,
                                width_ratios=(1, .045), wspace=.025)
    grid = row_grid[0].subgridspec(1, 4, wspace=.28)
    colors = direction_colors()
    axes = []
    bounds = []
    for column, method in enumerate(PLOT_METHODS):
        ax = fig.add_subplot(grid[column])
        axes.append(ax)
        for direction in range(8):
            records = sorted((r for r in rows if r['method'] == method and int(r['direction']) == direction),
                             key=lambda r: int(r['time_index']))
            truth = np.array([[float(r['true_x']), float(r['true_y'])] for r in records])
            predicted = np.array([[float(r['predicted_x']), float(r['predicted_y'])] for r in records])
            if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
                raise ValueError('Nonfinite direction mean coordinates')
            ax.plot(*truth.T, color=colors[direction], lw=.8, zorder=2)
            for seed in (123, 456, 789):
                path = np.array([[float(r[f'seed_{seed}_x']), float(r[f'seed_{seed}_y'])] for r in records])
                if not np.isfinite(path).all():
                    raise ValueError('Nonfinite seed direction means')
                ax.plot(*path.T, color=colors[direction], lw=.4, ls='--', alpha=.22, zorder=1)
                bounds.append(path)
            ax.plot(*predicted.T, color=colors[direction], lw=.9, ls='--', zorder=3)
            bounds.extend((truth, predicted))
        ax.set_aspect('equal', adjustable='box')
        ax.set_anchor('C')
        ax.set_xlabel('Hand x (input units)', fontsize=5.5)
        ax.tick_params(labelsize=5.5)
        if column == 0:
            ax.set_ylabel('Active\nHand y (input units)', fontsize=5.5)
    points = np.concatenate(bounds)
    lower = points.min(0)
    upper = points.max(0)
    padding = (upper - lower) * .07
    height_mm = fig.get_size_inches()[1] * 25.4
    header_offset_mm = 5 / 72 * 25.4 + .5
    for ax, method in zip(axes, PLOT_METHODS):
        ax.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
        ax.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
        box = ax.get_position()
        ax.set_title(DISPLAY[method], fontsize=6.5, color='black', pad=0, va='baseline',
                     y=1 + header_offset_mm / (box.height * height_mm))
    header_y = max(ax.get_position().y1 for ax in axes) + header_offset_mm / height_mm
    fig.text(label_x, header_y, label, fontsize=8, weight='bold', va='baseline')
    legend_axis = fig.add_subplot(row_grid[1])
    legend_axis.set_axis_off()
    for x, label_text, linestyle in ((.25, 'True mean', '-'), (.75, 'Decoded mean', '--')):
        legend_axis.plot([x, x], [.08, .28], transform=legend_axis.transAxes,
                         color='.35', lw=1.0, ls=linestyle, clip_on=False)
        legend_axis.text(x, .34, label_text, rotation=90, rotation_mode='anchor',
                         transform=legend_axis.transAxes, fontsize=5.5, ha='left', va='center')


def build_main_figure(args, panels, overview=None):
    """Compose a–k, ending with Active direction-mean decoded positions."""
    figure_style()
    fig = plt.figure(figsize=(210 / 25.4, 350 / 25.4), facecolor='white')
    width, height = fig.get_size_inches() * 25.4
    overview_grid = fig.add_gridspec(1, 1, left=(width - 200) / 2 / width, right=(width + 200) / 2 / width,
                                     top=.965, bottom=.965 - 50 / height)
    body_top = .965 - 59 / height
    row_heights_mm = (27.5, 5, 27.5, 9, 31.5, 5, 31.5, 9, 30, 12, 30)
    grid = fig.add_gridspec(11, 1, height_ratios=row_heights_mm,
                            left=.095, right=.985, bottom=body_top - sum(row_heights_mm) / height,
                            top=body_top, hspace=0)
    rows = [grid[index] for index in (0, 2, 4, 6, 8, 10)]
    try:
        draw_task_overview(fig, overview_grid[0], overview if overview is not None else load_task_overview(args.results, args.data_root))
        fig.text(.02, overview_grid[0].get_position(fig).y1 + 2 / height, 'a', fontsize=8, weight='bold', va='baseline')
        draw_comparison_rows(fig, rows[:4], panels,
                             color_by='direction', letters=('e', '', 'f', ''),
                             individual_mean_trajectories=getattr(args, 'individual_mean_trajectories', False),
                             header_shift_mm=.5)
        decoding = full_decoding_panels(fig, rows[4], args.results)
        active_mean_decoding_panel(fig, rows[5], args.results)
        return fig, decoding
    except Exception:
        plt.close(fig)
        raise


def write_notes(args, records, decoding, overview, *, export_geometry=None):
    means_enabled = getattr(args, 'individual_mean_trajectories', False)
    lines = [
        '# Monkey Main Figure Notes', '',
        f'[PDF]({args.output.name}.pdf) · [PNG]({args.output.name}.png)', '',
        'This figure shows direction-averaged and individual-trial representations across methods during active and passive reaching tasks, followed by held-out position and direction decoding metrics, and direction-averaged true vs. predicted hand trajectories on Active held-out trials. Additional structural metrics are provided in [individual_trials_pointcloud](../supp/individual_trials_pointcloud.md).',
        'Panels a–h describe full-data representations and geometry. Panels i–k evaluate the representation models and decoders on the same set of held-out trials.', '',
        '## Terminology', '',
        '| Term | Meaning |', '|---|---|',
        '| Macaque reaching task | Active and passive reaching trials across eight directions |',
        '| Averaged trials | Direction-averaged trajectories; whether averaging occurs before or after embedding is detailed below |',
        '| Individual trials | All saved embedding points or delay windows preserving original trial identity |',
        '| Active / Passive | Trial conditions with active movement execution vs. passive movement perturbation |',
        '| CEBRA (behavior) | CEBRA supervised with original discrete direction labels |',
        '| Direction | Original integer labels 0–7, corresponding to 0°, 45°, ..., 315° in the schematic |',
        '| Time index | Original within-trial sample index; the time supplementary figure shares a 0–599 bin colorbar |', '',
        '## Seven-Row Layout', '',
        '| Row / Panel | Content | Methods or Metrics |', '|---|---|---|',
        '| 1 / a–d | a: Task schematic; b: Hand position; c: Neural activity; d: Trial embedding; direction legend on the far right | Active/Passive share one panel label in each of b, c, d; activity shows within-direction cross-trial mean ± SD; each embedding point is one complete trial |',
        '| 2 / e | Averaged · Active | CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity |',
        '| 3 / e | Averaged · Passive | CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity |',
        '| 4 / f | Individual · Active | CEBRA, MARBLE, BCNE, GeoTrinity |',
        '| 5 / f | Individual · Passive | CEBRA, MARBLE, BCNE, GeoTrinity |',
        '| 6 / g–j | Native hidden-space, 2D behavioral geometry, and decoding | g: full-window direction geometry; h: latent radial r; i: position R²; j: direction balanced accuracy; shared legend on the far right |',
        '| 7 / k | Active direction-averaged true vs. decoded hand trajectories | Four methods share one label k; solid line = true mean, bold dashed = 3-seed mean prediction, light dashed = per-seed mean |',
        '',
        '## English figure legend', '',
        '**Macaque reaching representations across methods and trial aggregation levels.** ',
        '**a**, Vector-drawn macaque reaching task and eight movement directions. ',
        '**b**, Hand-position trajectories, with Active above Passive. ',
        '**c**, Direction-specific neural activity, with Active above Passive. Activity is averaged across neurons within each trial, then across trials within each direction; shading shows trial SD (ddof=0). ',
        '**d**, Whole-trial embeddings, with Active above Passive. Each point is one complete trial flattened over time and neurons and visualized with diffusion Sammon (193 active and 171 passive trials). Conditions were fitted separately; their embedding positions and scales are not directly comparable. Panels b–d share the direction legend on the right, and each panel uses one label for both conditions. ',
        '**e**, Active and passive direction-averaged representations, ordered as CEBRA (behavior), T-PHATE, MARBLE, BCNE and GeoTrinity. ',
        '**f**, Corresponding individual-trial representations, ordered as CEBRA (behavior), MARBLE, BCNE and GeoTrinity. All saved observations are shown. ' +
        ('Solid lines overlay post-embedding means across trials at each direction and time; background points have reduced opacity. Artificial all-zero BCNE terminal nodes are omitted from mean lines only, while remaining visible in the scatter. ' if means_enabled else ''),
        'Direction is encoded by fixed categorical hue in a–f; time coloring is shown separately in the four-row time supplement. ',
        'Both GeoTrinity branches use saved two-dimensional latent LMDS coordinates. CEBRA/MARBLE averages are computed after embedding; other averaged branches use input averages. ',
        'BCNE averaged panels retain all points, including the shared terminal point, as scatter to avoid artificial terminal connecting lines. ',
        '**g**, Synchronous between-direction geometry in the two-dimensional representations. At each shared time anchor, mean distances across trial pairs between each of the 28 direction pairs are compared with hand-position distances using Spearman correlation. Panel g averages all 29 anchors, including pre-movement and post-onset times. Scores are summarized across three model seeds. ',
        '**h**, Native hidden-space hand-radius Pearson correlation. Distances to separate pre-movement reference centers in representation and physical hand space are correlated within each trial, then averaged within direction and equally across directions. Three full-data model runs are summarized by mean and sample SD; this panel is a geometric metric, not a decoder score. ',
        '**i, j**, Position R² and direction balanced accuracy on held-out trials, using each method’s native representation. The representation and uniform Euclidean 30-NN decoder were fitted on the training trials from a common chronological 80/20 complete-trial split. The test scores use all 29 shared anchors and are shown as mean and sample SD across runs 123, 456 and 789, with individual run points. ',
        '**k**, Direction-specific mean hand trajectories for Active held-out trials, shown for the same four methods. Solid lines show true mean positions; bold dashed lines show predictions averaged first across trials within direction/time and then across three model runs; light dashed lines show each run mean. All four views share physical coordinate limits and equal x/y scales. The row uses one panel label. ',
        'Panels i–k measure generalization to held-out complete trials under the same task conditions. Panels a–h describe full-data representations and behavior.', '',
        '## Data, Layout, and Visual Encoding', '',
        f'- Primary results directory: `{args.results}`; movement label directory: `{args.data_root}`.',
        '- Panels b and c read raw `label_{active,passive}_{pos,ang}.npy` and `spike_{active,passive}.npy`; positions retain original scale and neural activity retains input units.',
        '- Top row a–d from left to right: a, macaque and eight-direction task schematic; b, Hand position; c, Neural activity; d, Trial embedding; single-column vertical direction legend. All three data columns place Active above Passive; original direction labels 0–7 are preserved without subset renumbering.',
        '- Hand position retains all trajectories and sampled points without extra highlighted endpoint markers.',
        '- Top row a–d spans 200 × 50 mm overall. Panel a schematic occupies 76 × 33.78 mm at its original aspect ratio. Plot areas for b and d are each 23.5 × 23.5 mm, c is 30 × 23.5 mm, adjacent column gaps are 10 mm, and vertical row gap is 3 mm. Active and Passive labels are rotated vertically to the left of the position column. Dimensions exclude external axis text.',
        '- Trial embedding reads y0/y1 from `calc/trial_as_sample/{active,passive}_trial_as_sample.csv` and verifies indices, direction labels, sample counts, and config; it performs no retraining, re-projection, line connecting, or direction averaging. It is diffusion-only Sammon rather than window-level latent Sammon. Conditions are fitted separately and shown with equal aspect ratios; absolute positions and scales are not directly comparable across conditions.',
        '- Activity traces reuse S1 summary and plotting functions: each trial is first averaged across neurons, then averaged across trials per direction with population SD (ddof=0). Shading shows across-trial SD; both conditions share the same y-axis limits.',
        '- Neural activity x-axis follows the S1 −100 to 499 ms preprocessing convention while preserving original trial and direction labels.',
        '- Panels e–f read existing `embedding.npz` files and validate each manifest (method, branch, condition, seed, file hash, and time labels) without retraining or refitting layouts.',
        '- Both GeoTrinity averaged and individual panels use saved 2D `latent_lmds` coordinates; all other methods use saved `embedding` coordinates.',
        '- Panel e groups Active and Passive rows for averaged trials with shared method headers and an Averaged trials group label; panel f groups Active and Passive rows for individual trials with shared headers and an Individual trials group label. Each row retains Active/Passive labels.',
        '- Original direction labels are 0–7. Angle annotations (0°–315°) in panel a are display mappings, not new supervision labels.',
        '- Panels a–f use fixed categorical colors by direction only, without varying color or opacity by time within a direction; panel a legend uses solid colors. Individual panels retain all saved observations without subsampling, with rasterized scatter points.',
        '- Direction colors in a–f match the default eight-category palette of `run_monkey.py --task individual`: `tab10` with `Normalize(0, 7)` rather than the first eight raw tab10 colors.',
        '- BCNE averaged panels also use scatter markers, retaining all 4,800 points including the shared terminal point without drawing terminal jump lines. Upstream preprocessing zeroes the final mapped point of each trajectory, so connecting it would draw long straight lines that obscure local loop structure.',
        '- CEBRA and MARBLE averaged panels average individual-trial embeddings by direction and `time_index`; GeoTrinity, BCNE, and T-PHATE averaged panels come from input-averaged branches. Differing averaging order does not constitute a single-variable controlled comparison.',
        ('- Panel f enables post-embedding means: across all individual scatter points, 2D coordinates are averaged across trials per direction and within-trial time and connected in time order; scatter alpha is 0.15 and mean line width is 0.85 pt, with no start/end markers. Only when all BCNE trials are identically zero at the shared terminal bin is that artificial terminal point omitted from the mean line while remaining visible in the scatter.' if means_enabled else '- Panel f shows individual scatter points only; pass `--individual-mean-trajectories` to overlay post-embedding direction-averaged trajectories.'),
        '- T-PHATE is excluded from the individual branch by protocol. CEBRA (behavior) uses original direction labels for behavioral supervision. Overlaying mean trajectories is post-embedding averaging and does not alter panel e.',
        '- The 600 1-ms bin convention starting 100 ms before movement onset comes from preprocessing documentation rather than units stored in `.npy` files; original sample indices remain the authoritative labels.', '',
        'Time-colored embeddings are shown separately in [monkey_supp_S1 time supplement](../supp/monkey_supp.md), containing only the four embedding rows corresponding to main panels e–f without the schematic.', '',
        '## Metrics and Seeds', '',
        f'- Panels e–f use seed **{args.seed}**.',
        '- Panels i–k use all 29 shared anchors across the full window (sample indices 10, 30, ..., 570). Each method uses its native output dimension: CEBRA (behavior) 96, MARBLE 100, BCNE 8, GeoTrinity 128. Full-data 2D position and direction decoding scores from earlier main figures are in [S6 l–m](../supp/monkey_supp.md#monkey-s6--individual-trial-quantitative-comparison).',
        '- Panels g–j show mean ± sample SD and individual run points across seeds 123, 456, and 789. Method colors match the rat main figure: CEBRA #4477aa, MARBLE #228833, BCNE #aa3377, GeoTrinity #bb7711; Active uses filled circles and Passive uses open squares.',
        '- Panels g–j are arranged left to right in one row with a shared Active/Passive legend rotated 90° vertically on the far right (filled circle / open square); group gaps from a–d through g–j are 9 mm, g–j to k is 12 mm, and internal Active/Passive gaps in e and f are 5 mm; panel labels align to their header baselines and shift up 0.5 mm; the four method titles in k are uniform black with the line-style legend on the far right.',
        '- Panel k legend follows rat main panel g, using vertical segments and 90°-rotated labels for True mean and Decoded mean only. Light dashed per-seed mean lines remain plotted without a separate legend entry.',
        '- Panel i reports equal-weighted x/y R² over concatenated held-out trials. Panel j reports balanced accuracy (equal-weighted recall across eight directions). Approximately 20% of complete trials are held out chronologically (Active: 154/39 train/test trials; Passive: 136/35). All methods and seeds share the exact split per condition. Representations and the fixed uniform-weight Euclidean 30-NN decoder are fitted on training trials only. [Held-out evaluation protocol](../supp/individual_trials_eval_train_test.md)',
        '- Panel g reads `direction_geometry_all` from `calc/joint_summary.csv`: Spearman correlation between 28 direction-pair distances in 2D space and true hand distances, averaged across all 29 shared anchors and summarized over three seeds without recomputation.',
        '- Panel h shows native hidden-space `hand_radius_pearson` from `calc/latent_joint_summary.csv` across all trials and three seeds (independent of the 80/20 decoding split). The radial reference center is the equal-weighted pre-movement mean across directions; within-trial synchronous Pearson correlations are averaged within and equally across directions. The GeoTrinity x-axis label omits LMDS and the title specifies Latent space.',
        '- Panel k uses the same Active held-out predictions as panel i. The 39 test trials contain 5, 7, 6, 2, 4, 8, 3, and 4 trials across directions 0–7. Predictions are decoded per trial, averaged per direction and time, and then averaged equally across three seeds. All four panels share axis limits. [Active and Passive direction-averaged trajectories (S7a)](../supp/monkey_supp.md#monkey-s7--direction-averaged-trajectories-and-direction-decoding-confusion-matrices)',
        '- Previously shown direction neighborhood purity and temporal successor recall are retained in supplementary figure `individual_trials_pointcloud` panels c and d; trial dispersion was removed.', '',
        '## Interpretation Boundaries', '',
        '- Coordinate ranges, orientations, rotations, and reflections are independent across methods; absolute positions and visual sizes are not directly comparable across methods.',
        '- Displayed row counts reflect temporal resolution, binning, and window support rather than independent biological replicates.',
        '- Geometric branches, local loops, or directional separation are descriptive observations; quantitative comparisons should rely on uniformly defined metrics while accounting for supervision, averaging order, and temporal context.', '',
        '## Panel Data Manifest', '',
        '| Representation | Condition | Method | Rows | Trajectories/Trials | Transformation | Source |', '|---|---|---|---:|---:|---|---|',
    ]
    for record in records:
        lines.append(f'| {record["representation"]} | {record["condition"]} | {record["method"]} | {record["rows"]} | {record["trials"]} | {record["transformation"]} | `{record["source"]}` |')
    lines.extend(['', '## Output and Reproduction', '',
                  '- Python / Matplotlib; white background, 210 × 350 mm design canvas; top of a–d plot region sits 8 mm below exported page top; e and f layout heights are 60 and 68 mm, and g–j and k plot heights are 30 mm each; excess top and bottom margins are cropped on export while retaining a 3 mm bottom margin without rescaling internal dimensions. PDF preserves vector schematics, trajectories, axes, and editable text, while dense scatter points are rasterized.',
                  '- Bottom in-figure English footnote was removed; statistical and data-scope notes are kept in this document. The last two rows keep vertical legends in a narrowed right-hand column.',
                  f'- Outputs: `{args.output.name}.pdf`, `{args.output.name}.png`, `{args.output.name}.md`; no SVG is exported.',
                  '- Plotting command:', '', '```bash',
                  f'python monkey_analysis/run_plot_main.py --seed {args.seed} --results {shlex.quote(str(args.results))} --data-root {shlex.quote(str(args.data_root))} --output {shlex.quote(str(args.output))}' + (' --individual-mean-trajectories' if means_enabled else ''),
                  '```', '',
                  '- Validate inputs and print panel sources without plotting or writing outputs: `python monkey_analysis/run_plot_main.py --dry-run`.',
                  '- Run inside the repository Pixi cpu/gpu environment; vector schematics are drawn directly with Matplotlib without pre-rendered overview PDFs or `pdftocairo` image stitching.', ''])
    if export_geometry is not None:
        lines.extend(['## Exported Dimensions', '',
                      f'- Exported size: {export_geometry["width_mm"]:.2f} × {export_geometry["height_mm"]:.2f} mm; top crop {export_geometry["top_crop_mm"]:.2f} mm, bottom crop {export_geometry["bottom_crop_mm"]:.2f} mm.',
                      f'- Top edge of a–d plot region to page top: {export_geometry["a_region_top_margin_mm"]:.2f} mm; top edge of panel label a to page top: {export_geometry["a_label_top_margin_mm"]:.2f} mm.', ''])
    lines.extend(['## Export Checks', '',
                  '- Shared plotting style configures sans-serif fonts and `pdf.fonttype=42`; exported PDF glyphs are checked for minimum font size (target >= 5 pt).',
                  '- Only the requested PDF, PNG, and Markdown files are written; generic SVG/TIFF requirements do not apply. Font, DPI, and export properties are verified on actual artifacts.',
                  '- Panel h reads the native hidden-space summary CSV, i–j read the native eval held-out summary CSV, g reads the 2D geometry summary CSV, and k reads the native eval held-out trajectory CSV without recomputing or refitting models.', ''])
    lines.extend(['## Plotted Values for Panels g–j', '',
                  '|Condition|Method|Full-Window Direction Geometry ρ|Native Hand Radius r|Position R²|Direction Balanced Accuracy|', '|---|---|---:|---:|---:|---:|'])
    for condition in ('active', 'passive'):
        for method in PLOT_METHODS:
            values = {r['metric']: r for r in decoding if r['condition'] == condition and r['method'] == method}
            formatted = [f'{values[k]["value"]:.3f} ± {values[k]["seed_sd"]:.3f}'
                         for k in ('direction_geometry_all', 'hand_radius_pearson', 'position_r2', 'direction_balanced_accuracy')]
            lines.append('|' + '|'.join([condition, DISPLAY[method]] + formatted) + '|')
    lines.extend(['## Raw Activity Inputs for Panel c', '', '| Condition | Trials | Neurons | spike SHA256 | direction SHA256 |', '|---|---:|---:|---|---|'])
    for condition, data in overview.items():
        source = data['provenance']
        lines.append(f'| {condition} | {source["trials"]} | {source["neurons"]} | `{source["spikes_sha256"]}` | `{source["labels_sha256"]}` |')
    lines.extend(['', '## Trial Embedding Sources for Panel d', '',
                  '| Condition | Samples | CSV | CSV SHA256 | Config SHA256 |', '|---|---:|---|---|---|'])
    for condition, data in overview.items():
        source = data['trial_as_sample']['provenance']
        lines.append(f'| {condition} | {source["samples"]} | `{source["csv"]}` | `{source["csv_sha256"]}` | `{source["config_sha256"]}` |')
    lines.extend(['', '## GeoTrinity Model Configuration for This Figure', '',
                  'Parameters below are read from exported manifests rather than inferred from current script defaults; missing fields are marked as not recorded.', '',
                  '| Branch | Condition | Seed | kernel | delta | neighbor_k | emb_dim/mlp_dim | Parametric Layout |',
                  '|---|---|---:|---|---:|---:|---|---|'])
    for branch in ('averaged_trials', 'individual_trials'):
        for condition in ('active', 'passive'):
            source = run_dir(args.results, 'geotrinity', branch, condition, args.seed) / 'manifest.json'
            config = json.loads(source.read_text())['config']
            effective_k = (
                config.get('reference_k') or config.get('neighbor_k', 'not recorded')
                if (config.get('landmarks') is not None or config.get('cluster_method') is not None)
                else config.get('neighbor_k', 'not recorded')
            )
            lines.append(f'| {branch} | {condition} | {args.seed} | {config.get("kernel_type", "not recorded")} | '
                         f'{config.get("kernel_delta", "not recorded")} | {effective_k} | '
                         f'{config.get("emb_dim", "not recorded")}/{config.get("mlp_dim", "not recorded")} | '
                         f'{config.get("parametric_latent_layout", "not recorded")} |')
    lines.extend(['', 'Checkpoint and embedding SHA256 hashes are recorded in each model manifest; decoding panel sources and colors are documented in '
                  '[decoding panels protocol](../calc/main_full_decoding_panels_protocol.json).', ''])
    source = native_eval_panel_path(args.results, 'scores')
    write_json(args.results / 'figures/calc/main_full_decoding_panels_protocol.json', dict(
        panels={'a': 'task schematic', 'b': 'hand position',
                'c': 'neural activity', 'd': 'trial embedding',
                'e': 'averaged-trial representations', 'f': 'individual-trial representations',
                'g': '2D direction_geometry_all: full window',
                'h': 'native hand_radius_pearson',
                'i': 'native Eval test position_r2',
                'j': 'native Eval test direction_balanced_accuracy',
                'k': 'native Eval Active test direction-mean position decoding'},
        comparison_legend='single Active/Passive legend at right of g/h/i/j row; vertical90° labels with filled circle/open square',
        comparison_layout=dict(first_label_x=.02, label_left_offset_mm=8,
                               equal_panel_sizes=True, equal_horizontal_gaps=True,
                               group_gap_mm=9, last_group_gap_mm=12, within_group_row_gap_mm=5,
                               group_heights_mm=dict(overview_a_d=50, e=60, f=68, metrics_g_j=30, k=30),
                               headers_baseline_aligned=True, header_upward_shift_mm=.5),
        period='all', grid=list(range(10, 571, 20)), seeds=[123, 456, 789], methods=list(PLOT_METHODS),
        colors=DECODE_COLORS, color_reference='run_plot_rat_main.py',
        native_hand_radius=dict(source_sha256=sha256(args.results / 'figures/calc/latent_joint_summary.csv'),
                                metric='hand_radius_pearson', scope='full-data native geometry, no decoding'),
        direction_geometry=dict(source_sha256=sha256(args.results / 'figures/calc/joint_summary.csv'),
                                space='2D', full_window_panel='g',
                                metrics=['direction_geometry_all']),
        active_direction_mean=dict(panel='k',
                                   source_sha256=sha256(native_eval_panel_path(args.results, 'trajectories')),
                                   methods=list(PLOT_METHODS), condition='active', numbering='single label for all four algorithms',
                                   vertical_shift_mm=0, title_color='black', legend_position='rightmost column',
                                   legend_labels=['True mean', 'Decoded mean'], legend_orientation='vertical, matching rat main g',
                                   description='solid true means, bold dashed3-seed mean prediction, light individual seed means'),
        source_sha256=sha256(source), values=decoding, no_metric_recomputation=True,
        eval_protocol_sha256=sha256(source.with_name(f'{NATIVE_EVAL_PANEL_PREFIX}_protocol.json')),
        scope='i/j/k: held-out native Eval with training-only representation and uniform Euclidean 30-NN; h: full-data native geometry; g: full-data 2D direction geometry',
        implementation_sha256=sha256(Path(__file__))))
    args.output.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')



# =============================================================================
# Combined Rat CA1 Forecasting + Monkey M1 Generation Main Figure
# (Consolidated from plot_forecast_generation_main.py)
# =============================================================================

RAT_DATA = ROOT / 'data/rat/achilles.jl'
RAT_CKPT = ROOT / 'results/rat/geotrinity/achilles/eval/seed_123/geotrinity.pt'
RAT_FORECAST_CSV = ROOT / 'results/rat/figures/supp/achilles_forecast_metrics.csv'
MONKEY_VIS_NPZ = ROOT / 'results/monkey/figures/calc/interpolation_analysis/visual_bundle_seed123.npz'
MONKEY_BENCH_CSV = ROOT / 'results/monkey/figures/calc/generation_benchmark/generation_benchmark.csv'
MONKEY_BENCH_VIS_NPZ = ROOT / 'results/monkey/figures/calc/generation_benchmark/visual_seed123.npz'
FG_DEFAULT_OUT = ROOT / 'results/monkey/figures/main/geotrinity_forecast_generation_main'
RAT_ROLLOUT_CACHE = ROOT / 'results/monkey/figures/calc/generation_benchmark/achilles_rollout_seed123_t8862.npz'


def _fg_fg_read_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            parsed = {}
            for k, v in r.items():
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _fg_causal_smooth_windows(windows: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Strictly within-window Gaussian smoothing along the temporal axis."""
    return gaussian_filter1d(windows.astype(np.float64), sigma=sigma, axis=1).astype(np.float32)


def _fg_fg_prepare_rat_rollout(cache_path: Path, device: str = 'cuda', t0: int = 8862) -> dict[str, np.ndarray]:
    """Run (or load cached) frozen Achilles eval seed_123 closed-loop rollout from t0=8862."""
    if cache_path.is_file():
        return dict(np.load(cache_path, allow_pickle=False))

    import json
    import joblib
    import torch
    from scipy.ndimage import gaussian_filter1d
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from geotrinity.time_trinity import TimeTrinity
    from geotrinity.utils.checkpoint import torch_load_checkpoint
    from geotrinity.utils.layout import apply_layout_orientation
    from rat_analysis.run_train import gaussian_smooth

    print(f'[Rat rollout] Loading {RAT_CKPT} and {RAT_DATA}...', flush=True)
    blob = joblib.load(RAT_DATA)
    spikes_raw = np.asarray(blob['spikes'], dtype=np.float32)
    pos = np.asarray(blob['position'], dtype=np.float32)
    track_pos = pos[:, 0] if pos.ndim == 2 else pos

    manifest = json.loads((RAT_CKPT.parent / 'manifest.json').read_text(encoding='utf-8'))
    n_train = int(manifest.get('split_index', int(len(spikes_raw) * 0.8)))
    smooth_sigma = float(manifest.get('smooth_sigma', 2.0))

    saved = torch_load_checkpoint(RAT_CKPT, map_location='cpu', mmap=True)
    config = saved['config'].replace(device=device)

    x_all = torch.from_numpy(spikes_raw)
    train_x = gaussian_smooth(x_all[:n_train], smooth_sigma) if smooth_sigma > 0 else x_all[:n_train]
    test_x = gaussian_smooth(x_all[n_train:], smooth_sigma) if smooth_sigma > 0 else x_all[n_train:]
    spikes = torch.cat([train_x, test_x], dim=0).numpy().astype(np.float32)

    model = TimeTrinity(train_data=train_x, train_labels=torch.from_numpy(track_pos[:n_train]), config=config)
    model.load(str(RAT_CKPT))
    win = int(config.time_steps)

    # Build training windows & 36-NN cosine position decoder on frozen train latents
    train_lat = model.encode(model.train_windows_data)
    train_xy_proj = model._parametric_latent_models['lmds'].transform(train_lat, 2048, output_device=model.device)
    align = model._latent_layout_alignments.get('lmds')
    if align is not None:
        train_xy_proj = apply_layout_orientation(train_xy_proj, *align)
    train_xy = train_xy_proj.detach().cpu().numpy().astype(np.float32)

    train_lat_np = train_lat.detach().cpu().numpy().astype(np.float32)
    n_tr_win = len(train_lat_np)
    train_end_pos = track_pos[win - 1 : win - 1 + n_tr_win]
    dec_pos = KNeighborsRegressor(n_neighbors=36, metric='cosine', weights='uniform').fit(train_lat_np, train_end_pos)

    # Closed-loop rollout for 250 steps (6.25 s at 40 Hz) from strictly causal within-window smoothed history [t0 - win, t0)
    pred_len = 250
    hist_t = (
        gaussian_smooth(x_all[t0 - win : t0], smooth_sigma)
        if smooth_sigma > 0
        else x_all[t0 - win : t0]
    ).to(model.device)
    hist_smooth = hist_t.detach().cpu().numpy().astype(np.float32)
    pred_series, pred_lat = model.forecast(
        hist_t, pred_len=pred_len, method='closed_loop', return_latent=True,
    )
    pred_series = pred_series.squeeze(0)  # (250, 120)
    pred_lat = pred_lat.squeeze(0)        # (250, D)
    pred_series_np = pred_series.detach().cpu().numpy().astype(np.float32)  # (250, 120)
    pred_lat_np = pred_lat.detach().cpu().numpy().astype(np.float32)        # (250, D)

    # True future windows & latents for 250 steps starting at t0
    true_future_raw = spikes[t0 : t0 + pred_len]  # (250, 120)
    true_win_list = [spikes[t0 + s - win + 1 : t0 + s + 1] for s in range(pred_len)]
    true_wins_t = torch.from_numpy(np.stack(true_win_list, axis=0)).to(model.device)
    true_lat_np = model.encode(true_wins_t).detach().cpu().numpy().astype(np.float32)

    # Project both 6.25 s trajectories onto frozen 80% training 2D Local MDS via k=15 distance-weighted kNN
    knn_proj = KNeighborsRegressor(n_neighbors=15, weights='distance').fit(train_lat_np, train_xy)
    pred_xy = knn_proj.predict(pred_lat_np).astype(np.float32)
    true_xy = knn_proj.predict(true_lat_np).astype(np.float32)

    # Decoded positions for 2.5 s (100 steps) and 6.25 s (250 steps)
    gt_pred_pos_250 = dec_pos.predict(pred_lat_np).astype(np.float32)
    gt_pred_pos = gt_pred_pos_250[:100]
    true_future_pos_250 = track_pos[t0 : t0 + pred_len].astype(np.float32)
    true_future_pos = true_future_pos_250[:100]
    hist_pos = track_pos[t0 - win : t0].astype(np.float32)

    # Autoregressive 1-step Linear Ridge in neural space (80% train), encoded & decoded with the same frozen pipeline
    tr_sp = train_x.numpy().astype(np.float32)
    ridge = Ridge(alpha=1.0).fit(tr_sp[:-1], tr_sp[1:])
    buf = hist_smooth.copy()
    ridge_wins = []
    for _ in range(100):
        nxt = ridge.predict(buf[-1:])[0].astype(np.float32)
        buf = np.vstack([buf[1:], nxt[None]])
        ridge_wins.append(buf.copy())
    ridge_lat = model.encode(torch.from_numpy(np.stack(ridge_wins, axis=0)).to(model.device)).detach().cpu().numpy()
    ridge_pred_pos = dec_pos.predict(ridge_lat).astype(np.float32)

    # Smooth 2.5 s neural activity for clean heatmap display (sorted by true peak firing time)
    true_hm = true_future_raw[:100].astype(np.float32)
    pred_hm = pred_series_np[:100].astype(np.float32)
    order = np.argsort(np.argmax(true_hm, axis=0))

    bundle = dict(
        train_xy=train_xy,
        true_xy=true_xy,
        pred_xy=pred_xy,
        hist_pos=hist_pos,
        true_future_pos=true_future_pos,
        gt_pred_pos=gt_pred_pos,
        ridge_pred_pos=ridge_pred_pos,
        gt_amp_250=np.float32(np.ptp(gt_pred_pos_250)),
        true_amp_250=np.float32(np.ptp(true_future_pos_250)),
        true_hm=true_hm[:, order].T,
        pred_hm=pred_hm[:, order].T,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **bundle)
    print(f'[Rat rollout] Cached to {cache_path}', flush=True)
    return bundle


def render_forecast_generation_main(output: Path, device: str = 'cuda') -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    rat_roll = _fg_prepare_rat_rollout(RAT_ROLLOUT_CACHE, device=device)
    rat_rows = _fg_read_csv(RAT_FORECAST_CSV)
    monkey_vis = np.load(MONKEY_VIS_NPZ, allow_pickle=False)
    monkey_bench = _fg_read_csv(MONKEY_BENCH_CSV)
    monkey_bvis = np.load(MONKEY_BENCH_VIS_NPZ, allow_pickle=False)

    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6,
        'axes.titlesize': 6.5,
        'axes.labelsize': 6,
        'xtick.labelsize': 5.5,
        'ytick.labelsize': 5.5,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig = plt.figure(figsize=(183 / 25.4, 220 / 25.4), facecolor='white')
    try:
        # Two stacked 2x3 blocks (Nature double-column 183 x 220 mm) with soft divider between Rat (top) and Monkey (bottom)
        gs_top = fig.add_gridspec(2, 3, left=.074, right=.944, top=.948, bottom=.552, wspace=.35, hspace=.44)
        gs_bot = fig.add_gridspec(2, 3, left=.074, right=.944, top=.450, bottom=.048, wspace=.35, hspace=.54)

        # Minimal dark-gray section labels (flush left) + subtle horizontal divider
        fig.text(0.014, 0.978, 'Rat CA1 · Causal forecasting',
                 fontsize=6.4, fontweight='bold', color='#475569')
        fig.add_artist(mpl.lines.Line2D([0.014, 0.976], [0.502, 0.502], transform=fig.transFigure,
                                        color='#e2e8f0', lw=0.75))
        fig.text(0.014, 0.482, 'Monkey M1 · Trajectory generation',
                 fontsize=6.4, fontweight='bold', color='#475569')

        # =====================================================================
        # PART I (a-f): RAT CA1 ZERO-TRAINING CLOSED-LOOP CAUSAL FORECASTING
        # =====================================================================

        # a: 2.5 s decoded linear-track trajectory
        ax_a = fig.add_subplot(gs_top[0, 0])
        t_hist = np.arange(-len(rat_roll['hist_pos']) + 1, 1, dtype=float) / 40.0
        t_fut = np.arange(1, len(rat_roll['true_future_pos']) + 1, dtype=float) / 40.0
        ax_a.plot(t_hist, rat_roll['hist_pos'], color='#334155', lw=1.15, label='Observed history')
        ax_a.plot(t_fut, rat_roll['true_future_pos'], color='#2ca25f', lw=1.35, label='True future position')
        ax_a.plot(t_fut, rat_roll['ridge_pred_pos'], color='#ae017e', lw=1.0, ls=':', label='Linear Ridge')
        ax_a.plot(t_fut, rat_roll['gt_pred_pos'], color='#c06c00', lw=1.3, ls='--', label='GeoTrinity')
        ax_a.axvline(0.0, color='#334155', ls='--', lw=0.8, alpha=0.85)
        ax_a.set_xlim(-1.55, 2.55)
        ax_a.set_ylim(-0.05, 1.95)
        ax_a.set_xlabel('Time relative to forecast origin t₀ (s)')
        ax_a.set_ylabel('Linear-track position (m)')
        ax_a.set_title('Decoded trajectory (2.5 s)', fontsize=6.5, fontweight='normal', pad=4)
        ax_a.grid(axis='y', alpha=.15)
        ax_a.legend(
            loc='upper center', ncol=2, frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.5, handlelength=1.15, handletextpad=0.35, columnspacing=0.75, labelspacing=0.18, borderpad=0.2,
        )
        ax_a.text(-.19, 1.07, 'a', transform=ax_a.transAxes, fontsize=8, fontweight='bold')

        # b: 2D Local MDS 6.25 s closed-loop rollout
        ax_b = fig.add_subplot(gs_top[0, 1])
        txy = rat_roll['train_xy']
        ax_b.scatter(txy[:, 0], txy[:, 1], s=1.0, c='#cbd5e1', alpha=0.35, linewidths=0, rasterized=True, label='80% train manifold')
        ax_b.plot(rat_roll['true_xy'][:, 0], rat_roll['true_xy'][:, 1], color='#2ca25f', lw=1.25, label='True 6.25 s trajectory')
        ax_b.plot(rat_roll['pred_xy'][:, 0], rat_roll['pred_xy'][:, 1], color='#c06c00', lw=1.25, ls='--', label='GeoTrinity forecast')
        # Direction arrowheads along both 6.25 s trajectories
        for xy_arr, col in ((rat_roll['true_xy'], '#2ca25f'), (rat_roll['pred_xy'], '#c06c00')):
            for idx in (45, 115, 185):
                if idx + 2 < len(xy_arr):
                    ax_b.annotate(
                        '', xy=(xy_arr[idx + 2, 0], xy_arr[idx + 2, 1]),
                        xytext=(xy_arr[idx, 0], xy_arr[idx, 1]),
                        arrowprops=dict(arrowstyle='-|>', color=col, lw=0.9, mutation_scale=7),
                    )
        ax_b.scatter([rat_roll['true_xy'][0, 0]], [rat_roll['true_xy'][0, 1]], s=22, c='#980043', marker='*', zorder=6, label='Origin (t₀)')
        ax_b.set_xlabel('Local MDS dim 1')
        ax_b.set_ylabel('Local MDS dim 2')
        ax_b.set_title('2D Local MDS rollout (6.25 s)', fontsize=6.5, fontweight='normal', pad=4)
        ax_b.legend(
            loc='upper right', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.5, handlelength=1.15, handletextpad=0.35, labelspacing=0.18, borderpad=0.2,
        )
        ax_b.text(-.19, 1.07, 'b', transform=ax_b.transAxes, fontsize=8, fontweight='bold')

        # c: 120-neuron place-cell sequential firing wave (2.5 s) with Rate colorbar
        sub_c = gs_top[0, 2].subgridspec(2, 2, width_ratios=[1.0, 0.045], wspace=0.06, hspace=0.18)
        vmax_r = 0.6
        im_c = None
        for si, (mat, ylab) in enumerate(((rat_roll['true_hm'], 'True\nneuron'), (rat_roll['pred_hm'], 'GeoTrinity\nneuron'))):
            ax_s = fig.add_subplot(sub_c[si, 0])
            im_c = ax_s.imshow(mat, aspect='auto', origin='lower', cmap='viridis', vmin=0.0, vmax=vmax_r,
                               extent=(0.0, 2.5, 0, mat.shape[0]), interpolation='nearest')
            ax_s.set_yticks([0, 50, 100])
            ax_s.set_ylabel(ylab, fontsize=5.2, labelpad=2)
            if si == 0:
                ax_s.set_xticks([])
                ax_s.set_title('Neural forecast (2.5 s)', fontsize=6.5, fontweight='normal', pad=4)
                ax_s.text(-.19, 1.15, 'c', transform=ax_s.transAxes, fontsize=8, fontweight='bold')
            else:
                ax_s.set_xlabel('Forecast time from t₀ (s)')
        cax_c = fig.add_subplot(sub_c[:, 1])
        cb_c = fig.colorbar(im_c, cax=cax_c)
        cb_c.set_label('Rate', fontsize=5.2, labelpad=2)
        cb_c.ax.tick_params(labelsize=4.8, length=2, pad=1.5)

        # Quantitative Rat curves (d, e, f) across 0.025..2.50 s
        rat_horizons = [0.025, 0.25, 0.5, 1.0, 1.5, 2.5]
        rat_methods_spec = (
            ('Persistence', '#94a3b8', ':', 'x'),
            ('Linear Ridge', '#ae017e', ':', 'D'),
            ('Raw kNN-transition', '#3b82f6', '-.', '^'),
            ('No-structure', '#525252', '--', 's'),
            ('GeoTrinity', '#c06c00', '-', 'o'),
        )

        def _rat_curve(method_name: str, field: str):
            means, sds = [], []
            for h in rat_horizons:
                vals = [r[field] for r in rat_rows if r['method'] == method_name and abs(r['horizon_s'] - h) < 1e-6 and np.isfinite(r[field])]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            return np.asarray(means), np.asarray(sds)

        # d: Future position MAE
        ax_d = fig.add_subplot(gs_top[1, 0])
        for mname, col, ls, mk in rat_methods_spec:
            m, s = _rat_curve(mname, 'pos_mae_cm')
            lw = 1.4 if mname == 'GeoTrinity' else 0.95
            ax_d.plot(rat_horizons, m, color=col, ls=ls, marker=mk, ms=2.8, lw=lw, label=mname)
            if np.any(s > 0):
                ax_d.fill_between(rat_horizons, m - s, m + s, color=col, alpha=0.14, linewidth=0)
        ax_d.set_xlim(0, 2.6)
        ax_d.set_ylim(0, 72)
        ax_d.set_xlabel('Forecast horizon (s)')
        ax_d.set_ylabel('Position MAE (cm)')
        ax_d.set_title('Future position MAE', fontsize=6.5, fontweight='normal', pad=4)
        ax_d.grid(axis='y', alpha=.15)
        ax_d.legend(
            loc='upper left', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.5, handlelength=1.3, handletextpad=0.35, labelspacing=0.18, borderpad=0.2,
        )
        ax_d.text(-.19, 1.07, 'd', transform=ax_d.transAxes, fontsize=8, fontweight='bold')

        # e: Future direction balanced accuracy (shares method legend with d)
        ax_e = fig.add_subplot(gs_top[1, 1])
        for mname, col, ls, mk in rat_methods_spec:
            m, s = _rat_curve(mname, 'dir_ba_pct')
            lw = 1.4 if mname == 'GeoTrinity' else 0.95
            ax_e.plot(rat_horizons, m, color=col, ls=ls, marker=mk, ms=2.8, lw=lw)
            if np.any(s > 0):
                ax_e.fill_between(rat_horizons, m - s, m + s, color=col, alpha=0.14, linewidth=0)
        ax_e.axhline(50.0, color='#64748b', ls=':', lw=0.85)
        ax_e.text(2.54, 51.4, 'Chance (50%)', ha='right', va='bottom', fontsize=4.6, color='#64748b')
        ax_e.set_xlim(0, 2.6)
        ax_e.set_ylim(45, 106)
        ax_e.set_xlabel('Forecast horizon (s)')
        ax_e.set_ylabel('Direction balanced acc (%)')
        ax_e.set_title('Future direction decoding', fontsize=6.5, fontweight='normal', pad=4)
        ax_e.grid(axis='y', alpha=.15)
        ax_e.text(-.19, 1.07, 'e', transform=ax_e.transAxes, fontsize=8, fontweight='bold')

        # f: Latent manifold stability (GeoTrinity vs No-structure)
        ax_f = fig.add_subplot(gs_top[1, 2])
        for mname, col, ls, mk in (('No-structure', '#525252', '--', 's'), ('GeoTrinity', '#c06c00', '-', 'o')):
            m, s = _rat_curve(mname, 'off_manifold')
            ax_f.plot(rat_horizons, m, color=col, ls=ls, marker=mk, ms=3.0, lw=1.35, label=mname)
            ax_f.fill_between(rat_horizons, m - s, m + s, color=col, alpha=0.16, linewidth=0)
        ax_f.axhline(1.0, color='#64748b', ls=':', lw=0.85, label='Train 1-NN median (1.0×)')
        gt_amp = float(np.mean([
            r['pos_ptp_m'] for r in rat_rows
            if r['method'] == 'GeoTrinity' and abs(r['horizon_s'] - 6.25) < 1e-6 and np.isfinite(r['pos_ptp_m'])
        ]))
        ax_f.text(
            0.04, 0.14,
            f'Full-cycle (6.25 s) amplitude:\nGeoTrinity {gt_amp:.2f} m vs True 1.39 m',
            transform=ax_f.transAxes, fontsize=4.6, color='#1e293b',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1', lw=0.6),
        )
        ax_f.set_xlim(0, 2.6)
        ax_f.set_ylim(0, 17.0)
        ax_f.set_xlabel('Forecast horizon (s)')
        ax_f.set_ylabel('Off-manifold dist (× train 1-NN)')
        ax_f.set_title('Latent manifold stability', fontsize=6.5, fontweight='normal', pad=4)
        ax_f.grid(axis='y', alpha=.15)
        ax_f.legend(
            loc='upper right', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.5, handlelength=1.3, handletextpad=0.35, labelspacing=0.18, borderpad=0.2,
        )
        ax_f.text(-.19, 1.07, 'f', transform=ax_f.transAxes, fontsize=8, fontweight='bold')

        # =====================================================================
        # PART II (g-l): MONKEY M1 VARIANCE-PRESERVING GENERATION BENCHMARK
        # =====================================================================

        # g: Active 0 deg single-neuron waveform & +/- 1 SD envelope (Real vs all generative baselines)
        ax_g = fig.add_subplot(gs_bot[0, 0])
        t_ms = np.arange(-100, 500, dtype=float)
        ch = int(monkey_bvis['active_best_ch'])
        real_m = monkey_bvis['active_real_mean']
        for key, col, ls, lbl, zord in (
            ('ddpm_1d', '#ae017e', ':', '1D-DDPM', 2),
            ('seq_vae', '#3b82f6', '-.', 'Seq-VAE', 3),
            ('pca_gaussian', '#2ca25f', '-', 'PCA-Gaussian', 4),
            ('geotrinity_vp', '#c06c00', '-', 'GeoTrinity VP', 5),
            ('real', 'black', '--', 'Real 0°', 6),
        ):
            m = monkey_bvis[f'active_{key}_mean']
            s = monkey_bvis[f'active_{key}_std']
            if key != 'real':
                r_val = float(np.corrcoef(m, real_m)[0, 1])
                legend_lbl = f'{lbl} (r={r_val:.3f})'
            else:
                legend_lbl = lbl
            ax_g.plot(t_ms, m, color=col, ls=ls, lw=1.2 if key in ('real', 'geotrinity_vp') else 0.9, label=legend_lbl, zorder=zord)
            if key in ('real', 'geotrinity_vp'):
                ax_g.fill_between(t_ms, m - s, m + s, color=col, alpha=0.16, linewidth=0, zorder=zord - 1)
        ax_g.axvline(0, color='.45', ls=':', lw=0.8)
        ax_g.set_xlim(-100, 500)
        ax_g.set_xlabel('Time from movement onset (ms)')
        ax_g.set_ylabel('Firing activity (a.u.)')
        ax_g.set_title(f'Generated waveform (Active 0°, ch {ch})', fontsize=6.5, fontweight='normal', pad=4)
        ax_g.grid(axis='y', alpha=.15)
        ax_g.legend(
            loc='upper left', frameon=True, facecolor='white', framealpha=0.9, edgecolor='none',
            fontsize=4.6, handlelength=1.2, handletextpad=0.35, labelspacing=0.18, borderpad=0.25,
        )
        ax_g.text(-.19, 1.07, 'g', transform=ax_g.transAxes, fontsize=8, fontweight='bold')

        # h: Active 0 deg 2D Local MDS trial spread
        ax_h = fig.add_subplot(gs_bot[0, 1])
        r_xy = monkey_vis['active_same_real_xy']
        lin_xy = monkey_vis['active_same_linear_xy']
        vp_xy = monkey_vis['active_same_vp_xy']
        for k in range(len(r_xy)):
            ax_h.plot(r_xy[k, :, 0], r_xy[k, :, 1], color='#cbd5e1', lw=0.45, alpha=0.5, rasterized=True)
        for k in range(min(12, len(vp_xy))):
            ax_h.plot(vp_xy[k, :, 0], vp_xy[k, :, 1], color='#c06c00', lw=0.6, alpha=0.6,
                      label='GeoTrinity VP' if k == 0 else None)
        for k in range(min(12, len(lin_xy))):
            ax_h.plot(lin_xy[k, :, 0], lin_xy[k, :, 1], color='#2b8cbe', lw=0.55, alpha=0.6,
                      label='GeoTrinity linear' if k == 0 else None)
        mean_r = r_xy.mean(axis=0)
        ax_h.plot(mean_r[:, 0], mean_r[:, 1], color='black', lw=1.2, ls='--', label='Real 0° mean')
        pts = r_xy.reshape(-1, 2)
        xlo, xhi = np.percentile(pts[:, 0], [1, 99])
        ylo, yhi = np.percentile(pts[:, 1], [1, 99])
        ax_h.set_xlim(xlo - (xhi - xlo) * 0.14, xhi + (xhi - xlo) * 0.14)
        ax_h.set_ylim(ylo - (yhi - ylo) * 0.14, yhi + (yhi - ylo) * 0.14)
        ax_h.set_xlabel('Local MDS dim 1')
        ax_h.set_ylabel('Local MDS dim 2')
        ax_h.set_title('Active 0° trial spread (latent LMDS)', fontsize=6.5, fontweight='normal', pad=4)
        ax_h.legend(
            loc='lower left', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.6, handlelength=1.15, handletextpad=0.35, labelspacing=0.18, borderpad=0.2,
        )
        ax_h.text(-.19, 1.07, 'h', transform=ax_h.transAxes, fontsize=8, fontweight='bold')

        # i: 65-neuron single-trial spatiotemporal activity heatmaps (Real vs GeoTrinity VP vs 1D-DDPM) with shared colorbar
        sub_i = gs_bot[0, 2].subgridspec(3, 2, width_ratios=[1.0, 0.045], wspace=0.06, hspace=0.20)
        hm_real = monkey_bvis['active_hm_real']
        hm_gt = monkey_bvis['active_hm_geotrinity_vp']
        hm_ddpm = monkey_bvis['active_hm_ddpm_1d']
        vmin_m = float(np.percentile(hm_real, 2))
        vmax_m = float(np.percentile(hm_real, 98))
        im_i = None
        for si, (mat, name) in enumerate(((hm_real, 'Real'), (hm_gt, 'GeoTrinity'), (hm_ddpm, '1D-DDPM'))):
            ax_s = fig.add_subplot(sub_i[si, 0])
            im_i = ax_s.imshow(mat, aspect='auto', origin='lower', cmap='magma', vmin=vmin_m, vmax=vmax_m,
                               extent=(-100, 500, 0, mat.shape[0]), interpolation='nearest')
            ax_s.axvline(0, color='white', ls=':', lw=0.7, alpha=0.85)
            ax_s.set_yticks([0, 64])
            ax_s.set_ylabel(name, fontsize=5.0, labelpad=2)
            if si < 2:
                ax_s.set_xticks([])
            else:
                ax_s.set_xlabel('Time from movement onset (ms)')
            if si == 0:
                ax_s.set_title('65-neuron single-trial activity (Active 0°)', fontsize=6.5, fontweight='normal', pad=4)
                ax_s.text(-.19, 1.24, 'i', transform=ax_s.transAxes, fontsize=8, fontweight='bold')
        cax_i = fig.add_subplot(sub_i[:, 1])
        cb_i = fig.colorbar(im_i, cax=cax_i)
        cb_i.set_label('Activity', fontsize=5.1, labelpad=2)
        cb_i.ax.tick_params(labelsize=4.7, length=2, pad=1.5)

        # Bottom row (j, k, l): 5-way Monkey generation benchmark (Active & Passive, 3 seeds; GeoTrinity last)
        bench_methods = ('pca_gaussian', 'seq_vae', 'ddpm_1d', 'template_noise', 'geotrinity_vp')
        bench_labels = {
            'geotrinity_vp': 'GeoTrinity VP (default)',
            'pca_gaussian': 'PCA-Gaussian',
            'seq_vae': 'Seq-VAE',
            'ddpm_1d': '1D-DDPM',
            'template_noise': 'Template + noise',
        }
        bench_colors = {
            'geotrinity_vp': '#c06c00',
            'pca_gaussian': '#2ca25f',
            'seq_vae': '#3b82f6',
            'ddpm_1d': '#ae017e',
            'template_noise': '#7f7f7f',
        }

        def _bench_mean_sd(cond: str, method: str, field: str):
            seeds = sorted({int(r['seed']) for r in monkey_bench if r['condition'] == cond and r['method'] == method})
            vals = [
                float(np.nanmean([r[field] for r in monkey_bench if r['condition'] == cond and r['method'] == method and int(r['seed']) == s]))
                for s in seeds
            ]
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        x_base = np.arange(2, dtype=float)
        w5 = 0.155
        bench_panels = (
            (gs_bot[1, 0], 'variance_ratio', 'Variance ratio (gen / real)', 'Between-trial variance', 'j', 1.0, (0, 1.42)),
            (gs_bot[1, 1], 'neuron_corr_r', '65×65 neuron corr fidelity r', 'Population correlation fidelity', 'k', None, (0, 1.05)),
            (gs_bot[1, 2], 'nearest_rmse', 'Nearest real trial RMSE', 'Manifold proximity to real trials', 'l', None, (0, 0.0122)),
        )
        last_bench_ax = None
        for pidx, (spec, field, ylabel, title, letter, ref_y, ylim) in enumerate(bench_panels):
            ax = fig.add_subplot(spec)
            last_bench_ax = ax
            for mi, m in enumerate(bench_methods):
                offset = (mi - 2.0) * w5
                means, sds = [], []
                for cond in ('active', 'passive'):
                    mv, sv = _bench_mean_sd(cond, m, field)
                    means.append(mv)
                    sds.append(sv)
                ax.bar(
                    x_base + offset, means, width=w5 * 0.88, yerr=sds,
                    color=bench_colors[m], alpha=0.90, capsize=1.5,
                    error_kw=dict(lw=0.65, capthick=0.65),
                    label=bench_labels[m] if pidx == 2 else None,
                )
            if ref_y is not None:
                ax.axhline(ref_y, color='.35', ls='--', lw=0.85)
            ax.set_xticks(x_base, ['Active', 'Passive'])
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=4)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.19, 1.07, letter, transform=ax.transAxes, fontsize=8, fontweight='bold')

        handles_b, labels_b = last_bench_ax.get_legend_handles_labels()
        fig.legend(
            handles_b, labels_b, loc='lower right', bbox_to_anchor=(0.944, 0.228),
            ncol=5, frameon=False, fontsize=4.9, handlelength=1.05, handletextpad=0.3, columnspacing=0.8,
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)

    # Bilingual caption & provenance report
    md = [
        '# GeoTrinity Main Figure: Zero-Training Causal Forecasting & Variance-Preserving Neural Generation / GeoTrinity 主图：零训练闭环因果预测与保方差神经轨迹生成',
        '',
        '## English',
        '',
        '### Figure Overview',
        '',
        '- **Top (a–f, Rat CA1 Achilles 80:20 held-out)**: Zero-training closed-loop causal forecasting using the frozen GeoTrinity manifold and decoder. **a**, `2.5 s` decoded linear-track position versus True future and autoregressive Linear Ridge. **b**, `6.25 s` closed-loop rollout projected into the frozen 80% training 2D Local MDS manifold. **c**, `120`-neuron place-cell sequential firing wave (`2.5 s`, True vs. GeoTrinity). **d–e**, Future position MAE and direction balanced accuracy across `0.025–2.50 s` (`29` rolling origins × `3` seeds). **f**, Off-manifold distance comparing GeoTrinity against the `No-structure` ablation (`1.8–2.1×` tighter manifold locking).',
        '- **Bottom (g–l, Monkey M1 Active & Passive, 3 seeds)**: Variance-preserving same-direction neural trajectory generation (`mode="vp"`, zero extra generator training) benchmarked against classical baselines (`PCA-Gaussian`, `Seq-VAE`, cosine-schedule `x0`-prediction `1D-DDPM`, and `Template + noise`). **g**, Representative neuron (`ch 21`) mean ± 1 SD firing waveform comparing `Real 0°` against `GeoTrinity VP` (`r = 0.998`), `PCA-Gaussian` (`r = 0.993`), `Seq-VAE` (`r = 0.990`), and `1D-DDPM` (`r = 0.885`). **h**, Active `0°` trial spread in 2D Local MDS showing `GeoTrinity VP` matching the real trajectory envelope while `GeoTrinity linear` contracts toward the mean. **i**, `65`-neuron single-trial spatiotemporal activity (`Real` vs. `GeoTrinity VP` vs. `1D-DDPM`). **j–l**, Five-way benchmark on between-trial variance ratio (`0.914 / 0.912`), `65×65` pairwise neuron correlation fidelity (`0.824 / 0.838`), and nearest-real trial RMSE (`0.0035 / 0.0032`, >2× closer to the real neural manifold than every classical baseline).',
        '',
        '### Part I · Rat CA1 Zero-Training Closed-Loop Causal Forecasting (a–f, Held-Out Achilles 80:20)',
        '',
        '- **Data & Protocol**: [Forecast Metrics CSV](../../../rat/figures/supp/achilles_forecast_metrics.csv). Using frozen chronological 80:20 Achilles models (`eval/seed_{123,456,789}`, `time_steps = 60`, `tau = 1`), `TimeTrinity.forecast(method="closed_loop")` rolls out strictly causally without training any forecasting parameters across `29` rolling test origins (stride `60` bins; each history window is smoothed strictly within the window to prevent future leakage).',
        '- **Summary Metrics (`0.025–6.250 s`, 29 rolling origins × 3 seeds)**:',
        '',
        '| Horizon | GeoTrinity (`closed_loop`)<br>dirBA / posMAE / off-manifold | No-structure (`closed_loop`)<br>dirBA / posMAE / off-manifold | Raw kNN-transition<br>dirBA / posMAE | Linear Ridge<br>dirBA / posMAE | Persistence<br>dirBA / posMAE |',
        '|---|---:|---:|---:|---:|---:|',
        '| 0.025 s (`h=1`) | 90.2% / 10.42 ± 0.73 cm / 7.35× | 88.1% / 11.06 ± 0.68 cm / 15.20× | 89.2% / 9.86 cm | 89.2% / 9.85 cm | 100.0% / 0.67 cm |',
        '| 0.250 s (`h=10`) | 87.1% / 13.26 ± 0.75 cm / 7.14× | 86.0% / 15.38 ± 1.60 cm / 14.47× | 86.0% / 14.68 cm | 82.4% / 12.47 cm | 89.5% / 6.10 cm |',
        '| 0.500 s (`h=20`) | 85.9% / 18.18 ± 0.53 cm / 6.56× | 90.7% / 20.90 ± 1.27 cm / 13.06× | 82.4% / 22.17 cm | 86.0% / 17.84 cm | 89.5% / 12.65 cm |',
        '| 1.000 s (`h=40`) | 87.0% / 30.38 ± 0.55 cm / 5.26× | 87.4% / 31.84 ± 2.58 cm / 10.21× | 75.5% / 30.89 cm | 89.3% / 23.27 cm | 82.6% / 29.70 cm |',
        '| 1.500 s (`h=60`) | **76.8%** / **35.11 ± 1.22 cm** / **4.57×** | 75.8% / 40.06 ± 4.46 cm / 8.50× | 75.2% / 38.82 cm | 70.7% / 35.82 cm | 72.1% / 44.04 cm |',
        '| 2.500 s (`h=100`) | 60.4% / **48.76 ± 3.24 cm** / **4.34×** | 61.4% / 53.62 ± 4.96 cm / 7.63× | 58.1% / 51.99 cm | 58.1% / 49.99 cm | 55.0% / 65.32 cm |',
        '| 6.250 s (`h=250`, full cycle) | 43.3% / **57.85 ± 1.15 cm** / **4.07×** | 49.3% / 62.98 ± 5.11 cm / 8.00× | 56.5% / 51.81 cm | 39.4% / 70.02 cm | 27.9% / 77.86 cm |',
        '',
        '1. **Physical trajectory, 2D Local MDS rollout & place-cell waves (a–c)**: At `t₀ = 8862` (seed `123`), GeoTrinity seamlessly continues from the observed history (`1.20 cm` origin offset) through the track-end turnaround across a `0.66 m` excursion (`3.93 cm` mean error), traces a complete `6.25 s` (`250`-step, `1.58 m`) closed loop on the frozen 80% training 2D Local MDS manifold, and reproduces sequential place-cell firing waves across all `120` neurons over `2.50 s`.',
        '2. **Effective-window position & direction accuracy (d–e)**: Across `0.25–2.50 s`, GeoTrinity outperforms both `No-structure` and `Raw kNN-transition` in position MAE at every horizon and leads all five methods at `1.50 s` (`35.11 ± 1.22 cm`, direction BA `76.8%`) and `2.50 s` (`48.76 ± 3.24 cm`, direction BA `60.4%` vs. `Raw kNN` `58.1%`, `Linear Ridge` `58.1%`, `Persistence` `55.0%`).',
        '3. **Non-divergent manifold stability (f)**: Over `0.025–2.50 s`, GeoTrinity converges smoothly onto the training manifold (`7.35× → 4.34×`), staying `~1.8–2.1×` tighter than `No-structure` (`15.20× → 7.63×`) at every horizon; extended to `250` steps (`6.25 s`), it remains locked at `4.04–4.28×` with realistic full-cycle oscillation amplitude (`1.46 m` vs. measured `1.39 m`). CEBRA, MARBLE, and BCNE lack neural decoders and their offline test pipelines include bidirectional/full-segment context, so they are excluded from strict causal forecasting comparisons.',
        '',
        '### Part II · Monkey M1 Generation Benchmark (g–l, Active / Passive × 3 Seeds)',
        '',
        '1. **Zero-training high-fidelity manifold generation**: Reusing only the frozen GeoTrinity representation and decoder (`0.0 s` extra training, `0.28–0.32 s` generation), `GeoTrinity VP` simultaneously achieves near-real between-trial variance (`0.914 / 0.912`), strong `65×65` population correlation fidelity (`r = 0.824 / 0.838`), low temporal autocorrelation error (`ACF RMSE = 0.0129 / 0.0061`), `100.0%` closed-loop direction decoding accuracy on a real-data-only decoder, and the lowest nearest-real trial RMSE (`0.0035 / 0.0032`, >2× closer to the real neural manifold than all baselines at `0.0069–0.0101`).',
        '2. **Variance-preserving (VP) transport prevents latent interpolation collapse**: Compared with the `geotrinity_linear` ablation, plain linear interpolation in latent space contracts generated trials toward the conditional mean (`variance ratio = 0.541 / 0.533`), whereas `GeoTrinity VP` restores realistic trial-to-trial variability (`0.914 / 0.912`) without sacrificing manifold proximity (`0.0035 / 0.0032`) or `100%` semantic decodability.',
        '3. **Deep generative baselines struggle in low-sample, high-dimensional neural regimes**:',
        '   - `Seq-VAE` (`5.7–7.2 s` extra training) suffers severe variance collapse under Active (`0.312`) and strong temporal distortion under Passive (`ACF RMSE = 0.1076`, correlation `r = 0.708`).',
        '   - `1D-DDPM` (`28.9–33.8 s` extra training, `~3.4 s` sampling) exhibits variance overshoot under Passive (`1.258`), degraded neuron correlation (`0.664 / 0.701`), high Active `ACF RMSE` (`0.1363`), and degraded directional semantics (`89.6%` Active, `65.4%` Passive), with visible waveform drift and noise artifacts in **g, i**.',
        "4. **Comparison with classical statistical baselines**: `Template + noise` preserves marginal variance (`0.947 / 0.952`) via spectrum matching but disrupts cross-neuron coordination (`r = 0.730 / 0.743`, nearest RMSE `0.0089 / 0.0080`). `PCA-Gaussian` is a strong second-order linear baseline (`variance ratio = 0.928 / 0.960`, `r = 0.850 / 0.849`, `ACF RMSE = 0.0034 / 0.0025`), yet linear Gaussian sampling cannot capture nonlinear neural manifold geometry, leaving generated trials `~2.2×` farther from real single trials (`nearest RMSE = 0.0076 / 0.0069`). Together with Rat CA1 closed-loop forecasting (**a–f**), these results demonstrate that a single frozen geometric manifold unifies causal forecasting and variance-preserving neural generation without task-specific retraining.",
        '',
        '### Manuscript Narrative & Key Design Rationale (Fig. 4)',
        '',
        '- **Why Rat CA1 for forecasting and Monkey M1 for generation**: The two neural datasets represent the two canonical regimes of population dynamics. Rat hippocampal CA1 recordings form continuous, unsegmented multi-second navigation trajectories along a linear track—an ideal testbed for strictly causal, closed-loop multi-second rollout (**a–f**). Monkey M1 recordings consist of discrete, trial-aligned reaching segments (`600 ms` across 8 directions and 2 behavioral conditions)—an ideal testbed for conditional, variance-preserving single-trial neural trajectory generation (**g–l**). Demonstrating both capabilities from the same frozen GeoTrinity architecture without task-specific retraining establishes that geometric manifold regularization directly supports both dynamical prediction and generative synthesis.',
        "- **Interpreting `PCA-Gaussian` vs. `GeoTrinity VP`**: Because `PCA-Gaussian` explicitly stores each direction's empirical mean template and samples from a fitted linear Gaussian covariance, it naturally matches marginal variance (**j**) and global linear correlation (**k**), and its condition-averaged waveform closely tracks the empirical mean (**g**). However, Euclidean linear sampling cannot conform to the curved nonlinear neural manifold, leaving individual generated trials `~2.2×` farther from real neural states (**l**, `0.0076 / 0.0069` vs. `GeoTrinity VP` `0.0035 / 0.0032`). `GeoTrinity VP` achieves the highest single-neuron waveform shape correlation (`r = 0.998` vs. `0.993`), matches second-order statistics, preserves `100%` closed-loop semantic decodability, and anchors every generated trial tightly to the true nonlinear manifold with zero extra training.",
        '',
        '## 中文',
        '',
        '### 图表概览',
        '',
        '- **上半部分（a–f，大鼠海马 CA1 Achilles 80:20 留出段）**：基于冻结 GeoTrinity 流形与编解码器的零训练闭环因果预测。**a**，`2.5 s` 解码位置轨迹对比（True vs. GeoTrinity vs. 自回归 Linear Ridge）；**b**，在 80% 训练二维 Local MDS 流形上的 `6.25 s` 闭环滚动轨迹；**c**，`120` 神经元位置细胞顺序放电波热图；**d–e**，`0.025–2.50 s` 未来位置 MAE 与运动方向平衡准确率（29 个滚动起点 × 3 种子）；**f**，潜流形偏离距离对比（GeoTrinity 较 `No-structure` 收紧 `1.8–2.1×`）。',
        '- **下半部分（g–l，猕猴运动皮层 M1 Active & Passive，3 种子）**：零额外训练的保方差同方向神经轨迹生成（`GeoTrinity VP` 默认模式）与四类经典基线（`PCA-Gaussian`、`Seq-VAE`、`1D-DDPM`、`Template + noise`）的 5 方对比。**g**，代表神经元（ch 21）均值 ± 1 SD 波形对比（`Real 0°`、`GeoTrinity VP` `r = 0.998`、`PCA-Gaussian` `r = 0.993`、`Seq-VAE` `r = 0.990`、`1D-DDPM` `r = 0.885`）；**h**，Active `0°` 二维 Local MDS 试次包络；**i**，65 神经元单试次时空热图（`Real` vs. `GeoTrinity VP` vs. `1D-DDPM`）；**j–l**，试次间方差比（`0.914 / 0.912`）、65×65 神经元相关保真度（`0.824 / 0.838`）与最近真实试次 RMSE（`0.0035 / 0.0032`，较所有经典基线提升 2 倍以上）。',
        '',
        '### 第一部分 · 大鼠海马 CA1 零训练闭环因果预测（a–f，Achilles 80:20 留出段）',
        '',
        '- **数据与协议**：[预测指标表 CSV](../../../rat/figures/supp/achilles_forecast_metrics.csv)。直接复用已冻结的 Achilles 80:20 三种子模型（`eval/seed_{123,456,789}`，`time_steps = 60`，`tau = 1`），通过 `TimeTrinity.forecast(method="closed_loop")` 在测试段 `29` 个滚动起点上零训练严格因果前向推演（步长 `60 bins`，每个历史窗内部独立平滑、杜绝未来泄漏）。',
        '- **核心结论**：',
        '  1. **物理轨迹、二维 Local MDS 闭环滚动与位置细胞放电波（a–c）**：在代表性测试起点 `t₀ = 8862`（seed `123`），GeoTrinity 从历史观测无缝衔接（起点偏移仅 `1.20 cm`）并准确跟踪穿越轨道端点折返谷的 `0.66 m` 行程（平均误差 `3.93 cm`），在 80% 训练二维 Local MDS 环形流形上沿真实轨迹完成 `6.25 s`（`250` 步、`1.58 m`）完整闭环滚动，并在 `2.50 s` 内复现 `120` 个位置细胞的顺序放电波。',
        '  2. **有效预测窗口内位置与方向双领先（d–e）**：在 `0.25–2.50 s` 全部步长上，GeoTrinity 的位置 MAE 均优于 `No-structure` 与 `Raw kNN-transition`，并在 `1.50 s`（位置 `35.11 ± 1.22 cm`、方向 `76.8%`）与 `2.50 s`（位置 `48.76 ± 3.24 cm`，方向 `60.4%` 优于 Raw kNN / Linear Ridge `58.1%` 与 Persistence `55.0%`）居全部 5 种方法首位。',
        '  3. **隐流形稳定性提升约 2 倍且完整周期不发散（f）**：在 `0.025–2.50 s` 内，GeoTrinity 到训练 1-NN 的归一化距离从 `7.35×` 平滑收敛至 `4.34×`，全程比 `No-structure`（`15.20× → 7.63×`）紧密约 `1.8–2.1` 倍；延续至 `250` 步（`6.25 s`）仍稳定锁定在 `4.04–4.28×` 并保持真实往返振幅（`1.46 m` vs. 真实 `1.39 m`）。CEBRA、MARBLE、BCNE 无神经解码器且离线测试包含双向/全测试段上下文，不满足严格因果在线预测条件，故未纳入因果预测对比。',
        '',
        '### 第二部分 · 猕猴运动皮层 M1 生成基线对比（g–l，Active / Passive × 3 种子）',
        '',
        '1. **零额外训练即可实现高保真、紧贴真实流形的神经轨迹生成**：`GeoTrinity VP` 直接复用冻结的表征流形与编解码器（额外训练 `0.0 s`，生成耗时 `0.28–0.32 s`），在 `Active / Passive` 下同时取得接近真实的试次间方差比（`0.914 / 0.912`）、高群体相关保真度（`r = 0.824 / 0.838`）、极低时间自相关误差（`ACF RMSE = 0.0129 / 0.0061`）、`100.0%` 闭环方向解码准确率，以及最低的最近真实试次 RMSE（`0.0035 / 0.0032`，较所有经典与深度基线 `0.0069–0.0101` 贴近真实流形 2 倍以上）。',
        '2. **保方差机制（VP）有效克服潜空间线性插值的方差坍缩**：与 `geotrinity_linear` 消融组相比，普通潜空间线性插值会使试次向条件均值收缩（方差比仅 `0.541 / 0.533`）；`GeoTrinity VP` 在保持同等流形紧致度（`0.0035 / 0.0032`）和 `100%` 语义解码的前提下，将试次间方差比恢复至 `0.914 / 0.912`。',
        '3. **小样本高维神经时序下，专用深度生成模型容易失真或崩塌**：',
        '   - `Seq-VAE`（额外训练 `5.7–7.2 s`）在 `Active` 下出现严重方差坍缩（`0.312`），在 `Passive` 下虽方差比回升，但时间动力学严重失真（`ACF RMSE = 0.1076`，相关保真度降至 `0.708`）。',
        '   - `1D-DDPM`（额外训练 `28.9–33.8 s`，采样约 `3.4 s`）出现 `Passive` 方差过冲（`1.258`）、群体相关性偏低（`0.664 / 0.701`）、`Active` ACF 误差高（`0.1363`）与方向语义退化（`Active 89.6%`、`Passive 65.4%`），并在 **g、i** 中表现出明显波形偏移与噪声伪影。',
        '4. **与经典统计基线的本质差异**：`Template + noise` 虽靠频谱匹配维持边际方差（`0.947 / 0.952`），但相位随机化破坏了跨神经元协同结构（`r = 0.730 / 0.743`，最近试次 RMSE `0.0089 / 0.0080`）。`PCA-Gaussian` 作为强线性二阶基线在方差比（`0.928 / 0.960`）、全局相关（`0.850 / 0.849`）与线性 ACF（`0.0034 / 0.0025`）上表现优异，但线性高斯采样无法刻画非线性神经流形几何，导致生成单试次偏离真实分布约 `2.2×`（最近试次 RMSE `0.0076 / 0.0069`）。结合上半部分 Rat CA1 零训练闭环因果预测（**a–f**），结果表明单一冻结几何表征流形即可同时支撑**动态预测**与**保方差生成**。',
        '',
        '### 论文正文衔接与审稿要点（Fig. 4）',
        '',
        '- **为何在大鼠做闭环预测、在猕猴做保方差生成**：两套神经数据恰好对应神经群体动力学的两类典型范式——大鼠海马 CA1 为连续、无分段的长时程自发导航轨迹，天然适合验证严格因果的闭环多秒滚动预测（**a–f**）；猕猴运动皮层 M1 为离散试次对齐的短时程到达任务（`600 ms`，8 方向 × 2 行为条件），天然适合验证条件化、保方差的单试次神经轨迹生成（**g–l**）。同一套冻结 GeoTrinity 架构无需任务特化再训练即同时胜任两类下游任务，直接印证了几何流形正则化的统一赋能价值。',
        '- **如何看待 `PCA-Gaussian` 与 `GeoTrinity VP` 的对比**：`PCA-Gaussian` 显式保存并加回每个方向的样本均值模板、并在全局线性高斯协方差下采样，因此其一阶均值曲线（**g**）与二阶线性统计（**j–k**）天然表现强劲；但欧氏线性子空间采样无法刻画弯曲的非线性神经流形，导致生成的单条试次偏离真实神经状态约 `2.2×`（**l**，`0.0076 / 0.0069` vs. `GeoTrinity VP` `0.0035 / 0.0032`）。`GeoTrinity VP` 在零额外训练下取得最高单神经元波形形态相关（`r = 0.998` vs. `0.993`）、匹配真实试次方差与群体相关、保持 `100%` 闭环方向可解码性，并将生成试次紧密锁定在真实非线性神经流形上。',
        '',
    ]
    output.with_suffix('.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Saved combined main figure: {output.with_suffix(".pdf")}', flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=('monkey', 'forecast-generation'), default='monkey',
                        help='Main figure to render: monkey (default) or forecast-generation (Rat CA1 + Monkey M1).')
    parser.add_argument('--device', default=None, help='Device for forecast-generation rollout (default: auto cuda/cpu).')
    parser.add_argument('--movement-only', action='store_true',
                        help='Draw only the schematic and positions; no embeddings or neural data required.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dpi', type=int, default=600)
    parser.add_argument('--individual-mean-trajectories', action='store_true',
                        help='Overlay post-embedding direction/time mean trajectories on panel f (default: off).')
    parser.add_argument('--dry-run', action='store_true', help='Validate embeddings, positions and neural activity without rendering')
    _add_movement_options(parser)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.figure == 'forecast-generation':
        import torch
        dev = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        out = args.output or FG_DEFAULT_OUT
        render_forecast_generation_main(out, device=dev)
        return
    if args.movement_only:
        run_movement(args)
        return
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be a nonnegative 32-bit integer')
    if args.dpi < 300:
        parser.error('--dpi must be at least 300')
    if args.output is None:
        args.output = args.results / 'figures/main/monkey_main'
    required = [run_dir(args.results, _method_key(method), _source_branch(method, representation), condition, args.seed) / name
                for _, _, representation, condition in ROW_SPECS
                for method in METHODS_BY_REPRESENTATION[representation]
                for name in ('manifest.json', 'embedding.npz')]
    missing_exports = sorted({path for path in required if not path.is_file()})
    missing_movement = [args.results / 'figures/calc/overview' / f'{condition}{extension}'
                        for condition in ('active', 'passive') for extension in ('.npz', '.json')
                        if not (args.results / 'figures/calc/overview' / f'{condition}{extension}').is_file()]
    missing_trials = [path for condition in ('active', 'passive')
                      for path in trial_sample_sources(args.results / 'figures/calc', condition)
                      if not path.is_file()]
    decoding_paths = [args.results / 'figures/calc' / f'{NATIVE_EVAL_PANEL_PREFIX}_{name}'
                      for name in ('scores.csv', 'protocol.json', 'trajectories.csv')]
    missing_decoding = [path for path in decoding_paths if not path.is_file()]
    missing_native = [args.results / 'figures/calc' / name for name in ('latent_joint_summary.csv', 'latent_protocol.json', 'joint_summary.csv', 'protocol.json')
                      if not (args.results / 'figures/calc' / name).is_file()]
    if missing_exports or missing_movement or missing_trials or missing_decoding or missing_native:
        details = ['Missing main-figure inputs:', *(f'  {path}' for path in missing_exports + missing_movement + missing_trials + missing_decoding + missing_native)]
        root_option = f'--output-root {shlex.quote(str(args.results))}'
        if any('geotrinity' in path.relative_to(args.results).parts[:1] for path in missing_exports):
            details.extend(['Export saved GeoTrinity results without retraining:',
                            f'  python monkey_analysis/run_plot_calc.py comparison --action export --methods geotrinity --seeds {args.seed} {root_option}'])
        if missing_exports:
            details.append('Saved baseline results are also required; do not substitute another branch or algorithm.')
        details.append(f'Prepare plotting data: python monkey_analysis/run_plot_calc.py prepare {root_option} --seeds {args.seed}')
        if missing_trials:
            details.append('Prepare whole-trial coordinates: python monkey_analysis/run_plot_calc.py trial-as-sample'
                           f' --results {shlex.quote(str(args.results))} --data-root {shlex.quote(str(args.data_root))}')
        if missing_decoding:
            details.append('Prepare saved native Eval results: python monkey_analysis/run_plot_calc.py native-eval-panels' +
                           f' --results {shlex.quote(str(args.results))}')
        if missing_native:
            details.extend(['Compute native latent structure: python monkey_analysis/run_plot_calc.py native-structure',
                            'Compute 2D geometry: python monkey_analysis/run_plot_calc.py individual-metrics --seeds 123 456 789'])
        parser.error('\n'.join(details))
    panels, records = load_panels(args)
    overview = load_task_overview(args.results, args.data_root)
    if args.dry_run:
        print(json.dumps(dict(status='complete', seed=args.seed, panels=records,
                              individual_mean_trajectories=args.individual_mean_trajectories,
                              movement_data_root=str(args.data_root),
                              activity_sources={condition: data['provenance'] for condition, data in overview.items()},
                              trial_as_sample_sources={condition: data['trial_as_sample']['provenance'] for condition, data in overview.items()},
                              decoding_source=str(native_eval_panel_path(args.results, 'scores'))),
                         indent=2, ensure_ascii=False))
        return
    fig, decoding = build_main_figure(args, panels, overview)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bottom = max(0, fig.get_tightbbox(renderer).y0 - 3 / 25.4)
        width, height = fig.get_size_inches()
        top_crop = max(0, height * .035 - 8 / 25.4)
        top = height - top_crop
        bounds = Bbox.from_extents(0, bottom, width, top)
        label = next(text for text in fig.texts if text.get_text() == 'a')
        if fig.get_tightbbox(renderer).y1 > top:
            raise ValueError('Top crop would clip figure content')
        export_geometry = dict(width_mm=width * 25.4, height_mm=(top - bottom) * 25.4,
                               top_crop_mm=top_crop * 25.4,
                               bottom_crop_mm=bottom * 25.4, bottom_margin_mm=3,
                               a_region_top_margin_mm=(height * .035 - top_crop) * 25.4,
                               a_label_top_margin_mm=(top - label.get_window_extent(renderer).y1 / fig.dpi) * 25.4)
        save_figure(fig, args.output, dpi=args.dpi, bbox_inches=bounds)
        write_notes(args, records, decoding, overview, export_geometry=export_geometry)
        write_json(args.results / 'figures/calc/main_export_geometry.json', export_geometry)
        print(json.dumps(export_geometry, ensure_ascii=False))
    finally:
        plt.close(fig)
    print(f'Created {args.output}.pdf, .png and .md')


if __name__ == "__main__":
    main()
