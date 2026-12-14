"""Render Monkey supplementary figures (compares GeoTrinity against baselines).

Usage:
    python monkey_analysis/run_plot_supp.py [args...]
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
# Supplementary Embedding Views
# =============================================================================

"""Monkey supplementary embedding, seed, eval, overlap, and generation renderers."""
import argparse
import csv
import json
import shlex

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

from run_plot_calc import load_run
from run_plot_calc import (
    PLOT_METHODS, PLOT_NAMES, ROOT, _load_prepared, analysis_folder,
    load_eval_window_panels, sha256, write_json,
)
import run_plot_main as comparison
from run_plot_main import direction_colors, figure_style, save_figure, write_supp_notes


def render_embedding_comparison(args):
    """Render 2D time rows, or direction-labeled comparisons in 3D."""
    dimensions = 3 if args.figure == '3d' else 2
    color_modes = ('direction',) if dimensions == 3 else ('time',)
    panels, records = comparison.load_panels(args, dimensions=dimensions)
    fig = plt.figure(figsize=(8.6, 15.5) if dimensions == 3 else (7.2, 7.8), facecolor='white')
    legend_left, legend_width, legend_title_x = .915, .008, .975
    try:
        if dimensions == 3:
            plot_width_mm = 8.6 * 25.4 * (.89 - .12)
            row_heights = []
            for _, _, representation, _ in comparison.ROW_SPECS:
                columns = len(comparison.METHODS_3D_BY_REPRESENTATION[representation])
                row_heights.append(plot_width_mm / (columns + .35 * (columns - 1)))
            gaps_mm = (2, 12, 2)
            heights = []
            for index, row_height in enumerate(row_heights):
                heights.append(row_height)
                if index < len(gaps_mm):
                    heights.append(gaps_mm[index])
            fig.set_figheight(sum(heights) / (.955 - .045) / 25.4)
            grid = fig.add_gridspec(7, 1, height_ratios=heights, hspace=0,
                                    left=.12, right=.89, bottom=.045, top=.955)
            blocks = (grid[:],)
            block_rows = ([grid[index] for index in (0, 2, 4, 6)],)
        else:
            blocks = fig.add_gridspec(1, 1, left=.095, right=.89,
                                     bottom=.08, top=.95, hspace=.30)
        for block, color_by in enumerate(color_modes):
            if dimensions == 3:
                rows = block_rows[block]
            else:
                grid = blocks[block].subgridspec(4, 1, height_ratios=(1, 1, 1.12, 1.12), hspace=.40)
                rows = [grid[row] for row in range(4)]
            letters = ('a', '', 'b', '')
            comparison.draw_comparison_rows(fig, rows, panels,
                                            color_by=color_by, letters=letters,
                                            elevation=args.elevation, azimuth=args.azimuth,
                                            row_direction_axes=dimensions == 3)
            region = blocks[block].get_position(fig)
            if color_by == 'time':
                height = region.height * .55
                color_axis = fig.add_axes((legend_left, region.y0 + (region.height - height) / 2, legend_width, height))
                colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=comparison.TIME_NORM, cmap='viridis'),
                                        cax=color_axis, orientation='vertical',
                                        ticks=(0, 100, 200, 300, 400, 500, 599))
                colorbar.set_label('Time index (bin)', fontsize=6.5)
                colorbar.ax.yaxis.set_label_position('right')
                colorbar.ax.yaxis.set_label_coords(legend_title_x, (region.y0 + region.y1) / 2,
                                                   transform=fig.transFigure)
                colorbar.ax.yaxis.label.set(ha='center', va='center', rotation_mode='anchor')
                colorbar.ax.tick_params(length=3.5, pad=3.5)
                colorbar.ax.tick_params(labelsize=6)
            else:
                handles = [Line2D([], [], color=color, lw=1.5, solid_capstyle='butt', label=f'{d * 45}°')
                           for d, color in enumerate(direction_colors())]
                legend_y = (region.y0 + region.y1) / 2
                fig.legend(handles=handles, ncol=1, loc='center left',
                           bbox_to_anchor=(legend_left, legend_y),
                           fontsize=6, handlelength=legend_width * fig.get_figwidth() * 72 / 6,
                           handletextpad=7 / 6, borderpad=0, borderaxespad=0, frameon=False)
                fig.text(legend_title_x, legend_y, 'Direction label', rotation=90,
                         rotation_mode='anchor', ha='center', va='center', fontsize=7)
        if dimensions == 3:
            layout_name = '3D latent LMDS'
            fig.text(.015, .012,
                     f'Seed {args.seed}; GeoTrinity: {layout_name}.  CEBRA (behavior): direction supervision.', fontsize=6)
        save_figure(fig, args.output, dpi=args.dpi or 600, bbox_inches=None)
        write_comparison_notes(args, records, dimensions=dimensions)
    finally:
        plt.close(fig)


def write_comparison_notes(args, records, *, dimensions):
    title = 'S3 · 3D Direction Comparison' if dimensions == 3 else 'S1 · Time Coloring'
    coordinate_note = ('3D results come directly from completed 3D training/layout runs rather than zero-padding or re-projecting 2D coordinates. In both branches, GeoTrinity (LMDS) uses `latent_lmds_3d` exported from the same checkpoint, while baselines use `embedding` from `seed_123_3D`.'
                       if dimensions == 3 else 'Coordinates are identical to the main figure; both GeoTrinity branches use saved 2D `latent_lmds` and all other methods use `embedding`.')
    color_note = ('Fixed `tab10` categorical colors encode original directions 0–7, with the legend arranged in a single column on the far right as 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315° (angle = original label × 45°); no time-colored block is drawn.'
                  if dimensions == 3 else 'A shared vertical `viridis` colorbar spanning 0–599 bins on the right encodes original `time_index` only, not direction.')
    panel_table = (['This figure contains four rows (22 3D embedding views in total): panel a shows averaged trials and panel b shows individual trials, with Active above Passive in each group. Only direction coloring is used, without task schematics or quantitative metrics.', '',
                    '| Panel | Coloring | Branch | Conditions (top to bottom) | Methods |', '|---|---|---|---|---|',
                    '| a | Direction | Averaged trials | Active, Passive | CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity (LMDS) |',
                    '| b | Direction | Individual trials | Active, Passive | CEBRA, MARBLE, BCNE, GeoTrinity (LMDS) |'] if dimensions == 3 else
                   ['This supplementary figure contains only the four embedding rows corresponding to main-figure panels b and c, without task schematics or d–f quantitative metrics. Averaged rows share panel a and individual rows share panel b.', '',
                    '| Supp Panel | Main Panel | Content | Methods |', '|---|---|---|---|',
                    '| a | b | Averaged · Active | CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity |',
                    '| a | b | Averaged · Passive | CEBRA, T-PHATE, MARBLE, BCNE, GeoTrinity |',
                    '| b | c | Individual · Active | CEBRA, MARBLE, BCNE, GeoTrinity |',
                    '| b | c | Individual · Passive | CEBRA, MARBLE, BCNE, GeoTrinity |'])
    legend = (f'3D Monkey embedding comparison from seed {args.seed}. Panel a shows averaged trials and panel b shows individual trials, all colored by reaching direction. Active trials are above passive trials in each group.' if dimensions == 3 else
              f'2D Monkey embedding comparison from seed {args.seed}, colored by original within-trial time indices. Panel a groups averaged active above passive trials; panel b groups individual active above passive trials. These correspond to main-figure panels b and c, respectively.')
    legend += (' GeoTrinity (LMDS) shows saved 3D layouts of the trained latent representation. Each row has an x, y, z orientation key at the left; arrows indicate coordinate directions without a numerical scale. The direction legend is shared at the far right.' if dimensions == 3 else ' GeoTrinity uses saved latent LMDS coordinates.')
    legend += ' CEBRA uses direction supervision. CEBRA and MARBLE averaged panels show post-embedding means; other averaged panels use input-averaged fits. All saved individual observations are retained. T-PHATE is shown only for averaged trials. BCNE averaged panels retain all samples as scatter without connecting terminal points. Results are descriptive full-data visualizations without biological replication or inferential statistics.'
    lines = [f'# Monkey {title}', '',
             f'[PDF]({args.output.name}.pdf) · [PNG]({args.output.name}.png)', '',
             *panel_table, '',
             '## Data and Coloring Rules', '',
             f'- Seed: {args.seed}; results root: `{args.results}`.',
             '- ' + coordinate_note,
             '- Within each block, the first two rows share method titles and a vertical Averaged trials label; the last two rows share titles and an Individual trials label, with Active and Passive labeled per row.',
             '- ' + color_note,
             ('- Each panel preserves original direction and time indices; trajectories and scatter points are colored by saved direction labels, while time indices are used only to order trajectories and compute post-embedding direction means.' if dimensions == 3 else
              '- Each panel retains its own original time support without rescaling to 0–599; line segments are colored by the midpoint of adjacent original time indices and scatter points by their saved indices.'),
             ('- Original direction labels are 0–7, mapped to angle = label × 45° for display only without adding training labels.' if dimensions == 3 else
              '- Original indices are within-trial bin labels without adding training labels. The 1-ms bin and −100 ms pre-movement onset convention come from preprocessing documentation; the colorbar directly displays raw indices.'),
             '- BCNE averaged panels use scatter markers to retain all observations and the shared terminal point without drawing long terminal jump lines; other averaged panels draw connected trajectories.',
             '- Individual panels retain all saved scatter points without subsampling. CEBRA and MARBLE averaged panels average individual embeddings by direction and `time_index`; other averaged panels use input-averaged branches.',
             '- T-PHATE is shown only for averaged trials. CEBRA (behavior) indicates supervision with original direction labels. Differences in averaging order and temporal context limit strict algorithmic attribution; this figure is a descriptive full-data visualization without inferential statistics or biological uncertainty.', '',
             '## Panel Sources and Sample Counts', '',
             '| Representation | Condition | Method | Rows | Trajectories/Trials | Time Index Range | Source |', '|---|---|---|---:|---:|---|---|']
    for record in records:
        lines.append(f'| {record["representation"]} | {record["condition"]} | {record["method"]} | {record["rows"]} | {record["trials"]} | {record["time_index_min"]}–{record["time_index_max"]} | `{record["source"]}` |')
    lines.extend(['', '## Figure legend', '',
                  legend, '',
                  '## Output and Reproduction', '',
                  f'- Python / Matplotlib; white background; PDF preserves editable text and vector trajectories with rasterized dense scatter, PNG at {args.dpi or 600} dpi.',
                  '- Only PDF, PNG, and Markdown are exported; no SVG or TIFF. No subsampling or simulated data.',
                  '- The 3D figure uses direction coloring only with a shared camera angle and the main-figure averaging order; the 2D time figure reuses the main-figure 2D coordinates.', '',
                  '```bash', f'python monkey_analysis/run_plot_supp.py --figure {args.figure} --seed {args.seed} --results {shlex.quote(str(args.results))} --output {shlex.quote(str(args.output))}', '```', ''])
    if dimensions == 3:
        lines.extend(['## 3D Viewpoint and Interpretation', '',
                      f'- Orthographic projection; elevation {args.elevation:g}°, azimuth {args.azimuth:g}°, shared across all panels. Set `--elevation` and `--azimuth` to reproduce.',
                      '- 3D bounding boxes and panes are hidden; each row shows an x, y, z orientation key on the left without numerical scale, with vertical Active/Passive labels to its left and group labels further left. Each panel uses equal unit scaling, while coordinate orientations, scales, and rotations are independent across methods. Occlusions under a fixed viewpoint should be interpreted qualitatively only.',
                      '- Scatter depth shading is disabled so direction colors remain unchanged; all saved samples are displayed.',
                      '- 3D baseline models were run independently of 2D runs; GeoTrinity 3D LMDS layouts come from the same trained encoder latent space.',
                      '- Figure width is 8.6 in, with height computed from square 3D axes and row gaps of 2, 12, and 2 mm between adjacent rows.',
                      '- Uses seed 123 only; GeoTrinity does not show 3D diffusion space, no models or layouts are refitted, and no new 3D quantitative claims are made.', ''])
    write_supp_notes(args.output, lines)


def render_seed_comparison(args):
    """Compare saved 2D latent LMDS layouts across GeoTrinity seeds."""
    layouts = (('lmds', 'GeoTrinity (LMDS)'),)
    panels = {}
    for layout, _ in layouts:
        for _, _, representation, condition in comparison.ROW_SPECS:
            for seed in args.seeds:
                source_args = argparse.Namespace(results=args.results, seed=seed)
                panels[layout, representation, condition, seed] = comparison._load_panel(
                    'GeoTrinity', representation, condition, source_args, dimensions=2,
                    geotrinity_layout=layout)

    columns = len(args.seeds)
    cell_width_mm = 7.2 * 25.4 * (.89 - .12) / (columns + .15 * (columns - 1))
    row_height_mm = min(30, cell_width_mm)
    gaps_mm = (2, 12, 2)
    heights = [value for row in range(4)
               for value in ((row_height_mm, gaps_mm[row]) if row < 3 else (row_height_mm,))]
    fig = plt.figure(figsize=(7.2, sum(heights) / .88 / 25.4), facecolor='white')
    try:
        grid = fig.add_gridspec(7, 1, height_ratios=heights, hspace=0,
                                left=.12, right=.89, bottom=.06, top=.92)
        blocks = (grid[:7],)
        colors = direction_colors()
        records = []
        for block, (layout, title) in enumerate(layouts):
            region = blocks[block].get_position(fig)
            fig.text((region.x0 + region.x1) / 2, region.y1 + .018, title,
                     ha='center', va='bottom', fontsize=8, weight='bold')
            for row, (_, condition_title, representation, condition) in enumerate(comparison.ROW_SPECS):
                row_spec = grid[(block * 4 + row) * 2]
                cells = row_spec.subgridspec(1, columns, wspace=.15)
                for column, seed in enumerate(args.seeds):
                    panel = panels[layout, representation, condition, seed]
                    axis = fig.add_subplot(cells[column])
                    if representation == 'averaged':
                        comparison._plot_averaged_panel(axis, panel, colors=colors, line_width=.6)
                    else:
                        comparison._plot_individual_panel(axis, panel, colors=colors, point_size=.18)
                    comparison._style_embedding_axis(axis, panel.coordinates, padding_fraction=.045)
                    center = (panel.coordinates.min(axis=0) + panel.coordinates.max(axis=0)) / 2
                    radius = max(np.ptp(panel.coordinates, axis=0).max() * .545, 1e-9)
                    axis.set_xlim(center[0] - radius, center[0] + radius)
                    axis.set_ylim(center[1] - radius, center[1] + radius)
                    if row in (0, 2):
                        cell = cells[column].get_position(fig)
                        fig.text((cell.x0 + cell.x1) / 2, cell.y1 + .004, f'Seed {seed}',
                                 ha='center', va='bottom', fontsize=7)
                    records.append((layout, representation, condition, seed, panel))
                region = row_spec.get_position(fig)
                if row == 0:
                    fig.text(.015, region.y1 + .004, 'ab'[block],
                             fontsize=8, weight='bold', va='top')
                fig.text(.07, (region.y0 + region.y1) / 2, condition_title, rotation=90,
                         rotation_mode='anchor', ha='center', va='center', fontsize=7)
            for first_row, label in ((0, 'Averaged trials'), (2, 'Individual trials')):
                top = grid[(block * 4 + first_row) * 2].get_position(fig).y1
                bottom = grid[(block * 4 + first_row + 1) * 2].get_position(fig).y0
                fig.text(.035, (top + bottom) / 2, label, rotation=90,
                         rotation_mode='anchor', ha='center', va='center', fontsize=7)
        handles = [Line2D([], [], color=color, lw=1.5, solid_capstyle='butt', label=f'{d * 45}°')
                   for d, color in enumerate(colors)]
        fig.legend(handles=handles, ncol=1, loc='center left', bbox_to_anchor=(.915, .5),
                   fontsize=6, handlelength=.008 * fig.get_figwidth() * 72 / 6,
                   handletextpad=7 / 6, borderpad=0, borderaxespad=0, frameon=False)
        fig.text(.985, .5, 'Direction label', rotation=90, rotation_mode='anchor',
                 ha='center', va='center', fontsize=7)
        fig.text(.015, .012, 'GeoTrinity: 2D latent layouts; independent fits, without coordinate alignment.', fontsize=6)
        save_figure(fig, args.output, dpi=args.dpi or 600, bbox_inches=None)
        write_seed_notes(args, records)
    finally:
        plt.close(fig)


def write_seed_notes(args, records):
    lines = ['# Monkey S2 · GeoTrinity 2D Comparison Across Seeds', '',
             f'[PDF]({args.output.name}.pdf) · [PNG]({args.output.name}.png)', '',
             'GeoTrinity (LMDS) saved 2D latent layouts across random seeds. By default, 4 rows × 3 columns show 12 embedding views; Active and Passive rows are shown for Averaged and Individual trials.', '',
             '| Panel | Layout | Branch | Conditions (top to bottom) |', '|---|---|---|---|',
             '| a | GeoTrinity (LMDS) | Averaged trials | Active, Passive |',
             '| a | GeoTrinity (LMDS) | Individual trials | Active, Passive |', '',
             '- Columns from left to right: ' + ', '.join(f'seed {seed}' for seed in args.seeds) + '.',
             '- Each panel reads `geotrinity/<branch>/<condition>/seed_<seed>/embedding.npz` (`latent_lmds`, 2D coordinates without falling back to default `embedding` or 3D arrays).',
             '- Across-seed variation reflects both model training and layout randomness.',
             '- Averaged trials use models trained on direction-averaged inputs; Individual trials display all individual-trial embedding points without subsampling or post-embedding averaging.',
             '- All panels share the same `tab10` direction colors with a single-column legend on the right labeled 0°–315° (original label × 45°) and a vertical Direction label to its right; averaged trajectories connect points ordered by `time_index`.',
             '- Vertical gaps between adjacent plot rows are 2, 12, 2, 15, 2, 12, and 2 mm; the shorter axis is padded to maintain square equal-aspect views without modifying any embedding coordinates.',
             '- Each panel uses equal x/y unit scaling over its own full data extent without rotation, reflection, rescaling, or Procrustes alignment; latent axis orientations and scales may vary across seeds.',
             '- This figure describes layout variation across seeds; training seeds are not biological replicates and do not support significance, confidence intervals, or quantitative stability claims. Configuration differences across runs may also affect results.',
             '- Reads existing exported artifacts only; no retraining, layout refitting, raw movement data, or metrics files are required.', '',
             '## Panel Sources', '',
             '| Layout Field | Representation | Condition | Seed | Points | Trajectories/Trials | Time Index Range (bin) | Source |',
             '|---|---|---|---:|---:|---:|---|---|']
    for layout, representation, condition, seed, panel in records:
        lines.append(f'| latent_{layout} | {representation} | {condition} | {seed} | {len(panel.coordinates)} | '
                     f'{np.unique(panel.trial_indices).size} | {panel.time_index.min()}–{panel.time_index.max()} | `{panel.source}` |')
    lines.extend(['', '## Figure legend', '',
                  'GeoTrinity 2D latent LMDS layouts across random seeds. Averaged trials are shown above individual trials, with active trials above passive trials in each group. Columns show the indicated seeds. Colors denote reaching directions, displayed in degrees in the shared right-hand legend. Averaged-trial trajectories connect consecutive saved time bins; individual-trial panels retain all saved observations. Layouts are displayed without coordinate alignment. Across-seed variation includes training and layout randomness; training seeds are computational repetitions, not independent biological replicates.', '',
                  '## Output and Reproduction', '',
                  f'- Python / Matplotlib; white background; PNG at {args.dpi or 600} dpi, PDF preserves editable text and vector trajectories with rasterized dense scatter.',
                  '- Only PDF, PNG, and Markdown are exported (no SVG or TIFF per project convention). No subsampling or simulated data.', '',
                  '```bash', f'python monkey_analysis/run_plot_supp.py --figure S2 --seeds {" ".join(map(str, args.seeds))} --results {shlex.quote(str(args.results))} --output {shlex.quote(str(args.output))}', '```', ''])
    write_supp_notes(args.output, lines)


def render_eval_seed_comparison(args):
    """Compare train/test LMDS views across seeds without fitting or alignment."""
    panels, records = load_eval_window_panels(args)
    fig = plt.figure(figsize=(210 / 25.4, 225 / 25.4), facecolor='white')
    grid = fig.add_gridspec(4, len(args.seeds), left=.115, right=.84, bottom=.075, top=.92,
                            hspace=.22, wspace=.18)
    axes = {}
    try:
        colors = direction_colors()
        for ci, condition in enumerate(('active', 'passive')):
            for column, seed in enumerate(args.seeds):
                combined = np.concatenate([panels[condition, part, seed].coordinates for part in ('train', 'test')])
                for pi, part in enumerate(('train', 'test')):
                    row = ci * 2 + pi
                    axis = fig.add_subplot(grid[row, column])
                    axes[row, column] = axis
                    panel = panels[condition, part, seed]
                    comparison._plot_individual_panel(axis, panel, colors=colors, point_size=.3, color_by='direction')
                    comparison._style_embedding_axis(axis, combined, padding_fraction=.045)
                    if row == 0:
                        axis.set_title(f'Seed {seed}', fontsize=7)
            top = grid[ci * 2, 0].get_position(fig)
            bottom = grid[ci * 2 + 1, 0].get_position(fig)
            fig.text(.018, top.y1 + .015, chr(97 + ci), fontsize=8, fontweight='bold', ha='left', va='bottom')
            fig.text(.035, (top.y1 + bottom.y0) / 2, condition.capitalize(), rotation=90,
                     rotation_mode='anchor', ha='center', va='center', fontsize=7)
            for pi, part in enumerate(('train', 'test')):
                box = grid[ci * 2 + pi, 0].get_position(fig)
                count = next(r['trials'] for r in records if r['condition'] == condition and r['partition'] == part)
                fig.text(.085, (box.y0 + box.y1) / 2, f'{part.capitalize()} ({count} trials)', rotation=90,
                         rotation_mode='anchor', ha='center', va='center', fontsize=6.5)
        handles = [Line2D([], [], color=color, lw=1.2, label=f'{d * 45}°') for d, color in enumerate(colors)]
        fig.legend(handles=handles, title='Direction', loc='center left', bbox_to_anchor=(.865, .5),
                   fontsize=6, title_fontsize=6, handlelength=1.2, handletextpad=.4, ncol=1, frameon=False)
        for ci in range(2):
            for column in range(len(args.seeds)):
                if not (np.allclose(axes[ci * 2, column].get_xlim(), axes[ci * 2 + 1, column].get_xlim())
                        and np.allclose(axes[ci * 2, column].get_ylim(), axes[ci * 2 + 1, column].get_ylim())):
                    raise ValueError('Mismatched train/test axis limits in eval comparison panel')
        save_figure(fig, args.output, dpi=args.dpi or 600, bbox_inches=None)
    finally:
        plt.close(fig)
    fig_tag = 'S2' if args.figure == 'S2' else 'S4'
    lines = [
        f'# Monkey {fig_tag} · GeoTrinity (LMDS) Held-Out Evaluation Across Seeds', '',
        f'[PDF]({args.output.name}.pdf) · [PNG]({args.output.name}.png)', '',
        'Panel a shows Active and panel b shows Passive; within each panel, the upper row is Train and the lower row is Test. Columns from left to right: ' +
        ', '.join(f'seed {seed}' for seed in args.seeds) + '.', '',
        '- Sources: `geotrinity/individual_trials/eval/<condition>/seed_<seed>/lmds/latent_train_lmds.csv` and `latent_test_lmds.csv`, corresponding to the full coordinates and direction labels of `latent_train_by_input.png` and `latent_test_by_input.png`.',
        '- Fixed eight-direction categorical colors match the main figure (angle = original direction label × 45°); no direction averaging, trajectory averaging, or subsampling. All saved train/test windows are displayed rather than only the sparse evaluation anchors.',
        '- Complete trials are split chronologically into ~80% train and ~20% test; both splits contain all eight directions. This evaluates generalization to unseen trials, not extrapolation to unseen directions.',
        '- Verified that all six runs match input file and manifest checksums with disjoint train/test trials; within each condition, raw data fingerprints, splits, and full window metadata are identical across all three seeds, and CSV coordinates at anchor timestamps match `embeddings.npz` exactly.',
        '- Train and test views within each condition and seed share identical axis limits and equal x/y unit scaling. Different seeds and conditions are trained independently without rotation, Procrustes alignment, or rescaling to a common space; absolute positions and scales are not directly comparable across models.',
        '- Test coordinates are produced by the fitted training encoder and training layout mapping. Only saved outputs are displayed, with no retraining, test layout refitting, or metric recomputation.',
        '- The three seeds are computational repetitions; this figure is descriptive and does not provide biological replication, significance, or quantitative stability claims.', '',
        '## Panel Sources and Sample Counts', '',
        '| Condition | Split | Seed | Points | Trials | Time Index Range (bin) | Source | CSV SHA256 |',
        '|---|---|---:|---:|---:|---|---|---|',
    ]
    for r in records:
        lines.append(f'| {r["condition"]} | {r["partition"]} | {r["seed"]} | {r["rows"]} | {r["trials"]} | {r["time_min"]}–{r["time_max"]} | `{r["source"]}` | `{r["sha256"]}` |')
    lines.extend([
        '', '## Figure legend', '',
        'GeoTrinity (LMDS) train and held-out trial representations across random seeds. Panel a shows active trials and panel b shows passive trials; training trials are above test trials within each panel. Columns show the indicated seeds, and colors denote the eight reaching directions. Models were trained on the first approximately 80% of complete trials and evaluated on the remaining trials. Both partitions contain all eight directions. Test coordinates were obtained with the fitted training encoder and layout. All saved training and test windows underlying latent_train_by_input and latent_test_by_input are retained, including windows between evaluation anchors. Train and test views share axis limits within each condition and seed; models are displayed without across-seed alignment. Seeds are computational repetitions.', '',
        '## Output and Reproduction', '',
        f'- Python / Matplotlib; 210 mm width; PDF preserves editable text with rasterized scatter, PNG at {args.dpi or 600} dpi; no SVG exported.', '',
        '```bash',
        f'python monkey_analysis/run_plot_supp.py --figure {fig_tag} --seeds {" ".join(map(str, args.seeds))} --results {shlex.quote(str(args.results))} --output {shlex.quote(str(args.output))}',
        '```', '',
    ])
    write_supp_notes(args.output, lines)


def render_generation(args):
    if args.reconstruction is None:
        args.reconstruction = analysis_folder(args.results, 'reconstruction', 'individual_trials', args.condition, args.seed)
    if args.generation is None:
        args.generation = analysis_folder(args.results, 'generation', 'individual_trials', args.condition, args.seed)
    reconstruction_meta = json.loads((args.reconstruction / 'manifest.json').read_text())
    generation_meta = json.loads((args.generation / 'manifest.json').read_text())
    if any(meta.get('status') != 'complete' for meta in (reconstruction_meta, generation_meta)):
        raise ValueError('Both analyses must be complete before plotting')
    for key in ('checkpoint_sha256', 'condition', 'branch', 'data'):
        if reconstruction_meta.get(key) != generation_meta.get(key):
            raise ValueError(f'Reconstruction/generation mismatch: {key}')
    plot_data, _ = _load_prepared(args.generation / 'plot_data.npz')
    figure_style()
    method_colors = {'real': '#416788', 'generated': '#ce8d56', 'template_noise': '#63966c'}
    display = {'geotrinity': 'GeoTrinity', 'template': 'Direction template', 'pca': 'PCA', 'ae': 'Autoencoder',
               'real': 'Real', 'generated': 'Generated', 'template_noise': 'Template + noise'}
    with np.load(args.reconstruction / 'geotrinity.npz') as source:
        recon = dict(source)
    with np.load(args.generation / 'trials.npz') as source:
        _ = dict(source)
    trial = np.flatnonzero(recon['direction'] == args.direction)[0]
    real, restored = recon['real'][trial], recon['reconstructed'][trial]
    limit = [min(real.min(), restored.min()), max(real.max(), restored.max())]
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 9.4), layout='constrained')
    for ax, values, title in zip(axes[0], (real, restored, real - restored),
                                 ('a  Real activity', 'b  Reconstructed', 'c  Residual')):
        residual = 'Residual' in title
        maximum = float(np.max(np.abs(values))) if residual else None
        im = ax.imshow(values.T, aspect='auto', origin='lower', extent=(-100, 500, 0, values.shape[1]),
                       cmap='coolwarm' if residual else 'viridis',
                       vmin=-max(maximum, 1e-12) if residual else limit[0],
                       vmax=max(maximum, 1e-12) if residual else limit[1], rasterized=True)
        ax.set(title=title, xlabel='Time from movement onset (ms)', ylabel='Neuron index')
        fig.colorbar(im, ax=ax, shrink=.65, label='Activity (input units)')
    channel = int(plot_data[f'd{args.direction}_channel'])
    time = np.arange(real.shape[0]) - 100
    axes[1, 0].plot(time, real[:, channel], label='Real', lw=.8)
    axes[1, 0].plot(time, restored[:, channel], label='Reconstructed', lw=.8)
    axes[1, 0].set(title=f'd  Source neuron {channel}', xlabel='Time (ms)')
    axes[1, 0].legend(fontsize=6)
    with (args.reconstruction / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    methods = list(dict.fromkeys(r['method'] for r in rows))
    for mi, method in enumerate(methods):
        values = [float(r['normalized_rmse']) for r in rows if r['method'] == method and r['normalized_rmse']]
        axes[1, 1].scatter(np.full(len(values), mi), values, s=2, alpha=.4, rasterized=True)
    axes[1, 1].set_xticks(range(len(methods)), [display[m] for m in methods], rotation=25)
    axes[1, 1].set(title='e  Per-trial reconstruction', ylabel='Normalized RMSE')
    for name, key in (('Real', 'real'), ('Generated', 'generated'), ('Template + noise', 'template_noise')):
        mean = plot_data[f'{key}_d{args.direction}_mean']
        std = plot_data[f'{key}_d{args.direction}_std']
        line, = axes[1, 2].plot(time, mean, label=name, lw=.8, color=method_colors[key])
        axes[1, 2].fill_between(time, mean - std, mean + std, color=line.get_color(), alpha=.12)
    axes[1, 2].set(title='f  Direction mean ± trial SD', xlabel='Time (ms)')
    axes[1, 2].legend(fontsize=5)
    for name in ('real', 'generated', 'template_noise'):
        acf = plot_data[f'{name}_d{args.direction}_acf']
        axes[2, 0].plot(np.arange(len(acf)), acf, label=display[name], lw=.8, color=method_colors[name])
    axes[2, 0].set(title='g  Within-trial autocorrelation', xlabel='Lag (ms)')
    axes[2, 0].legend(fontsize=5)
    with np.load(args.generation / 'statistics.npz') as stats:
        real_corr = stats[f'real_d{args.direction}_channel_correlation']
        generated_corr = stats[f'generated_d{args.direction}_channel_correlation']
        for ax, matrix, title, lim in zip(axes[3], (real_corr, generated_corr, plot_data[f'd{args.direction}_correlation_difference']),
                                          ('j  Real neuron correlations', 'k  Generated neuron correlations', 'l  Generated − real'), (1, 1, 2)):
            im = ax.imshow(matrix, origin='lower', cmap='coolwarm', vmin=-lim, vmax=lim, rasterized=True)
            ax.set(title=title, xlabel='Neuron index', ylabel='Neuron index')
            fig.colorbar(im, ax=ax, shrink=.6)
    with (args.generation / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for mi, method in enumerate(('real', 'generated', 'template_noise')):
        selected = [r for r in rows if r['method'] == method]
        axes[2, 1].scatter([int(r['direction']) + (mi - 1) * .15 for r in selected],
                           [float(r['between_trial_variance']) for r in selected], s=8, label=display[method], color=method_colors[method])
        if method != 'real':
            axes[2, 2].scatter([int(r['direction']) + (mi - 1) * .15 for r in selected],
                               [float(r['nearest_real_rmse']) for r in selected], s=8, label=display[method], color=method_colors[method])
    axes[2, 1].set(title='h  Between-trial variance', xlabel='Direction')
    axes[2, 2].set(title='i  Distance to nearest source trial', xlabel='Direction', ylabel='RMSE (input units)')
    axes[2, 1].legend(fontsize=5)
    fig.suptitle('Training reconstruction and exploratory latent interpolation', fontsize=9)
    save_figure(fig, args.output, dpi=args.dpi or 300)
    write_supp_notes(args.output, [
        '# Monkey reconstruction and exploratory interpolation', '',
        f'[PDF]({args.output.name}.pdf) · [PNG]({args.output.name}.png)', '',
        f'- Condition: {args.condition}; seed: {args.seed}; direction: {args.direction}.',
        f'- Reconstruction: `{args.reconstruction}`.',
        f'- Interpolation: `{args.generation}`.',
        '- Training-data reconstruction and interpolation of training trajectories; no held-out generation claim.',
    ])
    plt.close(fig)


def render_baseline_eval(args):
    """Plot saved baseline train/test coordinates in each original eval directory."""
    colors = direction_colors()
    titles = {'cebra': 'CEBRA', 'marble': 'MARBLE', 'bcne': 'BCNE'}
    handles = [Line2D([], [], color=color, marker='o', markersize=4, linestyle='none',
                      label=f'{direction * 45}°') for direction, color in enumerate(colors)]
    for method in args.methods or titles:
        grid = np.arange(10, 571, 20) if method == 'marble' else np.arange(600)
        time_norm = Normalize(vmin=int(grid[0]), vmax=int(grid[-1]))
        ticks = grid[::7] if method == 'marble' else [0, 150, 300, 450, 599]
        for condition in ('active', 'passive'):
            for seed in args.seeds:
                folder = args.results / method / 'individual_trials/eval' / condition / f'seed_{seed}'
                manifest = json.loads((folder / 'manifest.json').read_text())
                if (manifest.get('method'), manifest.get('condition'), manifest.get('seed'),
                        manifest.get('representation_status')) != (method, condition, seed, 'complete'):
                    raise ValueError(f'Incomplete or inconsistent eval export: {folder}')
                split_path = folder / 'split.json'
                if sha256(split_path) != manifest['files_sha256'][split_path.name]:
                    raise ValueError(f'Changed eval input: {split_path}')
                split = json.loads(split_path.read_text())
                source = folder / ('embeddings.npz' if method == 'marble' else 'visualization_embeddings.npz')
                source_hash = sha256(source)
                expected_hash = manifest['files_sha256'].get(source.name)
                if expected_hash is None:
                    provenance = json.loads(source.with_suffix('.json').read_text())
                    if ((provenance['method'], provenance['condition'], provenance['seed']) != (method, condition, seed)
                            or any(manifest['files_sha256'].get(name) != digest
                                   for name, digest in provenance['inputs_sha256'].items())):
                        raise ValueError(f'Inconsistent visualization provenance: {folder}')
                    expected_hash = provenance['sha256']
                if source_hash != expected_hash:
                    raise ValueError(f'Changed visualization input: {source}')
                with np.load(source, allow_pickle=False) as archive:
                    data = {name: archive[name] for name in archive.files}
                for part in ('train', 'test'):
                    points = data[f'{part}_embedding']
                    ids = split[f'{part}_trial_ids']
                    if points.shape != (len(ids) * grid.size, 2) or not np.isfinite(points).all():
                        raise ValueError(f'Expected finite 2D coordinates: {folder}/{part}')
                    if (not np.array_equal(data[f'{part}_trial_index'], np.repeat(ids, grid.size))
                            or not np.array_equal(data[f'{part}_time_index'], np.tile(grid, len(ids)))
                            or not np.array_equal(np.unique(data[f'{part}_direction']), np.arange(8))):
                        raise ValueError(f'Invalid trial, time or direction labels: {folder}/{part}')
                points = np.concatenate([data[f'{part}_embedding'] for part in ('train', 'test')])
                lower, upper = points.min(0), points.max(0)
                padding = np.maximum((upper - lower) * .045, 1e-6)
                xlim, ylim = np.column_stack((lower - padding, upper + padding)).tolist()
                figure_style()
                files = {}
                for part, title in (('train', 'Training set'), ('test', 'Held-out test set')):
                    xy = data[f'{part}_embedding']
                    directions = data[f'{part}_direction'].astype(int)
                    times = data[f'{part}_time_index']
                    for color_by in ('input', 'time'):
                        figure, axis = plt.subplots(figsize=(4.8, 4.1))
                        figure.subplots_adjust(left=.14, right=.81, bottom=.23, top=.83)
                        try:
                            if color_by == 'input':
                                axis.scatter(*xy.T, c=colors[directions], s=3, linewidths=0)
                                figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .02),
                                              ncol=8, fontsize=6, title='Reaching direction', title_fontsize=7)
                            else:
                                scatter_points = axis.scatter(*xy.T, c=times, s=3, linewidths=0,
                                                              cmap='viridis', norm=time_norm)
                                color_axis = figure.add_axes((.84, .23, .022, .60))
                                figure.colorbar(scatter_points, cax=color_axis, label='Time within trial (bin)',
                                                ticks=ticks)
                            axis.set(title=f'{title} ({len(split[f"{part}_trial_ids"])} trials)',
                                     xlabel='Embedding 1', ylabel='Embedding 2', xlim=xlim, ylim=ylim)
                            axis.set_aspect('equal', adjustable='box')
                            figure.suptitle(f'{titles[method]} | {condition.capitalize()} | Seed {seed}', fontsize=9)
                            name = f'latent_{part}_by_{color_by}.png'
                            figure.savefig(folder / name, dpi=args.dpi or 600)
                            files[name] = sha256(folder / name)
                        finally:
                            plt.close(figure)
                metadata = dict(method=method, condition=condition, seed=seed,
                                source=source.name, source_sha256=source_hash,
                                grid_bins=grid.tolist(), direction_colors=colors.tolist(),
                                time_color=dict(cmap='viridis', unit='bin', limits=[time_norm.vmin, time_norm.vmax]),
                                axis_limits=dict(x=xlim, y=ylim),
                                coordinates='saved 2D coordinates; no refitting or alignment',
                                train_trials=len(split['train_trial_ids']), test_trials=len(split['test_trial_ids']),
                                train_points=len(data['train_embedding']), test_points=len(data['test_embedding']),
                                files_sha256=files)
                (folder / 'visualization.json').write_text(json.dumps(metadata, indent=2) + '\n')
                print(f'Train/test visualization: {folder}', flush=True)


def render_overlap(args):
    """Overlay matching train/test coordinates for all methods and seeds."""
    out = args.output or args.results / 'figures/supp/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    requested = args.methods or list(PLOT_METHODS)
    methods = [m for m in PLOT_METHODS if m in requested]
    dpi = args.dpi or 600
    colors = direction_colors()
    sources = []
    data_root = getattr(args, 'data_root', ROOT / 'data/monkey')
    for condition in ('active', 'passive'):
        figure_style()
        fig, axes = plt.subplots(len(args.seeds), len(methods), figsize=(210 / 25.4, 190 / 25.4), squeeze=False)
        fig.subplots_adjust(left=.08, right=.985, top=.88, bottom=.16, hspace=.18, wspace=.18)
        for row, seed in enumerate(args.seeds):
            for column, method in enumerate(methods):
                folder, parts, source = load_run(args.results, data_root, method, condition, seed, space='visualization')
                sources.append(dict(method=method, condition=condition, seed=seed, **source))
                ax = axes[row, column]
                both = np.concatenate([p['features'] for p in parts])
                center = (both.min(0) + both.max(0)) / 2
                radius = max(float(np.ptp(both, axis=0).max()) * .55, 1e-8)
                for pi, part in enumerate(parts):
                    xy = part['features']
                    labels = part['direction']
                    ids = part['trial_index']
                    for trial in np.unique(ids):
                        mask = ids == trial
                        direction = int(labels[mask][0])
                        ax.plot(xy[mask, 0], xy[mask, 1], color=colors[direction], lw=.25 if pi == 0 else .45,
                                alpha=.12 if pi == 0 else .75, rasterized=True, zorder=1 + pi)
                    if pi == 0:
                        ax.scatter(xy[:, 0], xy[:, 1], edgecolors=colors[labels], facecolors='none',
                                   s=.75, linewidths=.18, alpha=.18, rasterized=True, zorder=2)
                    else:
                        ax.scatter(xy[:, 0], xy[:, 1], c=colors[labels], s=3, linewidths=0,
                                   alpha=.9, rasterized=True, zorder=3)
                ax.set(xlim=(center[0] - radius, center[0] + radius), ylim=(center[1] - radius, center[1] + radius))
                ax.set_aspect('equal', adjustable='box')
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(PLOT_NAMES[method].replace(' (', '\n('), fontsize=7)
                if column == 0:
                    ax.set_ylabel(f'Seed {seed}', fontsize=7)
        part_handles = [Line2D([], [], marker='o', mfc='white', mec='.6', color='.7', lw=.5, label='Training: light/open'),
                        Line2D([], [], marker='o', mfc='.3', color='.3', lw=.7, label='Held-out test: dark/filled')]
        fig.legend(handles=part_handles, loc='center', bbox_to_anchor=(.53, .105), ncol=2, frameon=False, fontsize=6)
        direction_handles = [Line2D([], [], color=color, lw=1.5, label=f'{d * 45}°') for d, color in enumerate(colors)]
        fig.legend(handles=direction_handles, title='Reaching direction', title_fontsize=6, loc='center',
                   bbox_to_anchor=(.53, .055), ncol=8, frameon=False, fontsize=5.5)
        fig.suptitle(f'{condition.capitalize()} | Train–test embedding overlap', fontsize=9, y=.985)
        fig.text(.08, .015, 'Same fitted model and coordinate system within each panel; all saved evaluation anchors; no alignment.', fontsize=5.5)
        for extension in ('pdf', 'png'):
            fig.savefig(out / f'train_test_overlap_{condition}.{extension}', dpi=dpi)
        plt.close(fig)
    write_json(out / 'train_test_overlap_protocol.json', dict(
        sources=sources, methods=methods, seeds=args.seeds,
        all_saved_anchors=True, no_alignment=True, no_training=True, direction_colors=colors.tolist(),
        training='light open points and lines', test='dark filled points and lines', width_mm=210, height_mm=190))
    lines = [
        '# Train-Test Visual Consistency', '',
        '[Active PDF](train_test_overlap_active.pdf) · [Active PNG](train_test_overlap_active.png)', '',
        '[Passive PDF](train_test_overlap_passive.pdf) · [Passive PNG](train_test_overlap_passive.png)', '',
        'Each column is a method and each row is a seed; within each panel, light open markers denote training points and dark filled markers denote test points, colored by movement direction. Lines connect adjacent time anchors within the same trial only.',
        'Each panel uses the original coordinates of the trained model without rotation or realignment; all 29 saved evaluation anchors are displayed. Lines between windows are connectors and do not represent additional samples.',
        'Inspect whether same-color test trajectories overlap training trajectories, whether directional sectors align, and whether test points show global shift or abnormal spread. Because methods and seeds are trained independently, differences in orientation, absolute position, or scale are not evidence of inconsistency.',
        'Visual consistency is a direct diagnostic while quantitative scores are complementary; this evaluates generalization to unseen trials of seen directions only.', '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_supp.py --figure eval-overlap --methods cebra marble bcne geotrinity`.',
    ]
    (out / 'train_test_visualization.md').write_text('\n'.join(lines) + '\n')
    index = out / 'analysis.md'
    if index.exists() and 'train_test_visualization.md' not in index.read_text():
        text = index.read_text()
        head, body = text.split('\n', 1)
        index.write_text(head + '\n\n[Inspect train-test overlap plots first](train_test_visualization.md)\n' + body)
    print(f'Train/test overlap figures saved to {out}', flush=True)

# =============================================================================
# Supplementary Quantitative Metric Figures & CLI
# =============================================================================

"""Monkey supplementary comparison metrics (S5-S9), diagnostics, and supplementary figure dispatch."""
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
import csv
from itertools import product
import argparse
from copy import copy

from geotrinity.report.plotting import plot_confusion_matrix

from run_plot_calc import (
    AVERAGED_DISPLAY,
    AVERAGED_METHODS,
)
from run_plot_calc import (
    EVAL_GEOMETRY_METRICS,
    EVAL_GEOMETRY_PREFIX,
    EVENT_BIN,
    FULL_DECODING_FIELDS,
    GRID,
    EVAL_TRAIN_TEST_METRICS as EVAL_METRICS,
    NAMES,
    PARTITIONS,
    REPRESENTATIVE_SEED,
)
from run_plot_calc import (
    AVERAGED_TABLES,
    CONDITIONS,
    FULL_DECODING_CONFUSION,
    MAIN_DISPLAY,
    NATIVE_EVAL_PANEL_PREFIX,
    PLOT_METHODS,
    PLOT_NAMES,
    RESULTS_ROOT,
    ROOT,
    SEEDS,
    _load_prepared,
    analysis_folder,
    figure_source,
    load_overview,
    load_plot_bundle as load_bundle,
    native_eval_panel_path,
    read_numeric,
    s6_sources,
    sha256,
    supplementary_sources,
    write_json,
)
supp_embeddings = sys.modules[__name__]
from run_plot_main import (
    AVERAGED_COLORS,
    COLORS,
    CONDITION_MARKERS,
    direction_colors,
    figure_style,
    neural_activity_panel,
    plot_joint_metric,
    save_figure,
    trajectory_panel,
    write_supp_notes,
)

def add_panel_label(fig, box, label):
    """Use the same upper-left placement and typography for each panel group."""
    fig.text(box.x0, box.y1 + .035, label, ha='left', va='bottom',
             fontsize=8, fontweight='bold')


def _save_s5_figure(fig, output, name, *, tight=True):
    bbox = 'tight' if tight else None
    fig.savefig(output / f'{name}.pdf', bbox_inches=bbox)
    fig.savefig(output / f'{name}.png', dpi=600, bbox_inches=bbox)
    plt.close(fig)


def draw_radial_figures(output, summary, curves, *, seed_label='seed 123', figure=None, grid=None):
    methods = ('hand_position',) + AVERAGED_METHODS
    names = dict(AVERAGED_DISPLAY, hand_position='Measured hand position')
    direction_colors = plt.get_cmap('tab10')(mpl.colors.Normalize(0, 7)(np.arange(8)))
    upper = max(r['normalized_radius'] + (r.get('normalized_radius_sd') or 0) for r in curves) * 1.05
    lower = min(0, min(r['normalized_radius'] - (r.get('normalized_radius_sd') or 0) for r in curves) * 1.05)
    embedded = figure is not None
    if embedded:
        fig = figure
        layout = grid.subgridspec(2, len(methods), wspace=.22, hspace=.50)
        axes = np.empty((2, len(methods)), dtype=object)
        for ci in range(2):
            for j in range(len(methods)):
                shared = {} if ci == j == 0 else dict(sharex=axes[0, 0], sharey=axes[0, 0])
                axes[ci, j] = fig.add_subplot(layout[ci, j], **shared)
                axes[ci, j].tick_params(labelleft=j == 0, labelbottom=ci == 1)
    else:
        fig, axes = plt.subplots(2, len(methods), figsize=(240 / 25.4, 110 / 25.4), sharex=True, sharey=True)
    for ci, condition in enumerate(CONDITIONS):
        for ax, method in zip(axes[ci], methods):
            for d in range(8):
                rows = [r for r in curves if r['condition'] == condition and r['method'] == method and r['direction'] == d]
                ax.plot([r['time_ms'] for r in rows], [r['normalized_radius'] for r in rows],
                        color=direction_colors[d], lw=.85, label=f'{45 * d}°')
                if 'normalized_radius_sd' in rows[0]:
                    x = np.array([r['time_ms'] for r in rows])
                    y = np.array([r['normalized_radius'] for r in rows])
                    sd = np.array([r['normalized_radius_sd'] for r in rows])
                    ax.fill_between(x, y - sd, y + sd, color=direction_colors[d], alpha=.12, linewidth=0)
                    for seed in (123, 456, 789):
                        ax.plot(x, [r[f'normalized_radius_seed_{seed}'] for r in rows],
                                color=direction_colors[d], lw=.4, alpha=.25)
            ax.axvline(0, color='.7', ls=':', lw=.6)
            if ci == 0:
                ax.set_title(names[method], fontsize=7)
            ax.set_ylim(lower, upper)
            ax.set_xticks([0, 200, 400])
        axes[ci, 0].set_ylabel(condition.capitalize(), fontsize=8)
    if embedded:
        box = grid.get_position(fig)
        add_panel_label(fig, box, 'a')
        fig.text((box.x0 + box.x1) / 2, box.y1 + .035, 'Radial expansion',
                 fontsize=8, ha='center', va='bottom')
        fig.text(.018, (box.y0 + box.y1) / 2, 'Radius / representation-wide RMS radius',
                 fontsize=7, rotation=90, va='center')
        fig.text((box.x0 + box.x1) / 2, box.y0 - .040, 'Time from movement onset (ms)', fontsize=7, ha='center')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=1, loc='center left', fontsize=7,
                   bbox_to_anchor=(box.x1 + .018, (box.y0 + box.y1) / 2),
                   title='Direction', title_fontsize=7, frameon=False)
        return
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=8, loc='lower center', fontsize=7,
               bbox_to_anchor=(.5, .01), frameon=False)
    fig.supxlabel('Time from movement onset (ms)', fontsize=7, y=.105)
    fig.supylabel('Radius / representation-wide RMS radius', fontsize=7, x=.008)
    fig.suptitle(f'Normalized radial expansion | {seed_label}', fontsize=9)
    fig.subplots_adjust(left=.085, right=.99, top=.82, bottom=.25, wspace=.18, hspace=.5)
    _save_s5_figure(fig, output, 'radial_expansion')


def draw_combined_comparison(output, rows, neighbors, radial_time, rank_summary, shift_summary,
                             *, seed_label='seed 123', figure=None, grid=None):
    """Four metric columns, with Active above Passive and one algorithm palette."""
    embedded = figure is not None
    fig = figure if embedded else plt.figure(figsize=(340 / 25.4, 120 / 25.4))
    if grid is None:
        grid = fig.add_gridspec(1, 1, left=.075, right=.85, bottom=.22, top=.85)[0]
    layout = grid.subgridspec(2, 4, wspace=.65, hspace=.65)
    axes = np.empty((2, 4), dtype=object)
    for ci in range(2):
        for j in range(4):
            axes[ci, j] = fig.add_subplot(layout[ci, j], **({} if ci == 0 else dict(sharex=axes[0, j], sharey=axes[0, j])))
    fields = (('hand_radius_pearson', 'Hand-radius Pearson r ↑', 'Pearson r'),
              ('radial_shift_delta_pearson', 'Radial alignment contrast Δr ↑', 'Δr'))
    for j, (field, title, ylabel) in enumerate(fields):
        for ci, condition in enumerate(CONDITIONS):
            ax = axes[ci, j]
            for mi, method in enumerate(AVERAGED_METHODS):
                row = next(r for r in rows if r['condition'] == condition and r['method'] == method)
                value = float(row[field]) if row[field] is not None else np.nan
                ax.scatter(mi, value, color=AVERAGED_COLORS[method], s=16, zorder=3)
                if field + '_sd' in row:
                    sd = float(row[field + '_sd']) if row[field + '_sd'] is not None else np.nan
                    ax.errorbar(mi, value, yerr=sd, fmt='none', ecolor=AVERAGED_COLORS[method], elinewidth=.8, capsize=2)
                    for si, seed in enumerate((123, 456, 789)):
                        raw = row[field + f'_seed_{seed}']
                        ax.scatter(mi + (si - 1) * .12, float(raw) if raw is not None else np.nan,
                                   color=AVERAGED_COLORS[method], s=5, alpha=.65, zorder=2)
            ax.set_xticks(range(len(AVERAGED_METHODS)), [AVERAGED_DISPLAY[m] for m in AVERAGED_METHODS],
                          rotation=55, ha='right', rotation_mode='anchor', fontsize=6)
            ax.set_xlim(-.5, len(AVERAGED_METHODS) - .5)
            ax.set_ylabel(ylabel)
            ax.grid(axis='y', alpha=.15)
            if field == 'radial_shift_delta_pearson':
                ax.axhline(0, color='.7', ls=':', lw=.6)
        bounds = [float(r[field]) + (r.get(field + '_sd') or 0) for r in rows if r[field] is not None]
        lower = [float(r[field]) - (r.get(field + '_sd') or 0) for r in rows if r[field] is not None]
        if bounds:
            low = min(lower)
            high = max(bounds)
            pad = max((high - low) * .12, .03)
            axes[0, j].set_ylim(min(0, low - pad), high + pad)
        axes[0, j].set_title(title, fontsize=7, loc='center')
    for ci, condition in enumerate(CONDITIONS):
        cdf_ax, shift_ax = axes[ci, 2:]
        for method in AVERAGED_METHODS:
            selected = [r for r in neighbors if r['condition'] == condition and r['method'] == method]
            if 'cdf' in selected[0]:
                x = np.array([r['absolute_time_gap_ms'] for r in selected])
                y = np.array([r['cdf'] for r in selected])
                sd = np.array([r['cdf_sd'] for r in selected])
                cdf_ax.step(x, y, where='post', color=AVERAGED_COLORS[method], lw=1, label=AVERAGED_DISPLAY[method])
                cdf_ax.fill_between(x, y - sd, y + sd, step='post', color=AVERAGED_COLORS[method], alpha=.13, linewidth=0)
                for seed in (123, 456, 789):
                    cdf_ax.step(x, [r[f'cdf_seed_{seed}'] for r in selected], where='post', color=AVERAGED_COLORS[method], lw=.45, alpha=.3)
            else:
                gaps = np.sort([r['absolute_time_gap_ms'] for r in selected])
                cdf_ax.step(gaps, np.arange(1, len(gaps) + 1) / len(gaps), where='post', color=AVERAGED_COLORS[method], lw=1, label=AVERAGED_DISPLAY[method])
            shifts = [r for r in shift_summary if r['condition'] == condition and r['method'] == method]
            x = np.array([r['shift_ms'] for r in shifts])
            y = np.array([r['pearson'] for r in shifts], dtype=float)
            shift_ax.plot(x, y, color=AVERAGED_COLORS[method], lw=1)
            if 'pearson_sd' in shifts[0]:
                sd = np.array([r['pearson_sd'] for r in shifts], dtype=float)
                shift_ax.fill_between(x, y - sd, y + sd, color=AVERAGED_COLORS[method], alpha=.13, linewidth=0)
                for seed in (123, 456, 789):
                    shift_ax.plot(x, [r[f'pearson_seed_{seed}'] for r in shifts], color=AVERAGED_COLORS[method], lw=.45, alpha=.3)
        cdf_ax.set(ylabel='Cumulative fraction', xlim=(0, 560))
        cdf_ax.set_xticks([0, 200, 400])
        shift_ax.set(ylabel='Pearson r', xlim=(-280, 280))
        shift_ax.set_xticks([-200, 0, 200])
        shift_ax.axvline(0, color='.6', ls=':', lw=.6)
    cdf_low = min([0] + [r['cdf'] - r['cdf_sd'] for r in neighbors if 'cdf' in r])
    cdf_high = max([1.02] + [r['cdf'] + r['cdf_sd'] for r in neighbors if 'cdf' in r])
    axes[0, 2].set_ylim(cdf_low, cdf_high)
    valid = [r for r in shift_summary if r['pearson'] is not None]
    axes[0, 3].set_ylim(min([-1.05] + [r['pearson'] - (r.get('pearson_sd') or 0) for r in valid]),
                       max([1.05] + [r['pearson'] + (r.get('pearson_sd') or 0) for r in valid]))
    axes[0, 2].set_title('Neighbor time gaps', fontsize=7, loc='center')
    axes[0, 3].set_title('Radial shift', fontsize=7, loc='center')
    for ci in range(2):
        axes[ci, 2].set_xlabel('Neighbor time gap (ms)')
        axes[ci, 3].set_xlabel('Hand-reference delay (ms)')
    for j in range(4):
        add_panel_label(fig, axes[0, j].get_position(), chr(98 + j))
        axes[0, j].tick_params(labelbottom=True)
    for ci, condition in enumerate(CONDITIONS):
        box = axes[ci, 0].get_position()
        fig.text(.008, (box.y0 + box.y1) / 2, condition.capitalize(), fontsize=8,
                 rotation=90, rotation_mode='anchor', ha='center', va='center')
    box = grid.get_position(fig)
    fig.legend(*axes[0, 2].get_legend_handles_labels(), loc='center left',
               bbox_to_anchor=(box.x1 + .018, (box.y0 + box.y1) / 2), ncol=1,
               fontsize=7, title='Algorithm', title_fontsize=7, frameon=False)
    if not embedded:
        _save_s5_figure(fig, output, 'algorithm_comparison')


def draw_averaged_comparison(output, rows, neighbors, curves, ranks, shifts,
                             *, seed_label='seed 123', stem='monkey_supp_S5'):
    """Radial trajectories above four paired-condition metric columns."""
    fig = plt.figure(figsize=(210 / 25.4, 230 / 25.4))
    radial = fig.add_gridspec(1, 1, left=.075, right=.85, bottom=.63, top=.87)[0]
    metrics = fig.add_gridspec(1, 1, left=.075, right=.85, bottom=.12, top=.49)[0]
    draw_radial_figures(output, [], curves, seed_label=seed_label, figure=fig, grid=radial)
    draw_combined_comparison(output, rows, neighbors, curves, ranks, shifts,
                             seed_label=seed_label, figure=fig, grid=metrics)
    fig.suptitle('Averaged-trial visualization comparison', fontsize=10, y=.99)
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() not in tuple('abcde'):
            text.set_fontsize(max(5, text.get_fontsize() * .8))
    _save_s5_figure(fig, output, stem, tight=False)


def render_s5(results, output):
    folder = results / 'figures/calc/averaged_metrics'
    protocol = json.loads((folder / 'protocol.json').read_text())
    if protocol.get('status') != 'complete' or protocol.get('seeds') != [123, 456, 789]:
        raise ValueError('S5 requires complete averaged metrics for seeds 123, 456 and 789.')
    paths = [folder / name for name in AVERAGED_TABLES]
    for path in paths:
        if protocol['output_sha256'].get(path.name) != sha256(path):
            raise ValueError(f'Changed or untracked S5 source: {path}')
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 7,
                         'axes.labelsize': 7, 'axes.titlesize': 7, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    output.parent.mkdir(parents=True, exist_ok=True)
    draw_averaged_comparison(output.parent, *map(read_numeric, paths), stem=output.name)
    write_supp_notes(output, [
        '# Monkey S5 · Quantitative Comparison of 2D Averaged-Trial Visualizations', '',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png)', '',
        'Panel a shows radial unfolding. Panels b–e show hand-radius correlation, radial-shuffle control, temporal neighbor gap, and radial-shuffle correlation in order. '
        'Active is above Passive in each column, summarized across seeds 123, 456, and 789.', '',
        '[Source tables and metric notes](../calc/averaged_metrics/analysis.md) · [Calculation protocol](../calc/averaged_metrics/protocol.json)', '',
        'Compute source tables: `python monkey_analysis/run_plot_calc.py averaged-metrics`.', '',
        'Plot figure: `python monkey_analysis/run_plot_supp.py --figure S5`.',
    ])


def draw_pointcloud(axes, joint, migrated_joint, *, metrics=None):
    """Draw the point-cloud metrics in reading order."""
    fields = (
        ('density_overlap', 'Direction density\noverlap ↓', 'Overlap coefficient', (0, 1.02), 1.),
        ('adjusted_purity', 'Cross-trial local\ndirection purity ↑', 'Chance-adjusted purity', (-.15, 1.02), 20),
        ('direction_purity', 'Direction-neighbour\npurity ↑', 'Purity', (0, 1.02), None),
        ('successor_recall', 'Temporal successor\nrecall ↑', 'Recall', (0, 1.02), None),
    )
    fields = [field for field in fields if metrics is None or field[0] in metrics]
    for label, ax, (metric, title, ylabel, limits, parameter) in zip('abcd'[:len(fields)], axes, fields, strict=True):
        records = migrated_joint if parameter is None else [
            r for r in joint if r['period'] == 'post' and r['parameter'] == parameter
        ]
        for ci, condition in enumerate(('active', 'passive')):
            for mi, method in enumerate(PLOT_METHODS):
                r = next(r for r in records if r['condition'] == condition
                         and r['method'] == method and r['metric'] == metric)
                color = COLORS[method]
                x = mi + (ci - .5) * .20
                ax.errorbar(x, r['value'], yerr=r['seed_sd'], color=color,
                            fmt='o' if ci == 0 else 's', mfc=color if ci == 0 else 'white',
                            ms=4, lw=.9, capsize=2)
                for seed in (123, 456, 789):
                    ax.plot(x, r[f'seed_{seed}'], '.', color=color, ms=2)
        ax.set_xticks(range(4), [PLOT_NAMES[m].replace(' (', '\n(') for m in PLOT_METHODS])
        ax.tick_params(axis='both', labelsize=5.5)
        ax.set_title(title, fontsize=6.5, pad=6)
        ax.set_ylabel(ylabel, fontsize=6)
        ax.set_ylim(limits)
        if parameter is not None:
            ax.axhline(0, color='.6', ls=':', lw=.6)
        ax.grid(axis='y', alpha=.15)
        ax.text(-.16, 1.08, label, transform=ax.transAxes, fontsize=8, fontweight='bold')


def draw_decoding(axes, joint, *, labels='abcd', metrics=None):
    """Draw the four full-window decoding metrics."""
    selected = [r for r in joint if r['period'] == 'all']
    fields = [field for field in FULL_DECODING_FIELDS if metrics is None or field[0] in metrics]
    for label, ax, (metric, title, ylabel) in zip(labels, axes, fields, strict=True):
        plot_joint_metric(ax, selected, metric)
        ax.set_ylabel(ylabel, fontsize=6)
        ax.tick_params(axis='both', labelsize=5.5)
        ax.set_title(title, fontsize=6.5, pad=6)
        ax.text(-.16, 1.08, label, transform=ax.transAxes, fontsize=8, fontweight='bold')
        if metric == 'direction_balanced_accuracy':
            ax.set_ylim(0, 1.02)
            ax.axhline(.125, color='.6', ls=':', lw=.6)
        elif metric == 'direction_circular_mae':
            ax.set_ylim(0, 180)
        elif metric == 'position_r2':
            ax.axhline(0, color='.6', ls=':', lw=.6)
        else:
            ax.set_ylim(bottom=0)


def draw_native_eval(axes, rows, names):
    """Pair Train OOF and Test within each algorithm, condition and seed."""
    expected = {(m, c, split, k) for m in PLOT_METHODS for c in CONDITIONS
                for split in PARTITIONS for k in EVAL_METRICS}
    selected = [r for r in rows if r['metric'] in EVAL_METRICS]
    lookup = {(r['method'], r['condition'], r['split'], r['metric']): r for r in selected}
    if (lookup.keys() != expected or len(selected) != len(expected)
            or any(r['n_seeds'] != len(SEEDS) for r in selected)):
        raise ValueError('Complete three-seed native Train OOF and Test scores required')
    fields = ('mean', 'seed_sd', *(f'seed_{seed}' for seed in SEEDS))
    if not np.isfinite(np.array([[r[field] for field in fields] for r in selected], dtype=float)).all():
        raise ValueError('Nonfinite native Eval scores')

    for ax, label, metric, title in zip(
            axes, 'no', EVAL_METRICS, ('Position decoding R²', 'Direction balanced accuracy'),
            strict=True):
        for i, method in enumerate(PLOT_METHODS):
            color = COLORS[method]
            for condition, offsets in zip(CONDITIONS, ((-.34, -.10), (.10, .34)), strict=True):
                x = i + np.asarray(offsets)
                pair = [lookup[method, condition, split, metric] for split in PARTITIONS]
                runs = [[r[f'seed_{seed}'] for seed in SEEDS] for r in pair]
                ax.plot(x, runs, color=color, alpha=.27, lw=.55)
                ax.scatter(np.repeat(x, len(SEEDS)), np.ravel(runs), s=5, color=color, alpha=.45)
                ax.errorbar(x, [r['mean'] for r in pair], yerr=[r['seed_sd'] for r in pair],
                            color=color, marker=CONDITION_MARKERS[condition],
                            mfc=color if condition == 'active' else 'white',
                            ms=3.6, lw=1, capsize=1.6, zorder=4)
        ax.set_xticks(range(len(PLOT_METHODS)),
                      [names[m].replace(' (', '\n(') for m in PLOT_METHODS])
        ax.set_xlim(-.5, len(PLOT_METHODS) - .5)
        ax.set_title(title, fontsize=7, pad=6)
        ax.set_ylabel('R²' if metric == 'position_r2' else 'Balanced accuracy', fontsize=6)
        ax.grid(axis='y', alpha=.15)
        ax.axhline(0 if metric == 'position_r2' else .125, color='.6', ls=':', lw=.6)
        if metric == 'direction_balanced_accuracy':
            ax.set_ylim(0, 1.02)
        ax.text(-.08, 1.08, label, transform=ax.transAxes, fontsize=8, fontweight='bold')


def render_s6(results, output):
    root = results / 'figures/calc'
    sources = s6_sources(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary, native, cloud, migrated, decoded, eval_scores = map(read_numeric, sources)
    native_protocol = json.loads((root / 'latent_protocol.json').read_text())
    if native_protocol.get('status') != 'complete' or native_protocol.get('seeds') != [123, 456, 789]:
        raise ValueError('Complete three-seed native results required')
    eval_protocol_path = sources[-1].with_name('native_protocol.json')
    eval_protocol = json.loads(eval_protocol_path.read_text())
    if (eval_protocol.get('space') != 'native' or eval_protocol.get('seeds') != list(SEEDS)
            or eval_protocol.get('k') != 30 or eval_protocol.get('metric') != 'euclidean'
            or eval_protocol.get('weights') != 'uniform'
            or any(run.get('status') != 'complete' for run in eval_protocol['sources'])):
        raise ValueError('Complete native Eval with uniform Euclidean 30-NN required')
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6, 'axes.labelsize': 6.5,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    width_mm, height_mm = 210, 278
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    grid = fig.add_gridspec(5, 1, left=.09, right=.975, bottom=23.1 / height_mm,
                            top=1 - 29.5 / height_mm, hspace=1.05, height_ratios=(1, 1, 1, 1, 1.42))
    axes = [grid[row].subgridspec(1, 3, wspace=.55).subplots() for row in range(3)]
    native_names = PLOT_NAMES | dict(geotrinity='GeoTrinity')
    cloud_metrics = ('density_overlap', 'adjusted_purity', 'successor_recall')
    draw_pointcloud(axes[0], cloud, migrated, metrics=cloud_metrics)
    geometry_fields = (
        ('hand_radius_pearson', 'Hand-radius r ↑', 'Pearson r'),
        ('radial_shift_delta', 'Radial shift contrast Δr ↑', 'Δr'),
        ('direction_geometry_post', 'Post-onset direction geometry ρ ↑', 'Spearman ρ'),
    )
    native_fields = (
        ('radial_profile_nrmse', 'Radial progress NRMSE ↓', 'NRMSE'),
        ('continuity_k5', 'Temporal continuity (k = 5) ↑', 'Continuity'),
        ('direction_relation_spearman', 'Direction relation ρ ↑', 'Spearman ρ'),
    )
    for row, records, fields, names, labels in (
            (1, summary, geometry_fields, PLOT_NAMES, 'def'),
            (2, native, native_fields, native_names, 'ghi')):
        for ax, (metric, title, ylabel), label in zip(axes[row], fields, labels, strict=True):
            plot_joint_metric(ax, records, metric, names=names)
            ax.set_title(title, fontsize=7, pad=6)
            ax.set_ylabel(ylabel, fontsize=6)
            ax.text(-.16, 1.08, label, transform=ax.transAxes, fontsize=8, fontweight='bold')
    decoding_metrics = ('direction_circular_mae', 'position_nrmse',
                        'position_r2', 'direction_balanced_accuracy')
    decoding_axes = grid[3].subgridspec(1, 4, wspace=.58).subplots()
    draw_decoding(decoding_axes[[3, 0, 2, 1]], decoded, labels='mjlk')
    eval_axes = grid[4].subgridspec(1, 2, wspace=.35).subplots()
    draw_native_eval(eval_axes, eval_scores, native_names)
    for ax in fig.axes:
        ax.tick_params(axis='both', labelsize=5.5)
    for first, heading in zip(
            [*(row[0] for row in axes), decoding_axes[0], eval_axes[0]],
            ('2D point-cloud and temporal structure', '2D behavioral geometry',
             'Native hidden-space structure', 'Full-data 2D decoding', 'Native Eval decoding'), strict=True):
        fig.text(.09, first.get_position().y1 + 10.9 / height_mm, heading, fontsize=8, weight='bold')
    fig.text(.975, eval_axes[0].get_position().y1 + 10.9 / height_mm,
             'Train OOF → Test', ha='right', fontsize=6)
    handles = [Line2D([], [], marker=CONDITION_MARKERS[c], color='.35', linestyle='',
                      markerfacecolor='.35' if c == 'active' else 'white', label=c.capitalize())
               for c in CONDITIONS]
    fig.legend(handles=handles, loc='upper right', ncol=2, frameon=False, fontsize=7)
    fig.savefig(output.with_suffix('.pdf'), dpi=600)
    fig.savefig(output.with_suffix('.png'), dpi=600)
    plt.close(fig)

    panel_sources = (
        ('2d', cloud_metrics[:2], sources[2]),
        ('2d', cloud_metrics[2:], sources[3]),
        ('2d', [field[0] for field in geometry_fields], sources[0]),
        ('native', [field[0] for field in native_fields], sources[1]),
        ('2d_decoding', decoding_metrics, sources[4]),
        ('native_eval_decoding', EVAL_METRICS, sources[5]),
    )
    panels = [dict(space=space, metric=metric, source=str(source.relative_to(root.parent)))
              for space, metrics, source in panel_sources for metric in metrics]
    for label, panel in zip('abcdefghijklmno', panels, strict=True):
        panel['label'] = label
        if panel['space'] == 'native_eval_decoding':
            panel['splits'] = list(PARTITIONS)
    write_json(root / 'individual_trials_comparison_protocol.json', dict(
        width_mm=width_mm, height_mm=height_mm, row_panels=[3, 3, 3, 4, 2], methods=list(PLOT_METHODS),
        names=PLOT_NAMES, native_names=native_names, colors=COLORS, conditions=CONDITION_MARKERS,
        seeds=[123, 456, 789], aggregation='mean and sample SD over seeds',
        no_metric_recomputation=True, no_training=True, panels=panels,
        native_eval_protocol_sha256=sha256(eval_protocol_path),
        sources_sha256={str(path.relative_to(root.parent)): sha256(path) for path in sources},
        implementation_sha256=sha256(Path(__file__))))
    lines = [
        '# Monkey S6 · Individual-Trial Quantitative Comparison', '',
        '[PDF](../supp/monkey_supp_S6.pdf) · [PNG](../supp/monkey_supp_S6.png)', '',
        'Panels a–c compare 2D density overlap, cross-trial direction purity, and temporal successor recall. Panels a and b use post-movement anchors, while c uses the full window.',
        'Panels d–f compare 2D hand-radius correlation, radial time-shuffle control, and post-movement between-direction geometry. Main-figure panel g uses the full window for between-direction geometry.',
        'Panels g–i compare native hidden-space radial progression error, temporal continuity, and between-direction trajectory geometry.',
        'Panels j–m compare full-window direction circular error, position NRMSE, position R², and direction balanced accuracy. Panels l and m correspond to earlier main panels i and j. Representations are fitted on all trials, and decoders use an 80/20 complete-trial split. GeoTrinity uses 2D LMDS coordinates.',
        'Panels n and o compare native Eval position R² and direction balanced accuracy. Within each method, the left group is Active and the right group is Passive. '
        'Within each group, the left point is Train OOF and the right point is Test, with thin lines connecting the same seed. Main-figure panels i and j use these Test scores.',
        'Native representations are fitted on outer training trials only. Train OOF runs 3-fold complete-trial out-of-fold decoder validation on the fixed representation. '
        'Test fits the decoder on all outer training trials and scores on the chronologically held-out 20% complete trials. '
        'Differences between the two scores may also reflect distribution shift between train and test trials.',
        'Each metric shows mean and sample SD across 3 model runs. Panel and data provenance are recorded in [output protocol](individual_trials_comparison_protocol.json).', '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_supp.py --figure S6`.',
    ]
    (root / 'individual_trials_comparison.md').write_text('\n'.join(lines) + '\n')
    index = root / 'analysis.md'
    text = index.read_text() if index.is_file() else '# Monkey Individual-Trial Structural Analysis\n'
    if 'individual_trials_comparison.md' not in text:
        text = text.replace('\n', '\n\n[Combined A4-width summary figure and notes](individual_trials_comparison.md) · [PDF](../supp/monkey_supp_S6.pdf) · [PNG](../supp/monkey_supp_S6.png)\n', 1)
    text = text.replace('](individual_trials_comparison.pdf)', '](../supp/monkey_supp_S6.pdf)').replace('](individual_trials_comparison.png)', '](../supp/monkey_supp_S6.png)')
    index.write_text(text)
    write_supp_notes(output, [
        '# Monkey S6 · Individual-Trial Quantitative Comparison', '',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png)', '', '',
        *[line.replace('](individual_trials_comparison_protocol.json)', '](../calc/individual_trials_comparison_protocol.json)') for line in lines[4:11]], '',
        '[Full analysis notes](../calc/individual_trials_comparison.md) · '
        '[Sources and panel protocol](../calc/individual_trials_comparison_protocol.json)', '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_supp.py --figure S6`.',
    ])
    print(f'Saved Monkey S6: {output.with_suffix(".pdf")}', flush=True)


def draw_direction_means(fig, curves, *, right_legends=False):
    """Draw direction means into a figure or subfigure."""
    colors = direction_colors()
    grid = fig.add_gridspec(
        2, 4, left=.09, right=.88 if right_legends else .98,
        bottom=.12 if right_legends else .22,
        top=.88 if right_legends else .79, wspace=.32,
        hspace=.22 if right_legends else .40,
        height_ratios=(2, 1) if right_legends else None,
    )
    axes = grid.subplots()
    for ci, condition in enumerate(('active', 'passive')):
        bounds = []
        for mi, method in enumerate(PLOT_METHODS):
            ax = axes[ci, mi]
            for d in range(8):
                rows = sorted((r for r in curves if r['method'] == method and r['condition'] == condition and r['direction'] == d),
                              key=lambda r: r['time_index'])
                truth = np.array([[r['true_x'], r['true_y']] for r in rows])
                prediction = np.array([[r['predicted_x'], r['predicted_y']] for r in rows])
                ax.plot(*truth.T, color=colors[d], lw=1.0, zorder=2)
                for seed in (123, 456, 789):
                    path = np.array([[r[f'seed_{seed}_x'], r[f'seed_{seed}_y']] for r in rows])
                    ax.plot(*path.T, color=colors[d], lw=.45, ls='--', alpha=.22, zorder=1)
                    bounds.append(path)
                ax.plot(*prediction.T, color=colors[d], lw=1.1, ls='--', zorder=3)
                bounds.extend((truth, prediction))
            ax.set_aspect('equal', adjustable='box')
            if not right_legends or ci == 1:
                ax.set_xlabel('Hand x (input units)', fontsize=6)
            if right_legends:
                ax.set_anchor('S' if ci == 0 else 'N')
            ax.tick_params(labelsize=5.5)
            if mi == 0:
                ax.set_ylabel(condition.capitalize() + '\nHand y (input units)', fontsize=6)
            if ci == 0:
                ax.set_title(PLOT_NAMES[method].replace(' (', '\n('), color=COLORS[method], fontsize=7)
                box = ax.get_position()
                fig.text(box.x0 - .02, box.y1 + .065, chr(97 + mi), fontsize=9, fontweight='bold')
        points = np.concatenate(bounds)
        low = points.min(axis=0)
        high = points.max(axis=0)
        pad = (high - low) * .07
        for ax in axes[ci]:
            ax.set_xlim(low[0] - pad[0], high[0] + pad[0])
            ax.set_ylim(low[1] - pad[1], high[1] + pad[1])
    if right_legends:
        legend_axis = fig.add_axes((.91, .35, .075, .30), frameon=False)
        legend_axis.set_axis_off()
        for x, label, linestyle in ((.39, 'True mean', '-'), (.61, 'Decoded mean', '--')):
            legend_axis.plot([x, x], [.08, .28], transform=legend_axis.transAxes,
                             color='.35', lw=1, ls=linestyle, clip_on=False)
            legend_axis.text(x, .34, label, rotation=90, rotation_mode='anchor',
                             transform=legend_axis.transAxes, fontsize=5.5, ha='left', va='center')
    else:
        fig.legend(handles=[Line2D([], [], color=colors[d], label=f'{45 * d}°', lw=1.2) for d in range(8)],
                   loc='upper center', bbox_to_anchor=(.54, .95), frameon=False, ncol=8, fontsize=6, handlelength=1.2, columnspacing=1.2)
        fig.legend(handles=[Line2D([], [], color='.3', lw=1, label='True mean'),
                            Line2D([], [], color='.3', lw=1.1, ls='--', label='Decoded mean (3 seeds)'),
                            Line2D([], [], color='.3', alpha=.25, lw=.6, ls='--', label='Individual seed means')],
                   loc='upper center', bbox_to_anchor=(.54, .995), frameon=False, ncol=3, fontsize=6)
    fig.text(.09, .88, 'Direction means of decoder-test trials | full-data 2D representations | −90 to 470 ms', fontsize=7)
    counts = {c: [next(r['test_trials'] for r in curves if r['condition'] == c and r['direction'] == d) for d in range(8)] for c in ('active', 'passive')}
    fig.text(.09, .12, 'Test trials by direction 0°, 45°, …, 315°:', fontsize=6)
    fig.text(.09, .085, 'Active: ' + ', '.join(map(str, counts['active'])) + '; Passive: ' + ', '.join(map(str, counts['passive'])) + '. Passive 90°: one trial.', fontsize=6)
    fig.text(.09, .045, 'True trajectories averaged once; predictions averaged after decoding. Axes shared within condition.', fontsize=6)


def draw_confusion(fig, records, *, representation_scope='eval', left=.10, wspace=.25):
    """Draw row-normalized direction confusion into a figure or subfigure."""
    grid = fig.add_gridspec(2, 4, left=left, right=.88, bottom=.16, top=.83, wspace=wspace, hspace=.45)
    axes = grid.subplots()
    for ci, condition in enumerate(('active', 'passive')):
        for mi, method in enumerate(PLOT_METHODS):
            matrices = []
            for seed in (123, 456, 789):
                matrix = np.zeros((8, 8))
                for r in records:
                    if r['condition'] == condition and r['method'] == method and r['seed'] == seed:
                        matrix[r['true_direction'], r['predicted_direction']] = r['count']
                if np.any(matrix.sum(axis=1) == 0):
                    raise ValueError('Missing test direction in confusion matrix')
                matrices.append(matrix / matrix.sum(axis=1, keepdims=True))
            ax = axes[ci, mi]
            im = plot_confusion_matrix(
                np.mean(matrices, axis=0),
                class_names=[str(d * 45) for d in range(8)],
                ax=ax,
                cmap='Blues',
                vmin=0,
                vmax=1,
                xlabel='Predicted direction (°)',
                ylabel=None,
                xtick_rotation=90,
            )
            ax.tick_params(labelsize=5.5)
            ax.xaxis.label.set_fontsize(6)
            if mi == 0:
                ax.set_ylabel(condition.capitalize() + '\nTrue direction (°)', fontsize=6)
            if ci == 0:
                ax.set_title(PLOT_NAMES[method].replace(' (', '\n('), fontsize=7, color=COLORS[method])
    cax = fig.add_axes((.92, .23, .015, .52))
    bar = fig.colorbar(im, cax=cax)
    bar.set_label('Within-direction fraction', fontsize=6)
    bar.ax.tick_params(labelsize=6)
    title = ('Full-data 2D representations; decoder-test confusion averaged over three model seeds'
             if representation_scope == 'full' else 'Direction decoding; row-normalized confusion matrices, averaged over three model seeds')
    fig.text(.10, .93, title, fontsize=7)
    fig.text(.10, .035, 'All held-out anchors retained. Passive 90° has one held-out trial; time points are correlated.', fontsize=6)


def render_s7(results, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    curves = read_numeric(native_eval_panel_path(results, 'trajectories'))
    confusion_source = figure_source(results / 'figures/calc', FULL_DECODING_CONFUSION)
    confusion = [row for row in read_numeric(confusion_source)
                 if row['period'] == 'all']
    with mpl.rc_context({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 7, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    }):
        fig = plt.figure(figsize=(210 / 25.4, 207 / 25.4))
        try:
            trajectories, matrices = fig.subfigures(2, 1, height_ratios=(82, 125))
            draw_direction_means(trajectories, curves, right_legends=True)
            draw_confusion(matrices, confusion, representation_scope='full', left=.09, wspace=.32)
            for section, label, y in ((trajectories, 'a', .96), (matrices, 'b', .91)):
                for ax in section.axes:
                    ax.title.set_color('black')
                    if label == 'a':
                        ax.title.set_text(ax.get_title().removesuffix('\n(LMDS)'))
                for annotation in list(section.texts):
                    annotation.remove()
                section.text(.025, y, label, fontsize=9, fontweight='bold', va='top')
            for extension in ('pdf', 'png'):
                fig.savefig(output.with_suffix(f'.{extension}'), dpi=600)
        finally:
            plt.close(fig)
    write_supp_notes(output, [
        '# Monkey S7 · Direction-Averaged Trajectories and Direction Decoding Confusion Matrices', '',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png)', '',
        '**a** shows direction-averaged trajectories on native Eval held-out trials. Both the representation model and the fixed 30-NN decoder are fitted on training trials only (Active: 39 test trials; Passive: 35 test trials). Solid lines show the true mean, bold dashed lines show the 3-seed mean prediction, and light dashed lines show per-seed mean predictions.', '',
        '**b** shows direction decoding confusion matrices for full-data 2D representations (representations fitted on all trials, decoders evaluated on an 80/20 complete-trial split). Rows are normalized by true direction per seed and then averaged across three seeds. Active is above Passive in both panels.', '',
        f'[Held-out evaluation protocol](individual_trials_eval_train_test.md) · [Trajectory coordinates](../calc/{NATIVE_EVAL_PANEL_PREFIX}_trajectories.csv) · [Confusion matrix data](../calc/{FULL_DECODING_CONFUSION})', '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_supp.py --figure S7`.',
    ])


GEN_METHODS = ('real', 'generated', 'template_noise')
GEN_LABELS = ('Real', 'Generated', 'Template + noise')
GEN_COLORS = ('#416788', '#bb7711', '#63966c')


def read_condition(results, condition):
    examples, generation, curves = [], [], []
    for seed in SEEDS:
        recon = analysis_folder(results, 'reconstruction', 'individual_trials', condition, seed)
        gen = analysis_folder(results, 'generation', 'individual_trials', condition, seed)
        manifests = [json.loads((folder / 'manifest.json').read_text()) for folder in (recon, gen)]
        for manifest in manifests:
            if (manifest['condition'], manifest['seed'], manifest['branch'], manifest['status']) != (
                condition, seed, 'individual_trials', 'complete'
            ):
                raise ValueError(f'Invalid analysis identity for {condition}/{seed}')
        if any(manifests[0][key] != manifests[1][key] for key in ('data', 'checkpoint_sha256')):
            raise ValueError(f'Reconstruction and interpolation sources differ for {condition}/{seed}')
        if seed == SEEDS[0]:
            data_source = manifests[0]['data']
        elif manifests[0]['data'] != data_source:
            raise ValueError(f'Across-seed training data differ for {condition}')

        with np.load(recon / 'geotrinity.npz', allow_pickle=False) as bundle:
            directions = bundle['direction']
            ids = bundle['trial_index']
            if len(np.unique(ids)) != len(ids):
                raise ValueError(f'Duplicate reconstruction trial IDs: {recon}')
            labels = dict(zip(ids.tolist(), directions.tolist(), strict=True))
            if seed == SEEDS[0]:
                example_id = int(ids[np.flatnonzero(directions == 0)[0]])
                reference_labels = labels
            elif labels != reference_labels:
                raise ValueError(f'Across-seed trial labels differ for {condition}')
            index = np.flatnonzero(ids == example_id)[0]
            example = tuple(bundle[key][index] for key in ('real', 'reconstructed', 'coverage'))
            if (example[0].shape != example[1].shape or example[0].shape[0] != 600
                    or not all(np.isfinite(x).all() for x in example)):
                raise ValueError(f'Invalid reconstruction example: {recon}')
            examples.append(example)

        plot_data, _ = _load_prepared(gen / 'plot_data.npz')
        channel = int(plot_data['d0_channel'])
        if seed == SEEDS[0]:
            example_channel = channel
        elif channel != example_channel:
            raise ValueError(f'Across-seed example channels differ for {condition}')
        curves.append([[plot_data[f'{method}_d0_{key}'] for method in GEN_METHODS]
                       for key in ('mean', 'std', 'acf')])
        rows = read_numeric(gen / 'metrics.csv')
        lookup = {(r['method'], r['direction']): r for r in rows}
        expected = {(method, d) for method in GEN_METHODS for d in range(8)}
        if set(lookup) != expected or len(rows) != len(expected):
            raise ValueError(f'Incomplete interpolation metrics: {gen}')
        counts = np.bincount(directions, minlength=8)
        if any(lookup['real', d]['trials'] != counts[d] for d in range(8)):
            raise ValueError(f'Unmatched source counts: {gen}')
        generation.append((
            [[lookup[m, d]['between_trial_variance'] for d in range(8)] for m in GEN_METHODS],
            [[lookup[m, d]['nearest_real_rmse'] for d in range(8)] for m in GEN_METHODS[1:]],
        ))

    real, _, coverage = examples[0]
    selected = examples if all(np.array_equal(r, real) and np.array_equal(c, coverage)
                               for r, _, c in examples) else examples[:1]
    restored = np.stack([x[1] for x in selected])
    means, deviations, acfs = [np.stack(items) for items in zip(*curves, strict=True)]
    variance, nearest = [np.asarray(items, dtype=float) for items in zip(*generation, strict=True)]
    for array in (means, deviations, acfs, variance, nearest):
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite metrics for {condition}')
    for array in (means, deviations, acfs, variance):
        np.testing.assert_array_equal(array[:, 0], np.broadcast_to(array[0, 0], array[:, 0].shape))
    return dict(
        example=(real, restored.mean(0), np.abs(restored - real).mean(0)),
        example_seeds=SEEDS[:len(selected)], example_id=example_id, channel=example_channel,
        means=means.mean(0), trial_sd=np.sqrt(np.mean(deviations**2, axis=0)),
        acf=acfs.mean(0), variance=variance, nearest=nearest,
    )


def draw(output, conditions):
    figure_style()
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    })
    fig = plt.figure(figsize=(210 / 25.4, 172 / 25.4), layout='constrained', facecolor='white')
    heat, summary = fig.subfigures(2, 1, height_ratios=(1, 1.12), hspace=.04)

    h = heat.subplots(2, 3, sharex=True, sharey=True)
    stacked = [r['example'] for r in conditions]
    signal = [path for example in stacked for path in example[:2]]
    low, high = min(x.min() for x in signal), max(x.max() for x in signal)
    error_max = max(x[2].max() for x in stacked)
    images = []
    for ci, (label, example) in enumerate(zip(CONDITIONS, stacked, strict=True)):
        for j, array in enumerate(example):
            images.append(h[ci, j].imshow(array.T, origin='lower', aspect='auto', rasterized=True,
                                          extent=(-100, 500, 0, array.shape[1]),
                                          cmap='viridis' if j < 2 else 'magma',
                                          vmin=low if j < 2 else 0, vmax=high if j < 2 else error_max))
        h[ci, 0].set_ylabel(f'{label.capitalize()}\nNeuron index')
    for ax, title in zip(h[0], ('Real activity', 'Mean reconstruction', 'Mean absolute error'), strict=True):
        ax.set_title(title, fontsize=6.5, fontweight='normal', pad=4)
    h[0, 0].text(-.16, 1.06, 'a', transform=h[0, 0].transAxes, fontweight='bold', fontsize=8, va='bottom')
    for ax in h[1]:
        ax.set_xlabel('Time from movement onset (ms)', fontsize=6)
    cb1 = heat.colorbar(images[0], ax=h[:, :2], shrink=.78)
    cb1.set_label('Activity (input units)', fontsize=6)
    cb1.ax.tick_params(labelsize=5.5)
    cb2 = heat.colorbar(images[2], ax=h[:, 2], shrink=.78)
    cb2.set_label('Absolute error (input units)', fontsize=6)
    cb2.ax.tick_params(labelsize=5.5)

    axes = summary.subplots(2, 4, sharex='col', sharey='col')
    time = np.arange(600) - 100
    for ci, (label, row) in enumerate(zip(CONDITIONS, conditions, strict=True)):
        mean, acf, variance, nearest = axes[ci]
        for center, spread, curve, color in zip(row['means'], row['trial_sd'], row['acf'], GEN_COLORS, strict=True):
            mean.plot(time, center, color=color, lw=.95)
            mean.fill_between(time, center - spread, center + spread, color=color, alpha=.13, linewidth=0)
            acf.plot(np.arange(len(curve)), curve, color=color, lw=.95)
        mean.set_ylabel(f'{label.capitalize()}\nActivity (input units)')
        acf.set_ylabel('Autocorrelation')

        for ax, key, colors in ((variance, 'variance', GEN_COLORS),
                                (nearest, 'nearest', GEN_COLORS[1:])):
            offsets = np.linspace(-.18, .18, len(colors))
            for mi, (color, offset) in enumerate(zip(colors, offsets, strict=True)):
                runs = row[key][:, mi]
                ax.errorbar(np.arange(8) + offset, runs.mean(0), yerr=runs.std(0, ddof=1),
                            fmt='o', color=color, ms=3, lw=.8, capsize=1.5)
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(8), [f'{45 * d}°' for d in range(8)], rotation=35, ha='right')
            ax.tick_params(axis='x', labelsize=6)
            ax.grid(axis='y', alpha=.17)
        variance.set_ylabel('Variance (input units²)')
        nearest.set_ylabel('RMSE (input units)')

    for ax, title in zip(axes[0], ('0° mean activity', 'Within-trial autocorrelation',
                                   'Between-trial variance', 'Distance to nearest source trial'), strict=True):
        ax.set_title(title, fontsize=6.5, fontweight='normal', y=1.08, pad=0)
    for ax, panel in zip(axes[0, ::2], 'bc', strict=True):
        ax.text(-.16, 1.08, panel, transform=ax.transAxes, fontweight='bold', fontsize=8, va='bottom')
    for ax, label in zip(axes[1], ('Time from movement onset (ms)', 'Lag (ms)', 'Direction', 'Direction'), strict=True):
        ax.set_xlabel(label, fontsize=6)
    summary.legend([mpl.lines.Line2D([], [], color=c, lw=1.2) for c in GEN_COLORS], GEN_LABELS,
                   loc='outside right center', ncol=1, fontsize=6, handlelength=1.2, handletextpad=.4, frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    plt.close(fig)


def write_notes(output, conditions, *, fig_tag='S4'):
    lines = [
        f'# Monkey {fig_tag} · Training Reconstruction and Latent Interpolation', '',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png)', '',
        'Active is above Passive in each group. Statistics are equal-weighted summaries across seeds 123, 456, and 789. '
        'Results come from saved individual-trial training reconstructions and latent-space interpolations between same-direction training trajectories.', '',
        '**a Single-trial reconstruction.** The first 0° trial of each condition is shown in original neuron and time order. '
        'Reconstruction is the element-wise mean across runs passing alignment checks, and absolute error is computed per run before averaging. '
        'True and reconstructed activity share one activity colorbar; both conditions share one absolute-error colorbar.', '',
    ]
    for label, row in zip(CONDITIONS, conditions, strict=True):
        seeds = ', '.join(map(str, row['example_seeds']))
        lines.append(f'- Example trial index for {label.capitalize()} is {row["example_id"]} (0-based), using seeds {seeds}.')
    lines.extend([
        '', '**b Temporal structure.** 0° activity uses the source neuron index from the original figure '
        f'(Active: {conditions[0]["channel"]}, Passive: {conditions[1]["channel"]}). '
        'Mean activity and neuron-averaged within-trial autocorrelation are equal-weighted across seeds. '
        'Activity shading shows across-trial variability: for each condition, method, and time point, across-trial variance is computed within each seed, '
        'averaged across seeds, and square-rooted. Real statistics pass consistency checks across all three seeds and are shown as one shared curve.', '',
        '**c Across-trial variability.** Across-trial variance and RMSE to the nearest real same-direction training trial are summarized per direction. '
        'Error bars show sample SD across three seeds. Real activity variance is identical across seeds. '
        'Distance to the nearest source trial quantifies proximity of interpolated samples to training trials.', '',
        'Source tables are in `../calc/reconstruction/individual_trials` and `../calc/generation/individual_trials`.', '',
        'Reproduction command', '',
        f'`pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_supp.py --figure {fig_tag}`', '',
    ])
    write_supp_notes(output, lines)


def render_s8(results, output, *, fig_tag='S4'):
    conditions = [read_condition(results, condition) for condition in CONDITIONS]
    output.parent.mkdir(parents=True, exist_ok=True)
    # Match standalone Matplotlib defaults when S8 follows other supplementary plots.
    with mpl.rc_context(mpl.rcParamsDefault):
        draw(output, conditions)
    write_notes(output, conditions, fig_tag=fig_tag)


def seed_values(rows, **selection):
    selected = {r['seed']: r for r in rows if all(r[k] == value for k, value in selection.items())}
    if set(selected) != set(SEEDS):
        raise ValueError(f'Missing seed data for {selection}')
    return [selected[seed] for seed in SEEDS]


def method_legend(figure):
    handles = [Line2D([], [], lw=1.3, color=COLORS[m], label=NAMES[m]) for m in PLOT_METHODS]
    figure.legend(handles=handles, loc='outside upper center', ncol=4)


def plot_readouts(output, position, velocity):
    figure_style()
    fig, axes = plt.subplots(3, 2, figsize=(8, 6.2), sharey='row', layout='constrained')
    try:
        method_legend(fig)
        for col, condition in enumerate(CONDITIONS):
            axes[0, col].set_title(condition.capitalize())
            for row, metric in enumerate(('mean_euclidean_error', 'median_euclidean_error', 'r2')):
                ax = axes[row, col]
                labels = ('Mean position error\n(input units)', 'Median position error\n(input units)', 'Velocity R²')
                if not col:
                    ax.set_ylabel(labels[row])
                for i, method in enumerate(PLOT_METHODS):
                    for shift, readout in ((0, 'knn30'),) if row < 2 else ((-.13, 'knn30'), (.13, 'ridge')):
                        scores = []
                        for space in ('native', 'visualization'):
                            match = dict(space=space, condition=condition, method=method)
                            if row == 2:
                                match['readout'] = readout
                            scores.append([r[metric] for r in seed_values(position if row < 2 else velocity, **match)])
                        spacing = .19 if row < 2 else .08
                        x = i + shift + np.array([-spacing, spacing])
                        for paired in zip(*scores):
                            ax.plot(x, paired, color=COLORS[method], alpha=.24, lw=.65)
                        for j, marker in enumerate(('o', 's')):
                            ax.errorbar(x[j], np.mean(scores[j]), yerr=np.std(scores[j], ddof=1), fmt=marker,
                                        ms=3, mfc=COLORS[method] if readout == 'knn30' else 'white',
                                        color=COLORS[method], capsize=2)
                ax.set(xlim=(-.45, 3.45), xticks=[])
                if row == 2:
                    ax.axhline(0, lw=.5, color='.65', zorder=0)
        fig.supxlabel('Circle: hidden     Square: 2D     Filled: 30-NN     Open: Ridge', fontsize=7)
        save_figure(fig, output)
    finally:
        plt.close(fig)
    write_supp_notes(output, [
        '# Monkey S9 · Hidden-Space and 2D Position and Velocity Decoding',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png) · '
        '[Position table](../calc/representation_metrics/position_errors.csv) · '
        '[Velocity table](../calc/representation_metrics/velocity.csv)',
        'Rows 1 and 2 show mean and median Euclidean distance between true and predicted hand xy positions, reusing held-out predictions from the fixed Euclidean 30-NN decoder in input label units.',
        'Row 3 shows held-out velocity R² (equal-weighted x/y). Velocity is differentiated from per-trial hand position after 5 ms Gaussian smoothing. Ridge standardization and hyperparameters are fitted on training trials only.',
        'Circles denote hidden space and squares denote 2D space; filled markers denote 30-NN and open markers denote Ridge. Thin lines connect both spaces for the same seed, and error bars show sample SD across three seeds.',
        'Compute source tables: `python monkey_analysis/run_plot_calc.py supplementary-metrics`.',
        'Reproduction command: `python monkey_analysis/run_plot_supp.py --figure S9`.',
    ])


def render_s9(results, output):
    tables = results / 'figures/calc/representation_metrics'
    protocol_path = tables / 'protocol.json'
    if not protocol_path.is_file():
        raise FileNotFoundError(f'Missing {protocol_path}; run python monkey_analysis/run_plot_calc.py supplementary-metrics')
    protocol = json.loads(protocol_path.read_text())
    if protocol.get('status') != 'complete' or protocol.get('seeds') != list(SEEDS):
        raise ValueError('S9 requires complete three-seed supplementary representation metrics.')
    position = read_numeric(tables / 'position_errors.csv')
    velocity = read_numeric(tables / 'velocity.csv')
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_readouts(output, position, velocity)


def render_native_structure(results, output):
    """Plot original default-model latent geometry scores, without fitting or decoding."""
    root = results / 'figures/calc'
    output.parent.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((root / 'latent_protocol.json').read_text())
    if protocol.get('status') != 'complete' or not protocol.get('no_training') or not protocol.get('no_decoding'):
        raise ValueError('A complete original-latent structure comparison is required before plotting')
    with (root / 'latent_joint_summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    methods = [m for m in PLOT_METHODS if m in protocol['methods']]
    seeds = protocol['seeds']
    names = PLOT_NAMES | dict(geotrinity='GeoTrinity (latent)')
    fields = (('hand_radius_pearson', 'Hand-radius r ↑'), ('radial_profile_nrmse', 'Radial progress NRMSE ↓'),
              ('continuity_k5', 'Temporal continuity k=5 ↑'),
              ('direction_relation_spearman', 'Direction relation ρ ↑'))
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 6,
        'axes.labelsize': 6, 'axes.titlesize': 6, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 4, figsize=(210 / 25.4, 105 / 25.4))
    try:
        for ci, condition in enumerate(('active', 'passive')):
            for j, (field, title) in enumerate(fields):
                ax = axes[ci, j]
                for mi, method in enumerate(methods):
                    row = next(r for r in rows if r['method'] == method and r['condition'] == condition and r['metric'] == field)
                    if row['value'] == '':
                        continue
                    sd = float(row['seed_sd']) if row['seed_sd'] else None
                    ax.errorbar(mi, float(row['value']), yerr=sd, fmt=CONDITION_MARKERS[condition], color=COLORS[method],
                                markerfacecolor=COLORS[method] if ci == 0 else 'white', markersize=3, capsize=2, lw=.7)
                    for si, seed in enumerate(seeds):
                        if row.get(f'seed_{seed}') not in ('', None):
                            ax.scatter(mi + (si - (len(seeds) - 1) / 2) * .08, float(row[f'seed_{seed}']),
                                       edgecolors=COLORS[method],
                                       facecolors=COLORS[method] if ci == 0 else 'white',
                                       marker=CONDITION_MARKERS[condition], s=3, alpha=.65)
                if ci == 0:
                    ax.set_title(title, loc='center')
                if j == 0:
                    ax.set_ylabel(condition.capitalize(), fontsize=7)
                ax.set_xticks(range(len(methods)), [names[m].replace(' (', '\n(') for m in methods], fontsize=5.5)
                ax.grid(axis='y', alpha=.15)
                if ci == 0:
                    ax.text(-.12, 1.14, chr(97 + j), transform=ax.transAxes, ha='left', va='bottom', fontsize=8, fontweight='bold')
        for j in range(len(fields)):
            upper, lower = axes[0, j], axes[1, j]
            bounds = (upper.get_ylim(), lower.get_ylim())
            limits = (min(b[0] for b in bounds), max(b[1] for b in bounds))
            upper.set_ylim(limits)
            lower.set_ylim(limits)
        fig.suptitle('Original latent geometry | Full individual trials', fontsize=9, y=.99)
        fig.text(.08, .025, 'Default models; mean ± seed SD; no PCA alignment or decoding.', fontsize=6)
        fig.subplots_adjust(left=.08, right=.985, top=.83, bottom=.17, hspace=.7, wspace=.6)
        for suffix in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{suffix}'), dpi=600, bbox_inches=None)
    finally:
        plt.close(fig)


def draw_eval_geometry_summary(per_seed, per_time, output):
    figure_style()
    fig, axes = plt.subplots(2, 5, figsize=(10.4, 4.8), width_ratios=(1.45, 1, 1, 1, 1),
                             layout='constrained')
    try:
        offsets = (-.16, 0, .16)
        markers = ('o', 's', '^')
        for row, condition in enumerate(CONDITIONS):
            curve = axes[row, 0]
            for method in PLOT_METHODS:
                records = [r for r in per_time if (r['condition'], r['method']) == (condition, method)]
                values = np.array([r['direction_silhouette'] for r in records]).reshape(len(SEEDS), len(GRID))
                curve.fill_between(GRID - EVENT_BIN, values.min(axis=0), values.max(axis=0),
                                   color=COLORS[method], alpha=.12, linewidth=0)
                curve.plot(GRID - EVENT_BIN, values.mean(axis=0), color=COLORS[method], linewidth=1.1)
            curve.axhline(0, color='.85', linewidth=.6)
            curve.axvline(0, color='.65', linewidth=.7, linestyle='--')
            curve.set(xlabel='Time from movement onset (ms)', ylabel=f'{condition.capitalize()} silhouette')
            for col, (field, title) in enumerate(EVAL_GEOMETRY_METRICS.items(), start=1):
                axis = axes[row, col]
                for i, method in enumerate(PLOT_METHODS):
                    values = [r[field] for r in per_seed if (r['condition'], r['method']) == (condition, method)]
                    for offset, marker, value in zip(offsets, markers, values, strict=True):
                        axis.scatter(i + offset, value, color=COLORS[method], marker=marker, s=14, linewidth=0)
                    axis.hlines(np.mean(values), i - .24, i + .24, color=COLORS[method], linewidth=1.3)
                axis.set(xlim=(-.45, 3.45), xticks=[], ylabel=condition.capitalize())
                if row == 0:
                    axis.set_title(title.replace(' direction ', '\ndirection ').replace(' time ', '\ntime '), fontsize=7)
                axis.grid(axis='y', color='.90', linewidth=.5)
                axis.set_axisbelow(True)
        axes[0, 0].set_title('Same-time direction silhouette', fontsize=7)
        for col in range(5):
            limits = [axis.get_ylim() for axis in axes[:, col]]
            for axis in axes[:, col]:
                axis.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
        handles = [Line2D([], [], color=COLORS[m], label=PLOT_NAMES[m]) for m in PLOT_METHODS]
        handles += [Line2D([], [], color='.35', marker=marker, linestyle='none', label=f'Seed {seed}')
                    for seed, marker in zip(SEEDS, markers, strict=True)]
        fig.legend(handles=handles, loc='outside lower center', ncol=7)
        save_figure(fig, output, dpi=600)
    finally:
        plt.close(fig)


def draw_eval_geometry_trajectories(examples, output):
    figure_style()
    colors = direction_colors()
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.0), layout='constrained')
    try:
        for (row, condition), (col, method) in product(enumerate(CONDITIONS), enumerate(PLOT_METHODS)):
            axis = axes[row, col]
            cube, labels = examples[condition, method]
            for path, label in zip(cube, labels, strict=True):
                axis.plot(*path.T, color=colors[label], alpha=.40, linewidth=.6)
            axis.scatter(*cube[:, 0].T, facecolors='white', edgecolors=colors[labels],
                         marker='o', s=9, linewidths=.65, zorder=3)
            axis.scatter(*cube[:, -1].T, color=colors[labels], marker='x', s=11, linewidths=.9, zorder=4)
            axis.set(aspect='equal', xticks=[], yticks=[])
            if row == 0:
                axis.set_title(f'{PLOT_NAMES[method]} ({cube.shape[1]} pts/trial)')
            if col == 0:
                axis.set_ylabel(condition.capitalize())
        handles = [Line2D([], [], color=c, label=f'{45 * i}°') for i, c in enumerate(colors)]
        handles += [Line2D([], [], color='.35', marker=m, markerfacecolor='white', linestyle='none', label=label)
                    for m, label in (('o', 'Start'), ('x', 'End'))]
        fig.legend(handles=handles, loc='outside lower center', ncol=10)
        fig.suptitle(f'Held-out trajectories, seed {REPRESENTATIVE_SEED}', fontsize=9)
        save_figure(fig, output, dpi=600)
    finally:
        plt.close(fig)


def render_eval_geometry(results, output):
    """Render held-out eval geometry summary and trajectory figures from saved calc outputs."""
    calc = results / 'figures/calc' / EVAL_GEOMETRY_PREFIX
    for name in ('protocol.json', 'per_seed.csv', 'per_time.csv', 'trajectories_seed_123.npz'):
        path = calc / name
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing {path}; run python monkey_analysis/run_plot_calc.py eval-geometry'
            )
    per_seed = read_numeric(calc / 'per_seed.csv')
    per_time = read_numeric(calc / 'per_time.csv')
    examples = {}
    with np.load(calc / 'trajectories_seed_123.npz', allow_pickle=False) as archive:
        for condition in CONDITIONS:
            for method in PLOT_METHODS:
                examples[condition, method] = (
                    archive[f'{condition}__{method}__cube'],
                    archive[f'{condition}__{method}__labels'],
                )
    draw_eval_geometry_summary(per_seed, per_time, output)
    draw_eval_geometry_trajectories(examples, output.with_name(f'{output.name}_trajectories'))


def render_overview(args):
    datasets = {condition: load_overview(args.results, args.data_root, condition)
                for condition in ('active', 'passive')}
    heatmaps = {condition: data['direction_activity'] for condition, data in datasets.items()}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), layout='constrained')
    try:
        lower, upper = min(x.min() for x in heatmaps.values()), max(x.max() for x in heatmaps.values())
        for row, condition in enumerate(('active', 'passive')):
            data = datasets[condition]
            axes[row, 0].bar(np.arange(8), data['direction_counts'], color='#416788')
            axes[row, 0].set(title=f'{condition}: {data["trials"]} trials, {data["neurons"]} neurons',
                             xlabel='Direction', ylabel='Trials')
            im = axes[row, 1].imshow(data['direction_activity'], vmin=lower, vmax=upper, origin='lower',
                                     aspect='auto', extent=(-100, 500, -.5, 7.5), rasterized=True)
            axes[row, 1].set(title='Direction means across neurons', xlabel='Time (ms)', ylabel='Direction')
            fig.colorbar(im, ax=axes[row, 1], label='Activity (input units)', shrink=.7)
            neural_activity_panel(axes[row, 2], data['activity'], 'Neuron mean ± trial SD')
        handles, labels = axes[0, 2].get_legend_handles_labels()
        fig.legend(handles, labels, title='Original direction label', ncol=8, loc='outside lower center', fontsize=6)
        save_figure(fig, args.output, dpi=args.dpi or 300)
    finally:
        plt.close(fig)


def render_layouts(args, parser):
    average = args.figure == 'averaged-layouts'
    methods = ('geotrinity', 'cebra', 'marble', 'bcne', 'tphate') if average else ('geotrinity', 'cebra', 'marble', 'bcne')
    methods = tuple(args.methods) if args.methods else methods
    if not average and 'tphate' in methods:
        parser.error('T-PHATE does not support the individual-trial figure')
    fig, axes = plt.subplots(2, len(methods), figsize=(max(3.6, 1.44 * len(methods)), 3.8),
                             squeeze=False, layout='constrained')
    try:
        for ci, method in enumerate(methods):
            branch = 'averaged_trials' if average and method in ('geotrinity', 'bcne', 'tphate') else 'individual_trials'
            for row, condition in enumerate(('active', 'passive')):
                data, meta = load_bundle(args.results, method, branch, condition, args.seed)
                order = 'input average' if branch == 'averaged_trials' else ('post-average' if average else 'all trials + post-average')
                trajectory_panel(axes[row, ci], data, f'{MAIN_DISPLAY[method]}\n{condition} | {order}',
                                 time_metadata=meta['time'], all_points=not average)
        handles = [Line2D([], [], color=plt.get_cmap('tab10')(d), label=str(d)) for d in range(8)]
        fig.legend(handles=handles, title='Original direction label', ncol=8, loc='outside lower center', fontsize=6)
        save_figure(fig, args.output, dpi=args.dpi or 300)
    finally:
        plt.close(fig)


def render_layout_stages(args):
    fig, axes = plt.subplots(4, 2, figsize=(5.2, 8), layout='constrained')
    try:
        for bi, branch in enumerate(('averaged_trials', 'individual_trials')):
            for ci, condition in enumerate(('active', 'passive')):
                data, meta = load_bundle(args.results, 'geotrinity', branch, condition, args.seed)
                for column, coordinate in enumerate(('diffusion_lmds', 'latent_lmds')):
                    if coordinate not in data:
                        raise ValueError(f'Missing saved stage {coordinate}; train/export that layout first')
                    trajectory_panel(axes[bi * 2 + ci, column], data, f'{condition} | {branch}\n{coordinate}',
                                     time_metadata=meta["time"], all_points=bi == 1, coordinate=coordinate)
        save_figure(fig, args.output, dpi=args.dpi or 300)
    finally:
        plt.close(fig)


def render_layout_variants(args):
    experiments = [(args.results, seed) for seed in args.seeds]
    experiments += [(root, args.seed) for root in args.variant_results]
    fig, axes = plt.subplots(4, len(experiments), figsize=(max(7.2, len(experiments) * 1.8), 8),
                             squeeze=False, layout='constrained')
    try:
        for col, (root, seed) in enumerate(experiments):
            for bi, branch in enumerate(('averaged_trials', 'individual_trials')):
                for ci, condition in enumerate(('active', 'passive')):
                    data, meta = load_bundle(root, 'geotrinity', branch, condition, seed)
                    cfg = meta['config']
                    lm_val = cfg.get("landmarks")
                    lm_count = lm_val[1] if isinstance(lm_val, (list, tuple)) else (lm_val if lm_val is not None else (cfg["n_clusters"] if cfg.get("cluster_method") else "full"))
                    title = f'{condition}, seed={seed}\nT={cfg["time_steps"]}, k={cfg["neighbor_k"]}, M={lm_count}'
                    trajectory_panel(axes[bi * 2 + ci, col], data, title, time_metadata=meta["time"], all_points=bi == 1)
        save_figure(fig, args.output, dpi=args.dpi or 300)
    finally:
        plt.close(fig)


def render_resources(args):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), layout='constrained')
    try:
        found = 0
        for path in sorted((args.results / 'figures/calc/representations').glob('*/*/*/seed_*/embedding.json')):
            meta = json.loads(path.read_text())['representation']
            if meta.get('status') != 'complete':
                continue
            elapsed, memory = meta.get('elapsed_seconds'), meta.get('process_peak_rss_mb')
            label = f'{MAIN_DISPLAY.get(meta["method"], meta["method"])} / {meta["branch"]}'
            if elapsed is not None:
                axes[0].scatter(meta['rows'], elapsed, s=12, label=label)
                found += 1
            if memory is not None:
                axes[1].scatter(meta['rows'], memory, s=12, label=label)
        if not found:
            raise ValueError('No measured timing records; rerun training with resource recording')
        axes[0].set(xlabel='Embedded samples', ylabel='Elapsed seconds', title='Measured fitting and export scope')
        axes[1].set(xlabel='Embedded samples', ylabel='Process peak RSS (MiB)', title='Process lifetime peak; see run metadata')
        handles, labels = axes[0].get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        fig.legend(unique.values(), unique.keys(), loc='outside lower center', ncol=2, fontsize=5)
        save_figure(fig, args.output, dpi=args.dpi or 300)
    finally:
        plt.close(fig)


def render_s3_consolidated(results, output):
    """Streamlined Monkey S3: 2D & native structure, held-out Eval decoding & velocity, and confusion matrices."""
    root = results / 'figures/calc'
    sources = s6_sources(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    _, native, cloud, migrated, _, eval_scores = map(read_numeric, sources)

    tables = root / 'representation_metrics'
    pos_rows = read_numeric(tables / 'position_errors.csv')
    vel_rows = read_numeric(tables / 'velocity.csv')
    confusion_source = figure_source(root, FULL_DECODING_CONFUSION)
    confusion = [row for row in read_numeric(confusion_source) if row['period'] == 'all']

    native_names = PLOT_NAMES | dict(geotrinity='GeoTrinity')
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 5.8,
        'xtick.labelsize': 5.0, 'ytick.labelsize': 5.0, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    width_mm, height_mm = 210, 260
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor='white')
    try:
        outer = fig.add_gridspec(
            4, 1,
            left=.09, right=.91, bottom=.045, top=.935,
            hspace=.52, height_ratios=(1.0, 1.0, 1.12, 2.05),
        )
        # Row 0: 2D point-cloud and temporal structure (a-c)
        row0 = outer[0].subgridspec(1, 3, wspace=.52).subplots()
        cloud_metrics = ('density_overlap', 'adjusted_purity', 'successor_recall')
        draw_pointcloud(row0, cloud, migrated, metrics=cloud_metrics)
        clean_row0_titles = ('2D direction density overlap', '2D cross-trial direction purity', '2D temporal successor recall')
        for ax, title, lbl in zip(row0, clean_row0_titles, 'abc', strict=True):
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=5)
            ax.set_xticks(range(len(PLOT_METHODS)), [native_names[m].replace(' (', '\n(') for m in PLOT_METHODS])
            for txt in list(ax.texts):
                txt.remove()
            ax.text(-.16, 1.06, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        # Row 1: Native hidden-space structure (d-f)
        row1 = outer[1].subgridspec(1, 3, wspace=.52).subplots()
        native_fields = (
            ('radial_profile_nrmse', 'Latent radial progress NRMSE', 'NRMSE'),
            ('continuity_k5', 'Latent temporal continuity (k = 5)', 'Continuity'),
            ('direction_relation_spearman', 'Latent direction relation ρ', 'Spearman ρ'),
        )
        for ax, (metric, title, ylabel), label in zip(row1, native_fields, 'def', strict=True):
            plot_joint_metric(ax, native, metric, names=native_names)
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=5)
            ax.set_ylabel(ylabel, fontsize=5.8)
            ax.text(-.16, 1.06, label, transform=ax.transAxes, fontsize=8, fontweight='bold')

        # Row 2: Held-out native Eval decoding + position error + velocity R² (g-j)
        row2 = outer[2].subgridspec(1, 4, wspace=.55).subplots()
        draw_native_eval(row2[:2], eval_scores, native_names)
        for ax, title, lbl in zip(row2[:2], ('Position decoding (OOF → Test)', 'Direction decoding (OOF → Test)'), 'gh', strict=True):
            ax.set_title(title, fontsize=6.2, fontweight='normal', pad=5)
            for txt in list(ax.texts):
                txt.remove()
            ax.text(-.18, 1.06, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        for ax, rows_src, metric, title, ylabel, lbl in (
            (row2[2], pos_rows, 'mean_euclidean_error', 'Position error (30-NN)', 'Euclidean error', 'i'),
            (row2[3], vel_rows, 'r2', 'Velocity decoding (30-NN)', 'Velocity R²', 'j'),
        ):
            for mi, method in enumerate(PLOT_METHODS):
                for ci, condition in enumerate(CONDITIONS):
                    x = mi + (-0.16 if ci == 0 else 0.16)
                    sel = dict(space='native', condition=condition, method=method)
                    if metric == 'r2':
                        sel['readout'] = 'knn30'
                    vals = [r[metric] for r in seed_values(rows_src, **sel)]
                    color = COLORS[method]
                    ax.scatter(np.full(len(vals), x), vals, s=5, color=color, alpha=.45)
                    ax.errorbar(
                        x, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                        color=color, marker=CONDITION_MARKERS[condition],
                        mfc=color if ci == 0 else 'white',
                        ms=3.5, lw=.9, capsize=1.6, zorder=4,
                    )
            ax.set_xticks(range(len(PLOT_METHODS)), [native_names[m].replace(' (', '\n(') for m in PLOT_METHODS])
            ax.set_xlim(-.5, len(PLOT_METHODS) - .5)
            ax.set_title(title, fontsize=6.2, fontweight='normal', pad=5)
            ax.set_ylabel(ylabel, fontsize=5.8)
            ax.grid(axis='y', alpha=.15)
            if metric == 'r2':
                ax.axhline(0, color='.6', ls=':', lw=.6)
            ax.text(-.18, 1.06, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        # Row 3: Direction decoding confusion matrices (k, 2 x 4)
        conf_grid = outer[3].subgridspec(2, 4, wspace=.28, hspace=.35)
        im = None
        conf_axes = []
        for ci, condition in enumerate(CONDITIONS):
            for mi, method in enumerate(PLOT_METHODS):
                ax = fig.add_subplot(conf_grid[ci, mi])
                conf_axes.append(ax)
                matrices = []
                for seed in SEEDS:
                    mat = np.zeros((8, 8))
                    for r in confusion:
                        if r['condition'] == condition and r['method'] == method and r['seed'] == seed:
                            mat[int(r['true_direction']), int(r['predicted_direction'])] = r['count']
                    matrices.append(mat / mat.sum(axis=1, keepdims=True))
                matrix = np.mean(matrices, axis=0)
                im = plot_confusion_matrix(
                    matrix,
                    class_names=[f'{d * 45}' for d in range(8)],
                    ax=ax,
                    cmap='Blues',
                    vmin=0,
                    vmax=1,
                    xlabel='Predicted (°)' if ci == 1 else None,
                    ylabel=None,
                    xtick_rotation=90,
                )
                ax.tick_params(labelsize=5.0)
                if ci == 1:
                    ax.xaxis.label.set_fontsize(5.8)
                else:
                    ax.set_xticklabels([])
                if mi == 0:
                    ax.set_ylabel(f'{condition.capitalize()}\nTrue (°)', fontsize=5.8)
                else:
                    ax.set_yticklabels([])
                if ci == 0:
                    ax.set_title(native_names[method], fontsize=6.5, fontweight='normal', pad=4)

        conf_top = conf_axes[0].get_position().y1
        conf_bot = conf_axes[4].get_position().y0
        cax = fig.add_axes((.928, conf_bot + .01, .014, (conf_top - conf_bot) - .02))
        bar = fig.colorbar(im, cax=cax)
        bar.set_label('Within-direction fraction', fontsize=5.8)
        bar.ax.tick_params(labelsize=5.2)

        for ax in fig.axes:
            if ax is not cax:
                ax.tick_params(axis='both', labelsize=4.8)

        conf_axes[0].text(-.28, 1.08, 'k', transform=conf_axes[0].transAxes, fontsize=8, fontweight='bold')

        handles = [Line2D([], [], marker=CONDITION_MARKERS[c], color='.35', linestyle='',
                          markerfacecolor='.35' if c == 'active' else 'white', markersize=4, label=c.capitalize())
                   for c in CONDITIONS]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.91, .985),
                   ncol=2, frameon=False, fontsize=6, handletextpad=.3, columnspacing=1.0)
        fig.savefig(output.with_suffix('.pdf'), dpi=600)
        fig.savefig(output.with_suffix('.png'), dpi=600)
    finally:
        plt.close(fig)

    write_supp_notes(output, [
        '# Monkey S3 · Quantitative Evaluation and Decoding Diagnostics', '',
        f'[PDF]({output.name}.pdf) · [PNG]({output.name}.png)', '',
        'Panels **a–c** compare 2D density overlap, cross-trial direction purity, and temporal successor recall.',
        'Panels **d–f** compare native hidden-space radial progression error, temporal continuity (k = 5), and between-direction trajectory geometry.',
        'Panels **g–h** compare held-out native Eval position R² and direction balanced accuracy (Train OOF → Test, 30-NN); **i–j** compare held-out native 30-NN mean Euclidean position error and velocity R².',
        'Panel **k** shows row-normalized direction decoding confusion matrices (3-seed mean) for Active (top) and Passive (bottom).',
        'Error bars indicate sample SD across seeds 123, 456, and 789.', '',
        'Reproduction: `python monkey_analysis/run_plot_supp.py --figure S3`.',
    ])
    print(f'Saved Monkey S3: {output.with_suffix(".pdf")}', flush=True)


def render_active_passive_dynamics(results, output):
    """Plot Active vs. Passive time-resolved decoding (a-b) and latent speed/tangling (c-d)."""
    src = results / 'figures/calc/active_passive_dynamics'
    dec_rows = read_numeric(src / 'time_resolved_decoding.csv')
    spd_rows = read_numeric(src / 'latent_speed.csv')
    tan_t_rows = read_numeric(src / 'trajectory_tangling_time.csv')
    tan_s_rows = read_numeric(src / 'trajectory_tangling_summary.csv')
    output.parent.mkdir(parents=True, exist_ok=True)

    cond_colors = {'active': '#c06c00', 'passive': '#3b6ea5'}
    cond_styles = {'active': '-', 'passive': '--'}

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    def _agg_curve(rows, cond, field):
        sub = [r for r in rows if r['condition'] == cond]
        ts = sorted({r['time_ms'] for r in sub})
        means = np.array([np.mean([r[field] for r in sub if r['time_ms'] == t]) for t in ts])
        sds = np.array([np.std([r[field] for r in sub if r['time_ms'] == t], ddof=1) for t in ts])
        return np.array(ts, dtype=float), means, sds

    fig = plt.figure(figsize=(210 / 25.4, 132 / 25.4), facecolor='white')
    try:
        grid = fig.add_gridspec(2, 2, left=.085, right=.97, bottom=.10, top=.88, wspace=.28, hspace=.44)
        axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)]

        # a: Time-resolved direction decoding
        ax = axes[0]
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(dec_rows, cond, 'direction_balanced_accuracy')
            ax.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.3, label=cond.capitalize())
            ax.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax.axvline(0, color='.45', ls=':', lw=.8)
        ax.axhline(0.125, color='.6', ls=':', lw=.7)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-100, 480)
        ax.set_ylabel('Balanced accuracy')
        ax.set_xlabel('Time from movement onset (ms)')
        ax.set_title('Time-resolved direction decoding (held-out)', fontsize=6.5, fontweight='normal', pad=5)
        ax.grid(axis='y', alpha=.15)
        ax.text(-.13, 1.07, 'a', transform=ax.transAxes, fontsize=8, fontweight='bold')

        # b: Time-resolved position decoding
        ax = axes[1]
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(dec_rows, cond, 'position_r2')
            ax.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.3)
            ax.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax.axvline(0, color='.45', ls=':', lw=.8)
        ax.axhline(0, color='.6', ls=':', lw=.7)
        ax.set_xlim(-100, 480)
        ax.set_ylabel('Position R²')
        ax.set_xlabel('Time from movement onset (ms)')
        ax.set_title('Time-resolved position decoding (held-out)', fontsize=6.5, fontweight='normal', pad=5)
        ax.grid(axis='y', alpha=.15)
        ax.text(-.13, 1.07, 'b', transform=ax.transAxes, fontsize=8, fontweight='bold')

        # c: Latent speed ||dz/dt||
        ax = axes[2]
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(spd_rows, cond, 'speed_mean')
            ax.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.3)
            ax.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax.axvline(0, color='.45', ls=':', lw=.8)
        ax.set_xlim(-100, 500)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Latent speed (units / s)')
        ax.set_xlabel('Time from movement onset (ms)')
        ax.set_title('Latent trajectory speed', fontsize=6.5, fontweight='normal', pad=5)
        ax.grid(axis='y', alpha=.15)
        ax.text(-.13, 1.07, 'c', transform=ax.transAxes, fontsize=8, fontweight='bold')

        # d: Trajectory tangling Q(t) + 90th-percentile seed summary inset
        ax = axes[3]
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(tan_t_rows, cond, 'tangling_mean')
            ax.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.3)
            ax.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax.axvline(0, color='.45', ls=':', lw=.8)
        ax.set_xlim(-100, 500)
        ax.set_ylim(0, 660)
        ax.set_ylabel('Trajectory tangling Q(t)')
        ax.set_xlabel('Time from movement onset (ms)')
        ax.set_title('Latent trajectory tangling', fontsize=6.5, fontweight='normal', pad=5)
        ax.grid(axis='y', alpha=.15)
        ax.text(-.13, 1.07, 'd', transform=ax.transAxes, fontsize=8, fontweight='bold')

        # Compact inset showing 90th-percentile tangling across 3 seeds.
        inset = ax.inset_axes((.62, .60, .34, .36))
        for ci, cond in enumerate(CONDITIONS):
            vals = [r['tangling_p90'] for r in tan_s_rows if r['condition'] == cond]
            inset.scatter(np.full(len(vals), ci), vals, s=10, color=cond_colors[cond], alpha=.55, zorder=3)
            inset.errorbar(
                ci, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                color=cond_colors[cond], marker=CONDITION_MARKERS[cond],
                mfc=cond_colors[cond] if ci == 0 else 'white',
                ms=4, lw=1.0, capsize=2, zorder=4,
            )
        inset.set_xticks([0, 1], ['Active', 'Passive'], fontsize=5.2)
        inset.set_xlim(-.5, 1.5)
        inset.set_ylim(0, 660)
        inset.set_title('90th pct Q', fontsize=5.5, pad=2)
        inset.tick_params(axis='y', labelsize=5.0)
        inset.grid(axis='y', alpha=.15)

        handles = [
            Line2D([], [], color=cond_colors[c], ls=cond_styles[c], lw=1.4, label=c.capitalize())
            for c in CONDITIONS
        ]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.97, .97),
                   ncol=2, frameon=False, fontsize=6, handlelength=1.6, handletextpad=.4)
        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved Active vs. Passive dynamics figure: {output.with_suffix(".pdf")}', flush=True)


def render_active_passive_pooled(results, output):
    """Plot pooled GeoTrinity 2D LMDS views (a-c), 128D radial unfolding (d), and 2x2 transfer (e-f)."""
    from matplotlib.colors import ListedColormap, Normalize, to_rgba

    src = results / 'figures/calc/active_passive_pooled'
    rad_rows = read_numeric(src / 'pooled_radial_distance.csv')
    tr_rows = read_numeric(src / 'cross_condition_transfer.csv')
    emb_path = results / 'geotrinity/pooled_trials/seed_123/embeddings.npz'
    output.parent.mkdir(parents=True, exist_ok=True)

    with np.load(emb_path, allow_pickle=False) as z:
        diff_xy = z['diffusion_lmds'].astype(np.float64)
        lat_xy = z['latent_lmds'].astype(np.float64)
        cond = z['condition'].astype(np.int64)
        dirs = z['direction'].astype(np.int64)
        t_idx = z['time_index'].astype(np.int64)

    cond_colors = {'active': '#c06c00', 'passive': '#3b6ea5'}
    # Warm (Active) and cool (Passive) 8-direction palettes matching pooled_trials training visualizations.
    pooled_dir_colors = (
        ('#9E1B24', '#D93829', '#F26B21', '#F59E1D', '#E8C52A', '#C9597A', '#8C3F23', '#F79489'),
        ('#0D4A85', '#1E78C8', '#38A6E8', '#148C82', '#26B893', '#4E54B5', '#7B68D9', '#8CC5E3'),
    )
    time_cmaps = [
        ListedColormap(plt.get_cmap(name)(np.linspace(0.35, 0.95, 256)))
        for name in ('YlOrRd', 'YlGnBu')
    ]
    t_ms = t_idx.astype(np.float64) - 100.0
    time_norm = Normalize(float(t_ms.min()), float(t_ms.max()))

    # Deterministic shuffled draw order so Active and Passive interleave cleanly in Pooled panels.
    order = np.random.default_rng(123).permutation(len(cond))
    dir_rgba = np.empty((len(cond), 4), dtype=np.float64)
    time_rgba = np.empty((len(cond), 4), dtype=np.float64)
    for code in (0, 1):
        m = cond == code
        cat = np.asarray([to_rgba(c) for c in pooled_dir_colors[code]])
        dir_rgba[m] = cat[dirs[m]]
        time_rgba[m] = time_cmaps[code](time_norm(t_ms[m]))

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    fig = plt.figure(figsize=(210 / 25.4, 266 / 25.4), facecolor='white')
    try:
        # Rows 0-2: pooled_trials 2D LMDS embeddings (3 columns: Pooled, Active, Passive) on left 76%
        emb_grid = fig.add_gridspec(3, 3, left=.055, right=.775, bottom=.285, top=.955,
                                    hspace=.20, wspace=.08)
        row_specs = (
            ('a', 'Diffusion LMDS · Direction', diff_xy, dir_rgba),
            ('b', 'Latent LMDS · Direction', lat_xy, dir_rgba),
            ('c', 'Latent LMDS · Time', lat_xy, time_rgba),
        )
        col_specs = (
            (None, f'Pooled (n={len(cond):,})'),
            (0, f'Active (n={int((cond == 0).sum()):,})'),
            (1, f'Passive (n={int((cond == 1).sum()):,})'),
        )
        emb_axes = []
        for ri, (panel_lbl, row_title, xy, rgba) in enumerate(row_specs):
            low, high = xy.min(axis=0), xy.max(axis=0)
            span = max(float((high - low).max()), 1e-6)
            mid = (low + high) / 2.0
            row_ax = []
            for ci, (code, col_title) in enumerate(col_specs):
                ax = fig.add_subplot(emb_grid[ri, ci])
                idx = order if code is None else order[cond[order] == code]
                ax.scatter(
                    xy[idx, 0], xy[idx, 1], c=rgba[idx],
                    s=.28, alpha=.58, linewidths=0, rasterized=True,
                )
                ax.set_xlim(mid[0] - span * .53, mid[0] + span * .53)
                ax.set_ylim(mid[1] - span * .53, mid[1] + span * .53)
                ax.set_aspect('equal', adjustable='box')
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(.55)
                    sp.set_color('.35')
                if ri == 0:
                    ax.set_title(col_title, fontsize=6.5, fontweight='normal', pad=5)
                if ci == 0:
                    ax.set_ylabel(row_title, fontsize=6.2, labelpad=4)
                    ax.text(-.18, 1.04, panel_lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')
                row_ax.append(ax)
            emb_axes.append(row_ax)

        # Right-side legend for Rows 0-1 (Direction by condition)
        r0_box = emb_axes[0][-1].get_position()
        r1_box = emb_axes[1][-1].get_position()
        dir_handles = [
            Line2D([], [], marker='o', linestyle='', color=c, markersize=3.8, label=f'{name} {d * 45}°')
            for name, pal in zip(('Active', 'Passive'), pooled_dir_colors)
            for d, c in enumerate(pal)
        ]
        fig.legend(
            handles=dir_handles,
            title='Direction by condition',
            loc='center left',
            bbox_to_anchor=(.79, (r1_box.y0 + r0_box.y1) / 2.0),
            ncol=2,
            frameon=False,
            fontsize=5.3,
            title_fontsize=6.0,
            columnspacing=.6,
            handletextpad=.25,
        )

        # Right-side dual vertical colorbars for Row 2 (Latent LMDS · Time)
        r2_box = emb_axes[2][-1].get_position()
        cb_h = (r2_box.y1 - r2_box.y0) * .86
        cb_y0 = r2_box.y0 + (r2_box.y1 - r2_box.y0 - cb_h) / 2.0
        for code, cname, x_off in ((0, 'Active', .815), (1, 'Passive', .905)):
            cax = fig.add_axes([x_off, cb_y0, .016, cb_h])
            cb = fig.colorbar(mpl.cm.ScalarMappable(norm=time_norm, cmap=time_cmaps[code]),
                              cax=cax, orientation='vertical')
            cb.ax.tick_params(labelsize=5.2, length=2, pad=1.5)
            cb.set_ticks([-100, 0, 200, 400, 500])
            cb.outline.set_linewidth(.5)
            cax.set_title(f'{cname}\n(ms)', fontsize=5.6, fontweight='normal', pad=4)

        # Row 3: Quantitative shared-manifold radial unfolding (d) & 2x2 cross-condition transfer (e-f)
        bot_grid = fig.add_gridspec(1, 3, left=.075, right=.965, bottom=.06, top=.22, wspace=.36)
        ax_d = fig.add_subplot(bot_grid[0, 0])
        ax_e = fig.add_subplot(bot_grid[0, 1])
        ax_f = fig.add_subplot(bot_grid[0, 2])

        ts = sorted({r['time_ms'] for r in rad_rows})
        ts_arr = np.array(ts, dtype=float)
        for c_name, col_key, ls in (('active', 'active_radius', '-'), ('passive', 'passive_radius', '--')):
            m = np.array([np.mean([r[col_key] for r in rad_rows if r['time_ms'] == t]) for t in ts])
            s = np.array([np.std([r[col_key] for r in rad_rows if r['time_ms'] == t], ddof=1) for t in ts])
            ax_d.plot(ts_arr, m, color=cond_colors[c_name], ls=ls, lw=1.3, label=c_name.capitalize())
            ax_d.fill_between(ts_arr, m - s, m + s, color=cond_colors[c_name], alpha=.16, linewidth=0)
        ax_d.axvline(0, color='.45', ls=':', lw=.8)
        ax_d.set_xlim(-100, 500)
        ax_d.set_ylim(bottom=0)
        ax_d.set_xlabel('Time from movement onset (ms)')
        ax_d.set_ylabel('Shared latent radius')
        ax_d.set_title('Shared-manifold radial unfolding', fontsize=6.5, fontweight='normal', pad=5)
        ax_d.grid(axis='y', alpha=.15)
        ax_d.legend(loc='upper left', frameon=False, fontsize=5.8, handlelength=1.4, handletextpad=.35)
        ax_d.text(-.20, 1.07, 'd', transform=ax_d.transAxes, fontsize=8, fontweight='bold')

        pairs = ('active->active', 'active->passive', 'passive->passive', 'passive->active')
        pair_labels = ('Active\n→ Active', 'Active\n→ Passive', 'Passive\n→ Passive', 'Passive\n→ Active')
        pair_colors = (cond_colors['active'], cond_colors['active'], cond_colors['passive'], cond_colors['passive'])
        pair_filled = (True, False, True, False)

        for ax, metric, title, ylabel, ref_y, lbl in (
            (ax_e, 'position_r2', 'Cross-condition position decoding', 'Position R²', 0.0, 'e'),
            (ax_f, 'direction_balanced_accuracy', 'Cross-condition direction decoding', 'Balanced accuracy', 0.125, 'f'),
        ):
            for pi, pair in enumerate(pairs):
                vals = [r[metric] for r in tr_rows if r['pair'] == pair]
                color = pair_colors[pi]
                marker = 'o' if pair_filled[pi] else 's'
                mfc = color if pair_filled[pi] else 'white'
                ax.scatter(np.full(len(vals), pi), vals, s=9, color=color, alpha=.45, zorder=3)
                ax.errorbar(
                    pi, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                    color=color, marker=marker, mfc=mfc, ms=4.0, lw=1.0, capsize=2.0, zorder=4,
                )
            ax.axhline(ref_y, color='.6', ls=':', lw=.7)
            ax.set_xticks(range(len(pairs)), pair_labels, fontsize=5.3)
            ax.set_xlim(-.5, len(pairs) - .5)
            if metric == 'direction_balanced_accuracy':
                ax.set_ylim(0, 1.02)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=5)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.20, 1.07, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved Active vs. Passive pooled figure: {output.with_suffix(".pdf")}', flush=True)


def render_active_passive_subspace(results, output):
    """Plot Active vs. Passive subspace dimensionality (a), principal angles (b-c), alignment (d), variance (e), residual coupling (f)."""
    src = results / 'figures/calc/active_passive_subspace'
    dim_rows = read_numeric(src / 'subspace_dimensionality.csv')
    ang_rows = read_numeric(src / 'principal_angles.csv')
    al_rows = read_numeric(src / 'alignment_index.csv')
    var_rows = read_numeric(src / 'variance_decomposition.csv')
    res_rows = read_numeric(src / 'residual_coupling.csv')
    output.parent.mkdir(parents=True, exist_ok=True)

    cond_colors = {'active': '#c06c00', 'passive': '#3b6ea5', 'pooled': '#444444'}
    comp_styles = {
        'active_vs_passive': ('#9e2a2b', '-', 'o', 'Active vs. Passive'),
        'active_split_half': ('#c06c00', '--', 's', 'Active split-half'),
        'passive_split_half': ('#3b6ea5', '--', '^', 'Passive split-half'),
        'random_baseline': ('.55', ':', None, 'Random subspace'),
    }

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    fig = plt.figure(figsize=(210 / 25.4, 152 / 25.4), facecolor='white')
    try:
        grid = fig.add_gridspec(2, 3, left=.07, right=.97, bottom=.09, top=.92, wspace=.35, hspace=.44)
        axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(3)]
        ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes

        # Panel a: Cumulative variance spectrum (shared 128D latent) + PR annotation
        ks = np.arange(1, 21)
        for cname, ls in (('active', '-'), ('passive', '--'), ('pooled', ':')):
            sub = [r for r in dim_rows if r['space'] == 'pooled_latent' and r['condition'] == cname]
            vals = np.array([[r[f'cumvar_{k}'] for k in ks] for r in sub], dtype=float)
            m, s = vals.mean(axis=0), vals.std(axis=0, ddof=1)
            pr_m = float(np.mean([r['participation_ratio'] for r in sub]))
            ax_a.plot(ks, m, color=cond_colors[cname], ls=ls, lw=1.25, label=f'{cname.capitalize()} (PR={pr_m:.1f})')
            ax_a.fill_between(ks, m - s, m + s, color=cond_colors[cname], alpha=.14, linewidth=0)
        ax_a.set_xlim(1, 20)
        ax_a.set_ylim(0, 1.03)
        ax_a.set_xticks([1, 5, 10, 15, 20])
        ax_a.set_xlabel('Principal component')
        ax_a.set_ylabel('Cumulative explained variance')
        ax_a.set_title('Shared-latent variance spectrum', fontsize=6.5, fontweight='normal', pad=5)
        ax_a.grid(axis='y', alpha=.15)
        ax_a.legend(loc='lower right', frameon=False, fontsize=5.4, handlelength=1.4, handletextpad=.35)
        ax_a.text(-.20, 1.07, 'a', transform=ax_a.transAxes, fontsize=8, fontweight='bold')

        # Panels b & c: Principal angles in shared 128D latent (b) and raw neural space (c)
        for ax, space, title, lbl in (
            (ax_b, 'pooled_latent', 'Principal angles (shared 128D latent)', 'b'),
            (ax_c, 'raw_neural', 'Principal angles (raw neural space)', 'c'),
        ):
            ang_ks = sorted({int(r['angle_index']) for r in ang_rows if r['space'] == space})
            for comp, (col, ls, mk, text) in comp_styles.items():
                sub = [r for r in ang_rows if r['space'] == space and r['comparison'] == comp]
                means = [float(np.mean([r['angle_deg'] for r in sub if int(r['angle_index']) == k])) for k in ang_ks]
                sds = [float(np.std([r['angle_deg'] for r in sub if int(r['angle_index']) == k], ddof=1))
                       if len([r for r in sub if int(r['angle_index']) == k]) > 1 else 0.0 for k in ang_ks]
                ax.plot(ang_ks, means, color=col, ls=ls, lw=1.2, marker=mk, ms=2.6 if mk else 0, label=text)
                if any(sd > 0 for sd in sds):
                    ax.fill_between(ang_ks, np.array(means) - np.array(sds), np.array(means) + np.array(sds),
                                    color=col, alpha=.15, linewidth=0)
            ax.set_xlim(0.7, max(ang_ks) + 0.3)
            ax.set_ylim(0, 95)
            ax.set_xticks([1, 3, 5, 7, 10])
            ax.set_yticks([0, 30, 60, 90])
            ax.set_xlabel('Principal angle index')
            ax.set_ylabel('Angle (deg)')
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=5)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.20, 1.07, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        b_box, c_box = ax_b.get_position(), ax_c.get_position()
        fig.legend(*ax_b.get_legend_handles_labels(), loc='lower center',
                   bbox_to_anchor=((b_box.x0 + c_box.x1) / 2.0, b_box.y1 + .035),
                   ncol=4, frameon=False, fontsize=5.3, handlelength=1.4,
                   handletextpad=.35, columnspacing=1.0)

        # Panel d: Elsayed subspace alignment index (cross-condition vs split-half, latent & raw)
        al_pairs = ('active_split_half', 'passive_split_half', 'active_on_passive', 'passive_on_active')
        al_labels = ('Active\nsplit-half', 'Passive\nsplit-half', 'Active\n→ Passive', 'Passive\n→ Active')
        x_base = np.arange(len(al_pairs), dtype=float)
        width = 0.34
        for si, (space, sp_lbl, col, offset) in enumerate((
            ('pooled_latent', 'Shared 128D latent', '#2d5d7b', -width / 2),
            ('raw_neural', 'Raw neural', '#8c8c8c', width / 2),
        )):
            means, sds = [], []
            for p in al_pairs:
                vals = [r['alignment_index'] for r in al_rows if r['space'] == space and r['pair'] == p]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            ax_d.bar(x_base + offset, means, width=width, yerr=sds, color=col, alpha=.88,
                     capsize=1.8, error_kw={'lw': .75}, label=sp_lbl)
        ax_d.set_xticks(x_base, al_labels, fontsize=5.2)
        ax_d.set_ylim(0, 1.08)
        ax_d.set_ylabel('Subspace alignment index')
        ax_d.set_title('Elsayed subspace alignment (top-10)', fontsize=6.5, fontweight='normal', pad=5)
        ax_d.grid(axis='y', alpha=.15)
        ax_d.legend(loc='upper right', frameon=False, fontsize=5.3, handlelength=1.2, handletextpad=.35)
        ax_d.text(-.20, 1.07, 'd', transform=ax_d.transAxes, fontsize=8, fontweight='bold')

        # Panel e: Orthogonal variance decomposition of post-onset structured 128D latent
        vd_keys = (
            ('condition_shift_frac', 'Condition shift', '#9e2a2b'),
            ('condition_x_direction_frac', 'Cond × Dir', '#c06c00'),
            ('direction_shared_frac', 'Shared direction', '#3b6ea5'),
            ('time_shared_frac', 'Shared time', '#5b8e7d'),
        )
        y_pos = np.arange(len(vd_keys))
        vd_means = [100.0 * float(np.mean([r[k] for r in var_rows])) for k, _, _ in vd_keys]
        vd_sds = [100.0 * float(np.std([r[k] for r in var_rows], ddof=1)) for k, _, _ in vd_keys]
        vd_cols = [c for _, _, c in vd_keys]
        ax_e.barh(y_pos, vd_means, xerr=vd_sds, color=vd_cols, alpha=.88, height=.58,
                  capsize=1.8, error_kw={'lw': .75})
        for yi, vm in enumerate(vd_means):
            ax_e.text(vm + 1.5, yi, f'{vm:.1f}%', va='center', ha='left', fontsize=5.4)
        ax_e.set_yticks(y_pos, [lbl for _, lbl, _ in vd_keys], fontsize=5.5)
        ax_e.invert_yaxis()
        ax_e.set_xlim(0, max(vd_means) + 14)
        ax_e.set_xlabel('Structured post-onset variance (%)')
        ax_e.set_title('Orthogonal variance decomposition', fontsize=6.5, fontweight='normal', pad=5)
        ax_e.grid(axis='x', alpha=.15)
        ax_e.text(-.20, 1.07, 'e', transform=ax_e.transAxes, fontsize=8, fontweight='bold')

        # Panel f: Within-direction single-trial residual coupling (5-fold trial-CV Ridge R²)
        ts = sorted({r['time_ms'] for r in res_rows})
        ts_arr = np.array(ts, dtype=float)
        for cname, ls in (('active', '-'), ('passive', '--')):
            m = np.array([np.mean([r['residual_r2'] for r in res_rows if r['condition'] == cname and r['time_ms'] == t]) for t in ts])
            s = np.array([np.std([r['residual_r2'] for r in res_rows if r['condition'] == cname and r['time_ms'] == t], ddof=1) for t in ts])
            ax_f.plot(ts_arr, m, color=cond_colors[cname], ls=ls, lw=1.25, label=cname.capitalize())
            ax_f.fill_between(ts_arr, m - s, m + s, color=cond_colors[cname], alpha=.15, linewidth=0)
        ax_f.axvline(0, color='.45', ls=':', lw=.8)
        ax_f.axhline(0, color='.6', ls=':', lw=.7)
        ax_f.set_xlim(-100, 480)
        ax_f.set_xlabel('Time from movement onset (ms)')
        ax_f.set_ylabel('Single-trial residual R²')
        ax_f.set_title('Within-direction residual hand coupling', fontsize=6.5, fontweight='normal', pad=5)
        ax_f.grid(axis='y', alpha=.15)
        ax_f.legend(loc='upper left', frameon=False, fontsize=5.5, handlelength=1.4, handletextpad=.35)
        ax_f.text(-.20, 1.07, 'f', transform=ax_f.transAxes, fontsize=8, fontweight='bold')

        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved Active vs. Passive subspace figure: {output.with_suffix(".pdf")}', flush=True)


def render_method_benchmark(results, output):
    """Render cross-algorithm Monkey benchmark figure (panels a-e) in Main Figure style."""
    calc_dir = results / 'figures/calc/method_benchmark'
    req = (
        'time_resolved_decoding_all_methods.csv',
        'trajectory_tangling_all_methods.csv',
        'fidelity_and_generalization_gap.csv',
    )
    for name in req:
        if not (calc_dir / name).is_file():
            raise FileNotFoundError(
                f'Missing {calc_dir / name}; run python monkey_analysis/run_plot_calc.py method-benchmark'
            )

    dec_rows = read_numeric(calc_dir / 'time_resolved_decoding_all_methods.csv')
    tan_rows = read_numeric(calc_dir / 'trajectory_tangling_all_methods.csv')
    fid_rows = read_numeric(calc_dir / 'fidelity_and_generalization_gap.csv')
    output.parent.mkdir(parents=True, exist_ok=True)

    methods = PLOT_METHODS  # ('cebra', 'marble', 'bcne', 'geotrinity')
    clean_names = PLOT_NAMES | dict(geotrinity='GeoTrinity')
    short_names = {
        'cebra': 'CEBRA\n(behavior)',
        'marble': 'MARBLE',
        'bcne': 'BCNE',
        'geotrinity': 'GeoTrinity',
    }

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6.0, 'axes.titlesize': 6.5, 'axes.labelsize': 5.8,
        'xtick.labelsize': 5.1, 'ytick.labelsize': 5.1, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    fig = plt.figure(figsize=(210 / 25.4, 136 / 25.4), facecolor='white')
    try:
        outer = fig.add_gridspec(
            2, 1,
            left=.075, right=.97, bottom=.09, top=.88,
            hspace=.46, height_ratios=(1.0, 1.05),
        )

        # Top shared legend (methods + Active/Passive marker key)
        method_handles = [
            Line2D([], [], color=COLORS[m], lw=1.4, label=clean_names[m])
            for m in methods
        ]
        cond_handles = [
            Line2D([], [], color='.25', marker='o', mfc='.25', ls='', ms=3.8, label='Active'),
            Line2D([], [], color='.25', marker='s', mfc='white', ls='', ms=3.8, label='Passive'),
        ]
        fig.legend(
            handles=method_handles + cond_handles,
            loc='upper center',
            bbox_to_anchor=(.52, .98),
            ncol=6,
            frameon=False,
            fontsize=6.0,
            handlelength=1.4,
            handletextpad=.35,
            columnspacing=1.1,
        )

        # --- Row 0 (a-b): Time-resolved held-out native direction decoding ---
        row0 = outer[0].subgridspec(1, 2, wspace=.24).subplots()
        ts = sorted({int(r['time_ms']) for r in dec_rows})
        ts_arr = np.array(ts, dtype=float)
        for ci, (condition, lbl) in enumerate(zip(CONDITIONS, 'ab', strict=True)):
            ax = row0[ci]
            for m in methods:
                means, sds = [], []
                for t in ts:
                    vals = [
                        r['direction_balanced_accuracy']
                        for r in dec_rows
                        if r['condition'] == condition and r['method'] == m and int(r['time_ms']) == t
                    ]
                    means.append(float(np.mean(vals)))
                    sds.append(float(np.std(vals, ddof=1)))
                m_arr, s_arr = np.array(means), np.array(sds)
                lw = 1.6 if m == 'geotrinity' else 1.05
                zo = 4 if m == 'geotrinity' else 3
                ax.plot(ts_arr, m_arr, color=COLORS[m], lw=lw, zorder=zo)
                ax.fill_between(ts_arr, m_arr - s_arr, m_arr + s_arr, color=COLORS[m], alpha=.14, lw=0, zorder=zo - 1)
            ax.axvline(0, color='.45', ls=':', lw=.8)
            ax.axhline(0.125, color='.6', ls='--', lw=.7)
            ax.set_xlim(-100, 480)
            ax.set_ylim(0.0, 1.02)
            ax.set_xlabel('Time from movement onset (ms)')
            if ci == 0:
                ax.set_ylabel('Direction balanced accuracy')
            ax.set_title(f'{condition.capitalize()} time-resolved direction decoding ↑', fontsize=6.5, fontweight='normal', pad=5)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.11, 1.06, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        # --- Row 1 (c-e): Trajectory Tangling, Generalization Gap, 2D Fidelity ---
        row1 = outer[1].subgridspec(1, 3, wspace=.36).subplots()

        # Panel c: Common-grid Trajectory Tangling P90 (log scale)
        ax_c = row1[0]
        for mi, m in enumerate(methods):
            for ci, condition in enumerate(CONDITIONS):
                x = mi + (-0.15 if ci == 0 else 0.15)
                vals = [r['tangling_p90'] for r in tan_rows if r['condition'] == condition and r['method'] == m]
                color = COLORS[m]
                ax_c.scatter(np.full(len(vals), x), vals, s=7, color=color, alpha=.45, zorder=3)
                ax_c.errorbar(
                    x, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                    color=color, marker=CONDITION_MARKERS[condition],
                    mfc=color if ci == 0 else 'white', ms=3.8, lw=.95, capsize=1.8, zorder=4,
                )
        ax_c.set_yscale('log')
        ax_c.set_xticks(range(len(methods)), [short_names[m] for m in methods])
        ax_c.set_xlim(-.5, len(methods) - .5)
        ax_c.set_ylabel('Tangling 90th percentile (log)')
        ax_c.set_title('Common-grid latent tangling ↓', fontsize=6.5, fontweight='normal', pad=5)
        ax_c.grid(axis='y', alpha=.15)
        ax_c.text(-.19, 1.06, 'c', transform=ax_c.transAxes, fontsize=8, fontweight='bold')

        # Panel d: Inductive generalization gap (OOF - Test, native position R²)
        ax_d = row1[1]
        for mi, m in enumerate(methods):
            for ci, condition in enumerate(CONDITIONS):
                x = mi + (-0.15 if ci == 0 else 0.15)
                vals = [
                    r['native_gap_oof_minus_test']
                    for r in fid_rows
                    if r['condition'] == condition and r['method'] == m and r['metric'] == 'position_r2'
                ]
                color = COLORS[m]
                ax_d.scatter(np.full(len(vals), x), vals, s=7, color=color, alpha=.45, zorder=3)
                ax_d.errorbar(
                    x, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                    color=color, marker=CONDITION_MARKERS[condition],
                    mfc=color if ci == 0 else 'white', ms=3.8, lw=.95, capsize=1.8, zorder=4,
                )
        ax_d.axhline(0.0, color='.5', ls=':', lw=.8)
        ax_d.set_xticks(range(len(methods)), [short_names[m] for m in methods])
        ax_d.set_xlim(-.5, len(methods) - .5)
        ax_d.set_ylabel('Position R² gap (OOF − Test)')
        ax_d.set_title('Inductive generalization gap ↓', fontsize=6.5, fontweight='normal', pad=5)
        ax_d.grid(axis='y', alpha=.15)
        ax_d.text(-.19, 1.06, 'd', transform=ax_d.transAxes, fontsize=8, fontweight='bold')

        # Panel e: 2D visualization fidelity (Native -> 2D test position R²)
        ax_e = row1[2]
        for mi, m in enumerate(methods):
            for ci, condition in enumerate(CONDITIONS):
                sub = [
                    r for r in fid_rows
                    if r['condition'] == condition and r['method'] == m and r['metric'] == 'position_r2'
                ]
                nat_m = float(np.mean([r['native_test'] for r in sub]))
                vis_m = float(np.mean([r['vis_test'] for r in sub]))
                x_nat = mi - 0.17 + (0.0 if ci == 0 else 0.04)
                x_vis = mi + 0.17 + (0.0 if ci == 0 else 0.04)
                color = COLORS[m]
                ls = '-' if ci == 0 else '--'
                ax_e.plot([x_nat, x_vis], [nat_m, vis_m], color=color, ls=ls, lw=1.0, alpha=.85, zorder=3)
                ax_e.scatter(
                    [x_nat, x_vis], [nat_m, vis_m],
                    marker=CONDITION_MARKERS[condition],
                    facecolors=[color if ci == 0 else 'white', color if ci == 0 else 'white'],
                    edgecolors=color, s=16, linewidths=.9, zorder=4,
                )
        ax_e.axhline(0.0, color='.5', ls=':', lw=.8)
        ax_e.set_xticks(range(len(methods)), [short_names[m] for m in methods])
        ax_e.set_xlim(-.5, len(methods) - .5)
        ax_e.set_ylabel('Held-out position R² (Native → 2D)')
        ax_e.set_title('2D visualization fidelity ↑', fontsize=6.5, fontweight='normal', pad=5)
        ax_e.grid(axis='y', alpha=.15)
        ax_e.text(-.19, 1.06, 'e', transform=ax_e.transAxes, fontsize=8, fontweight='bold')

        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved cross-algorithm benchmark figure: {output.with_suffix(".pdf")}', flush=True)


def render_interpolation_analysis(results, output):
    """Plot same-direction variance-preserving interpolation benchmarks (a-d) across Active and Passive."""
    src = results / 'figures/calc/interpolation_analysis'
    same_rows = read_numeric(src / 'same_direction_variance.csv')
    output.parent.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    same_methods = ('latent_vp', 'latent_local_vp', 'latent_linear', 'template_noise')
    same_labels = {
        'latent_vp': 'Latent VP (default)',
        'latent_local_vp': 'Local kNN VP',
        'latent_linear': 'Latent linear',
        'template_noise': 'Template + noise',
    }
    same_colors = {
        'latent_vp': '#2b8cbe',
        'latent_local_vp': '#2ca25f',
        'latent_linear': '#c06c00',
        'template_noise': '#7f7f7f',
    }

    def _seed_mean_sd(rows, cond, method, field):
        seeds = sorted({int(r['seed']) for r in rows if r['condition'] == cond and r['method'] == method})
        vals = [
            float(np.nanmean([r[field] for r in rows if r['condition'] == cond and r['method'] == method and int(r['seed']) == s]))
            for s in seeds
        ]
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return m, sd

    fig = plt.figure(figsize=(210 / 25.4, 128 / 25.4), facecolor='white')
    try:
        grid = fig.add_gridspec(2, 2, left=.08, right=.97, bottom=.12, top=.90, wspace=.28, hspace=.46)
        axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)]
        x_base = np.arange(len(CONDITIONS), dtype=float)
        w4 = 0.19

        panels = (
            (axes[0], 'variance_ratio', 'Variance ratio (gen / real)', 'Between-trial variance preservation', 'a', 1.0),
            (axes[1], 'neuron_corr_r', '65×65 neuron corr fidelity r', 'Population pairwise correlation fidelity', 'b', None),
            (axes[2], 'acf_rmse', 'Temporal ACF RMSE', 'Temporal autocorrelation fidelity', 'c', None),
            (axes[3], 'nearest_rmse', 'Nearest real trial RMSE', 'Distance to nearest real trial', 'd', None),
        )
        for panel_idx, (ax, field, ylabel, title, letter, ref_y) in enumerate(panels):
            for mi, m in enumerate(same_methods):
                offset = (mi - 1.5) * w4
                means, sds = [], []
                for cond in CONDITIONS:
                    mean_v, sd_v = _seed_mean_sd(same_rows, cond, m, field)
                    means.append(mean_v)
                    sds.append(sd_v)
                ax.bar(
                    x_base + offset, means, width=w4 * 0.88, yerr=sds,
                    color=same_colors[m], alpha=0.88, capsize=1.8, error_kw=dict(lw=0.7, capthick=0.7),
                    label=same_labels[m] if panel_idx == 0 else None,
                )
            if ref_y is not None:
                ax.axhline(ref_y, color='.35', ls='--', lw=0.85)
            ax.set_xticks(x_base, [c.capitalize() for c in CONDITIONS])
            if field == 'variance_ratio':
                ax.set_ylim(0, 1.2)
            elif field == 'neuron_corr_r':
                ax.set_ylim(0, 1.05)
            else:
                ymax = max(
                    _seed_mean_sd(same_rows, c, m, field)[0] + _seed_mean_sd(same_rows, c, m, field)[1]
                    for c in CONDITIONS for m in same_methods
                ) * 1.2
                ax.set_ylim(0, ymax)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=5)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.13, 1.07, letter, transform=ax.transAxes, fontsize=8, fontweight='bold')

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc='lower center', bbox_to_anchor=(0.52, 0.01),
            ncol=4, frameon=False, fontsize=6.0, handlelength=1.3, handletextpad=0.4, columnspacing=1.5,
        )

        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved interpolation analysis figure: {output.with_suffix(".pdf")}', flush=True)


def render_interpolation_visual(results, output, seed=123):
    """Plot same-direction 2D latent_lmds spread, single-neuron waveform, and 65-neuron heatmaps for Active (a-c) and Passive (d-f)."""
    bundle_path = results / 'figures/calc/interpolation_analysis' / f'visual_bundle_seed{seed}.npz'
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f'Missing {bundle_path}; run `python monkey_analysis/run_plot_calc.py interpolation-visuals --seed {seed}`.'
        )
    data = np.load(bundle_path, allow_pickle=False)
    output.parent.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6,
        'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    t_ms = np.arange(-100, 500, dtype=float)
    fig = plt.figure(figsize=(210 / 25.4, 142 / 25.4), facecolor='white')
    try:
        grid = fig.add_gridspec(2, 3, left=.065, right=.98, bottom=.08, top=.90, wspace=.30, hspace=.44)
        letters = (('a', 'b', 'c'), ('d', 'e', 'f'))

        for row_idx, cond in enumerate(CONDITIONS):
            cond_label = cond.capitalize()
            l_xy, l_sig, l_hm = letters[row_idx]

            # Col 0: 2D latent_lmds 0 deg trial spread
            ax_xy = fig.add_subplot(grid[row_idx, 0])
            r_xy = data[f'{cond}_same_real_xy']
            lin_xy = data[f'{cond}_same_linear_xy']
            vp_xy = data[f'{cond}_same_vp_xy']
            for k in range(len(r_xy)):
                ax_xy.plot(r_xy[k, :, 0], r_xy[k, :, 1], color='#bdbdbd', lw=0.45, alpha=0.45, rasterized=True)
            for k in range(min(12, len(vp_xy))):
                ax_xy.plot(vp_xy[k, :, 0], vp_xy[k, :, 1], color='#2b8cbe', lw=0.6, alpha=0.58,
                           label='Latent VP (default)' if (k == 0 and row_idx == 0) else None)
            for k in range(min(12, len(lin_xy))):
                ax_xy.plot(lin_xy[k, :, 0], lin_xy[k, :, 1], color='#c06c00', lw=0.6, alpha=0.68,
                           label='Latent linear' if (k == 0 and row_idx == 0) else None)
            mean_r = r_xy.mean(axis=0)
            ax_xy.plot(mean_r[:, 0], mean_r[:, 1], color='black', lw=1.2, ls='--',
                       label='Real 0° mean' if row_idx == 0 else None)
            pts = r_xy.reshape(-1, 2)
            xlo, xhi = np.percentile(pts[:, 0], [1, 99])
            ylo, yhi = np.percentile(pts[:, 1], [1, 99])
            dx = max(xhi - xlo, 1e-3) * 0.14
            dy = max(yhi - ylo, 1e-3) * 0.14
            ax_xy.set_xlim(xlo - dx, xhi + dx)
            ax_xy.set_ylim(ylo - dy, yhi + dy)
            ax_xy.set_xlabel('LMDS 1')
            ax_xy.set_ylabel('LMDS 2')
            ax_xy.set_title(f'{cond_label} 0° trial spread (latent LMDS)', fontsize=6.5, fontweight='normal', pad=5)
            if row_idx == 0:
                ax_xy.legend(loc='lower left', frameon=False, fontsize=5.2, handlelength=1.3, handletextpad=0.35, labelspacing=0.2)
            ax_xy.text(-.18, 1.07, l_xy, transform=ax_xy.transAxes, fontsize=8, fontweight='bold')

            # Col 1: Single-neuron waveform & +/- 1 SD envelope
            ax_sig = fig.add_subplot(grid[row_idx, 1])
            ch = int(data[f'{cond}_best_ch'])
            for tag, col, ls, lbl, zord in (
                ('noise', '#8c8c8c', ':', 'Template + noise', 2),
                ('lin', '#c06c00', '-', 'Latent linear', 3),
                ('vp', '#2b8cbe', '-', 'Latent VP (default)', 4),
                ('real', 'black', '--', 'Real 0°', 5),
            ):
                m = data[f'{cond}_sig_{tag}_mean']
                s = data[f'{cond}_sig_{tag}_std']
                ax_sig.plot(t_ms, m, color=col, ls=ls, lw=1.1 if tag != 'noise' else 0.9,
                            label=lbl if row_idx == 0 else None, zorder=zord)
                if tag in ('real', 'lin', 'vp'):
                    alpha_f = 0.14 if tag == 'real' else 0.18
                    ax_sig.fill_between(t_ms, m - s, m + s, color=col, alpha=alpha_f, linewidth=0, zorder=zord - 1)
            ax_sig.axvline(0, color='.45', ls=':', lw=0.8)
            ax_sig.set_xlim(-100, 500)
            ax_sig.set_xlabel('Time from movement onset (ms)')
            ax_sig.set_ylabel('Firing activity (a.u.)')
            ax_sig.set_title(f'{cond_label} 0° neuron waveform (ch {ch})', fontsize=6.5, fontweight='normal', pad=5)
            ax_sig.grid(axis='y', alpha=.15)
            if row_idx == 0:
                ax_sig.legend(loc='upper left', frameon=False, fontsize=5.1, handlelength=1.3, handletextpad=0.35, labelspacing=0.2)
            ax_sig.text(-.18, 1.07, l_sig, transform=ax_sig.transAxes, fontsize=8, fontweight='bold')

            # Col 2: 65-neuron single-trial activity heatmaps
            sub_hm = grid[row_idx, 2].subgridspec(3, 1, hspace=0.22)
            hm_real = data[f'{cond}_hm_real_trial']
            hm_vp = data[f'{cond}_hm_vp_trial']
            hm_noise = data[f'{cond}_hm_noise_trial']
            vmin = float(np.percentile(hm_real, 2))
            vmax = float(np.percentile(hm_real, 98))
            for si, (mat, name) in enumerate((
                (hm_real, 'Real trial'),
                (hm_vp, 'Latent VP'),
                (hm_noise, 'Template + noise'),
            )):
                ax_s = fig.add_subplot(sub_hm[si, 0])
                ax_s.imshow(
                    mat, aspect='auto', origin='lower', cmap='magma',
                    vmin=vmin, vmax=vmax, extent=(-100, 500, 0, mat.shape[0]),
                    interpolation='nearest',
                )
                ax_s.axvline(0, color='white', ls=':', lw=0.7, alpha=0.85)
                ax_s.set_yticks([0, 64])
                ax_s.set_ylabel(name, fontsize=5.2, labelpad=2)
                if si < 2:
                    ax_s.set_xticks([])
                else:
                    ax_s.set_xlabel('Time from movement onset (ms)')
                if si == 0:
                    ax_s.set_title(f'{cond_label} 0° 65-neuron single trial', fontsize=6.5, fontweight='normal', pad=5)
                    ax_s.text(-.18, 1.24, l_hm, transform=ax_s.transAxes, fontsize=8, fontweight='bold')

        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved interpolation visual figure: {output.with_suffix(".pdf")}', flush=True)



# =============================================================================
# Consolidated S6 (Dynamics & Subspace) and S7 (Forecasting & Generation)
# =============================================================================

S6DS_S6DS_DYN_DIR = ROOT / 'results/monkey/figures/calc/active_passive_dynamics'
S6DS_S6DS_SUB_DIR = ROOT / 'results/monkey/figures/calc/active_passive_subspace'
S6DS_S6DS_DEFAULT_OUT = ROOT / 'results/monkey/figures/supp/monkey_supp_S6'


def _s6ds_s6ds_read_csv(path: Path) -> list[dict]:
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


def render_s6_dynamics_subspace(output: Path) -> None:
    dec_rows = _s6ds_read_csv(S6DS_DYN_DIR / 'time_resolved_decoding.csv')
    spd_rows = _s6ds_read_csv(S6DS_DYN_DIR / 'latent_speed.csv')
    tan_t_rows = _s6ds_read_csv(S6DS_DYN_DIR / 'trajectory_tangling_time.csv')
    tan_s_rows = _s6ds_read_csv(S6DS_DYN_DIR / 'trajectory_tangling_summary.csv')

    dim_rows = _s6ds_read_csv(S6DS_SUB_DIR / 'subspace_dimensionality.csv')
    ang_rows = _s6ds_read_csv(S6DS_SUB_DIR / 'principal_angles.csv')
    al_rows = _s6ds_read_csv(S6DS_SUB_DIR / 'alignment_index.csv')
    var_rows = _s6ds_read_csv(S6DS_SUB_DIR / 'variance_decomposition.csv')
    res_rows = _s6ds_read_csv(S6DS_SUB_DIR / 'residual_coupling.csv')

    cond_colors = {'active': '#c06c00', 'passive': '#3b6ea5', 'pooled': '#444444'}
    cond_styles = {'active': '-', 'passive': '--'}
    comp_styles = {
        'active_vs_passive': ('#9e2a2b', '-', 'o', 'Active vs. Passive'),
        'active_split_half': ('#c06c00', '--', 's', 'Active split-half'),
        'passive_split_half': ('#3b6ea5', '--', '^', 'Passive split-half'),
        'random_baseline': ('.55', ':', None, 'Random subspace'),
    }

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

    def _agg_curve(rows, cond, field):
        sub = [r for r in rows if r['condition'] == cond]
        ts = sorted({r['time_ms'] for r in sub})
        means = np.array([np.mean([r[field] for r in sub if r['time_ms'] == t]) for t in ts])
        sds = np.array([np.std([r[field] for r in sub if r['time_ms'] == t], ddof=1) for t in ts])
        return np.array(ts, dtype=float), means, sds

    fig = plt.figure(figsize=(183 / 25.4, 206 / 25.4), facecolor='white')
    try:
        gs_dyn = fig.add_gridspec(1, 3, left=.082, right=.968, top=.942, bottom=.725, wspace=.35)
        gs_sub = fig.add_gridspec(2, 3, left=.082, right=.968, top=.622, bottom=.055, wspace=.35, hspace=.48)

        fig.text(0.014, 0.974, 'Active vs. Passive latent dynamics (3 seeds)',
                 fontsize=6.4, fontweight='bold', color='#475569')
        fig.add_artist(mpl.lines.Line2D([0.014, 0.976], [0.674, 0.674], transform=fig.transFigure,
                                        color='#e2e8f0', lw=0.75))
        fig.text(0.014, 0.654, 'Shared-latent and raw-neural subspace geometry (3 seeds)',
                 fontsize=6.4, fontweight='bold', color='#475569')

        # =====================================================================
        # ROW 1 (a-c): LATENT DYNAMICS
        # =====================================================================
        # a: Time-resolved position decoding
        ax_a = fig.add_subplot(gs_dyn[0, 0])
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(dec_rows, cond, 'position_r2')
            ax_a.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.25, label=cond.capitalize())
            ax_a.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax_a.axvline(0, color='.45', ls=':', lw=.8)
        ax_a.axhline(0, color='.6', ls=':', lw=.7)
        ax_a.set_xlim(-100, 480)
        ax_a.set_ylabel('Position R²')
        ax_a.set_xlabel('Time from movement onset (ms)')
        ax_a.set_title('Time-resolved position decoding', fontsize=6.5, fontweight='normal', pad=4)
        ax_a.grid(axis='y', alpha=.15)
        ax_a.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
                    fontsize=4.8, handlelength=1.3, handletextpad=0.35)
        ax_a.text(-.22, 1.07, 'a', transform=ax_a.transAxes, fontsize=8, fontweight='bold')

        # b: Latent speed
        ax_b = fig.add_subplot(gs_dyn[0, 1])
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(spd_rows, cond, 'speed_mean')
            ax_b.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.25)
            ax_b.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax_b.axvline(0, color='.45', ls=':', lw=.8)
        ax_b.set_xlim(-100, 500)
        ax_b.set_ylim(bottom=0)
        ax_b.set_ylabel('Latent speed (units / s)')
        ax_b.set_xlabel('Time from movement onset (ms)')
        ax_b.set_title('Latent trajectory speed', fontsize=6.5, fontweight='normal', pad=4)
        ax_b.grid(axis='y', alpha=.15)
        ax_b.text(-.22, 1.07, 'b', transform=ax_b.transAxes, fontsize=8, fontweight='bold')

        # c: Latent tangling Q(t) + 90th pct inset
        ax_c = fig.add_subplot(gs_dyn[0, 2])
        for cond in CONDITIONS:
            ts, m, s = _agg_curve(tan_t_rows, cond, 'tangling_mean')
            ax_c.plot(ts, m, color=cond_colors[cond], ls=cond_styles[cond], lw=1.25)
            ax_c.fill_between(ts, m - s, m + s, color=cond_colors[cond], alpha=.16, linewidth=0)
        ax_c.axvline(0, color='.45', ls=':', lw=.8)
        ax_c.set_xlim(-100, 500)
        ax_c.set_ylim(0, 660)
        ax_c.set_ylabel('Trajectory tangling Q(t)')
        ax_c.set_xlabel('Time from movement onset (ms)')
        ax_c.set_title('Latent trajectory tangling', fontsize=6.5, fontweight='normal', pad=4)
        ax_c.grid(axis='y', alpha=.15)
        ax_c.text(-.22, 1.07, 'c', transform=ax_c.transAxes, fontsize=8, fontweight='bold')

        inset = ax_c.inset_axes((.58, .58, .38, .38))
        for ci, cond in enumerate(CONDITIONS):
            vals = [r['tangling_p90'] for r in tan_s_rows if r['condition'] == cond]
            inset.scatter(np.full(len(vals), ci), vals, s=9, color=cond_colors[cond], alpha=.55, zorder=3)
            inset.errorbar(
                ci, float(np.mean(vals)), yerr=float(np.std(vals, ddof=1)),
                color=cond_colors[cond], marker=CONDITION_MARKERS[cond],
                mfc=cond_colors[cond] if ci == 0 else 'white',
                ms=3.6, lw=0.95, capsize=1.8, zorder=4,
            )
        inset.set_xticks([0, 1], ['Act', 'Pas'], fontsize=4.8)
        inset.set_xlim(-.5, 1.5)
        inset.set_ylim(0, 660)
        inset.set_title('90th pct Q', fontsize=5.0, pad=2)
        inset.tick_params(axis='y', labelsize=4.6)
        inset.grid(axis='y', alpha=.15)

        # =====================================================================
        # ROWS 2-3 (d-i): SUBSPACE GEOMETRY
        # =====================================================================
        ax_d = fig.add_subplot(gs_sub[0, 0])
        ax_e = fig.add_subplot(gs_sub[0, 1])
        ax_f = fig.add_subplot(gs_sub[0, 2])
        ax_g = fig.add_subplot(gs_sub[1, 0])
        ax_h = fig.add_subplot(gs_sub[1, 1])
        ax_i = fig.add_subplot(gs_sub[1, 2])

        # d: Cumulative variance spectrum
        ks = np.arange(1, 21)
        for cname, ls in (('active', '-'), ('passive', '--'), ('pooled', ':')):
            sub = [r for r in dim_rows if r['space'] == 'pooled_latent' and r['condition'] == cname]
            vals = np.array([[r[f'cumvar_{k}'] for k in ks] for r in sub], dtype=float)
            m, s = vals.mean(axis=0), vals.std(axis=0, ddof=1)
            pr_m = float(np.mean([r['participation_ratio'] for r in sub]))
            ax_d.plot(ks, m, color=cond_colors[cname], ls=ls, lw=1.2, label=f'{cname.capitalize()} (PR={pr_m:.1f})')
            ax_d.fill_between(ks, m - s, m + s, color=cond_colors[cname], alpha=.14, linewidth=0)
        ax_d.set_xlim(1, 20)
        ax_d.set_ylim(0, 1.03)
        ax_d.set_xticks([1, 5, 10, 15, 20])
        ax_d.set_xlabel('Principal component')
        ax_d.set_ylabel('Cumulative explained var.')
        ax_d.set_title('Shared-latent variance spectrum', fontsize=6.5, fontweight='normal', pad=4)
        ax_d.grid(axis='y', alpha=.15)
        ax_d.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
                    fontsize=4.7, handlelength=1.3, handletextpad=0.35)
        ax_d.text(-.22, 1.07, 'd', transform=ax_d.transAxes, fontsize=8, fontweight='bold')

        # e & f: Principal angles (shared 128D latent & raw neural)
        for ax, space, title, lbl in (
            (ax_e, 'pooled_latent', 'Principal angles (128D latent)', 'e'),
            (ax_f, 'raw_neural', 'Principal angles (raw neural)', 'f'),
        ):
            ang_ks = sorted({int(r['angle_index']) for r in ang_rows if r['space'] == space})
            for comp, (col, ls, mk, text) in comp_styles.items():
                sub = [r for r in ang_rows if r['space'] == space and r['comparison'] == comp]
                means = [float(np.mean([r['angle_deg'] for r in sub if int(r['angle_index']) == k])) for k in ang_ks]
                sds = [float(np.std([r['angle_deg'] for r in sub if int(r['angle_index']) == k], ddof=1))
                       if len([r for r in sub if int(r['angle_index']) == k]) > 1 else 0.0 for k in ang_ks]
                ax.plot(ang_ks, means, color=col, ls=ls, lw=1.15, marker=mk, ms=2.4 if mk else 0, label=text)
                if any(sd > 0 for sd in sds):
                    ax.fill_between(ang_ks, np.array(means) - np.array(sds), np.array(means) + np.array(sds),
                                    color=col, alpha=.15, linewidth=0)
            ax.set_xlim(0.7, max(ang_ks) + 0.3)
            ax.set_ylim(0, 95)
            ax.set_xticks([1, 3, 5, 7, 10])
            ax.set_yticks([0, 30, 60, 90])
            ax.set_xlabel('Principal angle index')
            ax.set_ylabel('Angle (deg)')
            ax.set_title(title, fontsize=6.5, fontweight='normal', pad=4)
            ax.grid(axis='y', alpha=.15)
            ax.text(-.22, 1.07, lbl, transform=ax.transAxes, fontsize=8, fontweight='bold')

        fig.legend(
            *ax_e.get_legend_handles_labels(), loc='lower right', bbox_to_anchor=(0.968, 0.648),
            ncol=4, frameon=False, fontsize=4.8, handlelength=1.2, handletextpad=0.3, columnspacing=0.85,
        )

        # g: Elsayed subspace alignment
        al_pairs = ('active_split_half', 'passive_split_half', 'active_on_passive', 'passive_on_active')
        al_labels = ('Active\nsplit-half', 'Passive\nsplit-half', 'Active\n→ Passive', 'Passive\n→ Active')
        x_base = np.arange(len(al_pairs), dtype=float)
        width = 0.34
        for space, sp_lbl, col, offset in (
            ('pooled_latent', 'Shared 128D latent', '#2d5d7b', -width / 2),
            ('raw_neural', 'Raw neural', '#8c8c8c', width / 2),
        ):
            means, sds = [], []
            for p in al_pairs:
                vals = [r['alignment_index'] for r in al_rows if r['space'] == space and r['pair'] == p]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            ax_g.bar(x_base + offset, means, width=width, yerr=sds, color=col, alpha=.88,
                     capsize=1.6, error_kw={'lw': .7}, label=sp_lbl)
        ax_g.set_xticks(x_base, al_labels, fontsize=4.9)
        ax_g.set_ylim(0, 1.12)
        ax_g.set_ylabel('Subspace alignment index')
        ax_g.set_title('Elsayed subspace alignment (top-10)', fontsize=6.5, fontweight='normal', pad=4)
        ax_g.grid(axis='y', alpha=.15)
        ax_g.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
                    fontsize=4.7, handlelength=1.1, handletextpad=0.3)
        ax_g.text(-.22, 1.07, 'g', transform=ax_g.transAxes, fontsize=8, fontweight='bold')

        # h: Orthogonal variance decomposition
        vd_keys = (
            ('condition_shift_frac', 'Condition shift', '#9e2a2b'),
            ('condition_x_direction_frac', 'Cond × Dir', '#c06c00'),
            ('direction_shared_frac', 'Shared dir.', '#3b6ea5'),
            ('time_shared_frac', 'Shared time', '#5b8e7d'),
        )
        y_pos = np.arange(len(vd_keys))
        vd_means = [100.0 * float(np.mean([r[k] for r in var_rows])) for k, _, _ in vd_keys]
        vd_sds = [100.0 * float(np.std([r[k] for r in var_rows], ddof=1)) for k, _, _ in vd_keys]
        ax_h.barh(y_pos, vd_means, xerr=vd_sds, color=[c for _, _, c in vd_keys], alpha=.88,
                  height=.56, capsize=1.6, error_kw={'lw': .7})
        for yi, vm in enumerate(vd_means):
            ax_h.text(vm + 1.5, yi, f'{vm:.1f}%', va='center', ha='left', fontsize=5.1)
        ax_h.set_yticks(y_pos, [lbl for _, lbl, _ in vd_keys], fontsize=5.2)
        ax_h.invert_yaxis()
        ax_h.set_xlim(0, max(vd_means) + 15)
        ax_h.set_xlabel('Structured post-onset var. (%)')
        ax_h.set_title('Orthogonal variance decomposition', fontsize=6.5, fontweight='normal', pad=4)
        ax_h.grid(axis='x', alpha=.15)
        ax_h.text(-.22, 1.07, 'h', transform=ax_h.transAxes, fontsize=8, fontweight='bold')

        # i: Within-direction residual hand coupling
        ts = sorted({r['time_ms'] for r in res_rows})
        ts_arr = np.array(ts, dtype=float)
        for cname, ls in (('active', '-'), ('passive', '--')):
            m = np.array([np.mean([r['residual_r2'] for r in res_rows if r['condition'] == cname and r['time_ms'] == t]) for t in ts])
            s = np.array([np.std([r['residual_r2'] for r in res_rows if r['condition'] == cname and r['time_ms'] == t], ddof=1) for t in ts])
            ax_i.plot(ts_arr, m, color=cond_colors[cname], ls=ls, lw=1.2, label=cname.capitalize())
            ax_i.fill_between(ts_arr, m - s, m + s, color=cond_colors[cname], alpha=.15, linewidth=0)
        ax_i.axvline(0, color='.45', ls=':', lw=.8)
        ax_i.axhline(0, color='.6', ls=':', lw=.7)
        ax_i.set_xlim(-100, 480)
        ax_i.set_xlabel('Time from movement onset (ms)')
        ax_i.set_ylabel('Single-trial residual R²')
        ax_i.set_title('Within-direction residual coupling', fontsize=6.5, fontweight='normal', pad=4)
        ax_i.grid(axis='y', alpha=.15)
        ax_i.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
                    fontsize=4.8, handlelength=1.3, handletextpad=0.35)
        ax_i.text(-.22, 1.07, 'i', transform=ax_i.transAxes, fontsize=8, fontweight='bold')

        output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved Monkey S6: {output.with_suffix(".pdf")}', flush=True)


S7G_RAT_ALL4_CSV = ROOT / 'results/rat/figures/supp/rat_all4_forecast_metrics.csv'
S7G_RECON_ROOT = ROOT / 'results/monkey/figures/calc/reconstruction/individual_trials'
S7G_MONKEY_VIS_NPZ = ROOT / 'results/monkey/figures/calc/interpolation_analysis/visual_bundle_seed123.npz'
S7G_MONKEY_BENCH_CSV = ROOT / 'results/monkey/figures/calc/generation_benchmark/generation_benchmark.csv'
S7G_MONKEY_TIMING_CSV = ROOT / 'results/monkey/figures/calc/generation_benchmark/timing.csv'
S7G_MONKEY_BENCH_VIS_NPZ = ROOT / 'results/monkey/figures/calc/generation_benchmark/visual_seed123.npz'
S7G_DEFAULT_OUT = ROOT / 'results/monkey/figures/supp/monkey_supp_S7'


def _s7g_s7g_read_csv(path: Path) -> list[dict]:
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


def _load_mean_reconstruction(cond: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load first 0° trial (active: 7, passive: 0) real, 3-seed mean recon, and 3-seed mean |err|."""
    reals, recons, errs = [], [], []
    trial_idx = -1
    for seed in SEEDS:
        npz = np.load(S7G_RECON_ROOT / cond / f'seed_{seed}/geotrinity.npz', allow_pickle=False)
        dirs = np.asarray(npz['direction'], dtype=int)
        idx = int(np.flatnonzero(dirs == 0)[0])
        trial_idx = idx
        real = np.asarray(npz['real'][idx], dtype=np.float32).T          # (65, 600)
        recon = np.asarray(npz['reconstructed'][idx], dtype=np.float32).T  # (65, 600)
        reals.append(real)
        recons.append(recon)
        errs.append(np.abs(real - recon))
    return reals[0], np.mean(recons, axis=0), np.mean(errs, axis=0), trial_idx


def render_s7_generation(output: Path) -> None:
    rat_rows = _s7g_read_csv(S7G_RAT_ALL4_CSV)
    act_real, act_recon, act_err, _ = _load_mean_reconstruction('active')
    pas_real, pas_recon, pas_err, _ = _load_mean_reconstruction('passive')
    monkey_vis = np.load(S7G_MONKEY_VIS_NPZ, allow_pickle=False)
    monkey_bvis = np.load(S7G_MONKEY_BENCH_VIS_NPZ, allow_pickle=False)
    bench_rows = _s7g_read_csv(S7G_MONKEY_BENCH_CSV)
    timing_rows = _s7g_read_csv(S7G_MONKEY_TIMING_CSV)

    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans'],
        'font.size': 6,
        'axes.titlesize': 6.4,
        'axes.labelsize': 5.9,
        'xtick.labelsize': 5.4,
        'ytick.labelsize': 5.4,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig = plt.figure(figsize=(183 / 25.4, 256 / 25.4), facecolor='white')
    try:
        # Four clean thematic bands:
        # Band 1 (a-c): Rat CA1 cross-animal causal forecasting (all 4 rats)
        # Band 2 (d-e): Monkey M1 single-trial 65-neuron reconstruction
        # Band 3 (f-h): Monkey M1 Passive 0° trajectory generation
        # Band 4 (i-k): Monkey M1 extended 6-method generation diagnostics
        gs_rat = fig.add_gridspec(1, 3, left=.074, right=.944, top=.934, bottom=.790, wspace=.35)
        gs_rec = fig.add_gridspec(
            2, 6, left=.074, right=.942, top=.710, bottom=.492,
            width_ratios=[1.0, 1.0, 0.045, 0.24, 1.0, 0.045], wspace=.15, hspace=.22,
        )
        gs_pas = fig.add_gridspec(1, 3, left=.074, right=.944, top=.412, bottom=.256, wspace=.35)
        gs_ext = fig.add_gridspec(1, 3, left=.074, right=.944, top=.168, bottom=.040, wspace=.35)

        # Flush-left slate-gray section labels + subtle dividers
        fig.text(0.014, 0.976, 'Rat CA1 · Cross-animal zero-training causal forecasting (all 4 rats, 3 seeds)',
                 fontsize=6.3, fontweight='bold', color='#475569')
        fig.add_artist(mpl.lines.Line2D([0.014, 0.976], [0.748, 0.748], transform=fig.transFigure,
                                        color='#e2e8f0', lw=0.75))
        fig.text(0.014, 0.733, 'Monkey M1 · Single-trial reconstruction (65 neurons, 3-seed mean)',
                 fontsize=6.3, fontweight='bold', color='#475569')
        fig.add_artist(mpl.lines.Line2D([0.014, 0.976], [0.452, 0.452], transform=fig.transFigure,
                                        color='#e2e8f0', lw=0.75))
        fig.text(0.014, 0.437, 'Monkey M1 · Passive 0° trajectory generation (complementing Main Fig. 4 Active 0°)',
                 fontsize=6.3, fontweight='bold', color='#475569')
        fig.add_artist(mpl.lines.Line2D([0.014, 0.976], [0.214, 0.214], transform=fig.transFigure,
                                        color='#e2e8f0', lw=0.75))
        fig.text(0.014, 0.200, 'Monkey M1 · Extended 6-method generation diagnostics (Active & Passive, 3 seeds)',
                 fontsize=6.3, fontweight='bold', color='#475569')

        # =====================================================================
        # BAND 1 (a-c): RAT CA1 ALL-4-RAT FORECASTING GENERALIZATION
        # =====================================================================
        animals = ('achilles', 'buddy', 'cicero', 'gatsby')
        animal_labels = ('Achilles', 'Buddy', 'Cicero', 'Gatsby')
        rat_methods = ('Persistence', 'Linear Ridge', 'Raw kNN-transition', 'GeoTrinity')
        rat_colors = {
            'Persistence': '#94a3b8',
            'Linear Ridge': '#ae017e',
            'Raw kNN-transition': '#3b82f6',
            'GeoTrinity': '#c06c00',
        }
        animal_colors = {
            'achilles': '#c06c00',
            'buddy': '#2ca25f',
            'cicero': '#3b82f6',
            'gatsby': '#ae017e',
        }

        def _rat_val(animal: str, method: str, horizon_s: float, field: str):
            vals = [
                r[field] for r in rat_rows
                if r['animal'] == animal and r['method'] == method
                and abs(r['horizon_s'] - horizon_s) < 1e-6 and np.isfinite(r[field])
            ]
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        x_rat = np.arange(len(animals), dtype=float)
        w4 = 0.19

        # a: 4-rat future position MAE at 2.5 s (complements Rat S6f at 1.5 s)
        ax_a = fig.add_subplot(gs_rat[0, 0])
        for mi, m in enumerate(rat_methods):
            offset = (mi - 1.5) * w4
            means, sds = zip(*[_rat_val(a, m, 2.5, 'pos_mae_cm') for a in animals])
            ax_a.bar(
                x_rat + offset, means, width=w4 * 0.88, yerr=sds,
                color=rat_colors[m], alpha=0.90, capsize=1.3,
                error_kw=dict(lw=0.6, capthick=0.6), label=m,
            )
        ax_a.set_xticks(x_rat, animal_labels, fontsize=5.2)
        ax_a.set_ylim(0, 86)
        ax_a.set_ylabel('Position MAE at 2.5 s (cm) ↓')
        ax_a.set_title('4-rat causal forecast MAE (2.5 s)', fontsize=6.4, fontweight='normal', pad=4)
        ax_a.grid(axis='y', alpha=.15)
        ax_a.text(-.20, 1.08, 'a', transform=ax_a.transAxes, fontsize=8, fontweight='bold')

        # b: 4-rat future direction balanced accuracy at 1.5 s
        ax_b = fig.add_subplot(gs_rat[0, 1])
        for mi, m in enumerate(rat_methods):
            offset = (mi - 1.5) * w4
            means, sds = zip(*[_rat_val(a, m, 1.5, 'dir_ba_pct') for a in animals])
            ax_b.bar(
                x_rat + offset, means, width=w4 * 0.88, yerr=sds,
                color=rat_colors[m], alpha=0.90, capsize=1.3,
                error_kw=dict(lw=0.6, capthick=0.6),
            )
        ax_b.axhline(50.0, color='#334155', ls=':', lw=0.8, zorder=5)
        ax_b.text(
            3.42, 51.5, 'Chance (50%)', ha='right', va='bottom', fontsize=4.4, color='#334155',
            bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.82), zorder=6,
        )
        ax_b.set_xticks(x_rat, animal_labels, fontsize=5.2)
        ax_b.set_ylim(0, 96)
        ax_b.set_ylabel('Direction BA at 1.5 s (%) ↑')
        ax_b.set_title('4-rat direction decoding (1.5 s)', fontsize=6.4, fontweight='normal', pad=4)
        ax_b.grid(axis='y', alpha=.15)
        ax_b.text(-.20, 1.08, 'b', transform=ax_b.transAxes, fontsize=8, fontweight='bold')

        handles_r, labels_r = ax_a.get_legend_handles_labels()
        fig.legend(
            handles_r, labels_r, loc='lower left', bbox_to_anchor=(0.074, 0.952),
            ncol=4, frameon=False, fontsize=4.7, handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        )

        # c: 4-rat GeoTrinity latent manifold convergence (0.025-2.5 s)
        ax_c = fig.add_subplot(gs_rat[0, 2])
        rat_horizons = [0.025, 0.25, 0.5, 1.0, 1.5, 2.5]
        for a, lbl in zip(animals, animal_labels):
            means, sds = zip(*[_rat_val(a, 'GeoTrinity', h, 'off_manifold') for h in rat_horizons])
            means = np.asarray(means)
            sds = np.asarray(sds)
            ax_c.plot(rat_horizons, means, color=animal_colors[a], lw=1.25, marker='o', ms=2.5, label=lbl)
            ax_c.fill_between(rat_horizons, means - sds, means + sds, color=animal_colors[a], alpha=0.15, linewidth=0)
        ax_c.axhline(1.0, color='#64748b', ls=':', lw=0.8)
        ax_c.set_xlim(0, 2.6)
        ax_c.set_ylim(0, 16.5)
        ax_c.set_xlabel('Forecast horizon (s)')
        ax_c.set_ylabel('Off-manifold (× train 1-NN) ↓')
        ax_c.set_title('4-rat manifold convergence', fontsize=6.4, fontweight='normal', pad=4)
        ax_c.grid(axis='y', alpha=.15)
        ax_c.legend(
            loc='upper right', ncol=2, frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.4, handlelength=1.0, handletextpad=0.28, columnspacing=0.55, labelspacing=0.15, borderpad=0.2,
        )
        ax_c.text(-.20, 1.08, 'c', transform=ax_c.transAxes, fontsize=8, fontweight='bold')

        # =====================================================================
        # BAND 2 (d-e): MONKEY SINGLE-TRIAL 65-NEURON RECONSTRUCTION
        # =====================================================================
        vmax_act = float(max(np.percentile(act_real, 99.5), np.percentile(pas_real, 99.5)))
        vmax_err = float(max(np.percentile(act_err, 99.5), np.percentile(pas_err, 99.5)))
        im_act = None
        im_err = None
        for ridx, (cond_lbl, letter, real_m, rec_m, err_m) in enumerate((
            ('Active\nNeuron', 'd', act_real, act_recon, act_err),
            ('Passive\nNeuron', 'e', pas_real, pas_recon, pas_err),
        )):
            for cidx, (mat, title) in enumerate((
                (real_m, 'Real activity'),
                (rec_m, 'GeoTrinity reconstruction'),
            )):
                ax = fig.add_subplot(gs_rec[ridx, cidx])
                im_act = ax.imshow(
                    mat, aspect='auto', origin='lower', cmap='viridis', vmin=0.0, vmax=vmax_act,
                    extent=(-100, 500, 0, mat.shape[0]), interpolation='nearest',
                )
                ax.axvline(0, color='white', ls=':', lw=0.65, alpha=0.8)
                ax.set_yticks([0, 32, 64])
                if cidx == 0:
                    ax.set_ylabel(cond_lbl, fontsize=5.5, labelpad=2)
                    ax.text(-.22, 1.07, letter, transform=ax.transAxes, fontsize=8, fontweight='bold')
                else:
                    ax.set_yticklabels([])
                if ridx == 0:
                    ax.set_title(title, fontsize=6.4, fontweight='normal', pad=4)
                    ax.set_xticks([])
                else:
                    ax.set_xticks([0, 200, 400])
                    ax.set_xlabel('Time from movement onset (ms)')

            ax_e = fig.add_subplot(gs_rec[ridx, 4])
            im_err = ax_e.imshow(
                err_m, aspect='auto', origin='lower', cmap='magma', vmin=0.0, vmax=vmax_err,
                extent=(-100, 500, 0, err_m.shape[0]), interpolation='nearest',
            )
            ax_e.axvline(0, color='white', ls=':', lw=0.65, alpha=0.8)
            ax_e.set_yticks([0, 32, 64])
            ax_e.set_yticklabels([])
            if ridx == 0:
                ax_e.set_title('Mean |error|', fontsize=6.4, fontweight='normal', pad=4)
                ax_e.set_xticks([])
            else:
                ax_e.set_xticks([0, 200, 400])
                ax_e.set_xlabel('Time from movement onset (ms)')

        cax_a = fig.add_subplot(gs_rec[:, 2])
        cb_a = fig.colorbar(im_act, cax=cax_a)
        cb_a.set_label('Activity', fontsize=5.1, labelpad=2)
        cb_a.ax.tick_params(labelsize=4.6, length=2, pad=1.5)

        cax_e = fig.add_subplot(gs_rec[:, 5])
        cb_e = fig.colorbar(im_err, cax=cax_e)
        cb_e.set_label('|Error|', fontsize=5.1, labelpad=2)
        cb_e.ax.tick_params(labelsize=4.6, length=2, pad=1.5)

        # =====================================================================
        # BAND 3 (f-h): MONKEY PASSIVE 0° GENERATION VISUALS
        # =====================================================================
        ax_f = fig.add_subplot(gs_pas[0, 0])
        t_ms = np.arange(-100, 500, dtype=float)
        ch = int(monkey_bvis['passive_best_ch'])
        real_pm = monkey_bvis['passive_real_mean']
        for key, col, ls, lbl, zord in (
            ('ddpm_1d', '#ae017e', ':', '1D-DDPM', 2),
            ('seq_vae', '#3b82f6', '-.', 'Seq-VAE', 3),
            ('pca_gaussian', '#2ca25f', '-', 'PCA-Gaussian', 4),
            ('geotrinity_vp', '#c06c00', '-', 'GeoTrinity VP', 5),
            ('real', 'black', '--', 'Real 0°', 6),
        ):
            m = monkey_bvis[f'passive_{key}_mean']
            s = monkey_bvis[f'passive_{key}_std']
            if key != 'real':
                r_val = float(np.corrcoef(m, real_pm)[0, 1])
                legend_lbl = f'{lbl} (r={r_val:.3f})'
            else:
                legend_lbl = lbl
            ax_f.plot(t_ms, m, color=col, ls=ls, lw=1.2 if key in ('real', 'geotrinity_vp') else 0.9, label=legend_lbl, zorder=zord)
            if key in ('real', 'geotrinity_vp'):
                ax_f.fill_between(t_ms, m - s, m + s, color=col, alpha=0.16, linewidth=0, zorder=zord - 1)
        ax_f.axvline(0, color='.45', ls=':', lw=0.8)
        ax_f.set_xlim(-100, 500)
        ax_f.set_ylim(0.0, 0.132)
        ax_f.set_xlabel('Time from movement onset (ms)')
        ax_f.set_ylabel('Firing activity (a.u.)')
        ax_f.set_title(f'Generated waveform (Passive 0°, ch {ch})', fontsize=6.4, fontweight='normal', pad=4)
        ax_f.grid(axis='y', alpha=.15)
        ax_f.legend(
            loc='upper right', frameon=True, facecolor='white', framealpha=0.88, edgecolor='none',
            fontsize=4.3, handlelength=1.1, handletextpad=0.3, labelspacing=0.14, borderpad=0.18,
        )
        ax_f.text(-.20, 1.07, 'f', transform=ax_f.transAxes, fontsize=8, fontweight='bold')

        ax_g = fig.add_subplot(gs_pas[0, 1])
        r_xy = monkey_vis['passive_same_real_xy']
        lin_xy = monkey_vis['passive_same_linear_xy']
        vp_xy = monkey_vis['passive_same_vp_xy']
        for k in range(len(r_xy)):
            ax_g.plot(r_xy[k, :, 0], r_xy[k, :, 1], color='#cbd5e1', lw=0.45, alpha=0.5, rasterized=True)
        for k in range(min(12, len(vp_xy))):
            ax_g.plot(vp_xy[k, :, 0], vp_xy[k, :, 1], color='#c06c00', lw=0.6, alpha=0.6,
                      label='GeoTrinity VP' if k == 0 else None)
        for k in range(min(12, len(lin_xy))):
            ax_g.plot(lin_xy[k, :, 0], lin_xy[k, :, 1], color='#2b8cbe', lw=0.55, alpha=0.6,
                      label='GeoTrinity linear' if k == 0 else None)
        mean_r = r_xy.mean(axis=0)
        ax_g.plot(mean_r[:, 0], mean_r[:, 1], color='black', lw=1.2, ls='--', label='Real 0° mean')
        pts = r_xy.reshape(-1, 2)
        xlo, xhi = np.percentile(pts[:, 0], [1, 99])
        ylo, yhi = np.percentile(pts[:, 1], [1, 99])
        ax_g.set_xlim(xlo - (xhi - xlo) * 0.14, xhi + (xhi - xlo) * 0.14)
        ax_g.set_ylim(ylo - (yhi - ylo) * 0.14, yhi + (yhi - ylo) * 0.14)
        ax_g.set_xlabel('Local MDS dim 1')
        ax_g.set_ylabel('Local MDS dim 2')
        ax_g.set_title('Passive 0° trial spread (latent LMDS)', fontsize=6.4, fontweight='normal', pad=4)
        ax_g.legend(
            loc='lower left', frameon=True, facecolor='white', framealpha=0.85, edgecolor='none',
            fontsize=4.5, handlelength=1.1, handletextpad=0.3, labelspacing=0.16, borderpad=0.18,
        )
        ax_g.text(-.20, 1.07, 'g', transform=ax_g.transAxes, fontsize=8, fontweight='bold')

        sub_h = gs_pas[0, 2].subgridspec(3, 2, width_ratios=[1.0, 0.045], wspace=0.06, hspace=0.20)
        hm_real = monkey_bvis['passive_hm_real']
        hm_gt = monkey_bvis['passive_hm_geotrinity_vp']
        hm_ddpm = monkey_bvis['passive_hm_ddpm_1d']
        vmin_m = float(np.percentile(hm_real, 2))
        vmax_m = float(np.percentile(hm_real, 98))
        im_h = None
        for si, (mat, name) in enumerate(((hm_real, 'Real'), (hm_gt, 'GeoTrinity'), (hm_ddpm, '1D-DDPM'))):
            ax_s = fig.add_subplot(sub_h[si, 0])
            im_h = ax_s.imshow(
                mat, aspect='auto', origin='lower', cmap='magma', vmin=vmin_m, vmax=vmax_m,
                extent=(-100, 500, 0, mat.shape[0]), interpolation='nearest',
            )
            ax_s.axvline(0, color='white', ls=':', lw=0.7, alpha=0.85)
            ax_s.set_yticks([0, 64])
            ax_s.set_ylabel(name, fontsize=4.9, labelpad=2)
            if si < 2:
                ax_s.set_xticks([])
            else:
                ax_s.set_xlabel('Time from movement onset (ms)')
            if si == 0:
                ax_s.set_title('65-neuron single-trial activity (Passive 0°)', fontsize=6.4, fontweight='normal', pad=4)
                ax_s.text(-.20, 1.24, 'h', transform=ax_s.transAxes, fontsize=8, fontweight='bold')
        cax_ph = fig.add_subplot(sub_h[:, 1])
        cb_ph = fig.colorbar(im_h, cax=cax_ph)
        cb_ph.set_label('Activity', fontsize=5.0, labelpad=2)
        cb_ph.ax.tick_params(labelsize=4.6, length=2, pad=1.5)

        # =====================================================================
        # BAND 4 (i-k): MONKEY EXTENDED 6-METHOD GENERATION METRICS (GeoTrinity last)
        # =====================================================================
        methods6 = ('pca_gaussian', 'seq_vae', 'ddpm_1d', 'template_noise', 'geotrinity_linear', 'geotrinity_vp')
        labels6 = {
            'geotrinity_vp': 'GeoTrinity VP',
            'geotrinity_linear': 'GeoTrinity linear',
            'pca_gaussian': 'PCA-Gaussian',
            'seq_vae': 'Seq-VAE',
            'ddpm_1d': '1D-DDPM',
            'template_noise': 'Template + noise',
        }
        colors6 = {
            'geotrinity_vp': '#c06c00',
            'geotrinity_linear': '#2b8cbe',
            'pca_gaussian': '#2ca25f',
            'seq_vae': '#3b82f6',
            'ddpm_1d': '#ae017e',
            'template_noise': '#7f7f7f',
        }

        def _bench_mean_sd(cond: str, method: str, field: str):
            seeds = sorted({int(r['seed']) for r in bench_rows if r['condition'] == cond and r['method'] == method})
            vals = [
                float(np.nanmean([r[field] for r in bench_rows if r['condition'] == cond and r['method'] == method and int(r['seed']) == s]))
                for s in seeds
            ]
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        def _time_mean_sd(cond: str, method: str):
            vals = [
                float(r['train_seconds']) + float(r['gen_seconds'])
                for r in timing_rows if r['condition'] == cond and r['method'] == method
            ]
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        x_base = np.arange(2, dtype=float)
        w6 = 0.132

        ax_i = fig.add_subplot(gs_ext[0, 0])
        for mi, m in enumerate(methods6):
            offset = (mi - 2.5) * w6
            means, sds = zip(*[_bench_mean_sd(cond, m, 'acf_rmse') for cond in ('active', 'passive')])
            ax_i.bar(
                x_base + offset, means, width=w6 * 0.88, yerr=sds,
                color=colors6[m], alpha=0.90, capsize=1.2,
                error_kw=dict(lw=0.6, capthick=0.6), label=labels6[m],
            )
        ax_i.set_xticks(x_base, ['Active', 'Passive'])
        ax_i.set_ylim(0, 0.162)
        ax_i.set_ylabel('Temporal ACF RMSE ↓')
        ax_i.set_title('Temporal autocorrelation error', fontsize=6.4, fontweight='normal', pad=4)
        ax_i.grid(axis='y', alpha=.15)
        ax_i.text(-.20, 1.08, 'i', transform=ax_i.transAxes, fontsize=8, fontweight='bold')

        ax_j = fig.add_subplot(gs_ext[0, 1])
        for mi, m in enumerate(methods6):
            offset = (mi - 2.5) * w6
            means, sds = zip(*[_bench_mean_sd(cond, m, 'decoder_accuracy') for cond in ('active', 'passive')])
            ax_j.bar(
                x_base + offset, [v * 100.0 for v in means], width=w6 * 0.88, yerr=[v * 100.0 for v in sds],
                color=colors6[m], alpha=0.90, capsize=1.2,
                error_kw=dict(lw=0.6, capthick=0.6),
            )
        ax_j.axhline(12.5, color='#334155', ls=':', lw=0.8, zorder=5)
        ax_j.text(
            0.5, 16.0, 'Chance (12.5%)', ha='center', va='bottom', fontsize=4.4, color='#334155',
            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.85), zorder=6,
        )
        ax_j.set_xticks(x_base, ['Active', 'Passive'])
        ax_j.set_ylim(0, 112)
        ax_j.set_ylabel('Direction decoder acc (%) ↑')
        ax_j.set_title('Closed-loop semantic decoding', fontsize=6.4, fontweight='normal', pad=4)
        ax_j.grid(axis='y', alpha=.15)
        ax_j.text(-.20, 1.08, 'j', transform=ax_j.transAxes, fontsize=8, fontweight='bold')

        ax_k = fig.add_subplot(gs_ext[0, 2])
        for mi, m in enumerate(methods6):
            offset = (mi - 2.5) * w6
            means, sds = zip(*[_time_mean_sd(cond, m) for cond in ('active', 'passive')])
            ax_k.bar(
                x_base + offset, means, width=w6 * 0.88, yerr=sds,
                color=colors6[m], alpha=0.90, capsize=1.2,
                error_kw=dict(lw=0.6, capthick=0.6),
            )
        ax_k.set_yscale('log')
        ax_k.set_xticks(x_base, ['Active', 'Passive'])
        ax_k.set_ylim(0.08, 90.0)
        ax_k.set_ylabel('Extra train + gen time (s, log) ↓')
        ax_k.set_title('Computational cost (GPU)', fontsize=6.4, fontweight='normal', pad=4)
        ax_k.grid(axis='y', alpha=.15)
        ax_k.text(-.20, 1.08, 'k', transform=ax_k.transAxes, fontsize=8, fontweight='bold')

        handles_6, labels_6 = ax_i.get_legend_handles_labels()
        fig.legend(
            handles_6, labels_6, loc='lower right', bbox_to_anchor=(0.944, 0.184),
            ncol=6, frameon=False, fontsize=4.6, handlelength=0.95, handletextpad=0.25, columnspacing=0.6,
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(output.with_suffix(f'.{ext}'), dpi=600)
    finally:
        plt.close(fig)
    print(f'Saved unified Fig. 4 Companion Supp (S7): {output.with_suffix(".pdf")}', flush=True)


FORMAL_FIGURES = ('S1', 'S2', 'S3', 'S4')
LEGACY_FIGURES = ('S5', 'S6', 'S7', 'S8', 'S9', 'seeds', '3d')
TABLE_FIGURES = {
    'S3': render_s3_consolidated,
    'S4': render_s8,
    'S5': render_s5,
    'S6': render_s6,
    'S7': render_s7,
    'S8': lambda results, output: render_s8(results, output, fig_tag='S8'),
}


def render_ready_figures(args, parser):
    """Render only supplementary jobs marked ready by the calculation report."""
    import matplotlib.pyplot as plt
    report_path = args.results / 'figures/calc/preparation_report.json'
    if not report_path.is_file():
        raise FileNotFoundError(f'Missing {report_path}; run python monkey_analysis/run_plot_calc.py first.')
    if args.reconstruction is not None or args.generation is not None:
        parser.error('Use --figure generation when overriding analysis directories.')
    preparation = json.loads(report_path.read_text())
    figures = preparation['figures']
    selected_seeds = args.seeds if args.seeds is not None else preparation.get('seeds', [])
    seed = args.seed if args.seed is not None else (
        123 if 123 in selected_seeds or not selected_seeds else selected_seeds[0])
    output = args.output or args.results / 'figures/supp'
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(calculation_report=str(report_path), rendered=[], skipped=[], failed=[])
    readiness = {
        'S1': figures.get(f'time/seed_{seed}', {}),
    }
    supp_map = supplementary_sources(args.results, selected_seeds)
    # Map consolidated Plan B formal figures S2 (held-out eval), S3 (quant+conf), S4 (recon+gen).
    s3_extra = [
        args.results / 'figures/calc/representation_metrics/position_errors.csv',
        args.results / 'figures/calc/representation_metrics/velocity.csv',
        figure_source(args.results / 'figures/calc', FULL_DECODING_CONFUSION),
    ]
    mapped_sources = {
        'S2': supp_map['S4'],
        'S3': [*supp_map['S6'], *s3_extra],
        'S4': supp_map['S8'],
    }
    for figure, files in mapped_sources.items():
        missing = [str(path) for path in files if not path.is_file()]
        readiness[figure] = dict(ready=not missing, missing=missing)
    if not selected_seeds:
        readiness['S2'] = dict(ready=False, missing=['No prepared seeds were selected.'])

    jobs = []
    for figure in FORMAL_FIGURES:
        job = copy(args)
        job.figure, job.seed, job.condition = figure, seed, args.condition or 'active'
        job.seeds = list(selected_seeds)
        job.output = output / f'monkey_supp_{figure}'
        status = readiness[figure]
        if status.get('ready'):
            jobs.append(job)
        else:
            summary['skipped'].append(dict(figure=figure, seed=job.seed,
                                           missing=status.get('missing', ['No readiness record.'])))
    for job in jobs:
        entry = dict(figure=job.figure, seed=job.seed, condition=job.condition,
                     seeds=job.seeds, output=str(job.output))
        before = set(plt.get_fignums())
        try:
            render_selected_figure(job, parser)
        except Exception as error:
            summary['failed'].append(dict(entry, error=f'{type(error).__name__}: {error}'))
        else:
            summary['rendered'].append(entry)
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
    summary['status'] = 'partial' if summary['skipped'] or summary['failed'] else 'complete'
    destination = output / 'batch_report.json'
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'Supplementary figures: rendered={len(summary["rendered"])}, '
          f'skipped={len(summary["skipped"])}, failed={len(summary["failed"])}; {destination}')


def render_selected_figure(args, parser):
    if args.figure == 'baseline-eval':
        if args.methods and not set(args.methods) <= {'cebra', 'marble', 'bcne'}:
            parser.error('--figure baseline-eval supports CEBRA, MARBLE and BCNE')
        if args.output is not None:
            parser.error('--figure baseline-eval saves directly into each original eval directory')
        return supp_embeddings.render_baseline_eval(args)
    if args.figure == 'eval-overlap':
        figure_style()
        return supp_embeddings.render_overlap(args)
    if args.figure == '3d' and args.seed != 123:
        parser.error('Saved 3D Monkey comparisons require --seed 123')
    if args.figure in ('S2', 'seeds') and (len(set(args.seeds)) != len(args.seeds)
                                           or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        parser.error('--seeds must contain distinct integers in [0, 2**32)')
    if args.output is None:
        if args.figure in (*FORMAL_FIGURES, *LEGACY_FIGURES):
            stem = f'monkey_supp_{args.figure}'
        elif args.figure == 'generation':
            stem = f'monkey_generation_{args.condition}_seed_{args.seed}'
        elif args.figure == 'eval-geometry':
            stem = 'individual_trials_eval_geometry'
        elif args.figure == 's6-dynamics-subspace':
            stem = 'monkey_supp_S6'
        elif args.figure == 's7-generation':
            stem = 'monkey_supp_S7'
        else:
            stem = f'monkey_{args.figure}'
        args.output = args.results / 'figures/supp' / stem
    figure_style()
    if args.figure == 'eval-geometry':
        return render_eval_geometry(args.results, args.output)
    if args.figure == 'active-passive-dynamics':
        return render_active_passive_dynamics(args.results, args.output)
    if args.figure == 'active-passive-pooled':
        return render_active_passive_pooled(args.results, args.output)
    if args.figure == 'active-passive-subspace':
        return render_active_passive_subspace(args.results, args.output)
    if args.figure == 'method-benchmark':
        return render_method_benchmark(args.results, args.output)
    if args.figure == 'interpolation-analysis':
        return render_interpolation_analysis(args.results, args.output)
    if args.figure == 'interpolation-visual':
        return render_interpolation_visual(args.results, args.output, seed=args.seed)
    if args.figure == 's6-dynamics-subspace':
        return render_s6_dynamics_subspace(args.output)
    if args.figure == 's7-generation':
        return render_s7_generation(args.output)
    if args.figure == 'S9':
        return render_s9(args.results, args.output)
    if args.figure == 'S2':
        return supp_embeddings.render_eval_seed_comparison(args)
    if args.figure == 'native-structure':
        return render_native_structure(args.results, args.output)
    if args.figure == 'generation':
        return supp_embeddings.render_generation(args)
    if args.figure in ('S1', '3d'):
        return supp_embeddings.render_embedding_comparison(args)
    if args.figure == 'seeds':
        return supp_embeddings.render_seed_comparison(args)
    if args.figure in TABLE_FIGURES:
        src_key = {'S3': 'S6', 'S4': 'S8'}.get(args.figure, args.figure)
        sources = list(supplementary_sources(args.results, args.seeds)[src_key])
        if args.figure == 'S3':
            sources.extend([
                args.results / 'figures/calc/representation_metrics/position_errors.csv',
                args.results / 'figures/calc/representation_metrics/velocity.csv',
                figure_source(args.results / 'figures/calc', FULL_DECODING_CONFUSION),
            ])
        missing = [str(path) for path in sources if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {args.figure} sources. Prepare them with monkey_analysis/run_plot_calc.py. "
                f"{', '.join(missing)}"
            )
        return TABLE_FIGURES[args.figure](args.results, args.output)
    if args.figure == 'overview':
        return render_overview(args)
    if args.figure in ('averaged-layouts', 'individual-layouts'):
        return render_layouts(args, parser)
    if args.figure == 'layout-stages':
        return render_layout_stages(args)
    if args.figure == 'layout-variants':
        return render_layout_variants(args)
    return render_resources(args)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=(*FORMAL_FIGURES, *LEGACY_FIGURES,
                                             'overview', 'averaged-layouts', 'individual-layouts',
                                             'layout-stages', 'layout-variants', 'resources', 'native-structure',
                                             'baseline-eval', 'eval-overlap', 'eval-geometry', 'generation',
                                             'active-passive-dynamics', 'active-passive-pooled',
                                             'active-passive-subspace', 'method-benchmark',
                                             'interpolation-analysis', 'interpolation-visual', 's6-dynamics-subspace', 's7-generation'),
                        help='Selected figure; omitted: render every ready supplementary figure.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Output stem for one figure, or output directory in batch mode.')
    parser.add_argument('--seed', type=int, help='Representative seed for S1 (default 123) and standalone diagnostics.')
    parser.add_argument('--methods', nargs='+', choices=('geotrinity', 'cebra', 'marble', 'bcne', 'tphate'),
                        help='Explicit method subset for legacy layout views, baseline-eval, or eval-overlap')
    parser.add_argument('--seeds', nargs='+', type=int, help='Comparison/batch seeds; batch defaults to all prepared seeds.')
    parser.add_argument('--variant-results', nargs='*', type=Path, default=[])
    parser.add_argument('--dpi', type=int, help='Raster export resolution for embedding views and legacy diagnostics.')
    parser.add_argument('--elevation', type=float, default=20, help='Common 3D elevation angle')
    parser.add_argument('--azimuth', type=float, default=-60, help='Common 3D azimuth angle')
    parser.add_argument('--condition', choices=('active', 'passive'),
                        help='Condition for the generation figure.')
    parser.add_argument('--reconstruction', type=Path, help='Saved reconstruction analysis directory.')
    parser.add_argument('--generation', type=Path, help='Saved interpolation analysis directory.')
    parser.add_argument('--direction', type=int, choices=range(8), default=0,
                        help='Direction for generation examples.')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dpi is not None and args.dpi < 300:
        parser.error('--dpi must be at least 300')
    if not np.isfinite([args.elevation, args.azimuth]).all():
        parser.error('3D view angles must be finite')
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32).')
    if args.seeds is not None and (len(set(args.seeds)) != len(args.seeds)
                                  or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        parser.error('--seeds must contain distinct integers in [0, 2**32).')
    if args.figure is None:
        render_ready_figures(args, parser)
        return
    args.seed = 123 if args.seed is None else args.seed
    args.seeds = [123, 456, 789] if args.seeds is None else args.seeds
    args.condition = args.condition or 'active'
    render_selected_figure(args, parser)


if __name__ == "__main__":
    main()
