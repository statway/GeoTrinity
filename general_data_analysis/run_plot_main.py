"""Render the General-Data (MNIST & USPS) publication main figure.

Compares:
  - 2D visualizations on MNIST and USPS (seed 123) across t-SNE, UMAP,
    Diffusion Maps, PHATE, DTNE, and GeoTrinity.
  - 2D quantitative metrics averaged across 3 seeds (123, 456, 789).
  - MNIST latent-space metrics and qualitative reconstruction/interpolation
    comparing Transformer AE, Wasserstein Wormhole, and GeoTrinity.

Usage:
    python general_data_analysis/run_plot_main.py [args...]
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
import json

if "--blender-render" not in sys.argv:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    import numpy as np

    from geotrinity.report.plotting import apply_publication_style, save_publication_figure
    from run_plot_calc import DEFAULT_SEEDS, OUTPUT_ROOT, VIS_2D_METHODS
else:
    DEFAULT_SEEDS = (123, 456, 789)
    OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "results/general_data"
    VIS_2D_METHODS = ()

VIS_ORDER = ("tsne", "umap", "diffusion_maps", "phate", "dtne", "geotrinity")
VIS_LABELS = {
    "tsne": "t-SNE",
    "umap": "UMAP",
    "diffusion_maps": "Diffusion Maps",
    "phate": "PHATE",
    "dtne": "DTNE",
    "geotrinity": "GeoTrinity",
}
VIS_SHORT_LABELS = {
    "tsne": "t-SNE",
    "umap": "UMAP",
    "diffusion_maps": "Diff.\nMaps",
    "phate": "PHATE",
    "dtne": "DTNE",
    "geotrinity": "Geo-\nTrinity",
}
VIS_COLORS = {
    "tsne": "#4477AA",
    "umap": "#66CCEE",
    "diffusion_maps": "#999933",
    "phate": "#228833",
    "dtne": "#AA3377",
    "geotrinity": "#BB7711",
}

LATENT_ORDER = ("transformer_ae", "wormhole", "geotrinity")
LATENT_LABELS = {
    "transformer_ae": "Transformer AE",
    "wormhole": "Wormhole",
    "geotrinity": "GeoTrinity",
}
LATENT_SHORT_LABELS = {
    "transformer_ae": "Transf.\nAE",
    "wormhole": "Worm-\nhole",
    "geotrinity": "Geo-\nTrinity",
}
LATENT_COLORS = {
    "transformer_ae": "#332288",
    "wormhole": "#CC6677",
    "geotrinity": "#BB7711",
}
LATENT_DIR_MAP = {
    "transformer_ae": "transformer_ae",
    "wormhole": "wormhole",
    "geotrinity": "full",
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _load_2d_coords(root: Path, dataset: str, method: str, seed: int) -> np.ndarray:
    if method == "geotrinity":
        baseline = root / dataset / "geotrinity" / str(seed) / "baseline.npy"
        if baseline.is_file():
            return np.asarray(np.load(baseline), dtype=np.float32)
        with np.load(root / dataset / "full" / str(seed) / "layouts.npz") as layouts:
            return np.asarray(layouts["diffusion"], dtype=np.float32)
    return np.asarray(np.load(root / dataset / method / str(seed) / "baseline.npy"), dtype=np.float32)


def _panel_letter(ax: plt.Axes, letter: str, *, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _scatter_2d_block(
    fig: plt.Figure,
    subspec,
    root: Path,
    seed: int,
    *,
    letter: str = "a",
) -> None:
    """Render merged MNIST + USPS 2D comparison block with a vertical Digit 0-9 legend on the far right."""
    outer = subspec.subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.02)
    grid = outer[0, 0].subgridspec(2, len(VIS_ORDER), hspace=0.06, wspace=0.05)

    rows_spec = [
        (0, "mnist", "MNIST", True, 20000),
        (1, "usps", "USPS", False, None),
    ]
    for row_idx, dataset, row_label, show_titles, max_points in rows_spec:
        with np.load(root / dataset / "shared" / str(seed) / "data.npz") as saved:
            labels = np.asarray(saved["train_labels"], dtype=np.int64)
        if max_points is not None and len(labels) > max_points:
            rng = np.random.default_rng(123)
            idx = np.sort(rng.choice(len(labels), size=max_points, replace=False))
        else:
            idx = np.arange(len(labels))
        sub_labels = labels[idx]
        pt_size = 1.0 if len(idx) > 15000 else 2.0

        for col, method in enumerate(VIS_ORDER):
            ax = fig.add_subplot(grid[row_idx, col])
            coords = _load_2d_coords(root, dataset, method, seed)[idx]
            lo = np.percentile(coords, 0.2, axis=0)
            hi = np.percentile(coords, 99.8, axis=0)
            span = np.maximum(hi - lo, 1e-6)
            pad = span * 0.06
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                c=sub_labels,
                cmap="tab10",
                vmin=0,
                vmax=9,
                s=pt_size,
                alpha=0.75,
                linewidths=0,
                rasterized=True,
            )
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.45)
                spine.set_color("#cccccc")
            if show_titles:
                ax.set_title(VIS_LABELS[method], fontsize=7, fontweight="normal", pad=3)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=7, fontweight="bold", labelpad=4)
                if row_idx == 0:
                    _panel_letter(ax, letter, x=-0.24, y=1.04)

    # Vertical Digit 0-9 legend on the far right
    leg_ax = fig.add_subplot(outer[0, 1])
    leg_ax.axis("off")
    cmap = plt.get_cmap("tab10")
    digit_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4.2,
            markerfacecolor=cmap(d / 9.0),
            markeredgecolor="none",
            label=str(d),
        )
        for d in range(10)
    ]
    leg_ax.legend(
        handles=digit_handles,
        title="Digit",
        title_fontsize=6.5,
        fontsize=6,
        ncol=1,
        frameon=False,
        loc="center left",
        handletextpad=0.25,
        labelspacing=0.45,
        borderaxespad=0.0,
    )


def _plot_2d_metric_panel(
    ax: plt.Axes,
    seed_rows: list[dict],
    metric: str,
    *,
    title: str,
    ylabel: str,
    letter: str,
    methods: tuple[str, ...] = VIS_ORDER,
    show_legend: bool = False,
    legend_loc: str = "lower left",
) -> None:
    datasets = ("mnist", "usps")
    markers = {"mnist": "o", "usps": "s"}
    offsets = {"mnist": -0.17, "usps": 0.17}

    all_vals: list[float] = []
    for mi, method in enumerate(methods):
        color = VIS_COLORS[method]
        for ds in datasets:
            vals = [
                float(r[metric])
                for r in seed_rows
                if r["dataset"] == ds and r["method"] == method and r.get(metric) not in (None, "")
            ]
            if not vals:
                continue
            all_vals.extend(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            pos = mi + offsets[ds]
            face = color if ds == "mnist" else "white"
            if sd > 0:
                ax.plot([pos, pos], [mean - sd, mean + sd], color=color, lw=1.0, zorder=2)
            ax.scatter(
                [pos] * len(vals),
                vals,
                edgecolors=color,
                facecolors=face,
                marker=markers[ds],
                s=8,
                alpha=0.55,
                linewidths=0.6,
                zorder=3,
            )
            ax.scatter(
                pos,
                mean,
                edgecolors=color,
                facecolors=face,
                marker=markers[ds],
                s=22,
                linewidths=0.9,
                zorder=4,
            )
    ax.set_xticks(range(len(methods)), [VIS_SHORT_LABELS[m] for m in methods], fontsize=5.5)
    ax.set_title(title, fontsize=6.8, pad=3)
    ax.set_ylabel(ylabel, fontsize=6.2)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    if all_vals:
        lo, hi = min(all_vals), max(all_vals)
        span = hi - lo
        pad = max(span * 0.14, 0.004 if hi > 0.95 and span < 0.05 else 0.025)
        y_lo = max(0.0, lo - pad) if lo >= 0 else lo - pad
        y_hi = min(1.005, hi + pad) if hi <= 1.0 and hi > 0.95 else (min(1.03, hi + pad) if hi <= 1.0 else hi + pad)
        ax.set_ylim(y_lo, y_hi)
    _panel_letter(ax, letter, x=-0.22, y=1.06)
    if show_legend:
        handles = [
            Line2D([], [], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#444444", markeredgecolor="#444444", label="MNIST"),
            Line2D([], [], marker="s", linestyle="none", markersize=4.2, markerfacecolor="white", markeredgecolor="#444444", label="USPS"),
        ]
        ax.legend(handles=handles, frameon=False, fontsize=5.5, loc=legend_loc, handletextpad=0.25, borderpad=0.15)


def _plot_latent_metric_panel(
    ax: plt.Axes,
    latent_rows: list[dict],
    metric: str,
    *,
    title: str,
    ylabel: str,
    letter: str,
    secondary_metric: str | None = None,
    secondary_labels: tuple[str, str] | None = None,
) -> None:
    metrics_to_plot = (metric, secondary_metric) if secondary_metric else (metric,)
    all_vals: list[float] = []
    for mi, method in enumerate(LATENT_ORDER):
        color = LATENT_COLORS[method]
        for ki, key in enumerate(metrics_to_plot):
            vals = [
                float(r[key])
                for r in latent_rows
                if r["method"] == method and r.get(key) not in (None, "")
            ]
            if not vals:
                continue
            all_vals.extend(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            pos = mi if len(metrics_to_plot) == 1 else mi + (-0.15 if ki == 0 else 0.15)
            marker = "o" if ki == 0 else "s"
            face = color if ki == 0 else "white"
            if sd > 0:
                ax.plot([pos, pos], [mean - sd, mean + sd], color=color, lw=1.0, zorder=2)
            ax.scatter(
                [pos] * len(vals),
                vals,
                edgecolors=color,
                facecolors=face,
                marker=marker,
                s=9,
                alpha=0.55,
                linewidths=0.6,
                zorder=3,
            )
            ax.scatter(
                pos,
                mean,
                edgecolors=color,
                facecolors=face,
                marker=marker,
                s=24,
                linewidths=0.9,
                zorder=4,
            )
    ax.set_xticks(range(len(LATENT_ORDER)), [LATENT_SHORT_LABELS[m] for m in LATENT_ORDER], fontsize=6)
    ax.set_title(title, fontsize=7, pad=3)
    ax.set_ylabel(ylabel, fontsize=6.5)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    if all_vals:
        lo, hi = min(all_vals), max(all_vals)
        pad = max((hi - lo) * 0.18, 0.02)
        ax.set_ylim(max(0.0, lo - pad) if lo >= 0 else lo - pad, min(1.03, hi + pad) if hi <= 1.0 else hi + pad)
    _panel_letter(ax, letter, x=-0.22, y=1.06)
    if secondary_metric and secondary_labels:
        handles = [
            Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor="#444444", markeredgecolor="#444444", label=secondary_labels[0]),
            Line2D([], [], marker="s", linestyle="none", markersize=4, markerfacecolor="white", markeredgecolor="#444444", label=secondary_labels[1]),
        ]
        ax.legend(handles=handles, frameon=False, fontsize=5.5, loc="lower right", handletextpad=0.25, borderpad=0.15)


def _draw_qualitative_row(
    fig: plt.Figure,
    subspec,
    root: Path,
    seed: int,
) -> None:
    with np.load(root / "mnist" / "shared" / str(seed) / "data.npz") as saved:
        raw_test = np.asarray(saved["raw_test"], dtype=np.float32)
        test_labels = np.asarray(saved["test_labels"], dtype=np.int64)
        endpoint_pairs = np.asarray(saved["pairs"], dtype=np.int64)

    gen: dict[str, dict[str, np.ndarray]] = {}
    for method in LATENT_ORDER:
        with np.load(root / "mnist" / LATENT_DIR_MAP[method] / str(seed) / "generated.npz") as saved:
            gen[method] = {
                "reconstruction": np.asarray(saved["reconstruction"], dtype=np.float32),
                "paths": np.asarray(saved["paths"], dtype=np.float32),
            }

    # Select 6 diverse test digits (0..5 first occurrences)
    recon_indices = [int(np.flatnonzero(test_labels == d)[0]) for d in range(6)]
    pair_half = len(endpoint_pairs) // 2
    same_pair_idx = 0
    diff_pair_idx = pair_half
    n_steps = gen[LATENT_ORDER[0]]["paths"].shape[1]

    outer = subspec.subgridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.26)

    # Panel j: Test reconstruction
    recon_rows = ["input", *LATENT_ORDER]
    recon_labels = {"input": "Input", **LATENT_LABELS}
    gs_j = outer[0, 0].subgridspec(len(recon_rows), len(recon_indices), wspace=0.04, hspace=0.06)
    for r, key in enumerate(recon_rows):
        imgs = raw_test if key == "input" else gen[key]["reconstruction"]
        for c, sample_idx in enumerate(recon_indices):
            ax = fig.add_subplot(gs_j[r, c])
            ax.imshow(np.clip(imgs[sample_idx], 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(recon_labels[key], fontsize=5.8, rotation=0, ha="right", va="center", labelpad=4)
            if r == 0 and c == 0:
                _panel_letter(ax, "j", x=-0.55, y=1.18)
                ax.set_title("MNIST test reconstruction (seed 123)", loc="left", fontsize=7, pad=4)

    # Panel k: Latent interpolation (same-class and different-class)
    gs_k = outer[0, 1].subgridspec(2, 1, hspace=0.22)
    pair_blocks = [
        (same_pair_idx, "MNIST latent interpolation: same digit"),
        (diff_pair_idx, "Different digits"),
    ]
    for b_idx, (pair_idx, block_title) in enumerate(pair_blocks):
        gs_block = gs_k[b_idx, 0].subgridspec(len(LATENT_ORDER), n_steps, wspace=0.03, hspace=0.04)
        for r, method in enumerate(LATENT_ORDER):
            for t in range(n_steps):
                ax = fig.add_subplot(gs_block[r, t])
                ax.imshow(np.clip(gen[method]["paths"][pair_idx, t], 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if t == 0:
                    ax.set_ylabel(LATENT_LABELS[method], fontsize=5.5, rotation=0, ha="right", va="center", labelpad=4)
                if r == 0 and t == 0:
                    if b_idx == 0:
                        _panel_letter(ax, "k", x=-0.55, y=1.22)
                    ax.set_title(block_title, loc="left", fontsize=6.8, pad=3)


def _write_notes(
    out_dir: Path,
    vis_summary: list[dict],
    diff_summary: list[dict],
    latent_summary: list[dict],
    seed: int,
    seeds: list[int],
) -> None:
    vis_map = {(r["dataset"], r["method"]): r for r in vis_summary}
    diff_map = {(r["dataset"], r["method"]): r for r in diff_summary}
    lat_map = {r["method"]: r for r in latent_summary}

    def fmt(row: dict, key: str) -> str:
        return f"{float(row[f'{key}_mean']):.4f} ± {float(row[f'{key}_std']):.4f}"

    def val(row: dict, key: str) -> str:
        return f"{float(row[f'{key}_mean']):.4f}"

    seed_str = ", ".join(map(str, seeds))

    lines = [
        "# General-Data Main Figure Notes & Manuscript Text / 通用数据主图说明与论文段落",
        "",
        "[PDF](general_data_main.pdf) · [PNG](general_data_main.png)",
        "",
        "---",
        "",
        "## English",
        "",
        "### Manuscript Figure Legend",
        "",
        (
            "**GeoTrinity preserves multi-scale diffusion geometry, 2D manifold continuity, and structured generative latent spaces on general image benchmarks.** "
            f"**a**, Two-dimensional embeddings (seed {seed}) of the official training splits of MNIST (top; 60,000 images, 28×28, 20,000 randomly subsampled points displayed) and USPS (bottom; 7,291 images, 16×16, all points displayed) produced by t-SNE (`openTSNE`), UMAP, Diffusion Maps, PHATE, DTNE, and GeoTrinity (diffusion LMDS layout). Points are colored by ground-truth digit class (0–9; shared legend on the far right). "
            f"**b–c**, High-dimensional diffusion-space geometry of the four diffusion-based methods (Diffusion Maps, PHATE, DTNE, and GeoTrinity) evaluated on MNIST (filled circles) and USPS (open squares) across three random seeds ({seed_str}; small markers denote individual seeds, large markers and error bars show mean ± SD): "
            "**b**, global geodesic preservation measured by Spearman rank correlation against input kNN-graph geodesic distances (`k = 30`, 100,000 sampled pairs); "
            "**c**, local neighborhood trustworthiness (`k = 15`, exact Venna–Kaski metric on a fixed 5,000-sample subset). "
            "**d–e**, Two-dimensional local manifold preservation across all six visualization methods on MNIST and USPS (3-seed mean ± SD): "
            "**d**, 2D continuity (`k = 15`), quantifying how faithfully true input neighbors remain close in 2D without manifold tearing; "
            "**e**, 2D trustworthiness (`k = 15`), quantifying avoidance of false neighbors in 2D. "
            f"**f–i**, Quantitative comparison of MNIST latent representations learned by a standard patch Transformer Autoencoder (Transformer AE), Wasserstein Wormhole, and GeoTrinity across three random seeds ({seed_str}): "
            "**f**, test-set latent geodesic Spearman correlation against input-graph geodesics (`k = 30`); "
            "**g**, test-to-train 30-NN label purity in latent space; "
            "**h**, classification accuracy of reconstructed test images under a fixed train-fitted raw-pixel classifier; "
            "**i**, off-manifold distance (in train-fitted PCA-200 space) along linear latent interpolations between same-digit test pairs. "
            f"**j**, Qualitative MNIST test reconstructions (seed {seed}; digits 0–5) comparing ground-truth inputs against Transformer AE, Wasserstein Wormhole, and GeoTrinity. "
            f"**k**, Decoded linear latent interpolation trajectories (seed {seed}, 10 steps) for representative same-digit (top) and different-digit (bottom) test pairs."
        ),
        "",
        "### Manuscript Results Paragraphs (Draft)",
        "",
        "#### Diffusion-Space Geometry and Two-Dimensional Manifold Visualization",
        "",
        (
            "To evaluate GeoTrinity beyond neural time-series recordings, we benchmarked it on two standard handwritten-digit datasets of contrasting scale and resolution: MNIST (60,000 training and 10,000 test images, 28×28) and USPS (7,291 training and 2,007 test images, 16×16). "
            "In 2D visualizations (**a**), purely local neighbor-embedding methods (t-SNE and UMAP) separate digit classes into compact, isolated islands, whereas classical Diffusion Maps collapses multiple classes onto sharp cusps and PHATE/DTNE leave broader inter-class overlap. "
            "GeoTrinity resolves well-separated digit clusters on both datasets while preserving smooth intra-class structure and continuous inter-class organization. "
            "Direct evaluation in each method's native high-dimensional diffusion space (**b–c**) shows that GeoTrinity combines strong global geodesic preservation "
            f"(Spearman $r = {fmt(diff_map[('mnist', 'geotrinity')], 'geodesic_spearman')}$ on MNIST and ${fmt(diff_map[('usps', 'geotrinity')], 'geodesic_spearman')}$ on USPS, substantially outperforming Diffusion Maps at ${val(diff_map[('mnist', 'diffusion_maps')], 'geodesic_spearman')}$/${val(diff_map[('usps', 'diffusion_maps')], 'geodesic_spearman')}$ and PHATE at ${val(diff_map[('mnist', 'phate')], 'geodesic_spearman')}$/${val(diff_map[('usps', 'phate')], 'geodesic_spearman')}$, and closely tracking DTNE at ${val(diff_map[('mnist', 'dtne')], 'geodesic_spearman')}$/${val(diff_map[('usps', 'dtne')], 'geodesic_spearman')}$) "
            "with the highest local diffusion-space trustworthiness across all four diffusion methods "
            f"(${fmt(diff_map[('mnist', 'geotrinity')], 'trustworthiness')}$ on MNIST and ${fmt(diff_map[('usps', 'geotrinity')], 'trustworthiness')}$ on USPS). "
            "When projected to 2D (**d–e**), GeoTrinity achieves superior local continuity "
            f"(${fmt(vis_map[('mnist', 'geotrinity')], 'continuity')}$ on MNIST and ${fmt(vis_map[('usps', 'geotrinity')], 'continuity')}$ on USPS), "
            f"surpassing both t-SNE (${val(vis_map[('mnist', 'tsne')], 'continuity')}$/${val(vis_map[('usps', 'tsne')], 'continuity')}$) and UMAP (${val(vis_map[('mnist', 'umap')], 'continuity')}$/${val(vis_map[('usps', 'umap')], 'continuity')}$) by avoiding excessive manifold tearing, "
            "while simultaneously attaining the highest 2D trustworthiness among all diffusion-based methods "
            f"(${fmt(vis_map[('mnist', 'geotrinity')], 'trustworthiness')}$ on MNIST and ${fmt(vis_map[('usps', 'geotrinity')], 'trustworthiness')}$ on USPS, compared with ${val(vis_map[('mnist', 'dtne')], 'trustworthiness')}$/${val(vis_map[('usps', 'dtne')], 'trustworthiness')}$ for DTNE and ${val(vis_map[('mnist', 'phate')], 'trustworthiness')}$/${val(vis_map[('usps', 'phate')], 'trustworthiness')}$ for PHATE)."
        ),
        "",
        "#### Structured Latent Space, Reconstruction, and Interpolation on MNIST",
        "",
        (
            "We next compared GeoTrinity's learned 128-dimensional latent space on MNIST against two generative representation baselines: an unconstrained patch Transformer Autoencoder (Transformer AE) and Wasserstein Wormhole (**f–k**). "
            f"In latent-space geodesic preservation (**f**), GeoTrinity achieves stable, high correlation with input-graph geodesics (Spearman $r = {fmt(lat_map['geotrinity'], 'geodesic_spearman')}$), markedly exceeding Wasserstein Wormhole (${fmt(lat_map['wormhole'], 'geodesic_spearman')}$) and avoiding the large cross-seed instability of the unconstrained Transformer AE (${fmt(lat_map['transformer_ae'], 'geodesic_spearman')}$). "
            f"Crucially, GeoTrinity yields the highest test-to-train 30-NN label purity in latent space (**g**; ${fmt(lat_map['geotrinity'], 'latent_30nn_purity')}$ versus ${fmt(lat_map['wormhole'], 'latent_30nn_purity')}$ for Wormhole and ${fmt(lat_map['transformer_ae'], 'latent_30nn_purity')}$ for Transformer AE), indicating tighter semantic neighborhood organization without supervised labels. "
            f"For generative fidelity, GeoTrinity achieves the highest classification accuracy on reconstructed test digits (**h**; ${fmt(lat_map['geotrinity'], 'recon_label_accuracy')}$ versus ${fmt(lat_map['transformer_ae'], 'recon_label_accuracy')}$ for Transformer AE and ${fmt(lat_map['wormhole'], 'recon_label_accuracy')}$ for Wormhole) and the lowest off-manifold deviation during linear latent interpolation (**i**; PCA-200 distance ${fmt(lat_map['geotrinity'], 'interp_same_off_manifold')}$ versus ${fmt(lat_map['transformer_ae'], 'interp_same_off_manifold')}$ for Transformer AE and ${fmt(lat_map['wormhole'], 'interp_same_off_manifold')}$ for Wormhole). "
            "Qualitative test reconstructions (**j**) and 10-step linear latent interpolations (**k**) confirm that GeoTrinity produces sharp, faithful digit reconstructions and smooth, on-manifold morphing trajectories across both same-class and cross-class digit pairs, whereas point-cloud rasterization from Wasserstein Wormhole exhibits visible stroke graininess."
        ),
        "",
        "### Quantitative Summary Tables (Mean ± SD)",
        "",
        "#### 2D Summary",
        "",
        "| Dataset | Method | Continuity k=15 (↑) | Trustworthiness k=15 (↑) | Class Purity k=10 (↑) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in vis_summary:
        lines.append(
            f"| {r['dataset'].upper()} | {VIS_LABELS.get(r['method'], r['method'])} | "
            f"{fmt(r, 'continuity')} | {fmt(r, 'trustworthiness')} | {fmt(r, 'class_purity_k10')} |"
        )
    lines += [
        "",
        "#### Diffusion-Space Summary",
        "",
        "| Dataset | Method | Geodesic Spearman (↑) | Trustworthiness k=15 (↑) | 10-NN Recall (↑) | 10-NN Purity (↑) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in diff_summary:
        lines.append(
            f"| {r['dataset'].upper()} | {VIS_LABELS.get(r['method'], r['method'])} | "
            f"{fmt(r, 'geodesic_spearman')} | {fmt(r, 'trustworthiness')} | "
            f"{fmt(r, 'knn_recall_k10')} | {fmt(r, 'class_purity_k10')} |"
        )
    lines += [
        "",
        "#### MNIST Latent Summary",
        "",
        "| Method | Geodesic Spearman (↑) | 30-NN Purity (↑) | Recon Label Acc (↑) | Off-Manifold Dist (↓) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in latent_summary:
        lines.append(
            f"| {LATENT_LABELS.get(r['method'], r['method'])} | "
            f"{fmt(r, 'geodesic_spearman')} | {fmt(r, 'latent_30nn_purity')} | "
            f"{fmt(r, 'recon_label_accuracy')} | {fmt(r, 'interp_same_off_manifold')} |"
        )
    lines += [
        "",
        "---",
        "",
        "## 中文",
        "",
        "### 论文图注（Figure Legend）",
        "",
        (
            "**GeoTrinity 在通用图像基准数据集上兼顾多尺度扩散几何保持、二维流形连续性与结构化生成隐空间。** "
            f"**a**，MNIST（上行，官方训练集 60,000 张 28×28 图像，随机抽样展示 20,000 点）与 USPS（下行，官方训练集 7,291 张 16×16 图像，展示全部样本）在随机种子 {seed} 下由 t-SNE（`openTSNE`）、UMAP、Diffusion Maps、PHATE、DTNE 与 GeoTrinity（扩散 LMDS 布局）生成的二维嵌入，按真实数字类别（0–9，最右侧为共享图例）着色。"
            f"**b–c**，4 种扩散类方法（Diffusion Maps、PHATE、DTNE、GeoTrinity）在原生高维扩散空间中的几何保持对比，涵盖 MNIST（实心圆）与 USPS（空心方框）三个随机种子（{seed_str}；小点为单种子结果，大点与误差棒为均值 ± 标准差）："
            "**b**，扩散空间距离与输入空间 kNN 图测地距离（`k = 30`，10 万对样本）的全局 Spearman 秩相关；"
            "**c**，扩散空间局部邻域 Trustworthiness（`k = 15`，在固定 5,000 样本子集上按精确 Venna–Kaski 公式计算）。"
            "**d–e**，全部 6 种可视化方法在二维空间中的局部流形双向保真度对比（3 种子均值 ± 标准差）："
            "**d**，二维 Continuity（`k = 15`），衡量原始近邻在降维后是否保持相邻而不被撕裂；"
            "**e**，二维 Trustworthiness（`k = 15`），衡量降维后是否避免引入虚假近邻。"
            f"**f–i**，MNIST 上常规 patch Transformer 自编码器（Transformer AE）、Wasserstein Wormhole 与 GeoTrinity 所学 128 维隐空间的定量对比（3 种子：{seed_str}）："
            "**f**，测试集隐空间欧氏距离与输入图测地距离（`k = 30`）的 Spearman 相关；"
            "**g**，测试集到训练集在隐空间中的 30-NN 类别邻域纯度；"
            "**h**，重构测试图像在固定训练集像素分类器下的分类准确率；"
            "**i**，同类测试样本对在隐空间线性插值解码轨迹上的离流形距离（训练集 PCA-200 空间）。"
            f"**j**，MNIST 测试集重构定性对比（seed {seed}，数字 0–5），自上而下依次为原始输入、Transformer AE、Wasserstein Wormhole 与 GeoTrinity。"
            f"**k**，代表性同类数字对（上）与跨类数字对（下）在隐空间中的 10 步线性插值解码轨迹（seed {seed}）。"
        ),
        "",
        "### 论文正文段落草稿（Results）",
        "",
        "#### 扩散空间几何与二维流形可视化",
        "",
        (
            "为验证 GeoTrinity 在非时序通用高维数据上的泛化能力，我们在规模与分辨率差异显著的两个经典手写数字基准数据集——MNIST（60,000 训练 / 10,000 测试，28×28）与 USPS（7,291 训练 / 2,007 测试，16×16）上进行了系统评估。"
            "在二维可视化中（**a**），纯局部邻域嵌入方法（t-SNE 与 UMAP）将不同数字分离为孤立紧凑的团块，而传统 Diffusion Maps 容易把多类样本坍缩至尖角处，PHATE 与 DTNE 则在类间边界存在较多重叠；相比之下，GeoTrinity 在两个数据集上均呈现出清晰分簇的同时，保持了平滑的类内变化与连续的类间过渡结构。"
            "在原生高维扩散空间的直接度量中（**b–c**），GeoTrinity 展现出优异的全局与局部协同保持能力：其全局测地距离 Spearman 相关在 MNIST 与 USPS 上分别达到 "
            f"${fmt(diff_map[('mnist', 'geotrinity')], 'geodesic_spearman')}$ 与 ${fmt(diff_map[('usps', 'geotrinity')], 'geodesic_spearman')}$，大幅领先于 Diffusion Maps（${val(diff_map[('mnist', 'diffusion_maps')], 'geodesic_spearman')}$ / ${val(diff_map[('usps', 'diffusion_maps')], 'geodesic_spearman')}$）与 PHATE（${val(diff_map[('mnist', 'phate')], 'geodesic_spearman')}$ / ${val(diff_map[('usps', 'phate')], 'geodesic_spearman')}$），并与 DTNE（${val(diff_map[('mnist', 'dtne')], 'geodesic_spearman')}$ / ${val(diff_map[('usps', 'dtne')], 'geodesic_spearman')}$）处于同一第一梯队；"
            f"同时，GeoTrinity 的扩散空间局部 Trustworthiness 在 4 种扩散算法中位居第一（MNIST：${fmt(diff_map[('mnist', 'geotrinity')], 'trustworthiness')}$；USPS：${fmt(diff_map[('usps', 'geotrinity')], 'trustworthiness')}$）。"
            f"投影至二维后（**d–e**），GeoTrinity 获得了领先的二维局部连续性 Continuity（MNIST：${fmt(vis_map[('mnist', 'geotrinity')], 'continuity')}$；USPS：${fmt(vis_map[('usps', 'geotrinity')], 'continuity')}$），在两个数据集上均超过 t-SNE（${val(vis_map[('mnist', 'tsne')], 'continuity')}$ / ${val(vis_map[('usps', 'tsne')], 'continuity')}$）与 UMAP（${val(vis_map[('mnist', 'umap')], 'continuity')}$ / ${val(vis_map[('usps', 'umap')], 'continuity')}$），说明其有效避免了过度撕裂连续流形；"
            f"与此同时，GeoTrinity 在所有扩散类方法中取得了最高的二维 Trustworthiness（MNIST：${fmt(vis_map[('mnist', 'geotrinity')], 'trustworthiness')}$；USPS：${fmt(vis_map[('usps', 'geotrinity')], 'trustworthiness')}$，显著高于 DTNE 的 ${val(vis_map[('mnist', 'dtne')], 'trustworthiness')}$ / ${val(vis_map[('usps', 'dtne')], 'trustworthiness')}$ 与 PHATE 的 ${val(vis_map[('mnist', 'phate')], 'trustworthiness')}$ / ${val(vis_map[('usps', 'phate')], 'trustworthiness')}$）。"
        ),
        "",
        "#### MNIST 隐空间几何、重构质量与流形插值",
        "",
        (
            "进一步，我们在 MNIST 上将 GeoTrinity 学得的 128 维隐空间与两种生成式表征基线——无几何约束的 patch Transformer 自编码器（Transformer AE）及基于最优传输的 Wasserstein Wormhole——进行了对比（**f–k**）。"
            f"在隐空间全局测地距离保持上（**f**），GeoTrinity 取得了高且极稳定的相关性（Spearman $r = {fmt(lat_map['geotrinity'], 'geodesic_spearman')}$），显著优于 Wasserstein Wormhole（${fmt(lat_map['wormhole'], 'geodesic_spearman')}$），并避免了无约束 Transformer AE 较大的跨种子波动（${fmt(lat_map['transformer_ae'], 'geodesic_spearman')}$）。"
            f"在无监督隐空间邻域结构上（**g**），GeoTrinity 的测试集 30-NN 类别纯度达到 ${fmt(lat_map['geotrinity'], 'latent_30nn_purity')}$，显著高于 Wasserstein Wormhole（${fmt(lat_map['wormhole'], 'latent_30nn_purity')}$）与 Transformer AE（${fmt(lat_map['transformer_ae'], 'latent_30nn_purity')}$），表明扩散先验约束在不依赖类别标签的情况下有效强化了语义邻域一致性。"
            f"在生成与插值质量方面，GeoTrinity 在重构测试图像分类准确率上排名第一（**h**，${fmt(lat_map['geotrinity'], 'recon_label_accuracy')}$，对比 Transformer AE 的 ${fmt(lat_map['transformer_ae'], 'recon_label_accuracy')}$ 与 Wormhole 的 ${fmt(lat_map['wormhole'], 'recon_label_accuracy')}$），且在同类测试对隐空间线性插值中取得了最低的离流形距离（**i**，PCA-200 距离 ${fmt(lat_map['geotrinity'], 'interp_same_off_manifold')}$，对比 Transformer AE 的 ${fmt(lat_map['transformer_ae'], 'interp_same_off_manifold')}$ 与 Wormhole 的 ${fmt(lat_map['wormhole'], 'interp_same_off_manifold')}$）。"
            "定性重构结果（**j**）与 10 步线性插值轨迹（**k**）直观印证了上述定量发现：GeoTrinity 能够还原清晰的笔画细节并在同类与跨类数字之间实现平滑、贴合流形的过渡，而 Wasserstein Wormhole 的点云光栅化输出仍存在明显的颗粒感与结构失真。"
        ),
        "",
    ]
    (out_dir / "general_data_main_notes.md").write_text("\n".join(lines), encoding="utf-8")


DIFFUSION_ORDER = ("diffusion_maps", "phate", "dtne", "geotrinity")



def _run_overview_cli(argv: list[str]) -> None:
    """Consolidated runner from plot_geotrinity_overview.py."""


    import argparse
    import math
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    # Exact canvas dimensions (pt) for side-by-side two-panel geotrinity_overview layout
    PANEL_B_W = 893.74
    PANEL_B_H = 474.0
    PANEL_A_W = 272.0
    PANEL_GAP = 10.0
    MARGIN_X = 10.0
    MARGIN_Y = 10.0
    W_PT = MARGIN_X + PANEL_A_W + PANEL_GAP + PANEL_B_W + MARGIN_X
    H_PT = MARGIN_Y + PANEL_B_H + MARGIN_Y
    A4_WIDTH_PT = 210.0 / 25.4 * 72.0  # 210 mm in typographic points (595.2756 pt)

    ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_OUTPUT = ROOT / "results/overview/geotrinity_overview"
    DEFAULT_ASSET_DIR = ROOT / "results/overview/geotrinity_overview_assets"
    ASSET_FILENAMES = (
        "input_general.png",
        "input_timeseries.png",
        "recon_curves.png",
        "vis_manifold.png",
        "diffusion_heatmap.png",
        "latent_points.png",
        "spatiotemporal_manifold.png",
        "cap_generalization.png",
        "cap_forecasting.png",
        "cap_generation.png",
    )

    # Shared 3D geometry & orthographic camera for the Spatiotemporal Manifold figure
    # Pronounced 3D convex dome (matching original vis_manifold) with 2.42-lap organic spiral.
    ST_CAM_LOC = (1.05, -2.65, 3.85)
    ST_TARGET = (0.0, -0.16, -0.28)
    ST_ORTHO_SCALE = 3.60
    ST_RES_X = 1200
    ST_RES_Y = 960
    ST_LAPS = 2.42
    ST_S_MAX = 0.965
    ST_S_I = (1.75 - 0.5 * math.pi) / (ST_LAPS * 2.0 * math.pi)
    ST_S_K = ST_S_I + 0.01038
    ST_S_J = ST_S_I + 1.0 / ST_LAPS


    def _st_sheet_z(u: float, v: float) -> float:
        return (
            -0.26 * (u ** 2)
            - 0.16 * (v ** 2)
            + 0.10 * u * v
            + 0.12 * math.cos(1.1 * v)
        )


    def _st_spiral_pt(s: float, z_offset: float = 0.034) -> tuple[float, float, float]:
        theta = 1.75 - ST_LAPS * 2.0 * math.pi * s
        r = (
            0.98
            - 0.50 * s
            + 0.05 * math.sin(2.0 * theta + 0.6)
            + 0.025 * math.cos(3.0 * theta - 0.4)
        )
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        return (x, y, _st_sheet_z(x, y) + z_offset)


    def _st_project_ortho(pt: tuple[float, float, float]) -> tuple[float, float]:
        """Project a 3D world point to normalized Blender ortho image coordinates (u, v) in [0, 1]^2."""
        fx = ST_TARGET[0] - ST_CAM_LOC[0]
        fy = ST_TARGET[1] - ST_CAM_LOC[1]
        fz = ST_TARGET[2] - ST_CAM_LOC[2]
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        fx, fy, fz = fx / fn, fy / fn, fz / fn

        # right = normalize(forward x world_up), world_up = (0, 0, 1)
        rx, ry, rz = fy, -fx, 0.0
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / rn, ry / rn, rz / rn

        # up = right x forward
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

        dx = pt[0] - ST_TARGET[0]
        dy = pt[1] - ST_TARGET[1]
        dz = pt[2] - ST_TARGET[2]

        span_x = ST_ORTHO_SCALE
        span_y = ST_ORTHO_SCALE * (ST_RES_Y / ST_RES_X)
        u = 0.5 + (dx * rx + dy * ry + dz * rz) / span_x
        v = 0.5 + (dx * ux + dy * uy + dz * uz) / span_y
        return (u, v)

    # Shared palette (sRGB 0..1)
    PALETTE = {
        "ink": (0.078, 0.125, 0.200),
        "slate": (0.278, 0.333, 0.412),
        "divider": (0.796, 0.835, 0.882),
        "legend_bg": (0.973, 0.980, 0.988),
        "tri_bg": (0.961, 0.973, 0.988),
        "input_bg": (0.965, 0.973, 0.984),
        "blue": (0.294, 0.494, 0.702),
        "blue_light": (0.714, 0.808, 0.910),
        "blue_bg": (0.961, 0.976, 0.996),
        "navy": (0.118, 0.275, 0.439),
        "orange": (0.831, 0.451, 0.110),
        "orange_text": (0.549, 0.255, 0.020),
        "orange_frame": (0.894, 0.745, 0.580),
        "orange_bg": (0.996, 0.961, 0.918),
        "teal": (0.180, 0.565, 0.502),
        "teal_dark": (0.078, 0.341, 0.302),
        "teal_frame": (0.659, 0.847, 0.808),
        "teal_bg": (0.953, 0.984, 0.973),
        "teal_card_bg": (0.918, 0.969, 0.953),
        "purple": (0.451, 0.388, 0.686),
        "purple_dark": (0.243, 0.192, 0.451),
        "purple_frame": (0.784, 0.745, 0.918),
        "purple_bg": (0.973, 0.965, 0.996),
        "crimson": (0.624, 0.071, 0.224),
        "white": (1.000, 1.000, 1.000),
    }


    # ---------------------------------------------------------------------------
    # Mode 1: Blender 5.3 Cycles 3D Asset Renderer
    # ---------------------------------------------------------------------------

    def _srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float, float]:
        """Convert sRGB (0..1) triplet to linear RGBA for Cycles."""
        return (rgb[0] ** 2.2, rgb[1] ** 2.2, rgb[2] ** 2.2, 1.0)


    def _run_blender_assets(asset_dir: Path, only: set[str] | None = None) -> None:
        """Render transparent RGBA thumbnail assets using Blender Cycles."""
        import bpy
        from mathutils import Vector

        def want(name: str) -> bool:
            return only is None or name in only

        asset_dir.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene

        # Configure Cycles CPU headless rendering
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 48
        try:
            scene.cycles.use_denoising = True
        except Exception:
            scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 6
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        scene.render.resolution_percentage = 100

        try:
            scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        # Neutral bright studio ambient world
        if scene.world is None:
            scene.world = bpy.data.worlds.new("StudioWorld")
        if scene.world.node_tree is None:
            scene.world.use_nodes = True
        bg_node = scene.world.node_tree.nodes.get("Background")
        if bg_node is not None:
            bg_node.inputs["Color"].default_value = (0.95, 0.97, 1.0, 1.0)
            bg_node.inputs["Strength"].default_value = 0.55

        def clear_scene() -> None:
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            for datablocks in (
                bpy.data.meshes,
                bpy.data.curves,
                bpy.data.lights,
                bpy.data.cameras,
                bpy.data.materials,
            ):
                for item in list(datablocks):
                    if item.users == 0:
                        datablocks.remove(item)

        def make_satin_material(
            name: str,
            srgb: tuple[float, float, float],
            *,
            roughness: float = 0.22,
            coat: float = 0.45,
            emission_strength: float = 0.06,
        ):
            mat = bpy.data.materials.new(name)
            if mat.node_tree is None:
                mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            lin = _srgb_to_linear(srgb)
            bsdf.inputs["Base Color"].default_value = lin
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = 0.04
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.55
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = coat
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.12
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = lin
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
            return mat

        def make_translucent_surface_material(
            name: str,
            srgb: tuple[float, float, float],
            *,
            alpha: float = 0.42,
            roughness: float = 0.26,
            coat: float = 0.55,
        ):
            mat = make_satin_material(
                name,
                srgb,
                roughness=roughness,
                coat=coat,
                emission_strength=0.06,
            )
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Alpha"].default_value = alpha
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.65
            return mat

        def add_manifold_surface(
            name: str,
            u_vals: list[float],
            v_vals: list[float],
            height_fn,
            mat,
        ) -> None:
            nu, nv = len(u_vals), len(v_vals)
            verts = [(u, v, height_fn(u, v)) for u in u_vals for v in v_vals]
            faces = [
                (i * nv + j, (i + 1) * nv + j, (i + 1) * nv + (j + 1), i * nv + (j + 1))
                for i in range(nu - 1)
                for j in range(nv - 1)
            ]
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(verts, [], faces)
            for poly in mesh.polygons:
                poly.use_smooth = True
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            scene.collection.objects.link(obj)
            obj.data.materials.append(mat)

        def add_cone_arrow(
            name: str,
            base_pt: tuple[float, float, float],
            tip_pt: tuple[float, float, float],
            radius: float,
            mat,
        ) -> None:
            v_base = Vector(base_pt)
            v_tip = Vector(tip_pt)
            vec = v_tip - v_base
            length = vec.length
            center = (v_base + v_tip) * 0.5
            bpy.ops.mesh.primitive_cone_add(
                vertices=28, radius1=radius, radius2=0.0, depth=length, location=center
            )
            obj = bpy.context.active_object
            obj.name = name
            obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def aim_at(obj, loc: tuple[float, float, float], target: tuple[float, float, float]) -> None:
            obj.location = Vector(loc)
            direction = Vector(target) - Vector(loc)
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        def setup_studio(
            cam_loc: tuple[float, float, float],
            target: tuple[float, float, float],
            ortho_scale: float,
            res_x: int,
            res_y: int,
        ) -> None:
            scene.render.resolution_x = res_x
            scene.render.resolution_y = res_y

            cam_data = bpy.data.cameras.new("OrthoCam")
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = ortho_scale
            cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
            scene.collection.objects.link(cam_obj)
            aim_at(cam_obj, cam_loc, target)
            scene.camera = cam_obj

            lights = [
                ("KeyLight", (-3.2, -3.8, 4.4), 140.0, 4.2, (1.0, 0.99, 0.97)),
                ("FillLight", (4.0, -3.0, 1.8), 65.0, 5.2, (0.90, 0.95, 1.0)),
                ("RimLight", (0.8, 4.2, 3.6), 95.0, 3.8, (1.0, 1.0, 1.0)),
            ]
            for lname, lloc, energy, size, lcol in lights:
                ldata = bpy.data.lights.new(lname, type="AREA")
                ldata.energy = energy
                ldata.size = size
                ldata.color = lcol
                lobj = bpy.data.objects.new(lname, ldata)
                scene.collection.objects.link(lobj)
                aim_at(lobj, lloc, target)

        def add_sphere(name: str, loc: tuple[float, float, float], radius: float, mat) -> None:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=32, ring_count=18, radius=radius, location=loc
            )
            obj = bpy.context.active_object
            obj.name = name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def add_tube(
            name: str,
            points: list[tuple[float, float, float]],
            bevel_depth: float,
            mat,
            *,
            bevel_res: int = 8,
            closed: bool = False,
        ) -> None:
            curve_data = bpy.data.curves.new(name, type="CURVE")
            curve_data.dimensions = "3D"
            curve_data.resolution_u = 16
            curve_data.bevel_depth = bevel_depth
            curve_data.bevel_resolution = bevel_res
            curve_data.use_fill_caps = not closed

            spline = curve_data.splines.new("POLY")
            spline.points.add(len(points) - 1)
            for idx, (x, y, z) in enumerate(points):
                spline.points[idx].co = (x, y, z, 1.0)
            spline.use_smooth = True
            spline.use_cyclic_u = closed

            obj = bpy.data.objects.new(name, curve_data)
            scene.collection.objects.link(obj)
            obj.data.materials.append(mat)

        def render_to(filename: str) -> None:
            if not want(filename):
                return
            scene.render.filepath = str(asset_dir / filename)
            bpy.ops.render.render(write_still=True)

        # ------------------------------------------------------------------
        # Asset 1: General Data 3D Point Cloud ("点")
        # ------------------------------------------------------------------
        clear_scene()
        setup_studio(cam_loc=(1.9, -4.8, 1.6), target=(0.0, 0.0, 0.0), ortho_scale=2.55, res_x=512, res_y=512)
        mat_blue = make_satin_material("Blue", PALETTE["blue"])
        mat_teal = make_satin_material("Teal", PALETTE["teal"])
        mat_navy = make_satin_material("Navy", PALETTE["navy"])

        clusters = [
            (
                mat_blue,
                0.130,
                [
                    (-0.78, 0.12, 0.56),
                    (-0.46, -0.24, 0.72),
                    (-0.56, 0.28, 0.26),
                    (-0.22, -0.10, 0.42),
                    (-0.84, -0.18, 0.14),
                    (-0.42, 0.36, -0.02),
                    (-0.14, 0.20, 0.68),
                ],
            ),
            (
                mat_teal,
                0.130,
                [
                    (0.32, 0.18, 0.58),
                    (0.66, -0.16, 0.46),
                    (0.46, 0.34, 0.18),
                    (0.84, 0.06, 0.10),
                    (0.24, -0.26, 0.16),
                    (0.62, -0.22, -0.14),
                ],
            ),
            (
                mat_navy,
                0.130,
                [
                    (-0.62, -0.18, -0.44),
                    (-0.26, 0.22, -0.34),
                    (-0.42, -0.32, -0.74),
                    (0.06, 0.08, -0.52),
                    (0.38, -0.20, -0.68),
                    (0.70, 0.16, -0.46),
                ],
            ),
        ]
        for c_idx, (mat, rad, coords) in enumerate(clusters):
            for p_idx, loc in enumerate(coords):
                add_sphere(f"Pt_{c_idx}_{p_idx}", loc, rad, mat)
        render_to("input_general.png")

        # ------------------------------------------------------------------
        # Shared 3-channel multivariate time-series waveforms
        # ------------------------------------------------------------------
        def timeseries_curve_point(channel_idx: int, t: float) -> tuple[float, float, float]:
            x = -1.08 + 2.16 * t
            if channel_idx == 0:
                return (
                    x,
                    -0.22 + 0.08 * math.cos(2.0 * math.pi * t),
                    0.66
                    + 0.14 * math.sin(2.0 * math.pi * (1.15 * t + 0.05))
                    + 0.04 * math.cos(2.0 * math.pi * 2.1 * t),
                )
            if channel_idx == 1:
                return (
                    x,
                    0.02 + 0.08 * math.sin(2.0 * math.pi * t),
                    0.00
                    + 0.14 * math.sin(2.0 * math.pi * (1.05 * t - 0.25))
                    + 0.04 * math.sin(2.0 * math.pi * 2.3 * t),
                )
            return (
                x,
                0.24 - 0.08 * math.cos(2.0 * math.pi * t),
                -0.66
                + 0.14 * math.cos(2.0 * math.pi * (1.10 * t + 0.35))
                - 0.04 * math.sin(2.0 * math.pi * 2.0 * t),
            )

        channel_srgbs = (PALETTE["blue"], PALETTE["teal"], PALETTE["orange"])
        dot_srgbs = ((0.15, 0.34, 0.56), PALETTE["teal_dark"], (0.66, 0.31, 0.04))
        ts_cam = dict(cam_loc=(0.65, -5.0, 0.95), target=(0.0, 0.0, 0.0), ortho_scale=2.65)
        n_ts = 84
        ts = [i / (n_ts - 1) for i in range(n_ts)]
        t_dots = [0.05 + 0.90 * k / 7.0 for k in range(8)]

        # ------------------------------------------------------------------
        # Asset 2: Multivariate Time-Series 3D Curves (Solid + Dots)
        # ------------------------------------------------------------------
        clear_scene()
        setup_studio(**ts_cam, res_x=560, res_y=525)
        for ch_idx, (srgb, dot_srgb) in enumerate(zip(channel_srgbs, dot_srgbs)):
            mat_ch = make_satin_material(f"TS_Ch_{ch_idx}", srgb, roughness=0.24, emission_strength=0.07)
            mat_dot = make_satin_material(
                f"TS_Dot_{ch_idx}", dot_srgb, roughness=0.20, coat=0.50, emission_strength=0.08
            )
            pts = [timeseries_curve_point(ch_idx, t) for t in ts]
            add_tube(f"TS_Curve_{ch_idx}", pts, bevel_depth=0.032, mat=mat_ch)
            for d_idx, td in enumerate(t_dots):
                px, py, pz = timeseries_curve_point(ch_idx, td)
                add_sphere(f"TS_Dot_{ch_idx}_{d_idx}", (px, py - 0.025, pz), 0.048, mat_dot)
        render_to("input_timeseries.png")

        # ------------------------------------------------------------------
        # Asset 3: One input channel and its reconstruction.
        # Orthographic front views use x and z as the two diagram coordinates.
        # Emissive surfaces preserve the probability scale independently of lighting.
        def flat_material(name, color):
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            tree = material.node_tree
            shader = tree.nodes.new("ShaderNodeEmission")
            shader.inputs["Color"].default_value = _srgb_to_linear(color)
            tree.links.new(shader.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
            return material

        clear_scene()
        setup_studio((0, -5, 0), (0, 0, 0), 5.0, 900, 360)
        observed = flat_material("Observed signal", (0.25, 0.28, 0.31))
        reconstructed = flat_material("Reconstructed signal", PALETTE["teal"])

        def trace_point(t, amplitude, depth):
            # Magnify the middle input channel along the value axis.
            value = timeseries_curve_point(1, t)[2]
            return (4.7 * (t - 0.5), depth, -0.22 + amplitude * value)

        add_tube("Input", [trace_point(t, 4.0, 0) for t in ts], 0.035, observed)
        # Schematic fit with the same timing and slightly attenuated extrema.
        for dash in range(14):
            points = [trace_point((dash + 0.70 * k / 6) / 14, 2.8, -0.09) for k in range(7)]
            add_tube(f"Fit dash {dash}", points, 0.045, reconstructed)

        add_tube("Input key", [(-1.58, 0, 0.64), (-0.81, 0, 0.64)], 0.035, observed)
        for x in (0.39, 0.81):
            add_tube("Fit key", [(x, 0, 0.64), (x + 0.28, 0, 0.64)], 0.045, reconstructed)
        render_to("recon_curves.png")

        # ------------------------------------------------------------------
        # Asset 4: Curved 3D Domed Manifold + Continuous Multi-Lap Trajectory
        # ------------------------------------------------------------------
        clear_scene()
        setup_studio(
            cam_loc=(0.0, -0.40, 4.60),
            target=(0.0, 0.0, -0.04),
            ortho_scale=2.95,
            res_x=600,
            res_y=562,
        )

        def sheet_z(u: float, v: float) -> float:
            return (
                -0.05 * (u ** 2)
                - 0.04 * (v ** 2)
                + 0.03 * math.cos(1.0 * v)
            )

        u_min, u_max = -1.20, 1.20
        v_min, v_max = -1.15, 1.15
        n_grid = 48
        u_grid = [u_min + (u_max - u_min) * i / (n_grid - 1) for i in range(n_grid)]
        v_grid = [v_min + (v_max - v_min) * j / (n_grid - 1) for j in range(n_grid)]

        mat_dome = make_translucent_surface_material(
            "DomeManifold", (0.80, 0.79, 0.90), alpha=0.74, roughness=0.34, coat=0.32
        )
        add_manifold_surface("Manifold_Dome", u_grid, v_grid, sheet_z, mat_dome)

        mat_iso = make_translucent_surface_material(
            "DomeIso", (0.66, 0.64, 0.82), alpha=0.38, roughness=0.35, coat=0.15
        )
        mat_border = make_translucent_surface_material(
            "DomeBorder", (0.60, 0.58, 0.78), alpha=0.65, roughness=0.28, coat=0.25
        )

        n_iso = 48
        u_line = [u_min + (u_max - u_min) * k / (n_iso - 1) for k in range(n_iso)]
        v_line = [v_min + (v_max - v_min) * k / (n_iso - 1) for k in range(n_iso)]
        for idx, u_val in enumerate((-0.60, 0.0, 0.60)):
            add_tube(
                f"Dome_IsoU_{idx}",
                [(u_val, v, sheet_z(u_val, v) + 0.004) for v in v_line],
                bevel_depth=0.0045,
                mat=mat_iso,
                bevel_res=4,
            )
        for idx, v_val in enumerate((-0.575, 0.0, 0.575)):
            add_tube(
                f"Dome_IsoV_{idx}",
                [(u, v_val, sheet_z(u, v_val) + 0.004) for u in u_line],
                bevel_depth=0.0045,
                mat=mat_iso,
                bevel_res=4,
            )
        for idx, u_val in enumerate((u_min, u_max)):
            add_tube(
                f"Dome_BorderU_{idx}",
                [(u_val, v, sheet_z(u_val, v) + 0.006) for v in v_line],
                bevel_depth=0.0085,
                mat=mat_border,
                bevel_res=6,
            )
        for idx, v_val in enumerate((v_min, v_max)):
            add_tube(
                f"Dome_BorderV_{idx}",
                [(u, v_val, sheet_z(u, v_val) + 0.006) for u in u_line],
                bevel_depth=0.0085,
                mat=mat_border,
                bevel_res=6,
            )

        def traj_xy(s: float) -> tuple[float, float]:
            theta = 1.75 - 2.42 * 2.0 * math.pi * s
            r = (
                0.94
                - 0.36 * s
                + 0.05 * math.sin(2.0 * theta + 0.6)
                + 0.025 * math.cos(3.0 * theta - 0.4)
            )
            return (r * math.cos(theta), r * math.sin(theta))

        def traj_pt(s: float, z_offset: float = 0.034) -> tuple[float, float, float]:
            x, y = traj_xy(s)
            return (x, y, sheet_z(x, y) + z_offset)

        grad_stops = (
            (0.00, PALETTE["teal"]),
            (0.35, PALETTE["blue"]),
            (0.70, PALETTE["purple"]),
            (1.00, PALETTE["orange"]),
        )

        def lerp_palette(s: float) -> tuple[float, float, float]:
            s_clamped = max(0.0, min(1.0, s))
            for idx in range(len(grad_stops) - 1):
                s0, c0 = grad_stops[idx]
                s1, c1 = grad_stops[idx + 1]
                if s_clamped <= s1:
                    w = (s_clamped - s0) / (s1 - s0)
                    return (
                        c0[0] + (c1[0] - c0[0]) * w,
                        c0[1] + (c1[1] - c0[1]) * w,
                        c0[2] + (c1[2] - c0[2]) * w,
                    )
            return grad_stops[-1][1]

        # Sample discrete 3D embedded points evenly by arc length along the spiral manifold
        n_dense = 600
        dense_s = [0.965 * k / (n_dense - 1) for k in range(n_dense)]
        dense_pts = [traj_pt(sv, 0.044) for sv in dense_s]
        cum_len = [0.0]
        for k in range(1, n_dense):
            a, b = dense_pts[k - 1], dense_pts[k]
            cum_len.append(cum_len[-1] + math.dist(a, b))
        total_len = cum_len[-1]
        n_dots = 56
        for p_idx in range(n_dots):
            target_len = total_len * p_idx / (n_dots - 1)
            j = 0
            while j < n_dense - 1 and cum_len[j] < target_len:
                j += 1
            s_p = dense_s[j]
            mat_pt = make_satin_material(
                f"RingPt_{p_idx}",
                lerp_palette(s_p),
                roughness=0.20,
                coat=0.50,
                emission_strength=0.09,
            )
            add_sphere(f"Ring_Dot_{p_idx}", dense_pts[j], 0.046, mat_pt)

        render_to("vis_manifold.png")

        clear_scene()
        setup_studio((0, -8, 0), (0, 0, 0), 7, 1120, 288)
        probabilities = [
            [0.48, 0.32, 0.12, 0.04, 0.03, 0.01],
            [0.30, 0.42, 0.18, 0.06, 0.03, 0.01],
            [0.02, 0.03, 0.06, 0.13, 0.32, 0.44],
        ]
        for row, distribution in enumerate(probabilities):
            z = (1 - row) * 0.58
            for col, probability in enumerate(distribution):
                weight = probability / 0.5
                rgb = tuple(a + weight * (b - a) for a, b in zip(PALETTE["blue_bg"], PALETTE["navy"]))
                bpy.ops.mesh.primitive_plane_add(size=1, location=(-2.35 + col, 0, z),
                                                 rotation=(math.pi / 2, 0, 0))
                tile = bpy.context.object
                tile.scale = (0.96, 0.54, 1)
                tile.data.materials.append(flat_material(f"Probability {row} {col}", rgb))
        render_to("diffusion_heatmap.png")

        clear_scene()
        setup_studio((0, -8, 0), (0, 0, 0), 7, 1120, 352)
        teal = flat_material("Named samples", PALETTE["teal_dark"])
        gray = flat_material("Other samples", PALETTE["divider"])
        crimson = flat_material("Euclidean distance", PALETTE["crimson"])
        first, second, third = (-2, 0, -0.12), (-1.55, 0, -0.66), (2.05, 0, 0.38)
        for i, (x, z) in enumerate([(-2.85, 0.61), (-1.45, 0.74), (-0.65, -0.39),
                                    (0.2, -0.8), (1.36, -0.42), (2.8, -0.18)]):
            add_sphere(f"Background sample {i}", (x, 0, z), 0.085, gray)
        add_tube("Euclidean distance", [first, third], 0.028, crimson)
        for i, point in enumerate((first, second, third)):
            add_sphere(f"Sample {i + 1}", point, 0.13, teal)
        render_to("latent_points.png")

        # ------------------------------------------------------------------
        # Asset 7: Spatiotemporal Manifold (3D Curved Sheet + Spiral + i, j, k)
        # ------------------------------------------------------------------
        if want("spatiotemporal_manifold.png"):
            clear_scene()
            setup_studio(
                cam_loc=ST_CAM_LOC,
                target=ST_TARGET,
                ortho_scale=ST_ORTHO_SCALE,
                res_x=ST_RES_X,
                res_y=ST_RES_Y,
            )

            st_u_min, st_u_max = -1.20, 1.20
            st_v_min, st_v_max = -1.15, 1.15
            st_grid = 52
            st_u = [st_u_min + (st_u_max - st_u_min) * k / (st_grid - 1) for k in range(st_grid)]
            st_v = [st_v_min + (st_v_max - st_v_min) * k / (st_grid - 1) for k in range(st_grid)]

            mat_st_dome = make_translucent_surface_material(
                "ST_Dome", (0.80, 0.79, 0.90), alpha=0.72, roughness=0.34, coat=0.32
            )
            add_manifold_surface("ST_Manifold_Dome", st_u, st_v, _st_sheet_z, mat_st_dome)

            mat_st_iso = make_translucent_surface_material(
                "ST_Iso", (0.66, 0.64, 0.82), alpha=0.38, roughness=0.35, coat=0.15
            )
            mat_st_border = make_translucent_surface_material(
                "ST_Border", (0.60, 0.58, 0.78), alpha=0.65, roughness=0.28, coat=0.25
            )
            for idx, u_val in enumerate((-0.60, 0.0, 0.60)):
                add_tube(
                    f"ST_IsoU_{idx}",
                    [(u_val, v, _st_sheet_z(u_val, v) + 0.004) for v in st_v],
                    bevel_depth=0.0045,
                    mat=mat_st_iso,
                    bevel_res=4,
                )
            for idx, v_val in enumerate((-0.575, 0.0, 0.575)):
                add_tube(
                    f"ST_IsoV_{idx}",
                    [(u, v_val, _st_sheet_z(u, v_val) + 0.004) for u in st_u],
                    bevel_depth=0.0045,
                    mat=mat_st_iso,
                    bevel_res=4,
                )
            for idx, u_val in enumerate((st_u_min, st_u_max)):
                add_tube(
                    f"ST_BorderU_{idx}",
                    [(u_val, v, _st_sheet_z(u_val, v) + 0.006) for v in st_v],
                    bevel_depth=0.0085,
                    mat=mat_st_border,
                    bevel_res=6,
                )
            for idx, v_val in enumerate((st_v_min, st_v_max)):
                add_tube(
                    f"ST_BorderV_{idx}",
                    [(u, v_val, _st_sheet_z(u, v_val) + 0.006) for u in st_u],
                    bevel_depth=0.0085,
                    mat=mat_st_border,
                    bevel_res=6,
                )

            n_st_segs = 54
            for seg_idx in range(n_st_segs):
                s_a = ST_S_MAX * seg_idx / n_st_segs
                s_b = ST_S_MAX * (seg_idx + 1) / n_st_segs
                s_mid = 0.5 * (s_a + s_b)
                mat_seg = make_satin_material(
                    f"ST_Seg_{seg_idx}",
                    lerp_palette(s_mid),
                    roughness=0.22,
                    coat=0.45,
                    emission_strength=0.08,
                )
                seg_pts = [
                    _st_spiral_pt(s_a + (s_b - s_a) * k / 7.0, 0.034)
                    for k in range(8)
                ]
                add_tube(f"ST_Curve_{seg_idx}", seg_pts, bevel_depth=0.025, mat=mat_seg, bevel_res=8)

            # 3D cone arrowhead at spiral end
            p_end = Vector(_st_spiral_pt(ST_S_MAX, 0.034))
            p_pre = Vector(_st_spiral_pt(ST_S_MAX - 0.015, 0.034))
            tip_pt = p_end + (p_end - p_pre).normalized() * 0.145
            mat_tip = make_satin_material(
                "ST_Tip", lerp_palette(1.0), roughness=0.20, coat=0.50, emission_strength=0.09
            )
            add_cone_arrow("ST_Arrow", tuple(p_end), tuple(tip_pt), radius=0.056, mat=mat_tip)

            # Key state nodes i, k, j on the manifold trajectory
            mat_node = make_satin_material(
                "ST_Node", PALETTE["ink"], roughness=0.18, coat=0.55, emission_strength=0.04
            )
            for name, s_val in (("Node_i", ST_S_I), ("Node_k", ST_S_K), ("Node_j", ST_S_J)):
                add_sphere(name, _st_spiral_pt(s_val, z_offset=0.042), 0.036, mat_node)

            render_to("spatiotemporal_manifold.png")

        # ------------------------------------------------------------------
        # Assets 8-10: Panel (c) Transformer Capabilities 3D Manifold Icons
        # ------------------------------------------------------------------
        cap_cam = dict(
            cam_loc=(1.05, -3.05, 3.00),
            target=(0.0, -0.06, -0.06),
            ortho_scale=3.20,
            res_x=720,
            res_y=520,
        )

        def _cap_z(u: float, v: float) -> float:
            return -0.21 * (u ** 2) - 0.14 * (v ** 2) + 0.08 * u * v + 0.10 * math.cos(1.1 * v)

        def _cap_pt(u: float, v: float, dz: float = 0.048) -> tuple[float, float, float]:
            return (u, v, _cap_z(u, v) + dz)

        def _add_cap_manifold() -> None:
            u_min, u_max = -1.14, 1.14
            v_min, v_max = -1.06, 1.06
            n_g = 40
            us = [u_min + (u_max - u_min) * k / (n_g - 1) for k in range(n_g)]
            vs = [v_min + (v_max - v_min) * k / (n_g - 1) for k in range(n_g)]
            mat_d = make_translucent_surface_material(
                "CapDome", (0.80, 0.79, 0.90), alpha=0.74, roughness=0.34, coat=0.32
            )
            add_manifold_surface("Cap_Dome", us, vs, _cap_z, mat_d)
            mat_i = make_translucent_surface_material(
                "CapIso", (0.66, 0.64, 0.82), alpha=0.38, roughness=0.35, coat=0.15
            )
            mat_b = make_translucent_surface_material(
                "CapBorder", (0.60, 0.58, 0.78), alpha=0.68, roughness=0.28, coat=0.25
            )
            for idx, uv in enumerate((-0.57, 0.0, 0.57)):
                add_tube(f"CapIsoU_{idx}", [(uv, v, _cap_z(uv, v) + 0.004) for v in vs], 0.005, mat_i, bevel_res=4)
            for idx, vv in enumerate((-0.53, 0.0, 0.53)):
                add_tube(f"CapIsoV_{idx}", [(u, vv, _cap_z(u, vv) + 0.004) for u in us], 0.005, mat_i, bevel_res=4)
            for idx, uv in enumerate((u_min, u_max)):
                add_tube(f"CapBordU_{idx}", [(uv, v, _cap_z(uv, v) + 0.006) for v in vs], 0.010, mat_b, bevel_res=6)
            for idx, vv in enumerate((v_min, v_max)):
                add_tube(f"CapBordV_{idx}", [(u, vv, _cap_z(u, vv) + 0.006) for u in us], 0.010, mat_b, bevel_res=6)

        if want("cap_generalization.png"):
            clear_scene()
            setup_studio(**cap_cam)
            _add_cap_manifold()
            m_blue = make_satin_material("CapGenB", PALETTE["blue"], emission_strength=0.08)
            m_teal = make_satin_material("CapGenT", PALETTE["teal"], emission_strength=0.08)
            m_navy = make_satin_material("CapGenN", PALETTE["navy"], emission_strength=0.07)
            m_org = make_satin_material("CapGenO", PALETTE["orange"], roughness=0.16, coat=0.60, emission_strength=0.15)
            m_ring = make_translucent_surface_material("CapGenR", PALETTE["orange"], alpha=0.75, roughness=0.22, coat=0.45)

            for ci, (mat, uvs) in enumerate((
                (m_blue, [(-0.74, 0.50), (-0.44, 0.60), (-0.60, 0.14), (-0.28, 0.36)]),
                (m_teal, [(-0.24, -0.18), (0.22, 0.16), (0.24, -0.22), (0.58, 0.22), (0.68, -0.18)]),
                (m_navy, [(-0.54, -0.56), (-0.10, -0.56), (0.36, -0.60), (0.70, -0.46)]),
            )):
                for pi, (u, v) in enumerate(uvs):
                    add_sphere(f"CapGenPt_{ci}_{pi}", _cap_pt(u, v, 0.052), 0.062, mat)

            u0, v0 = -0.04, -0.02
            ring_pts = [_cap_pt(u0 + 0.36 * math.cos(2 * math.pi * k / 40), v0 + 0.36 * math.sin(2 * math.pi * k / 40), 0.028) for k in range(40)]
            add_tube("CapGenRing", ring_pts, 0.016, m_ring, bevel_res=6, closed=True)

            p_top = (u0, v0, _cap_z(u0, v0) + 0.78)
            p_land = _cap_pt(u0, v0, 0.062)
            add_sphere("CapGenTop", p_top, 0.090, m_org)
            for dk in range(4):
                z_a = p_top[2] - 0.11 - dk * 0.125
                z_b = z_a - 0.072
                add_tube(f"CapGenDash_{dk}", [(u0, v0, z_a), (u0, v0, z_b)], 0.018, m_org, bevel_res=6)
            add_cone_arrow("CapGenArr", (u0, v0, p_land[2] + 0.25), (u0, v0, p_land[2] + 0.095), 0.060, m_org)
            add_sphere("CapGenLand", p_land, 0.086, m_org)
            render_to("cap_generalization.png")

        if want("cap_forecasting.png"):
            clear_scene()
            setup_studio(**cap_cam)
            _add_cap_manifold()
            m_bg = make_translucent_surface_material("CapFcBg", PALETTE["blue"], alpha=0.38, roughness=0.30)
            m_hist = make_satin_material("CapFcH", PALETTE["teal"], roughness=0.18, coat=0.52, emission_strength=0.10)
            m_z0 = make_satin_material("CapFcZ0", PALETTE["navy"], roughness=0.15, coat=0.60, emission_strength=0.08)
            m_pred = make_satin_material("CapFcP", PALETTE["orange"], roughness=0.15, coat=0.58, emission_strength=0.15)

            def _fc_uv(s: float) -> tuple[float, float]:
                return (-0.94 + 1.84 * s, -0.28 + 0.62 * math.sin(1.12 * math.pi * s - 0.30) + 0.12 * s)

            for fi, dv in enumerate((-0.34, 0.34)):
                pts = [_cap_pt(_fc_uv(k / 36)[0], max(-0.96, min(0.96, _fc_uv(k / 36)[1] + dv)), 0.028) for k in range(37)]
                add_tube(f"CapFcBg_{fi}", pts, 0.013, m_bg, bevel_res=6)

            s_split = 0.46
            hist_pts = [_cap_pt(*_fc_uv(s_split * k / 28), 0.048) for k in range(29)]
            add_tube("CapFcHist", hist_pts, 0.038, m_hist, bevel_res=8)
            add_sphere("CapFcCurr", _cap_pt(*_fc_uv(s_split), 0.062), 0.086, m_z0)

            for di in range(6):
                sa = s_split + 0.025 + (0.94 - s_split - 0.025) * (di / 6.0)
                sb = s_split + 0.025 + (0.94 - s_split - 0.025) * ((di + 0.62) / 6.0)
                seg = [_cap_pt(*_fc_uv(sa + (sb - sa) * k / 6.0), 0.048) for k in range(7)]
                add_tube(f"CapFcDash_{di}", seg, 0.036, m_pred, bevel_res=8)

            p_end = Vector(_cap_pt(*_fc_uv(0.94), 0.050))
            p_pre = Vector(_cap_pt(*_fc_uv(0.90), 0.050))
            add_cone_arrow("CapFcArr", tuple(p_end), tuple(p_end + (p_end - p_pre).normalized() * 0.19), 0.072, m_pred)
            render_to("cap_forecasting.png")

        if want("cap_generation.png"):
            clear_scene()
            setup_studio(**cap_cam)
            _add_cap_manifold()
            m_p1 = make_satin_material("CapSyn1", PALETTE["blue"], roughness=0.18, coat=0.50, emission_strength=0.10)
            m_p2 = make_satin_material("CapSyn2", PALETTE["teal"], roughness=0.18, coat=0.50, emission_strength=0.10)
            m_syn = make_satin_material("CapSynM", PALETTE["orange"], roughness=0.15, coat=0.58, emission_strength=0.15)
            m_rung = make_translucent_surface_material("CapSynR", PALETTE["orange"], alpha=0.52, roughness=0.28)

            def _p1_uv(s: float) -> tuple[float, float]:
                return (-0.86 + 1.68 * s, 0.48 + 0.22 * math.sin(1.15 * math.pi * s + 0.20))

            def _p2_uv(s: float) -> tuple[float, float]:
                return (-0.80 + 1.62 * s, -0.56 + 0.20 * math.sin(1.08 * math.pi * s - 0.35))

            def _mid_uv(s: float) -> tuple[float, float]:
                u1, v1 = _p1_uv(s)
                u2, v2 = _p2_uv(s)
                return (0.5 * (u1 + u2), 0.5 * (v1 + v2))

            for name, fn, mat, rad, arad in (
                ("CapP1", _p1_uv, m_p1, 0.034, 0.058),
                ("CapP2", _p2_uv, m_p2, 0.034, 0.058),
            ):
                pts = [_cap_pt(*fn(k / 34), 0.048) for k in range(35)]
                add_tube(name, pts, rad, mat, bevel_res=8)
                pe, pp = Vector(pts[-1]), Vector(pts[-3])
                add_cone_arrow(f"{name}Arr", tuple(pe), tuple(pe + (pe - pp).normalized() * 0.16), arad, mat)

            # Dashed orange synthesized trajectory (consistent with Forecasting & Generalization)
            n_syn_dashes = 8
            for di in range(n_syn_dashes):
                sa = 0.02 + 0.94 * (di / n_syn_dashes)
                sb = 0.02 + 0.94 * ((di + 0.62) / n_syn_dashes)
                seg = [_cap_pt(*_mid_uv(sa + (sb - sa) * k / 6.0), 0.050) for k in range(7)]
                add_tube(f"CapSynDash_{di}", seg, 0.036, m_syn, bevel_res=8)
            pe = Vector(_cap_pt(*_mid_uv(0.96), 0.050))
            pp = Vector(_cap_pt(*_mid_uv(0.92), 0.050))
            add_cone_arrow("CapSynArr", tuple(pe), tuple(pe + (pe - pp).normalized() * 0.17), 0.068, m_syn)

            for ti, st in enumerate((0.20, 0.50, 0.78)):
                u1, v1 = _p1_uv(st)
                u2, v2 = _p2_uv(st)
                add_sphere(f"CapP1D_{ti}", _cap_pt(u1, v1, 0.054), 0.054, m_p1)
                add_sphere(f"CapP2D_{ti}", _cap_pt(u2, v2, 0.054), 0.054, m_p2)
                add_sphere(f"CapSynD_{ti}", _cap_pt(*_mid_uv(st), 0.058), 0.062, m_syn)
                for sk in range(4):
                    wa, wb = 0.10 + 0.80 * (sk / 4.0), 0.10 + 0.80 * ((sk + 0.56) / 4.0)
                    rung = [_cap_pt((1 - (wa + (wb - wa) * j / 4)) * u1 + (wa + (wb - wa) * j / 4) * u2,
                                    (1 - (wa + (wb - wa) * j / 4)) * v1 + (wa + (wb - wa) * j / 4) * v2, 0.036)
                            for j in range(5)]
                    add_tube(f"CapRung_{ti}_{sk}", rung, 0.011, m_rung, bevel_res=5)

            render_to("cap_generation.png")


    # ---------------------------------------------------------------------------
    # Mode 2: Host Matplotlib 100% Vector Composition + 3D Asset Embedding
    # ---------------------------------------------------------------------------

    def _compose_figure(output_base: Path, asset_dir: Path, dpi: int) -> list[Path]:
        """Compose the full vector overview diagram and embed Blender 3D thumbnails."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
        from matplotlib import font_manager
        from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
        from PIL import Image
        import numpy as np

        font_families = ["DejaVu Sans"]
        if any(font.name == "Noto Sans CJK SC" for font in font_manager.fontManager.ttflist):
            font_families.append("Noto Sans CJK SC")

        plt.rcParams.update(
            {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "font.family": font_families,
                "mathtext.fontset": "stix",
                "savefig.facecolor": "white",
            }
        )

        fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), dpi=dpi, facecolor="white")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W_PT)
        ax.set_ylim(0.0, H_PT)
        ax.set_aspect("equal")
        ax.axis("off")

        panel_a_x0 = MARGIN_X
        panel_a_x1 = panel_a_x0 + PANEL_A_W
        panel_b_x0 = panel_a_x1 + PANEL_GAP
        panel_b_x1 = panel_b_x0 + PANEL_B_W
        panel_y0 = MARGIN_Y
        panel_y1 = panel_y0 + PANEL_B_H

        ax_b = fig.add_axes(
            [panel_b_x0 / W_PT, panel_y0 / H_PT, PANEL_B_W / W_PT, PANEL_B_H / H_PT],
            facecolor="none",
        )
        ax_b.set_xlim(27.95, 921.69)
        ax_b.set_ylim(10.0, 484.0)
        ax_b.set_aspect("equal")
        ax_b.axis("off")

        def add_round_box(
            x0: float,
            y0: float,
            x1: float,
            y1: float,
            rad: float,
            *,
            facecolor,
            edgecolor,
            lw: float,
            zorder: float = 2,
            target_ax=None,
        ) -> FancyBboxPatch:
            patch = FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={rad}",
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=lw,
                zorder=zorder,
            )
            (target_ax or ax_b).add_patch(patch)
            return patch

        def add_arrow(
            p0: tuple[float, float],
            p1: tuple[float, float],
            *,
            color,
            lw: float,
            arrowstyle: str = "-|>",
            mutation_scale: float = 11.5,
            linestyle: str | tuple = "-",
            zorder: float = 4,
            target_ax=None,
        ) -> None:
            dst_ax = target_ax or ax_b
            if linestyle != "-":
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                dist = math.hypot(dx, dy)
                head_len = min(0.4 * mutation_scale, dist * 0.5)
                ux, uy = dx / dist, dy / dist
                p_head_base = (p1[0] - ux * head_len, p1[1] - uy * head_len)
                dst_ax.plot(
                    [p0[0], p_head_base[0]],
                    [p0[1], p_head_base[1]],
                    color=color,
                    linewidth=lw,
                    linestyle=linestyle,
                    dash_capstyle="round",
                    zorder=zorder,
                )
                arr = FancyArrowPatch(
                    p_head_base,
                    p1,
                    arrowstyle=arrowstyle,
                    mutation_scale=mutation_scale,
                    linewidth=lw,
                    linestyle="-",
                    color=color,
                    shrinkA=0,
                    shrinkB=0,
                    capstyle="round",
                    joinstyle="round",
                    zorder=zorder,
                )
                dst_ax.add_patch(arr)
                return

            arr = FancyArrowPatch(
                p0,
                p1,
                arrowstyle=arrowstyle,
                mutation_scale=mutation_scale,
                linewidth=lw,
                linestyle=linestyle,
                color=color,
                shrinkA=0,
                shrinkB=0,
                capstyle="round",
                joinstyle="round",
                zorder=zorder,
            )
            dst_ax.add_patch(arr)

        title_size = 10.6
        body_size = 8.8
        formula_size = 10.4

        def card_title(x, y, heading, detail, color, *, size=None):
            fs = title_size if size is None else size
            style = {"fontsize": fs, "color": color}
            parts = [TextArea(heading, textprops={**style, "fontweight": "bold"}),
                     TextArea(detail, textprops={**style, "fontweight": "normal"})]
            line = HPacker(children=parts, align="baseline", pad=0, sep=2.6)
            ax_b.add_artist(AnnotationBbox(line, (x, y - 2), box_alignment=(0.5, 0),
                                           pad=0, frameon=False, zorder=6))

        def embed_asset(filename, bounds, *, caption=None, caption_size=None):
            left, right, bottom, top = bounds
            frame = add_round_box(left, bottom, right, top, 2.7, facecolor=PALETTE["white"],
                                  edgecolor=PALETTE["divider"], lw=0.8, zorder=4)
            if caption:
                c_size = body_size if caption_size is None else caption_size
                ax_b.text((left + right) / 2, bottom + 3.0, caption, fontsize=c_size,
                          color=PALETTE["slate"], ha="center", va="bottom", zorder=6)
                bottom += c_size + 4.5
            with Image.open(asset_dir / filename) as source:
                img = np.asarray(source.convert("RGBA"))
            height, width = img.shape[:2]
            scale = min((right - left - 3) / width, (top - bottom - 3) / height)
            cx, cy = (left + right) / 2, (bottom + top) / 2
            extent = (cx - width * scale / 2, cx + width * scale / 2,
                      cy - height * scale / 2, cy + height * scale / 2)
            im_artist = ax_b.imshow(
                img,
                extent=extent,
                origin="upper",
                interpolation="lanczos",
                aspect="auto",
                zorder=5,
            )
            im_artist.set_clip_path(frame)
            ax_b.set_xlim(27.95, 921.69)
            ax_b.set_ylim(10.0, 484.0)
            ax_b.set_aspect("equal")
            return extent

        def front_ortho_xy(
            extent: tuple[float, float, float, float],
            ortho_scale: float,
            res_x: int,
            res_y: int,
            x: float,
            z: float,
        ) -> tuple[float, float]:
            ex0, ex1, ey0, ey1 = extent
            u = 0.5 + x / ortho_scale
            v = 0.5 + z / (ortho_scale * res_y / res_x)
            return (ex0 + u * (ex1 - ex0), ey0 + v * (ey1 - ey0))

        # Left column split: Panel (a) Top, Panel (c) Bottom; Right column: Panel (b)
        panel_c_h = 152.0
        panel_c_y0 = panel_y0
        panel_c_y1 = panel_c_y0 + panel_c_h
        panel_a_y0 = panel_c_y1 + PANEL_GAP
        panel_a_y1 = panel_y1

        add_round_box(
            panel_a_x0, panel_a_y0, panel_a_x1, panel_a_y1, 6.5,
            facecolor=PALETTE["white"], edgecolor=PALETTE["divider"], lw=0.95, zorder=0.5, target_ax=ax,
        )
        ax.text(
            panel_a_x0 + 12.0, panel_a_y1 - 20.0, "(a) Spatiotemporal Manifold",
            fontsize=12.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=6,
        )

        add_round_box(
            panel_a_x0, panel_c_y0, panel_a_x1, panel_c_y1, 6.5,
            facecolor=PALETTE["white"], edgecolor=PALETTE["divider"], lw=0.95, zorder=0.5, target_ax=ax,
        )
        ax.text(
            panel_a_x0 + 12.0, panel_c_y1 - 20.0, "(b) Transformer Capabilities",
            fontsize=12.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=6,
        )

        add_round_box(
            panel_b_x0, panel_y0, panel_b_x1, panel_y1, 6.5,
            facecolor=PALETTE["white"], edgecolor=PALETTE["divider"], lw=0.95, zorder=0.5, target_ax=ax,
        )
        ax.text(
            panel_b_x0 + 12.0, panel_y1 - 20.0, "(c) Architecture & Joint Training",
            fontsize=12.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=6,
        )

        # Panel (a) Content: Spatiotemporal Manifold (Blender 3D + Vector Annotations)
        st_img_w = 236.0
        st_img_h = st_img_w * (ST_RES_Y / ST_RES_X)
        st_cx = 0.5 * (panel_a_x0 + panel_a_x1)
        st_x0 = st_cx - 0.5 * st_img_w
        st_x1 = st_cx + 0.5 * st_img_w
        st_y0 = panel_a_y0 + 14.0
        st_y1 = st_y0 + st_img_h
        with Image.open(asset_dir / "spatiotemporal_manifold.png") as st_src:
            st_img = np.asarray(st_src.convert("RGBA"))
        ax.imshow(
            st_img,
            extent=(st_x0, st_x1, st_y0, st_y1),
            origin="upper",
            interpolation="lanczos",
            aspect="auto",
            zorder=3,
        )

        def st_to_canvas(pt3d: tuple[float, float, float]) -> tuple[float, float]:
            u, v = _st_project_ortho(pt3d)
            return (st_x0 + u * st_img_w, st_y0 + v * st_img_h)

        st_pi = st_to_canvas(_st_spiral_pt(ST_S_I, z_offset=0.042))
        st_pk = st_to_canvas(_st_spiral_pt(ST_S_K, z_offset=0.042))
        st_pj = st_to_canvas(_st_spiral_pt(ST_S_J, z_offset=0.042))
        st_pik_mid = (0.5 * (st_pi[0] + st_pk[0]), 0.5 * (st_pi[1] + st_pk[1]))
        st_pij_mid = (0.5 * (st_pi[0] + st_pj[0]), 0.5 * (st_pi[1] + st_pj[1]))

        ann_col = PALETTE["ink"]
        sub_col = PALETTE["slate"]

        ij_dx, ij_dy = st_pj[0] - st_pi[0], st_pj[1] - st_pi[1]
        ij_len = math.hypot(ij_dx, ij_dy)
        ux_ij, uy_ij = ij_dx / ij_len, ij_dy / ij_len
        ax.plot(
            [st_pi[0] + ux_ij * 2.5, st_pj[0] - ux_ij * 2.5],
            [st_pi[1] + uy_ij * 2.5, st_pj[1] - uy_ij * 2.5],
            color=ann_col, linewidth=1.35, linestyle=(0, (2.4, 1.8)), dash_capstyle="round", zorder=6,
        )

        ik_dx, ik_dy = st_pk[0] - st_pi[0], st_pk[1] - st_pi[1]
        ik_len = math.hypot(ik_dx, ik_dy)
        ux_ik, uy_ik = ik_dx / ik_len, ik_dy / ik_len
        ax.plot(
            [st_pi[0] + ux_ik * 2.5, st_pk[0] - ux_ik * 2.5],
            [st_pi[1] + uy_ik * 2.5, st_pk[1] - uy_ik * 2.5],
            color=ann_col, linewidth=1.4, linestyle=(0, (2.4, 1.8)), dash_capstyle="round", zorder=6,
        )

        ax.text(st_pi[0] - 1.0, st_pi[1] + 3.5, r"$i$", fontsize=12.4, color=ann_col, ha="center", va="bottom", zorder=7)
        ax.text(st_pj[0] + 4.2, st_pj[1] - 1.2, r"$j$", fontsize=12.4, color=ann_col, ha="left", va="top", zorder=7)
        ax.text(st_pk[0] + 4.0, st_pk[1] - 1.5, r"$k$", fontsize=12.4, color=ann_col, ha="left", va="top", zorder=7)

        # Top-left & top-right straight callouts inside Panel (a)
        callout_y = st_y0 + 234.0
        st_left_cx = panel_a_x0 + 68.0
        st_right_cx = panel_a_x1 - 68.0

        ax.text(st_left_cx, callout_y + 12.0, "Spatial Proximity", fontsize=10.0, fontweight="bold",
                color=ann_col, ha="center", va="bottom", zorder=7)
        ax.text(st_left_cx, callout_y + 8.0, "(Diffusion Embedding)", fontsize=8.8,
                color=sub_col, ha="center", va="top", zorder=7)
        st_left_dot = (st_left_cx, callout_y - 9.0)
        ax.add_patch(Circle(st_left_dot, radius=2.2, facecolor=ann_col, edgecolor="none", zorder=6))
        add_arrow(
            st_left_dot,
            (st_pij_mid[0] - 4.8, st_pij_mid[1] + 0.5),
            color=ann_col, lw=1.35, mutation_scale=10.5, zorder=6, target_ax=ax,
        )

        ax.text(st_right_cx - 3.0, callout_y + 12.0, "Temporal Continuity", fontsize=10.0, fontweight="bold",
                color=ann_col, ha="center", va="bottom", zorder=7)
        ax.text(st_right_cx - 3.0, callout_y + 8.0, "(Delay Embedding)", fontsize=8.8,
                color=sub_col, ha="center", va="top", zorder=7)
        st_right_dot = (st_right_cx, callout_y - 9.0)
        ax.add_patch(Circle(st_right_dot, radius=2.2, facecolor=ann_col, edgecolor="none", zorder=6))
        add_arrow(
            st_right_dot,
            (st_pik_mid[0] + 0.8, st_pik_mid[1] + 4.2),
            color=ann_col, lw=1.35, mutation_scale=10.5, zorder=6, target_ax=ax,
        )

        # Panel (c) Content: Three Compact Transformer Capability Tiles
        cap_pad_x = 9.0
        cap_gap = 6.0
        cap_tile_w = (PANEL_A_W - 2.0 * cap_pad_x - 2.0 * cap_gap) / 3.0
        cap_tile_y0 = panel_c_y0 + 10.0
        cap_tile_y1 = panel_c_y1 - 30.0
        cap_specs = (
            ("Generalization", "cap_generalization.png", PALETTE["ink"], r"$z_{\mathrm{new}}=f_{\mathrm{enc}}(x_{\mathrm{new}})$"),
            ("Forecasting", "cap_forecasting.png", PALETTE["ink"], r"$\hat{z}_{t+h}\!\to\!g_{\mathrm{dec}}$"),
            ("Generation", "cap_generation.png", PALETTE["ink"], r"$\tilde{z}(\omega)\!\to\!g_{\mathrm{dec}}$"),
        )
        for c_idx, (c_title, c_file, c_col, c_formula) in enumerate(cap_specs):
            tx0 = panel_a_x0 + cap_pad_x + c_idx * (cap_tile_w + cap_gap)
            tx1 = tx0 + cap_tile_w
            tcx = 0.5 * (tx0 + tx1)
            add_round_box(
                tx0, cap_tile_y0, tx1, cap_tile_y1, 4.5,
                facecolor=PALETTE["legend_bg"], edgecolor=PALETTE["divider"], lw=0.75, zorder=2, target_ax=ax,
            )
            ax.text(
                tcx, cap_tile_y1 - 14.0, c_title,
                fontsize=8.6, fontweight="bold", color=c_col, ha="center", va="baseline", zorder=6,
            )
            with Image.open(asset_dir / c_file) as cap_src:
                cap_img = np.asarray(cap_src.convert("RGBA"))
            ci_w = cap_tile_w - 4.0
            ci_h = ci_w * (520.0 / 720.0)
            ci_y0 = cap_tile_y0 + 26.0
            ax.imshow(
                cap_img,
                extent=(tcx - 0.5 * ci_w, tcx + 0.5 * ci_w, ci_y0, ci_y0 + ci_h),
                origin="upper",
                interpolation="lanczos",
                aspect="auto",
                zorder=4,
            )
            ax.text(
                tcx, cap_tile_y0 + 9.0, c_formula,
                fontsize=7.3, color=PALETTE["ink"], ha="center", va="baseline", zorder=6,
            )

        # Switch to Panel (b) inner axes
        ax = ax_b

        # 3. Input Space Card + Sub-cards + Blender 3D Thumbnails
        add_round_box(
            36.89,
            297.86,
            215.64,
            405.11,
            7.60,
            facecolor=PALETTE["input_bg"],
            edgecolor=PALETTE["ink"],
            lw=1.35,
            zorder=2,
        )
        ax.text(126.27, 391.2, "Input", fontsize=title_size, fontweight="bold", color=PALETTE["ink"], ha="center", zorder=6)

        # Top Sub-card: Trinity (3D General Data Scatter)
        add_round_box(
            44.94,
            348.80,
            207.59,
            384.60,
            4.02,
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["blue"],
            lw=1.0,
            zorder=3,
        )
        embed_asset("input_general.png", (48.5, 74.5, 353.0, 380.4))
        ax.text(
            78.5,
            370.5,
            "Trinity:",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["navy"],
            ha="left",
            va="baseline",
            zorder=6,
        )
        ax.text(
            114.5,
            370.5,
            "General data",
            fontsize=8.3,
            color=PALETTE["navy"],
            ha="left",
            va="baseline",
            zorder=6,
        )
        ax.text(
            78.5,
            356.0,
            r"vector or image $x_i$",
            fontsize=8.3,
            color=PALETTE["slate"],
            ha="left",
            va="baseline",
            zorder=6,
        )

        # Bottom Sub-card: TimeTrinity (3D Multivariate Time-Series Curves + Delay Window)
        add_round_box(
            44.94,
            304.50,
            207.59,
            342.55,
            4.02,
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["teal"],
            lw=1.0,
            zorder=3,
        )
        embed_asset("input_timeseries.png", (48.5, 74.5, 309.5, 337.5))
        # Translucent sliding delay-embedding window overlay on the time-series thumbnail
        add_round_box(
            56.0,
            311.2,
            67.2,
            335.8,
            1.2,
            facecolor=(*PALETTE["teal"], 0.18),
            edgecolor=PALETTE["teal"],
            lw=0.9,
            zorder=6,
        )
        ax.text(
            77.5,
            329.2,
            "TimeTrinity:",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["teal_dark"],
            ha="left",
            va="baseline",
            zorder=6,
        )
        ax.text(
            136.0,
            329.2,
            "Time series",
            fontsize=8.1,
            color=PALETTE["teal_dark"],
            ha="left",
            va="baseline",
            zorder=6,
        )
        ax.text(
            78.5,
            314.8,
            r"$w_t = (x_t,\, x_{t-\tau},\, \ldots,\, x_{t-(T_w-1)\tau})$",
            fontsize=9.1,
            color=PALETTE["slate"],
            ha="left",
            va="baseline",
            zorder=6,
        )

        # 4. Encoder Trapezoid
        enc = Polygon(
            [(262.11, 396.17), (338.97, 377.40), (338.97, 321.99), (262.11, 303.22)],
            closed=True,
            facecolor=PALETTE["input_bg"],
            edgecolor=PALETTE["slate"],
            linewidth=1.35,
            zorder=3,
        )
        ax.add_patch(enc)
        ax.text(300.54, 356.8, r"Encoder $f_{\mathrm{enc}}$", fontsize=10.2, fontweight="bold", color=PALETTE["ink"], ha="center")
        ax.text(300.54, 338.0, "Transformer", fontsize=8.6, color=PALETTE["slate"], ha="center")

        # 5. Latent Space Card (Double Border, unified GeoTrinity space palette)
        add_round_box(385.45, 301.44, 564.19, 397.96, 7.60, facecolor=PALETTE["blue_bg"], edgecolor=PALETTE["blue"], lw=1.35, zorder=2)
        add_round_box(396.17, 309.48, 553.47, 374.72, 5.81, facecolor=PALETTE["white"], edgecolor=PALETTE["blue"], lw=1.25, zorder=3)
        lat_ext = embed_asset("latent_points.png", (402, 548, 327.5, 372))
        for tex, x_b, z_b, col in (
            (r"$z_1$", -2.33, 0.09, PALETTE["navy"]),
            (r"$z_2$", -1.93, -0.74, PALETTE["navy"]),
            (r"$z_3$", 2.43, 0.52, PALETTE["navy"]),
            (r"$\|z_1 - z_3\|_2$", 0.0, 0.62, PALETTE["crimson"]),
        ):
            lx, ly = front_ortho_xy(lat_ext, 7.0, 1120, 352, x_b, z_b)
            ax.text(lx, ly, tex, fontsize=8.8, color=col, ha="center", va="center", zorder=6)
        ax.text(474.82, 380.8, "Latent Space", fontsize=title_size, fontweight="bold", color=PALETTE["navy"], ha="center", zorder=6)
        ax.text(474.82, 314.8, r"$z_i = f_{\mathrm{enc}}(x_i)$", fontsize=formula_size, color=PALETTE["ink"], ha="center")

        # 6. Decoder Trapezoid
        dec = Polygon(
            [(610.67, 377.40), (687.53, 396.17), (687.53, 303.22), (610.67, 321.99)],
            closed=True,
            facecolor=PALETTE["input_bg"],
            edgecolor=PALETTE["slate"],
            linewidth=1.35,
            zorder=3,
        )
        ax.add_patch(dec)
        ax.text(649.10, 356.8, r"Decoder $g_{\mathrm{dec}}$", fontsize=10.2, fontweight="bold", color=PALETTE["ink"], ha="center")
        ax.text(649.10, 338.0, "Transformer", fontsize=8.6, color=PALETTE["slate"], ha="center")

        # 7. Reconstruction Card (Single Border, symmetric with Input) + Blender 3D Curve Comparison
        add_round_box(734.00, 307.69, 912.75, 391.70, 7.60, facecolor=PALETTE["input_bg"], edgecolor=PALETTE["ink"], lw=1.35, zorder=2)
        rec_ext = embed_asset("recon_curves.png", (796.0, 902.0, 316.0, 368.0), caption="TimeTrinity: stitch windows", caption_size=7.2)
        for tex, x_b, z_b, col in (
            (r"$x$", -0.58, 0.65, (0.25, 0.28, 0.31)),
            (r"$\hat{x}$", 1.34, 0.66, PALETTE["teal"]),
        ):
            rx, ry = front_ortho_xy(rec_ext, 5.0, 900, 360, x_b, z_b)
            ax.text(rx, ry, tex, fontsize=8.8, color=col, ha="center", va="center", zorder=6)
        ax.text(823.38, 375.6, "Reconstruction", fontsize=title_size, fontweight="bold", color=PALETTE["ink"], ha="center", zorder=6)
        ax.text(767.0, 342.0, r"$\hat{x}_i = g_{\mathrm{dec}}(z_i)$", fontsize=9.6, color=PALETTE["ink"], ha="center")

        # 8. Diffusion Space Card (Double Border, unified GeoTrinity space palette)
        add_round_box(36.89, 58.00, 215.64, 163.50, 7.60, facecolor=PALETTE["blue_bg"], edgecolor=PALETTE["blue"], lw=1.35, zorder=2)
        add_round_box(46.00, 63.50, 206.50, 141.50, 5.81, facecolor=PALETTE["white"], edgecolor=PALETTE["blue"], lw=1.25, zorder=3)
        ax.text(126.27, 148.5, "Diffusion Space", fontsize=title_size, fontweight="bold", color=PALETTE["navy"], ha="center", zorder=7)
        ax.text(132, 131.5, r"Target node $j$", fontsize=7.9, color=PALETTE["slate"], ha="center", zorder=7)

        diff_ext = embed_asset("diffusion_heatmap.png", (62, 190, 102.0, 128.5))
        for row, tex in enumerate((r"$r_1$", r"$r_2$", r"$r_3$")):
            dx_r, dy_r = front_ortho_xy(diff_ext, 7.0, 1120, 288, -3.12, (1 - row) * 0.58)
            ax.text(dx_r, dy_r, tex, fontsize=8.0, color=PALETTE["ink"], ha="center", va="center", zorder=6)
        ax.text(126.27, 91.5, r"Each row is a distribution  $\sum_j r_i(j)=1$",
                fontsize=7.7, ha="center", color=PALETTE["slate"], zorder=7)
        # Draw distance formula last at highest zorder so it is never obscured by borders/assets
        ax.text(126.27, 71.5, r"$d_{\mathrm{diff}}^2(i, j) = -2\ln\langle\sqrt{r_i},\sqrt{r_j}\rangle$",
                fontsize=9.5, ha="center", color=PALETTE["crimson"], zorder=7)

        # 9. Visualization Space Card (Double Border, unified GeoTrinity space palette)
        add_round_box(734.00, 58.00, 912.75, 163.50, 7.60, facecolor=PALETTE["blue_bg"], edgecolor=PALETTE["blue"], lw=1.35, zorder=2)
        add_round_box(744.73, 66.00, 902.02, 139.00, 5.81, facecolor=PALETTE["white"], edgecolor=PALETTE["blue"], lw=1.25, zorder=3)
        embed_asset("vis_manifold.png", (841.0, 896.5, 74.0, 131.5))
        ax.text(823.38, 148.5, "Visualization Space", fontsize=title_size, fontweight="bold", color=PALETTE["navy"], ha="center")
        ax.text(792.5, 118.0, r"$Y \in \mathbb{R}^{N \times d_{\mathrm{vis}}}$", fontsize=formula_size, color=PALETTE["ink"], ha="center")
        ax.text(792.5, 100.5, r"$d_{\mathrm{vis}} \in \{2, 3\}$", fontsize=8.6, color=PALETTE["slate"], ha="center")
        ax.text(792.5, 80.5, r"$Y_{\mathrm{latent}}$ or $Y_{\mathrm{diffusion}}$", fontsize=8.8, color=PALETTE["navy"], ha="center")

        # 10. Forward Horizontal Arrows (unified ink color matching legend)
        for x_start, x_end in (
            (216.98, 259.0),
            (340.31, 382.3),
            (565.53, 607.5),
            (688.87, 730.9),
        ):
            add_arrow((x_start, 349.70), (x_end, 349.70), color=PALETTE["ink"], lw=1.7, mutation_scale=11.5)

        # 11. Top Reconstruction Loss Bracket Arrow
        ax.plot(
            [126.27, 126.27, 823.38],
            [406.45, 437.50, 437.50],
            color=PALETTE["crimson"],
            linewidth=1.75,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4,
        )
        add_arrow((823.38, 437.50), (823.38, 394.9), color=PALETTE["crimson"], lw=1.75, mutation_scale=11.0)
        ax.text(
            474.82,
            437.50,
            r" $\mathcal{L}_{\mathrm{recon}} = \mathrm{NMSE}(X, \hat{X})$ ",
            fontsize=10.6,
            fontweight="normal",
            color=PALETTE["crimson"],
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5},
            zorder=6,
        )

        # 12. Left Vertical Diffusion Arrow
        add_arrow((126.27, 296.52), (126.27, 166.5), color=PALETTE["ink"], lw=2.0, mutation_scale=11.5)
        ax.text(135.5, 261.0, "Multiscale Diffusion", fontsize=10.0, fontweight="bold", color=PALETTE["ink"], ha="left")
        ax.text(135.5, 231.0, r"$R = \frac{1}{\ln(t_2/t_1)}\int_{t_1}^{t_2}\mathrm{e}^{-s(I-P)}\,\frac{\mathrm{d}s}{s}$", fontsize=11.6, color=PALETTE["ink"], ha="left")

        ax.text(135.5, 206.5, r"$P$: transition matrix", fontsize=9.2, color=PALETTE["slate"], ha="left")

        # 13. Left Diagonal Structural Loss Arrow
        add_arrow((193.4, 164.5), (415.1, 299.5), color=PALETTE["crimson"], lw=1.85, mutation_scale=11.5)
        ax.text(305, 238.5, r"$\mathcal{L}_{\mathrm{struct}}$ (Match diffusion distances)",
                fontsize=10.0, color=PALETTE["crimson"], ha="center", va="bottom",
                rotation=32, rotation_mode="anchor")
        ax.text(314, 224.0, r"$\mathrm{MSE}(\|z_i - z_j\|_2,\, \tilde{d}_{\mathrm{diff}}(i, j))$",
                fontsize=9.4, color=PALETTE["slate"], ha="center", va="top",
                rotation=32, rotation_mode="anchor")

        # 14. Right Diagonal Visualization Arrow
        add_arrow((532.91, 300.54), (754.6, 165.5), color=PALETTE["ink"], lw=1.9, mutation_scale=11.5)
        ax.text(645.9, 237.5, "Latent layout", fontsize=10.4, fontweight="bold",
                color=PALETTE["ink"], ha="center", va="bottom", rotation=-32, rotation_mode="anchor")

        # 15. Bottom Horizontal Optional EDA Dashed Arrow
        add_arrow((216.98, 111.97), (730.8, 111.97), color=PALETTE["navy"], lw=1.75, linestyle=(0, (4.8, 2.6)), mutation_scale=11.5)
        ax.text(474.82, 123.5, "Diffusion layout", fontsize=10.2, fontweight="bold",
                color=PALETTE["ink"], ha="center", va="bottom", zorder=6)

        # 16. Joint Autoencoder Loss (top-center of Panel b) & Legend (bottom-right of Panel b)
        loss_parts = [
            TextArea("Joint autoencoder loss:", textprops={"fontsize": 11.8, "color": PALETTE["slate"]}),
            TextArea(
                r"$\mathcal{L} = \lambda_{\mathrm{struct}}\mathcal{L}_{\mathrm{struct}} + \lambda_{\mathrm{recon}}\mathcal{L}_{\mathrm{recon}}$",
                textprops={"fontsize": 11.8, "color": PALETTE["crimson"]},
            ),
        ]
        loss_line = HPacker(children=loss_parts, align="baseline", pad=0, sep=5.5)
        ax.add_artist(
            AnnotationBbox(loss_line, (520.0, 464.0), box_alignment=(0.5, 0.0), pad=0, frameon=False, zorder=6)
        )

        leg_x0, leg_x1 = 668.0, 912.75
        leg_y0, leg_y1 = 20.0, 42.0
        leg_y = 0.5 * (leg_y0 + leg_y1)
        add_round_box(
            leg_x0,
            leg_y0,
            leg_x1,
            leg_y1,
            4.0,
            facecolor=PALETTE["legend_bg"],
            edgecolor=PALETTE["divider"],
            lw=0.85,
            zorder=2,
        )
        add_arrow((leg_x0 + 10.0, leg_y), (leg_x0 + 28.0, leg_y), color=PALETTE["ink"], lw=1.25, mutation_scale=8.2)
        ax.text(leg_x0 + 32.5, leg_y, "Forward path", fontsize=6.0, color=PALETTE["ink"], va="center")

        add_arrow((leg_x0 + 90.0, leg_y), (leg_x0 + 108.0, leg_y), color=PALETTE["crimson"], lw=1.25, mutation_scale=8.2)
        ax.text(leg_x0 + 112.5, leg_y, "Training loss", fontsize=6.0, color=PALETTE["crimson"], va="center")

        add_arrow((leg_x0 + 170.0, leg_y), (leg_x0 + 188.0, leg_y), color=PALETTE["navy"], lw=1.25, linestyle=(0, (4.8, 2.6)), mutation_scale=8.2)
        ax.text(leg_x0 + 192.5, leg_y, "Optional EDA", fontsize=6.0, color=PALETTE["navy"], va="center")

        # Uniformly scale physical figure width to exact A4 width (210 mm = 595.28 pt)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.text import Text

        a4_scale = A4_WIDTH_PT / W_PT
        fig.set_size_inches(A4_WIDTH_PT / 72.0, (H_PT * a4_scale) / 72.0)
        for artist in fig.findobj():
            if isinstance(artist, Text):
                artist.set_fontsize(artist.get_fontsize() * a4_scale)
                bbox_patch = artist.get_bbox_patch()
                if bbox_patch is not None:
                    bbox_patch.set_boxstyle(bbox_patch.get_boxstyle())
            elif isinstance(artist, FancyArrowPatch):
                artist.set_mutation_scale(artist.get_mutation_scale() * a4_scale)
                artist.set_linewidth(artist.get_linewidth() * a4_scale)
            elif isinstance(artist, Patch):
                artist.set_linewidth(artist.get_linewidth() * a4_scale)
            elif isinstance(artist, Line2D):
                artist.set_linewidth(artist.get_linewidth() * a4_scale)
            elif isinstance(artist, HPacker):
                artist.sep *= a4_scale

        output_base.parent.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for ext in ("pdf", "png"):
            out_path = output_base.with_suffix(f".{ext}")
            fig.savefig(out_path, dpi=dpi, facecolor="white")
            written.append(out_path)
        plt.close(fig)
        return written


    def _inner_main(argv: list[str]) -> None:
        if "--blender-render" in argv:
            worker_args = list(argv)
            parser = argparse.ArgumentParser(description="Blender worker mode")
            parser.add_argument("--blender-render", action="store_true")
            parser.add_argument("--asset-dir", type=Path, required=True)
            parser.add_argument("--only", nargs="*", default=None)
            parsed = parser.parse_args(worker_args)
            only_set = set(parsed.only) if parsed.only else None
            _run_blender_assets(parsed.asset_dir, only=only_set)
            return

        parser = argparse.ArgumentParser(
            description="Render 3D overview thumbnails in Blender and compose geotrinity_overview."
        )
        parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output base path (without extension)")
        parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR, help="Directory for rendered 3D PNG assets")
        parser.add_argument(
            "--blender",
            type=str,
            default=shutil.which("blender") or "blender",
            help="Path to Blender executable",
        )
        parser.add_argument(
            "--skip-blender",
            action="store_true",
            help="Reuse existing Blender PNG assets in --asset-dir if present",
        )
        parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI")
        args = parser.parse_args(argv)

        missing_assets = [name for name in ASSET_FILENAMES if not (args.asset_dir / name).is_file()]
        if not args.skip_blender or missing_assets:
            cmd = [
                args.blender,
                "--background",
                "-noaudio",
                "--python-exit-code",
                "1",
                "--factory-startup",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--figure",
                "overview",
                "--blender-render",
                "--asset-dir",
                str(args.asset_dir),
            ]
            if args.skip_blender and missing_assets:
                cmd.extend(["--only", *missing_assets])
            subprocess.run(cmd, check=True)

        written = _compose_figure(args.output, args.asset_dir, args.dpi)
        for path in written:
            print(f"Generated {path}")


    _inner_main(argv)


def _run_transformer_capabilities_cli(argv: list[str]) -> None:
    """Consolidated runner from plot_transformer_capabilities.py."""


    import argparse
    import base64
    import math
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    # Compact canvas dimensions in typographic points (pt), matching geotrinity_overview style
    W_PT = 640.0
    H_PT = 224.0
    MARGIN_X = 8.0
    MARGIN_Y = 8.0
    TITLE_H = 24.0
    TILE_GAP = 10.0
    INNER_PAD = 10.0
    TILE_W = (W_PT - 2.0 * (MARGIN_X + INNER_PAD) - 2.0 * TILE_GAP) / 3.0

    ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_OUTPUT = ROOT / "results/overview/transformer_capabilities"
    DEFAULT_ASSET_DIR = ROOT / "results/overview/transformer_capabilities_assets"
    ASSET_FILENAMES = (
        "generalization_3d.png",
        "forecasting_3d.png",
        "generation_3d.png",
    )

    # Shared 3D curved manifold & orthographic camera (matching geotrinity_overview Panel a)
    CAM_LOC = (1.05, -3.05, 3.00)
    CAM_TARGET = (0.0, -0.06, -0.06)
    CAM_ORTHO_SCALE = 3.25
    RENDER_RES_X = 960
    RENDER_RES_Y = 660

    # Shared palette (sRGB 0..1, exact match to plot_geotrinity_overview.py)
    PALETTE = {
        "ink": (0.078, 0.125, 0.200),
        "slate": (0.278, 0.333, 0.412),
        "divider": (0.796, 0.835, 0.882),
        "card_bg": (0.973, 0.980, 0.988),
        "blue": (0.294, 0.494, 0.702),
        "blue_light": (0.714, 0.808, 0.910),
        "blue_bg": (0.961, 0.976, 0.996),
        "navy": (0.118, 0.275, 0.439),
        "orange": (0.831, 0.451, 0.110),
        "orange_text": (0.549, 0.255, 0.020),
        "orange_frame": (0.894, 0.745, 0.580),
        "orange_bg": (0.996, 0.961, 0.918),
        "teal": (0.180, 0.565, 0.502),
        "teal_dark": (0.078, 0.341, 0.302),
        "teal_frame": (0.659, 0.847, 0.808),
        "teal_bg": (0.953, 0.984, 0.973),
        "purple": (0.451, 0.388, 0.686),
        "purple_dark": (0.243, 0.192, 0.451),
        "purple_frame": (0.784, 0.745, 0.918),
        "purple_bg": (0.973, 0.965, 0.996),
        "white": (1.000, 1.000, 1.000),
    }


    def _hex(rgb: tuple[float, float, float]) -> str:
        return "#{:02x}{:02x}{:02x}".format(
            int(round(rgb[0] * 255)),
            int(round(rgb[1] * 255)),
            int(round(rgb[2] * 255)),
        )


    def _sheet_z(u: float, v: float) -> float:
        return (
            -0.21 * (u ** 2)
            - 0.14 * (v ** 2)
            + 0.08 * u * v
            + 0.10 * math.cos(1.1 * v)
        )


    def _on_sheet(u: float, v: float, z_offset: float = 0.045) -> tuple[float, float, float]:
        return (u, v, _sheet_z(u, v) + z_offset)


    def _project_ortho(pt: tuple[float, float, float]) -> tuple[float, float]:
        """Project a 3D world point to normalized Blender ortho image coordinates (u, v) in [0, 1]^2."""
        fx = CAM_TARGET[0] - CAM_LOC[0]
        fy = CAM_TARGET[1] - CAM_LOC[1]
        fz = CAM_TARGET[2] - CAM_LOC[2]
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        fx, fy, fz = fx / fn, fy / fn, fz / fn

        rx, ry, rz = fy, -fx, 0.0
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / rn, ry / rn, rz / rn

        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

        dx = pt[0] - CAM_TARGET[0]
        dy = pt[1] - CAM_TARGET[1]
        dz = pt[2] - CAM_TARGET[2]

        span_x = CAM_ORTHO_SCALE
        span_y = CAM_ORTHO_SCALE * (RENDER_RES_Y / RENDER_RES_X)
        u = 0.5 + (dx * rx + dy * ry + dz * rz) / span_x
        v = 0.5 + (dx * ux + dy * uy + dz * uz) / span_y
        return (u, v)


    # Shared 3D geometry keypoints
    GEN_Z_NEW_UV = (-0.04, -0.02)
    GEN_X_NEW_PT = (-0.04, -0.02, _sheet_z(-0.04, -0.02) + 0.78)
    GEN_Z_NEW_PT = _on_sheet(*GEN_Z_NEW_UV, 0.058)


    def _forecast_uv(s: float) -> tuple[float, float]:
        u = -0.94 + 1.84 * s
        v = -0.28 + 0.62 * math.sin(1.12 * math.pi * s - 0.30) + 0.12 * s
        return (u, v)


    FC_SPLIT_S = 0.46
    FC_Z0_PT = _on_sheet(*_forecast_uv(FC_SPLIT_S), 0.056)
    FC_HIST_PT = _on_sheet(*_forecast_uv(0.16), 0.050)
    FC_END_PT = _on_sheet(*_forecast_uv(0.95), 0.056)


    def _parent1_uv(s: float) -> tuple[float, float]:
        u = -0.86 + 1.68 * s
        v = 0.48 + 0.22 * math.sin(1.15 * math.pi * s + 0.20)
        return (u, v)


    def _parent2_uv(s: float) -> tuple[float, float]:
        u = -0.80 + 1.62 * s
        v = -0.56 + 0.20 * math.sin(1.08 * math.pi * s - 0.35)
        return (u, v)


    def _interp_uv(s: float, omega: float = 0.50) -> tuple[float, float]:
        u1, v1 = _parent1_uv(s)
        u2, v2 = _parent2_uv(s)
        return ((1.0 - omega) * u1 + omega * u2, (1.0 - omega) * v1 + omega * v2)


    SYN_P1_PT = _on_sheet(*_parent1_uv(0.26), 0.052)
    SYN_P2_PT = _on_sheet(*_parent2_uv(0.28), 0.052)
    SYN_MID_PT = _on_sheet(*_interp_uv(0.70, 0.50), 0.054)


    # ---------------------------------------------------------------------------
    # Mode 1: Blender Cycles CPU Minimalist 3D Asset Renderer
    # ---------------------------------------------------------------------------

    def _srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float, float]:
        return (rgb[0] ** 2.2, rgb[1] ** 2.2, rgb[2] ** 2.2, 1.0)


    def _run_blender_assets(asset_dir: Path, only: set[str] | None = None) -> None:
        import bpy
        from mathutils import Vector

        def want(name: str) -> bool:
            return only is None or name in only

        asset_dir.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene

        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 48
        try:
            scene.cycles.use_denoising = True
        except Exception:
            scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 6
        scene.cycles.transparent_max_bounces = 10
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        scene.render.resolution_x = RENDER_RES_X
        scene.render.resolution_y = RENDER_RES_Y
        scene.render.resolution_percentage = 100

        try:
            scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        if scene.world is None:
            scene.world = bpy.data.worlds.new("StudioWorld")
        if scene.world.node_tree is None:
            scene.world.use_nodes = True
        bg_node = scene.world.node_tree.nodes.get("Background")
        if bg_node is not None:
            bg_node.inputs["Color"].default_value = (0.95, 0.97, 1.0, 1.0)
            bg_node.inputs["Strength"].default_value = 0.58

        def clear_scene() -> None:
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            for datablocks in (
                bpy.data.meshes,
                bpy.data.curves,
                bpy.data.lights,
                bpy.data.cameras,
                bpy.data.materials,
            ):
                for item in list(datablocks):
                    if item.users == 0:
                        datablocks.remove(item)

        def aim_at(obj, loc: tuple[float, float, float], target: tuple[float, float, float]) -> None:
            obj.location = Vector(loc)
            direction = Vector(target) - Vector(loc)
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        def setup_studio() -> None:
            cam_data = bpy.data.cameras.new("OrthoCam")
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = CAM_ORTHO_SCALE
            cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
            scene.collection.objects.link(cam_obj)
            aim_at(cam_obj, CAM_LOC, CAM_TARGET)
            scene.camera = cam_obj

            lights = [
                ("KeyLight", (-3.2, -3.8, 4.6), 145.0, 4.2, (1.0, 0.99, 0.97)),
                ("FillLight", (4.0, -3.0, 2.0), 68.0, 5.2, (0.90, 0.95, 1.0)),
                ("RimLight", (0.8, 4.2, 3.6), 95.0, 3.8, (1.0, 1.0, 1.0)),
            ]
            for lname, lloc, energy, size, lcol in lights:
                ldata = bpy.data.lights.new(lname, type="AREA")
                ldata.energy = energy
                ldata.size = size
                ldata.color = lcol
                lobj = bpy.data.objects.new(lname, ldata)
                scene.collection.objects.link(lobj)
                aim_at(lobj, lloc, CAM_TARGET)

        def make_satin_material(
            name: str,
            srgb: tuple[float, float, float],
            *,
            roughness: float = 0.20,
            coat: float = 0.48,
            emission_strength: float = 0.08,
        ):
            mat = bpy.data.materials.new(name)
            if mat.node_tree is None:
                mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            lin = _srgb_to_linear(srgb)
            bsdf.inputs["Base Color"].default_value = lin
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = 0.04
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.55
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = coat
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.12
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = lin
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
            return mat

        def make_translucent_material(
            name: str,
            srgb: tuple[float, float, float],
            *,
            alpha: float = 0.45,
            roughness: float = 0.28,
            coat: float = 0.38,
            emission_strength: float = 0.05,
        ):
            mat = make_satin_material(
                name, srgb, roughness=roughness, coat=coat, emission_strength=emission_strength
            )
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Alpha"].default_value = alpha
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.65
            return mat

        def add_sphere(name: str, loc: tuple[float, float, float], radius: float, mat) -> None:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=32, ring_count=18, radius=radius, location=loc
            )
            obj = bpy.context.active_object
            obj.name = name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def add_tube(
            name: str,
            points: list[tuple[float, float, float]],
            bevel_depth: float,
            mat,
            *,
            bevel_res: int = 8,
            closed: bool = False,
        ) -> None:
            curve_data = bpy.data.curves.new(name, type="CURVE")
            curve_data.dimensions = "3D"
            curve_data.resolution_u = 16
            curve_data.bevel_depth = bevel_depth
            curve_data.bevel_resolution = bevel_res
            curve_data.use_fill_caps = not closed

            spline = curve_data.splines.new("POLY")
            spline.points.add(len(points) - 1)
            for idx, (x, y, z) in enumerate(points):
                spline.points[idx].co = (x, y, z, 1.0)
            spline.use_smooth = True
            spline.use_cyclic_u = closed

            obj = bpy.data.objects.new(name, curve_data)
            scene.collection.objects.link(obj)
            obj.data.materials.append(mat)

        def add_cone_arrow(
            name: str,
            base_pt: tuple[float, float, float],
            tip_pt: tuple[float, float, float],
            radius: float,
            mat,
        ) -> None:
            v_base = Vector(base_pt)
            v_tip = Vector(tip_pt)
            vec = v_tip - v_base
            length = vec.length
            if length < 1e-6:
                return
            center = (v_base + v_tip) * 0.5
            bpy.ops.mesh.primitive_cone_add(
                vertices=28, radius1=radius, radius2=0.0, depth=length, location=center
            )
            obj = bpy.context.active_object
            obj.name = name
            obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def add_dashed_line(
            name_prefix: str,
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            radius: float,
            mat,
            *,
            dash_len: float = 0.075,
            gap_len: float = 0.052,
            margin_start: float = 0.095,
            margin_end: float = 0.01,
        ) -> None:
            v0 = Vector(p0)
            v1 = Vector(p1)
            vec = v1 - v0
            total = vec.length
            if total < 1e-6:
                return
            direction = vec / total
            pos = margin_start
            end_pos = max(pos, total - margin_end)
            idx = 0
            while pos < end_pos:
                seg_end = min(pos + dash_len, end_pos)
                if seg_end - pos > 0.015:
                    a = tuple(v0 + direction * pos)
                    b = tuple(v0 + direction * seg_end)
                    add_tube(f"{name_prefix}_{idx}", [a, b], bevel_depth=radius, mat=mat, bevel_res=6)
                    idx += 1
                pos += dash_len + gap_len

        def add_base_manifold() -> None:
            """Shared translucent lavender-blue curved manifold dome (matching geotrinity_overview)."""
            u_min, u_max = -1.14, 1.14
            v_min, v_max = -1.06, 1.06
            n_grid = 44
            u_vals = [u_min + (u_max - u_min) * k / (n_grid - 1) for k in range(n_grid)]
            v_vals = [v_min + (v_max - v_min) * k / (n_grid - 1) for k in range(n_grid)]

            nu, nv = len(u_vals), len(v_vals)
            verts = [(u, v, _sheet_z(u, v)) for u in u_vals for v in v_vals]
            faces = [
                (i * nv + j, (i + 1) * nv + j, (i + 1) * nv + (j + 1), i * nv + (j + 1))
                for i in range(nu - 1)
                for j in range(nv - 1)
            ]
            mesh = bpy.data.meshes.new("ManifoldDome")
            mesh.from_pydata(verts, [], faces)
            for poly in mesh.polygons:
                poly.use_smooth = True
            mesh.update()
            obj = bpy.data.objects.new("ManifoldDome", mesh)
            scene.collection.objects.link(obj)

            mat_dome = make_translucent_material(
                "ManifoldDomeMat", (0.80, 0.79, 0.90), alpha=0.72, roughness=0.34, coat=0.32
            )
            obj.data.materials.append(mat_dome)

            mat_iso = make_translucent_material(
                "ManifoldIso", (0.66, 0.64, 0.82), alpha=0.36, roughness=0.35, coat=0.15
            )
            mat_border = make_translucent_material(
                "ManifoldBorder", (0.60, 0.58, 0.78), alpha=0.66, roughness=0.28, coat=0.25
            )

            for idx, u_val in enumerate((-0.57, 0.0, 0.57)):
                add_tube(
                    f"IsoU_{idx}",
                    [(u_val, v, _sheet_z(u_val, v) + 0.004) for v in v_vals],
                    bevel_depth=0.0045,
                    mat=mat_iso,
                    bevel_res=4,
                )
            for idx, v_val in enumerate((-0.53, 0.0, 0.53)):
                add_tube(
                    f"IsoV_{idx}",
                    [(u, v_val, _sheet_z(u, v_val) + 0.004) for u in u_vals],
                    bevel_depth=0.0045,
                    mat=mat_iso,
                    bevel_res=4,
                )
            for idx, u_val in enumerate((u_min, u_max)):
                add_tube(
                    f"BorderU_{idx}",
                    [(u_val, v, _sheet_z(u_val, v) + 0.006) for v in v_vals],
                    bevel_depth=0.009,
                    mat=mat_border,
                    bevel_res=6,
                )
            for idx, v_val in enumerate((v_min, v_max)):
                add_tube(
                    f"BorderV_{idx}",
                    [(u, v_val, _sheet_z(u, v_val) + 0.006) for u in u_vals],
                    bevel_depth=0.009,
                    mat=mat_border,
                    bevel_res=6,
                )

        def render_to(filename: str) -> None:
            scene.render.filepath = str(asset_dir / filename)
            bpy.ops.render.render(write_still=True)

        # 1. Generalization (clean cluster of training points + unseen orange sample landing on manifold)
        if want("generalization_3d.png"):
            clear_scene()
            setup_studio()
            add_base_manifold()

            mat_blue = make_satin_material("GenBlue", PALETTE["blue"])
            mat_teal = make_satin_material("GenTeal", PALETTE["teal"])
            mat_navy = make_satin_material("GenNavy", PALETTE["navy"])
            mat_orange = make_satin_material("GenOrange", PALETTE["orange"], roughness=0.16, coat=0.60, emission_strength=0.14)
            mat_ring = make_translucent_material("GenRing", PALETTE["orange"], alpha=0.72, roughness=0.22, emission_strength=0.12)

            train_pts = [
                (mat_blue, [(-0.76, 0.52), (-0.48, 0.62), (-0.64, 0.16), (-0.30, 0.38)]),
                (mat_teal, [(-0.26, -0.18), (0.20, 0.14), (0.22, -0.22), (0.56, 0.24), (0.68, -0.16)]),
                (mat_navy, [(-0.56, -0.58), (-0.12, -0.56), (0.34, -0.62), (0.70, -0.46)]),
            ]
            for c_idx, (mat, uvs) in enumerate(train_pts):
                for p_idx, (u, v) in enumerate(uvs):
                    add_sphere(f"TrainPt_{c_idx}_{p_idx}", _on_sheet(u, v, 0.048), 0.056, mat)

            # Subtle geodesic neighborhood ring around z_new
            u0, v0 = GEN_Z_NEW_UV
            ring_r = 0.34
            ring_pts = [
                _on_sheet(
                    u0 + ring_r * math.cos(2.0 * math.pi * k / 44.0),
                    v0 + ring_r * math.sin(2.0 * math.pi * k / 44.0),
                    0.025,
                )
                for k in range(44)
            ]
            add_tube("GeodesicRing", ring_pts, bevel_depth=0.013, mat=mat_ring, bevel_res=6, closed=True)

            # Unseen input dropping straight onto the manifold
            add_sphere("UnseenInput", GEN_X_NEW_PT, 0.082, mat_orange)
            arrow_base = (GEN_Z_NEW_PT[0], GEN_Z_NEW_PT[1], GEN_Z_NEW_PT[2] + 0.24)
            arrow_tip = (GEN_Z_NEW_PT[0], GEN_Z_NEW_PT[1], GEN_Z_NEW_PT[2] + 0.092)
            add_dashed_line("EncRay", GEN_X_NEW_PT, arrow_base, radius=0.015, mat=mat_orange)
            add_cone_arrow("EncArrow", arrow_base, arrow_tip, radius=0.052, mat=mat_orange)
            add_sphere("LatentNew", GEN_Z_NEW_PT, 0.078, mat_orange)

            render_to("generalization_3d.png")

        # 2. Forecasting (bold teal history -> navy z_0 -> dashed orange forecast rollout)
        if want("forecasting_3d.png"):
            clear_scene()
            setup_studio()
            add_base_manifold()

            mat_bg = make_translucent_material("BgFlow", PALETTE["blue"], alpha=0.35, roughness=0.30, emission_strength=0.04)
            mat_hist = make_satin_material("HistTube", PALETTE["teal"], roughness=0.18, coat=0.52, emission_strength=0.09)
            mat_z0 = make_satin_material("CurrZ0", PALETTE["navy"], roughness=0.15, coat=0.60, emission_strength=0.08)
            mat_pred = make_satin_material("PredOrange", PALETTE["orange"], roughness=0.15, coat=0.58, emission_strength=0.14)

            # Two subtle background flow lines for local manifold context
            for f_idx, v_shift in enumerate((-0.34, 0.34)):
                pts = [
                    _on_sheet(
                        _forecast_uv(k / 38.0)[0],
                        max(-0.96, min(0.96, _forecast_uv(k / 38.0)[1] + v_shift)),
                        0.026,
                    )
                    for k in range(39)
                ]
                add_tube(f"BgTraj_{f_idx}", pts, bevel_depth=0.011, mat=mat_bg, bevel_res=6)

            # Solid teal history curve
            hist_pts = [_on_sheet(*_forecast_uv(FC_SPLIT_S * k / 32.0), 0.044) for k in range(33)]
            add_tube("HistoryCurve", hist_pts, bevel_depth=0.033, mat=mat_hist, bevel_res=8)
            add_sphere("CurrentZ0", FC_Z0_PT, 0.078, mat_z0)

            # Dashed orange forecast curve + arrowhead
            s_start = FC_SPLIT_S + 0.02
            s_end = 0.95
            n_dashes = 7
            for d_idx in range(n_dashes):
                sa = s_start + (s_end - s_start) * (d_idx / n_dashes)
                sb = s_start + (s_end - s_start) * ((d_idx + 0.64) / n_dashes)
                seg = [_on_sheet(*_forecast_uv(sa + (sb - sa) * k / 6.0), 0.045) for k in range(7)]
                add_tube(f"PredDash_{d_idx}", seg, bevel_depth=0.032, mat=mat_pred, bevel_res=8)

            p_end = Vector(_on_sheet(*_forecast_uv(s_end), 0.046))
            p_pre = Vector(_on_sheet(*_forecast_uv(s_end - 0.03), 0.046))
            tip_pt = p_end + (p_end - p_pre).normalized() * 0.17
            add_cone_arrow("PredArrow", tuple(p_end), tuple(tip_pt), radius=0.064, mat=mat_pred)

            render_to("forecasting_3d.png")

        # 3. Generation (blue & teal parent curves + purple interpolated curve between them)
        if want("generation_3d.png"):
            clear_scene()
            setup_studio()
            add_base_manifold()

            mat_p1 = make_satin_material("Parent1Blue", PALETTE["blue"], roughness=0.18, coat=0.50, emission_strength=0.09)
            mat_p2 = make_satin_material("Parent2Teal", PALETTE["teal"], roughness=0.18, coat=0.50, emission_strength=0.09)
            mat_syn = make_satin_material("SynPurple", PALETTE["purple"], roughness=0.15, coat=0.60, emission_strength=0.14)
            mat_rung = make_translucent_material("InterpRung", PALETTE["purple"], alpha=0.55, roughness=0.28, emission_strength=0.06)

            p1_pts = [_on_sheet(*_parent1_uv(k / 38.0), 0.044) for k in range(39)]
            add_tube("Parent1Traj", p1_pts, bevel_depth=0.030, mat=mat_p1, bevel_res=8)
            p1_end, p1_pre = Vector(p1_pts[-1]), Vector(p1_pts[-3])
            add_cone_arrow("Parent1Arrow", tuple(p1_end), tuple(p1_end + (p1_end - p1_pre).normalized() * 0.14), radius=0.052, mat=mat_p1)

            p2_pts = [_on_sheet(*_parent2_uv(k / 38.0), 0.044) for k in range(39)]
            add_tube("Parent2Traj", p2_pts, bevel_depth=0.030, mat=mat_p2, bevel_res=8)
            p2_end, p2_pre = Vector(p2_pts[-1]), Vector(p2_pts[-3])
            add_cone_arrow("Parent2Arrow", tuple(p2_end), tuple(p2_end + (p2_end - p2_pre).normalized() * 0.14), radius=0.052, mat=mat_p2)

            syn_pts = [_on_sheet(*_interp_uv(k / 38.0, 0.50), 0.048) for k in range(39)]
            add_tube("SynMainTraj", syn_pts, bevel_depth=0.033, mat=mat_syn, bevel_res=8)
            syn_end, syn_pre = Vector(syn_pts[-1]), Vector(syn_pts[-3])
            add_cone_arrow("SynMainArrow", tuple(syn_end), tuple(syn_end + (syn_end - syn_pre).normalized() * 0.155), radius=0.058, mat=mat_syn)

            # Three clean interpolation rungs connecting parent 1, synthetic, parent 2
            for t_idx, st in enumerate((0.18, 0.48, 0.78)):
                u1, v1 = _parent1_uv(st)
                u2, v2 = _parent2_uv(st)
                add_sphere(f"P1Dot_{t_idx}", _on_sheet(u1, v1, 0.050), 0.048, mat_p1)
                add_sphere(f"P2Dot_{t_idx}", _on_sheet(u2, v2, 0.050), 0.048, mat_p2)
                add_sphere(f"SynDot_{t_idx}", _on_sheet(*_interp_uv(st, 0.50), 0.054), 0.058, mat_syn)

                for seg_k in range(4):
                    wa = 0.08 + 0.84 * (seg_k / 4.0)
                    wb = 0.08 + 0.84 * ((seg_k + 0.58) / 4.0)
                    rung = [
                        _on_sheet(
                            (1.0 - (wa + (wb - wa) * j / 4.0)) * u1 + (wa + (wb - wa) * j / 4.0) * u2,
                            (1.0 - (wa + (wb - wa) * j / 4.0)) * v1 + (wa + (wb - wa) * j / 4.0) * v2,
                            0.034,
                        )
                        for j in range(5)
                    ]
                    add_tube(f"Rung_{t_idx}_{seg_k}", rung, bevel_depth=0.010, mat=mat_rung, bevel_res=5)

            render_to("generation_3d.png")


    # ---------------------------------------------------------------------------
    # Mode 2: Compact, Uncluttered Vector SVG Composition
    # ---------------------------------------------------------------------------

    def _embed_png_data_uri(path: Path) -> str:
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/png;base64,{b64}"


    def _svg_text(
        x: float,
        y: float,
        content: str,
        *,
        size: float = 8.4,
        color: str,
        anchor: str = "start",
        weight: str = "normal",
        font: str = "DejaVu Sans",
    ) -> str:
        return (
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{font}" font-size="{size:.2f}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{content}</text>'
        )


    def _compose_figure(output_base: Path, asset_dir: Path, dpi: int) -> list[Path]:
        c_ink = _hex(PALETTE["ink"])
        c_slate = _hex(PALETTE["slate"])
        c_div = _hex(PALETTE["divider"])
        c_card = _hex(PALETTE["card_bg"])
        c_blue = _hex(PALETTE["blue"])
        c_navy = _hex(PALETTE["navy"])
        c_orange = _hex(PALETTE["orange"])
        c_orange_t = _hex(PALETTE["orange_text"])
        c_teal_d = _hex(PALETTE["teal_dark"])
        c_purple_d = _hex(PALETTE["purple_dark"])
        c_purple = _hex(PALETTE["purple"])

        els: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{W_PT:.2f}pt" height="{H_PT:.2f}pt" viewBox="0 0 {W_PT:.2f} {H_PT:.2f}">',
            f'<rect x="0" y="0" width="{W_PT:.2f}" height="{H_PT:.2f}" fill="#ffffff"/>',
        ]

        # Single outer rounded panel (same visual weight & border as geotrinity_overview.png)
        ox0, oy0 = MARGIN_X, MARGIN_Y
        ow, oh = W_PT - 2.0 * MARGIN_X, H_PT - 2.0 * MARGIN_Y
        els.append(
            f'<rect x="{ox0:.2f}" y="{oy0:.2f}" width="{ow:.2f}" height="{oh:.2f}" rx="6.5" '
            f'fill="#ffffff" stroke="{c_div}" stroke-width="0.95"/>'
        )

        # Clean single-line panel title
        els.append(
            _svg_text(
                ox0 + 12.0, oy0 + 18.5,
                "Transformer Latent Capabilities",
                size=10.5, color=c_ink, weight="bold",
            )
        )
        els.append(
            _svg_text(
                ox0 + ow - 12.0, oy0 + 18.0,
                'Frozen (<tspan font-style="italic" font-family="DejaVu Serif">f</tspan>'
                '<tspan dy="1.8" font-size="6.0">enc</tspan><tspan dy="-1.8">, </tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">g</tspan>'
                '<tspan dy="1.8" font-size="6.0">dec</tspan><tspan dy="-1.8">) in &#x211D;</tspan>'
                '<tspan dy="-2.8" font-size="6.0" font-style="italic">d</tspan>',
                size=8.0, color=c_slate, anchor="end",
            )
        )

        tile_y0 = oy0 + TITLE_H + 4.0
        tile_h = oh - TITLE_H - 14.0

        tiles = [
            (
                "Generalization",
                "generalization_3d.png",
                c_navy,
                '<tspan font-style="italic" font-family="DejaVu Serif">z</tspan>'
                '<tspan dy="1.8" font-size="6.0">new</tspan><tspan dy="-1.8" dx="1.2">= </tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">f</tspan>'
                '<tspan dy="1.8" font-size="6.0">enc</tspan><tspan dy="-1.8">(</tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">x</tspan>'
                '<tspan dy="1.8" font-size="6.0">new</tspan><tspan dy="-1.8">)</tspan>',
            ),
            (
                "Forecasting",
                "forecasting_3d.png",
                c_orange_t,
                '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0302;</tspan>'
                '<tspan dy="1.8" font-size="6.0" font-style="italic">t+h</tspan>'
                '<tspan dy="-1.8" dx="1.5">&#x2192; </tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">g</tspan>'
                '<tspan dy="1.8" font-size="6.0">dec</tspan><tspan dy="-1.8">(</tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0302;</tspan>'
                '<tspan dy="1.8" font-size="6.0" font-style="italic">t+h</tspan><tspan dy="-1.8">)</tspan>',
            ),
            (
                "Generation",
                "generation_3d.png",
                c_purple_d,
                '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0303;</tspan>'
                '<tspan dx="1.2">= (1&#x2212;</tspan><tspan font-style="italic" font-family="DejaVu Serif">&#x03C9;</tspan>'
                '<tspan>)</tspan><tspan font-style="italic" font-family="DejaVu Serif">z</tspan>'
                '<tspan dy="-2.6" font-size="5.6">(1)</tspan><tspan dy="2.6">+</tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">&#x03C9;</tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">z</tspan>'
                '<tspan dy="-2.6" font-size="5.6">(2)</tspan>'
                '<tspan dy="2.6" dx="1.2">&#x2192; </tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">g</tspan>'
                '<tspan dy="1.8" font-size="6.0">dec</tspan><tspan dy="-1.8">(</tspan>'
                '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0303;</tspan><tspan dy="0">)</tspan>',
            ),
        ]

        def make_projector(ix0: float, iy0: float, iw: float, ih: float):
            def to_svg(pt3d: tuple[float, float, float]) -> tuple[float, float]:
                u, v = _project_ortho(pt3d)
                return (ix0 + u * iw, iy0 + (1.0 - v) * ih)
            return to_svg

        for idx, (label, asset_name, accent_col, formula) in enumerate(tiles):
            tx0 = ox0 + INNER_PAD + idx * (TILE_W + TILE_GAP)
            tcx = tx0 + TILE_W * 0.5

            # Subtle tinted tile background
            els.append(
                f'<rect x="{tx0:.2f}" y="{tile_y0:.2f}" width="{TILE_W:.2f}" height="{tile_h:.2f}" rx="5.5" '
                f'fill="{c_card}" stroke="{c_div}" stroke-width="0.75"/>'
            )
            # Clean centered capability title
            els.append(_svg_text(tcx, tile_y0 + 16.5, label, size=9.2, color=accent_col, anchor="middle", weight="bold"))

            # Centered 3D Blender manifold render
            img_w = TILE_W - 14.0
            img_h = img_w * (RENDER_RES_Y / RENDER_RES_X)  # ~124 pt
            img_x0 = tx0 + 7.0
            img_y0 = tile_y0 + 22.0
            data_uri = _embed_png_data_uri(asset_dir / asset_name)
            els.append(
                f'<image x="{img_x0:.2f}" y="{img_y0:.2f}" width="{img_w:.2f}" height="{img_h:.2f}" '
                f'preserveAspectRatio="xMidYMid meet" xlink:href="{data_uri}"/>'
            )

            to_svg = make_projector(img_x0, img_y0, img_w, img_h)

            # Ultra-minimal inline text labels (zero boxes!)
            if idx == 0:
                x_in, y_in = to_svg(GEN_X_NEW_PT)
                x_zn, y_zn = to_svg(GEN_Z_NEW_PT)
                els.append(
                    _svg_text(
                        x_in + 10.0, y_in + 2.5,
                        '<tspan font-style="italic" font-family="DejaVu Serif">x</tspan><tspan dy="1.8" font-size="5.6">new</tspan>',
                        size=7.8, color=c_orange_t, weight="bold",
                    )
                )
                els.append(
                    _svg_text(
                        x_zn + 12.0, y_zn + 4.5,
                        '<tspan font-style="italic" font-family="DejaVu Serif">z</tspan><tspan dy="1.8" font-size="5.6">new</tspan>',
                        size=7.8, color=c_orange_t, weight="bold",
                    )
                )
                els.append(
                    _svg_text(
                        x_in - 9.0, 0.5 * (y_in + y_zn) + 1.0,
                        '<tspan font-style="italic" font-family="DejaVu Serif">f</tspan><tspan dy="1.8" font-size="5.4">enc</tspan>',
                        size=7.5, color=c_orange_t, anchor="end", weight="bold",
                    )
                )
            elif idx == 1:
                xh, yh = to_svg(FC_HIST_PT)
                xz0, yz0 = to_svg(FC_Z0_PT)
                xe, ye = to_svg(FC_END_PT)
                els.append(_svg_text(xh - 4.0, yh - 10.0, "History", size=7.3, color=c_teal_d, anchor="middle", weight="bold"))
                els.append(
                    _svg_text(
                        xz0 + 2.0, yz0 - 11.5,
                        '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0302;</tspan><tspan dy="1.8" font-size="5.5">0</tspan>',
                        size=7.8, color=c_navy, anchor="middle", weight="bold",
                    )
                )
                els.append(_svg_text(xe - 26.0, ye + 2.0, "Forecast", size=7.3, color=c_orange_t, anchor="end", weight="bold"))
            else:
                x1, y1 = to_svg(SYN_P1_PT)
                x2, y2 = to_svg(SYN_P2_PT)
                xm, ym = to_svg(SYN_MID_PT)
                els.append(
                    _svg_text(
                        x1 - 2.0, y1 - 9.0,
                        '<tspan font-style="italic" font-family="DejaVu Serif">z</tspan><tspan dy="-2.4" font-size="5.4">(1)</tspan>',
                        size=7.8, color=c_navy, anchor="middle", weight="bold",
                    )
                )
                els.append(
                    _svg_text(
                        x2 - 4.0, y2 + 16.0,
                        '<tspan font-style="italic" font-family="DejaVu Serif">z</tspan><tspan dy="-2.4" font-size="5.4">(2)</tspan>',
                        size=7.8, color=c_teal_d, anchor="middle", weight="bold",
                    )
                )
                els.append(
                    _svg_text(
                        xm + 12.0, ym + 4.5,
                        '<tspan font-style="italic" font-family="DejaVu Serif">z&#x0303;</tspan>(<tspan font-style="italic" font-family="DejaVu Serif">&#x03C9;</tspan>)',
                        size=7.8, color=c_purple_d, weight="bold",
                    )
                )

            # Single crisp math line at bottom of tile
            els.append(_svg_text(tcx, tile_y0 + tile_h - 10.0, formula, size=7.8, color=c_ink, anchor="middle"))

        els.append("</svg>")

        output_base.parent.mkdir(parents=True, exist_ok=True)
        asset_dir.mkdir(parents=True, exist_ok=True)
        svg_path = asset_dir / f"{output_base.name}.svg"
        svg_path.write_text("\n".join(els), encoding="utf-8")

        inkscape_bin = shutil.which("inkscape")
        if inkscape_bin is None:
            raise RuntimeError("Inkscape is required to export PDF/PNG from the composed SVG.")

        env = os.environ.copy()
        env.setdefault("XDG_CONFIG_HOME", "/tmp/inkscape_xdg_config")
        env.setdefault("XDG_CACHE_HOME", "/tmp/inkscape_xdg_cache")
        Path(env["XDG_CONFIG_HOME"]).mkdir(parents=True, exist_ok=True)
        Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        for ext, extra in (("pdf", []), ("png", [f"--export-dpi={dpi}"])):
            out_path = output_base.with_suffix(f".{ext}")
            subprocess.run(
                [inkscape_bin, str(svg_path), f"--export-type={ext}", *extra, f"--export-filename={out_path}"],
                check=True,
                env=env,
            )
            written.append(out_path)
        return written


    def _inner_main(argv: list[str]) -> None:
        if "--blender-render" in argv:
            worker_args = list(argv)
            parser = argparse.ArgumentParser(description="Blender worker mode")
            parser.add_argument("--blender-render", action="store_true")
            parser.add_argument("--asset-dir", type=Path, required=True)
            parser.add_argument("--only", nargs="*", default=None)
            parsed = parser.parse_args(worker_args)
            only_set = set(parsed.only) if parsed.only else None
            _run_blender_assets(parsed.asset_dir, only=only_set)
            return

        parser = argparse.ArgumentParser(
            description="Render simplified 3D manifold assets in Blender and compose transformer_capabilities."
        )
        parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output base path (without extension)")
        parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR, help="Directory for rendered 3D PNG assets")
        parser.add_argument(
            "--blender",
            type=str,
            default=shutil.which("blender") or "/usr/bin/blender",
            help="Path to Blender executable",
        )
        parser.add_argument(
            "--skip-blender",
            action="store_true",
            help="Reuse existing Blender PNG assets in --asset-dir if present",
        )
        parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI")
        args = parser.parse_args(argv)

        missing_assets = [name for name in ASSET_FILENAMES if not (args.asset_dir / name).is_file()]
        if not args.skip_blender or missing_assets:
            cmd = [
                args.blender,
                "--background",
                "-noaudio",
                "--python-exit-code",
                "1",
                "--factory-startup",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--figure",
                "transformer-capabilities",
                "--blender-render",
                "--asset-dir",
                str(args.asset_dir),
            ]
            if args.skip_blender and missing_assets:
                cmd.extend(["--only", *missing_assets])
            subprocess.run(cmd, check=True)

        written = _compose_figure(args.output, args.asset_dir, args.dpi)
        for path in written:
            print(f"Generated {path}")


    _inner_main(argv)


def _extract_figure_arg(argv: list[str], default: str) -> tuple[str, list[str]]:
    """Extract optional --figure <name> without failing on figure-specific flags."""
    out = []
    fig = default
    i = 0
    while i < len(argv):
        if argv[i] == "--figure" and i + 1 < len(argv):
            fig = argv[i + 1]
            i += 2
        elif argv[i].startswith("--figure="):
            fig = argv[i].split("=", 1)[1]
            i += 1
        else:
            out.append(argv[i])
            i += 1
    return fig, out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("main", "overview", "transformer-capabilities"), default="main",
                        help="Figure to render: main (MNIST/USPS), overview (GeoTrinity schematic), or transformer-capabilities.")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=123, help="Seed used for qualitative 2D and image panels.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--dpi", type=int, default=450)
    return parser


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        if "--blender-render" in sys.argv and "--" in sys.argv:
            raw_argv = sys.argv[sys.argv.index("--") + 1 :]
        else:
            raw_argv = sys.argv[1:]
    else:
        raw_argv = list(argv)
    figure_name, rest_argv = _extract_figure_arg(raw_argv, default="main")
    if figure_name == "overview":
        _run_overview_cli(rest_argv)
        return
    if figure_name == "transformer-capabilities":
        _run_transformer_capabilities_cli(rest_argv)
        return
    if figure_name != "main":
        raise SystemExit(f"Unknown --figure {figure_name!r}; expected 'main', 'overview', or 'transformer-capabilities'.")
    args = build_parser().parse_args(rest_argv)
    root = Path(args.output)
    calc_dir = root / "figures" / "calc"
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    vis_seed_rows = _read_csv(calc_dir / "vis_2d_seed_metrics.csv")
    vis_summary = _read_csv(calc_dir / "vis_2d_summary.csv")
    diff_seed_rows = _read_csv(calc_dir / "diffusion_space_seed_metrics.csv")
    diff_summary = _read_csv(calc_dir / "diffusion_space_summary.csv")
    latent_seed_rows = _read_csv(calc_dir / "latent_mnist_seed_metrics.csv")
    latent_summary = _read_csv(calc_dir / "latent_mnist_summary.csv")

    apply_publication_style(
        font_size=7,
        overrides={
            "axes.titlesize": 7,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
        },
    )

    # Standard portrait A4 (210 mm x 297 mm)
    fig_w = 210.0 / 25.4
    fig_h = 297.0 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    outer = fig.add_gridspec(
        4,
        1,
        height_ratios=[2.05, 1.05, 1.02, 1.38],
        left=0.085,
        right=0.975,
        top=0.962,
        bottom=0.035,
        hspace=0.32,
    )

    # Row 1 (Panel a): Merged MNIST + USPS 2D visualizations (seed 123) + far-right Digit legend
    _scatter_2d_block(fig, outer[0], root, args.seed, letter="a")

    # Row 2 (Panels b-e): Diffusion-space (4 methods) + 2D (6 methods) global & local metrics (3-seed mean ± SD)
    gs_row3 = outer[1].subgridspec(1, 4, wspace=0.34)
    ax_b = fig.add_subplot(gs_row3[0, 0])
    _plot_2d_metric_panel(
        ax_b,
        diff_seed_rows,
        "geodesic_spearman",
        title="Diffusion geodesic (↑)",
        ylabel="Spearman r (k=30)",
        letter="b",
        methods=DIFFUSION_ORDER,
    )
    _plot_2d_metric_panel(
        fig.add_subplot(gs_row3[0, 1]),
        diff_seed_rows,
        "trustworthiness",
        title="Diffusion trustworthiness (↑)",
        ylabel="Trustworthiness (k=15)",
        letter="c",
        methods=DIFFUSION_ORDER,
    )
    _plot_2d_metric_panel(
        fig.add_subplot(gs_row3[0, 2]),
        vis_seed_rows,
        "continuity",
        title="2D Continuity (↑)",
        ylabel="Continuity (k=15)",
        letter="d",
        methods=VIS_ORDER,
    )
    ax_e = fig.add_subplot(gs_row3[0, 3])
    _plot_2d_metric_panel(
        ax_e,
        vis_seed_rows,
        "trustworthiness",
        title="2D Trustworthiness (↑)",
        ylabel="Trustworthiness (k=15)",
        letter="e",
        methods=VIS_ORDER,
    )
    row2_top = ax_e.get_position().y1
    row2_right = ax_e.get_position().x1
    ds_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#444444", markeredgecolor="#444444", label="MNIST"),
        Line2D([], [], marker="s", linestyle="none", markersize=4.2, markerfacecolor="white", markeredgecolor="#444444", label="USPS"),
    ]
    fig.legend(
        handles=ds_handles,
        ncol=2,
        frameon=False,
        fontsize=6,
        loc="lower right",
        bbox_to_anchor=(row2_right, row2_top + 0.018),
        handletextpad=0.25,
        columnspacing=0.9,
        borderaxespad=0.0,
    )

    # Row 3 (Panels f-i): MNIST latent-space quantitative metrics (3-seed mean ± SD)
    gs_row4 = outer[2].subgridspec(1, 4, wspace=0.34)
    _plot_latent_metric_panel(
        fig.add_subplot(gs_row4[0, 0]),
        latent_seed_rows,
        "geodesic_spearman",
        title="Latent geodesic (↑)",
        ylabel="Spearman r",
        letter="f",
    )
    _plot_latent_metric_panel(
        fig.add_subplot(gs_row4[0, 1]),
        latent_seed_rows,
        "latent_30nn_purity",
        title="Latent 30-NN purity (↑)",
        ylabel="30-NN purity",
        letter="g",
    )
    _plot_latent_metric_panel(
        fig.add_subplot(gs_row4[0, 2]),
        latent_seed_rows,
        "recon_label_accuracy",
        title="Recon label acc (↑)",
        ylabel="Label accuracy",
        letter="h",
    )
    _plot_latent_metric_panel(
        fig.add_subplot(gs_row4[0, 3]),
        latent_seed_rows,
        "interp_same_off_manifold",
        title="Interp. off-manifold (↓)",
        ylabel="PCA-200 distance",
        letter="i",
    )

    # Row 4 (Panels j-k): Qualitative MNIST reconstruction and latent interpolation (seed 123)
    _draw_qualitative_row(fig, outer[3], root, args.seed)

    save_publication_figure(
        fig,
        out_dir / "general_data_main",
        dpi=args.dpi,
        formats=("pdf", "png"),
        bbox_inches=None,
        facecolor="white",
        transparent=False,
        align_rotated_xticks=False,
        close=True,
    )
    _write_notes(out_dir, vis_summary, diff_summary, latent_summary, args.seed, args.seeds)
    print(f"[INFO] Saved general-data main figure to {out_dir / 'general_data_main.png'}", flush=True)


if __name__ == "__main__":
    main()
