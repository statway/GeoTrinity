#!/usr/bin/env python3
"""Generate single merged Supplementary Figure S1 for general-data analysis (MNIST & USPS).

Figure S1 (A4 portrait, 210 x 297 mm):
  - Row 1 (a-c): GeoTrinity out-of-sample parametric 2D test projection (10k test in 0.14 s).
  - Row 2 (d-h): MNIST latent-space metrics & matched `no_structure` ablation (5 key metrics).
  - Row 3 (i-m): High-dimensional diffusion-space comparison across 4 diffusion methods (5 metrics).
  - Row 4 (n-o): Hyperparameter (`neighbor_k`) sensitivity on MNIST and USPS.
  - Row 5 (p-s): Multi-scale evaluation (`k = 10, 20, 30`) sensitivity in diffusion and 2D spaces.
  - Row 6 (t-v): Wall-clock runtime comparison across USPS 2D, MNIST 2D, and MNIST latent models.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "--blender-render" not in sys.argv:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    from geotrinity.report.plotting import apply_publication_style, save_publication_figure

    from general_data_analysis.run_plot_main import (
        DEFAULT_SEEDS,
        DIFFUSION_ORDER,
        LATENT_COLORS,
        LATENT_ORDER,
        OUTPUT_ROOT,
        VIS_COLORS,
        VIS_LABELS,
        VIS_ORDER,
        VIS_SHORT_LABELS,
        _panel_letter,
        _read_csv,
    )
else:
    DEFAULT_SEEDS = (123, 456, 789)
    OUTPUT_ROOT = ROOT / "results/general_data"
    LATENT_COLORS = {"transformer_ae": "#332288", "wormhole": "#CC6677", "geotrinity": "#BB7711"}

SUPP_LATENT_ORDER = ("transformer_ae", "wormhole", "no_structure", "full")
SUPP_LATENT_LABELS = {
    "transformer_ae": "Transf.\nAE",
    "wormhole": "Worm-\nhole",
    "no_structure": "GeoTrinity\n(no str.)",
    "full": "GeoTrinity\n(full)",
}
SUPP_LATENT_TABLE_LABELS = {
    "transformer_ae": "Transformer AE",
    "wormhole": "Wormhole",
    "no_structure": "GeoTrinity (no structure)",
    "full": "GeoTrinity (full)",
}
SUPP_LATENT_COLORS = {
    "transformer_ae": LATENT_COLORS["transformer_ae"],
    "wormhole": LATENT_COLORS["wormhole"],
    "no_structure": "#888888",
    "full": LATENT_COLORS["geotrinity"],
}


def _style() -> None:
    apply_publication_style(
        font_size=6.2,
        overrides={
            "axes.titlesize": 6.4,
            "axes.labelsize": 5.8,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
        },
    )


def _save(fig: plt.Figure, out_dir: Path, name: str, dpi: int = 450) -> None:
    save_publication_figure(
        fig,
        out_dir / name,
        dpi=dpi,
        formats=("pdf", "png"),
        bbox_inches=None,
        facecolor="white",
        transparent=False,
        align_rotated_xticks=False,
        close=True,
    )


def _load_all_latent_metrics(root: Path, seeds: list[int]) -> list[dict]:
    rows: list[dict] = []
    base = root / "mnist"
    for method in SUPP_LATENT_ORDER:
        for seed in seeds:
            mpath = base / method / str(seed) / "metrics.json"
            if not mpath.is_file():
                raise FileNotFoundError(f"Missing MNIST latent metrics: {mpath}")
            rep = json.loads(mpath.read_text(encoding="utf-8"))
            cls_raw = rep.get("latent_classification", {}).get("raw", {})
            nb_lat = rep.get("test_neighbourhood", {}).get("latent", {})
            rows.append(
                {
                    "method": method,
                    "seed": int(seed),
                    "geodesic_spearman": rep.get("geodesic_test_distance", {}).get("spearman"),
                    "linear_accuracy": cls_raw.get("linear", {}).get("accuracy"),
                    "mlp_accuracy": rep.get("frozen_mlp", {}).get("accuracy"),
                    "latent_30nn_purity": nb_lat.get("neighbour_purity"),
                    "latent_30nn_acc": nb_lat.get("accuracy_30nn"),
                    "test_ssim": rep.get("test_ssim"),
                    "feature_fid": rep.get("mnist_feature_frechet", {}).get("distance"),
                    "recon_label_accuracy": rep.get("reconstruction_label_accuracy"),
                    "recon_nmse": rep.get("test_reconstruction_nmse"),
                    "interp_same_off_manifold": rep.get("interpolation_same", {}).get("off_manifold_distance"),
                    "interp_same_step_cv": rep.get("interpolation_same", {}).get("step_cv"),
                    "interp_same_class_ret": rep.get("interpolation_same", {}).get("same_class_retention"),
                }
            )
    return rows


def plot_s1_merged(root: Path, out_dir: Path, seed: int, seeds: list[int], dpi: int) -> tuple[list[dict], list[dict]]:
    """Merged Figure S1 (A4 portrait, a-v): latent ablation, OOS projection, runtime, diffusion space, and sensitivity."""
    rows = _load_all_latent_metrics(root, seeds)
    calc = root / "figures" / "calc"
    rt_rows = _read_csv(calc / "runtime_comparison.csv")
    seed_rows = _read_csv(calc / "diffusion_space_seed_metrics.csv")
    summary_rows = _read_csv(calc / "diffusion_space_summary.csv")
    nk_rows = _read_csv(calc / "neighbor_k_sensitivity.csv")
    ms_rows = _read_csv(calc / "multiscale_k_sensitivity.csv")
    _style()

    fig = plt.figure(figsize=(210.0 / 25.4, 297.0 / 25.4), facecolor="white")
    outer = fig.add_gridspec(
        6,
        1,
        height_ratios=[1.24, 0.88, 0.90, 0.88, 0.90, 0.86],
        left=0.068,
        right=0.985,
        top=0.978,
        bottom=0.036,
        hspace=0.44,
    )

    # Row 1 (Panels a-c): Out-of-sample parametric 2D test projection
    r1_outer = outer[0].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.02)
    r1_gs = r1_outer[0, 0].subgridspec(1, 3, wspace=0.08)

    with np.load(root / "mnist/shared" / str(seed) / "data.npz") as d:
        train_labels = np.asarray(d["train_labels"], dtype=np.int64)
        test_labels = np.asarray(d["test_labels"], dtype=np.int64)
    with np.load(root / "mnist/full" / str(seed) / "layouts.npz") as lay:
        diff_xy = np.asarray(lay["diffusion"], dtype=np.float32)
        train_xy = np.asarray(lay["train"], dtype=np.float32)
        test_xy = np.asarray(lay["test"], dtype=np.float32)

    sub_tr = np.sort(np.random.default_rng(123).choice(len(train_labels), size=20000, replace=False))
    specs = [
        (0, "a", "Diffusion LMDS (train, 60k)", diff_xy[sub_tr], train_labels[sub_tr], None),
        (1, "b", "Latent LMDS (train, 60k)", train_xy[sub_tr], train_labels[sub_tr], None),
        (2, "c", "Out-of-sample test (10k in 0.14 s)", test_xy, test_labels, train_xy[sub_tr]),
    ]
    for col, letter, title, xy, lbl, bg in specs:
        ax = fig.add_subplot(r1_gs[0, col])
        ref_xy = bg if bg is not None else xy
        lo, hi = np.percentile(ref_xy, 0.2, axis=0), np.percentile(ref_xy, 99.8, axis=0)
        pad = np.maximum(hi - lo, 1e-6) * 0.06
        if bg is not None:
            ax.scatter(bg[:, 0], bg[:, 1], c="#dddddd", s=0.5, alpha=0.45, linewidths=0, rasterized=True)
        ax.scatter(xy[:, 0], xy[:, 1], c=lbl, cmap="tab10", vmin=0, vmax=9, s=0.8, alpha=0.8, linewidths=0, rasterized=True)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.45)
            sp.set_color("#cccccc")
        ax.set_title(title, fontsize=6.4, pad=2.5)
        _panel_letter(ax, letter, x=-0.08, y=1.06)

    leg_ax = fig.add_subplot(r1_outer[0, 1])
    leg_ax.axis("off")
    cmap = plt.get_cmap("tab10")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=3.6, markerfacecolor=cmap(d / 9.0), markeredgecolor="none", label=str(d))
        for d in range(10)
    ]
    leg_ax.legend(
        handles=handles,
        title="Digit",
        title_fontsize=5.8,
        fontsize=5.4,
        ncol=1,
        frameon=False,
        loc="center left",
        handletextpad=0.22,
        labelspacing=0.22,
        borderaxespad=0.0,
    )

    # Row 2 (Panels d-h): 5 key MNIST latent metrics + matched no_structure ablation
    panels_r2 = [
        ("linear_accuracy", "Linear probe acc (↑)", "Test accuracy", "d", False),
        ("mlp_accuracy", "Frozen MLP acc (↑)", "Test accuracy", "e", False),
        ("latent_30nn_purity", "Latent 30-NN purity (↑)", "30-NN purity", "f", False),
        ("feature_fid", "Feature Fréchet dist. (↓)", "CNN Fréchet (log)", "g", True),
        ("interp_same_off_manifold", "Interp. off-manifold (↓)", "PCA-200 distance", "h", False),
    ]

    gs_row = outer[1].subgridspec(1, 5, wspace=0.44)
    for col_idx, (metric, title, ylabel, letter, use_log) in enumerate(panels_r2):
        ax = fig.add_subplot(gs_row[0, col_idx])
        all_vals = []
        for mi, method in enumerate(SUPP_LATENT_ORDER):
            vals = [float(r[metric]) for r in rows if r["method"] == method and r.get(metric) is not None]
            if not vals:
                continue
            all_vals.extend(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            color = SUPP_LATENT_COLORS[method]
            if sd > 0 and not use_log:
                ax.plot([mi, mi], [mean - sd, mean + sd], color=color, lw=0.9, zorder=2)
            elif sd > 0 and use_log:
                ax.plot([mi, mi], [max(mean - sd, 1e-3), mean + sd], color=color, lw=0.9, zorder=2)
            ax.scatter([mi] * len(vals), vals, color=color, s=7, alpha=0.55, zorder=3)
            ax.scatter(mi, mean, color=color, s=18, zorder=4)
        ax.set_xticks(range(len(SUPP_LATENT_ORDER)), [SUPP_LATENT_LABELS[m] for m in SUPP_LATENT_ORDER], fontsize=4.6)
        ax.set_title(title, fontsize=6.0, pad=2.5)
        ax.set_ylabel(ylabel, fontsize=5.4)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        if use_log:
            ax.set_yscale("log")
        elif all_vals:
            lo, hi = min(all_vals), max(all_vals)
            span = hi - lo
            pad = max(span * 0.16, 0.008 if hi > 0.9 and span < 0.08 else 0.02)
            y_lo = max(0.0, lo - pad) if lo >= 0 else lo - pad
            y_hi = min(1.005, hi + pad) if hi <= 1.0 and hi > 0.95 else (min(1.03, hi + pad) if hi <= 1.0 else hi + pad)
            ax.set_ylim(y_lo, y_hi)
        _panel_letter(ax, letter, x=-0.28, y=1.08)

    # Row 3 (Panels i-m): High-dimensional diffusion-space comparison (5 orthogonal metrics, 1x5) + far-right legend
    diff_panels = [
        ("geodesic_spearman", "Global geodesic (↑)", "Spearman r (k=30)", "i"),
        ("geodesic_spearman_same", "Within-class geodesic (↑)", "Spearman r (same)", "j"),
        ("trustworthiness", "Trustworthiness (↑)", "Trust. (k=15)", "k"),
        ("knn_recall_k10", "Local 10-NN recall (↑)", "10-NN overlap", "l"),
        ("class_purity_k10", "Local 10-NN purity (↑)", "10-NN purity", "m"),
    ]
    datasets = ("mnist", "usps")
    markers = {"mnist": "o", "usps": "s"}
    offsets = {"mnist": -0.17, "usps": 0.17}
    r3_outer = outer[2].subgridspec(1, 2, width_ratios=[1.0, 0.072], wspace=0.02)
    r3_gs = r3_outer[0, 0].subgridspec(1, 5, wspace=0.44)
    for col_idx, (metric, title, ylabel, letter) in enumerate(diff_panels):
        ax = fig.add_subplot(r3_gs[0, col_idx])
        all_vals = []
        for mi, method in enumerate(DIFFUSION_ORDER):
            color = VIS_COLORS[method]
            for ds in datasets:
                vals = [float(r[metric]) for r in seed_rows if r["dataset"] == ds and r["method"] == method]
                if not vals:
                    continue
                all_vals.extend(vals)
                mean = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                pos = mi + offsets[ds]
                face = color if ds == "mnist" else "white"
                if sd > 0:
                    ax.plot([pos, pos], [mean - sd, mean + sd], color=color, lw=0.9, zorder=2)
                ax.scatter([pos] * len(vals), vals, edgecolors=color, facecolors=face, marker=markers[ds], s=6.5, alpha=0.55, linewidths=0.55, zorder=3)
                ax.scatter(pos, mean, edgecolors=color, facecolors=face, marker=markers[ds], s=18, linewidths=0.85, zorder=4)
        ax.set_xticks(range(len(DIFFUSION_ORDER)), [VIS_SHORT_LABELS[m] for m in DIFFUSION_ORDER], fontsize=4.5)
        ax.set_title(title, fontsize=5.9, pad=2.5)
        ax.set_ylabel(ylabel, fontsize=5.3)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            span = hi - lo
            pad = max(span * 0.14, 0.004 if hi > 0.95 and span < 0.05 else 0.025)
            y_lo = max(0.0, lo - pad) if lo >= 0 else lo - pad
            y_hi = min(1.005, hi + pad) if hi <= 1.0 and hi > 0.95 else (min(1.03, hi + pad) if hi <= 1.0 else hi + pad)
            ax.set_ylim(y_lo, y_hi)
        _panel_letter(ax, letter, x=-0.30, y=1.08)

    r3_leg_ax = fig.add_subplot(r3_outer[0, 1])
    r3_leg_ax.axis("off")
    handles_ds = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.0, markerfacecolor="#444444", markeredgecolor="#444444", label="MNIST"),
        Line2D([], [], marker="s", linestyle="none", markersize=4.0, markerfacecolor="white", markeredgecolor="#444444", label="USPS"),
    ]
    r3_leg_ax.legend(
        handles=handles_ds,
        frameon=False,
        fontsize=5.2,
        loc="center left",
        handletextpad=0.25,
        labelspacing=0.45,
        borderaxespad=0.0,
    )

    # Row 4 (Panels n-o): neighbor_k sweep on MNIST and USPS + far-right legend
    r4_outer = outer[3].subgridspec(1, 2, width_ratios=[1.0, 0.105], wspace=0.025)
    r4_gs = r4_outer[0, 0].subgridspec(1, 2, wspace=0.20)
    metric_styles = [
        ("geodesic_spearman", "Geodesic\nSpearman r", "#D55E00", "o"),
        ("trustworthiness", "Trust.\n(k=15)", "#0072B2", "s"),
        ("class_purity_k10", "10-NN\nPurity", "#009E73", "^"),
    ]
    for col, (ds, letter, chosen_k, title) in enumerate([
        ("mnist", "n", 6, "MNIST neighbor_k sensitivity (landmarks=3000)"),
        ("usps", "o", 30, "USPS neighbor_k sensitivity (full-sample)"),
    ]):
        ax = fig.add_subplot(r4_gs[0, col])
        sub = sorted([r for r in nk_rows if r["dataset"] == ds], key=lambda r: int(r["neighbor_k"]))
        ks = [int(r["neighbor_k"]) for r in sub]
        for key, lbl, color, mk in metric_styles:
            ys = [float(r[key]) for r in sub]
            ax.plot(ks, ys, marker=mk, color=color, lw=1.0, markersize=3.2, label=lbl)
        ax.axvline(chosen_k, color="#666666", linestyle="--", lw=0.75, alpha=0.8)
        ax.text(chosen_k + (0.45 if ds == "mnist" else 1.2), 0.50 if ds == "mnist" else 0.42, f"selected k={chosen_k}", fontsize=5.2, color="#444444")
        ax.set_xlabel("GeoTrinity neighbor_k", fontsize=5.6)
        ax.set_ylabel("Score", fontsize=5.6)
        ax.set_ylim(0.35, 1.0)
        ax.set_title(title, fontsize=6.4, pad=2.5)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        _panel_letter(ax, letter, x=-0.12, y=1.08)

    r4_leg_ax = fig.add_subplot(r4_outer[0, 1])
    r4_leg_ax.axis("off")
    r4_handles = [
        Line2D([], [], color=color, marker=mk, lw=1.1, markersize=3.4, label=lbl)
        for _, lbl, color, mk in metric_styles
    ]
    r4_leg_ax.legend(
        handles=r4_handles,
        frameon=False,
        fontsize=5.0,
        loc="center left",
        handlelength=1.2,
        handletextpad=0.3,
        labelspacing=0.6,
        borderaxespad=0.0,
    )

    # Row 5 (Panels p-s): Multi-scale evaluation k = 10, 20, 30 sensitivity + far-right legend
    r5_outer = outer[4].subgridspec(1, 2, width_ratios=[1.0, 0.095], wspace=0.025)
    r5_gs = r5_outer[0, 0].subgridspec(1, 4, wspace=0.35)
    k_vals = [10, 20, 30]
    ms_specs = [
        (0, "p", "diffusion", "trustworthiness", "Diffusion trustworthiness", "Trustworthiness", DIFFUSION_ORDER),
        (1, "q", "diffusion", "knn_recall", "Diffusion kNN recall", "kNN overlap", DIFFUSION_ORDER),
        (2, "r", "2d", "continuity", "2D Continuity", "Continuity", VIS_ORDER),
        (3, "s", "2d", "trustworthiness", "2D Trustworthiness", "Trustworthiness", VIS_ORDER),
    ]
    for col, letter, space, metric, title, ylabel, methods in ms_specs:
        ax = fig.add_subplot(r5_gs[0, col])
        for m in methods:
            color = VIS_COLORS[m]
            for ds, ls, mk in (("mnist", "-", "o"), ("usps", "--", "s")):
                means = []
                for k in k_vals:
                    vals = [
                        float(r[metric])
                        for r in ms_rows
                        if r["dataset"] == ds and r["space"] == space and r["method"] == m and int(r["k"]) == k
                    ]
                    means.append(float(np.mean(vals)))
                face = color if ds == "mnist" else "white"
                ax.plot(k_vals, means, linestyle=ls, marker=mk, color=color, markerfacecolor=face, lw=0.95, markersize=3.0)
        ax.set_xticks(k_vals)
        ax.set_xlabel("Evaluation k", fontsize=5.5)
        ax.set_ylabel(ylabel, fontsize=5.4)
        ax.set_title(title, fontsize=6.0, pad=2.5)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        _panel_letter(ax, letter, x=-0.26, y=1.08)

    ms_leg_ax = fig.add_subplot(r5_outer[0, 1])
    ms_leg_ax.axis("off")
    vis_leg_labels = {
        "tsne": "t-SNE",
        "umap": "UMAP",
        "diffusion_maps": "Diff. Maps",
        "phate": "PHATE",
        "dtne": "DTNE",
        "geotrinity": "GeoTrinity",
    }
    method_handles = [
        Line2D([], [], color=VIS_COLORS[m], lw=1.3, label=vis_leg_labels[m]) for m in VIS_ORDER
    ] + [
        Line2D([], [], color="#444444", linestyle="-", marker="o", markersize=3.0, markerfacecolor="#444444", lw=0.95, label="MNIST"),
        Line2D([], [], color="#444444", linestyle="--", marker="s", markersize=3.0, markerfacecolor="white", lw=0.95, label="USPS"),
    ]
    ms_leg_ax.legend(
        handles=method_handles,
        ncol=1,
        frameon=False,
        fontsize=5.0,
        loc="center left",
        handlelength=1.2,
        handletextpad=0.3,
        labelspacing=0.30,
        borderaxespad=0.0,
    )

    # Row 6 (Panels t-v): Wall-clock runtime comparison
    r6_gs = outer[5].subgridspec(1, 3, wspace=0.28)

    # t: USPS 2D runtime
    ax_t = fig.add_subplot(r6_gs[0, 0])
    for mi, m in enumerate(VIS_ORDER):
        vals = [float(r["seconds"]) for r in rt_rows if r["dataset"] == "usps" and r["method"] == m]
        if not vals:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax_t.bar(mi, mean, width=0.58, color=VIS_COLORS[m], alpha=0.82, edgecolor="none")
        if sd > 0:
            ax_t.errorbar(mi, mean, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.8)
    ax_t.set_xticks(range(len(VIS_ORDER)), [VIS_SHORT_LABELS[m] for m in VIS_ORDER], fontsize=5.0)
    ax_t.set_ylabel("Wall-clock time (s)", fontsize=5.6)
    ax_t.set_title("USPS 2D fit time (7.3k)", fontsize=6.4, pad=2.5)
    ax_t.grid(axis="y", alpha=0.2, linewidth=0.5)
    _panel_letter(ax_t, "t", x=-0.18, y=1.08)

    # u: MNIST 2D runtime
    ax_u = fig.add_subplot(r6_gs[0, 1])
    for mi, m in enumerate(VIS_ORDER):
        vals = [float(r["seconds"]) for r in rt_rows if r["dataset"] == "mnist" and r["category"] == "2d" and r["method"] == m]
        if not vals:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax_u.bar(mi, mean, width=0.58, color=VIS_COLORS[m], alpha=0.82, edgecolor="none")
        if sd > 0:
            ax_u.errorbar(mi, mean, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.8)
    ax_u.set_xticks(range(len(VIS_ORDER)), [VIS_SHORT_LABELS[m] for m in VIS_ORDER], fontsize=5.0)
    ax_u.set_ylabel("Wall-clock time (s)", fontsize=5.6)
    ax_u.set_title("MNIST 2D fit time (60k)", fontsize=6.4, pad=2.5)
    ax_u.grid(axis="y", alpha=0.2, linewidth=0.5)
    _panel_letter(ax_u, "u", x=-0.18, y=1.08)

    # v: MNIST generative/latent model training time (minutes)
    ax_v = fig.add_subplot(r6_gs[0, 2])
    lat_m = LATENT_ORDER
    lat_lbl = {"transformer_ae": "Transf.\nAE", "wormhole": "Worm-\nhole", "geotrinity": "GeoTrinity\n(full)"}
    lat_col = LATENT_COLORS
    for mi, m in enumerate(lat_m):
        vals = [
            float(r["seconds"]) / 60.0
            for r in rt_rows
            if r["dataset"] == "mnist" and r["method"] == m and r["category"] in ("latent", "full_pipeline")
        ]
        if not vals:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax_v.bar(mi, mean, width=0.52, color=lat_col[m], alpha=0.82, edgecolor="none")
        if sd > 0:
            ax_v.errorbar(mi, mean, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.8)
    ax_v.set_xticks(range(len(lat_m)), [lat_lbl[m] for m in lat_m], fontsize=5.2)
    ax_v.set_ylabel("Training time (min)", fontsize=5.6)
    ax_v.set_title("MNIST latent model time (GPU)", fontsize=6.4, pad=2.5)
    ax_v.grid(axis="y", alpha=0.2, linewidth=0.5)
    _panel_letter(ax_v, "v", x=-0.18, y=1.08)

    _save(fig, out_dir, "general_data_supp_S1", dpi=dpi)
    print(f"[INFO] Saved merged {out_dir / 'general_data_supp_S1.png'}", flush=True)
    return rows, summary_rows


def write_supp_markdown(out_dir: Path, latent_rows: list[dict], diff_summary: list[dict], seeds: list[int]) -> None:
    def stat_str(vals: list[float]) -> str:
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return f"{m:.4f} ± {s:.4f}"

    lines = [
        "# General-Data Supplementary Figures & Tables / 通用数据附图与附表",
        "",
        "## Figures",
        "",
        "- **Figure S1**: [PDF](general_data_supp_S1.pdf) · [PNG](general_data_supp_S1.png) — Merged A4 supplementary figure: out-of-sample parametric 2D test projection (**a–c**), MNIST latent-space metrics & matched `no_structure` ablation (**d–h**), high-dimensional diffusion-space comparison across five orthogonal metrics (**i–m**), hyperparameter `neighbor_k` sensitivity (**n–o**), multi-scale evaluation `k = 10, 20, 30` sensitivity (**p–s**), and wall-clock runtime comparison (**t–v**).",
        "",
        "---",
        "",
        "## English",
        "",
        "### Supplementary Table S1: Comprehensive MNIST Latent Comparison & Matched Ablation (Mean ± SD across seeds "
        + ", ".join(map(str, seeds))
        + ")",
        "",
        "| Method | Geodesic Spearman (↑) | Linear Acc (↑) | MLP Acc (↑) | 30-NN Purity (↑) | Test SSIM (↑) | Feature Fréchet (↓) | Recon Label Acc (↑) | Off-Manifold Dist (↓) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in SUPP_LATENT_ORDER:
        sub = [r for r in latent_rows if r["method"] == method]
        cols = [
            "geodesic_spearman",
            "linear_accuracy",
            "mlp_accuracy",
            "latent_30nn_purity",
            "test_ssim",
            "feature_fid",
            "recon_label_accuracy",
            "interp_same_off_manifold",
        ]
        cells = [stat_str([float(r[c]) for r in sub if r.get(c) is not None]) for c in cols]
        lines.append(f"| {SUPP_LATENT_TABLE_LABELS[method]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Supplementary Figure Legends",
        "",
        "- **Figure S1 (Out-of-sample projection, latent-space ablation, diffusion-space fidelity, sensitivity analysis, and runtime)**: **a–c**, GeoTrinity's MNIST diffusion LMDS layout, latent training LMDS layout, and parametric 2D projection of all 10,000 held-out test images (`0.14 s` inference) overlaid on the training manifold. **d–h**, Quantitative MNIST latent-space comparison across three seeds (`123, 456, 789`) for `Transformer AE`, `Wasserstein Wormhole`, `GeoTrinity (no structure)` (matched architecture and initialization with `structure_weight = 0`), and `GeoTrinity (full)` (complete 8-metric table in Supplementary Table S1). Adding the diffusion geometric structure loss boosts linear probe accuracy (`0.9101 → 0.9726`), frozen MLP accuracy (`0.9765 → 0.9817`), and 30-NN purity (`0.9250 → 0.9615`), while lowering off-manifold interpolation distance (`3.8457 → 3.8077`) and preserving low CNN Feature Fréchet distance (`0.93` vs Wormhole `89.68`). **i–m**, Direct comparison of `Diffusion Maps`, `PHATE`, `DTNE`, and `GeoTrinity` in their native high-dimensional diffusion spaces on MNIST (filled circles) and USPS (open squares) across five orthogonal global and local metrics (all-pair geodesic Spearman, within-class geodesic Spearman, Trustworthiness `k=15`, 10-NN recall, and 10-NN class purity). **n–o**, Smooth trade-off between global geodesic Spearman correlation and local class purity as `neighbor_k` varies on MNIST (`k=4..20`, selected `k=6`) and USPS (`k=5..60`, selected `k=30`). **p–s**, Multi-scale evaluation across `k = 10, 20, 30` confirming that method rankings in both diffusion space and 2D space remain stable across neighborhood scales. **t–v**, Wall-clock runtime comparison for USPS 2D fits (`7.3k`), MNIST 2D fits (`60k`, including GeoTrinity diffusion + 2D LMDS), and MNIST GPU latent model training.",
        "",
        "---",
        "",
        "## 中文",
        "",
        "### 附图说明",
        "",
        "- **附图 S1（分布外参数化投影、MNIST 隐空间消融、高维扩散空间保真度、敏感性分析与计算耗时）**：**a–c** 展示 GeoTrinity 的 MNIST 扩散空间 2D 布局、隐空间训练集 2D 布局及 10,000 张留出测试样本的参数化 2D 投影（推理仅耗时 `0.14 s`）。**d–h** 在 3 个随机种子（`123, 456, 789`）上精选 5 项核心指标对比 `Transformer AE`、`Wasserstein Wormhole`、`GeoTrinity (no structure)`（同架构同初始化，仅关闭扩散几何约束 `structure_weight = 0`）与完整版 `GeoTrinity (full)`（完整 8 项指标见附表 S1）。引入扩散几何约束后，线性探针准确率由 `0.9101` 跃升至 `0.9726`、冻结 MLP 准确率升至 `0.9817`、30-NN 邻域纯度由 `0.9250` 升至 `0.9615`、插值离流形距离降至全场最低（`3.8077`），同时保持极低的 CNN Feature Fréchet 距离（`0.93` vs Wormhole `89.68`）。**i–m** 在 MNIST（实心圆）与 USPS（空心方）上直接对比 4 种扩散算法（Diffusion Maps、PHATE、DTNE、GeoTrinity）在原生高维扩散空间中的 5 项正交指标（全局测地 Spearman、同类内部测地 Spearman、局部 Trustworthiness `k=15`、10-NN 召回率与 10-NN 类别纯度）。**n–o** 展示 MNIST（`k=4..20`，选用 `k=6`）与 USPS（`k=5..60`，选用 `k=30`）随 `neighbor_k` 变化的平滑权衡曲线。**p–s** 验证在 `k = 10, 20, 30` 不同评估近邻尺度下，扩散空间与 2D 空间各方法的排序结论均保持高度一致。**t–v** 对比各方法在 USPS 2D、MNIST 2D（含 GeoTrinity 纯扩散 + 2D LMDS 阶段）与 MNIST GPU 隐空间训练中的实际运行耗时。",
        "",
    ]
    (out_dir / "general_data_supp.md").write_text("\n".join(lines), encoding="utf-8")



def _run_tetrahedron_cli(argv: list[str]) -> None:
    """Consolidated runner from plot_tetrahedron_projection.py."""


    import argparse
    import math
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    # Canvas dimensions in typographic points (pt)
    W_PT = 684.0
    H_PT = 336.0
    MARGIN_X = 10.0
    MARGIN_Y = 10.0
    PANEL_GAP = 10.0
    PANEL_A_W = 352.0
    PANEL_B_W = W_PT - 2.0 * MARGIN_X - PANEL_GAP - PANEL_A_W
    PANEL_H = H_PT - 2.0 * MARGIN_Y

    ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_OUTPUT = ROOT / "results/overview/tetrahedron_projection"
    DEFAULT_ASSET_DIR = ROOT / "results/overview/tetrahedron_projection_assets"
    ASSET_FILENAME = "tetrahedron_projection_3d.png"

    # Shared 3D geometry & orthographic camera (used by both Blender and Matplotlib)
    TETRA_SCALE = 1.24
    TETRA_CENTER_Z = 1.08      # centroid height above the z = 0 projection plane
    TETRA_THETA0_DEG = -152.0  # base azimuth for maximal horizontal ray separation
    TETRA_TILT_X_DEG = 0.0     # upright orientation (apex straight up)
    TETRA_TILT_Y_DEG = 0.0
    PLANE_HALF = 1.48          # half-width of the 2D projection plane (fits cleanly in frame)

    CAM_LOC = (2.60, -4.90, 2.75)
    CAM_TARGET = (0.0, -0.02, 0.78)
    CAM_ORTHO_SCALE = 4.25
    RENDER_RES_X = 1440
    RENDER_RES_Y = 1140

    # Shared palette (sRGB 0..1, consistent with plot_geotrinity_overview.py)
    PALETTE = {
        "ink": (0.078, 0.125, 0.200),
        "slate": (0.278, 0.333, 0.412),
        "muted": (0.520, 0.575, 0.650),
        "divider": (0.796, 0.835, 0.882),
        "card_bg": (0.973, 0.980, 0.988),
        "plane_fill": (0.865, 0.905, 0.955),
        "plane_grid": (0.640, 0.715, 0.805),
        "blue": (0.235, 0.455, 0.695),
        "blue_light": (0.690, 0.805, 0.925),
        "blue_bg": (0.955, 0.975, 0.996),
        "navy": (0.118, 0.275, 0.439),
        "teal": (0.160, 0.525, 0.470),
        "teal_dark": (0.078, 0.341, 0.302),
        "teal_bg": (0.945, 0.984, 0.973),
        "purple": (0.395, 0.355, 0.585),
        "purple_dark": (0.243, 0.192, 0.451),
        "purple_frame": (0.745, 0.715, 0.875),
        "purple_bg": (0.968, 0.962, 0.992),
        "ochre": (0.580, 0.455, 0.285),
        "white": (1.000, 1.000, 1.000),
    }


    def _tetra_vertices_world() -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
        """Return 3D world coordinates of the tilted regular tetrahedron and its 2D projection.

        Unit-edge regular tetrahedron centered at the origin, tilted by (TETRA_TILT_X_DEG,
        TETRA_TILT_Y_DEG), scaled by TETRA_SCALE, and lifted to z = TETRA_CENTER_Z.
        """
        r_unit = 1.0 / math.sqrt(3.0)
        h_unit = math.sqrt(2.0 / 3.0)

        raw_pts: list[tuple[float, float, float]] = []
        for k in range(3):
            ang = math.radians(TETRA_THETA0_DEG + 120.0 * k)
            raw_pts.append((r_unit * math.cos(ang), r_unit * math.sin(ang), 0.0))
        raw_pts.append((0.0, 0.0, h_unit))

        # Center at centroid before applying 3D tilt
        cx = sum(p[0] for p in raw_pts) / 4.0
        cy = sum(p[1] for p in raw_pts) / 4.0
        cz = sum(p[2] for p in raw_pts) / 4.0

        rx = math.radians(TETRA_TILT_X_DEG)
        ry = math.radians(TETRA_TILT_Y_DEG)
        cos_x, sin_x = math.cos(rx), math.sin(rx)
        cos_y, sin_y = math.cos(ry), math.sin(ry)

        verts_3d: list[tuple[float, float, float]] = []
        for px, py, pz in raw_pts:
            x0, y0, z0 = px - cx, py - cy, pz - cz
            # Rotate around X then Y
            y1 = y0 * cos_x - z0 * sin_x
            z1 = y0 * sin_x + z0 * cos_x
            x2 = x0 * cos_y + z1 * sin_y
            z2 = -x0 * sin_y + z1 * cos_y
            verts_3d.append((x2 * TETRA_SCALE, y1 * TETRA_SCALE, z2 * TETRA_SCALE + TETRA_CENTER_Z))

        verts_2d = [(x, y, 0.0) for (x, y, _) in verts_3d]
        return verts_3d, verts_2d


    def _project_ortho(pt: tuple[float, float, float]) -> tuple[float, float]:
        """Project a 3D world point to normalized Blender ortho image coordinates (u, v) in [0, 1]^2."""
        fx = CAM_TARGET[0] - CAM_LOC[0]
        fy = CAM_TARGET[1] - CAM_LOC[1]
        fz = CAM_TARGET[2] - CAM_LOC[2]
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

        dx = pt[0] - CAM_TARGET[0]
        dy = pt[1] - CAM_TARGET[1]
        dz = pt[2] - CAM_TARGET[2]

        span_x = CAM_ORTHO_SCALE
        span_y = CAM_ORTHO_SCALE * (RENDER_RES_Y / RENDER_RES_X)
        u = 0.5 + (dx * rx + dy * ry + dz * rz) / span_x
        v = 0.5 + (dx * ux + dy * uy + dz * uz) / span_y
        return (u, v)


    # ---------------------------------------------------------------------------
    # Mode 1: Blender Cycles 3D Asset Renderer
    # ---------------------------------------------------------------------------

    def _srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float, float]:
        """Convert sRGB (0..1) triplet to linear RGBA for Cycles."""
        return (rgb[0] ** 2.2, rgb[1] ** 2.2, rgb[2] ** 2.2, 1.0)


    def _run_blender_render(asset_dir: Path) -> None:
        """Render the 3D regular tetrahedron and its 2D orthogonal projection in Blender Cycles."""
        import bpy
        from mathutils import Vector

        asset_dir.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene

        # Configure Cycles CPU headless rendering
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 64
        try:
            scene.cycles.use_denoising = True
        except Exception:
            scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 8
        scene.cycles.transparent_max_bounces = 12
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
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

        # Neutral bright studio ambient world
        if scene.world is None:
            scene.world = bpy.data.worlds.new("StudioWorld")
        if scene.world.node_tree is None:
            scene.world.use_nodes = True
        bg_node = scene.world.node_tree.nodes.get("Background")
        if bg_node is not None:
            bg_node.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)
            bg_node.inputs["Strength"].default_value = 0.60

        # Clear default scene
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

        def make_translucent_material(
            name: str,
            srgb: tuple[float, float, float],
            *,
            alpha: float = 0.24,
            roughness: float = 0.24,
            coat: float = 0.50,
            emission_strength: float = 0.05,
        ):
            mat = make_satin_material(
                name,
                srgb,
                roughness=roughness,
                coat=coat,
                emission_strength=emission_strength,
            )
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Alpha"].default_value = alpha
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.65
            return mat

        def add_sphere(name: str, loc: tuple[float, float, float], radius: float, mat) -> None:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=36, ring_count=20, radius=radius, location=loc
            )
            obj = bpy.context.active_object
            obj.name = name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def add_cylinder_segment(
            name: str,
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            radius: float,
            mat,
            *,
            vertices: int = 24,
        ) -> None:
            v0 = Vector(p0)
            v1 = Vector(p1)
            vec = v1 - v0
            length = vec.length
            if length < 1e-6:
                return
            center = (v0 + v1) * 0.5
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=vertices, radius=radius, depth=length, location=center
            )
            obj = bpy.context.active_object
            obj.name = name
            obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(mat)

        def add_dashed_segment(
            name_prefix: str,
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            radius: float,
            mat,
            *,
            dash_len: float = 0.075,
            gap_len: float = 0.055,
        ) -> None:
            v0 = Vector(p0)
            v1 = Vector(p1)
            vec = v1 - v0
            total = vec.length
            if total < 1e-6:
                return
            direction = vec / total
            pos = 0.06  # small clearance from endpoint spheres
            end_pos = max(pos, total - 0.05)
            idx = 0
            while pos < end_pos:
                seg_end = min(pos + dash_len, end_pos)
                if seg_end - pos > 0.015:
                    a = v0 + direction * pos
                    b = v0 + direction * seg_end
                    add_cylinder_segment(f"{name_prefix}_{idx}", tuple(a), tuple(b), radius, mat, vertices=16)
                    idx += 1
                pos += dash_len + gap_len

        # Camera & studio lights
        cam_data = bpy.data.cameras.new("OrthoCam")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = CAM_ORTHO_SCALE
        cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
        scene.collection.objects.link(cam_obj)
        aim_at(cam_obj, CAM_LOC, CAM_TARGET)
        scene.camera = cam_obj

        lights = [
            ("KeyLight", (-3.0, -4.0, 5.2), 160.0, 4.5, (1.0, 0.99, 0.97)),
            ("FillLight", (4.5, -2.8, 2.2), 75.0, 5.5, (0.90, 0.95, 1.0)),
            ("RimLight", (0.6, 4.5, 3.8), 100.0, 4.0, (1.0, 1.0, 1.0)),
        ]
        for lname, lloc, energy, size, lcol in lights:
            ldata = bpy.data.lights.new(lname, type="AREA")
            ldata.energy = energy
            ldata.size = size
            ldata.color = lcol
            lobj = bpy.data.objects.new(lname, ldata)
            scene.collection.objects.link(lobj)
            aim_at(lobj, lloc, CAM_TARGET)

        # Materials
        mat_plane = make_translucent_material(
            "PlaneSurface", PALETTE["plane_fill"], alpha=0.52, roughness=0.30, coat=0.35, emission_strength=0.04
        )
        mat_plane_border = make_satin_material(
            "PlaneBorder", PALETTE["plane_grid"], roughness=0.32, coat=0.25, emission_strength=0.03
        )
        mat_plane_grid = make_satin_material(
            "PlaneGrid", PALETTE["plane_grid"], roughness=0.38, coat=0.15, emission_strength=0.02
        )
        mat_tetra_face = make_translucent_material(
            "TetraFace", PALETTE["blue_light"], alpha=0.22, roughness=0.20, coat=0.55, emission_strength=0.04
        )
        mat_tetra_edge = make_satin_material(
            "TetraEdge", PALETTE["blue"], roughness=0.20, coat=0.50, emission_strength=0.07
        )
        mat_tetra_vert = make_satin_material(
            "TetraVert", PALETTE["navy"], roughness=0.16, coat=0.60, emission_strength=0.05
        )
        mat_proj_ray = make_satin_material(
            "ProjRay", PALETTE["muted"], roughness=0.35, coat=0.20, emission_strength=0.04
        )
        mat_2d_edge = make_satin_material(
            "ProjEdge2D", PALETTE["purple"], roughness=0.22, coat=0.42, emission_strength=0.06
        )
        mat_2d_vert = make_satin_material(
            "ProjVert2D", PALETTE["purple_dark"], roughness=0.20, coat=0.50, emission_strength=0.05
        )

        # 1. 2D projection plane R^2 at z = 0
        plane_half = PLANE_HALF
        plane_verts = [
            (-plane_half, -plane_half, -0.004),
            (plane_half, -plane_half, -0.004),
            (plane_half, plane_half, -0.004),
            (-plane_half, plane_half, -0.004),
        ]
        plane_mesh = bpy.data.meshes.new("ProjectionPlane")
        plane_mesh.from_pydata(plane_verts, [], [(0, 1, 2, 3)])
        plane_mesh.update()
        plane_obj = bpy.data.objects.new("ProjectionPlane", plane_mesh)
        scene.collection.objects.link(plane_obj)
        plane_obj.data.materials.append(mat_plane)

        # Subtle plane border and internal grid lines
        border_pts = [
            (-plane_half, -plane_half, 0.0),
            (plane_half, -plane_half, 0.0),
            (plane_half, plane_half, 0.0),
            (-plane_half, plane_half, 0.0),
        ]
        for i in range(4):
            add_cylinder_segment(
                f"PlaneBorder_{i}", border_pts[i], border_pts[(i + 1) % 4], 0.011, mat_plane_border, vertices=12
            )

        n_grid = 6
        for k in range(1, n_grid):
            coord = -plane_half + 2.0 * plane_half * k / n_grid
            add_cylinder_segment(
                f"GridX_{k}", (coord, -plane_half, -0.001), (coord, plane_half, -0.001), 0.005, mat_plane_grid, vertices=10
            )
            add_cylinder_segment(
                f"GridY_{k}", (-plane_half, coord, -0.001), (plane_half, coord, -0.001), 0.005, mat_plane_grid, vertices=10
            )

        # 2. Regular tetrahedron in R^3 and its orthogonal projection onto R^2
        verts_3d, verts_2d = _tetra_vertices_world()

        # Translucent faces of the 3D regular tetrahedron
        tetra_faces = [
            (0, 1, 2),
            (0, 1, 3),
            (1, 2, 3),
            (2, 0, 3),
        ]
        tetra_mesh = bpy.data.meshes.new("TetraFaces")
        tetra_mesh.from_pydata(verts_3d, [], tetra_faces)
        tetra_mesh.update()
        tetra_obj = bpy.data.objects.new("TetraFaces", tetra_mesh)
        scene.collection.objects.link(tetra_obj)
        tetra_obj.data.materials.append(mat_tetra_face)

        # All 6 equal edges of the 3D regular tetrahedron
        edges_3d = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        for idx, (i, j) in enumerate(edges_3d):
            add_cylinder_segment(f"TetraEdge_{idx}", verts_3d[i], verts_3d[j], 0.020, mat_tetra_edge, vertices=24)

        # 4 vertices of the 3D regular tetrahedron
        for idx, pt in enumerate(verts_3d):
            add_sphere(f"TetraVert_{idx}", pt, 0.054, mat_tetra_vert)

        # Vertical dashed projection rays from v_i to v_i'
        for idx in range(4):
            add_dashed_segment(
                f"ProjRay_{idx}",
                verts_3d[idx],
                verts_2d[idx],
                radius=0.010,
                mat=mat_proj_ray,
                dash_len=0.072,
                gap_len=0.056,
            )

        # Projected edges on R^2 (all 6 edges in uniform color, slightly lifted to sit cleanly on the plane)
        z_lift = 0.012
        p2d_lifted = [(x, y, z_lift) for (x, y, _) in verts_2d]

        for idx, (i, j) in enumerate(edges_3d):
            add_cylinder_segment(
                f"ProjEdge_{idx}", p2d_lifted[i], p2d_lifted[j], 0.019, mat_2d_edge, vertices=22
            )

        # Projected vertices on R^2 (all 4 vertices in uniform color)
        for idx in range(4):
            add_sphere(f"ProjVert_{idx}", p2d_lifted[idx], 0.047, mat_2d_vert)

        scene.render.filepath = str(asset_dir / ASSET_FILENAME)
        bpy.ops.render.render(write_still=True)


    # ---------------------------------------------------------------------------
    # Mode 2: Host Matplotlib Vector Composition + Exact 3D Annotation Overlay
    # ---------------------------------------------------------------------------

    def _compose_figure(output_base: Path, asset_dir: Path, dpi: int) -> list[Path]:
        """Compose the two-panel publication diagram with Blender 3D render and 2D proof."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, FancyBboxPatch, Polygon
        from PIL import Image
        import numpy as np

        plt.rcParams.update(
            {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "font.family": ["DejaVu Sans"],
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
            zorder: float = 1,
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
            ax.add_patch(patch)
            return patch

        # Panel frames
        pa_x0 = MARGIN_X
        pa_x1 = pa_x0 + PANEL_A_W
        pb_x0 = pa_x1 + PANEL_GAP
        pb_x1 = pb_x0 + PANEL_B_W
        py0 = MARGIN_Y
        py1 = py0 + PANEL_H

        add_round_box(
            pa_x0, py0, pa_x1, py1, 6.5,
            facecolor=PALETTE["white"], edgecolor=PALETTE["divider"], lw=0.95, zorder=0.5,
        )
        add_round_box(
            pb_x0, py0, pb_x1, py1, 6.5,
            facecolor=PALETTE["white"], edgecolor=PALETTE["divider"], lw=0.95, zorder=0.5,
        )

        ax.text(
            pa_x0 + 12.0, py1 - 19.0,
            "(a) Regular Tetrahedron Projected onto $\\mathbb{R}^2$",
            fontsize=10.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=6,
        )
        ax.text(
            pb_x0 + 12.0, py1 - 19.0,
            "(b) Impossibility of Isometric 2D Embedding",
            fontsize=10.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=6,
        )

        # ------------------------------------------------------------------
        # Panel (a): Blender 3D Render + Exact Camera-Projected Labels
        # ------------------------------------------------------------------
        img_w = 296.0
        img_h = img_w * (RENDER_RES_Y / RENDER_RES_X)
        img_cx = 0.5 * (pa_x0 + pa_x1) + 2.0
        img_x0 = img_cx - 0.5 * img_w
        img_x1 = img_cx + 0.5 * img_w
        img_y0 = py0 + 38.0
        img_y1 = img_y0 + img_h

        with Image.open(asset_dir / ASSET_FILENAME) as src:
            img_rgba = np.asarray(src.convert("RGBA"))
        ax.imshow(
            img_rgba,
            extent=(img_x0, img_x1, img_y0, img_y1),
            origin="upper",
            interpolation="lanczos",
            aspect="auto",
            zorder=3,
        )

        def to_canvas(pt3d: tuple[float, float, float]) -> tuple[float, float]:
            u, v = _project_ortho(pt3d)
            return (img_x0 + u * img_w, img_y0 + v * img_h)

        verts_3d, verts_2d = _tetra_vertices_world()
        c3 = [to_canvas(p) for p in verts_3d]
        c2 = [to_canvas((x, y, 0.012)) for (x, y, _) in verts_2d]

        # Compute exact projected edge lengths across all 6 pairs (normalized by TETRA_SCALE)
        all_proj_lens = [
            math.hypot(verts_2d[i][0] - verts_2d[j][0], verts_2d[i][1] - verts_2d[j][1]) / TETRA_SCALE
            for i in range(4)
            for j in range(i + 1, 4)
        ]
        d_min, d_max = min(all_proj_lens), max(all_proj_lens)

        # Fine-tuned label offsets for the upright 3D and 2D vertices (zero overlap with rays or edges)
        v3_offsets = [
            (-10.5, 2.0, "right", "center"),   # v1 (left)
            (10.0, -1.5, "left", "center"),    # v2 (front-right)
            (10.0, 4.5, "left", "bottom"),     # v3 (back)
            (0.0, 9.5, "center", "bottom"),    # v4 (apex)
        ]
        for idx, (dx, dy, ha, va) in enumerate(v3_offsets):
            ax.text(
                c3[idx][0] + dx, c3[idx][1] + dy,
                f"$v_{idx + 1}$",
                fontsize=9.2, fontweight="bold", color=PALETTE["navy"], ha=ha, va=va, zorder=7,
            )

        v2_offsets = [
            (-10.0, -3.5, "right", "top"),     # v1' (left)
            (10.0, -4.5, "left", "top"),       # v2' (front-right)
            (10.5, 1.5, "left", "center"),     # v3' (back)
            (-6.5, -6.5, "right", "top"),      # v4' (centroid)
        ]
        for idx, (dx, dy, ha, va) in enumerate(v2_offsets):
            ax.text(
                c2[idx][0] + dx, c2[idx][1] + dy,
                f"$v_{idx + 1}'$",
                fontsize=8.8, fontweight="bold", color=PALETTE["purple_dark"], ha=ha, va=va, zorder=7,
            )

        # Edge length annotations on 3D tetrahedron and 2D plane
        ax.text(
            pa_x0 + 20.0, img_y1 - 36.0,
            "3D: all 6 edges equal\n$d_{ij} = 1$",
            fontsize=8.0, color=PALETTE["navy"], ha="left", va="top", zorder=7,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["blue_bg"], edgecolor=PALETTE["blue_light"], lw=0.75),
        )

        # 2D projected edge callout pointing to an inner compressed edge (v4'-v2')
        m_p4p2 = (0.5 * (c2[3][0] + c2[1][0]), 0.5 * (c2[3][1] + c2[1][1]))
        ax.annotate(
            "2D: outer $\\hat{d}=1$,\ninner $\\hat{d}=1/\\sqrt{3}\\approx 0.577$",
            xy=m_p4p2,
            xytext=(pa_x1 - 12.0, img_y0 + 14.0),
            fontsize=7.6, color=PALETTE["purple_dark"], ha="right", va="bottom", zorder=8,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["purple_bg"], edgecolor=PALETTE["purple_frame"], lw=0.75),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["purple"], lw=1.0, shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0.14"),
        )

        # Plane label R^2 at front-left corner of the projected plane
        corner_plane = to_canvas((-PLANE_HALF + 0.14, -PLANE_HALF + 0.14, 0.0))
        ax.text(
            corner_plane[0] + 4.0, corner_plane[1] + 5.0,
            "$\\mathbb{R}^2$",
            fontsize=9.4, fontweight="bold", color=PALETTE["slate"], ha="left", va="bottom", zorder=7,
        )

        # Compact 2-item legend bar at bottom of Panel (a)
        leg_x0, leg_x1 = pa_x0 + 12.0, pa_x1 - 12.0
        leg_y0, leg_y1 = py0 + 10.0, py0 + 29.0
        leg_ym = 0.5 * (leg_y0 + leg_y1)
        add_round_box(
            leg_x0, leg_y0, leg_x1, leg_y1, 4.0,
            facecolor=PALETTE["card_bg"], edgecolor=PALETTE["divider"], lw=0.75, zorder=2,
        )
        legend_items = [
            (leg_x0 + 16.0, PALETTE["blue"], "-", "3D equal edges ($d_{ij}=1$)"),
            (leg_x0 + 168.0, PALETTE["purple"], "-", f"2D projected edges ($\\hat{{d}}_{{ij}} \\in [{d_min:.2f}, {d_max:.2f}]$)"),
        ]
        for lx, col, ls, label in legend_items:
            ax.plot([lx, lx + 13.0], [leg_ym, leg_ym], color=col, lw=2.1, linestyle=ls, solid_capstyle="round", zorder=5)
            ax.text(lx + 16.5, leg_ym, label, fontsize=7.0, color=PALETTE["ink"], ha="left", va="center", zorder=5)

        # ------------------------------------------------------------------
        # Panel (b): Two Stacked 2D Geometric Proofs / Canonical Embeddings
        # ------------------------------------------------------------------
        card_x0 = pb_x0 + 12.0
        card_x1 = pb_x1 - 12.0
        card_w = card_x1 - card_x0

        # Top sub-card: Circle-intersection geometric impossibility proof
        c1_y0, c1_y1 = py0 + 150.0, py1 - 31.0
        c1_box = add_round_box(
            card_x0, c1_y0, card_x1, c1_y1, 5.0,
            facecolor=PALETTE["card_bg"], edgecolor=PALETTE["divider"], lw=0.8, zorder=1.5,
        )
        ax.text(
            card_x0 + 8.0, c1_y1 - 12.5,
            "1. Circle-Intersection Proof in $\\mathbb{R}^2$",
            fontsize=8.3, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=5,
        )

        # Unit equilateral triangle with unit circles around v1' and v2'
        tri_s = 40.0
        tri_cx = card_x0 + 0.29 * card_w
        tri_cy = c1_y0 + 0.44 * (c1_y1 - c1_y0)
        h_tri = tri_s * math.sqrt(3.0) * 0.5
        p_v1 = (tri_cx - 0.5 * tri_s, tri_cy - 0.22 * h_tri)
        p_v2 = (tri_cx + 0.5 * tri_s, tri_cy - 0.22 * h_tri)
        p_v3 = (tri_cx, tri_cy + 0.78 * h_tri)
        p_ref = (tri_cx, tri_cy - 1.22 * h_tri)
        p_cen = (tri_cx, tri_cy + (0.78 - 2.0 / 3.0) * h_tri)

        # Dashed unit circles centered at v1' and v2' (clipped cleanly to sub-card 1)
        for center in (p_v1, p_v2):
            circ = Circle(
                center, tri_s, fill=False, edgecolor=PALETTE["muted"],
                lw=0.85, linestyle=(0, (3.0, 2.2)), alpha=0.85, zorder=3,
            )
            ax.add_patch(circ)
            circ.set_clip_path(c1_box)

        # Equilateral triangle (preserved unit edges)
        tri_poly = Polygon([p_v1, p_v2, p_v3], closed=True, facecolor=PALETTE["teal_bg"], edgecolor=PALETTE["teal"], lw=1.6, zorder=4)
        ax.add_patch(tri_poly)

        # Centroid compressed edges
        for p_b in (p_v1, p_v2, p_v3):
            ax.plot([p_cen[0], p_b[0]], [p_cen[1], p_b[1]], color=PALETTE["purple"], lw=1.25, zorder=5)

        # Reflection stretched chord to v3'
        ax.plot([p_v3[0], p_ref[0]], [p_v3[1], p_ref[1]], color=PALETTE["ochre"], lw=1.15, linestyle=(0, (2.2, 1.8)), zorder=4.5)

        # Vertices
        for pt, lab, dx, dy, ha, va in (
            (p_v1, "$v_1'$", -6.0, -2.0, "right", "top"),
            (p_v2, "$v_2'$", 6.0, -2.0, "left", "top"),
            (p_v3, "$v_3'$", 0.0, 6.5, "center", "bottom"),
        ):
            ax.scatter([pt[0]], [pt[1]], s=24, color=PALETTE["teal_dark"], zorder=6)
            ax.text(pt[0] + dx, pt[1] + dy, lab, fontsize=7.8, fontweight="bold", color=PALETTE["teal_dark"], ha=ha, va=va, zorder=7)

        ax.scatter([p_cen[0]], [p_cen[1]], s=24, color=PALETTE["purple_dark"], zorder=6.5)
        ax.text(p_cen[0] + 6.0, p_cen[1] + 1.0, "$v_4'$", fontsize=7.6, fontweight="bold", color=PALETTE["purple_dark"], ha="left", va="center", zorder=7)

        ax.scatter([p_ref[0]], [p_ref[1]], s=22, facecolor="white", edgecolor=PALETTE["ochre"], lw=1.3, zorder=6.5)
        ax.text(p_ref[0], p_ref[1] - 6.5, "$v_4^*$ (reflection)", fontsize=6.9, color=PALETTE["ochre"], ha="center", va="top", zorder=7)

        # Explanatory text on right side of sub-card 1
        note_x = card_x0 + 0.57 * card_w
        ax.text(
            note_x, c1_y1 - 30.0,
            "Unit circles around $v_1', v_2'$\nintersect only at $v_3'$ ($\\hat{d}=0$)\nor $v_4^*$ ($\\hat{d}=\\sqrt{3}\\approx 1.732$).",
            fontsize=7.0, color=PALETTE["slate"], ha="left", va="top", linespacing=1.38, zorder=6,
        )
        ax.text(
            note_x, c1_y0 + 13.0,
            "Centroid $v_4'$ compresses\n3 edges to $\\hat{d}=1/\\sqrt{3}\\approx 0.577$.",
            fontsize=7.0, color=PALETTE["purple_dark"], ha="left", va="bottom", linespacing=1.35, zorder=6,
        )

        # Bottom sub-card: Alternative 2D projection (Square via edge-axis projection)
        c2_y0, c2_y1 = py0 + 48.0, c1_y0 - 8.0
        add_round_box(
            card_x0, c2_y0, card_x1, c2_y1, 5.0,
            facecolor=PALETTE["card_bg"], edgecolor=PALETTE["divider"], lw=0.8, zorder=1.5,
        )
        ax.text(
            card_x0 + 8.0, c2_y1 - 12.5,
            "2. Alternative Projection (Edge-Axis $\\to$ Square)",
            fontsize=8.3, fontweight="bold", color=PALETTE["ink"], ha="left", va="baseline", zorder=5,
        )

        sq_r = 21.5
        sq_cx = card_x0 + 0.22 * card_w
        sq_cy = c2_y0 + 0.38 * (c2_y1 - c2_y0)
        sq_pts = [
            (sq_cx - sq_r, sq_cy - sq_r),
            (sq_cx + sq_r, sq_cy - sq_r),
            (sq_cx + sq_r, sq_cy + sq_r),
            (sq_cx - sq_r, sq_cy + sq_r),
        ]
        # 4 sides distorted (1/sqrt(2))
        sq_poly = Polygon(sq_pts, closed=True, facecolor=PALETTE["purple_bg"], edgecolor=PALETTE["purple"], lw=1.5, zorder=4)
        ax.add_patch(sq_poly)
        # 2 diagonals preserved (1)
        ax.plot([sq_pts[0][0], sq_pts[2][0]], [sq_pts[0][1], sq_pts[2][1]], color=PALETTE["teal"], lw=1.5, zorder=5)
        ax.plot([sq_pts[1][0], sq_pts[3][0]], [sq_pts[1][1], sq_pts[3][1]], color=PALETTE["teal"], lw=1.5, zorder=5)

        sq_labs = [
            ("$v_1'$", -5.0, -4.0, "right", "top"),
            ("$v_2'$", 5.0, -4.0, "left", "top"),
            ("$v_3'$", 5.0, 4.0, "left", "bottom"),
            ("$v_4'$", -5.0, 4.0, "right", "bottom"),
        ]
        for pt, (lab, dx, dy, ha, va) in zip(sq_pts, sq_labs):
            ax.scatter([pt[0]], [pt[1]], s=22, color=PALETTE["navy"], zorder=6)
            ax.text(pt[0] + dx, pt[1] + dy, lab, fontsize=7.4, fontweight="bold", color=PALETTE["navy"], ha=ha, va=va, zorder=7)

        ax.text(
            card_x0 + 0.43 * card_w, c2_y0 + 0.43 * (c2_y1 - c2_y0),
            "2 diagonals: $\\hat{d} = 1$ (preserved)\n"
            "4 sides: $\\hat{d} = 1/\\sqrt{2} \\approx 0.707 < 1$\n"
            "(If rescaled to sides $=1$: diag $= \\sqrt{2}$)",
            fontsize=7.1, color=PALETTE["slate"], ha="left", va="center", linespacing=1.42, zorder=6,
        )

        # Bottom takeaway callout banner in Panel (b)
        bot_y0, bot_y1 = py0 + 10.0, c2_y0 - 8.0
        add_round_box(
            card_x0, bot_y0, card_x1, bot_y1, 4.5,
            facecolor=PALETTE["blue_bg"], edgecolor=PALETTE["blue_light"], lw=0.85, zorder=1.5,
        )
        ax.text(
            0.5 * (card_x0 + card_x1), 0.5 * (bot_y0 + bot_y1),
            "In $\\mathbb{R}^2$, at most $3$ points can be mutually equidistant;\n"
            "projecting $4$ equidistant vertices always distorts distances.",
            fontsize=7.2, fontweight="bold", color=PALETTE["navy"],
            ha="center", va="center", linespacing=1.38, zorder=5,
        )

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
            parsed = parser.parse_args(worker_args)
            _run_blender_render(parsed.asset_dir)
            return

        parser = argparse.ArgumentParser(
            description="Render a regular tetrahedron 3D-to-2D projection in Blender and compose the figure."
        )
        parser.add_argument(
            "--output", type=Path, default=DEFAULT_OUTPUT, help="Output base path (without extension)"
        )
        parser.add_argument(
            "--asset-dir", type=Path, default=DEFAULT_ASSET_DIR, help="Directory for rendered 3D PNG asset"
        )
        parser.add_argument(
            "--blender",
            type=str,
            default=shutil.which("blender") or "blender",
            help="Path to Blender executable",
        )
        parser.add_argument(
            "--skip-blender",
            action="store_true",
            help="Reuse existing Blender PNG asset in --asset-dir if present",
        )
        parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI")
        args = parser.parse_args(argv)

        asset_path = args.asset_dir / ASSET_FILENAME
        if not args.skip_blender or not asset_path.is_file():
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
                "tetrahedron",
                "--blender-render",
                "--asset-dir",
                str(args.asset_dir),
            ]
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
    parser.add_argument("--figure", choices=("S1", "tetrahedron"), default="S1",
                        help="Supplementary figure: S1 (default) or tetrahedron (3D->2D projection schematic).")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=123)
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
    figure_name, rest_argv = _extract_figure_arg(raw_argv, default="S1")
    if figure_name == "tetrahedron":
        _run_tetrahedron_cli(rest_argv)
        return
    args = build_parser().parse_args(rest_argv)
    root = Path(args.output)
    out_dir = root / "figures" / "supp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale S2/S3/S4 files from prior multi-figure layout if present
    for stale in (
        "general_data_supp_S2.pdf",
        "general_data_supp_S2.png",
        "general_data_supp_S3.pdf",
        "general_data_supp_S3.png",
        "general_data_supp_S4.pdf",
        "general_data_supp_S4.png",
    ):
        p = out_dir / stale
        if p.exists():
            p.unlink()

    latent_rows, diff_summary = plot_s1_merged(root, out_dir, args.seed, args.seeds, args.dpi)
    write_supp_markdown(out_dir, latent_rows, diff_summary, args.seeds)
    print(f"[INFO] Single merged supplementary figure (S1) and notes saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
