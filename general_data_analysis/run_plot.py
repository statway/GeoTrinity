"""Render general-data figures (MNIST Figure 2, appendix, and 60k manifold comparisons).

Usage:
    python general_data_analysis/run_plot.py [args...]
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

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from run_plot_calc import (
    APPENDIX_BASELINES,
    DEFAULT_SEEDS,
    MANIFOLD_GRAPH_K,
    MANIFOLD_METHODS,
    MANIFOLD_NEIGHBORHOOD_K,
    OUTPUT_ROOT,
    manifold_correlations,
    save_manifold_coordinates,
    write_json,
)

METHODS = ("full", "no_structure")
NAMES = {
    "full": "GeoTrinity",
    "no_structure": "No distance loss",
    "wormhole": "Wormhole",
    "geotrinity_diffusion": "GeoTrinity (diffusion)",
    "geotrinity_latent": "GeoTrinity (latent)",
}
COLORS = {"full": "#3579A6", "no_structure": "#999999", "wormhole": "#AD6A42"}
DATASET_NAMES = {"mnist": "MNIST", "ag_news": "AG News"}


def plot_manifold_neighborhood_comparison(mnist_root: Path, methods, seeds) -> None:
    included = [m for m in methods if m != "umap"]
    if not included:
        return
    names = dict(geotrinity="GeoTrinity", diffusion_maps="Diffusion Maps", phate="PHATE", dtne="DTNE")
    source = dict(
        seeds=list(seeds),
        methods=included,
        neighborhood_k=list(MANIFOLD_NEIGHBORHOOD_K),
        reports={},
        series={},
    )
    colors = dict(geotrinity="#155B91", diffusion_maps="#B68A57", phate="#5E9F94", dtne="#9276AA")
    markers = dict(geotrinity="o", diffusion_maps="s", phate="^", dtne="D")
    for method in included:
        source["reports"][method] = [
            json.loads((mnist_root / method / str(seed) / "metrics.json").read_text(encoding="utf-8"))[
                "manifold_neighborhood"
            ]
            for seed in seeds
        ]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
        for ax, key, title in zip(
            axes,
            ("class_purity", "trustworthiness"),
            ("Manifold class purity", "Input to manifold trustworthiness"),
        ):
            for method in included:
                means, spreads = [], []
                for k in MANIFOLD_NEIGHBORHOOD_K:
                    values = [r[str(k)][key] for r in source["reports"][method]]
                    mean = float(np.mean(values))
                    spread = float(np.std(values, ddof=1)) if len(values) > 1 else None
                    means.append(mean)
                    spreads.append(spread or 0.0)
                    source["series"][f"{key}/{method}/k{k}"] = dict(values=values, mean=mean, std=spread)
                    ax.scatter([k] * len(values), values, s=10, color=colors[method], alpha=0.4)
                ax.errorbar(
                    MANIFOLD_NEIGHBORHOOD_K,
                    means,
                    yerr=spreads if len(seeds) > 1 else None,
                    marker=markers[method],
                    color=colors[method],
                    label=names[method],
                    linewidth=1,
                    markersize=4,
                    capsize=3,
                )
            ax.set(
                xticks=MANIFOLD_NEIGHBORHOOD_K,
                ylim=(0, 1.02),
                xlim=(8, 32),
                title=title,
                ylabel="Score",
                xlabel="Neighborhood size (non-self kNN)",
            )
            ax.grid(axis="y", alpha=0.2)
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("High-dimensional manifold neighborhoods; fixed training subset")
        destination = mnist_root / "figures" / "manifold_neighborhood_comparison"
        destination.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".png"):
            fig.savefig(destination.with_suffix(suffix), dpi=450)
        plt.close(fig)
    write_json(destination.with_suffix(".json"), source)


def plot_manifold_comparison_overview(mnist_root: Path, methods, seeds, labels) -> None:
    methods = list(methods)
    seed = seeds[0]
    names = dict(geotrinity="GeoTrinity", diffusion_maps="Diffusion Maps", phate="PHATE", dtne="DTNE", umap="UMAP")
    colors = dict(geotrinity="#B68A57", diffusion_maps="#155B91", phate="#5E9F94", dtne="#9276AA", umap="#8A8A8A")
    markers = dict(geotrinity="s", diffusion_maps="o", phate="^", dtne="D", umap="P")
    reports = {
        f"{method}/{value}": json.loads((mnist_root / method / str(value) / "metrics.json").read_text(encoding="utf-8"))
        for method in methods
        for value in seeds
    }
    recall_keys = ["native_subset_30nn_recall", "manifold_subset_30nn_recall", "uniform_subset_30nn_recall"]
    indices = np.load(mnist_root / methods[0] / str(seed) / "plot_indices.npy")
    for method in methods:
        if not np.array_equal(indices, np.load(mnist_root / method / str(seed) / "plot_indices.npy")):
            raise ValueError("Overview methods must show the same training sample indices.")
    source = dict(
        representative_seed=seed,
        seed_selection="First requested seed; no score-based selection",
        seeds=list(seeds),
        methods=methods,
        graph_k=list(MANIFOLD_GRAPH_K),
        training_samples=len(labels),
        native_plotted_samples=len(labels),
        uniform_mds_plotted_samples=len(indices),
        uniform_mds_plot_indices=indices.tolist(),
        local_recall_k=30,
        reports=reports,
        series={},
    )

    def stats(values):
        finite = np.asarray([v for v in values if v is not None], dtype=float)
        return dict(
            mean=float(finite.mean()) if len(finite) else None,
            std=float(finite.std(ddof=1)) if len(finite) > 1 else None,
            n=len(finite),
        )

    def panel_label(ax, letter, title):
        ax.set_title(title, loc="left", fontsize=7, pad=6)
        ax.text(-0.12, 1.09, letter, transform=ax.transAxes, fontsize=8, weight="bold", va="bottom")

    def digit_legend(ax):
        ax.set_axis_off()
        ax.text(0, 0.95, "Digit labels", transform=ax.transAxes, weight="bold")
        for digit in range(10):
            xx, yy = 0.1 + 0.47 * (digit // 5), 0.76 - 0.16 * (digit % 5)
            ax.scatter([xx], [yy], color=matplotlib.colormaps["tab10"](digit), s=8, transform=ax.transAxes)
            ax.text(xx + 0.1, yy, str(digit), va="center", transform=ax.transAxes)

    def correlation_panel(ax, letter, space, metric, title):
        panel_label(ax, letter, title)
        included = [m for m in methods if space == "native_2d" or m != "umap"]
        included.sort(key=lambda m: m == "geotrinity")
        if not included:
            ax.text(0.5, 0.5, "Not applicable", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            return
        all_values = []
        for method in included:
            means, spreads = [], []
            for k in MANIFOLD_GRAPH_K:
                values = [
                    next(
                        r
                        for r in reports[f"{method}/{val}"]["records"]
                        if r["space"] == space and r["graph_k"] == k and r["group"] == "all"
                    )[metric]
                    for val in seeds
                ]
                summary = stats(values)
                source["series"][f"{space}/{metric}/{method}/k{k}"] = dict(values=values, **summary)
                if summary["mean"] is not None:
                    spread = summary["std"] or 0.0
                    all_values.extend((summary["mean"] - spread, summary["mean"] + spread))
                means.append(np.nan if summary["mean"] is None else summary["mean"])
                spreads.append(0.0 if summary["std"] is None else summary["std"])
                good = [v for v in values if v is not None]
                all_values.extend(good)
                ax.scatter(
                    np.full(len(good), k),
                    good,
                    color=colors[method],
                    alpha=0.35,
                    s=5,
                    zorder=4 if method == "geotrinity" else 2,
                    linewidths=0,
                )
            ax.errorbar(
                MANIFOLD_GRAPH_K,
                means,
                yerr=spreads if len(seeds) > 1 else None,
                color=colors[method],
                linewidth=1.3 if method == "geotrinity" else 0.8,
                marker=markers[method],
                markersize=2.7 if method == "geotrinity" else 2,
                capsize=2,
                zorder=4 if method == "geotrinity" else 3,
            )
        ax.set(
            xlabel="Graph neighbors k",
            ylabel="Spearman correlation" if metric == "spearman" else "Pearson correlation",
            xticks=MANIFOLD_GRAPH_K,
            xlim=(8, 32),
            ylim=(
                min(-1.05 if any(v < 0 for v in all_values) else -0.05, min(all_values, default=0) - 0.03),
                max(1.05, max(all_values, default=1) + 0.03),
            ),
        )
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.4, zorder=0)

    with matplotlib.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 6.5,
            "axes.titlesize": 7,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    ):
        fig = plt.figure(figsize=(183 / 25.4, 220 / 25.4), facecolor="white")
        grid = fig.add_gridspec(
            4,
            1,
            height_ratios=[1, 1, 1.2, 1.2],
            left=0.075,
            right=0.975,
            bottom=0.15,
            top=0.89,
            hspace=0.8,
        )
        top = grid[0].subgridspec(1, len(methods), wspace=0.2)
        second = grid[1].subgridspec(1, len(methods) + int("umap" not in methods), wspace=0.2)
        for col, method in enumerate(methods):
            base = mnist_root / method / str(seed)
            native = np.load(base / "native.npy", mmap_mode="r")
            ax = fig.add_subplot(top[col])
            ax.scatter(
                native[:, 0],
                native[:, 1],
                c=labels,
                cmap="tab10",
                vmin=-0.5,
                vmax=9.5,
                s=0.15,
                alpha=0.75,
                linewidths=0,
                rasterized=True,
            )
            ax.set(xticks=[], yticks=[])
            ax.set_box_aspect(1)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(names[method], color="black", weight="normal")
            if col == 0:
                ax.text(-0.28, 1.15, "a", transform=ax.transAxes, fontsize=8, weight="bold")
                ax.text(0, -0.19, "Native 2D", transform=ax.transAxes, fontsize=6.5)
            ax = fig.add_subplot(second[col])
            if method == "umap":
                digit_legend(ax)
            else:
                uniform = np.load(base / "uniform_mds.npy")
                ax.scatter(
                    uniform[:, 0],
                    uniform[:, 1],
                    c=labels[indices],
                    cmap="tab10",
                    vmin=-0.5,
                    vmax=9.5,
                    s=1.1,
                    alpha=0.75,
                    linewidths=0,
                    rasterized=True,
                )
                ax.set(xticks=[], yticks=[])
                ax.set_box_aspect(1)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_title(names[method], color="black", weight="normal")
            if col == 0:
                ax.text(-0.28, 1.15, "b", transform=ax.transAxes, fontsize=8, weight="bold")
                ax.text(0, -0.19, "Common metric MDS", transform=ax.transAxes, fontsize=6.5)
        if "umap" not in methods:
            digit_legend(fig.add_subplot(second[-1]))
        third = grid[2].subgridspec(1, 3, wspace=0.55)
        correlation_panel(fig.add_subplot(third[0]), "c", "manifold", "spearman", "Manifold vs graph geodesic")
        correlation_panel(fig.add_subplot(third[1]), "d", "uniform_mds_2d", "spearman", "Common MDS vs graph geodesic")
        ax_t = fig.add_subplot(third[2])
        panel_label(ax_t, "e", "Input to manifold trustworthiness")
        for method in sorted((m for m in methods if m != "umap"), key=lambda m: m == "geotrinity"):
            means, spreads = [], []
            for k in MANIFOLD_NEIGHBORHOOD_K:
                vals = [reports[f"{method}/{s}"]["manifold_neighborhood"][str(k)]["trustworthiness"] for s in seeds]
                s_stat = stats(vals)
                source["series"][f"manifold_neighborhood/trustworthiness/{method}/k{k}"] = dict(values=vals, **s_stat)
                means.append(s_stat["mean"])
                spreads.append(s_stat["std"] or 0.0)
                ax_t.scatter([k] * len(vals), vals, color=colors[method], alpha=0.35, s=5, zorder=4 if method == "geotrinity" else 2)
            ax_t.errorbar(
                MANIFOLD_NEIGHBORHOOD_K,
                means,
                yerr=spreads if len(seeds) > 1 else None,
                color=colors[method],
                marker=markers[method],
                markersize=3,
                linewidth=1,
                capsize=2,
                zorder=4 if method == "geotrinity" else 3,
            )
        ax_t.set(
            xticks=MANIFOLD_NEIGHBORHOOD_K,
            xlim=(8, 32),
            ylim=(0.9, 1.05),
            xlabel="Neighborhood size (non-self kNN)",
            ylabel="Score",
        )
        ax_t.grid(axis="y", color="#E8E8E8", linewidth=0.4)
        fourth = grid[3].subgridspec(1, 2, wspace=0.35)
        for col, (letter, title, headings, keys, lower) in enumerate(
            [
                ("f", "Local 30NN recall", ["Input to\nnative 2D", "Input to\nmanifold", "Input to\nMDS"], recall_keys, 0.0),
                ("g", "Distance to 2D fidelity", ["Native 2D", "Common MDS"], ["native_distance_fidelity", "uniform_distance_fidelity"], -1.0),
            ]
        ):
            ax = fig.add_subplot(fourth[col])
            pos = ax.get_position()
            ax.set_position([pos.x0 + 0.025, pos.y0, pos.width - 0.025, pos.height])
            panel_label(ax, letter, title)
            values = np.full((len(methods), len(keys)), np.nan)
            for row, method in enumerate(methods):
                for c_idx, key in enumerate(keys):
                    obs = [reports[f"{method}/{v}"].get(key) for v in seeds]
                    obs = [item.get("spearman") if isinstance(item, dict) else item for item in obs]
                    s_stat = stats(obs)
                    source["series"][f"{key}/{method}"] = dict(values=obs, **s_stat)
                    if s_stat["mean"] is not None:
                        values[row, c_idx] = s_stat["mean"]
            ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=lower, vmax=1, aspect="auto")
            ax.set_xticks(range(len(keys)), headings)
            ax.set_yticks(range(len(methods)), [names[m] for m in methods])
            ax.tick_params(length=0, axis="both", pad=3)
            for row in range(len(methods)):
                for c_idx in range(len(keys)):
                    val = values[row, c_idx]
                    ax.text(
                        c_idx,
                        row,
                        f"{val:.2f}" if np.isfinite(val) else "N/A",
                        ha="center",
                        va="center",
                        color="white" if np.isfinite(val) and (val - lower) / (1 - lower) > 0.6 else "#333333",
                        fontsize=6,
                    )
            ax.spines[["left", "bottom"]].set_visible(False)
        handles = [
            Line2D([], [], color=colors[m], marker=markers[m], markersize=3, linewidth=1, label=names[m])
            for m in methods
        ]
        lp = third[0].get_position(fig)
        fig.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(lp.x0, lp.y1 + 0.03),
            borderaxespad=0,
            ncol=len(methods),
            frameon=False,
            handlelength=1.5,
            columnspacing=1.5,
        )
        fig.suptitle(
            "MNIST manifold comparison" if len(labels) == 60000 else "Validation fixture: not MNIST results",
            x=0.075,
            y=0.987,
            ha="left",
            fontsize=10,
            weight="bold",
        )
        fig.text(0.075, 0.96, f"Training split; 2D views: seed {seed}; metrics: {len(seeds)} seed(s)", fontsize=7)
        destination = mnist_root / "figures" / "manifold_comparison"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination.with_suffix(".png"), dpi=450, facecolor="white")
        fig.savefig(destination.with_suffix(".pdf"), dpi=450, facecolor="white")
        plt.close(fig)
    write_json(destination.with_suffix(".json"), source)


def plot_manifold_results(root: Path, methods, seeds) -> None:
    mnist_root = root / "mnist"
    shared = mnist_root / "manifold_shared"
    labels = np.load(shared / "labels.npy", mmap_mode="r")
    directory = mnist_root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for space, filename in (("native", "native.npy"), ("uniform_mds", "uniform_mds.npy")):
            active = [m for m in methods if space == "native" or m != "umap"]
            if not active:
                continue
            fig, axes = plt.subplots(1, len(active), figsize=(4 * len(active), 4), squeeze=False, layout="constrained")
            for ax, method in zip(axes[0], active):
                base = mnist_root / method / str(seed)
                indices = np.load(base / "plot_indices.npy")
                coordinates = np.load(base / filename)
                points = coordinates[indices] if space == "native" else coordinates
                ax.scatter(
                    points[:, 0],
                    points[:, 1],
                    c=labels[indices],
                    cmap="tab10",
                    vmin=-0.5,
                    vmax=9.5,
                    s=4,
                    alpha=0.7,
                    linewidths=0,
                    rasterized=True,
                )
                ax.set(title=method, aspect="equal", xticks=[], yticks=[])
                save_manifold_coordinates(base / f"{space}_plot.csv", indices, labels[indices], points)
            color = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-0.5, 9.5), cmap="tab10")
            fig.colorbar(color, ax=list(axes[0]), ticks=range(10), label="Digit", shrink=0.8)
            fig.suptitle(f"MNIST training set: {space}, seed={seed}")
            for ext in ("pdf", "png"):
                fig.savefig(directory / f"{space}_{seed}.{ext}", dpi=300)
            plt.close(fig)
    manifold_methods = [m for m in methods if m != "umap"]
    for seed in seeds:
        if not manifold_methods:
            continue
        for k in MANIFOLD_GRAPH_K:
            fig, axes = plt.subplots(
                1, len(manifold_methods), figsize=(4 * len(manifold_methods), 4), squeeze=False, layout="constrained"
            )
            for ax, method in zip(axes[0], manifold_methods):
                base = mnist_root / method / str(seed)
                with np.load(base / "pair_distances.npz") as saved:
                    reference, predicted = saved[f"geodesic_k{k}"], saved["manifold"]
                    mask = saved["finite_mask"]
                    same = labels[saved["pair_sources"]] == labels[saved["pair_targets"]]
                for selected, color, name in (
                    (mask & same, "#377eb8", "Same digit"),
                    (mask & ~same, "#ff7f00", "Different digits"),
                ):
                    ax.scatter(
                        reference[selected],
                        predicted[selected],
                        s=3,
                        alpha=0.25,
                        c=color,
                        linewidths=0,
                        rasterized=True,
                        label=name,
                    )
                score = manifold_correlations(reference, predicted, mask)
                rho = "undefined" if score["spearman"] is None else f"{score['spearman']:.3f}"
                r = "undefined" if score["pearson"] is None else f"{score['pearson']:.3f}"
                ax.set(
                    title=f"{method}\nSpearman={rho}, Pearson={r}",
                    xlabel=f"{k}NN graph shortest-path distance",
                    ylabel="Manifold distance",
                )
            axes[0, -1].legend(frameon=False, markerscale=2)
            for ext in ("pdf", "png"):
                fig.savefig(directory / f"manifold_distance_k{k}_{seed}.{ext}", dpi=300)
            plt.close(fig)
    plot_manifold_comparison_overview(mnist_root, methods, seeds, labels)
    plot_manifold_neighborhood_comparison(mnist_root, methods, seeds)
    print(f"[INFO] Manifold figures saved to {directory}", flush=True)


def plot_method_comparison(root: Path, datasets_list, seeds, graph_k: int) -> None:
    """Appendix: native training layouts and identically scored graph distances."""
    out = root / "figures"
    rows = []
    fig, axes = plt.subplots(
        len(datasets_list),
        len(APPENDIX_BASELINES),
        figsize=(16, 2.6 * len(datasets_list)),
        squeeze=False,
        layout="constrained",
    )
    for row, dataset in enumerate(datasets_list):
        with np.load(root / dataset / "shared" / str(seeds[0]) / "data.npz") as data:
            labels = data["train_labels"]
        for col, method in enumerate(APPENDIX_BASELINES):
            directory = root / dataset / method / str(seeds[0])
            points = np.load(directory / "baseline.npy")
            ax = axes[row, col]
            ax.scatter(*points.T, c=labels, cmap="tab10", vmin=0, vmax=9, s=0.4, rasterized=True)
            ax.set_title(NAMES.get(method, method))
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(dataset)
            for seed in seeds:
                path = root / dataset / method / str(seed) / f"graph_metrics_k{graph_k}.json"
                metrics = json.loads(path.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "seed": seed,
                        "spearman": metrics["spearman"],
                        "nrmse": metrics["nrmse"],
                        "unreachable_fraction": metrics["unreachable_fraction"],
                    }
                )
    for extension in ("pdf", "png"):
        fig.savefig(out / f"appendix_methods.{extension}", dpi=300)
    plt.close(fig)
    with (out / "appendix_methods_source.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(
        len(datasets_list), 2, figsize=(10, 3 * len(datasets_list)), squeeze=False, layout="constrained"
    )
    for row, dataset in enumerate(datasets_list):
        for col, metric in enumerate(("spearman", "nrmse")):
            ax = axes[row, col]
            for index, method in enumerate(APPENDIX_BASELINES):
                values = [
                    r[metric]
                    for r in rows
                    if r["dataset"] == dataset and r["method"] == method and r[metric] is not None
                ]
                ax.scatter([index] * len(values), values, s=15)
                if values:
                    ax.plot([index - 0.15, index + 0.15], [np.mean(values)] * 2, color="black")
            ax.set_xticks(
                range(len(APPENDIX_BASELINES)),
                [NAMES.get(m, m) for m in APPENDIX_BASELINES],
                rotation=35,
                ha="right",
            )
            ax.set_title(dataset)
            ax.set_ylabel(metric)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"appendix_distances.{extension}", dpi=300)
    plt.close(fig)


def plot_training_comparison(reports, datasets_list, seeds, out: Path) -> None:
    """Compare saved training distances only; no ablation sample visualizations."""
    specifications = [
        (space, metric)
        for space in ("input_train_distance", "diffusion_train_distance")
        for metric in ("spearman", "nrmse")
    ]
    fig, axes = plt.subplots(
        len(datasets_list), 4, figsize=(14, 3 * len(datasets_list)), squeeze=False, layout="constrained"
    )
    rows = []
    for row, dataset in enumerate(datasets_list):
        for col, (space, metric) in enumerate(specifications):
            ax = axes[row, col]
            for seed in seeds:
                values = []
                for method in ("full", "no_structure"):
                    value = reports.get((dataset, method, seed), {}).get(space, {}).get(metric)
                    values.append(np.nan if value is None else value)
                    rows.append(
                        dict(dataset=dataset, method=method, seed=seed, reference=space, metric=metric, value=value)
                    )
                ax.plot([0, 1], values, color="#cccccc", lw=0.6, zorder=0)
                for index, method in enumerate(("full", "no_structure")):
                    ax.scatter(index, values[index], color=COLORS[method], s=18)
            if not any(
                r["value"] is not None and r["dataset"] == dataset and r["reference"] == space and r["metric"] == metric
                for r in rows
            ):
                ax.text(0.5, 0.5, "Metric not saved", ha="center", transform=ax.transAxes)
            ax.set_xticks([0, 1], [NAMES["full"], NAMES["no_structure"]], rotation=15)
            ax.set_title(f"{dataset}: {space.replace('_train_distance', '')}")
            ax.set_ylabel(metric)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"training_comparison.{extension}", dpi=300)
    plt.close(fig)
    with (out / "training_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_ROOT,
        help="Saved general-data result root; figures are written under this directory.",
    )
    parser.add_argument("--datasets", choices=("mnist", "ag_news"), nargs="+", default=["mnist"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Include Wormhole and baseline appendix panels.",
    )
    parser.add_argument("--graph-k", type=int, default=30)
    parser.add_argument(
        "--methods",
        choices=METHODS,
        nargs="+",
        default=list(METHODS),
        help="no_structure contributes training metrics only.",
    )
    parser.add_argument(
        "--manifold",
        action="store_true",
        help="Render MNIST 60k manifold comparison figures from results/general_data/mnist/<method>/<seed>/.",
    )
    parser.add_argument(
        "--manifold-methods",
        choices=MANIFOLD_METHODS,
        nargs="+",
        default=list(MANIFOLD_METHODS),
    )
    parser.add_argument("--manifold-seeds", type=int, nargs="+", default=[123])
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.output)
    if args.manifold:
        plot_manifold_results(root, args.manifold_methods, args.manifold_seeds)
        return
    datasets_list = list(dict.fromkeys(args.datasets))
    methods = list(dict.fromkeys(args.methods))
    if "full" not in methods:
        parser.error("--methods must include full for layout and reconstruction figures.")
    visual_methods = ["full", "wormhole"] if args.include_baselines else ["full"]

    required = []
    for dataset in datasets_list:
        required.append(root / dataset / "shared" / str(args.seeds[0]) / "data.npz")
        dataset_methods = methods + (["wormhole"] if args.include_baselines and dataset == "mnist" else [])
        for method in dataset_methods:
            for seed in args.seeds:
                required.append(root / dataset / method / str(seed) / "metrics.json")
            if method == "no_structure":
                continue
            if method == "full":
                required.append(root / dataset / method / str(args.seeds[0]) / "layouts.npz")
            if dataset == "mnist":
                required.append(root / dataset / method / str(args.seeds[0]) / "generated.npz")
    if args.include_baselines:
        for dataset in datasets_list:
            for method in APPENDIX_BASELINES:
                for seed in args.seeds:
                    directory = root / dataset / method / str(seed)
                    required.append(directory / f"graph_metrics_k{args.graph_k}.json")
                    if seed == args.seeds[0]:
                        required.append(directory / "baseline.npy")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing saved results (select completed --seeds / --datasets / --methods):\n"
            + "\n".join(missing[:20])
        )

    examples, reports, rows = {}, {}, []
    for dataset in datasets_list:
        dataset_methods = methods + (["wormhole"] if args.include_baselines and dataset == "mnist" else [])
        for method in dataset_methods:
            for seed in args.seeds:
                path = root / dataset / method / str(seed) / "metrics.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                reports[dataset, method, seed] = report
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "seed": seed,
                        "test_reconstruction_nmse": report.get("test_reconstruction_nmse")
                        if method != "no_structure"
                        else None,
                        "same_step_cv": report.get("interpolation_same", {}).get("step_cv")
                        if method != "no_structure"
                        else None,
                        "same_off_manifold_distance": report.get("interpolation_same", {}).get("off_manifold_distance")
                        if method != "no_structure"
                        else None,
                    }
                )
            if dataset == "mnist" and method in visual_methods:
                with np.load(root / dataset / method / str(args.seeds[0]) / "generated.npz") as saved:
                    examples[dataset, method] = {key: saved[key] for key in ("reconstruction", "paths")}

    plt.rcParams.update(
        {
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    has_mnist = "mnist" in datasets_list
    n_layout_rows = len(datasets_list)
    total_rows = n_layout_rows + 1 + (2 if has_mnist else 0)
    height_ratios = [1.3] * n_layout_rows + [1.0] + ([1.0, 1.5] if has_mnist else [])
    fig = plt.figure(figsize=(12, 2.6 * sum(height_ratios)), layout="constrained")
    grid = fig.add_gridspec(total_rows, 6, height_ratios=height_ratios)
    space_names = {"diffusion": "Diffusion space", "train": "Latent space", "test": "Test set"}
    letters = iter("abcdefghijklmnopqrstuvwxyz")

    for row, dataset in enumerate(datasets_list):
        panel_letter = next(letters)
        data = np.load(root / dataset / "shared" / str(args.seeds[0]) / "data.npz")
        layout = np.load(root / dataset / "full" / str(args.seeds[0]) / "layouts.npz")
        for col, key in enumerate(("diffusion", "train", "test")):
            ax = fig.add_subplot(grid[row, col * 2 : (col + 1) * 2])
            if key == "test":
                ax.scatter(*layout["train"].T, c="#dddddd", s=0.05, rasterized=True)
            labels = data["test_labels" if key == "test" else "train_labels"]
            ax.scatter(*layout[key].T, c=labels, cmap="tab10", vmin=0, vmax=9, s=0.05, rasterized=True)
            if key in ("train", "test"):
                lo = layout["train"].min(0)
                hi = layout["train"].max(0)
                pad = np.maximum(hi - lo, 1e-6) * 0.05
                ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
                ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_title(f"{DATASET_NAMES[dataset]}: {space_names[key]}")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.text(0, 1.15, panel_letter, transform=ax.transAxes, fontweight="bold")

    def quantitative(ax, dataset, key, subkey=None):
        plot_methods = visual_methods if dataset == "mnist" else ["full"]
        for j, method in enumerate(plot_methods):
            values = [
                reports[dataset, method, seed][key][subkey]
                if subkey
                else reports[dataset, method, seed][key]
                for seed in args.seeds
            ]
            ax.scatter(np.full(len(values), j), values, color=COLORS[method], s=15)
            ax.plot([j - 0.15, j + 0.15], [np.mean(values)] * 2, color=COLORS[method])
        for seed in args.seeds:
            v = [reports[dataset, m, seed][key] for m in plot_methods]
            if subkey:
                v = [x[subkey] for x in v]
            ax.plot(range(len(plot_methods)), v, color="#cccccc", lw=0.6, zorder=0)
        ax.set_xticks(range(len(plot_methods)), [NAMES[m] for m in plot_methods], rotation=15)
        ax.set_title(dataset)
        ax.set_ylabel(subkey or key)

    quant_row = n_layout_rows
    quant_letter = next(letters)
    span = 6 // len(datasets_list)
    for i, dataset in enumerate(datasets_list):
        ax = fig.add_subplot(grid[quant_row, i * span : (i + 1) * span])
        quantitative(ax, dataset, "test_reconstruction_nmse")
        if i == 0:
            ax.text(0, 1.1, quant_letter, transform=ax.transAxes, fontweight="bold")

    if has_mnist:
        data = np.load(root / "mnist/shared" / str(args.seeds[0]) / "data.npz")
        recon_letter = next(letters)
        plate = grid[quant_row + 1, :].subgridspec(1 + len(visual_methods), 6, wspace=0.02, hspace=0.02)
        for row, method in enumerate(["input"] + visual_methods):
            imgs = data["raw_test"] if method == "input" else examples["mnist", method]["reconstruction"]
            for col in range(6):
                ax = fig.add_subplot(plate[row, col])
                ax.imshow(imgs[col], cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel("Input" if method == "input" else NAMES[method], fontsize=6)
                if row == 0 and col == 0:
                    ax.set_title(f"{recon_letter}  Test reconstruction", loc="left")

        interp_letter = next(letters)
        plate = grid[quant_row + 2, :4].subgridspec(2 * len(visual_methods), 11, wspace=0.01, hspace=0.03)
        pair_count = len(data["pairs"]) // 2
        for block, pair in enumerate([0, pair_count]):
            for row, method in enumerate(visual_methods):
                for t in range(11):
                    ax = fig.add_subplot(plate[block * len(visual_methods) + row, t])
                    ax.imshow(examples["mnist", method]["paths"][pair, t], cmap="gray", vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if t == 0:
                        ax.set_ylabel(NAMES[method], fontsize=6)
                    if row == 0 and t == 0:
                        ax.set_title(f"{interp_letter}  Same class" if block == 0 else "Different classes", loc="left")

        small_letter = next(letters)
        small = grid[quant_row + 2, 4:].subgridspec(2, 1)
        for i, key in enumerate(("step_cv", "off_manifold_distance")):
            ax = fig.add_subplot(small[i, 0])
            quantitative(ax, "mnist", "interpolation_same", key)
            if i == 0:
                ax.text(0, 1.15, small_letter, transform=ax.transAxes, fontweight="bold")

    out = root / ("figures" if args.include_baselines else "figures_geotrinity")
    out.mkdir(parents=True, exist_ok=True)
    figure_name = "figure2" if args.include_baselines else "figure"
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{figure_name}.{suffix}", dpi=300)
    plt.close(fig)
    plot_training_comparison(reports, datasets_list, args.seeds, out)
    with (out / "source_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "figure_notes.txt").write_text(
        "All seeds shown as individual points; horizontal marks are means. "
        "Training comparison lines pair GeoTrinity seeds; no_structure appears only in training metrics.\n"
        "PCA/logistic evaluation is train-fitted, not an independent pretrained perceptual network.\n"
        "Example selection is fixed before scoring.\n"
        "Inspect clipping, image legibility and all panel labels before manuscript submission.\n",
        encoding="utf-8",
    )
    if args.include_baselines:
        plot_method_comparison(root, datasets_list, args.seeds, args.graph_k)
        with (out / "figure_notes.txt").open("a", encoding="utf-8") as stream:
            stream.write("Wormhole image reconstruction uses train-mean mass; consult unit-mass/OT controls.\n")
    print(f"[INFO] Figures saved to {out}", flush=True)


if __name__ == "__main__":
    main()
