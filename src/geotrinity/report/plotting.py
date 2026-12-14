import csv
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from torch import Tensor

from ..config import DefaultConfig, TimeSeriesConfig


def apply_publication_style(
    *,
    font_size: float = 7,
    overrides: dict[str, Any] | None = None,
) -> None:
    """Configure editable publication-safe Matplotlib styling."""
    installed_families = {font.name for font in font_manager.fontManager.ttflist}
    font_families = ["DejaVu Sans"]
    font_families.extend(
        family for family in ("Noto Sans SC", "Noto Sans CJK SC")
        if family in installed_families
    )

    params: dict[str, Any] = {
        "font.family": font_families,
        "font.size": font_size,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    }
    if overrides:
        params.update(overrides)
    mpl.rcParams.update(params)


def save_publication_figure(
    fig: plt.Figure,
    path: str | os.PathLike[str],
    *,
    dpi: int = 300,
    formats: Sequence[str] = ("pdf", "png"),
    bbox_inches: Any = "tight",
    facecolor: str | None = "white",
    transparent: bool | None = False,
    align_rotated_xticks: bool = True,
    close: bool = False,
) -> list[Path]:
    """Save a figure in requested publication formats and optionally close it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if align_rotated_xticks:
        for ax in fig.axes:
            for tick in ax.get_xticklabels():
                if tick.get_rotation():
                    tick.set(rotation_mode="anchor", ha="right")
    options: dict[str, Any] = {"dpi": dpi, "bbox_inches": bbox_inches}
    if facecolor is not None:
        options["facecolor"] = facecolor
    if transparent is not None:
        options["transparent"] = transparent
    written = []
    for ext in formats:
        destination = target.with_suffix(f".{ext.lstrip('.')}")
        fig.savefig(destination, **options)
        written.append(destination)
    if close:
        plt.close(fig)
    return written


def style_embedding_axis(
    axis,
    coordinates: np.ndarray,
    *,
    padding_fraction: float = 0.045,
    elevation: float = 20,
    azimuth: float = -60,
) -> None:
    """Format a 2D or orthographic 3D embedding subplot cleanly."""
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    padding = np.maximum((upper - lower) * padding_fraction, 1e-9)
    axis.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
    axis.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
    if coordinates.shape[1] == 3:
        axis.set_zlim(lower[2] - padding[2], upper[2] + padding[2])
        axis.set_proj_type("ortho")
        axis.view_init(elev=elevation, azim=azimuth)
        axis.set_box_aspect(np.maximum(upper - lower, 1e-9))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_zticks([])
        axis.grid(False)
        for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate_axis.set_pane_color((.97, .97, .97, 1))
            coordinate_axis.line.set_color(".65")
            coordinate_axis.line.set_linewidth(.4)
        axis.set_xlabel("X", fontsize=5.5, labelpad=-10)
        axis.set_ylabel("Y", fontsize=5.5, labelpad=-10)
        axis.set_zlabel("Z", fontsize=5.5, labelpad=-10)
        return
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def draw_3d_direction_key(
    axis,
    *,
    origin: tuple[float, float] = (-0.10, 0.16),
    length: float = 0.20,
    color: str = "#555555",
    fontsize: float = 6,
) -> None:
    """Draw scale-free coordinate orientation arrows matching a 3D camera."""
    elevation, azimuth = np.deg2rad([axis.elev, axis.azim])
    directions = (
        (-np.sin(azimuth), -np.sin(elevation) * np.cos(azimuth)),
        (np.cos(azimuth), -np.sin(elevation) * np.sin(azimuth)),
        (0, np.cos(elevation)),
    )
    origin_arr = np.asarray(origin, dtype=float)
    for label, direction in zip(("x", "y", "z"), directions):
        vec = np.asarray(direction, dtype=float)
        endpoint = origin_arr + length * vec
        axis.annotate(
            "",
            xy=endpoint,
            xytext=origin_arr,
            xycoords=axis.transAxes,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "linewidth": .5,
                "mutation_scale": 4,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            annotation_clip=False,
        )
        text_position = endpoint + 0.045 * vec / max(np.linalg.norm(vec), 1e-9)
        axis.text2D(
            *text_position,
            label,
            transform=axis.transAxes,
            fontsize=fontsize,
            color=color,
            ha="center",
            va="center",
            clip_on=False,
        )


def should_plot_epoch(cfg: DefaultConfig, epoch: int) -> bool:
    """Select epoch snapshots without controlling final figures or exports."""
    return (
        cfg.verbose >= 2
        and cfg.layout_snapshot_every not in (0, None)
        and (epoch in (0, 1) or epoch % cfg.layout_snapshot_every == 0
             or epoch == cfg.layout_epochs)
    )


def _resolve_discrete_auto_cmap(n_classes: int) -> mcolors.Colormap:
    """Return a qualitative palette sized for ``n_classes`` without adjacent collisions."""
    if n_classes <= 10:
        return plt.get_cmap("tab10")
    if n_classes <= 20:
        return plt.get_cmap("tab20")
    palette = (
        list(plt.get_cmap("tab20").colors)
        + list(plt.get_cmap("tab20b").colors)
        + list(plt.get_cmap("tab20c").colors)
    )
    if n_classes > len(palette):
        extra = n_classes - len(palette)
        for index in range(extra):
            hue = (index * 0.618033988749895) % 1.0
            sat, val = (0.85, 0.90) if index % 2 == 0 else (0.65, 0.78)
            palette.append((*mcolors.hsv_to_rgb((hue, sat, val)), 1.0))
    return mcolors.ListedColormap(palette[:n_classes], name=f"discrete_{n_classes}")


def _plot_labeled_points(
    points: np.ndarray,
    labels: Tensor | Iterable[int] | None,
    label_metadata: dict | None,
    config: DefaultConfig | None,
    *,
    vis_dim: int,
    title: str | None,
    cmap: str | None,
) -> plt.Figure:
    if labels is None:
        labels_np = np.zeros(len(points), dtype=np.int64)
        if label_metadata is None:
            label_metadata = {"type": "discrete", "n_unique": 1, "n_classes": 1}
    elif isinstance(labels, Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(list(labels))

    if label_metadata is None:
        n_unique = len(np.unique(labels_np))
        label_type = "discrete" if n_unique <= 100 else "continuous"
        label_metadata = {"type": label_type, "n_unique": n_unique}

    if cmap is None:
        cmap = config.cmap if config is not None else "auto"

    label_type = label_metadata["type"]
    auto_cmap = (cmap == "auto")
    if auto_cmap:
        n_classes = label_metadata.get("n_classes", len(np.unique(labels_np)))
        cmap = "viridis" if label_type == "continuous" else _resolve_discrete_auto_cmap(n_classes)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d") if vis_dim == 3 else fig.add_subplot(111)
    cbar_kwargs = {'shrink': 0.5} if vis_dim == 3 else {}
    if vis_dim == 3:
        ax.grid(False)
        for pane_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane_axis.pane.fill = False
            pane_axis.pane.set_edgecolor("none")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

    point_coords = (points[:, 0], points[:, 1])
    if vis_dim == 3:
        point_coords = point_coords + (points[:, 2],)

    if label_type == "discrete":
        n_classes = label_metadata.get("n_classes", len(np.unique(labels_np)))
        inverse_map = label_metadata.get("inverse_map", {})
        cmap = cmap if isinstance(cmap, mcolors.Colormap) else plt.get_cmap(cmap)
        if auto_cmap and n_classes > 20:
            norm = mcolors.BoundaryNorm(np.arange(n_classes + 1) - 0.5, n_classes)
        else:
            norm = mcolors.Normalize(vmin=0, vmax=max(n_classes - 1, 1))
        scatter = ax.scatter(
            *point_coords,
            c=labels_np,
            cmap=cmap,
            norm=norm,
            s=10,
            alpha=0.6,
            edgecolors='none',
        )

        if n_classes <= 20:
            class_ids = np.arange(n_classes)
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker='o',
                    linestyle='',
                    color='none',
                    markerfacecolor=cmap(norm(class_id)),
                    markeredgecolor='none',
                    markersize=6,
                )
                for class_id in class_ids
            ]
            legend_labels = [f"Class {inverse_map.get(int(class_id), int(class_id))}"
                             for class_id in class_ids]
            ax.legend(
                handles=handles,
                labels=legend_labels,
                loc='center left',
                bbox_to_anchor=(1, 0.5),
                frameon=True,
                fontsize=8,
                markerscale=2,
            )
        else:
            sm = plt.cm.ScalarMappable(
                cmap=cmap,
                norm=norm,
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, **cbar_kwargs)
            class_ids = np.linspace(0, n_classes - 1, 5, dtype=int)
            cbar.set_ticks(class_ids)
            cbar.set_ticklabels([str(inverse_map.get(int(class_id), int(class_id)))
                                for class_id in class_ids])
            cbar.set_label('Class', rotation=270, labelpad=15)

    else:
        default_label = config.color_by if isinstance(config, TimeSeriesConfig) else "Value"
        colorbar_label = label_metadata.get("color_by", default_label)
        norm = mcolors.Normalize(0, 1) if "normalization" in label_metadata else None
        # Time colors span the displayed split; physical input labels keep shared bounds.
        if colorbar_label == "time" and len(labels_np) and labels_np.max() > labels_np.min():
            norm = mcolors.Normalize(float(labels_np.min()), float(labels_np.max()))
        scatter = ax.scatter(
            *point_coords,
            c=labels_np,
            cmap=cmap,
            norm=norm,
            s=10,
            alpha=0.6,
            edgecolors='none',
        )
        cbar = plt.colorbar(scatter, ax=ax, **cbar_kwargs)

        if "normalization" in label_metadata:
            norm_info = label_metadata["normalization"]
            min_val = norm_info["min"]
            max_val = norm_info["max"]
            n_ticks = 5
            tick_positions = np.linspace(norm.vmin, norm.vmax, n_ticks)
            tick_labels = [f'{min_val + t * (max_val - min_val):.6g}'
                          for t in tick_positions]
            cbar.set_ticks(tick_positions)
            cbar.set_ticklabels(tick_labels)
        cbar.set_label(colorbar_label, rotation=270, labelpad=15)

    if title:
        ax.set_title(title, fontsize=14, pad=20)

    if vis_dim == 2:
        ax.axis('off')
        ax.set_aspect('equal')
        plt.tight_layout()

    return fig


def plot_embedding(
    data: Tensor | np.ndarray,
    labels: Tensor | Iterable[int] | None,
    save_dir: str | None = None,
    epoch: int | None = None,
    *,
    vis_dim: int = 2,
    filename: str | None = None,
    title: str | None = None,
    dpi: int | None = None,
    label_metadata: dict | None = None,
    config: DefaultConfig | None = None,
    cmap: str | None = None,
) -> str | None:
    """
    Plot precomputed embedding coordinates. Adapts to discrete/continuous
    labels and to 2D/3D via ``vis_dim``.

    Parameters
    ----------
    data : Tensor | np.ndarray
        Precomputed embedding coordinates of shape ``(N, D)``, where
        ``D >= vis_dim``.
    labels : Tensor | Iterable[int] | None
        Labels (normalized). If None, all points are treated as a single class.
    save_dir : str | None
        Save directory. If None, ``plt.show()`` is called and ``None`` is returned.
    epoch : int | None
        Current epoch, used to build the default filename when provided.
    vis_dim : int
        Plot dimensionality. Must be 2 or 3.
    filename : str | None
        Output filename. Defaults to ``epoch_{epoch:03d}{_3d}.png`` when an
        epoch is provided, otherwise ``embedding{_3d}.png``.
    title : str | None
        Plot title.
    dpi : int | None
        DPI for the saved image. Defaults to 150 for 3D, 100 for 2D.
    label_metadata : dict | None
        Label metadata from ``normalize_labels()``.
    config : Any | None
        Config object with colormap settings.
    cmap : str | None
        Explicit colormap override; otherwise use config.cmap or "auto".
        Auto selects viridis for continuous labels and tab10/tab20 for classes.
    """
    if vis_dim not in (2, 3):
        raise ValueError("vis_dim must be 2 or 3.")
    if dpi is None:
        dpi = 150 if vis_dim == 3 else 100

    points = data.detach().cpu().numpy() if isinstance(data, Tensor) else np.asarray(data)
    if points.ndim != 2 or points.shape[1] < vis_dim:
        raise ValueError(
            f"Expected coordinates with shape (N, >= {vis_dim}), got {points.shape}."
        )

    fig = _plot_labeled_points(
        points,
        labels,
        label_metadata,
        config,
        vis_dim=vis_dim,
        title=title,
        cmap=cmap,
    )

    if save_dir is None:
        plt.show()
        return None

    os.makedirs(save_dir, exist_ok=True)
    if filename is None:
        suffix = "_3d" if vis_dim == 3 else ""
        filename = (
            f"epoch_{epoch:03d}{suffix}.png"
            if epoch is not None
            else f"embedding{suffix}.png"
        )
    save_path = os.path.join(save_dir, filename)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return save_path


def _to_numpy(data: Tensor | np.ndarray, *, preserve_dtype: bool = False) -> np.ndarray:
    """Adapt display/layout data, retaining mask/query dtype when requested."""
    if isinstance(data, Tensor):
        data = data.detach().cpu()
        return data.numpy() if preserve_dtype else data.float().numpy()
    return np.asarray(data, dtype=None if preserve_dtype else np.float32)


def plot_landmark_embedding(
    points: Tensor | np.ndarray, labels: Tensor | None, occupied: Tensor,
    save_dir: str, *, config: DefaultConfig, filename: str,
    label_metadata: dict | None = None,
) -> str | None:
    """Render occupied landmark coordinates with already aggregated labels."""
    coordinates = _to_numpy(points, preserve_dtype=True)
    visible = _to_numpy(occupied, preserve_dtype=True)
    return plot_embedding(
        coordinates[visible], labels, save_dir, vis_dim=config.vis_dim,
        filename=filename, label_metadata=label_metadata, config=config,
    )


def save_interpolation_plot(
    samples: "Tensor | np.ndarray",
    save_dir: str,
    *,
    filename: str = "interpolation.png",
    n_samples: int | None = None,
    img_shape: tuple[int, ...] | None = None,
    dpi: int = 150,
    continuous_cmap: str = "gray",
    display_range: tuple[float, float] | None = None,
) -> str:
    sample_np = _to_numpy(samples)
    n = sample_np.shape[0] if n_samples is None else min(n_samples, sample_np.shape[0])
    sample_np = sample_np[:n]
    if n < 1 or not np.isfinite(sample_np).all():
        raise ValueError('Interpolation samples must be nonempty and finite.')
    if display_range is None:
        low, high = float(sample_np.min()), float(sample_np.max())
        if high == low:
            high = low + 1.0
    else:
        low, high = display_range
        if not np.isfinite((low, high)).all() or high <= low:
            raise ValueError('display_range must contain finite increasing bounds.')

    if img_shape is not None:
        sample_np = sample_np.reshape((n,) + img_shape)
    elif sample_np.ndim in (1, 2):
        flat_dim = sample_np.shape[-1] if sample_np.ndim == 2 else sample_np.shape[0]
        side = int(flat_dim ** 0.5)
        if side * side == flat_dim:
            sample_np = sample_np.reshape(n, side, side)

    fig, axes = plt.subplots(1, n, figsize=(n * 1.2, 1.5))
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        img = np.clip((sample_np[i] - low) / (high - low), 0, 1)
        if img.ndim == 3 and img.shape[0] in (1, 3, 4):
            img = np.transpose(img, (1, 2, 0)).squeeze(-1) if img.shape[0] == 1 else np.transpose(img, (1, 2, 0))
        cmap = continuous_cmap if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
        ax.axis("off")

    fig.tight_layout(pad=0.2)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_loss_curve(
    history: "Iterable[dict[str, Any]]",
    save_dir: str,
    *,
    series: "Iterable[tuple[str, str]]",
    filename: str = "training_loss.png",
    title: str = "Training loss",
    xlabel: str = "epoch",
    ylabel: str = "loss",
    x_key: str = "epoch",
    dpi: int = 300,
) -> str | None:
    """
    Plot one or more loss curves from a training ``history`` list.

    Parameters
    ----------
    history : Iterable[dict]
        The per-epoch records produced during training. Each record is a dict
        of metric name -> value (e.g. ``{"epoch": 0.0, "transformer_loss": ...}``).
    save_dir : str
        Directory to save the figure into. Created if missing.
    series : Iterable[tuple[str, str]]
        Pairs of ``(history_key, legend_label)``. Each key is read from every
        record; missing/None values are skipped so partially-populated metrics
        still plot.
    filename : str
        Output file name.
    title, xlabel, ylabel : str
        Axis/figure labels.
    x_key : str
        History key to use for the x-axis. Falls back to the record index when
        the key is absent.

    Returns
    -------
    str | None
        Path to the saved figure, or ``None`` if ``history`` was empty.
    """
    records = list(history)
    if not records:
        return None

    series = list(series)
    fig, ax = plt.subplots(figsize=(8, 6))
    plotted = False

    for key, label in series:
        xs: list[float] = []
        ys: list[float] = []
        for idx, record in enumerate(records):
            value = record.get(key)
            if value is None:
                continue
            x_val = record.get(x_key, idx)
            xs.append(float(x_val))
            ys.append(float(value))
        if ys:
            ax.plot(xs, ys, label=label)
            plotted = True

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if plotted:
        ax.legend(loc="upper right")
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_mean_activity(
    data: Tensor | np.ndarray,
    output_path: str | os.PathLike[str],
    *,
    series_labels: Iterable[str | int] | None = None,
    title: str | None = None,
    x_label: str = "Time bin",
    y_label: str = "Mean activity across channels",
    legend_title: str | None = None,
    cmap: str = "tab10",
    dpi: int = 150,
    verbose: int = 0,
) -> str:
    """Plot channel-mean activity for one or more time series.

    ``data`` may have shape ``(T, C)`` for one series or ``(N, T, C)``
    for multiple series. When ``verbose >= 3``, the mean activity is also
    saved beside the figure as a wide CSV with one row per time point.
    """
    if isinstance(data, Tensor):
        data_np = data.detach().cpu().float().numpy()
    else:
        data_np = np.asarray(data, dtype=np.float32)
    if data_np.ndim == 2:
        data_np = data_np[None, ...]
    elif data_np.ndim != 3:
        raise ValueError(
            "data must have shape (T, C) or (N, T, C), "
            f"got {data_np.shape}."
        )
    if any(size == 0 for size in data_np.shape):
        raise ValueError("data dimensions must be non-empty.")
    if not np.isfinite(data_np).all():
        raise ValueError("data must contain only finite values.")
    if isinstance(verbose, bool) or not isinstance(verbose, int):
        raise TypeError("verbose must be an integer.")

    n_series = data_np.shape[0]
    if series_labels is None:
        labels = (
            ["mean_activity"]
            if n_series == 1
            else [f"series_{index}" for index in range(n_series)]
        )
        show_legend = n_series > 1
    else:
        labels = list(series_labels)
        if len(labels) != n_series:
            raise ValueError(
                "series_labels must contain one label per series, "
                f"got {len(labels)} labels for {n_series} series."
            )
        show_legend = True

    activity = data_np.mean(axis=2)
    color_map = plt.get_cmap(cmap)
    use_modulo_colors = isinstance(color_map, mcolors.ListedColormap) and color_map.N <= 20
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for series_index, (series_activity, label) in enumerate(
        zip(activity, labels, strict=True)
    ):
        if use_modulo_colors:
            series_color = color_map(series_index % color_map.N)
        else:
            color_pos = 0.0 if n_series <= 1 else series_index / (n_series - 1)
            series_color = color_map(color_pos)
        ax.plot(
            series_activity,
            color=series_color,
            linewidth=1.4,
            label=str(label),
        )
    if title is not None:
        ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if show_legend:
        ax.legend(title=legend_title, ncol=min(4, n_series), fontsize=8)
    fig.tight_layout()

    save_path = os.fspath(output_path)
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)

    if verbose >= 3:
        csv_path = os.path.splitext(save_path)[0] + ".csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timepoint", *[str(label) for label in labels]])
            for timepoint, values in enumerate(activity.T.tolist()):
                writer.writerow([timepoint, *values])

    return save_path


def plot_confusion_matrix(
    matrix: np.ndarray,
    save_dir: str | None = None,
    filename: str = "confusion_matrix.png",
    class_names: Sequence | None = None,
    *,
    ax=None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    xlabel: str | None = "Predicted",
    ylabel: str | None = "True",
    interpolation: str = "nearest",
    xtick_rotation: float = 0,
):
    """Render a precomputed square confusion matrix onto an axis or standalone file."""
    cm = np.asarray(matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError("Expected a nonempty square confusion matrix.")
    labels = list(class_names) if class_names is not None else list(range(len(cm)))
    if len(labels) != len(cm):
        raise ValueError("class_names must match the confusion matrix size.")

    standalone = ax is None
    if standalone and save_dir is None:
        raise ValueError("save_dir is required when ax is None.")
    fig = None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels) - 1)))

    artist = ax.imshow(cm, vmin=vmin, vmax=vmax, cmap=cmap, interpolation=interpolation)
    tick_kw = {"rotation": xtick_rotation} if xtick_rotation else {}
    ax.set_xticks(range(len(labels)), labels, **tick_kw)
    ax.set_yticks(range(len(labels)), labels)
    if standalone:
        fig.colorbar(artist, ax=ax)

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if not standalone:
        return artist

    os.makedirs(save_dir, exist_ok=True)
    fig.tight_layout()
    save_path = os.path.join(save_dir, filename)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
