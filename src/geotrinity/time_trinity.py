from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from . import config as config_types
from .trinity import Trinity, LayoutResult
from .transformer import TokenAutoencoder
from .utils.labels import normalize_labels
from .utils.timeseries import _compute_window_starts, _window_relative_offsets, stitch_windows


# ─────────────────────────────────────────────────────────────────────────────
# TimeTrinity
# ─────────────────────────────────────────────────────────────────────────────

class TimeTrinity(Trinity):
    """
    Trinity specialised for raw time-series data with derived windows.

    Input shape
    -----------
    train_data  : (total_T, C) or (N_trial, T_trial, C)
                  raw time series or trial-local time series
    train_labels: (total_T,) for 2D data or (N_trial,) / (N_trial, T_trial)
                  for 3D data, optional

    Derived state
    -------------
    train_windows_data     : (N_win, T_win, C)
    train_window_labels    : (N_win,)
    train_window_metadata  : raw labels, label metadata, and window indices

    Model path
    ----------
    TokenAutoencoder consumes train_windows_data, reconstructs windows,
    and full-series reconstruction is produced by overlap-averaged stitching.
    """

    _prepare_method_name: str = "prepare_delay_diffusion_space()"
    _transformer_architecture_fields = tuple(
        field for field in Trinity._transformer_architecture_fields
        if field != 'image_patch_size'
    ) + ('time_patch_size',)

    _diffusion_config_fields = Trinity._diffusion_config_fields + (
        "time_steps", "tau", "stride", "ensure_full_coverage",
    )
    _checkpoint_extra_fields = (
        'train_window_labels', 'train_window_metadata',
    )

    def __init__(
        self,
        train_data: Tensor,
        train_labels: Tensor | None = None,
        test_data: Tensor | None = None,
        test_labels: Tensor | None = None,
        config: config_types.TimeSeriesConfig | None = None,
        logger: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = config_types.TimeSeriesConfig()
        if kwargs:
            config = config.replace(**kwargs)

        if train_data.dim() not in (2, 3):
            raise ValueError(
                f"TimeTrinity expects raw train_data of shape (total_T, C) or "
                f"(N_trial, T_trial, C), "
                f"got {tuple(train_data.shape)}."
            )
        if test_data is not None and test_data.dim() not in (2, 3):
            raise ValueError(
                f"TimeTrinity expects raw test_data of shape (total_T_test, C) or "
                f"(N_trial_test, T_trial, C), "
                f"got {tuple(test_data.shape)}."
            )
        super().__init__(
            train_data=train_data,
            train_labels=train_labels,
            test_data=test_data,
            test_labels=test_labels,
            config=config,
            logger=logger,
        )

        self.train_windows_data: Tensor | None = None
        self.train_window_labels: Tensor | None = None
        self.train_window_metadata: dict[str, Any] = {}

        self.test_windows_data: Tensor | None = None
        self.test_window_labels: Tensor | None = None
        self.test_window_metadata: dict[str, Any] = {}
        self._forecast_cache: dict[str, Any] | None = None

    def _reset_fitted_state(self) -> None:
        super()._reset_fitted_state()
        self._forecast_cache = None

    # ── Window preparation ───────────────────────────────────────────────────

    @staticmethod
    def _slice_metadata_values(values: Any, indices: Tensor) -> Any:
        """Slice per-trial or per-timepoint metadata; invalid inputs must fail."""
        cpu_indices = indices.detach().cpu()
        if not isinstance(values, (Tensor, list, tuple)) and hasattr(values, 'tolist'):
            try:
                values = torch.as_tensor(values, device='cpu')
            except (TypeError, ValueError):
                # Text/object arrays keep their original values as Python lists.
                values = values.tolist()
        if torch.is_tensor(values):
            return values.detach().cpu()[cpu_indices].detach().clone()
        if isinstance(values, (list, tuple)):
            return [values[int(i)] for i in cpu_indices.tolist()]
        raise TypeError("Metadata values must be a Tensor, array-like container, list, or tuple.")

    @staticmethod
    def _label_shapes(data: Tensor) -> set[tuple[int, ...]]:
        if data.ndim == 3:
            return {(data.shape[0],), (data.shape[0], data.shape[1])}
        return Trinity._label_shapes(data)

    def _build_windows_for_split(
        self,
        data: Tensor,
        labels_raw: Tensor | None,
        *,
        time_steps: int,
        tau: int,
        stride: int,
        ensure_full_coverage: bool,
        color_by: str,
        metadata: dict[str, Any] | None,
        go_cue: int,
        label_type: str,
        label_map: dict | None = None,
        normalization: dict[str, float] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Build delay-embedding windows, normalized labels, and metadata for one data split."""
        self._validate_input_labels(data, labels_raw)
        if data.dim() not in (2, 3):
            raise ValueError(
                "window data must have shape (T, C) or (N_trial, T, C), "
                f"got {tuple(data.shape)}."
            )

        sequences = data.unsqueeze(0) if data.dim() == 2 else data
        n_trials, total_T, n_channels = sequences.shape
        starts_1d, relative_offsets, span = _compute_window_starts(
            total_T,
            time_steps,
            stride,
            tau=tau,
            ensure_full_coverage=ensure_full_coverage,
            device=data.device,
        )
        out_len = total_T - span
        n_per_trial = starts_1d.shape[0]
        gather_1d = starts_1d[:, None] + relative_offsets[None, :]
        # Vectorized window extraction avoids the 2x peak memory spike of per-trial lists + torch.cat.
        if time_steps == 1 and (not ensure_full_coverage or (out_len - 1) % stride == 0):
            if n_trials == 1:
                windows = sequences[0, ::stride].unsqueeze(1)
            else:
                windows = sequences[:, ::stride, :].unsqueeze(2).reshape(
                    n_trials * n_per_trial, 1, n_channels,
                )
        elif n_trials == 1:
            windows = sequences[0][gather_1d]
        else:
            windows = sequences[:, gather_1d, :].reshape(
                n_trials * n_per_trial, time_steps, n_channels,
            )

        starts = starts_1d.repeat(n_trials)
        centers = starts + span // 2
        ends = starts + span
        trial_indices = torch.arange(n_trials, dtype=torch.long, device=data.device).repeat_interleave(
            n_per_trial
        )
        gather_indices = gather_1d.repeat(n_trials, 1)

        if color_by == "time" or labels_raw is None:
            window_labels_raw = centers
        else:
            window_labels_raw = self._select_window_labels(
                data, labels_raw.to(data.device), trial_indices, centers)

        resolved_label_type = "continuous" if color_by == "time" else label_type
        window_labels, window_label_metadata = normalize_labels(
            window_labels_raw,
            label_type=resolved_label_type,
            label_map=label_map,
            normalization=normalization,
        )
        window_label_metadata["color_by"] = color_by

        window_metadata: dict[str, Any] = {
            "labels_raw": window_labels_raw.detach().clone(),
            "label_metadata": window_label_metadata,
            "starts": starts.detach().clone(),
            "centers": centers.detach().clone(),
            "ends": ends.detach().clone(),
            "trial_indices": trial_indices.detach().clone(),
            "gather_indices": gather_indices.detach().clone(),
            "time_steps": torch.as_tensor(time_steps),
            "tau": torch.as_tensor(tau),
            "stride": torch.as_tensor(stride),
            "ensure_full_coverage": torch.as_tensor(ensure_full_coverage),
            "go_cue": torch.as_tensor(go_cue),
        }
        if metadata:
            for key, values in metadata.items():
                if key in window_metadata:
                    raise ValueError(f"metadata key '{key}' is reserved.")
                time_indices = trial_indices if data.dim() == 3 else centers
                window_metadata[key] = self._slice_metadata_values(
                    values,
                    time_indices,
                )

        return windows, window_labels.to(data.device), window_metadata

    @staticmethod
    def _merge_window_label_vocabulary(train_metadata: dict, test_metadata: dict) -> None:
        """Share class IDs without changing either split's value/normalization metadata."""
        train_labels = train_metadata['label_metadata']
        if train_labels['type'] == 'discrete':
            test_labels = test_metadata['label_metadata']
            train_labels.update({key: test_labels[key]
                                 for key in ('label_map', 'inverse_map', 'n_classes')})

    def _restore_checkpoint_extras(self, checkpoint: dict[str, Any]) -> None:
        """Restore training windows, relabel current inputs and rebuild test windows."""
        for name in self._checkpoint_extra_fields:
            setattr(self, name, checkpoint[name])
        saved_windows = checkpoint.get('train_windows_data')
        if self.train_window_labels is not None:
            self.train_window_labels = self.train_window_labels.to(self.device)
        self.test_windows_data, self.test_window_labels, self.test_window_metadata = None, None, {}
        if saved_windows is not None:
            self.train_windows_data = saved_windows.to(self.device)
        elif self.train_window_metadata:
            if 'trial_indices' not in self.train_window_metadata or 'gather_indices' not in self.train_window_metadata:
                raise ValueError("Checkpoint window metadata must contain trial_indices and gather_indices.")
            trial_indices = self._integer_indices(
                self.train_window_metadata['trial_indices'], 'trial_indices', self.device,
            )
            gather_indices = self._integer_indices(
                self.train_window_metadata['gather_indices'], 'gather_indices', self.device,
            )
            sequences = self.train_data.unsqueeze(0) if self.train_data.dim() == 2 else self.train_data
            n_trials, total_T, _ = sequences.shape
            if (
                trial_indices.ndim != 1
                or gather_indices.ndim != 2
                or gather_indices.shape[0] != trial_indices.shape[0]
                or gather_indices.shape[1] < 1
            ):
                raise ValueError("Checkpoint window index metadata has invalid shape.")
            if (trial_indices < 0).any() or (trial_indices >= n_trials).any():
                raise ValueError("Checkpoint trial_indices are outside train_data range.")
            if (gather_indices < 0).any() or (gather_indices >= total_T).any():
                raise ValueError("Checkpoint gather_indices are outside train_data range.")
            self.train_windows_data = sequences[trial_indices[:, None], gather_indices]
        else:
            self.train_windows_data = None
        if self.train_windows_data is None:
            return
        self._validate_input_labels(self.train_data, self.train_labels_raw)
        metadata = dict(self.train_window_metadata)
        for key in ("starts", "centers", "ends", "trial_indices", "gather_indices"):
            value = metadata.get(key)
            if torch.is_tensor(value):
                metadata[key] = value.to(self.device)
        metadata["centers"] = (metadata["starts"] + metadata["ends"]) // 2
        if metadata.get("label_metadata", {}).get("color_by") not in {"input", "time"}:
            raise ValueError("Checkpoint window metadata must contain a valid color_by.")
        centers = metadata["centers"]
        color_by = metadata["label_metadata"]["color_by"]
        labels = self.train_labels_raw
        if color_by == "time" or labels is None:
            labels_raw = centers
        else:
            labels_raw = self._select_window_labels(
                self.train_data, labels.to(centers.device), metadata['trial_indices'], centers)
        self.train_window_labels, label_metadata = normalize_labels(
            labels_raw, label_type="continuous" if color_by == "time" else "auto")
        self.train_window_labels = self.train_window_labels.to(self.device)
        label_metadata["color_by"] = color_by
        metadata["labels_raw"] = labels_raw.detach().to(self.device).clone()
        metadata["label_metadata"] = label_metadata
        self.train_window_metadata = metadata
        if self.test_data is None:
            return
        stride = int(metadata['stride'])
        full_coverage = bool(metadata['ensure_full_coverage'])
        self.test_windows_data, self.test_window_labels, self.test_window_metadata = self._build_windows_for_split(
            self.test_data, self.test_labels_raw,
            time_steps=self.train_windows_data.shape[1],
            tau=int(metadata['tau']), stride=stride, ensure_full_coverage=full_coverage,
            color_by=metadata['label_metadata']['color_by'], metadata=None,
            go_cue=int(metadata['go_cue']), label_type=metadata['label_metadata']['type'],
            label_map=metadata['label_metadata'].get('label_map'),
            normalization=metadata['label_metadata'].get('normalization'),
        )
        self._merge_window_label_vocabulary(metadata, self.test_window_metadata)

    def _prepare_windows(
        self,
        *,
        tau: int = 1,
        stride: int = 1,
        ensure_full_coverage: bool = False,
        color_by: str = "input",
        metadata: dict[str, Any] | None = None,
        test_metadata: dict[str, Any] | None = None,
        go_cue: int = 0,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Prepare delay-embedding windows ``[x_t, x_(t-tau), ...]`` per trial.

        ``color_by='input'`` propagates the supplied time-point or trial
        labels (falling back to time points when labels are absent), whereas
        ``color_by='time'`` uses the earlier window center as a continuous
        time label. Window ends remain separate forecast anchors.

        Trial averaging and channel standardization intentionally happen before
        constructing ``TimeTrinity`` and are not part of this method.
        """
        if isinstance(tau, bool) or not isinstance(tau, int) or tau < 1:
            raise ValueError("tau must be a positive integer.")
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer.")
        if not isinstance(ensure_full_coverage, bool):
            raise TypeError("ensure_full_coverage must be a bool.")
        if not isinstance(color_by, str) or color_by not in {"input", "time"}:
            raise ValueError("color_by must be one of: input, time.")
        if isinstance(go_cue, bool) or not isinstance(go_cue, int):
            raise TypeError("go_cue must be an integer.")
        if self.test_data is not None and self.test_data.dim() != self.train_data.dim():
            raise ValueError("train_data and test_data must have the same number of dimensions.")

        cfg = self.config
        time_steps = cfg.time_steps
        if isinstance(time_steps, bool) or not isinstance(time_steps, int) or time_steps < 1:
            raise ValueError("config.time_steps must be a positive integer.")

        train_windows, train_labels, train_metadata = self._build_windows_for_split(
            self.train_data,
            self.train_labels_raw,
            time_steps=time_steps,
            tau=tau,
            stride=stride,
            ensure_full_coverage=ensure_full_coverage,
            color_by=color_by,
            metadata=metadata,
            go_cue=go_cue,
            label_type="auto",
        )

        if self.test_data is not None:
            test_windows, test_labels, resolved_test_metadata = self._build_windows_for_split(
                self.test_data,
                self.test_labels_raw,
                time_steps=time_steps,
                tau=tau,
                stride=stride,
                ensure_full_coverage=ensure_full_coverage,
                color_by=color_by,
                metadata=test_metadata,
                go_cue=go_cue,
                label_type=train_metadata['label_metadata']['type'],
                label_map=train_metadata['label_metadata'].get('label_map'),
                normalization=train_metadata['label_metadata'].get('normalization'),
            )
            self._merge_window_label_vocabulary(train_metadata, resolved_test_metadata)
        else:
            test_windows = None
            test_labels = None
            resolved_test_metadata = {}

        self.train_windows_data = train_windows
        self.train_window_labels = train_labels
        self.train_window_metadata = train_metadata
        self.test_windows_data = test_windows
        self.test_window_labels = test_labels
        self.test_window_metadata = resolved_test_metadata
        self._reset_fitted_state()

        self._log(
            f"[Window] train_windows={tuple(train_windows.shape)}, "
            f"time_steps={time_steps}, tau={tau}, stride={stride}, "
            f"full_coverage={ensure_full_coverage}, color_by={color_by}",
            level=1,
        )
        return train_windows, train_labels, train_metadata

    def prepare_delay_diffusion_space(
        self,
        *,
        tau: int | None = None,
        stride: int | None = None,
        ensure_full_coverage: bool | None = None,
        color_by: str | None = None,
        metadata: dict[str, Any] | None = None,
        test_metadata: dict[str, Any] | None = None,
        go_cue: int = 0,
        config: config_types.TimeSeriesConfig | None = None,
        **kwargs: Any,
    ) -> Tensor | None:
        """Build delay windows and immediately prepare their diffusion space.

        Configuration overrides are resolved before window construction so
        ``time_steps`` and label settings are shared by both stages.
        """
        overrides = dict(kwargs)
        overrides.update({name: value for name, value in (
            ("tau", tau), ("stride", stride),
            ("ensure_full_coverage", ensure_full_coverage), ("color_by", color_by),
        ) if value is not None})
        cfg = (self.config if config is None else config).replace(**overrides)
        candidate = copy(self)
        candidate.config = cfg
        candidate._prepare_windows(
            tau=cfg.tau, stride=cfg.stride,
            ensure_full_coverage=cfg.ensure_full_coverage, color_by=cfg.color_by,
            metadata=metadata,
            test_metadata=test_metadata,
            go_cue=go_cue,
        )
        candidate._validate_diffusion_config(cfg, candidate.train_windows_data)
        previous = self.__dict__.copy()
        try:
            self.__dict__ = candidate.__dict__
            result = super().prepare_diffusion_space(config=cfg)
            if self.kernel_features is not None and self.kernel_features.shape[0] != self.train_windows_data.shape[0]:
                raise RuntimeError(
                    "Diffusion probability row count does not match train_windows_data."
                )
            return result
        except BaseException:
            self.__dict__ = previous
            raise

    def prepare_diffusion_space(
        self,
        config: config_types.TimeSeriesConfig | None = None,
        **kwargs: Any,
    ) -> None:
        """Prevent accidentally running diffusion on the unwindowed raw data."""
        raise RuntimeError(
            "TimeTrinity uses prepare_delay_diffusion_space(); "
            "prepare_diffusion_space() is only available on Trinity."
        )

    # ── Override 1: build TokenAutoencoder ─────────────────────────────────

    def _build_transformer_model(
        self,
        cfg: config_types.TimeSeriesConfig,
    ) -> TokenAutoencoder:
        train_windows = self._require_train_windows()
        n_channels = train_windows.shape[2]
        time_steps = train_windows.shape[1]

        model_config = cfg.replace()
        if self.transformer_model is not None:
            self._validate_transformer_reuse(
                model_config, train_windows.shape[1:])
            return self.transformer_model
        model = TokenAutoencoder(
            model_config,
            input_shape=train_windows.shape[1:],
            time_patch_size=cfg.time_patch_size,
            min_val=float(train_windows.amin().item()),
            max_val=float(train_windows.amax().item()),
        ).to(self.device)
        self.transformer_model = model
        self.transformer_config = model_config.replace()
        self._transformer_input_shape = tuple(train_windows.shape[1:])
        return model

    def _training_inputs(self) -> Tensor:
        return self._require_train_windows()

    def _training_labels(self) -> Tensor | None:
        return self.train_window_labels

    def _training_raw_labels(self) -> Tensor | None:
        return self.train_window_metadata.get("labels_raw")

    def _training_label_metadata(self) -> dict[str, Any]:
        return self.train_window_metadata.get("label_metadata", self.label_metadata)

    def _diffusion_input_tensors(self) -> dict[str, Tensor]:
        return {
            "train_data": self.train_data,
            "train_windows_data": self._require_train_windows(),
        }

    def _evaluation_inputs(self) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
        """Encode prepared windows; timepoint labels are not classification targets."""
        train_windows = self._require_train_windows()
        if self.test_data is not None and self.test_windows_data is None:
            raise RuntimeError("Test windows are missing; prepare them before evaluation.")
        train_labels = (
            self.train_window_metadata["labels_raw"]
            if self.train_window_metadata["label_metadata"]["type"] == "discrete" else None
        )
        test_labels = (
            self.test_window_metadata["labels_raw"]
            if self.test_windows_data is not None
            and self.test_window_metadata["label_metadata"]["type"] == "discrete" else None
        )
        return train_windows, train_labels, self.test_windows_data, test_labels

    def _restore_evaluation_reconstruction(self, reconstruction: Tensor, *, split: str) -> Tensor:
        """Overlap-average windows onto all original bins, independently per trial."""
        data = getattr(self, f"{split}_data")
        metadata = getattr(self, f"{split}_window_metadata")
        length = data.shape[1] if data.ndim == 3 else data.shape[0]
        result = stitch_windows(reconstruction, metadata['gather_indices'], length,
                                trial_indices=metadata['trial_indices'])
        return result['series'].reshape(data.shape)

    def _require_train_windows(self) -> Tensor:
        if self.train_windows_data is None:
            raise RuntimeError("Call prepare_delay_diffusion_space() before this operation.")
        return self.train_windows_data

    @staticmethod
    def _select_window_labels(data: Tensor, labels: Tensor, trial_indices: Tensor,
                              centers: Tensor) -> Tensor:
        """Select supplied labels by cached window indices, retaining label device.

        Callers own shape validation and missing-label policy: preparation may
        use time labels as a fallback, while explicit input coloring must fail.
        """
        times = centers.to(labels.device)
        if data.ndim == 2:
            return labels[times]
        trials = trial_indices.to(labels.device)
        return labels[trials] if labels.ndim == 1 else labels[trials, times]

    def _window_coloring(
        self, split: str, mode: str, *, include_raw: bool = False,
    ) -> tuple[Tensor, dict] | tuple[Tensor, dict, Tensor]:
        """Use training scales and a shared category vocabulary for both splits."""
        def input_labels(name):
            labels = getattr(self, f'{name}_labels_raw')
            if labels is None:
                raise ValueError(f"color_by='input' requires original {name} labels.")
            metadata = getattr(self, f'{name}_window_metadata')
            return self._select_window_labels(getattr(self, f'{name}_data'), labels,
                                              metadata['trial_indices'], metadata['centers'])

        if mode == "time":
            train_meta = self.train_window_metadata
            split_meta = getattr(self, f"{split}_window_metadata")
            train_raw = train_meta["centers"]
            raw = split_meta["centers"]
            _, metadata = normalize_labels(train_raw, label_type="continuous")
        else:
            train_raw = input_labels("train")
            _, metadata = normalize_labels(train_raw)
            raw = train_raw if split == "train" else input_labels(split)
            if metadata["type"] == "discrete" and self.test_labels_raw is not None:
                _, metadata = normalize_labels(
                    input_labels("test"), label_type="discrete",
                    label_map=metadata["label_map"],
                )
        labels, metadata = normalize_labels(
            raw, label_type=metadata["type"], label_map=metadata.get("label_map"),
            normalization=metadata.get("normalization"),
        )
        metadata["color_by"] = mode
        if include_raw:
            return labels, metadata, raw.detach()
        return labels, metadata

    def _resolve_window_colorings(self, split, n_points, labels, color_by):
        """Resolve input/time views without changing the active layout context."""
        if color_by is not None and labels is not None:
            raise ValueError("Pass color_by or explicit aligned labels, not both.")
        metadata = getattr(self, f"{split}_window_metadata")
        if color_by is None:
            label_metadata = metadata.get("label_metadata", self.train_window_metadata.get(
                "label_metadata", self.label_metadata))
            plot_labels = getattr(self, f"{split}_window_labels")
            if labels is not None:
                raw_labels = labels.detach()
                if split == 'test' and self._latent_label_metadata is not None:
                    label_metadata = self._latent_label_metadata
                plot_labels, label_metadata = self._normalize_layout_labels(labels, n_points, label_metadata)
            else:
                raw_labels = metadata.get("labels_raw")
            colorings = [(None, plot_labels, label_metadata, raw_labels)]
        else:
            modes = (color_by,) if isinstance(color_by, str) else color_by
            if (not isinstance(modes, tuple) or not modes
                    or any(not isinstance(mode, str) or mode not in {"input", "time"} for mode in modes)
                    or len(set(modes)) != len(modes)):
                raise ValueError("color_by must be 'input', 'time', or a nonempty tuple of unique modes.")
            if not metadata:
                raise ValueError(f"Prepared {split} windows are required for color_by.")
            colorings = [(mode, *self._window_coloring(split, mode, include_raw=True)) for mode in modes]
        source = 'custom' if labels is not None else 'default' if color_by is None else None
        return colorings, source

    def _rebind_layout_label_metadata(self) -> None:
        """Refresh prepared input/time colors while retaining custom display mappings."""
        if self._latent_label_source == 'default':
            self._latent_label_metadata = self.train_window_metadata['label_metadata']
        elif self._latent_label_source in {'input', 'time'}:
            if self._latent_label_source == 'input' and self.train_labels_raw is None:
                # Saved colors must not require optional annotations for model loading.
                # Explicit input-coloring requests still validate labels in _window_coloring.
                return
            _, self._latent_label_metadata = self._window_coloring('train', self._latent_label_source)

    def _plot_layout_embedding(
        self, points, labels, output_dir, *, cfg, stage, filename, epoch=None,
        label_metadata=None,
    ) -> None:
        colorings = self._latent_plot_colorings if stage == "latent" else None
        if colorings is not None and epoch is not None:
            # Progress snapshots use the configured coloring once; final views
            # may still show each explicitly requested coloring.
            _, values, metadata, *_ = next(
                (view for view in colorings if view[0] == cfg.color_by), colorings[0])
            return super()._plot_layout_embedding(
                points, values, output_dir, cfg=cfg, stage=stage, filename=filename,
                epoch=epoch, label_metadata=metadata,
            )
        if colorings is None:
            return super()._plot_layout_embedding(
                points, labels, output_dir, cfg=cfg, stage=stage, filename=filename,
                epoch=epoch, label_metadata=label_metadata,
            )
        for mode, values, metadata, *_ in colorings:
            path = Path(filename)
            stem = path.stem
            view_filename = filename
            if mode is not None:
                suffix = "_3d" if stem.endswith("_3d") else ""
                stem = stem[:-3] if suffix else stem
                view_filename = f"{stem}_by_{mode}{suffix}{path.suffix}"
            super()._plot_layout_embedding(
                points, values, output_dir, cfg=cfg, stage=stage, filename=view_filename,
                epoch=epoch, label_metadata=metadata,
            )

    def fit_latent_layout(
        self,
        latent: torch.Tensor,
        labels: torch.Tensor | None = None,
        config: config_types.TimeSeriesConfig | None = None,
        *,
        color_by: str | tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> LayoutResult:
        """Fit once; use raw aligned labels or color_by for input/time views."""
        colorings, source = self._resolve_window_colorings('train', len(latent), labels, color_by)
        with self._layout_color_context(labels, len(latent), split='train',
                                        colorings=colorings, source=source) as plot_labels:
            return super().fit_latent_layout(
                latent,
                labels=plot_labels,
                config=config,
                **kwargs,
            )

    def transform_latent_layout(
        self,
        latent: torch.Tensor,
        labels: torch.Tensor | None = None,
        config: config_types.TimeSeriesConfig | None = None,
        *,
        color_by: str | tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> LayoutResult:
        """Project once; raw aligned labels or color_by select display labels only."""
        colorings, source = self._resolve_window_colorings('test', len(latent), labels, color_by)
        with self._layout_color_context(labels, len(latent), split='test',
                                        colorings=colorings, source=source) as plot_labels:
            return super().transform_latent_layout(
                latent,
                labels=plot_labels,
                config=config,
                **kwargs,
            )

    def export_latent_layout(
        self,
        config: config_types.TimeSeriesConfig | None = None,
        *,
        color_by: str | tuple[str, ...] | None = ("input", "time"),
    ) -> None:
        """Re-export saved training coordinates with current window labels.

        No encoding, fitting, or projection is performed. PNG/CSV output follows
        ``verbose`` and the fitted single/multiple-layout directory convention;
        an explicit config may select the output directory and display settings.
        """
        if not self.latent_layouts:
            raise RuntimeError("No saved latent layouts; call fit_latent_layout() first.")
        methods = tuple(self.latent_layouts)
        fitted_cfg = next(iter(self._latent_layout_states.values()))[0]
        base_cfg = fitted_cfg.replace(
            output_dir=self.output_dir,
            vis_method=methods if self._latent_layout_multi else methods[0],
        ) if config is None else config
        cfg = self._resolve_config(base_cfg)
        requested = (cfg.vis_method,) if isinstance(cfg.vis_method, str) else tuple(cfg.vis_method)
        if requested != methods or cfg.vis_dim != fitted_cfg.vis_dim:
            raise ValueError("vis_method and vis_dim must match the saved latent layouts.")
        n_points = len(self._require_train_windows())
        if any(points.shape != (n_points, cfg.vis_dim) for points in self.latent_layouts.values()):
            raise ValueError("Saved latent layouts must align with the prepared training windows.")
        colorings, source = self._resolve_window_colorings('train', n_points, None, color_by)
        previous_source = self._latent_label_source
        try:
            with self._layout_color_context(None, n_points, split='train',
                                           colorings=colorings, source=source) as labels:
                for method, points in self.latent_layouts.items():
                    output = Path(cfg.output_dir)
                    if self._latent_layout_multi:
                        output = output / method
                    self._export_layout_outputs(
                        points, labels, cfg.replace(vis_method=method), stage='latent',
                        split='train', history=None, output_dir=str(output),
                    )
        finally:
            self._latent_label_source = previous_source

    @staticmethod
    def _integer_indices(values, name: str, device) -> Tensor:
        indices = torch.as_tensor(values, device=device)
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f'{name} must contain integers.')
        return indices.to(dtype=torch.long)

    def reconstruct(
        self,
        windows: Tensor | None = None,
        *,
        output: str = 'series',
        trial_indices: Tensor | None = None,
        gather_indices: Tensor | None = None,
        total_length: int | None = None,
        return_windows: bool = False,
    ) -> dict[str, Tensor]:
        """Reconstruct windows or complete sequences using one result dictionary.

        output='windows' returns {'windows': decoded_windows}. output='series'
        returns series (trial,time,channel), integer coverage and original trial
        IDs, optionally decoded windows. A single continuous sequence retains a
        leading trial dimension of one. Explicit windows require complete trial
        and gather metadata plus length when requesting series.
        """
        if output not in ('windows', 'series'):
            raise ValueError("output must be 'windows' or 'series'.")
        if output == 'windows':
            if trial_indices is not None or gather_indices is not None or total_length is not None:
                raise ValueError('Stitching metadata applies only to output=series.')
            target = self._require_train_windows() if windows is None else windows
            return {'windows': self.decode(self.encode(target, output_device=self.device))}
        if windows is None:
            if trial_indices is not None or gather_indices is not None:
                raise ValueError('Explicit metadata requires explicit windows.')
            windows = self._require_train_windows()
            missing = [key for key in ('trial_indices', 'gather_indices') if key not in self.train_window_metadata]
            if missing:
                raise RuntimeError('Training window metadata is missing required fields: ' + ', '.join(missing))
            trial_indices = self.train_window_metadata['trial_indices']
            gather_indices = self.train_window_metadata['gather_indices']
            if total_length is None:
                total_length = self.train_data.shape[1] if self.train_data.ndim == 3 else self.train_data.shape[0]
        elif trial_indices is None or gather_indices is None or total_length is None:
            raise ValueError('Explicit windows require trial_indices, gather_indices and total_length.')
        decoded = self.decode(self.encode(windows, output_device=self.device), output_device=self.device)
        result = stitch_windows(decoded, gather_indices, total_length, trial_indices=trial_indices)
        if return_windows:
            result['windows'] = decoded
        return {key: value.detach().cpu() for key, value in result.items()}

    def _aligned_trial_latents(self, trial_ids, latent: Tensor | None, *, minimum_trials=1):
        if self.transformer_model is None or self.transformer_config is None:
            raise RuntimeError('Call train_transformer() before interpolate_trials().')
        windows = self._require_train_windows()
        metadata = self.train_window_metadata
        ids = self._integer_indices(metadata['trial_indices'], 'trial_indices', self.device)
        times = self._integer_indices(metadata['centers'], 'centers', self.device)
        gather = self._integer_indices(metadata['gather_indices'], 'gather_indices', self.device)
        if ids.shape != (len(windows),) or times.shape != ids.shape or gather.shape != windows.shape[:2]:
            raise ValueError('Cached temporal metadata does not align with training windows.')
        pool = torch.unique(ids, sorted=True) if trial_ids is None else self._integer_indices(
            trial_ids, 'trial_ids', self.device)
        if pool.ndim != 1 or not len(pool) or len(torch.unique(pool)) != len(pool):
            raise ValueError('trial_ids must be a nonempty vector of distinct original IDs.')
        if len(pool) < minimum_trials:
            raise ValueError(f'At least {minimum_trials} distinct source trials are required.')
        rows, reference_times, reference_gather = [], None, None
        for trial_id in pool:
            selected = torch.nonzero(ids == trial_id, as_tuple=True)[0]
            if not len(selected):
                raise ValueError(f'Unknown trial ID: {int(trial_id)}.')
            selected = selected[torch.argsort(times[selected])]
            t, g = times[selected], gather[selected]
            if len(torch.unique(t)) != len(t):
                raise ValueError('Duplicate temporal samples in a trial.')
            if reference_times is None:
                reference_times, reference_gather = t, g
            elif not torch.equal(t, reference_times) or not torch.equal(g, reference_gather):
                raise ValueError('Trial trajectories must have identical time and window support; no automatic interpolation.')
            rows.append(selected)
        # Encode all training windows independently before grouping trial trajectories.
        # A supplied latent must have the same row order as train_windows_data.
        latent = self.encode(windows, output_device=self.device) if latent is None else latent
        if (not isinstance(latent, Tensor) or latent.shape != (len(windows), self.transformer_config.emb_dim)
                or not latent.is_floating_point() or not torch.isfinite(latent).all()):
            raise ValueError('latent must align with all training windows and the fitted latent dimension.')
        latent = latent.to(self.device)
        bank = torch.stack([latent[index] for index in rows])
        return bank, pool.to(latent.device), reference_times, reference_gather

    def _decode_trial_latents(self, latent, gather, *, return_windows=False, return_latent=False):
        n, length, dim = latent.shape
        windows = self.decode(latent.reshape(-1, dim), output_device=self.device).to(self.device)
        result = stitch_windows(
            windows, gather.to(windows.device).repeat(n, 1),
            self.train_data.shape[1] if self.train_data.ndim == 3 else self.train_data.shape[0],
            trial_indices=torch.arange(n, device=windows.device).repeat_interleave(length))
        if return_windows:
            result['windows'] = windows.reshape(n, length, *windows.shape[1:])
        if return_latent:
            result['latent'] = latent
        return {key: value.detach().cpu() for key, value in result.items()}

    def interpolate_trials(
        self,
        *,
        trial_ids=None,
        weights=None,
        n_samples: int | None = None,
        weight_range=(0.1, 0.9),
        seed: int = 123,
        mode: str = 'vp',
        latent: Tensor | None = None,
        return_windows: bool = False,
        return_latent: bool = False,
    ) -> dict[str, Any]:
        """Interpolate high-dimensional trial latents, then decode and stitch.

        Specify exactly two trial_ids with weights for deterministic interpolation,
        or n_samples for random two-parent mixtures from a candidate pool. weights
        and n_samples are mutually exclusive. Omitting both uses weights
        (0.25,0.5,0.75) between exactly two sources. Source IDs are supplied
        through the keyword-only trial_ids argument. ``mode='vp'`` (default)
        uses variance-preserving interpolation around the pool mean when
        interpolating from >=3 candidate trials; pass ``mode='linear'`` for
        standard convex linear interpolation.

        A supplied latent must equal encode(train_windows_data) in row order.
        The entire bank is encoded automatically otherwise. No layout is used.
        Grouping, interpolation and window stitching use the model device;
        returned tensors are on CPU.
        """
        if n_samples is not None:
            self._validate_interpolation_params(
                weights, n_samples, weight_range, seed, device='cpu',
            )
        else:
            if trial_ids is None or torch.as_tensor(trial_ids).shape != (2,):
                raise ValueError('Explicit interpolation requires exactly two trial_ids.')
            weights = (0.25, 0.5, 0.75) if weights is None else weights
        bank, pool, times, gather = self._aligned_trial_latents(trial_ids, latent, minimum_trials=2)
        sampled = self.interpolate_latent(bank, weights=weights, n_samples=n_samples,
                                          weight_range=weight_range, seed=seed, mode=mode)
        interpolated = sampled['latent']
        parents, coefficients = pool[sampled['parent_indices']], sampled['weights']
        result = self._decode_trial_latents(interpolated, gather,
                                           return_windows=return_windows, return_latent=return_latent)
        result.update(parent_trials=parents.detach().cpu(), weights=coefficients.detach().cpu(),
                      time_index=times.detach().cpu(), mode=sampled['mode'])
        if n_samples is not None:
            result['seed'] = seed
        return result

    @staticmethod
    def _locally_linear_step(
        query: Tensor,
        source_latents: Tensor,
        target_latents: Tensor,
        k: int,
        reg: float = 1e-3,
    ) -> Tensor:
        """Advance query latents by 1 step via kernel-regularized locally linear barycentric transport."""
        mid = k // 2
        nearest, indices = torch.cdist(
            query, source_latents, compute_mode='donot_use_mm_for_euclid_dist',
        ).topk(k, dim=1, largest=False, sorted=True)
        median = (
            nearest[:, mid : mid + 1]
            if k % 2 == 1
            else 0.5 * (nearest[:, mid - 1 : mid] + nearest[:, mid : mid + 1])
        )
        zero_median = median <= 0
        safe_scale = torch.where(zero_median, torch.ones_like(median), median)
        ratio = (nearest / safe_scale).clamp_max(1e6)
        theta = torch.softmax(-0.5 * ratio.square(), dim=1)

        # Exact matches reproduce observed 1-step transitions identically.
        exact = nearest == 0
        has_exact = exact.any(dim=1, keepdim=True)
        exact_weights = exact.to(nearest.dtype) / exact.sum(dim=1, keepdim=True).clamp_min(1)

        src_nb = source_latents[indices]  # (B, k, d)
        tgt_nb = target_latents[indices]  # (B, k, d)

        if k == 1:
            return tgt_nb[:, 0, :]

        # Solve min_{sum w = 1} ||q - sum w_b z_b||^2 + reg * scale * sum w_b^2 / theta_b
        # in float64 for numerical stability of the k x k Gram system.
        diff = (src_nb - query.unsqueeze(1)).double()  # (B, k, d)
        gram = torch.bmm(diff, diff.transpose(1, 2))  # (B, k, k)
        trace_scale = gram.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-12)  # (B,)
        inv_theta = theta.double().clamp_min(1e-6).reciprocal()
        diag_reg = (float(reg) * trace_scale.unsqueeze(1)) * inv_theta  # (B, k)
        gram_reg = gram + torch.diag_embed(diag_reg)
        ones = torch.ones((query.shape[0], k, 1), device=query.device, dtype=torch.float64)
        sol = torch.linalg.solve(gram_reg, ones).squeeze(-1)  # (B, k)
        denom = sol.sum(dim=1, keepdim=True)
        valid = torch.isfinite(sol).all(dim=1, keepdim=True) & (denom.abs() > 1e-12)
        ll_weights = torch.where(valid, sol / torch.where(valid, denom, torch.ones_like(denom)), theta.double())
        weights = torch.where(has_exact, exact_weights, ll_weights.to(dtype=query.dtype))
        return (weights.unsqueeze(-1) * tgt_nb).sum(dim=1)

    def forecast(
        self,
        history: Tensor,
        pred_len: int = 1,
        n_neighbors: int | None = None,
        *,
        method: str = "locally_linear",
        reg: float = 1e-3,
        return_latent: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Forecast future states from a chronological observed history.

        The method trains no prediction model and never updates the encoder or
        decoder. It extracts the final delay window using the ``time_steps`` and
        ``tau`` settings from training preparation, caches one single-step
        transition table ``(z_j, z_{j+1})``, and advances ``pred_len`` raw time
        bins using kernel-regularized locally linear barycentric transport:

        - ``method="locally_linear"`` (default): rolls out purely in latent
          space via locally linear barycentric transport (exact on local affine
          flows and observed 1-step transitions) and batch-decodes once.
        - ``method="closed_loop"``: at each horizon step, decodes the newest
          predicted state, appends it to the rolling delay history, and
          re-encodes the updated delay window with the frozen encoder to
          project back onto the learned delay-window manifold.

        ``history`` must be ordered oldest-to-newest and have shape ``(T, C)``
        for one series or ``(N, T, C)`` for a batch. The returned tensor always
        retains a batch dimension.

        Returns
        -------
        Tensor or tuple[Tensor, Tensor]
            Future states shaped ``(N, pred_len, C)``.
            When ``return_latent=True``, the corresponding latent tensor shaped
            ``(N, pred_len, emb_dim)`` is returned second.
        """
        if isinstance(pred_len, bool) or not isinstance(pred_len, int):
            raise TypeError("pred_len must be an integer.")
        if pred_len < 1:
            raise ValueError("pred_len must be positive.")
        if n_neighbors is None:
            n_neighbors = 15
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int):
            raise TypeError("n_neighbors must be an integer or None.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be positive.")
        if method not in ("locally_linear", "closed_loop"):
            raise ValueError(
                f"Unsupported forecast method {method!r}; expected 'locally_linear' or 'closed_loop'."
            )
        if isinstance(reg, bool) or not isinstance(reg, (int, float)) or not torch.isfinite(torch.as_tensor(reg, dtype=torch.float64)) or reg <= 0:
            raise ValueError("reg must be a finite positive number.")
        train_windows = self._require_train_windows()
        if history.dim() == 2:
            history = history.unsqueeze(0)
        elif history.dim() != 3:
            raise ValueError("history must have shape (T, C) or (N, T, C).")
        if history.shape[2] != train_windows.shape[2]:
            raise ValueError(
                f"Expected history with {train_windows.shape[2]} channels, "
                f"got {history.shape[2]}."
            )

        tau_value = self.train_window_metadata["tau"]
        tau = int(tau_value.item()) if torch.is_tensor(tau_value) else int(tau_value)
        time_steps = train_windows.shape[1]
        required_history = (time_steps - 1) * tau + 1
        if history.shape[1] < required_history:
            raise ValueError(
                f"history must contain at least {required_history} time points "
                f"for time_steps={time_steps}, tau={tau}."
            )
        relative_offsets = _window_relative_offsets(time_steps, tau, history.device)
        span = int(relative_offsets.max().item())
        window_indices = history.shape[1] - 1 - span + relative_offsets
        input_windows = history.index_select(1, window_indices)

        trial_indices = self.train_window_metadata.get("trial_indices")
        ends = self.train_window_metadata.get("ends")
        stride_value = self.train_window_metadata.get("stride")
        if trial_indices is None or ends is None or stride_value is None:
            raise RuntimeError(
                "Training window metadata must contain trial_indices, ends, "
                "and stride."
            )
        training_stride = int(stride_value.item()) if torch.is_tensor(stride_value) else int(stride_value)
        if training_stride < 1:
            raise RuntimeError("Training window stride must be positive.")

        # Encoding uses the already-trained, fixed representation. No forecast
        # loss or optimizer is introduced into representation learning.
        query_latent = self.encode(input_windows, output_device=self.device).to(device=self.device, dtype=torch.float32)
        latent_device = query_latent.device
        # Track tensor identity and in-place updates, including optimizer steps.
        # Keep owners in the cache so Python cannot recycle their identities.
        owners = [self.transformer_model, train_windows, trial_indices, ends,
                  self.train_data]
        tensors = owners[1:] + list(self.transformer_model.parameters()) + list(self.transformer_model.buffers())
        key = (id(self.transformer_model), training_stride, time_steps, tau,
               tuple((id(t), t._version) if torch.is_tensor(t) else None for t in tensors))
        cache = getattr(self, '_forecast_cache', None)
        if cache is None or cache['key'] != key:
            if training_stride == 1:
                forecast_latent = self.encode(train_windows, output_device=self.device).to(device=self.device, dtype=torch.float32)
                forecast_trials = trial_indices
                forecast_timepoints = ends
            else:
                sequences = (
                    self.train_data.unsqueeze(0)
                    if self.train_data.dim() == 2
                    else self.train_data
                )
                latent_rows, trial_rows, time_rows = [], [], []
                offsets = _window_relative_offsets(time_steps, tau, self.train_data.device)
                span = int(offsets.max().item())
                batch_size = int(self.config.resolved_eval_batch_size)
                if batch_size < 1:
                    raise ValueError("eval_batch_size must be positive.")
                for trial, sequence in enumerate(sequences):
                    count = len(sequence) - span
                    if count <= 0:
                        raise ValueError("Training sequence is too short for forecast windows.")
                    for start in range(0, count, batch_size):
                        starts = torch.arange(
                            start, min(start + batch_size, count), device=sequence.device)
                        windows = sequence[starts[:, None] + offsets[None, :]]
                        latent_rows.append(self.encode(windows, output_device=self.device).to(device=self.device, dtype=torch.float32))
                        del windows
                    trial_rows.append(torch.full(
                        (count,), trial, dtype=torch.long,
                    ))
                    time_rows.append(torch.arange(count) + span)
                forecast_latent = torch.cat(latent_rows, dim=0)
                forecast_trials = torch.cat(trial_rows, dim=0)
                forecast_timepoints = torch.cat(time_rows, dim=0)

            trials = forecast_trials.detach().cpu().tolist()
            times = forecast_timepoints.detach().cpu().tolist()
            if len(set(zip(trials, times))) != len(times):
                raise ValueError('Forecast requires unique (trial, timepoint) training windows.')
            lookup = {(int(trial), int(t)): i for i, (trial, t) in enumerate(zip(trials, times, strict=True))}
            pairs = [
                (source, lookup[(int(trial), int(t) + 1)])
                for source, (trial, t) in enumerate(zip(trials, times, strict=True))
                if (int(trial), int(t) + 1) in lookup
            ]
            if not pairs:
                raise ValueError('No same-trial one-step training transitions are available for forecasting.')
            pair_tensor = torch.tensor(pairs, dtype=torch.long, device=self.device)
            source_latents = forecast_latent.index_select(0, pair_tensor[:, 0])
            target_latents = forecast_latent.index_select(0, pair_tensor[:, 1])
            cache = dict(
                key=key,
                owners=owners,
                source_latents=source_latents,
                target_latents=target_latents,
            )
            self._forecast_cache = cache

        source_latents = cache['source_latents'].to(latent_device)
        target_latents = cache['target_latents'].to(latent_device)
        k = min(n_neighbors, len(source_latents))
        batch_size = int(self.config.resolved_eval_batch_size)
        if batch_size < 1:
            raise ValueError("eval_batch_size must be positive.")

        if method == "locally_linear":
            batches = []
            for start in range(0, len(query_latent), batch_size):
                current = query_latent[start:start + batch_size]
                horizon_latents = []
                for _ in range(pred_len):
                    current = self._locally_linear_step(
                        current, source_latents, target_latents, k, reg=reg,
                    )
                    horizon_latents.append(current)
                batches.append(torch.stack(horizon_latents, dim=1))
            latent_forecast = torch.cat(batches, dim=0)
            flat_latent = latent_forecast.reshape(-1, latent_forecast.shape[-1])
            decoded_windows = self.decode(flat_latent, output_device=self.device).reshape(
                history.shape[0],
                pred_len,
                train_windows.shape[1],
                train_windows.shape[2],
            )
            # Delay windows are ordered newest-to-oldest, so index 0 holds the newest state.
            predictions = decoded_windows[:, :, 0, :].detach().cpu()
            latent_forecast = latent_forecast.detach().cpu()
            return (predictions, latent_forecast) if return_latent else predictions

        # Closed-loop delay-window rollout: decode newest state, shift history, re-encode.
        pred_batches, latent_batches = [], []
        rel_offsets_dev = _window_relative_offsets(time_steps, tau, latent_device)
        tail_history = history[:, -required_history:, :].to(device=latent_device, dtype=torch.float32)
        for start in range(0, len(query_latent), batch_size):
            end = min(start + batch_size, len(query_latent))
            current = query_latent[start:end]
            rolling = tail_history[start:end]  # (b, required_history, C)
            horizon_preds, horizon_latents = [], []
            for _ in range(pred_len):
                next_latent = self._locally_linear_step(
                    current, source_latents, target_latents, k, reg=reg,
                )
                decoded_win = self.decode(next_latent, output_device=latent_device).to(dtype=torch.float32)
                next_state = decoded_win[:, 0, :]  # (b, C)
                horizon_preds.append(next_state)
                if required_history > 1:
                    rolling = torch.cat((rolling[:, 1:, :], next_state.unsqueeze(1)), dim=1)
                else:
                    rolling = next_state.unsqueeze(1)
                next_window = rolling.index_select(1, rel_offsets_dev)
                current = self.encode(next_window, output_device=latent_device).to(device=latent_device, dtype=torch.float32)
                horizon_latents.append(current)
            pred_batches.append(torch.stack(horizon_preds, dim=1))
            latent_batches.append(torch.stack(horizon_latents, dim=1))
        predictions = torch.cat(pred_batches, dim=0).detach().cpu()
        latent_forecast = torch.cat(latent_batches, dim=0).detach().cpu()
        return (predictions, latent_forecast) if return_latent else predictions

