import torch
import torch.nn.functional as F
from torch import Tensor


def _window_relative_offsets(
    window_size: int,
    tau: int,
    device: torch.device,
) -> Tensor:
    """Return newest-to-oldest element offsets within each delay window."""
    return torch.arange(
        window_size - 1, -1, -1, device=device, dtype=torch.long,
    ) * tau


def _compute_window_starts(
    total_T: int,
    window_size: int,
    stride: int = 1,
    *,
    tau: int = 1,
    ensure_full_coverage: bool = False,
    device: torch.device,
) -> tuple[Tensor, Tensor, int]:
    """Validate delay parameters and return window starts, offsets, and span."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")
    if tau < 1:
        raise ValueError("tau must be >= 1.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")

    relative_offsets = _window_relative_offsets(window_size, tau, device)
    span = int(relative_offsets.max().item())
    out_len = total_T - span
    if out_len <= 0:
        raise ValueError(
            f"series has {total_T} bins, but window_size={window_size}, tau={tau} "
            f"requires more than {span} bins."
        )

    starts_list = list(range(0, out_len, stride))
    final_start = out_len - 1
    if ensure_full_coverage and starts_list[-1] != final_start:
        starts_list.append(final_start)
    starts = torch.tensor(starts_list, dtype=torch.long, device=device)
    return starts, relative_offsets, span


def create_windows(
    data: Tensor,
    window_size: int,
    stride: int = 1,
    *,
    tau: int = 1,
    ensure_full_coverage: bool = False,
    return_index: str | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Convert one 2D time series into fixed-length delay-embedding windows.

    Parameters
    ----------
    data        : (total_T, C) raw time series on any device
    window_size : number of delay coordinates per window
    stride      : step between successive window starts
    tau         : delay spacing between coordinates
    ensure_full_coverage: append the final valid window when stride leaves a tail
    return_index: one of "start", "center", "end". Defaults to "end".

    Returns
    -------
    windows : (N_win, window_size, C)
    indices : (N_win,) long tensor, selected by ``return_index``.
    """
    if data.dim() != 2:
        raise ValueError(
            f"create_windows expects data of shape (total_T, C), got {tuple(data.shape)}."
        )
    if return_index is None:
        return_index = "end"
    if return_index not in {"start", "center", "end"}:
        raise ValueError("return_index must be one of: start, center, end.")

    total_T = data.shape[0]
    starts, relative_offsets, span = _compute_window_starts(
        total_T, window_size, stride, tau=tau,
        ensure_full_coverage=ensure_full_coverage, device=data.device,
    )
    out_len = total_T - span
    if window_size == 1 and (not ensure_full_coverage or (out_len - 1) % stride == 0):
        windows = data[::stride].unsqueeze(1)
    else:
        gather_indices = starts[:, None] + relative_offsets[None, :]
        windows = data[gather_indices]

    start_indices = starts
    center_indices = starts + span // 2
    end_indices = starts + span

    if return_index == "start":
        indices = start_indices
    elif return_index == "center":
        indices = center_indices
    else:
        indices = end_indices
    return windows, indices


def stitch_windows(
    windows: Tensor,
    gather_indices: Tensor,
    total_length: int,
    *,
    trial_indices: Tensor | None = None,
) -> dict[str, Tensor]:
    """Overlap-average windows into complete sequences, independently per trial.

    gather_indices maps each window entry to its original time bin, including
    reversed delay coordinates. Omitted trial_indices denotes one sequence.
    Return series (trial,time,channel), integer coverage and sorted trial IDs.
    Every time bin must be covered. Results retain input device and floating
    dtype; accumulation uses float64 and preserves gradients.
    """
    if (not isinstance(windows, Tensor) or windows.ndim != 3
            or not windows.is_floating_point() or min(windows.shape) < 1
            or not torch.isfinite(windows).all()):
        raise ValueError('windows must be a nonempty finite floating (window,time,channel) tensor.')
    if isinstance(total_length, bool) or not isinstance(total_length, int) or total_length < 1:
        raise ValueError('total_length must be a positive integer.')
    gather = torch.as_tensor(gather_indices, device=windows.device)
    ids = (torch.zeros(len(windows), dtype=torch.long, device=windows.device)
           if trial_indices is None else torch.as_tensor(trial_indices, device=windows.device))
    for name, indices in (('gather_indices', gather), ('trial_indices', ids)):
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f'{name} must contain integers.')
    gather, ids = gather.long(), ids.long()
    if ids.shape != (len(windows),) or gather.shape != windows.shape[:2]:
        raise ValueError('Window and trial/gather metadata shapes must align.')
    if torch.any(gather < 0) or torch.any(gather >= total_length):
        raise ValueError('gather_indices are outside trial support.')
    unique_ids = torch.unique(ids, sorted=True)
    series, coverage = [], []
    for trial_id in unique_ids:
        mask = ids == trial_id
        flat_indices = gather[mask].reshape(-1)
        restored = torch.zeros(total_length, windows.shape[2], dtype=torch.float64, device=windows.device)
        counts = torch.zeros(total_length, dtype=torch.long, device=windows.device)
        restored.index_add_(0, flat_indices, windows[mask].double().reshape(-1, windows.shape[2]))
        counts.index_add_(0, flat_indices, torch.ones_like(flat_indices))
        if torch.any(counts == 0):
            raise RuntimeError('Some time points are not covered by any window.')
        series.append((restored / counts[:, None]).to(windows.dtype))
        coverage.append(counts)
    return dict(series=torch.stack(series), coverage=torch.stack(coverage), trial_ids=unique_ids)


def savgol_filter(data, valid_mask, *, window_length=5, polyorder=2, long_gap_threshold=3):
    """Fill missing frames and SG-smooth one subject's (time, ROI) data.

    Invalid values are ignored. Interior gaps use linear interpolation; edges
    use nearest valid values. Return float64 tensors and boolean quality masks
    on the input device. Edges use polynomial fits to the first/last window.
    """
    x = torch.as_tensor(data)
    if x.is_complex():
        raise ValueError('Expected real-valued data.')
    x = x.to(dtype=torch.float64)
    valid = torch.as_tensor(valid_mask, device=x.device)
    if x.ndim != 2 or x.shape[1] == 0 or valid.shape != (len(x),) or valid.dtype != torch.bool:
        raise ValueError('Expected (time, ROI) data and a boolean frame mask.')
    for name, value in [('window_length', window_length), ('polyorder', polyorder),
                        ('long_gap_threshold', long_gap_threshold)]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{name} must be an integer.')
    if window_length < 3 or window_length % 2 != 1 or window_length > len(x):
        raise ValueError('window_length must be odd, >=3 and <= frame count.')
    if not 0 <= polyorder < window_length - 1 or long_gap_threshold < 1:
        raise ValueError('Require 0 <= polyorder < window_length-1 and positive gap threshold.')
    if valid.sum() < 2 or not torch.isfinite(x[valid]).all():
        raise ValueError('At least two finite valid frames per ROI are required.')
    positions = torch.arange(len(x), device=x.device)
    valid_positions = positions[valid]
    insertion = torch.searchsorted(valid_positions, positions)
    left = valid_positions[(insertion - 1).clamp(0, len(valid_positions) - 1)]
    right = valid_positions[insertion.clamp(0, len(valid_positions) - 1)]
    fraction = ((positions - left).to(x.dtype) / (right - left).clamp_min(1)).clamp(0, 1)
    interpolated = x[left] * (1 - fraction[:, None]) + x[right] * fraction[:, None]
    filled = torch.where(valid[:, None], x, interpolated)

    missing = ~valid
    long_gap = torch.zeros_like(valid)
    boundary = torch.zeros_like(valid)
    changes = torch.diff(torch.cat((valid.new_zeros(1), missing, valid.new_zeros(1))).to(torch.int8))
    starts = (changes == 1).nonzero().flatten().tolist()
    ends = (changes == -1).nonzero().flatten().tolist()
    for start, end in zip(starts, ends):
        long_gap[start:end] = end - start > long_gap_threshold
        boundary[start:end] = start == 0 or end == len(x)
    radius = window_length // 2
    support_start = (positions - radius).clamp(0, len(x) - window_length)
    window_positions = torch.arange(window_length, device=x.device)
    indices = support_start[:, None] + window_positions
    powers = torch.arange(polyorder + 1, device=x.device)
    basis = ((window_positions.to(x.dtype) - radius) / radius)[:, None].pow(powers)
    evaluation = ((positions - support_start - radius).to(x.dtype) / radius)[:, None].pow(powers)
    weights = evaluation @ torch.linalg.pinv(basis)
    smoothed = (weights[:, :, None] * filled[indices]).sum(dim=1)
    influenced = missing[indices].any(dim=1)
    return filled, smoothed, {'valid': valid.clone(), 'imputed': missing,
                             'long_gap': long_gap, 'boundary_fill': boundary,
                             'sg_influenced_by_imputation': influenced}


def gaussian_smooth(
    data: Tensor,
    sigma: float,
    *,
    truncate: float = 4.0,
    causal: bool = False,
) -> Tensor:
    """Smooth a 2D (time, channel) or 3D (trial, time, channel) series along time.

    Applies a normalized non-negative 1D Gaussian kernel with edge-replicate
    padding independently per channel and per trial. Preserves input shape,
    device, floating dtype (promoting integer inputs to float32), and
    non-negativity for spike-count to firing-rate conversion.
    """
    x = torch.as_tensor(data)
    if x.is_complex():
        raise ValueError("gaussian_smooth expects real-valued data.")
    if x.ndim not in (2, 3) or min(x.shape) < 1:
        raise ValueError(
            "gaussian_smooth expects nonempty 2D (time, channel) or 3D "
            f"(trial, time, channel) data, got {tuple(x.shape)}."
        )
    if (
        isinstance(sigma, bool)
        or not isinstance(sigma, (int, float))
        or not torch.isfinite(torch.as_tensor(sigma, dtype=torch.float64, device="cpu"))
        or sigma < 0
    ):
        raise ValueError("sigma must be a finite nonnegative number.")
    if (
        isinstance(truncate, bool)
        or not isinstance(truncate, (int, float))
        or not torch.isfinite(torch.as_tensor(truncate, dtype=torch.float64, device="cpu"))
        or truncate <= 0
    ):
        raise ValueError("truncate must be a finite positive number.")
    if not isinstance(causal, bool):
        raise ValueError("causal must be a boolean.")

    out_dtype = x.dtype if x.is_floating_point() else torch.float32
    x_float = x.to(dtype=torch.float64)
    if not torch.isfinite(x_float).all():
        raise ValueError("gaussian_smooth requires finite input values.")

    radius = int(truncate * sigma + 0.5)
    if sigma == 0 or radius == 0:
        return x.to(dtype=out_dtype).clone()

    if causal:
        # Cross-correlation with left-only padding aligns lag 0 to the rightmost tap.
        offsets = torch.arange(radius, -1, -1, dtype=torch.float64, device=x.device)
        pad_left, pad_right = radius, 0
    else:
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float64, device=x.device)
        pad_left, pad_right = radius, radius

    kernel = torch.exp(-0.5 * (offsets / float(sigma)).square())
    kernel = kernel / kernel.sum()

    squeezed = x_float.ndim == 2
    x_ntc = x_float.unsqueeze(0) if squeezed else x_float
    channels = x_ntc.shape[2]
    x_nct = x_ntc.permute(0, 2, 1)
    padded = F.pad(x_nct, (pad_left, pad_right), mode="replicate")
    weight = kernel.view(1, 1, -1).expand(channels, 1, -1)
    smoothed = F.conv1d(padded, weight, groups=channels).permute(0, 2, 1)
    if squeezed:
        smoothed = smoothed.squeeze(0)
    return smoothed.to(dtype=out_dtype)
