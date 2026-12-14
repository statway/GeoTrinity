"""Learning-rate policies shared by otherwise independent training loops.

Call step(monitor_loss) once after each completed epoch. Plateau defaults to
a floor of min(1e-4, initial_lr * 0.01); warmup_plateau defaults to 1% of each
initial LR. Pass min_lr explicitly to choose a floor independently.
"""
import torch


class ConstantLR:
    """Keep the optimizer learning rate unchanged; ignore the monitor value."""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self, monitor_loss=None):
        pass

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]


class PlateauLR(torch.optim.lr_scheduler.ReduceLROnPlateau):
    """Reduce LR after a monitored plateau, without an initial warmup."""

    def __init__(self, optimizer, *, total_epochs=None, min_lr=None):
        if total_epochs is not None:
            if isinstance(total_epochs, bool) or not isinstance(total_epochs, int):
                raise TypeError("total_epochs must be an int or None.")
            if total_epochs < 1:
                raise ValueError("total_epochs must be positive.")
        patience = 30 if total_epochs is None else min(30, max(5, total_epochs // 5))
        super().__init__(
            optimizer, mode="min", factor=0.5, patience=patience, threshold=1e-4,
            threshold_mode="rel",
            min_lr=([min(1e-4, group["lr"] * 0.01) for group in optimizer.param_groups]
                    if min_lr is None else min_lr),
        )


class WarmupPlateauLR:
    """Warm up to the configured peak, then decay only on a monitored plateau."""

    def __init__(self, optimizer, total_epochs, *, min_lr=None):
        if isinstance(total_epochs, bool) or not isinstance(total_epochs, int):
            raise TypeError("total_epochs must be an int.")
        if total_epochs < 1:
            raise ValueError("total_epochs must be positive.")
        self.optimizer = optimizer
        self.warmup_epochs = min(5, total_epochs - 1)
        self.completed_epochs = 0
        peak_lrs = [group["lr"] for group in optimizer.param_groups]
        self.warmup = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda epoch: (
                1.0 if self.warmup_epochs <= 1 else
                min((epoch + 1) / self.warmup_epochs, 1.0)
            ),
        )
        self.plateau = PlateauLR(
            optimizer,
            total_epochs=max(1, total_epochs - self.warmup_epochs),
            min_lr=([peak * 0.01 for peak in peak_lrs] if min_lr is None else min_lr),
        )

    def step(self, monitor_loss):
        if not torch.isfinite(torch.as_tensor(monitor_loss, dtype=torch.float64, device='cpu')):
            raise FloatingPointError("Non-finite monitor loss detected.")
        self.completed_epochs += 1
        if self.completed_epochs < self.warmup_epochs:
            self.warmup.step()
        else:
            self.plateau.step(monitor_loss)

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]


class CosineLR:
    """Cosine-anneal each parameter group LR to min_lr (default 1% of initial LR)."""

    def __init__(self, optimizer, total_epochs, *, min_lr=None):
        if isinstance(total_epochs, bool) or not isinstance(total_epochs, int):
            raise TypeError("total_epochs must be an int.")
        if total_epochs < 1:
            raise ValueError("total_epochs must be positive.")
        self.optimizer = optimizer
        peak_lrs = [group["lr"] for group in optimizer.param_groups]
        self.min_lrs = (
            [peak * 0.01 for peak in peak_lrs]
            if min_lr is None
            else ([float(min_lr)] * len(peak_lrs) if isinstance(min_lr, (int, float)) else list(min_lr))
        )
        eta_min = self.min_lrs[0] if len(self.min_lrs) == 1 else min(self.min_lrs)
        self._inner = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=eta_min,
        )

    def step(self, monitor_loss=None):
        self._inner.step()

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]


class WarmupCosineLR:
    """Linearly warm up to peak LR, then cosine-anneal to min_lr (default 1% of peak)."""

    def __init__(self, optimizer, total_epochs, *, min_lr=None):
        if isinstance(total_epochs, bool) or not isinstance(total_epochs, int):
            raise TypeError("total_epochs must be an int.")
        if total_epochs < 1:
            raise ValueError("total_epochs must be positive.")
        self.optimizer = optimizer
        self.total_epochs = total_epochs
        self.warmup_epochs = min(5, total_epochs - 1)
        self.completed_epochs = 0
        self.peak_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.min_lrs = (
            [peak * 0.01 for peak in self.peak_lrs]
            if min_lr is None
            else ([float(min_lr)] * len(self.peak_lrs) if isinstance(min_lr, (int, float)) else [float(v) for v in min_lr])
        )
        self._apply_lr(0)

    def _apply_lr(self, epoch_index: int) -> None:
        if self.warmup_epochs > 1 and epoch_index < self.warmup_epochs:
            scale = (epoch_index + 1) / self.warmup_epochs
            for group, peak in zip(self.optimizer.param_groups, self.peak_lrs):
                group["lr"] = peak * scale
            return
        if epoch_index < self.warmup_epochs:
            for group, peak in zip(self.optimizer.param_groups, self.peak_lrs):
                group["lr"] = peak
            return
        cosine_epochs = max(1, self.total_epochs - self.warmup_epochs)
        progress = min(epoch_index - self.warmup_epochs + 1, cosine_epochs) / cosine_epochs
        factor = 0.5 * (1.0 + float(torch.cos(torch.tensor(torch.pi * progress, dtype=torch.float64))))
        for group, peak, floor in zip(self.optimizer.param_groups, self.peak_lrs, self.min_lrs):
            group["lr"] = floor + (peak - floor) * factor

    def step(self, monitor_loss=None):
        self.completed_epochs += 1
        self._apply_lr(self.completed_epochs)

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]


def build_scheduler(optimizer, strategy, *, total_epochs=None, min_lr=None):
    """Build a policy by name, independently of the training objective."""
    if strategy == "constant":
        return ConstantLR(optimizer)
    if strategy == "plateau":
        return PlateauLR(optimizer, total_epochs=total_epochs, min_lr=min_lr)
    if strategy == "cosine":
        if total_epochs is None:
            raise ValueError("total_epochs is required for cosine.")
        return CosineLR(optimizer, total_epochs, min_lr=min_lr)
    if strategy == "warmup_cosine":
        if total_epochs is None:
            raise ValueError("total_epochs is required for warmup_cosine.")
        return WarmupCosineLR(optimizer, total_epochs, min_lr=min_lr)
    if strategy == "warmup_plateau":
        if total_epochs is None:
            raise ValueError("total_epochs is required for warmup_plateau.")
        return WarmupPlateauLR(optimizer, total_epochs, min_lr=min_lr)
    raise ValueError(f"Unknown learning-rate strategy: {strategy!r}.")
