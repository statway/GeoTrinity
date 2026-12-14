"""Diffusion geometry and Transformer representations."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import DefaultConfig, TimeSeriesConfig
    from .trinity import Trinity
    from .time_trinity import TimeTrinity

__all__ = ["Trinity", "TimeTrinity", "DefaultConfig", "TimeSeriesConfig"]


def __getattr__(name):
    """Load public classes only when callers request them."""
    if name == "Trinity":
        from .trinity import Trinity
        return Trinity
    if name == "TimeTrinity":
        from .time_trinity import TimeTrinity
        return TimeTrinity
    if name == "DefaultConfig":
        from .config import DefaultConfig
        return DefaultConfig
    if name == "TimeSeriesConfig":
        from .config import TimeSeriesConfig
        return TimeSeriesConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
