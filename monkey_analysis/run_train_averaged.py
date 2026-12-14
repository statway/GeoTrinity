"""Train GeoTrinity on Monkey direction-averaged trials.

Usage:
    python monkey_analysis/run_train_averaged.py [args...]
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geotrinity.config import TimeSeriesConfig
from run_train import run_trials_cli

ROOT = Path(_ROOT)
DATA_ROOT = ROOT / "data/monkey"
SEEDS = (123, 456, 789)
CONDITIONS = ("active", "passive")
WITH_3D = True

CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results/monkey"),
    landmarks=None,
    neighbor_k=90,
    vis_method="lmds",
    time_steps=3,
    color_by="input",
)


if __name__ == "__main__":
    run_trials_cli(
        task="averaged",
        default_config=CONFIG,
        data_root=DATA_ROOT,
        seeds=SEEDS,
        conditions=CONDITIONS,
        with_3d=WITH_3D,
    )
