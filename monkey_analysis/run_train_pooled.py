"""Train GeoTrinity on Monkey pooled Active + Passive trials.

Usage:
    python monkey_analysis/run_train_pooled.py [args...]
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
from run_train import run_pooled_cli

ROOT = Path(_ROOT)
DATA_ROOT = ROOT / "data/monkey"
SEEDS = (123, 456, 789)
MODE = "pooled"  # "pooled" or "eval_1"

CONFIG = TimeSeriesConfig(
    output_dir=str(ROOT / "results/monkey"),
    landmarks=5000,
    neighbor_k=10,
    vis_method="lmds",
    time_steps=3,
)


if __name__ == "__main__":
    run_pooled_cli(
        default_config=CONFIG,
        data_root=DATA_ROOT,
        seeds=SEEDS,
        mode=MODE,
    )
