"""Train GeoTrinity on Rat Cicero.

Usage:
    python rat_analysis/run_train_cicero.py [args...]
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
from run_train import run_rat_cli

ROOT = Path(_ROOT)
RAT = "cicero"
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "results/rat"
SEEDS = (123, 456, 789)
SMOOTH_SIGMA = 2.0

CONFIG = TimeSeriesConfig(
    output_dir=str(OUTPUT_ROOT / "geotrinity" / RAT / "full" / "seed_123"),
    landmarks=3000,
    neighbor_k=3,
    cmap="jet",
    color_by="time",
    time_steps=150,
    time_patch_size=10,
)


if __name__ == "__main__":
    run_rat_cli(
        rat=RAT,
        default_config=CONFIG,
        data_root=DATA_ROOT,
        output_root=OUTPUT_ROOT,
        seeds=SEEDS,
        smooth_sigma=SMOOTH_SIGMA,
    )
