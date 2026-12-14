"""Train MNIST Figure 2 (full / no_structure) or 60k manifold GeoTrinity models.

Usage:
    python general_data_analysis/run_train_mnist_eval.py [args...]
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geotrinity.config import DefaultConfig
from run_train import run_mnist_eval_train_cli

ROOT = Path(_ROOT)
DATA_ROOT = ROOT / "data"

CONFIG = DefaultConfig(
    output_dir=str(ROOT / "results/general_data/mnist/geotrinity"),
    landmarks=3000,
    neighbor_k=6,
    cmap="jet",
    layout_snapshot_every=50,
)


if __name__ == "__main__":
    run_mnist_eval_train_cli(default_config=CONFIG, data_root=DATA_ROOT)
