"""Train and visualize GeoTrinity on the official MNIST splits.

Usage:
    python general_data_analysis/run_train_mnist.py [args...]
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
from run_train import run_standalone_cli

ROOT = Path(_ROOT)
DATA_ROOT = ROOT / "data"

CONFIG = DefaultConfig(
    output_dir=str(ROOT / "results/general_data/mnist/geotrinity"),
    landmarks=3000,
    neighbor_k=6,
    cmap="jet",
    vis_method ="lmds",
    use_diffusion_layout = True,
    use_transformer_train = False,
    use_latent_layout = False,
)


if __name__ == "__main__":
    run_standalone_cli("mnist", default_config=CONFIG, default_data_root=DATA_ROOT)
