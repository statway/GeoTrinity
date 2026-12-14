"""Fit Monkey whole-trial (trial_as_sample) diffusion-only Sammon embeddings.

Usage:
    python monkey_analysis/run_train_trial_embedding.py [args...]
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
from run_train import run_trial_as_sample_cli

ROOT = Path(_ROOT)
DATA_ROOT = ROOT / "data/monkey"
CONDITIONS = ("active", "passive")

CONFIG = DefaultConfig(
    output_dir=str(ROOT / "results/monkey/figures/calc/trial_as_sample"),
    landmarks=None,
    neighbor_k=4,
    use_transformer_train=False,
    use_latent_layout=False,
    layout_snapshot_every=0,
    vis_method="mds",
    verbose=0,
)


if __name__ == "__main__":
    run_trial_as_sample_cli(
        default_config=CONFIG,
        data_root=DATA_ROOT,
        conditions=CONDITIONS,
    )
