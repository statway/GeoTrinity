#!/usr/bin/env python3
"""Export high-dimensional diffusion-space features for Diffusion Maps, PHATE, and DTNE.

Runs strictly inside the isolated `baselines` Pixi `dr` environment with zero
`geotrinity` imports. Reads shared data from:
  results/general_data/<dataset>/shared/<seed>/data.npz
Writes under:
  results/general_data/<dataset>/<method>/<seed>/diffusion_features.npy
  results/general_data/<dataset>/<method>/<seed>/diffusion_meta.json
"""
from __future__ import annotations

import argparse
import gc
import platform
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .common import (
        DEFAULT_GENERAL_DATA_ROOT,
        diffusion_map_coordinates,
        export_rows,
        file_digest,
        write_json,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (
        DEFAULT_GENERAL_DATA_ROOT,
        diffusion_map_coordinates,
        export_rows,
        file_digest,
        write_json,
    )

DIFFUSION_BASELINES = ("diffusion_maps", "phate", "dtne")


def export_method(
    root: Path,
    dataset: str,
    method: str,
    seed: int,
    *,
    dm_components: int = 100,
    force: bool = False,
) -> None:
    base = root / dataset
    data_path = base / "shared" / str(seed) / "data.npz"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing shared dataset export: {data_path}")

    out = base / method / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    feat_path = out / "diffusion_features.npy"
    meta_path = out / "diffusion_meta.json"
    if feat_path.is_file() and meta_path.is_file() and not force:
        print(f"[INFO] Reusing diffusion features: {dataset}/{method}/seed={seed}", flush=True)
        return

    with np.load(data_path) as saved:
        x = np.asarray(saved["train"], dtype=np.float32)
    x = x.reshape(len(x), -1)

    started = time.perf_counter()
    print(f"[INFO] Exporting diffusion space: {dataset}/{method}/seed={seed} ({len(x)} samples)", flush=True)

    distance_kind = "euclidean"
    similarity_floor = None
    feature_dim = None
    extra = {}

    if method == "diffusion_maps":
        features, extra = diffusion_map_coordinates(
            x, components=dm_components, time_steps=1, seed=seed, neighbors=30, alpha=0.5,
        )
        export_rows(feat_path, features.shape, lambda a, b: features[a:b])
        feature_dim = int(dm_components)
    elif method == "phate":
        import phate

        model = phate.PHATE(n_components=2, random_state=seed, n_jobs=-1)
        model.fit(x)
        features = np.asarray(model.diff_potential, dtype=np.float32)
        export_rows(feat_path, features.shape, lambda a, b: features[a:b])
        extra = {
            "phate_version": phate.__version__,
            "selected_time": int(model.optimal_t),
            "feature_shape": list(features.shape),
        }
    elif method == "dtne":
        from dtne import DTNE, __version__

        model = DTNE(n_components=2, random_state=seed)
        model.learn_vectors(X=x)
        rank = model.R
        width = int(rank.shape[1])
        export_rows(
            feat_path,
            (len(x), width),
            lambda a, b: rank[a:b] if model.mode_ == 1 else model.Pnm[a:b] @ rank,
        )
        distance_kind = "probability_overlap"
        similarity_floor = float(np.finfo(np.float64).tiny)
        extra = {
            "dtne_version": __version__,
            "mode": int(model.mode_),
            "feature_shape": [int(len(x)), width],
        }
    else:
        raise ValueError(f"Unsupported diffusion method: {method}")

    write_json(
        meta_path,
        {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "samples": int(len(x)),
            "distance_kind": distance_kind,
            "similarity_floor": similarity_floor,
            "feature_dim": feature_dim,
            "elapsed_seconds": time.perf_counter() - started,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "data_sha256": file_digest(data_path),
            "details": extra,
        },
    )
    gc.collect()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=("mnist", "usps"), nargs="+", default=["mnist", "usps"])
    parser.add_argument("--methods", choices=DIFFUSION_BASELINES, nargs="+", default=list(DIFFUSION_BASELINES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--dm-components", type=int, default=100)
    parser.add_argument("--output", default=str(DEFAULT_GENERAL_DATA_ROOT))
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    root = Path(args.output)
    for dataset in args.datasets:
        for method in args.methods:
            for seed in args.seeds:
                export_method(
                    root,
                    dataset,
                    method,
                    seed,
                    dm_components=args.dm_components,
                    force=args.force,
                )


if __name__ == "__main__":
    main()
