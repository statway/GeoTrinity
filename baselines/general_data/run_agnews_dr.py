#!/usr/bin/env python3
"""Fit appendix native train-only 2D baselines on MNIST and AG News.

Runs strictly inside the isolated `baselines` Pixi `dr` environment with zero
`geotrinity` imports. Diffusion Maps uses the unified pure-SciPy adaptive-Gaussian
sparse implementation (no pydiffmap dependency).
Outputs are written under:
  results/general_data/<dataset>/<method>/<seed>/baseline.npy
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .common import (
        DEFAULT_GENERAL_DATA_ROOT,
        diffusion_map_coordinates,
        file_digest,
        write_json,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (
        DEFAULT_GENERAL_DATA_ROOT,
        diffusion_map_coordinates,
        file_digest,
        write_json,
    )

APPENDIX_METHODS = ('diffusion_maps', 'phate', 'dtne', 'tsne', 'umap')


def fit_dataset_method(root: Path, dataset: str, method: str, seed: int, *, force: bool = False) -> None:
    base = root / dataset
    shared = base / 'shared' / str(seed)
    data_path = shared / 'data.npz'
    if not data_path.is_file():
        raise FileNotFoundError(
            f'Missing shared dataset export: {data_path}. '
            'Prepare shared data in the GeoTrinity environment first.'
        )
    out = base / method / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'baseline.npy'
    if target.exists() and not force:
        print(f'[INFO] Reusing {dataset}/{method}/seed={seed}: {target}', flush=True)
        return

    with np.load(data_path) as saved:
        x = np.asarray(saved['train'])
    x = x.reshape(len(x), -1)

    started = time.perf_counter()
    print(f'[INFO] Fitting {dataset}: {method}, seed={seed} ({len(x)} samples)', flush=True)
    extra = {}
    if method == 'umap':
        from umap import UMAP
        y = UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(x)
    elif method == 'tsne':
        from openTSNE import TSNE
        y = np.asarray(TSNE(n_components=2, perplexity=30, random_state=seed).fit(x))
    elif method == 'phate':
        import phate
        y = phate.PHATE(n_components=2, random_state=seed).fit_transform(x)
    elif method == 'dtne':
        from dtne import DTNE
        y = DTNE(n_components=2, random_state=seed).fit_transform(x)
    elif method == 'diffusion_maps':
        y, extra = diffusion_map_coordinates(
            x, components=2, time_steps=1, seed=seed, neighbors=30, alpha=0.5,
        )
    else:
        raise ValueError(f'Unsupported appendix method: {method}')

    y = np.asarray(y, dtype=np.float32)
    if y.shape != (len(x), 2) or not np.isfinite(y).all():
        raise ValueError(f'Unexpected baseline shape or non-finite values from {method}: {y.shape}')
    np.save(target, y)
    write_json(out / 'baseline_manifest.json', {
        'dataset': dataset,
        'method': method,
        'seed': seed,
        'samples': int(len(x)),
        'data_sha256': file_digest(data_path),
        'baseline_sha256': file_digest(target),
        'elapsed_seconds': time.perf_counter() - started,
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'details': extra,
        'scope': 'train-only native 2D; no test refit or implicit extension',
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', choices=('mnist', 'usps', 'ag_news'), nargs='+', default=['mnist', 'ag_news'])
    parser.add_argument('--methods', choices=APPENDIX_METHODS, nargs='+', default=list(APPENDIX_METHODS))
    parser.add_argument('--seeds', type=int, nargs='+', default=[123, 456, 789])
    parser.add_argument('--output', default=str(DEFAULT_GENERAL_DATA_ROOT))
    parser.add_argument('--force', action='store_true', help='Overwrite existing baseline.npy outputs.')
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Methods and seeds must be unique.')
    root = Path(args.output)
    for dataset in args.datasets:
        for method in args.methods:
            for seed in args.seeds:
                fit_dataset_method(root, dataset, method, seed, force=args.force)


if __name__ == '__main__':
    main()
