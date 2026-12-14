#!/usr/bin/env python3
"""Fit train-only MNIST manifold baselines (Diffusion Maps, PHATE, DTNE, UMAP).

Runs strictly inside the isolated `baselines` Pixi `dr` environment with zero
`geotrinity` imports. Shared data must first be exported by:
  python general_data_analysis/run_plot_calc.py manifold-prepare
Outputs are written under:
  results/general_data/mnist/<method>/<seed>/
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .common import (
        DEFAULT_GENERAL_DATA_ROOT,
        cached_knn,
        diffusion_map_coordinates,
        export_rows,
        file_digest,
        fingerprint,
        save_coordinates,
        write_json,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (
        DEFAULT_GENERAL_DATA_ROOT,
        cached_knn,
        diffusion_map_coordinates,
        export_rows,
        file_digest,
        fingerprint,
        save_coordinates,
        write_json,
    )

BASELINE_METHODS = ('diffusion_maps', 'phate', 'dtne', 'umap')


def load_prepared_manifold_data(mnist_root: Path):
    shared = mnist_root / 'manifold_shared'
    manifest_path = shared / 'config.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'Missing prepared MNIST manifold data: {manifest_path}. '
            'Run `python general_data_analysis/run_plot_calc.py manifold-prepare` in the GeoTrinity environment first.'
        )
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    x = np.load(shared / 'train.npy', mmap_mode='r')
    y = np.load(shared / 'labels.npy', mmap_mode='r')
    if x.ndim != 2 or len(x) != len(y) or fingerprint(x, y) != manifest['data_sha256']:
        raise ValueError(f'Prepared manifold data/labels failed integrity check in {shared}.')
    return x, y, manifest, shared


def fit_baseline(method: str, seed: int, mnist_root: Path, shared: Path, x, labels, manifest: dict):
    directory = mnist_root / method / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'complete.json'
    protocol = manifest['protocol']
    identity = {
        'method': method,
        'seed': seed,
        'data_sha256': manifest['data_sha256'],
        'protocol': protocol,
        'source_sha256': file_digest(__file__),
        'geotrinity_config': None,
    }
    if target.exists():
        saved = json.loads(target.read_text(encoding='utf-8'))
        configuration = {k: v for k, v in identity.items() if k != 'source_sha256'}
        cached_configuration = {k: v for k, v in saved['identity'].items() if k != 'source_sha256'}
        changed = [
            k for k in configuration.keys() | cached_configuration.keys()
            if configuration.get(k) != cached_configuration.get(k)
        ]
        if changed:
            raise ValueError(f'Method cache configuration differs ({", ".join(sorted(changed))}): {directory}')
        for name, digest in saved['files'].items():
            if file_digest(directory / name) != digest:
                raise ValueError(f'Method artifact changed: {directory / name}')
        print(f'[INFO] Reusing fitted {method}, seed={seed}: {directory}', flush=True)
        return saved

    started = time.perf_counter()
    print(f'[INFO] Fitting {method} on all {len(x)} MNIST training images, seed={seed}.', flush=True)
    extra, kind, floor, feature_dim = {}, 'euclidean', None, None
    landmarks = int(protocol['landmarks'])

    if method == 'diffusion_maps':
        dm_neighbors = int(protocol.get('dm_neighbors', 30))
        dm_alpha = float(protocol.get('dm_alpha', 0.5))
        dm_check_components = int(protocol['dm_check_components'])
        dm_components = int(protocol['dm_components'])
        dm_time = int(protocol['dm_time'])
        features, extra = diffusion_map_coordinates(
            x,
            dm_check_components,
            dm_time,
            seed,
            neighbors=dm_neighbors,
            alpha=dm_alpha,
            neighbor_rows=cached_knn(shared, x, manifest['data_sha256'], k=dm_neighbors),
        )
        export_rows(directory / 'features.npy', features.shape, lambda a, b: features[a:b])
        y = features[:, :2]
        feature_dim = dm_components
        extra['native_projection'] = 'First two nontrivial diffusion coordinates'
    elif method == 'phate':
        import phate
        model = phate.PHATE(
            n_components=2, n_landmark=landmarks, knn=5, n_pca=None,
            gamma=1, t='auto', random_state=seed, n_jobs=-1,
        )
        y = model.fit_transform(x)
        features = model.diff_potential
        export_rows(directory / 'features.npy', features.shape, lambda a, b: features[a:b])
        extra = {
            'phate_version': phate.__version__,
            'native_projection': 'PHATE metric MDS',
            'selected_time': int(model.optimal_t),
            'landmarks': landmarks,
            'parameters': model.get_params(),
            'sample_extension': 'Interpolate landmark potentials using PHATE diff_potential',
        }
    elif method == 'dtne':
        from dtne import DTNE, __version__
        model = DTNE(n_landmark=landmarks, random_state=seed)
        model.learn_vectors(X=x)
        rank = model.R
        width = rank.shape[1]
        export_rows(
            directory / 'features.npy',
            (len(x), width),
            lambda a, b: rank[a:b] if model.mode_ == 1 else model.Pnm[a:b] @ rank,
        )
        model.compute_dist_matrix()
        y = model.reduce_dim()
        kind, floor = 'probability_overlap', float(np.finfo(np.float64).tiny)
        extra = {
            'dtne_version': __version__,
            'source': str(Path(sys.modules['dtne'].__file__).resolve()),
            'native_projection': 'DTNE landmark metric MDS with Pnm interpolation',
            'sample_extension': 'Sample probabilities = Pnm @ R',
            'parameters': model.get_params(),
        }
    elif method == 'umap':
        from umap import UMAP
        y = UMAP(
            n_components=2, n_neighbors=30, min_dist=0.1, init='pca',
            random_state=seed, n_jobs=1,
        ).fit_transform(x)
        kind = 'embedding_only'
        extra = {'native_projection': 'UMAP', 'n_neighbors': 30, 'min_dist': 0.1, 'init': 'pca'}
    else:
        raise ValueError(f'Unsupported manifold baseline: {method}')

    y = np.asarray(y)
    if y.shape != (len(x), 2) or not np.isfinite(y).all():
        raise ValueError(f'Invalid native embedding from {method}.')
    np.save(directory / 'native.npy', y)
    save_coordinates(directory / 'native.csv', np.arange(len(x)), labels, y)
    names = ['native.npy', 'native.csv'] + ([] if kind == 'embedding_only' else ['features.npy'])
    saved = {
        'identity': identity,
        'distance_kind': kind,
        'similarity_floor': floor,
        'feature_dim': feature_dim,
        'details': extra,
        'elapsed_seconds': time.perf_counter() - started,
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'files': {name: file_digest(directory / name) for name in names},
    }
    write_json(target, saved)
    gc.collect()
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        default=str(DEFAULT_GENERAL_DATA_ROOT),
        help='General-data results root (default: results/general_data; writes under <output>/mnist/<method>/<seed>/).',
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=BASELINE_METHODS,
        default=list(BASELINE_METHODS),
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[123])
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Methods and seeds must be unique.')
    mnist_root = Path(args.output) / 'mnist'
    x, labels, manifest, shared = load_prepared_manifold_data(mnist_root)
    for seed in args.seeds:
        for method in args.methods:
            fit_baseline(method, seed, mnist_root, shared, x, labels, manifest)


if __name__ == '__main__':
    main()
