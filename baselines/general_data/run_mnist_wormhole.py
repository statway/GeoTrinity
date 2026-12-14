#!/usr/bin/env python3
"""Train and export MNIST Wasserstein Wormhole in the isolated `baselines` `ww` JAX env.

Zero `geotrinity` imports: this runner handles training, encoding, decoding,
and interpolation artifact export only. Shared evaluation runs afterward in
the GeoTrinity environment via:
  python general_data_analysis/run_plot_calc.py evaluate-wormhole
Outputs are written under:
  results/general_data/mnist/wormhole/<seed>/
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np

if __package__:
    from .common import DEFAULT_GENERAL_DATA_ROOT, file_digest, write_json, write_npz
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DEFAULT_GENERAL_DATA_ROOT, file_digest, write_json, write_npz

INPUT_REPRESENTATION = 'all_nonzero_pixels_intensity_weights_v1'
TRAINING_PROTOCOL = 'online_tutorial_minmax_kernel_ot_scale_v4'


def wormhole_package_dir() -> Path:
    import wassersteinwormhole
    return Path(wassersteinwormhole.__file__).resolve().parent


def point_clouds(images: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Keep every nonzero pixel, with normalized intensity as its weight."""
    clouds, weights = [], []
    for image in images:
        image = np.asarray(image)
        if image.shape != (28, 28) or not np.isfinite(image).all() or (image < 0).any():
            raise ValueError('Expected finite, nonnegative 28x28 MNIST images.')
        support = image > 0
        mass = image[support].astype(np.float64)
        if not len(mass):
            raise ValueError('Empty MNIST intensity measure.')
        clouds.append(np.stack(np.where(support), axis=1).astype(np.float32) / 27.0)
        weights.append((mass / mass.sum()).astype(np.float32))
    return clouds, weights


def tutorial_model(data: dict, seed: int):
    """Adapt documented tutorial defaults to the installed Wormhole implementation."""
    from wassersteinwormhole import Wormhole
    from wassersteinwormhole.DefaultConfig import DefaultConfig

    train, train_weights = point_clouds(data['raw_train'])
    test, test_weights = point_clouds(data['raw_test'])
    lo = min(float(pc.min()) for pc in train + test)
    hi = max(float(pc.max()) for pc in train + test)
    if hi <= lo:
        raise ValueError('Cannot min-max scale a constant point-cloud dataset.')
    scaled_train = [2.0 * (pc - lo) / (hi - lo) - 1.0 for pc in train]
    scaled_test = [2.0 * (pc - lo) / (hi - lo) - 1.0 for pc in test]
    cfg = DefaultConfig(
        eps_enc=0.1, eps_dec=0.01, lse_enc=False, lse_dec=True,
        scale_ot=True, num_particles_output=-1,
    )
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        model = Wormhole(
            point_clouds=scaled_train, weights=train_weights,
            point_clouds_test=scaled_test, weights_test=test_weights, config=cfg,
        )
    finally:
        np.random.set_state(rng_state)
    model.image_coordinate_min = lo
    model.image_coordinate_max = hi
    return model, test, test_weights


def decode_image_coordinates(model, latent: np.ndarray) -> np.ndarray:
    decoded = np.asarray(model.decode(latent))
    return (
        (decoded + 1.0) * 0.5 * (model.image_coordinate_max - model.image_coordinate_min)
        + model.image_coordinate_min
    )


def rasterize(clouds: np.ndarray) -> np.ndarray:
    """Bilinear splatting to unit-mass 28x28 grids; no sample-specific rescaling."""
    grids = np.zeros((len(clouds), 28, 28), dtype=np.float32)
    for n, cloud in enumerate(clouds):
        xy = np.clip(cloud, 0.0, 1.0) * 27.0
        low = np.floor(xy).astype(int)
        fraction = xy - low
        for i in (0, 1):
            for j in (0, 1):
                w = (fraction[:, 0] if i else 1.0 - fraction[:, 0]) * (
                    fraction[:, 1] if j else 1.0 - fraction[:, 1]
                )
                np.add.at(
                    grids[n],
                    (np.minimum(low[:, 0] + i, 27), np.minimum(low[:, 1] + j, 27)),
                    w / len(cloud),
                )
    return grids


def load_shared(shared: Path) -> dict:
    with np.load(shared / 'data.npz') as data:
        result = {key: data[key] for key in data.files}
    for split, expected in (('train', 60000), ('test', 10000)):
        for key in (split, f'raw_{split}', f'{split}_labels'):
            if len(result[key]) != expected:
                raise ValueError(
                    f'Full official MNIST required: {key} has {len(result[key])} samples, expected {expected}.'
                )
    return result


def training_identity(shared: Path) -> dict:
    files = {
        f'shared/{name}': shared / name
        for name in ('data.npz', 'complete.json', 'evaluator.joblib', 'reference_features.npy')
    }
    files['source/run_mnist_wormhole.py'] = Path(__file__).resolve()
    pkg_dir = wormhole_package_dir()
    for name in (
        'Wormhole.py', 'DefaultConfig.py', '_utils_Processing.py',
        '_utils_Transformer.py', '_utils_WeightedAttention.py', 'utils_OT.py',
    ):
        candidate = pkg_dir / name
        if candidate.is_file():
            files[f'model/{name}'] = candidate
    return {name: file_digest(path) for name, path in files.items() if path.is_file()}


def model_config_record(config) -> dict:
    def encode(value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            return [encode(item) for item in value]
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, type):
            return {'type': f'{value.__module__}.{value.__qualname__}'}
        if callable(value):
            result = {'callable': f'{value.__module__}.{value.__qualname__}'}
            closure = getattr(value, '__closure__', None)
            if closure:
                result['closure'] = {
                    name: encode(cell.cell_contents)
                    for name, cell in zip(value.__code__.co_freevars, closure)
                }
            return result
        raise TypeError(f'Unsupported model configuration value: {type(value).__name__}')

    return {field.name: encode(getattr(config, field.name)) for field in fields(config)}


def resolved_model_record(model) -> dict:
    return {
        'config': model_config_record(model.config),
        'ot_scale_value': float(model.ot_scale_value),
        'num_sinkhorn_iter': int(model.num_sinkhorn_iter),
        'num_particles_output': int(model.num_particles_output),
        'image_coordinate_min': model.image_coordinate_min,
        'image_coordinate_max': model.image_coordinate_max,
    }


def validate_model_record(out: Path, model) -> None:
    path = out / 'training_resolved_config.json'
    if not path.exists() or json.loads(path.read_text(encoding='utf-8')) != resolved_model_record(model):
        raise ValueError('Reconstructed model settings differ from the checkpoint training settings.')


def validate_input_representation(out: Path, *, verify_training_source: bool = True) -> None:
    out = Path(out)
    path = out / 'config.json'
    if not path.exists():
        if out.exists() and any(out.iterdir()):
            raise ValueError(f'{out} is nonempty but has no config.json; cannot trust existing artifacts.')
        return
    saved = json.loads(path.read_text(encoding='utf-8'))
    if (
        saved.get('input_representation') != INPUT_REPRESENTATION
        or saved.get('num_particles_output') != -1
        or saved.get('training_protocol') != TRAINING_PROTOCOL
    ):
        raise ValueError(
            f'{out} contains results from an incompatible training protocol. '
            'Archive the existing wormhole seed directory before retraining; retain mnist/shared.'
        )
    shared = out.parent.parent / 'shared' / out.name
    recorded = saved.get('training_identity')
    if not isinstance(recorded, dict):
        raise ValueError('Saved run has no training identity; cannot verify artifacts.')
    if verify_training_source:
        current = training_identity(shared)
    else:
        current = {
            f'shared/{name}': file_digest(shared / name)
            for name in ('data.npz', 'complete.json', 'evaluator.joblib', 'reference_features.npy')
            if (shared / name).is_file()
        }
    if any(recorded.get(name) != digest for name, digest in current.items()):
        raise ValueError('Shared data or training implementation changed; use a new run directory.')


def generation_complete(out: Path) -> bool:
    marker = out / 'complete.json'
    if not marker.exists():
        return False
    try:
        saved = json.loads(marker.read_text(encoding='utf-8'))
        hashes = saved['generation_sha256']
        names = (
            'params.pkl', 'runtime.json', 'training_resolved_config.json',
            'generated.npz', 'point_clouds.npz', 'interpolation_0_to_1.npz',
        )
        return (
            saved['training_protocol'] == TRAINING_PROTOCOL
            and all((out / name).is_file() and hashes.get(name) == file_digest(out / name) for name in names)
        )
    except (ValueError, KeyError):
        return False


def environment_info() -> dict:
    packages = {}
    for name in (
        'numpy', 'scipy', 'scikit-learn', 'jax', 'jaxlib',
        'flax', 'optax', 'ott-jax', 'wassersteinwormhole', 'torch',
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        'python': sys.version,
        'executable': sys.executable,
        'platform': platform.platform(),
        'packages': packages,
    }


def record_training_runtime(out: Path, args, started_at: str, training_seconds: float) -> None:
    record = {
        'seed': args.seed,
        'training_steps': args.steps,
        'batch_size': args.batch_size,
        'started_at_utc': started_at,
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'training_seconds': training_seconds,
        'scope': (
            'One model.train call including JAX compilation and device synchronization; '
            'excludes initialization, checkpoint saving, encoding, decoding and evaluation'
        ),
    }
    write_json(out / 'runtime.json', record)
    with (out / 'training_runtime_history.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
    print(
        f'[INFO] seed={args.seed}: training completed in {training_seconds:.3f} s '
        f'({training_seconds / 60:.2f} min), steps={args.steps}.',
        flush=True,
    )


def save_digit_interpolation(args, data: dict, model=None, train_latent=None, force: bool = False) -> None:
    """Match general_data_analysis/run_train_mnist.py: first training digit 0 -> first training digit 1."""
    out = Path(args.output) / 'mnist' / 'wormhole' / str(args.seed)
    path = out / 'interpolation_0_to_1.npz'
    indices = np.array([np.flatnonzero(data['train_labels'] == digit)[0] for digit in (0, 1)])
    alphas = np.linspace(0, 1, 10, dtype=np.float32)
    if path.exists() and not force:
        with np.load(path) as saved:
            if not np.array_equal(saved['train_indices'], indices) or not np.array_equal(saved['alphas'], alphas):
                raise ValueError('Saved digit interpolation differs from the required protocol.')
        return
    if model is None:
        print('[INFO] Loading saved model for training digit 0 -> 1 interpolation.', flush=True)
        validate_input_representation(out)
        model, _, _ = tutorial_model(data, args.seed)
        validate_model_record(out, model)
        with (out / 'params.pkl').open('rb') as stream:
            model.params = pickle.load(stream)
    if train_latent is None:
        with np.load(out / 'generated.npz') as saved:
            train_latent = saved['train_latent']
    if len(train_latent) != 60000:
        raise ValueError('Digit interpolation requires all 60000 training embeddings.')
    endpoints = train_latent[indices]
    latent = (1.0 - alphas[:, None]) * endpoints[0] + alphas[:, None] * endpoints[1]
    decoded = decode_image_coordinates(model, latent)
    mass = float(data['raw_train'].sum((1, 2)).mean())
    write_npz(
        path,
        train_indices=indices,
        labels=np.array([0, 1]),
        alphas=alphas,
        latent=latent,
        point_clouds=decoded,
        decoded_pixels=rasterize(decoded) * mass,
        endpoint_pixels=data['raw_train'][indices],
        train_mean_mass=mass,
    )


def run_seed(args) -> None:
    print(f'[INFO] Wormhole MNIST training/export: seed={args.seed}', flush=True)
    import jax

    shared = Path(args.output) / 'mnist' / 'shared' / str(args.seed)
    out = Path(args.output) / 'mnist' / 'wormhole' / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    validate_input_representation(out)
    signature = {
        **vars(args),
        'input_representation': INPUT_REPRESENTATION,
        'num_particles_output': -1,
        'training_protocol': TRAINING_PROTOCOL,
        'training_identity': training_identity(shared),
    }
    if (out / 'config.json').exists() and json.loads((out / 'config.json').read_text(encoding='utf-8')) != signature:
        raise ValueError('Wormhole settings differ from existing run.')
    data = load_shared(shared)
    write_json(out / 'config.json', signature)
    if generation_complete(out):
        print('[INFO] Reusing generated Wormhole results; no new training time recorded.', flush=True)
        save_digit_interpolation(args, data)
        return

    write_json(out / 'experiment_complete.json', {
        'seed': args.seed, 'complete': False, 'stage': 'training_and_generation',
    })
    model, test, test_weights = tutorial_model(data, args.seed)
    cfg = model.config
    if (out / 'params.pkl').exists():
        validate_model_record(out, model)
        if not (out / 'runtime.json').is_file():
            raise ValueError('Checkpoint has no training runtime record; cannot complete this run.')
        with (out / 'params.pkl').open('rb') as stream:
            model.params = pickle.load(stream)
        print('[INFO] Reusing model parameters; no new training time recorded.', flush=True)
    else:
        write_json(out / 'training_model_config.json', model_config_record(cfg))
        write_json(out / 'training_environment.json', environment_info())
        write_json(out / 'training_resolved_config.json', resolved_model_record(model))
        key = jax.random.key(args.seed)
        jax.block_until_ready(key)
        started_at = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        started = time.perf_counter()
        model.train(training_steps=args.steps, batch_size=args.batch_size, key=key)
        jax.block_until_ready(model.params)
        training_seconds = time.perf_counter() - started
        record_training_runtime(out, args, started_at, training_seconds)
        tmp = out / 'params.pkl.tmp'
        with tmp.open('wb') as stream:
            pickle.dump(model.params, stream)
        tmp.replace(out / 'params.pkl')

    z = np.asarray(model.encode(model.point_clouds, model.weights))
    zt = np.asarray(model.encode(model.point_clouds_test, model.weights_test))
    manifest = json.loads((shared / 'complete.json').read_text(encoding='utf-8'))
    interpolation_steps = manifest['steps']
    ep = zt[data['pairs']]
    t = np.linspace(0, 1, interpolation_steps, dtype=np.float32)[None, :, None]
    latent = (1.0 - t) * ep[:, 0, None] + t * ep[:, 1, None]
    recon = decode_image_coordinates(model, zt)
    train_recon = decode_image_coordinates(model, z)
    paths = decode_image_coordinates(model, latent.reshape(-1, zt.shape[1]))
    mass = float(data['raw_train'].sum((1, 2)).mean())
    save_digit_interpolation(args, data, model=model, train_latent=z, force=True)

    from wassersteinwormhole._utils_Processing import pad_pointclouds
    test_padded, test_weights_padded = pad_pointclouds(test, test_weights)
    write_npz(
        out / 'point_clouds.npz',
        test=test_padded,
        test_weights=test_weights_padded,
        reconstruction=recon,
        paths=paths,
        train_mean_mass=mass,
    )
    write_npz(
        out / 'generated.npz',
        train_latent=z,
        test_latent=zt,
        train_reconstruction=rasterize(train_recon) * mass,
        reconstruction=rasterize(recon) * mass,
        paths=(rasterize(paths) * mass).reshape(len(ep), interpolation_steps, 28, 28),
    )
    write_json(out / 'complete.json', {
        'stage': 'encoding and decoding',
        'pixel_adapter': 'bilinear unit-mass splatting times TRAIN mean image mass',
        'input_representation': INPUT_REPRESENTATION,
        'training_steps': args.steps,
        'resolved_num_particles_output': model.num_particles_output,
        'training_protocol': TRAINING_PROTOCOL,
        'resolved_num_sinkhorn_iter': int(model.num_sinkhorn_iter),
        'image_coordinate_min': model.image_coordinate_min,
        'image_coordinate_max': model.image_coordinate_max,
        'generation_sha256': {
            name: file_digest(out / name)
            for name in (
                'params.pkl', 'runtime.json', 'training_resolved_config.json',
                'generated.npz', 'point_clouds.npz', 'interpolation_0_to_1.npz',
            )
        },
        'warning': 'Wormhole training steps are not equivalent to GeoTrinity epochs',
    })
    print(f'[INFO] Wormhole export complete: {out}', flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        default=str(DEFAULT_GENERAL_DATA_ROOT),
        help='General-data results root (default: results/general_data; writes under <output>/mnist/wormhole/<seed>/).',
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=[123, 456, 789])
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=16)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Seeds must be unique.')
    if len(args.seeds) > 1:
        for seed in args.seeds:
            subprocess.run(
                [
                    sys.executable, str(Path(__file__).resolve()),
                    '--seeds', str(seed),
                    '--output', args.output,
                    '--steps', str(args.steps),
                    '--batch-size', str(args.batch_size),
                ],
                check=True,
            )
        return
    task = SimpleNamespace(
        output=args.output,
        seed=args.seeds[0],
        steps=args.steps,
        batch_size=args.batch_size,
    )
    run_seed(task)


if __name__ == '__main__':
    main()
