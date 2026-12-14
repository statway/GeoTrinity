#!/usr/bin/env python3
"""Train and export independent MNIST Transformer AE in the isolated `baselines` `dr` env.

Zero `geotrinity` imports: this runner handles training, encoding, decoding,
and interpolation artifact export only. Shared evaluation runs afterward in
the GeoTrinity environment via:
  python general_data_analysis/run_plot_calc.py evaluate-transformer-ae
Outputs are written under:
  results/general_data/mnist/transformer_ae/<seed>/
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BASELINES_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASELINES_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.transformer_ae import TransformerAE

if __package__:
    from .common import DEFAULT_GENERAL_DATA_ROOT, file_digest, write_json, write_npz
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DEFAULT_GENERAL_DATA_ROOT, file_digest, write_json, write_npz

DEFAULT_SEEDS = (123, 456, 789)
MNIST_PAIR_COUNT = 200
MNIST_INTERPOLATION_STEPS = 10
MODEL_FIELDS = ('emb_dim', 'num_heads', 'mlp_dim', 'num_layers', 'dropout', 'min_val', 'max_val', 'scale_out')


def seed_everything(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class WarmupPlateauLR:
    """Linear warmup up to 5 epochs followed by ReduceLROnPlateau (min_lr = 1% peak)."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_epochs: int):
        if total_epochs < 1:
            raise ValueError('total_epochs must be positive.')
        self.optimizer = optimizer
        self.warmup_epochs = min(5, total_epochs - 1)
        self.completed_epochs = 0
        peak_lrs = [group['lr'] for group in optimizer.param_groups]
        self.warmup = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (
                1.0 if self.warmup_epochs <= 1 else min((epoch + 1) / self.warmup_epochs, 1.0)
            ),
        )
        rem = max(1, total_epochs - self.warmup_epochs)
        patience = min(30, max(5, rem // 5))
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=patience,
            threshold=1e-4,
            threshold_mode='rel',
            min_lr=[peak * 0.01 for peak in peak_lrs],
        )

    def step(self, monitor_loss: float) -> None:
        if not math.isfinite(monitor_loss):
            raise FloatingPointError('Non-finite monitor loss detected.')
        self.completed_epochs += 1
        if self.completed_epochs < self.warmup_epochs:
            self.warmup.step()
        else:
            self.plateau.step(monitor_loss)


def resolve_device(name: str) -> torch.device:
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    return device


def load_data(shared: Path) -> tuple[dict, dict]:
    required = ('data.npz', 'complete.json', 'evaluator.joblib', 'reference_features.npy')
    for name in required:
        if not (shared / name).is_file():
            raise FileNotFoundError(f'Missing {shared / name}; prepare shared MNIST data first.')
    with np.load(shared / 'data.npz') as saved:
        data = {key: saved[key] for key in saved.files}
    manifest = json.loads((shared / 'complete.json').read_text(encoding='utf-8'))
    if manifest.get('smoke_subset', 0):
        raise ValueError('Full official MNIST is required, not a smoke subset.')
    mean, std = manifest['normalization']['mean'], manifest['normalization']['std']
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Invalid shared training normalization statistics.')
    for split, size in (('train', 60000), ('test', 10000)):
        for key in (split, f'raw_{split}'):
            images = data[key]
            if images.shape != (size, 28, 28) or not np.isfinite(images).all():
                raise ValueError(f'{key} must contain {size} finite 28x28 images.')
        labels = data[f'{split}_labels']
        if labels.shape != (size,) or not np.isin(labels, np.arange(10)).all():
            raise ValueError(f'{split} labels must contain aligned MNIST digit labels.')
        if not np.allclose((data[split] * std + mean) / 255.0, data[f'raw_{split}'], atol=1e-6):
            raise ValueError('Shared raw images and normalized images disagree.')
    pairs = data['pairs']
    if (
        pairs.shape != (2 * MNIST_PAIR_COUNT, 2)
        or not np.issubdtype(pairs.dtype, np.integer)
        or np.any(pairs < 0)
        or np.any(pairs >= 10000)
        or np.any(pairs[:, 0] == pairs[:, 1])
    ):
        raise ValueError('Expected 400 valid shared test endpoint pairs.')
    same = data['test_labels'][pairs[:, 0]] == data['test_labels'][pairs[:, 1]]
    if same.sum() != MNIST_PAIR_COUNT or manifest['steps'] != MNIST_INTERPOLATION_STEPS:
        raise ValueError('Shared interpolation protocol must be 200 same/200 different pairs, 10 steps.')
    if shared.name.isdigit() and manifest.get('pair_seed') != int(shared.name):
        raise ValueError('Shared interpolation seed differs from the requested seed directory.')
    data['mean'], data['std'] = float(mean), float(std)
    data['dataset_sha256'] = file_digest(shared / 'data.npz')
    return data, manifest


def training_config(args, seed: int, data: dict, shared_manifest: dict) -> dict:
    src_cfg = shared_manifest.get('config', {}) or {}
    emb_dim = int(src_cfg.get('emb_dim', 128))
    mlp_dim_val = src_cfg.get('mlp_dim')
    mlp_dim = int(mlp_dim_val) if mlp_dim_val is not None else 2 * emb_dim
    num_heads = int(src_cfg.get('num_heads', 4))
    num_layers = int(src_cfg.get('num_layers', 2))
    dropout = float(src_cfg.get('attention_dropout_rate', 0.0))
    lr = float(src_cfg.get('transformer_lr', 3e-4))
    epochs = int(args.epochs if args.epochs is not None else src_cfg.get('transformer_epochs', 300))
    batch_size = int(args.batch_size if args.batch_size is not None else src_cfg.get('batch_size', 1024))
    default_eval_bs = src_cfg.get('eval_batch_size')
    eval_batch_size = int(
        args.eval_batch_size
        if args.eval_batch_size is not None
        else (default_eval_bs if default_eval_bs is not None else batch_size)
    )
    config = {
        'version': 2,
        'seed': seed,
        'emb_dim': emb_dim,
        'num_heads': num_heads,
        'mlp_dim': mlp_dim,
        'num_layers': num_layers,
        'dropout': dropout,
        'min_val': float(data['train'].min()),
        'max_val': float(data['train'].max()),
        'epochs': epochs,
        'batch_size': batch_size,
        'eval_batch_size': eval_batch_size,
        'learning_rate': lr,
        'optimizer': 'AdamW',
        'weight_decay': 1e-4,
        'lr_schedule': 'warmup_plateau (up to 5 epochs warmup + adaptive plateau, min_lr=1% peak)',
        'loss': 'normalized-pixel reconstruction MSE only',
        'patch_grid': [4, 4],
        'patch_shape': [7, 7],
        'decoder_type': 'transformer',
        'activation': 'gelu',
        'norm': 'pre-ln',
        'scale_out': False,
        'pooling': 'single-query attention pooling before encoder_post',
        'encoder_decoder_skip_connections': False,
        'shared_reference_attention': False,
        'diffusion_loss': False,
        'normalization': 'global zscore using training statistics',
        'data_mean': data['mean'],
        'data_std': data['std'],
        'dataset_sha256': data['dataset_sha256'],
        'train_samples': len(data['train']),
        'test_samples': len(data['test']),
        'defaults_source': 'shared/complete.json',
        'source_config': src_cfg,
    }
    return json.loads(json.dumps(config))


def make_model(config: dict) -> TransformerAE:
    return TransformerAE(**{key: config[key] for key in MODEL_FIELDS})


def load_model(output: Path, data: dict, device: torch.device):
    marker = json.loads((output / 'training_complete.json').read_text(encoding='utf-8'))
    if marker['model_sha256'] != file_digest(output / 'model.pt'):
        raise ValueError('Model checkpoint failed its checksum.')
    checkpoint = torch.load(output / 'model.pt', map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['dataset_sha256'] != data['dataset_sha256']:
        raise ValueError('Checkpoint training data/order differs from shared data.')
    recorded = json.loads((output / 'config.json').read_text(encoding='utf-8'))
    if config != recorded:
        raise ValueError('config.json differs from the configuration saved in the checkpoint.')
    model = make_model(config)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), config


def train(output: Path, data: dict, config: dict, device: torch.device) -> TransformerAE:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} already contains results; use --skip-complete or a new --output.')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'config.json', config)
    seed_everything(config['seed'])
    model = make_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=1e-4)
    scheduler = WarmupPlateauLR(optimizer, total_epochs=config['epochs'])
    loader = DataLoader(
        TensorDataset(torch.as_tensor(data['train'], dtype=torch.float32)),
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(config['seed']),
        pin_memory=device.type == 'cuda',
    )
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started, history = time.perf_counter(), []
    for epoch in range(config['epochs']):
        model.train()
        total = torch.zeros((), device=device)
        lr = optimizer.param_groups[0]['lr']
        for (images,) in loader:
            images = images.to(device, non_blocking=True)
            reconstruction, _ = model(images)
            loss = torch.nn.functional.mse_loss(reconstruction, images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(images)
        mse = float((total / len(data['train'])).item())
        if not math.isfinite(mse):
            raise RuntimeError('Non-finite Transformer AE training loss.')
        history.append({'epoch': epoch + 1, 'train_mse': mse, 'learning_rate': lr})
        scheduler.step(mse)
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == config['epochs']:
            print(
                f'[INFO] AE seed={config["seed"]} epoch={epoch + 1}/{config["epochs"]}, train_mse={mse:.6f}',
                flush=True,
            )
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    temporary = output / 'model.pt.tmp'
    torch.save(
        {'config': config, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}},
        temporary,
    )
    temporary.replace(output / 'model.pt')
    write_json(output / 'training_history.json', history)
    with (output / 'training_history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('epoch', 'train_mse', 'learning_rate'))
        writer.writeheader()
        writer.writerows(history)
    write_json(output / 'runtime.json', {
        'training_seconds': seconds,
        'device': str(device),
        'torch_version': str(torch.__version__),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'scope': 'AE training only; excludes shared data, inference, metrics and visualization',
    })
    write_json(output / 'training_complete.json', {'model_sha256': file_digest(output / 'model.pt')})
    return model.eval()


@torch.inference_mode()
def generate(output: Path, data: dict, model: TransformerAE, config: dict, device: torch.device) -> dict:
    batch_size = config['eval_batch_size']

    def decode(latent: np.ndarray) -> np.ndarray:
        return torch.cat([
            model.decode(batch.to(device)).cpu()
            for batch in torch.as_tensor(latent).split(batch_size)
        ]).numpy()

    generated = {}
    for split in ('train', 'test'):
        encoded = torch.cat([
            model.encode(batch.to(device)).cpu()
            for batch in torch.as_tensor(data[split], dtype=torch.float32).split(batch_size)
        ]).numpy()
        generated[f'{split}_latent'] = encoded
        key = 'train_reconstruction' if split == 'train' else 'reconstruction'
        generated[key] = (decode(encoded) * data['std'] + data['mean']) / 255.0

    alphas = np.linspace(0, 1, MNIST_INTERPOLATION_STEPS, dtype=np.float32)
    endpoints = generated['test_latent'][data['pairs']]
    latent = (1.0 - alphas[None, :, None]) * endpoints[:, :1] + alphas[None, :, None] * endpoints[:, 1:]
    generated['paths'] = (
        (decode(latent.reshape(-1, config['emb_dim'])) * data['std'] + data['mean']) / 255.0
    ).reshape(len(endpoints), len(alphas), 28, 28)
    write_npz(output / 'generated.npz', **generated)

    indices = np.array([np.flatnonzero(data['train_labels'] == digit)[0] for digit in (0, 1)])
    a, b = generated['train_latent'][indices]
    demo_latent = (1.0 - alphas[:, None]) * a + alphas[:, None] * b
    write_npz(
        output / 'interpolation_0_to_1.npz',
        train_indices=indices,
        labels=np.array([0, 1]),
        alphas=alphas,
        latent=demo_latent,
        endpoint_pixels=data['raw_train'][indices],
        decoded_pixels=(decode(demo_latent) * data['std'] + data['mean']) / 255.0,
    )
    write_json(output / 'generated_manifest.json', {
        'model_sha256': file_digest(output / 'model.pt'),
        'dataset_sha256': data['dataset_sha256'],
        'generated_sha256': file_digest(output / 'generated.npz'),
        'demo_sha256': file_digest(output / 'interpolation_0_to_1.npz'),
    })
    return generated


def is_export_complete(output: Path, data: dict) -> bool:
    required = ('model.pt', 'training_complete.json', 'generated.npz', 'generated_manifest.json', 'interpolation_0_to_1.npz')
    if not all((output / name).is_file() for name in required):
        return False
    try:
        manifest = json.loads((output / 'generated_manifest.json').read_text(encoding='utf-8'))
        expected = {
            'model_sha256': file_digest(output / 'model.pt'),
            'dataset_sha256': data['dataset_sha256'],
            'generated_sha256': file_digest(output / 'generated.npz'),
            'demo_sha256': file_digest(output / 'interpolation_0_to_1.npz'),
        }
        return manifest == expected
    except (ValueError, KeyError):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        default=str(DEFAULT_GENERAL_DATA_ROOT),
        help='General-data results root (default: results/general_data; writes under <output>/mnist/transformer_ae/<seed>/).',
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--eval-batch-size', type=int, default=None)
    parser.add_argument('--skip-complete', action='store_true')
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    for flag in (args.epochs, args.batch_size, args.eval_batch_size):
        if flag is not None and flag < 1:
            raise ValueError('Epoch and batch budgets must be positive.')
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Seeds must be unique.')

    device = resolve_device(args.device)
    base = Path(args.output) / 'mnist' / 'transformer_ae'
    for seed in args.seeds:
        shared = Path(args.output) / 'mnist' / 'shared' / str(seed)
        output = base / str(seed)
        data, shared_manifest = load_data(shared)
        if args.skip_complete and is_export_complete(output, data):
            print(f'[INFO] Complete, skipping Transformer AE seed={seed}: {output}', flush=True)
            continue
        print(f'[INFO] Transformer AE training/export seed={seed}, output={output}', flush=True)
        if (output / 'training_complete.json').is_file():
            model, config = load_model(output, data, device)
            print('[INFO] Reusing model.pt; restoring generated outputs.', flush=True)
        else:
            config = training_config(args, seed, data, shared_manifest)
            model = train(output, data, config, device)
        generate(output, data, model, config, device)
        print(f'[INFO] Transformer AE export complete: {output}', flush=True)
        del model, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
