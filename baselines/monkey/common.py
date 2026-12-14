"""Shared NumPy-only contracts for independent Monkey baseline environments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time
import resource
import importlib.metadata

import numpy as np

BASELINES_ROOT = Path(__file__).resolve().parents[1]
ROOT = BASELINES_ROOT.parent
CONDITIONS = ('active', 'passive')
BRANCHES = ('averaged_trials', 'individual_trials')
RESULTS_ROOT = ROOT / 'results' / 'monkey'
GRID = np.arange(10, 571, 20)


def monkey_trial_split(labels) -> dict:
    n_trials = int(len(labels))
    boundary = int(n_trials * 0.8)
    return dict(
        boundary=boundary,
        train_trial_ids=list(range(boundary)),
        test_trial_ids=list(range(boundary, n_trials)),
        train_trials=boundary,
        test_trials=n_trials - boundary,
    )


def run_dir(root, method, branch, condition, seed):
    """One dataset root, then algorithm/trial branch/condition/seed."""
    return Path(root) / method / branch / condition / f'seed_{seed}'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_condition(data_dir, condition, trial_length=600, *, dtype=np.float32):
    if condition not in CONDITIONS or trial_length < 1:
        raise ValueError('Invalid condition or trial length')
    root = Path(data_dir)
    spike_path, label_path = root / f'spike_{condition}.npy', root / f'label_{condition}_ang.npy'
    x = np.load(spike_path, allow_pickle=False)
    y = np.asarray(np.load(label_path, allow_pickle=False)).reshape(-1)
    if (x.ndim != 2 or not x.shape[1] or x.shape[0] != len(y) * trial_length
            or not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x)
            or not np.isfinite(x).all() or not np.issubdtype(y.dtype, np.integer)
            or not np.array_equal(np.unique(y), np.arange(8))):
        raise ValueError('Expected finite (trials * length, neurons) and integer directions 0..7')
    with np.errstate(over='ignore', invalid='ignore'):
        trials = np.asarray(x, dtype=dtype)
    if not np.isfinite(trials).all():
        raise ValueError('Spike values overflow float32 conversion')
    return trials.reshape(len(y), trial_length, -1), y.astype(np.int64), {
        'spikes_sha256': sha256(spike_path), 'labels_sha256': sha256(label_path),
        'trials': len(y), 'trial_length': trial_length, 'neurons': x.shape[1],
        'direction_counts': np.bincount(y, minlength=8).tolist(),
        'time_definition': '1 ms bins, start -100 ms relative to movement onset; paper preprocessing convention',
    }


def select_trials(trials, directions, branch):
    if branch == 'averaged_trials':
        return np.stack([trials[directions == d].mean(0) for d in range(8)]), np.arange(8)
    if branch != 'individual_trials':
        raise ValueError(branch)
    return trials, directions


def export_result(folder, embedding, trial_index, direction, time_index, metadata, *, additional_exports=(), **arrays):
    """One row per embedded sample; never infer trial metadata from output order."""
    folder = Path(folder)
    xy = np.asarray(embedding)
    vectors = [np.asarray(a) for a in (trial_index, direction, time_index)]
    if (xy.ndim != 2 or xy.shape[1] not in (2, 3) or not len(xy)
            or any(v.shape != (len(xy),) for v in vectors) or not np.isfinite(xy).all()):
        raise ValueError('Embedding and metadata must have aligned nonempty rows')
    if any(not np.issubdtype(v.dtype, np.integer) for v in vectors):
        raise ValueError('Trial, direction and sample indices must be integers')
    if not np.isin(vectors[1], np.arange(8)).all():
        raise ValueError('Invalid direction')
    if ((vectors[0] < 0).any() or (vectors[2] < 0).any()
            or len(np.unique(np.column_stack((vectors[0], vectors[2])), axis=0)) != len(xy)):
        raise ValueError('Trial/time indices must be nonnegative and unique within each trial')
    if any(len(np.asarray(value)) != len(xy) for value in arrays.values()):
        raise ValueError('Extra arrays must align with embedding rows')
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'embedding.npz'
    with target.with_suffix('.npz.tmp').open('wb') as stream:
        np.savez_compressed(stream, embedding=xy, trial_index=vectors[0], direction=vectors[1],
                            time_index=vectors[2], **arrays)
    target.with_suffix('.npz.tmp').replace(target)
    method = metadata['method']
    time_metadata = dict(bin_width_ms=1, event_bin=100)
    exports = [target.name]
    exports.extend(export_tables_and_figures(folder, method, xy, *vectors,
                                            averaged=metadata['branch'] == 'averaged_trials',
                                            time_metadata=time_metadata))
    exports.extend(additional_exports)
    write_json(folder / 'manifest.json', dict(metadata, schema_version=3, rows=len(xy),
                                              time=time_metadata,
                                              direction_classes=list(range(8)),
                                              exports={name: sha256(folder / name) for name in exports},
                                              embedding_sha256=sha256(target), status='complete'))
    return target


def export_tables_and_figures(folder, method, xy, trial, direction, sample, *, averaged, time_metadata):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def save(stem, coordinates, trial_ids, directions, samples):
        csv_path, png_path = folder / (stem + '.csv'), folder / (stem + '.png')
        with csv_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['trial_index', 'direction', 'time_index'] +
                            [f'embedding_{i + 1}' for i in range(coordinates.shape[1])])
            writer.writerows([int(t), int(d), int(s), *point]
                             for point, t, d, s in zip(coordinates, trial_ids, directions, samples))
        figure = Figure(figsize=(11, 4.5), constrained_layout=True)
        FigureCanvasAgg(figure)
        for index, (colors, title, cmap) in enumerate(((directions, 'Direction', 'tab10'),
                                                      ((samples - time_metadata['event_bin']) * time_metadata['bin_width_ms'],
                                                       'Time (ms)', 'viridis')), 1):
            is_3d = coordinates.shape[1] == 3
            ax = figure.add_subplot(1, 2, index, projection="3d" if is_3d else None)
            scatter = ax.scatter(*[coordinates[:, d] for d in range(coordinates.shape[1])], c=colors,
                                 cmap=cmap, s=4, alpha=.7, rasterized=True)
            ax.set(xlabel='Embedding 1', ylabel='Embedding 2', title=title)
            if is_3d:
                ax.set_zlabel('Embedding 3')
            figure.colorbar(scatter, ax=ax)
        figure.savefig(png_path.with_suffix(".pdf"), dpi=200)
        figure.savefig(png_path, dpi=200)
        return [csv_path.name, png_path.with_suffix(".pdf").name, png_path.name]

    files = save(f'{method}_embedding', xy, trial, direction, sample)
    if not averaged:
        keys, inverse = np.unique(np.column_stack((direction, sample)), axis=0, return_inverse=True)
        means = np.zeros((len(keys), xy.shape[1]))
        np.add.at(means, inverse, xy)
        means /= np.bincount(inverse)[:, None]
        files.extend(save(f'{method}_embedding_trial_average', means,
                          keys[:, 0], keys[:, 0], keys[:, 1]))
    return files


def _export_full_data_hidden_cli(method, extract_hidden, args):
    if extract_hidden is None:
        raise ValueError(f'{method} does not provide pre-output hidden-layer feature extraction.')
    for condition in args.conditions:
        trials, directions, provenance = load_condition(
            args.data_root, condition, dtype=None if method == 'bcne' else np.float32,
        )
        for seed in args.seeds:
            folder = run_dir(args.output_root, method, 'individual_trials', condition, seed)
            manifest_path = folder / 'manifest.json'
            if not manifest_path.is_file():
                raise FileNotFoundError(f'Missing full-data individual_trials run: {manifest_path}')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest.get('status') != 'complete':
                raise ValueError(f'Incomplete full-data run: {folder}')
            target = folder / 'latent_features.npz'
            meta_path = folder / 'latent_features.json'
            if args.skip_complete and target.is_file() and meta_path.is_file():
                existing = json.loads(meta_path.read_text(encoding='utf-8'))
                if (
                    existing.get('status') == 'complete'
                    and existing.get('sha256') == sha256(target)
                    and existing.get('signature', {}).get('embedding_sha256') == manifest.get('embedding_sha256')
                    and existing.get('signature', {}).get('model_files') == manifest.get('model_files')
                ):
                    print(f'Complete hidden features, skipping: {folder}', flush=True)
                    continue
            print(f'Extracting full-data hidden features: {method}/{condition}/seed_{seed}', flush=True)
            extracted = extract_hidden(trials, directions, folder, args, seed)
            latent = np.asarray(extracted['latent'], dtype=np.float32)
            trial_idx = np.asarray(extracted['trial_index'], dtype=np.int64)
            direction = np.asarray(extracted['direction'], dtype=np.int64)
            time_idx = np.asarray(extracted['time_index'], dtype=np.int64)
            if latent.ndim != 2 or latent.shape[1] <= 3 or not np.isfinite(latent).all():
                raise ValueError(f'Expected finite hidden features with dim > 3, got {latent.shape}')
            tmp = target.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:
                np.savez_compressed(
                    stream,
                    latent=latent,
                    trial_index=trial_idx,
                    direction=direction,
                    time_index=time_idx,
                )
            tmp.replace(target)
            write_json(meta_path, {
                'status': 'complete',
                'method': method,
                'condition': condition,
                'seed': seed,
                'scope': 'full_data_individual_trials',
                'no_training': True,
                'no_default_parameter_change': True,
                'inference_device': extracted.get('inference_device', 'cpu'),
                'layer': extracted.get('layer', 'pre-output hidden activation'),
                'dimensions': int(latent.shape[1]),
                'rows': int(len(latent)),
                'sha256': sha256(target),
                'signature': {
                    'embedding_sha256': manifest['embedding_sha256'],
                    'model_files': manifest['model_files'],
                    'data': provenance,
                },
            })


def heldout_cli(method, fit):
    """Shared CLI for Monkey chronological 80/20 held-out whole-trial evaluation."""
    parser = argparse.ArgumentParser(description=f'Monkey {method}: chronological 80/20 held-out eval')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[123, 456, 789])
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=120 if method == 'marble' else 200)
    parser.add_argument('--max-iterations', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--graph-k', type=int, default=15)
    parser.add_argument('--skip-complete', action='store_true')
    args = parser.parse_args()
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if any(len(v) != len(set(v)) for v in (args.seeds, args.conditions)):
        parser.error('Seeds and conditions must be unique')

    impl = {
        'common.py': sha256(Path(__file__)),
        f'run_{method}_eval.py': sha256(Path(__file__).parent / f'run_{method}_eval.py'),
    }
    for condition in args.conditions:
        trials, directions, provenance = load_condition(
            args.data_root, condition, dtype=None if method == 'bcne' else np.float32,
        )
        pos_path = args.data_root / f'label_{condition}_pos.npy'
        sources = dict(
            spikes_sha256=provenance['spikes_sha256'],
            labels_sha256=provenance['labels_sha256'],
            positions_sha256=sha256(pos_path),
        )
        split = monkey_trial_split(directions)
        train_ids = np.asarray(split['train_trial_ids'], dtype=np.int64)
        test_ids = np.asarray(split['test_trial_ids'], dtype=np.int64)
        train_x, train_y = trials[train_ids], directions[train_ids]
        test_x, test_y = trials[test_ids], directions[test_ids]

        for seed in args.seeds:
            folder = Path(args.output_root) / method / 'individual_trials' / 'eval' / condition / f'seed_{seed}'
            manifest_path = folder / 'manifest.json'
            if folder.exists():
                if args.skip_complete and manifest_path.is_file():
                    prev = json.loads(manifest_path.read_text(encoding='utf-8'))
                    if (
                        prev.get('representation_status') == 'complete'
                        and prev.get('method') == method
                        and prev.get('condition') == condition
                        and prev.get('seed') == seed
                        and all(
                            (folder / name).is_file() and sha256(folder / name) == prev.get('files_sha256', {}).get(name)
                            for name in ('embeddings.npz', 'protocol.json', 'config.json', 'split.json')
                        )
                    ):
                        print(f'Complete eval, skipping: {folder}', flush=True)
                        continue
                raise FileExistsError(f'Existing or incompatible eval run: {folder}; choose another output root')
            folder.mkdir(parents=True)
            print(f'Running {method} eval {condition} seed={seed}: {folder}', flush=True)
            random.seed(seed)
            np.random.seed(seed)
            started = time.perf_counter()
            result = fit(train_x, train_y, test_x, folder, args, seed)
            elapsed = time.perf_counter() - started
            meta = result.get('metadata', {})

            arrays = {}
            for part, ids, part_y in (('train', train_ids, train_y), ('test', test_ids, test_y)):
                emb = np.asarray(result[part], dtype=np.float32)
                if emb.ndim == 3:
                    if emb.shape[0] != len(ids) or emb.shape[1] != len(GRID):
                        raise ValueError(f'Expected ({len(ids)}, {len(GRID)}, D) for {part}, got {emb.shape}')
                    emb = emb.reshape(-1, emb.shape[-1])
                elif emb.ndim != 2 or emb.shape[0] != len(ids) * len(GRID):
                    raise ValueError(f'Unexpected {part} embedding shape: {emb.shape}')
                if not np.isfinite(emb).all():
                    raise ValueError(f'Non-finite {part} embedding')
                arrays[f'{part}_embedding'] = emb
                arrays[f'{part}_trial_index'] = np.repeat(ids, len(GRID))
                arrays[f'{part}_time_index'] = np.tile(GRID, len(ids))
                arrays[f'{part}_direction'] = np.repeat(part_y, len(GRID))
                if f'{part}_latent' in result:
                    lat = np.asarray(result[f'{part}_latent'], dtype=np.float32)
                    if lat.ndim == 3:
                        lat = lat.reshape(-1, lat.shape[-1])
                    arrays[f'{part}_latent'] = lat

            emb_path = folder / 'embeddings.npz'
            tmp = emb_path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
            tmp.replace(emb_path)

            write_json(folder / 'split.json', split)
            config_payload = {
                'method': method,
                'condition': condition,
                'seed': seed,
                'device': args.device,
                'epochs': args.epochs,
                'max_iterations': args.max_iterations,
                'batch_size': args.batch_size,
                'graph_k': args.graph_k,
                'implementation_sha256': impl,
                'metadata': meta,
            }
            write_json(folder / 'config.json', config_payload)
            protocol_payload = {
                'evaluation_scope': 'inductive_unseen_whole_trials',
                'split': split,
                'sources': sources,
                'grid': GRID.tolist(),
                'preprocessing': meta.get('preprocessing', meta.get('protocol_variant')),
                'supervision': meta.get('supervision', 'direction-supervised' if method == 'cebra' else 'unsupervised'),
            }
            write_json(folder / 'protocol.json', protocol_payload)
            files_sha256 = {
                name: sha256(folder / name)
                for name in ('embeddings.npz', 'protocol.json', 'config.json', 'split.json')
            }
            write_json(manifest_path, {
                'schema_version': 1,
                'method': method,
                'condition': condition,
                'seed': seed,
                'status': 'complete',
                'representation_status': 'complete',
                'evaluation_scope': 'inductive_unseen_whole_trials',
                'elapsed_seconds': elapsed,
                'split': split,
                'files_sha256': files_sha256,
            })


def baseline_cli(method, fit, *, extract_hidden=None):
    parser = argparse.ArgumentParser(description=f'Monkey {method}: full-data descriptive workflow')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--branches', nargs='+', choices=BRANCHES,
                        default=list(BRANCHES))
    parser.add_argument('--seeds', nargs='+', type=int, default=[123, 456, 789])
    parser.add_argument('--dimensions', nargs='+', type=int, choices=(2, 3), default=[2, 3],
                        help='Embedding dimensions; 3D is trained only for seed 123')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=120 if method == 'marble' else 200)
    parser.add_argument('--max-iterations', type=int, default=5000)
    parser.add_argument('--skip-complete', action='store_true')
    parser.add_argument('--export-full-data-hidden', action='store_true',
                        help='Extract pre-output hidden activations from saved full-data individual_trials models.')
    if method == 'bcne':
        parser.add_argument('--stable-loss', action='store_true',
                            help='Use direct squared distances in the KL loss for selected runs')
    args = parser.parse_args()
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if args.export_full_data_hidden:
        _export_full_data_hidden_cli(method, extract_hidden, args)
        return
    if args.epochs < 1 or args.max_iterations < 1 or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Invalid epochs, iterations or seeds')
    if any(len(values) != len(set(values)) for values in (args.seeds, args.conditions, args.branches, args.dimensions)):
        parser.error('Seeds, conditions, branches and dimensions must be unique')
    if args.dimensions == [3] and 123 not in args.seeds:
        parser.error('3D training requires seed 123; add --seeds 123')
    if method == 'tphate' and 'individual_trials' in args.branches:
        print('Skipping T-PHATE individual_trials: only averaged_trials is enabled.', flush=True)
        args.branches = [branch for branch in args.branches if branch != 'individual_trials']
        if not args.branches:
            return
    implementation = {name: sha256(Path(__file__).parent / name)
                      for name in ('common.py', f'run_{method}.py')}
    if method == 'bcne':
        source = Path(os.environ.get('BCNE_SOURCE_DIR', str(BASELINES_ROOT / '.pixi/sources/BCNE')))
        for name in ('recursiveBCN_utils.py', 'temporal_pro.py', 'spatial_pro.py', 'spatial_OPT.py'):
            implementation[f'BCNE/{name}'] = sha256(source / name)
    for condition in args.conditions:
        trials, directions, provenance = load_condition(
            args.data_root, condition, dtype=None if method == 'bcne' else np.float32)
        for branch in args.branches:
            dimensions = args.dimensions
            for seed, dimension in ((seed, dim) for seed in args.seeds for dim in dimensions
                                    if dim == 2 or seed == 123):
                folder = run_dir(args.output_root, method, branch, condition, seed)
                if dimension == 3:
                    folder = folder.with_name(folder.name + "_3D")
                config = dict(method=method, branch=branch, condition=condition, seed=seed,
                              device=args.device, epochs=args.epochs, max_iterations=args.max_iterations,
                              output_dimension=dimension,
                              implementation_sha256=implementation,
                              data=provenance, supervised=method == 'cebra',
                              averaging='before embedding' if branch == 'averaged_trials' else 'none; post-average for display only')
                if method == 'bcne' and args.stable_loss:
                    config['loss_implementation'] = f'{dimension}-D KL with direct coordinate differences'
                if folder.exists():
                    manifest = folder / 'manifest.json'
                    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
                    if (args.skip_complete and previous.get('status') == 'complete'
                            and all(previous.get(k) == v for k, v in config.items())
                            and (folder / 'embedding.npz').is_file()
                            and previous.get('embedding_sha256') == sha256(folder / 'embedding.npz')
                            and previous.get('exports')
                            and all((folder / name).is_file() and sha256(folder / name) == digest
                                    for name, digest in previous['exports'].items())
                            and previous.get('model_files')
                            and all((folder / name).is_file() and sha256(folder / name) == digest
                                    for name, digest in previous.get('model_files', {}).items())):
                        print(f'Complete, skipping: {folder}', flush=True)
                        continue
                    raise FileExistsError(f'Existing or incompatible run: {folder}; choose another output root')
                folder.mkdir(parents=True)
                write_json(folder / 'manifest.json', dict(config, status='running'))
                print(f'Running {method} {branch} {condition} seed={seed}: {folder}', flush=True)
                random.seed(seed)
                np.random.seed(seed)
                start = time.perf_counter()
                try:
                    x, y = select_trials(trials, directions, branch)
                    args.current_branch = branch
                    args.current_dimension = dimension
                    result = fit(x, y, folder, args, seed)
                    if branch == 'averaged_trials':
                        result['trial_index'] = np.asarray(result['direction'], dtype=np.int64)
                    elapsed = time.perf_counter() - start
                    extra = result.pop('metadata', {})
                    versions = {}
                    for package in ('numpy', 'scipy', 'scikit-learn', 'torch', 'tensorflow', 'cebra', 'tphate', 'marble'):
                        try:
                            versions[package] = importlib.metadata.version(package)
                        except importlib.metadata.PackageNotFoundError:
                            pass
                    model_files = {p.name: sha256(p) for p in folder.iterdir()
                                   if p.is_file() and (p.name.startswith('model') or p.name in ('pca.joblib', 'preprocessing.joblib'))}
                    export_result(folder, metadata=dict(config, **extra, elapsed_seconds=elapsed, model_files=model_files,
                        process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                        resource_scope='Process lifetime peak RSS; elapsed includes preprocessing and fitting; Linux',
                        package_versions=versions), **result)
                except Exception as error:
                    write_json(folder / 'manifest.json', dict(config, status='failed', error=str(error)))
                    raise


if __name__ == '__main__':
    raise SystemExit('Use a baselines/monkey/run_<algorithm>.py entry point.')
