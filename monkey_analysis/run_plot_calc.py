"""Unified Monkey analysis I/O and calculation runner.

All tasks default to `--methods geotrinity` and write outputs to `results/monkey/figures/calc/`.
Pass `--methods all` when generating multi-method comparison tables for plotting.
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# =============================================================================
# Shared I/O and Constants
# =============================================================================

"""Shared constants, I/O helpers, bundle validators, and eval loaders for Monkey analysis."""
import argparse
import csv
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / 'results/monkey'
BRANCHES = ('averaged_trials', 'individual_trials')
CONDITIONS = ('active', 'passive')


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path | str, payload) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def run_dir(root: Path | str, method: str, branch: str, condition: str, seed: int) -> Path:
    return Path(root) / method / branch / condition / f'seed_{seed}'


def load_condition(data_root: Path | str, condition: str, *, dtype=np.float32):
    folder = Path(data_root)
    spikes_path = folder / f'spike_{condition}.npy'
    labels_path = folder / f'label_{condition}_ang.npy'
    trials = np.asarray(np.load(spikes_path, allow_pickle=False), dtype=dtype)
    directions = np.load(labels_path, allow_pickle=False).reshape(-1).astype(int)
    if trials.ndim == 2:
        if trials.shape[0] != len(directions) * 600:
            raise ValueError(f'Unexpected spike shape {trials.shape} for {len(directions)} trials')
        trials = trials.reshape(len(directions), 600, trials.shape[1])
    provenance = dict(
        spikes_sha256=sha256(spikes_path),
        labels_sha256=sha256(labels_path),
        trials=int(trials.shape[0]),
        neurons=int(trials.shape[-1]),
    )
    return trials, directions, provenance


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

SEEDS = (123, 456, 789)
DIRECTIONS = tuple(range(8))
TRIAL_LENGTH = 600
GRID = np.arange(10, 571, 20)
METHODS = ('cebra', 'marble', 'bcne', 'geotrinity')
PLOT_METHODS = ('cebra', 'marble', 'bcne', 'geotrinity')
PLOT_NAMES = dict(geotrinity='GeoTrinity (LMDS)', cebra='CEBRA (behavior)', marble='MARBLE', bcne='BCNE')
DISPLAY = dict(cebra='CEBRA (behavior)', marble='MARBLE', bcne='BCNE', geotrinity='GeoTrinity LMDS')
MAIN_DISPLAY = {
    'geotrinity': 'GeoTrinity',
    'cebra': 'CEBRA (behavior)',
    'marble': 'MARBLE',
    'bcne': 'BCNE',
    'tphate': 'T-PHATE',
}

NATIVE_EVAL_PANEL_PREFIX = 'individual_trials_native_eval_main_preview'
AVERAGED_TABLES = (
    'algorithm_visualization_metrics.csv',
    'neighbor_time_gap_cdf.csv',
    'radial_per_time.csv',
    'temporal_rank_summary.csv',
    'radial_shift_summary.csv',
)
S6_POINTCLOUD_TABLES = (
    'individual_trials_pointcloud_joint_summary.csv',
    'individual_trials_pointcloud_main_metrics_joint_summary.csv',
)
FULL_DECODING_SUMMARY = 'individual_trials_full_decoding_joint_summary.csv'
FULL_DECODING_CONFUSION = 'individual_trials_full_decoding_confusion.csv'


@dataclass(frozen=True)
class EmbeddingPanel:
    """Validated coordinates and visual encodings for one subplot."""

    method: str
    representation: str
    condition: str
    coordinates: np.ndarray
    directions: np.ndarray
    time_index: np.ndarray
    trial_indices: np.ndarray
    source: Path
    transformation: str


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def clean(value):
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No data for {path}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: clean(v) for k, v in row.items()} for row in rows)


def write_rows(path, rows):
    if not rows:
        raise ValueError(f'No evaluation rows for {path}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_numeric(path):
    """Restore numeric plot fields from existing CSVs without changing the files."""
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value == '':
                row[key] = None
                continue
            try:
                number = float(value)
            except ValueError:
                continue
            row[key] = int(number) if number.is_integer() else number
    return rows


def calc_root(root):
    return Path(root) / 'figures/calc'


def analysis_folder(root, analysis, branch, condition, seed):
    return calc_root(root) / analysis / branch / condition / f'seed_{seed}'


def evaluation_package_sha256(root=ROOT):
    package = Path(root) / 'src/geotrinity/report/evaluation'
    files = sorted(path for path in package.rglob('*.py') if path.is_file())
    if not files:
        raise FileNotFoundError(f'No Python files in evaluation package: {package}')
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def discover_seeds(root, methods, branches, conditions):
    """Discover existing experiment IDs, including seeds with only 3D exports."""
    seeds = set()
    for method in methods:
        for branch in branches:
            for condition in conditions:
                for folder in (Path(root) / method / branch / condition).glob('seed_*'):
                    match = re.fullmatch(r'seed_(\d+)(?:_3D)?', folder.name)
                    if match and folder.is_dir() and int(match[1]) < 2**32:
                        manifest = folder / 'manifest.json'
                        complete = False
                        if manifest.is_file():
                            try:
                                complete = json.loads(manifest.read_text()).get('status') == 'complete'
                            except (OSError, ValueError):
                                pass
                        if (folder / 'geotrinity.pt').is_file() or (complete and (folder / 'embedding.npz').is_file()):
                            seeds.add(int(match[1]))
    return sorted(seeds)


def _selected_seeds(args, parser, *, allow_empty=False):
    seeds = args.seeds
    if seeds is None:
        seeds = discover_seeds(args.output_root, args.methods, args.branches, args.conditions)
    if (not seeds and not allow_empty) or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error('No experiments discovered, or --seeds are not distinct nonnegative 32-bit integers.')
    return seeds


def figure_source(calc, name):
    """Return the canonical calculation input path."""
    return calc / name


def trial_sample_sources(calc, condition):
    csv_path = figure_source(calc, f'trial_as_sample/{condition}_trial_as_sample.csv')
    return csv_path, csv_path.with_name(f'{condition}_config.json')


def native_eval_panel_path(root, kind):
    folder = Path(root) / 'figures/calc'
    prefix = NATIVE_EVAL_PANEL_PREFIX
    protocol = json.loads((folder / f'{prefix}_protocol.json').read_text())
    path = folder / f'{prefix}_{kind}.csv'
    if (protocol.get('status') != 'complete' or protocol.get('seeds') != [123, 456, 789]
            or protocol.get('representation') != 'native Eval' or protocol.get('decoder_k') != 30
            or protocol.get('grid') != list(range(10, 571, 20))
            or protocol.get('artifacts_sha256', {}).get(kind) != sha256(path)):
        raise ValueError(f'Expected complete native Eval panel data: {path}')
    return path


def s6_sources(calc):
    return (
        calc / 'joint_summary.csv',
        calc / 'latent_joint_summary.csv',
        *(figure_source(calc, name) for name in (*S6_POINTCLOUD_TABLES, FULL_DECODING_SUMMARY)),
        calc / 'individual_trials_eval_train_test/native_summary.csv',
    )


def supplementary_sources(root, seeds):
    """List the saved inputs for the final S4–S8 panels."""
    calc = root / 'figures/calc'
    averaged = calc / 'averaged_metrics'
    eval_runs = [
        root / 'geotrinity/individual_trials/eval' / condition / f'seed_{seed}'
        for condition in ('active', 'passive')
        for seed in seeds
    ]
    generation = [
        calc / kind / 'individual_trials' / condition / f'seed_{seed}' / name
        for condition in ('active', 'passive')
        for seed in (123, 456, 789)
        for kind, names in (
            ('reconstruction', ('manifest.json', 'geotrinity.npz')),
            ('generation', ('manifest.json', 'trials.npz', 'statistics.npz', 'metrics.csv',
                            'plot_data.npz', 'plot_data.json')),
        )
        for name in names
    ]
    return {
        'S4': [
            (run / f'lmds/{name}' if (run / f'lmds/{name}').is_file() else run / name)
            if name.startswith('latent_') else run / name
            for run in eval_runs
            for name in (
                'manifest.json', 'embeddings.npz', 'protocol.json', 'config.json', 'split.json',
                'latent_train_lmds.csv', 'latent_test_lmds.csv',
            )
        ],
        'S5': [averaged / name for name in ('protocol.json', *AVERAGED_TABLES)],
        'S6': [*s6_sources(calc), calc / 'latent_protocol.json',
               calc / 'individual_trials_eval_train_test/native_protocol.json'],
        'S7': [calc / f'{NATIVE_EVAL_PANEL_PREFIX}_{name}' for name in ('protocol.json', 'trajectories.csv')]
              + [figure_source(calc, FULL_DECODING_CONFUSION)],
        'S8': generation,
    }


def _save_prepared(path, arrays, metadata, sources):
    """Save derived data with auditable input and output fingerprints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    write_json(path.with_suffix('.json'), dict(
        metadata,
        schema_version=1,
        status='complete',
        arrays_sha256=sha256(path),
        implementation_sha256=sha256(Path(__file__)),
        sources={str(Path(p).resolve()): sha256(p) for p in sources},
    ))


def _load_prepared(path):
    path = Path(path)
    if not path.is_file() or not path.with_suffix('.json').is_file():
        raise FileNotFoundError(
            f'Missing calculation: {path}; run python monkey_analysis/run_plot_calc.py prepare first.'
        )
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta.get('status') != 'complete' or meta.get('schema_version') != 1 or meta.get('arrays_sha256') != sha256(path):
        raise ValueError(f'Incomplete or changed calculation: {path}')
    for source, digest in meta['sources'].items():
        if not Path(source).is_file() or sha256(source) != digest:
            raise ValueError(f'Calculation input changed: {source}; rerun the calculation.')
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle), meta


def _representation_folder(root, method, branch, condition, seed, dimensions):
    folder = Path(root) / method / branch / condition / f'seed_{seed}'
    if dimensions == 3 and method != 'geotrinity':
        folder = folder.with_name(folder.name + '_3D')
    return folder


def validate_bundle(bundle, manifest):
    """Validate shared per-trial time and direction fields for every method."""
    required = {'trial_index', 'time_index', 'direction'}
    if manifest.get('schema_version') != 3 or not required <= bundle.keys():
        raise ValueError('Monkey exports require schema_version=3 and trial_index/time_index/direction')
    values = [np.asarray(bundle[key]) for key in ('trial_index', 'time_index', 'direction')]
    trials, times, directions = values
    if (any(v.ndim != 1 or not np.isfinite(v).all() for v in values)
            or any(v.shape != times.shape for v in values)
            or any(not np.array_equal(v, v.astype(np.int64)) for v in values)
            or not len(times) or (trials < 0).any() or (times < 0).any()
            or not np.isin(directions, np.arange(8)).all()
            or len(np.unique(np.column_stack((trials, times)), axis=0)) != len(times)):
        raise ValueError('Invalid or duplicate monkey trial/time/direction rows')


def validate_center_bundle(bundle, manifest):
    """Validate the current GeoTrinity representation schema before scoring or rendering."""
    message = 'GeoTrinity exports require schema_version=3 with lower-center sample indices'
    validate_bundle(bundle, manifest)
    required = {'window_start', 'window_end'}
    if manifest.get('schema_version') != 3 or not required <= bundle.keys():
        raise ValueError(message)
    arrays = [np.asarray(bundle[key]) for key in ('time_index', 'window_start', 'window_end')]
    times, starts, ends = arrays
    if (any(value.ndim != 1 or not np.isfinite(value).all() for value in arrays)
            or any(value.shape != times.shape for value in arrays)
            or any(not np.array_equal(value, value.astype(np.int64)) for value in arrays)
            or (starts > ends).any()
            or not np.array_equal(times, (starts + ends) // 2)):
        raise ValueError(message)


def load_bundle(root, method, branch, condition, seed, *, dimensions=2):
    """Load one saved representation after checking identity, hash and labels."""
    if dimensions not in (2, 3):
        raise ValueError('Monkey representations require 2 or 3 dimensions')
    if dimensions == 3 and seed != 123:
        raise ValueError('Saved 3D Monkey representations require seed 123')
    folder = Path(root) / method / branch / condition / f'seed_{seed}'
    if dimensions == 3 and method != 'geotrinity':
        folder = folder.with_name(folder.name + '_3D')
    manifest = json.loads((folder / 'manifest.json').read_text())
    expected = dict(method=method, branch=branch, condition=condition, seed=seed)
    if (manifest.get('status') != 'complete'
            or any(manifest.get(key) != value for key, value in expected.items())
            or (dimensions == 3 and method != 'geotrinity' and manifest.get('output_dimension') != 3)):
        raise ValueError(f'Incomplete or altered result: {folder}')
    if manifest.get('embedding_sha256') != sha256(folder / 'embedding.npz'):
        raise ValueError(f'Incomplete or altered result: {folder}')
    with np.load(folder / 'embedding.npz', allow_pickle=False) as data:
        bundle = dict(data)
    validate_bundle(bundle, manifest)
    if method == 'geotrinity':
        validate_center_bundle(bundle, manifest)
    return bundle, manifest


def load_plot_bundle(root, method, branch, condition, seed, *, dimensions=2):
    if dimensions not in (2, 3) or (dimensions == 3 and seed != 123):
        raise ValueError('Saved 3D Monkey representations require seed 123; dimensions must be 2 or 3.')
    folder = _representation_folder(root, method, branch, condition, seed, dimensions)
    arrays, meta = _load_prepared(calc_root(root) / 'representations' / folder.relative_to(root) / 'embedding.npz')
    expected = dict(method=method, branch=branch, condition=condition, seed=seed)
    if any(meta['representation'].get(key) != value for key, value in expected.items()):
        raise ValueError('Prepared representation identity differs from the requested result.')
    return arrays, meta['representation']


def load_overview(root, data_root, condition):
    arrays, meta = _load_prepared(calc_root(root) / 'overview' / f'{condition}.npz')
    if meta['data_root'] != str(Path(data_root).resolve()) or meta['condition'] != condition:
        raise ValueError('Requested data root/condition differs from the prepared overview.')
    return dict(
        positions=arrays['positions'],
        directions=arrays['directions'],
        activity={k: arrays['activity_' + k] for k in ('time_ms', 'mean', 'std')},
        direction_activity=arrays['direction_activity'],
        direction_counts=arrays['direction_counts'],
        trials=meta['trials'],
        neurons=meta['neurons'],
        provenance=meta['provenance'],
    )


def load_eval_seed_panels(args):
    """Validate saved inductive LMDS exports and identical trial splits across seeds."""
    panels, records = {}, []
    for condition in ('active', 'passive'):
        reference = None
        for seed in args.seeds:
            folder = args.results / 'geotrinity/individual_trials/eval' / condition / f'seed_{seed}'
            manifest = json.loads((folder / 'manifest.json').read_text())
            if (manifest.get('status') != 'complete' or manifest.get('method') != 'geotrinity'
                    or manifest.get('condition') != condition or manifest.get('seed') != seed
                    or manifest.get('schema_version') != 1):
                raise ValueError(f'Incomplete or inconsistent eval identity: {folder}')
            for name in ('embeddings.npz', 'protocol.json', 'config.json', 'split.json'):
                expected = manifest.get('files_sha256', {}).get(name)
                if not expected or sha256(folder / name) != expected:
                    raise ValueError(f'Missing or altered eval input: {folder / name}')
            protocol = json.loads((folder / 'protocol.json').read_text())
            split = json.loads((folder / 'split.json').read_text())
            if (split != manifest['split'] or split != protocol['split']
                    or split.get('strategy') not in (None, 'chronological_whole_trial_80_20')
                    or manifest.get('evaluation_scope') != 'inductive_unseen_whole_trials'
                    or protocol.get('spaces', {}).get('lmds') != 2):
                raise ValueError(f'Unexpected evaluation split or space: {folder}')
            with np.load(folder / 'embeddings.npz', allow_pickle=False) as saved:
                data = {
                    f'{part}_{field}': saved[f'{part}_{field}'].copy()
                    for part in ('train', 'test')
                    for field in ('lmds', 'direction', 'trial_index', 'time_index')
                }
            metadata = {key: value for key, value in data.items() if not key.endswith('_lmds')}
            if reference is None:
                reference = (split, metadata, protocol['sources'])
            elif (split != reference[0] or protocol['sources'] != reference[2]
                  or any(not np.array_equal(value, reference[1][key]) for key, value in metadata.items())):
                raise ValueError(f'Across-seed split, data or evaluation anchors differ: {folder}')
            if np.intersect1d(data['train_trial_index'], data['test_trial_index']).size:
                raise ValueError(f'Overlapping train/test trials: {folder}')
            for part in ('train', 'test'):
                xy = data[f'{part}_lmds']
                directions = data[f'{part}_direction']
                trials = data[f'{part}_trial_index']
                times = data[f'{part}_time_index']
                n = len(directions)
                if (xy.shape != (n, 2) or not np.isfinite(xy).all() or np.any(np.ptp(xy, axis=0) <= 0)
                        or times.shape != (n,) or trials.shape != (n,)
                        or any(not np.issubdtype(v.dtype, np.integer) for v in (directions, trials, times))
                        or not np.array_equal(np.unique(directions), np.arange(8))
                        or np.any((times < 0) | (times > 599))
                        or not np.array_equal(np.unique(trials), split[f'{part}_trial_ids'])
                        or not np.array_equal(np.unique(times), protocol[f'actual_{part}_grid'])):
                    raise ValueError(f'Invalid LMDS coordinates or sample metadata: {folder}, {part}')
                for trial in np.unique(trials):
                    mask = trials == trial
                    if np.unique(directions[mask]).size != 1 or not np.array_equal(np.sort(times[mask]), protocol[f'actual_{part}_grid']):
                        raise ValueError(f'Incomplete or mislabeled trial: {folder}, {trial}')
                panels[condition, part, seed] = EmbeddingPanel(
                    method='GeoTrinity (LMDS)',
                    representation='individual',
                    condition=condition,
                    coordinates=xy,
                    directions=directions,
                    time_index=times,
                    trial_indices=trials,
                    source=folder / 'embeddings.npz',
                    transformation='saved training layout' if part == 'train' else 'inductive transform with fitted training layout',
                )
                records.append(dict(
                    condition=condition,
                    partition=part,
                    seed=seed,
                    rows=n,
                    trials=len(np.unique(trials)),
                    time_min=int(times.min()),
                    time_max=int(times.max()),
                    source=str(folder / 'embeddings.npz'),
                    sha256=manifest['files_sha256']['embeddings.npz'],
                ))
    return panels, records


def load_eval_window_panels(args):
    """Use all CSV windows underlying latent_train/test_by_input, checked against eval anchors."""
    anchors, _ = load_eval_seed_panels(args)
    panels, records = {}, []
    reference = {}
    for condition in ('active', 'passive'):
        for seed in args.seeds:
            folder = args.results / 'geotrinity/individual_trials/eval' / condition / f'seed_{seed}'
            manifest = json.loads((folder / 'manifest.json').read_text())
            config = json.loads((folder / 'config.json').read_text())['config']
            span = (int(config['time_steps']) - 1) * int(config['tau'])
            stride = int(config['stride'])
            if not 0 <= span < 600 or stride < 1:
                raise ValueError(f'Invalid window settings: {folder}')
            starts = np.arange(0, 600 - span, stride)
            if config.get('ensure_full_coverage', False) and starts[-1] != 599 - span:
                starts = np.append(starts, 599 - span)
            centers = starts + span // 2
            for part in ('train', 'test'):
                source = folder / f'lmds/latent_{part}_lmds.csv'
                if not source.is_file():
                    source = folder / f'latent_{part}_lmds.csv'
                expected = manifest['files_sha256'].get(str(source.relative_to(folder)))
                if not expected or sha256(source) != expected:
                    raise ValueError(f'Missing or altered full-window export: {source}')
                with source.open() as stream:
                    if next(csv.reader(stream)) != ['index', 'label', 'y0', 'y1']:
                        raise ValueError(f'Unexpected embedding CSV columns: {source}')
                values = np.loadtxt(source, delimiter=',', skiprows=1, ndmin=2)
                anchor = anchors[condition, part, seed]
                ids = np.asarray(manifest['split'][f'{part}_trial_ids'])
                n = len(ids) * len(centers)
                if (values.shape != (n, 4) or not np.isfinite(values).all()
                        or n != manifest[f'{part}_windows']
                        or not np.array_equal(values[:, 0], np.arange(n))):
                    raise ValueError(f'Incomplete or invalid full-window export: {source}')
                trials = np.repeat(ids, len(centers))
                times = np.tile(centers, len(ids))
                trial_directions = np.asarray([anchor.directions[np.flatnonzero(anchor.trial_indices == trial)[0]] for trial in ids])
                directions = np.repeat(trial_directions, len(centers))
                if not np.array_equal(values[:, 1], directions):
                    raise ValueError(f'Full-window directions disagree with eval labels: {source}')
                positions = np.searchsorted(centers, anchor.time_index)
                if np.any(positions >= len(centers)) or not np.array_equal(centers[positions], anchor.time_index):
                    raise ValueError(f'Eval time anchors absent from full-window CSV: {source}')
                anchor_rows = np.searchsorted(ids, anchor.trial_indices) * len(centers) + positions
                if not np.array_equal(values[anchor_rows, 2:], anchor.coordinates):
                    raise ValueError(f'Full-window coordinates differ from saved eval anchors: {source}')
                key = (condition, part)
                if key not in reference:
                    reference[key] = (trials, times, directions)
                elif any(not np.array_equal(a, b) for a, b in zip(reference[key], (trials, times, directions))):
                    raise ValueError(f'Full-window samples differ across seeds: {source}')
                panels[condition, part, seed] = replace(
                    anchor,
                    coordinates=values[:, 2:],
                    directions=directions,
                    time_index=times,
                    trial_indices=trials,
                    source=source,
                )
                records.append(dict(
                    condition=condition,
                    partition=part,
                    seed=seed,
                    rows=n,
                    trials=len(ids),
                    time_min=int(centers.min()),
                    time_max=int(centers.max()),
                    source=str(source),
                    sha256=expected,
                ))
    return panels, records


def resolve_methods(requested, available, *, default=('geotrinity',)):
    """Resolve CLI --methods argument; defaults to ('geotrinity',) and expands 'all'."""
    if not requested:
        return list(default)
    if 'all' in requested:
        return list(available)
    resolved = []
    for method in requested:
        if method not in available:
            raise ValueError(f'Unknown method {method!r}; expected one of {tuple(available)} or "all"')
        if method not in resolved:
            resolved.append(method)
    return resolved

# =============================================================================
# Core Calculations (Averaged, Pooled, Trial Embedding, Evaluation Helpers)
# =============================================================================

"""Monkey representation export, comparison, activity, reconstruction controls, S5 metrics, and calculation orchestration."""
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import argparse
import importlib.metadata
from types import SimpleNamespace
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_samples

from geotrinity.report.evaluation import aggregate_seed_fields, safe_correlation

def export_trinity_result(
    trainer,
    labels,
    folder,
    *,
    condition,
    branch,
    provenance,
    elapsed_seconds=None,
    resources=None,
    checkpoint_sha256=None,
):
    """Export existing native latent and both layout stages without fitting anything."""
    model_config = trainer.transformer_config
    if trainer.transformer_model is None or model_config is None:
        raise RuntimeError('A fitted Transformer is required to export GeoTrinity results')
    metadata = trainer.train_window_metadata
    ids = as_numpy(metadata['trial_indices']).astype(np.int64)
    times = as_numpy(metadata['centers']).astype(np.int64)
    direction = as_numpy(labels).astype(np.int64)[ids]
    cached = getattr(trainer, '_monkey_saved_latent', None)
    latent = as_numpy(cached if cached is not None else trainer.encode(trainer.train_windows_data))
    if latent.shape != (len(ids), model_config.emb_dim):
        raise ValueError('Saved latent must align with training windows and the fitted latent dimension')
    arrays = dict(
        latent=latent,
        trial_index=ids,
        direction=direction,
        time_index=times,
        gather_indices=as_numpy(metadata['gather_indices']),
        window_start=as_numpy(metadata['starts']),
        window_end=as_numpy(metadata['ends']),
    )
    validate_center_bundle(arrays, {'schema_version': 3})
    for stage in ('latent', 'diffusion'):
        layouts = getattr(trainer, f'{stage}_layouts', {}) or {}
        for method, coordinates in layouts.items():
            arrays[f'{stage}_{method}'] = as_numpy(coordinates)
    saved_layouts_3d = getattr(trainer, '_monkey_saved_layouts_3d', None) or {}
    for method, title in (('lmds', 'LMDS'), ('umap', 'UMAP')):
        if saved_layouts_3d.get(method) is not None:
            coordinates = as_numpy(saved_layouts_3d[method])
            if coordinates.shape != (len(ids), 3) or not np.isfinite(coordinates).all():
                raise ValueError(f'Saved 3D latent {title} must contain finite coordinates aligned with training windows')
            arrays[f'latent_{method}_3d'] = coordinates
    if 'latent_lmds' not in arrays:
        raise ValueError('A saved latent LMDS layout is required for the main figure')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'embedding.npz'
    temporary = folder / 'embedding.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, embedding=arrays['latent_lmds'], **arrays)
    temporary.replace(target)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    record = dict(
        schema_version=3,
        status='complete',
        method='geotrinity',
        branch=branch,
        condition=condition,
        seed=trainer.config.seed,
        supervised=False,
        data=provenance,
        time=dict(bin_width_ms=1, event_bin=100),
        direction_classes=list(range(8)),
        checkpoint_sha256=checkpoint_sha256,
        config=asdict(trainer.config),
        transformer_config=asdict(model_config),
        rows=len(ids),
        embedding_sha256=digest.hexdigest(),
        layout_dimensions={
            key: value.shape[1] for key, value in arrays.items() if key.startswith(('latent_', 'diffusion_'))
        },
        elapsed_seconds=elapsed_seconds,
        averaging='before embedding' if branch == 'averaged_trials' else 'none; post-average for display only',
    )
    record.update(resources or {})
    temporary = folder / 'manifest.json.tmp'
    temporary.write_text(json.dumps(record, indent=2, default=str, allow_nan=False) + '\n')
    temporary.replace(folder / 'manifest.json')
    return target


def load_trinity_run(checkpoint, condition, branch, data_root, device='cpu'):
    """Restore against original input and fingerprint; never substitute fake input."""
    import torch
    from geotrinity import TimeTrinity

    checkpoint = Path(checkpoint)
    from geotrinity.utils.checkpoint import torch_load_checkpoint
    saved = torch_load_checkpoint(checkpoint, map_location='cpu', mmap=True)
    config = saved['config'].replace(device=device)
    root = Path(data_root)
    values = np.load(root / f'spike_{condition}.npy', allow_pickle=False)
    labels = np.asarray(np.load(root / f'label_{condition}_ang.npy', allow_pickle=False)).reshape(-1)
    if values.ndim != 2 or len(values) != len(labels) * 600 or not np.array_equal(np.unique(labels), np.arange(8)):
        raise ValueError('Invalid original trial data')
    # Match the training loader before averaging. Fortran-ordered .npy inputs
    # otherwise select a different Torch reduction order and change input bytes.
    trials = np.asarray(values.reshape(len(labels), 600, -1), dtype=np.float32, order='C')
    provenance = {
        key: sha256(file)
        for key, file in (
            ('spikes_sha256', root / f'spike_{condition}.npy'),
            ('labels_sha256', root / f'label_{condition}_ang.npy'),
        )
    }
    if branch == 'averaged_trials':
        raw_tensor = torch.from_numpy(trials)
        trials = torch.stack([raw_tensor[torch.from_numpy(labels == d)].mean(0) for d in range(8)]).numpy()
        labels = np.arange(8)
    elif branch != 'individual_trials':
        raise ValueError(branch)
    run_record = checkpoint.parent / 'run.json'
    if run_record.exists():
        recorded = json.loads(run_record.read_text())
        if recorded.get('standardize'):
            raise ValueError('This workflow expects unstandardized input; checkpoint used standardization')
        if any(recorded['data'][key] != value for key, value in provenance.items()):
            raise ValueError('Checkpoint data fingerprint does not match original files')
    model = TimeTrinity(train_data=torch.from_numpy(trials), train_labels=torch.from_numpy(labels), config=config)
    model.load(str(checkpoint))
    model._monkey_saved_latent = saved.get('artifacts', {}).get('latent', {}).get('train_latent')
    model._monkey_saved_layouts_3d = saved.get('artifacts', {}).get('latent', {}).get('layouts_3d', {})
    return model, trials, labels, provenance


def mean_trajectories(embedding, directions, times):
    x, y, t = map(as_numpy, (embedding, directions, times))
    result = {}
    for direction in np.unique(y):
        supported = np.unique(t[y == direction])
        result[int(direction)] = (supported, np.stack([x[(y == direction) & (t == time)].mean(0) for time in supported]))
    return result


def monkey_window_behavior(
    positions,
    directions,
    metadata,
    *,
    trial_offset=0,
    velocity_sigma_ms=5.0,
    bin_width_ms=1.0,
):
    """Align raw behavior to lower-center window anchors, then select a common grid."""
    from scipy.ndimage import gaussian_filter1d

    positions, directions = np.asarray(positions, dtype=float), np.asarray(directions)
    if (positions.ndim != 3 or positions.shape[1:] != (600, 2)
            or directions.shape != (len(positions),) or not np.isfinite(positions).all()
            or not np.isfinite([velocity_sigma_ms, bin_width_ms]).all()
            or velocity_sigma_ms < 0 or bin_width_ms <= 0):
        raise ValueError('Finite (trials,600,2) behavior, aligned labels and valid time parameters required')
    ids = as_numpy(metadata['trial_indices']).astype(np.int64)
    times = as_numpy(metadata['centers']).astype(np.int64)
    if (ids.shape != times.shape or (ids < 0).any() or (ids >= len(positions)).any()
            or (times < 0).any() or (times >= 600).any()):
        raise ValueError('Window anchors must belong to the supplied trial partition')
    smooth = (
        gaussian_filter1d(positions, velocity_sigma_ms / bin_width_ms, axis=1, mode='nearest')
        if velocity_sigma_ms
        else positions
    )
    velocity = np.gradient(smooth, bin_width_ms / 1000, axis=1)
    mask = np.isin(times, np.arange(10, 571, 20))
    if not mask.any():
        raise ValueError('No window centers on the common 10:20:570 evaluation grid')
    local_ids, selected_times = ids[mask], times[mask]
    return dict(
        mask=mask,
        trial_index=local_ids + trial_offset,
        time_index=selected_times,
        direction=directions[local_ids],
        position=positions[local_ids, selected_times],
        velocity=velocity[local_ids, selected_times],
    )


def monkey_test_geometry(embedding, behavior):
    """Per-test-trial RSA and within-trial circular-shift/time-only controls."""
    from geotrinity.report.evaluation import distance_rsa

    embedding = np.asarray(embedding)
    if len(embedding) != len(behavior['time_index']):
        raise ValueError('Geometry coordinates must align with behavioral anchors')
    rows, curves, support = [], [], None
    for trial in np.unique(behavior['trial_index']):
        mask = behavior['trial_index'] == trial
        order = np.argsort(behavior['time_index'][mask])
        times = behavior['time_index'][mask][order]
        if len(times) < 3 or (support is not None and not np.array_equal(times, support)):
            raise ValueError('Every test trial needs the same grid of at least three centers')
        if not np.all(np.diff(times) == np.diff(times)[0]):
            raise ValueError('Roll-shift controls require a uniformly spaced evaluation grid')
        support = times
        position, z = behavior['position'][mask][order], embedding[mask][order]
        rho = distance_rsa(position, z)
        shifted = []
        for shift in range(-(len(times) // 2), (len(times) + 1) // 2):
            score = distance_rsa(np.roll(position, shift, axis=0), z)
            curves.append(dict(
                trial_index=int(trial),
                direction=int(behavior['direction'][mask][0]),
                shift_bins=int(shift * np.diff(times)[0]),
                rsa=score,
            ))
            if shift and score is not None:
                shifted.append(score)
        rows.append(dict(
            trial_index=int(trial),
            direction=int(behavior['direction'][mask][0]),
            samples=len(times),
            rsa=rho,
            time_only_rsa=distance_rsa(position, times[:, None]),
            zero_shift_advantage=rho - float(np.median(shifted)) if rho is not None and shifted else None,
        ))
    return rows, curves


def regression_row(target, prediction):
    from geotrinity.report.evaluation import regression_prediction_metrics

    row = regression_prediction_metrics(target, prediction)
    row['r2_x'], row['r2_y'] = row.pop('r2_per_output')
    return row


def export_evaluations(folder, spaces, train, test, *, decoder_k, decoder_metric, condition, seed, method='geotrinity'):
    """Save every test prediction and trial score, separated by evaluation category."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from geotrinity.report.evaluation import knn_behavior_predictions

    folder = Path(folder)
    regression = {
        name: dict(
            summary=[],
            per_trial=[],
            arrays={
                'target': test[name],
                'trial_index': test['trial_index'],
                'time_index': test['time_index'],
                'direction': test['direction'],
            },
        )
        for name in ('position', 'velocity')
    }
    direction_rows, direction_summary = [], []
    direction_arrays = {key: test[key] for key in ('direction', 'trial_index', 'time_index')}
    geometry_rows, roll_rows, geometry_summary = [], [], []
    for space, (train_features, test_features) in spaces.items():
        info = dict(method=method, condition=condition, seed=seed, space=space, dimensions=train_features.shape[1])
        continuous, predicted_direction = knn_behavior_predictions(
            train_features,
            test_features,
            np.column_stack((train['position'], train['velocity'])),
            train['direction'],
            k=decoder_k,
            metric=decoder_metric,
        )
        direction_arrays[f'{space}_prediction'] = predicted_direction
        direction_arrays[f'{space}_confusion_matrix'] = confusion_matrix(
            test['direction'], predicted_direction, labels=np.arange(8)
        )
        direction_summary.append(dict(
            info,
            accuracy=float(accuracy_score(test['direction'], predicted_direction)),
            balanced_accuracy=float(balanced_accuracy_score(test['direction'], predicted_direction)),
            samples=len(predicted_direction),
        ))
        for name, predicted in (('position', continuous[:, :2]), ('velocity', continuous[:, 2:])):
            regression[name]['arrays'][f'{space}_prediction'] = predicted
            regression[name]['summary'].append(dict(info, **regression_row(test[name], predicted)))
            for trial in np.unique(test['trial_index']):
                mask = test['trial_index'] == trial
                regression[name]['per_trial'].append(dict(
                    info,
                    trial_index=int(trial),
                    direction=int(test['direction'][mask][0]),
                    **regression_row(test[name][mask], predicted[mask]),
                ))
        for trial in np.unique(test['trial_index']):
            mask = test['trial_index'] == trial
            direction_rows.append(dict(
                info,
                trial_index=int(trial),
                direction=int(test['direction'][mask][0]),
                accuracy=float(np.mean(predicted_direction[mask] == test['direction'][mask])),
                samples=int(mask.sum()),
            ))
        geometry, curves = monkey_test_geometry(test_features, test)
        geometry_rows.extend(dict(info, **row) for row in geometry)
        roll_rows.extend(dict(info, **row) for row in curves)
        means = {}
        for key in ('rsa', 'time_only_rsa', 'zero_shift_advantage'):
            valid = [row[key] for row in geometry if row[key] is not None]
            means[key] = float(np.mean(valid)) if valid else None
            means[key + '_valid_trials'] = len(valid)
        geometry_summary.append(dict(info, test_trials=len(geometry), **means))
    for name, values in regression.items():
        target = folder / 'decoding' / name
        write_rows(target / 'summary.csv', values['summary'])
        write_rows(target / 'per_trial.csv', values['per_trial'])
        np.savez_compressed(target / 'predictions.npz', **values['arrays'])
    target = folder / 'decoding/direction'
    write_rows(target / 'summary.csv', direction_summary)
    write_rows(target / 'per_trial.csv', direction_rows)
    np.savez_compressed(target / 'predictions.npz', **direction_arrays)
    target = folder / 'behavior_geometry/individual_trials'
    write_rows(target / 'per_trial.csv', geometry_rows)
    write_rows(target / 'summary.csv', geometry_summary)
    write_rows(folder / 'controls/roll_shift/curves.csv', roll_rows)
    write_rows(
        folder / 'controls/roll_shift/per_trial.csv',
        [
            {
                key: row[key]
                for key in ('method', 'condition', 'seed', 'space', 'trial_index', 'direction', 'zero_shift_advantage')
            }
            for row in geometry_rows
        ],
    )
    # A time-only baseline is independent of representation; save it just once.
    first_space = next(iter(spaces))
    write_rows(
        folder / 'controls/time_only/per_trial.csv',
        [
            {key: row[key] for key in ('condition', 'seed', 'trial_index', 'direction', 'time_only_rsa')}
            for row in geometry_rows
            if row['space'] == first_space
        ],
    )


def export_trinity(args):
    for seed in args.seeds:
        for branch in args.branches:
            for condition in args.conditions:
                folder = run_dir(args.output_root, 'geotrinity', branch, condition, seed)
                checkpoint = folder / 'geotrinity.pt'
                model, _, labels, provenance = load_trinity_run(checkpoint, condition, branch, args.data_root, args.device)
                if model.config.seed != seed:
                    raise ValueError(f'Checkpoint seed {model.config.seed} differs from requested seed {seed}')
                run_record = checkpoint.parent / 'run.json'
                record = json.loads(run_record.read_text()) if run_record.exists() else {}
                export_trinity_result(
                    model,
                    labels,
                    folder,
                    condition=condition,
                    branch=branch,
                    provenance=provenance,
                    elapsed_seconds=record.get('elapsed_seconds'),
                    checkpoint_sha256=sha256(checkpoint),
                    resources={
                        key: record[key]
                        for key in ('process_peak_rss_mb', 'peak_cuda_allocated_mb', 'resource_scope')
                        if key in record
                    },
                )


def evaluate(args):
    from geotrinity.report.evaluation import evaluate_temporal_embedding

    records, inventory = [], []
    available = getattr(args, 'available_runs', None)
    for method in args.methods:
        for branch in args.branches:
            for condition in args.conditions:
                source_branch = 'individual_trials' if branch == 'averaged_trials' and method in ('cebra', 'marble') else branch
                if available is not None and not any((method, source_branch, condition, seed) in available for seed in args.seeds):
                    continue
                _, _, provenance = load_condition(args.data_root, condition)
                for seed in args.seeds:
                    source_branch = (
                        'individual_trials'
                        if branch == 'averaged_trials' and method in ('cebra', 'marble')
                        else branch
                    )
                    if available is not None and (method, source_branch, condition, seed) not in available:
                        continue
                    folder = run_dir(args.output_root, method, source_branch, condition, seed)
                    if method == 'tphate' and branch == 'individual_trials':
                        inventory.append(dict(
                            method=method,
                            branch=branch,
                            condition=condition,
                            seed=seed,
                            status='skipped',
                            reason='Excluded by protocol',
                        ))
                        continue
                    meta = json.loads((folder / 'manifest.json').read_text())
                    if (any(meta.get(k) != v for k, v in dict(method=method, branch=source_branch, condition=condition, seed=seed).items())
                            or meta.get('status') != 'complete'
                            or meta.get('embedding_sha256') != sha256(folder / 'embedding.npz')
                            or any(meta['data'][k] != provenance[k] for k in ('spikes_sha256', 'labels_sha256'))):
                        raise ValueError(f'Incomplete, changed or incompatible data: {folder}')
                    with np.load(folder / 'embedding.npz', allow_pickle=False) as source:
                        data = dict(source)
                    validate_bundle(data, meta)
                    if method == 'geotrinity':
                        validate_center_bundle(data, meta)
                    grid = np.arange(10, 571, 20)
                    keep = np.isin(data['time_index'], grid)
                    trial_index = data['trial_index']
                    ids = np.unique(trial_index)
                    if any(not np.array_equal(np.sort(data['time_index'][(trial_index == trial) & keep]), grid) for trial in ids):
                        raise ValueError(f'Incomplete common temporal support: {folder}')
                    layout_coordinate = 'latent_lmds' if method == 'geotrinity' else 'embedding'
                    spaces = {'layout': data[layout_coordinate]}
                    if 'latent' in data and not getattr(args, 'layout_only', False):
                        spaces['latent'] = data['latent']
                    for space, coordinates in spaces.items():
                        evaluated = coordinates[keep]
                        trial_ids = trial_index[keep]
                        sample_ids = data['time_index'][keep]
                        directions = data['direction'][keep]
                        averaging = 'input' if branch == 'averaged_trials' else 'none'
                        if source_branch != branch:
                            trajectories = mean_trajectories(evaluated, directions, sample_ids)
                            evaluated = np.concatenate([trajectories[d][1] for d in range(8)])
                            trial_ids = directions = np.repeat(np.arange(8), len(grid))
                            sample_ids = np.tile(grid, 8)
                            averaging = 'post_embedding'
                        metrics = evaluate_temporal_embedding(
                            evaluated,
                            trial_ids,
                            sample_ids,
                            directions,
                            interval=20,
                            k=args.k,
                            seed=seed,
                        )
                        for row in metrics:
                            records.append(dict(
                                method=method,
                                branch=branch,
                                condition=condition,
                                seed=seed,
                                space=space,
                                coordinate=layout_coordinate if space == 'layout' else 'latent',
                                averaging=averaging,
                                supervised=meta['supervised'],
                                scope='full_data_descriptive',
                                **row,
                            ))
                    inventory.append(meta)
    target = calc_root(args.output_root) / 'comparison'
    target.mkdir(parents=True, exist_ok=True)
    if records:
        with (target / 'per_trial.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        groups = {}
        keys = ('method', 'branch', 'condition', 'seed', 'space', 'coordinate')
        for row in records:
            groups.setdefault(tuple(row[key] for key in keys), []).append(row)
        summaries = []
        for identity, group in groups.items():
            summary = dict(zip(keys, identity))
            for field in ('direction_purity', 'successor_recall'):
                values = [float(row[field]) for row in group if row.get(field) is not None and row[field] != '']
                summary[field] = float(np.mean(values)) if values else None
            summaries.append(summary)
        write_rows(target / 'per_seed.csv', summaries)
    write_json(target / 'inventory.json', inventory)
    main_groups = [
        {
            int(row['seed'])
            for row in records
            if row['method'] == method and row['branch'] == 'individual_trials'
            and row['condition'] == condition and row['space'] == 'layout'
        }
        for method in ('geotrinity', 'cebra', 'marble', 'bcne')
        for condition in ('active', 'passive')
    ]
    comparison_seeds = sorted(set.intersection(*main_groups))
    write_json(target / 'protocol.json', dict(
        methods=args.methods,
        branches=args.branches,
        conditions=args.conditions,
        seeds=args.seeds,
        comparison_seeds=comparison_seeds,
        grid_bins=list(range(10, 571, 20)),
        interval_ms=20,
        schema_version=3,
        layout_coordinates={method: 'latent_lmds' if method == 'geotrinity' else 'embedding' for method in args.methods},
        k=args.k,
        scope='Full-data descriptive metrics. CEBRA uses direction supervision. Seeds are not biological replicates.',
        average_comparison='Different averaging orders retained; not an isolated algorithm effect.',
    ))


def evaluate_heldout(args):
    """Score exported baseline eval runs in the main project environment."""
    if args.action != 'evaluate' or not set(args.methods) <= {'cebra', 'marble', 'bcne'}:
        raise ValueError('--scope eval supports --action evaluate --methods cebra marble bcne; GeoTrinity uses its eval runner')
    if (args.decoder_k < 1 or not np.isfinite([args.velocity_sigma_ms, args.bin_width_ms]).all()
            or args.velocity_sigma_ms < 0 or args.bin_width_ms <= 0):
        raise ValueError('Positive decoder k/bin width and nonnegative velocity smoothing required')
    for method in args.methods:
        for condition in args.conditions:
            _, labels, sources = load_condition(args.data_root, condition)
            split = monkey_trial_split(labels)
            boundary = split['boundary']
            positions_path = args.data_root / f'label_{condition}_pos.npy'
            positions = np.load(positions_path, allow_pickle=False)
            if positions.shape != (len(labels) * 600, 2) or not np.isfinite(positions).all():
                raise ValueError('Original positions must be finite (trials*600,2)')
            positions = positions.reshape(len(labels), 600, 2)
            sources['positions_sha256'] = sha256(positions_path)
            for seed in args.seeds:
                folder = args.output_root / method / 'individual_trials/eval' / condition / f'seed_{seed}'
                manifest = json.loads((folder / 'manifest.json').read_text())
                protocol_data = json.loads((folder / 'protocol.json').read_text()) if (folder / 'protocol.json').is_file() else {}
                expected = dict(method=method, condition=condition, seed=seed)
                signature = manifest.get('signature') or {}
                saved_split = signature.get('split', manifest.get('split', protocol_data.get('split')))
                saved_sources = signature.get('sources', protocol_data.get('sources')) or {}
                if (manifest.get('representation_status') != 'complete'
                        or any(manifest.get(k) != v for k, v in expected.items())
                        or (signature and any(signature.get(k) != v for k, v in expected.items()))
                        or saved_split != split
                        or any(saved_sources.get(k) != sources[k] for k in ('spikes_sha256', 'labels_sha256', 'positions_sha256'))
                        or not manifest.get('files_sha256')):
                    raise ValueError(f'Unmatched eval export/data/split: {folder}')
                for name, digest in manifest['files_sha256'].items():
                    path = folder / name
                    if not path.is_file() or sha256(path) != digest:
                        raise ValueError(f'Missing or changed representation: {path}')
                aligned, features = [], []
                with np.load(folder / 'embeddings.npz', allow_pickle=False) as bundle:
                    for name, trial_ids, offset, raw_pos, raw_labels in (
                        ('train', split['train_trial_ids'], 0, positions[:boundary], labels[:boundary]),
                        ('test', split['test_trial_ids'], boundary, positions[boundary:], labels[boundary:]),
                    ):
                        ids, times = bundle[name + '_trial_index'], bundle[name + '_time_index']
                        expected_ids = np.repeat(trial_ids, 29)
                        expected_times = np.tile(np.arange(10, 571, 20), len(trial_ids))
                        if (not np.array_equal(ids, expected_ids) or not np.array_equal(times, expected_times)
                                or not np.array_equal(bundle[name + '_direction'], np.repeat(labels[trial_ids], 29))):
                            raise ValueError('Export must cover every original trial on the exact common 29-point grid')
                        z = bundle[name + '_embedding']
                        if z.shape != (len(ids), 2) or not np.isfinite(z).all():
                            raise ValueError('Expected finite 2D evaluation coordinates')
                        features.append(z.copy())
                        aligned.append(monkey_window_behavior(
                            raw_pos,
                            raw_labels,
                            dict(trial_indices=ids - offset, centers=times),
                            trial_offset=offset,
                            velocity_sigma_ms=args.velocity_sigma_ms,
                            bin_width_ms=args.bin_width_ms,
                        ))
                source_folder = folder
                folder = calc_root(args.output_root) / 'comparison/eval' / method / condition / f'seed_{seed}'
                folder.mkdir(parents=True, exist_ok=True)
                evaluation = dict(
                    decoder_k=args.decoder_k,
                    decoder_metric=args.decoder_metric,
                    velocity_sigma_ms=args.velocity_sigma_ms,
                    bin_width_ms=args.bin_width_ms,
                )
                record = dict(
                    schema_version=1,
                    method=method,
                    condition=condition,
                    seed=seed,
                    status='running',
                    evaluation=evaluation,
                    representation_sha256=sha256(source_folder / 'embeddings.npz'),
                    sources=sources,
                    split=split,
                )
                write_json(folder / 'evaluation_manifest.json', record)
                try:
                    export_evaluations(
                        folder,
                        {'embedding': tuple(features)},
                        *aligned,
                        decoder_k=args.decoder_k,
                        decoder_metric=args.decoder_metric,
                        condition=condition,
                        seed=seed,
                        method=method,
                    )
                    write_json(folder / 'evaluation_protocol.json', dict(
                        evaluation=evaluation,
                        grid=np.arange(10, 571, 20).tolist(),
                        position_unit='original input units',
                        velocity_unit='original input units per second',
                        velocity_definition='within-trial Gaussian smoothing then numpy.gradient',
                        rsa='per-trial Pearson correlation of Euclidean RDM upper triangles',
                        controls='all unique within-trial circular shifts; time-only RSA',
                        undefined_metrics='null/empty for constant targets or RDMs',
                        interpretation='CEBRA direction-supervised; MARBLE and BCNE unsupervised; '
                                       'BCNE uses frozen training preprocessing; seeds are not animals',
                    ))
                    record.update(
                        status='complete',
                        implementation_sha256={
                            'monkey_analysis/run_plot_calc.py': sha256(Path(__file__)),
                            'evaluation_package': evaluation_package_sha256(ROOT),
                        },
                    )
                    outputs = [folder / 'evaluation_protocol.json']
                    for category in ('decoding', 'behavior_geometry', 'controls'):
                        outputs.extend(p for p in (folder / category).rglob('*') if p.is_file())
                    record['files_sha256'] = {str(p.relative_to(folder)): sha256(p) for p in outputs}
                    write_json(folder / 'evaluation_manifest.json', record)
                except Exception as error:
                    record.update(status='failed', error=f'{type(error).__name__}: {error}')
                    write_json(folder / 'evaluation_manifest.json', record)
                    raise


def _add_comparison_options(parser):
    parser.add_argument('--action', choices=('export', 'evaluate'), default='evaluate')
    parser.add_argument(
        '--scope',
        choices=('full', 'eval'),
        default='full',
        help='full: existing descriptive workflow; eval: score unseen-trial baseline exports',
    )
    parser.add_argument('--methods', nargs='+', choices=('all', 'geotrinity', 'cebra', 'bcne', 'marble', 'tphate'), default=['geotrinity'])
    parser.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    parser.add_argument('--conditions', nargs='+', choices=('active', 'passive'), default=['active', 'passive'])
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--device', choices=('cpu', 'auto', 'cuda'), default='auto')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--layout-only',
        action='store_true',
        help='Evaluate saved 2D layouts only; omit high-dimensional latent comparisons.',
    )
    parser.add_argument('--decoder-k', type=int, default=30)
    parser.add_argument('--decoder-metric', choices=('euclidean', 'cosine'), default='euclidean')
    parser.add_argument('--velocity-sigma-ms', type=float, default=5.0)
    parser.add_argument('--bin-width-ms', type=float, default=1.0)


def run_comparison(args, parser):
    avail = ('cebra', 'marble', 'bcne') if args.scope == 'eval' else ('geotrinity', 'cebra', 'bcne', 'marble', 'tphate')
    args.methods = resolve_methods(args.methods, avail)
    if args.seeds is None:
        args.seeds = [123, 456, 789] if args.scope == 'eval' else _selected_seeds(args, parser)
    if args.k < 1 or len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Positive k and unique nonnegative 32-bit seeds required')
    if args.scope == 'eval':
        evaluate_heldout(args)
        return
    if args.action == 'export' and 'geotrinity' in args.methods:
        export_trinity(args)
    if args.action == 'evaluate':
        evaluate(args)


ACTIVITY_METRICS = (
    'whole_mean',
    'baseline_mean',
    'movement_mean',
    'movement_minus_baseline',
    'movement_population_peak',
)


def neural_activity_summary(trials, directions):
    """Neuron mean per trial, then direction-specific trial mean and SD (ddof=0)."""
    trials, directions = np.asarray(trials), np.asarray(directions)
    if (trials.ndim != 3 or trials.shape[1] != 600 or not trials.shape[2]
            or directions.shape != (len(trials),) or not np.isfinite(trials).all()
            or not np.array_equal(np.unique(directions), np.arange(8))):
        raise ValueError('Activity requires finite (trials, 600, neurons) data and directions 0..7')
    means, deviations = [], []
    for direction in range(8):
        values = trials[directions == direction].mean(axis=2)
        means.append(values.mean(axis=0))
        deviations.append(values.std(axis=0))
    return dict(time_ms=np.arange(600) - 100, mean=np.stack(means), std=np.stack(deviations))


def activity_amplitudes(trials):
    """Trial-level input amplitudes; no scaling, absolute value or normalization."""
    trials = np.asarray(trials, dtype=np.float64)
    if (trials.ndim != 3 or trials.shape[1] != 600 or not trials.shape[2]
            or not np.isfinite(trials).all()):
        raise ValueError('Expected finite (trials, 600, channels) input')
    population = trials.mean(axis=2)
    baseline, movement = population[:, :100].mean(1), population[:, 100:].mean(1)
    values = np.column_stack((population.mean(1), baseline, movement,
                              movement - baseline, population[:, 100:].max(1)))
    return population, values


def run_activity(args, parser):
    """Compare input signal amplitudes with direction-stratified trial bootstrap."""
    if args.bootstrap < 100 or not 0 <= args.bootstrap_seed < 2**32:
        parser.error('--bootstrap must be >=100 and --bootstrap-seed a nonnegative 32-bit integer')
    folder = calc_root(args.output_root) / 'raw_activity'
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    observed, draws, channel_values, labels = {}, {}, {}, {}
    trial_rows, direction_rows, sources, arrays = [], [], {}, {}
    for condition in ('active', 'passive'):
        trials, directions, source = load_condition(args.data_root, condition, dtype=np.float64)
        population, values = activity_amplitudes(trials)
        labels[condition] = directions
        sources[condition] = dict(
            source,
            shape=list(trials.shape),
            minimum=float(trials.min()),
            maximum=float(trials.max()),
            negative_fraction=float((trials < 0).mean()),
        )
        by_direction, boot = [], np.zeros((args.bootstrap, len(ACTIVITY_METRICS)))
        channels = []
        for direction in range(8):
            selected = values[directions == direction]
            by_direction.append(selected.mean(0))
            indices = rng.integers(len(selected), size=(args.bootstrap, len(selected)))
            boot += selected[indices].mean(1) / 8
            group = trials[directions == direction]
            base, move = group[:, :100].mean((0, 1)), group[:, 100:].mean((0, 1))
            channels.append(np.column_stack((group.mean((0, 1)), base, move, move - base)))
            for metric, value in zip(ACTIVITY_METRICS, selected.mean(0)):
                direction_rows.append(dict(
                    condition=condition,
                    direction_deg=direction * 45,
                    n_trials=len(selected),
                    metric=metric,
                    mean=float(value),
                ))
        for trial_id, (direction, row) in enumerate(zip(directions, values)):
            trial_rows.append(dict(
                condition=condition,
                trial_id=trial_id,
                direction_deg=int(direction) * 45,
                **dict(zip(ACTIVITY_METRICS, map(float, row))),
            ))
        observed[condition] = np.stack(by_direction)
        draws[condition] = boot
        channel_values[condition] = np.stack(channels).mean(0)
        arrays[condition + '_population_timecourse'] = population
        arrays[condition + '_direction'] = directions
    if channel_values['active'].shape != channel_values['passive'].shape:
        raise ValueError('Conditions have different channel counts; paired channel summaries are unavailable')
    summary, channel_rows, differences = [], [], draws['active'] - draws['passive']
    for j, metric in enumerate(ACTIVITY_METRICS):
        a, p = observed['active'][:, j].mean(), observed['passive'][:, j].mean()
        lo, hi = np.quantile(differences[:, j], [0.025, 0.975])
        row = dict(
            metric=metric,
            active_mean=float(a),
            passive_mean=float(p),
            difference=float(a - p),
            difference_ci_low=float(lo),
            difference_ci_high=float(hi),
            active_higher_directions=int((observed['active'][:, j] > observed['passive'][:, j]).sum()),
            active_ci_low=float(np.quantile(draws['active'][:, j], 0.025)),
            active_ci_high=float(np.quantile(draws['active'][:, j], 0.975)),
            passive_ci_low=float(np.quantile(draws['passive'][:, j], 0.025)),
            passive_ci_high=float(np.quantile(draws['passive'][:, j], 0.975)),
        )
        summary.append(row)
        if j < 4:
            for channel, (av, pv) in enumerate(zip(channel_values['active'][:, j], channel_values['passive'][:, j])):
                channel_rows.append(dict(
                    metric=metric,
                    channel_index=channel,
                    active_mean=float(av),
                    passive_mean=float(pv),
                    difference=float(av - pv),
                ))
    write_rows(folder / 'summary.csv', summary)
    write_rows(folder / 'per_trial.csv', trial_rows)
    write_rows(folder / 'per_direction.csv', direction_rows)
    write_rows(folder / 'per_channel.csv', channel_rows)
    np.savez_compressed(
        folder / 'activity.npz',
        time_ms=np.arange(600) - 100,
        bootstrap_active=draws['active'],
        bootstrap_passive=draws['passive'],
        **arrays,
    )
    write_json(folder / 'protocol.json', dict(
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
        bootstrap_repeats=args.bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        metric_order=list(ACTIVITY_METRICS),
        units='Input NPY units; physical rate units not established',
        windows=dict(
            baseline='indices [0,100), nominal -100..-1 ms',
            movement='indices [100,600), nominal 0..499 ms',
        ),
        estimand='Mean over channels and time per trial; mean over trials within direction; equal weight to eight directions',
        uncertainty='Percentile 95% CI; independent complete-trial resampling within each condition/direction. Channels and time bins stay together. Conditional on this recording and these directions.',
        peak='Maximum over movement time of the per-trial channel-mean signal',
        channel_correspondence='Column indices only; neuron identities not verified by metadata',
        limitations='No animal/session replication; no inference to other animals. Input arrays may already be smoothed/preprocessed; no conversion to Hz. Baseline correction is within trial.',
    ))
    text = [
        '# Raw Input Neural Signal Amplitude Comparison',
        '',
        'No standardization or absolute value applied; channels and time are averaged within each trial first, then summarized equally across directions.',
        f"Actual trial counts: Active {len(labels['active'])}; Passive {len(labels['passive'])}.",
        '',
        '|Metric|Active|Passive|Active−Passive (95% CI)|Directions with Active Higher|',
        '|---|---:|---:|---:|---:|',
    ]
    for row in summary:
        text.append(
            f"|{row['metric']}|{row['active_mean']:.8f}|{row['passive_mean']:.8f}|"
            f"{row['difference']:.8f} [{row['difference_ci_low']:.8f}, {row['difference_ci_high']:.8f}]|"
            f"{row['active_higher_directions']}/8|"
        )
    for j, description in ((2, 'Movement window mean'), (3, 'Increase relative to pre-movement baseline')):
        row = summary[j]
        evidence = (
            'supports higher Active amplitude'
            if row['difference_ci_low'] > 0
            else 'supports higher Passive amplitude'
            if row['difference_ci_high'] < 0
            else 'difference CI crosses zero; insufficient evidence to determine direction'
        )
        text.extend(['', f'{description}: {evidence}.'])
    text.extend([
        '',
        'Units are raw input NPY numeric units and should not be assumed to be Hz or unprocessed voltage amplitudes.',
        'The baseline window covers the first 100 time points and the movement window covers the last 500 time points, following preprocessing conventions.',
        'Intervals come from complete-trial bootstrap stratified by condition and direction; neither time points nor channels are treated as independent samples.',
        'Baseline correction subtracts each trial\'s own pre-movement mean. Peak is the maximum of the channel-averaged curve.',
        'Results describe this recording only and do not support population inference or causal claims that Active causes stronger neural activity.',
        '',
    ])
    (folder / 'analysis.md').write_text('\n'.join(text))
    print(json.dumps(dict(output=str(folder), summary=summary), indent=2))


def activity_geometry_correlation(x, y, strata):
    """Raw and group-adjusted Spearman correlation (residualized marginal ranks)."""
    from scipy.stats import rankdata

    x, y = rankdata(x), rankdata(y)

    def correlation(a, b):
        a, b = a - a.mean(), b - b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / denominator) if denominator > 1e-12 else float('nan')

    raw = correlation(x, y)
    for group in np.unique(strata):
        mask = strata == group
        x[mask] -= x[mask].mean()
        y[mask] -= y[mask].mean()
    return raw, correlation(x, y)


def activity_geometry_spread(means, seconds, directions):
    """Direction-balanced RMS radius around the condition's own centroid."""
    mean = np.stack([means[directions == d].mean(0) for d in range(8)]).mean(0)
    second = np.mean([seconds[directions == d].mean() for d in range(8)])
    return float(np.sqrt(max(second - mean @ mean, 0)))


def run_activity_geometry(args, parser):
    """Associate observed input amplitude with existing shared 2D LMDS geometry."""
    import scipy

    if args.bootstrap < 100 or not 0 <= args.bootstrap_seed < 2**32:
        parser.error('Use --bootstrap >=100 and a nonnegative 32-bit --bootstrap-seed')
    source_folder = args.output_root / 'geotrinity/pooled_trials' / f'seed_{args.seed}'
    embedding_path, manifest_path = source_folder / 'embeddings.npz', source_folder / 'run.json'
    manifest = json.loads(manifest_path.read_text())
    signature = manifest['signature']
    if (manifest.get('status') != 'complete' or signature.get('standardize') is not False
            or signature.get('condition_map') != {'0': 'active', '1': 'passive'}):
        raise ValueError('Expected complete, unstandardized pooled Active/Passive result')
    keys = ('condition', 'direction', 'original_trial_id', 'pooled_trial_id', 'centers', 'latent_lmds')
    with np.load(embedding_path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in keys}
    xy = arrays['latent_lmds'].astype(np.float64)
    n = len(xy)
    if (xy.shape != (n, 2) or not np.isfinite(xy).all()
            or any(arrays[key].shape != (n,) or not np.issubdtype(arrays[key].dtype, np.integer) for key in keys[:-1])
            or set(np.unique(arrays['condition'])) != {0, 1}):
        raise ValueError('Expected finite 2D coordinates with integer window metadata')
    rows, sources, reference_grid = [], {}, None
    for code, condition in enumerate(('active', 'passive')):
        trials, directions, _ = load_condition(args.data_root, condition, dtype=np.float64)
        for kind, name in (('spike', f'spike_{condition}.npy'), ('label', f'label_{condition}_ang.npy')):
            path = args.data_root / name
            digest = sha256(path)
            if signature['data'][f'{kind}_{condition}'] != digest:
                raise ValueError(f'Raw source no longer matches pooled training data: {path}')
            sources[name] = dict(path=str(path), sha256=digest)
        condition_mask = arrays['condition'] == code
        if not np.array_equal(np.unique(arrays['original_trial_id'][condition_mask]), np.arange(len(trials))):
            raise ValueError('Analysis requires every original trial, once, in the pooled export')
        for trial_id, (trial, direction) in enumerate(zip(trials, directions)):
            indices = np.flatnonzero(condition_mask & (arrays['original_trial_id'] == trial_id))
            indices = indices[np.argsort(arrays['centers'][indices])]
            centers = arrays['centers'][indices]
            if (len(np.unique(arrays['pooled_trial_id'][indices])) != 1
                    or not np.all(arrays['direction'][indices] == direction)
                    or len(np.unique(centers)) != len(centers) or centers.min() < 0 or centers.max() >= 600):
                raise ValueError('Invalid trial identity/direction/time alignment')
            if reference_grid is None:
                reference_grid = centers
            if not np.array_equal(centers, reference_grid):
                raise ValueError('Trials must share identical time samples')
            before = centers < 100
            if not before.any() or before.all():
                raise ValueError('Require both movement and baseline coordinates')
            points = xy[indices]
            movement = points[~before]
            mean = movement.mean(0)
            baseline_point = points[before].mean(0)
            population = trial.mean(1)
            amplitude = population[centers[~before]].mean()
            rows.append(dict(
                condition=condition,
                direction=int(direction),
                trial_id=trial_id,
                pooled_trial_id=int(arrays['pooled_trial_id'][indices[0]]),
                movement_mean=float(amplitude),
                movement_minus_baseline=float(amplitude - population[:100].mean()),
                trial_radius=float(np.sqrt(np.mean(np.sum((movement - mean) ** 2, axis=1)))),
                baseline_displacement=float(np.sqrt(np.mean(np.sum((movement - baseline_point) ** 2, axis=1)))),
                centroid_x=float(mean[0]),
                centroid_y=float(mean[1]),
                second_moment=float(np.mean(np.sum(movement ** 2, axis=1))),
            ))
    folder = calc_root(args.output_root) / 'activity_geometry' / f'seed_{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    correlation_rows, spread_rows = [], []
    # Every bootstrap draw resamples complete trials within condition x direction.
    conditions = np.array([row['condition'] for row in rows])
    directions = np.array([row['direction'] for row in rows])
    strata = directions + 8 * (conditions == 'passive')
    indices_by_stratum = [np.flatnonzero(strata == group) for group in np.unique(strata)]
    bootstrap_indices = np.stack([
        np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in indices_by_stratum])
        for _ in range(args.bootstrap)
    ])
    for group in ('pooled', 'active', 'passive'):
        mask = np.ones(len(rows), dtype=bool) if group == 'pooled' else conditions == group
        selected = np.flatnonzero(mask)
        boot = np.stack([sample[mask[sample]] for sample in bootstrap_indices])
        for amplitude in ('movement_mean', 'movement_minus_baseline'):
            x = np.array([row[amplitude] for row in rows])
            for geometry in ('trial_radius', 'baseline_displacement'):
                y = np.array([row[geometry] for row in rows])
                raw, adjusted = activity_geometry_correlation(x[selected], y[selected], strata[selected])
                estimates = np.array([activity_geometry_correlation(x[b], y[b], strata[b]) for b in boot])
                lower, upper = np.quantile(estimates, [0.025, 0.975], axis=0)
                correlation_rows.append(dict(
                    group=group,
                    amplitude=amplitude,
                    geometry=geometry,
                    n_trials=len(selected),
                    raw_spearman=raw,
                    raw_ci_low=float(lower[0]),
                    raw_ci_high=float(upper[0]),
                    adjusted_spearman=adjusted,
                    adjusted_ci_low=float(lower[1]),
                    adjusted_ci_high=float(upper[1]),
                ))
    means = np.array([[row['centroid_x'], row['centroid_y']] for row in rows])
    seconds = np.array([row['second_moment'] for row in rows])
    spread_draws = []
    for condition in ('active', 'passive'):
        mask = conditions == condition
        selected = np.flatnonzero(mask)
        boot = [sample[mask[sample]] for sample in bootstrap_indices]
        estimate = activity_geometry_spread(means[selected], seconds[selected], directions[selected])
        samples = np.array([activity_geometry_spread(means[b], seconds[b], directions[b]) for b in boot])
        spread_draws.append(samples)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        within = np.mean([
            np.mean([row['trial_radius'] ** 2 for row in rows if row['condition'] == condition and row['direction'] == d])
            for d in range(8)
        ])
        spread_rows.append(dict(
            condition=condition,
            n_trials=len(selected),
            rms_radius=estimate,
            ci_low=float(lo),
            ci_high=float(hi),
            within_trial_variance=float(within),
            between_trial_centroid_variance=float(max(estimate ** 2 - within, 0)),
        ))
    delta = spread_draws[0] - spread_draws[1]
    lo, hi = np.quantile(delta, [0.025, 0.975])
    contrast = dict(
        active_minus_passive=spread_rows[0]['rms_radius'] - spread_rows[1]['rms_radius'],
        ci_low=float(lo),
        ci_high=float(hi),
    )
    write_rows(folder / 'per_trial.csv', rows)
    write_rows(folder / 'correlations.csv', correlation_rows)
    write_rows(folder / 'condition_spread.csv', spread_rows)
    write_json(folder / 'protocol.json', dict(
        sources=sources,
        embedding=dict(path=str(embedding_path), sha256=sha256(embedding_path)),
        manifest=dict(path=str(manifest_path), sha256=sha256(manifest_path)),
        implementation_sha256=sha256(Path(__file__)),
        bootstrap=args.bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        seed=args.seed,
        samples='Movement centers >=100, matched raw population signal at those same centers; baseline raw indices 0:100',
        grid=reference_grid.tolist(),
        condition_spread_contrast=contrast,
        trial_radius='RMS Euclidean distance of movement coordinates from their own trial movement centroid',
        baseline_displacement='RMS Euclidean distance of movement coordinates from own baseline-coordinate centroid',
        condition_radius='RMS distance from own condition centroid, trials equal within direction, directions equal',
        correlation='Spearman and partial Spearman: marginal ranks residualized on condition x direction intercepts; within-condition adjusts direction only; observed trials equal weight',
        uncertainty='Percentile 95% CI from complete-trial bootstrap within condition x direction, refitting ranks and residuals each draw',
        inference='Exploratory association conditional on the fixed trained seed and recording; overlapping windows not independent samples. Pointwise intervals, no multiple-comparison adjustment. No model retraining or high-dimensional comparison. Not a causal test.',
        software=dict(numpy=np.__version__, scipy=scipy.__version__),
    ))
    lines = [
        '# Activity Amplitude vs. Shared 2D LMDS Representation Spread',
        '',
        f'Seed {args.seed}; {len(rows)} complete trials. Uses existing shared 2D coordinates and matched raw signals only.',
        '',
        '## Overall Within-Condition Spread',
        '',
        '|Condition|RMS Radius (95% CI)|Within-Trial Variance|Between-Trial Centroid Variance|',
        '|---|---:|---:|---:|',
    ]
    for row in spread_rows:
        lines.append(
            f"|{row['condition']}|{row['rms_radius']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]|"
            f"{row['within_trial_variance']:.4f}|{row['between_trial_centroid_variance']:.4f}|"
        )
    lines.extend(['', f"Active−Passive radius difference: {contrast['active_minus_passive']:.4f} [{lo:.4f}, {hi:.4f}].", '', '## Trial-Level Correlations', '', '|Group|Activity Metric|Geometry Metric|Raw Spearman|Adjusted Spearman (95% CI)|', '|---|---|---|---:|---:|'])
    for row in correlation_rows:
        lines.append(
            f"|{row['group']}|{row['amplitude']}|{row['geometry']}|{row['raw_spearman']:.3f}|"
            f"{row['adjusted_spearman']:.3f} [{row['adjusted_ci_low']:.3f}, {row['adjusted_ci_high']:.3f}]|"
        )
    primary = next(
        row for row in correlation_rows
        if row['group'] == 'active' and row['amplitude'] == 'movement_mean' and row['geometry'] == 'trial_radius'
    )
    spread_ratio = f"{spread_rows[0]['rms_radius'] / spread_rows[1]['rms_radius']:.3f}" if spread_rows[1]['rms_radius'] > 0 else 'NA'
    lines.extend([
        '',
        '## Key Observations',
        '',
        f"Active movement-period overall RMS radius is {spread_ratio}x that of Passive.",
        f"Within Active, the direction-adjusted correlation between mean activity and single-trial spread is {primary['adjusted_spearman']:.3f}, "
        f"95% CI [{primary['adjusted_ci_low']:.3f}, {primary['adjusted_ci_high']:.3f}].",
        'Agreement in sign between condition means and spread does not by itself imply that higher mean activity explains the wider spread; both between-trial centroid dispersion and within-trial unfolding must be inspected.',
        '',
        '`trial_radius` measures single-trial unfolding during movement; `baseline_displacement` measures displacement relative to each trial\'s pre-movement position.',
        'Mean activity uses the same raw time centers as movement-period coordinates; baseline correction subtracts each trial\'s raw mean over the first 100 time points.',
        'Overall spread is centered on each condition\'s own centroid so condition mean shifts are not conflated with spread width, weighted equally across directions.',
        'Correlation analyses weight trials equally; pooled analyses control for condition × direction, and within-condition analyses control for direction.',
        '95% CIs come from complete-trial resampling within condition × direction strata, keeping all time points and channels intact per trial.',
        'These analyses test association rather than causality: positive correlation does not prove higher amplitude causes wider spread, and weak correlation does not rule out nonlinear or model-gain effects.',
        '',
    ])
    (folder / 'analysis.md').write_text('\n'.join(lines))
    print(json.dumps(dict(
        output=str(folder),
        condition_spread=spread_rows,
        spread_contrast=contrast,
        correlations=correlation_rows,
    ), indent=2))


def _add_analysis_options(parser, *, analysis):
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--condition', choices=('active', 'passive'), required=True)
    parser.add_argument('--branch', choices=BRANCHES, default='individual_trials')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=123)
    parser.set_defaults(analysis=analysis)
    return parser


def resolve_paths(args):
    folder = run_dir(args.output_root, 'geotrinity', args.branch, args.condition, args.seed)
    if args.checkpoint is None:
        args.checkpoint = folder / 'geotrinity.pt'
    if args.output is None:
        args.output = analysis_folder(args.output_root, args.analysis, args.branch, args.condition, args.seed)


def fit_ae(windows, trainer, epochs, seed):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    x = torch.as_tensor(windows, dtype=torch.float32).flatten(1)
    mu, sd = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    normalized = (x - mu) / sd
    size, dim = x.shape[1], trainer.config.emb_dim
    target = sum(p.numel() for p in trainer.transformer_model.parameters() if p.requires_grad)
    # Encoder D->H->Z, decoder Z->H->D: parameter count 2H(D+Z+1)+D+Z.
    hidden = max(1, round((target - size - dim) / (2 * (size + dim + 1))))
    model = nn.Sequential(
        nn.Linear(size, hidden),
        nn.GELU(),
        nn.Linear(hidden, dim),
        nn.Linear(dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, size),
    ).to(trainer.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=trainer.config.transformer_lr)
    loader = DataLoader(
        TensorDataset(normalized),
        batch_size=trainer.config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(trainer.device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite AE loss')
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        result = torch.cat([
            model(batch.to(trainer.device)).cpu()
            for (batch,) in DataLoader(TensorDataset(normalized), batch_size=trainer.config.resolved_eval_batch_size)
        ]) * sd + mu
    return result.reshape(windows.shape).numpy(), dict(
        state_dict=model.cpu().state_dict(),
        mean=mu,
        scale=sd,
        hidden=hidden,
        latent_dim=dim,
        epochs=epochs,
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        trinity_parameters=target,
    )


def run_reconstruction(args, parser):
    from sklearn.decomposition import PCA
    import torch
    from geotrinity.report.evaluation import evaluate_reconstruction_arrays
    from geotrinity.utils.timeseries import stitch_windows

    resolve_paths(args)
    if args.ae_epochs < 1:
        parser.error('AE epochs must be positive')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    trainer, real, labels, provenance = load_trinity_run(
        args.checkpoint, args.condition, args.branch, args.data_root, args.device
    )
    meta = trainer.train_window_metadata
    ids, gather = as_numpy(meta['trial_indices']), as_numpy(meta['gather_indices'])
    windows = as_numpy(trainer.train_windows_data)
    trinity_result = trainer.reconstruct(output='series', return_windows=True)
    decoded = as_numpy(trinity_result['windows'])
    args.output.mkdir(parents=True)
    rows = []

    def record(name, reconstructed_windows, *, reconstructed_series=None):
        result = (
            stitch_windows(torch.as_tensor(reconstructed_windows), gather, real.shape[1], trial_indices=ids)
            if reconstructed_series is None
            else dict(
                series=reconstructed_series,
                coverage=trinity_result['coverage'],
                trial_ids=trinity_result['trial_ids'],
            )
        )
        restored, coverage, trial_ids = (as_numpy(result[key]) for key in ('series', 'coverage', 'trial_ids'))
        if not np.array_equal(trial_ids, np.arange(len(real))):
            raise ValueError('Trial mapping changed')
        np.savez_compressed(
            args.output / f'{name}.npz',
            real=real,
            reconstructed=restored,
            coverage=coverage,
            direction=labels,
            trial_index=trial_ids,
        )
        for row in evaluate_reconstruction_arrays(real, restored):
            rows.append(dict(method=name, direction=int(labels[row['trial_index']]), scope='training_reconstruction', **row))
        window_error = np.mean((windows - reconstructed_windows) ** 2, axis=(1, 2))
        np.savez_compressed(
            args.output / f'{name}_window_errors.npz',
            mse=window_error,
            trial_index=ids,
            time_index=as_numpy(meta['centers']),
            window_start=as_numpy(meta['starts']),
            window_end=as_numpy(meta['ends']),
        )

    record('geotrinity', decoded, reconstructed_series=trinity_result['series'])
    if 'template' in args.baselines:
        means = np.stack([real[labels == d].mean(0) for d in range(8)])
        record('template', means[labels[ids, None], gather], reconstructed_series=means[labels])
    if 'pca' in args.baselines:
        import joblib

        flat = windows.reshape(len(windows), -1)
        pca = PCA(n_components=min(trainer.config.emb_dim, *flat.shape), random_state=args.seed)
        record('pca', pca.inverse_transform(pca.fit_transform(flat)).reshape(windows.shape))
        joblib.dump(pca, args.output / 'pca.joblib')
    if 'ae' in args.baselines:
        reconstructed, state = fit_ae(windows, trainer, args.ae_epochs, args.seed)
        record('ae', reconstructed)
        torch.save(state, args.output / 'ae.pt')
    write_rows(args.output / 'metrics.csv', rows)
    write_json(args.output / 'manifest.json', dict(
        status='complete',
        checkpoint_sha256=sha256(args.checkpoint),
        data=provenance,
        condition=args.condition,
        branch=args.branch,
        baselines=args.baselines,
        seed=args.seed,
        ae_epochs=args.ae_epochs,
        schema_version=3,
        scope='Training data only; full-trial template and overlap-averaged window models; unstitched window errors reported',
    ))


def prepare_generation_plot_data(folder):
    folder = Path(folder)
    with np.load(folder / 'trials.npz', allow_pickle=False) as bundle:
        data = dict(bundle)
    arrays = {}
    with np.load(folder / 'statistics.npz', allow_pickle=False) as stats:
        for direction in range(8):
            channel = int(np.argmax(data['real'][data['real_direction'] == direction].mean(0).var(0)))
            arrays[f'd{direction}_channel'] = np.asarray(channel)
            for name in ('real', 'generated', 'template_noise'):
                key = 'real_direction' if name == 'real' else 'direction'
                values = data[name][data[key] == direction, :, channel]
                arrays[f'{name}_d{direction}_mean'] = values.mean(0)
                arrays[f'{name}_d{direction}_std'] = values.std(0)
                arrays[f'{name}_d{direction}_acf'] = stats[f'{name}_d{direction}_autocorrelation'].mean(1)
            arrays[f'd{direction}_correlation_difference'] = (
                stats[f'generated_d{direction}_channel_correlation'] - stats[f'real_d{direction}_channel_correlation']
            )
    _save_prepared(folder / 'plot_data.npz', arrays, {}, [folder / 'trials.npz', folder / 'statistics.npz'])


def run_generation(args, parser):
    from sklearn.neighbors import NearestNeighbors
    from geotrinity.report.evaluation import temporal_activity_statistics

    resolve_paths(args)
    if args.branch != 'individual_trials':
        parser.error('New-trial interpolation requires at least two original trials per direction')
    if args.trials_per_direction < 2:
        parser.error('At least two generated trials per direction required for variability statistics')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    model, real, labels, provenance = load_trinity_run(
        args.checkpoint, args.condition, args.branch, args.data_root, args.device
    )
    # Encode all training windows independently once, then group IDs externally.
    latent = model.encode(model.train_windows_data)
    synthetic, noise_trials, source_ids, weight_rows, generated_labels = [], [], [], [], []
    rng = np.random.default_rng(args.seed)
    for direction in range(8):
        pool = np.flatnonzero(labels == direction)
        sampled = model.interpolate_trials(
            trial_ids=pool,
            n_samples=args.trials_per_direction,
            seed=args.seed + direction,
            latent=latent,
        )
        trials = as_numpy(sampled['series'])
        n = len(trials)
        synthetic.append(trials)
        source_ids.append(as_numpy(sampled['parent_trials']))
        weight_rows.append(as_numpy(sampled['weights']))
        generated_labels.extend([direction] * n)
        # Spectrum-matched residual surrogate, independent phases per channel.
        mean = real[pool].mean(0)
        residual = real[pool] - mean
        chosen = rng.integers(len(pool), size=n)
        spectrum = np.fft.rfft(residual[chosen], axis=1)
        phase = rng.uniform(-np.pi, np.pi, size=spectrum.shape)
        phase[:, 0] = np.angle(spectrum[:, 0])
        if real.shape[1] % 2 == 0:
            phase[:, -1] = np.angle(spectrum[:, -1])
        noise = np.fft.irfft(np.abs(spectrum) * np.exp(1j * phase), n=real.shape[1], axis=1)
        noise_trials.append((mean + noise).astype(np.float32))
    generated, baseline = np.concatenate(synthetic), np.concatenate(noise_trials)
    generated_labels = np.asarray(generated_labels)
    args.output.mkdir(parents=True)
    np.savez_compressed(
        args.output / 'trials.npz',
        real=real,
        real_direction=labels,
        generated=generated,
        template_noise=baseline,
        direction=generated_labels,
        parent_trials=np.concatenate(source_ids),
        weights=np.concatenate(weight_rows),
    )
    statistics = {}
    rows = []
    for direction in range(8):
        reference = real[labels == direction]
        neighbours = NearestNeighbors(n_neighbors=1).fit(reference.reshape(len(reference), -1))
        within = reference.reshape(len(reference), -1)
        distance_scale = float(np.std(within, axis=0).mean())
        for name, values in (
            ('real', reference),
            ('generated', generated[generated_labels == direction]),
            ('template_noise', baseline[generated_labels == direction]),
        ):
            summary = temporal_activity_statistics(values)
            for metric, value in summary.items():
                statistics[f'{name}_d{direction}_{metric}'] = value
            nearest = neighbours.kneighbors(values.reshape(len(values), -1))[0][:, 0] / np.sqrt(np.prod(real.shape[1:]))
            rows.append(dict(
                method=name,
                direction=direction,
                trials=len(values),
                between_trial_variance=float(summary['between_trial_variance'].mean()),
                nearest_real_rmse=float(nearest.mean()) if name != 'real' else None,
                nearest_real_scaled=float(nearest.mean() / distance_scale) if name != 'real' and distance_scale > 0 else None,
            ))
    np.savez_compressed(args.output / 'statistics.npz', **statistics)
    write_rows(args.output / 'metrics.csv', rows)
    prepare_generation_plot_data(args.output)
    write_json(args.output / 'manifest.json', dict(
        status='complete',
        checkpoint_sha256=sha256(args.checkpoint),
        data=provenance,
        condition=args.condition,
        branch=args.branch,
        seed=args.seed,
        trials_per_direction=args.trials_per_direction,
        schema_version=3,
        generation='Two distinct same-direction parents; variance-preserving latent interpolation around direction mean (mode=vp, weight Uniform(0.1,0.9)); decode and overlap-average',
        baseline='Direction mean plus residual Fourier magnitude with randomized channel-wise phases; DC and Nyquist phases fixed',
        scope='Exploratory interpolation of training trajectories; no held-out generation claim; direction grouping is external to model',
    ))


AVERAGED_METHODS = ('cebra', 'tphate', 'marble', 'bcne', 'geotrinity')
AVERAGED_DISPLAY = {
    'cebra': 'CEBRA (behavior)',
    'tphate': 'T-PHATE',
    'marble': 'MARBLE',
    'bcne': 'BCNE',
    'geotrinity': 'GeoTrinity (LMDS)',
}
RADIAL_FIELDS = ('hand_radius_pearson', 'radial_profile_nrmse')
CONTINUITY_K = (3, 5, 10)
SHIFT_STEPS = tuple(range(-14, 15))
SHIFT_CONTROL_STEPS = (-6, -5, -4, 4, 5, 6)


def aligned_grid(coordinates, directions, times):
    """Select exact direction/time keys; never interpolate or infer row order."""
    x = np.asarray(coordinates, dtype=np.float64)
    directions, times = np.asarray(directions), np.asarray(times)
    if (x.ndim != 2 or not np.isfinite(x).all() or directions.shape != (len(x),)
            or times.shape != (len(x),) or not np.isin(directions, np.arange(8)).all()
            or not np.array_equal(times, times.astype(int))):
        raise ValueError('Invalid mean coordinates or metadata')
    keys = list(zip(directions.tolist(), times.tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate direction/time mean')
    lookup = dict(zip(keys, range(len(x))))
    missing = [(d, int(t)) for d in range(8) for t in GRID if (d, int(t)) not in lookup]
    if missing:
        raise ValueError(f'Missing common time support: {missing[:8]}')
    return np.stack([x[[lookup[d, int(t)] for t in GRID]] for d in range(8)])


def nearest_indices(x, k):
    """Explicit self exclusion and deterministic input-index tie breaking."""
    distances = squareform(pdist(x))
    np.fill_diagonal(distances, np.inf)
    if not 1 <= k < len(x) - 1:
        raise ValueError('k must leave at least one non-neighbor')
    order = np.argsort(distances, axis=1, kind='stable')
    rows = np.arange(len(x))
    ties = np.isclose(distances[rows, order[:, k - 1]], distances[rows, order[:, k]], rtol=1e-12, atol=1e-14)
    return order[:, :k], int(ties.sum())


def temporal_correspondence(cube, k):
    """Within-direction temporal locality, with a grid-specific optimum."""
    if not 1 <= k < len(GRID) - 1:
        raise ValueError('Within-direction k must be between 1 and 27')
    gaps = np.abs(GRID[:, None] - GRID[None, :]).astype(float)
    np.fill_diagonal(gaps, np.inf)
    ideal = float(np.sort(gaps, axis=1)[:, :k].mean())
    records = []
    recalls = []
    for direction in range(8):
        neighbors, _ = nearest_indices(cube[direction], k)
        recalls.append(np.mean([i + 1 in neighbors[i] for i in range(len(GRID) - 1)]))
        for i, near in enumerate(neighbors):
            for rank, j in enumerate(near):
                records.append(dict(
                    direction=direction,
                    time_index=int(GRID[i]),
                    neighbor_rank=rank + 1,
                    neighbor_time_index=int(GRID[j]),
                    absolute_time_gap_ms=int(abs(GRID[i] - GRID[j])),
                ))
    values = np.array([r['absolute_time_gap_ms'] for r in records])
    return dict(
        within_direction_time_gap_mean_ms=float(values.mean()),
        within_direction_time_gap_median_ms=float(np.median(values)),
        within_direction_time_gap_p90_ms=float(np.quantile(values, 0.9)),
        ideal_time_gap_mean_ms=ideal,
        time_gap_ratio=float(values.mean() / ideal),
        within_direction_successor_recall=float(np.mean(recalls)),
        within_direction_k=k,
    ), records


def radial_profiles(cube):
    """Distance to one common pre-onset center."""
    cube = np.asarray(cube, dtype=float)
    if cube.ndim != 3 or cube.shape[:2] != (8, len(GRID)) or not np.isfinite(cube).all():
        raise ValueError('Expected finite eight-direction common-grid trajectories')
    pre = GRID < 100
    center = cube[:, pre].mean(axis=(0, 1))
    radius = np.linalg.norm(cube - center, axis=2)
    scale = float(np.sqrt(np.mean(radius ** 2)))
    if scale <= 0:
        raise ValueError('All radial coordinates collapse to one point')
    return radius, scale, center


def radial_comparison(cubes, behavior):
    summaries, directions, curves = [], [], []
    pre = GRID < 100
    for condition in CONDITIONS:
        target, _, _ = radial_profiles(behavior[condition])
        candidates = {m: x for (c, m), x in cubes.items() if c == condition}
        candidates['hand_position'] = behavior[condition]
        for method, cube in candidates.items():
            radius, scale, _ = radial_profiles(cube)
            per_direction = []
            for d in range(8):
                r, hand = radius[d], target[d]
                r_span, hand_span = np.ptp(r), np.ptp(hand)
                progress = (r - r[pre].mean()) / r_span if r_span > 1e-12 * scale else None
                hand_progress = (
                    (hand - hand[pre].mean()) / hand_span
                    if hand_span > 1e-12 * max(float(np.max(hand)), 1e-12)
                    else None
                )
                varying = progress is not None and hand_progress is not None
                pearson = float(np.corrcoef(r, hand)[0, 1]) if varying else None
                row = dict(
                    condition=condition,
                    method=method,
                    direction=d,
                    angle_degrees=45 * d,
                    hand_radius_pearson=pearson,
                    radial_profile_nrmse=float(np.sqrt(np.mean((progress - hand_progress) ** 2))) if varying else None,
                )
                per_direction.append(row)
                for i, t in enumerate(GRID):
                    curves.append(dict(
                        condition=condition,
                        method=method,
                        direction=d,
                        time_index=int(t),
                        time_ms=int(t - 100),
                        radius=float(r[i]),
                        normalized_radius=float(r[i] / scale),
                        normalized_progress=None if progress is None else float(progress[i]),
                        hand_normalized_progress=None if hand_progress is None else float(hand_progress[i]),
                        scale=scale,
                    ))
            directions.extend(per_direction)
            summary = dict(condition=condition, method=method, dimension=cube.shape[-1], directions=8)
            for field in RADIAL_FIELDS:
                values = [r[field] for r in per_direction if r[field] is not None]
                summary[field] = float(np.mean(values)) if values else None
                summary[field + '_valid_directions'] = len(values)
            summaries.append(summary)
    return summaries, directions, curves


def load_averaged_inputs(args):
    cubes, behavior, provenance = {}, {}, []
    for condition in CONDITIONS:
        labels_path = args.data_root / f'label_{condition}_ang.npy'
        positions_path = args.data_root / f'label_{condition}_pos.npy'
        spike_path = args.data_root / f'spike_{condition}.npy'
        labels = np.asarray(np.load(labels_path, allow_pickle=False)).squeeze()
        positions = np.load(positions_path, allow_pickle=False)
        if (labels.ndim != 1 or not np.array_equal(np.unique(labels), np.arange(8))
                or positions.shape != (len(labels) * 600, 2) or not np.isfinite(positions).all()):
            raise ValueError('Invalid original direction/hand-position alignment')
        positions = positions.reshape(len(labels), 600, 2)
        behavior[condition] = np.stack([positions[labels == d].mean(0)[GRID] for d in range(8)])
        hashes = dict(
            labels_sha256=sha256(labels_path),
            positions_sha256=sha256(positions_path),
            spikes_sha256=sha256(spike_path),
        )
        selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
        for method in selected_methods:
            branch = 'individual_trials' if method in ('cebra', 'marble') else 'averaged_trials'
            data, manifest = load_plot_bundle(args.results, method, branch, condition, args.seed)
            for key in ('labels_sha256', 'spikes_sha256'):
                if manifest['data'].get(key) != hashes[key]:
                    raise ValueError(f'Original data hash mismatch: {condition}/{method}/{key}')
            if manifest['time'] != dict(bin_width_ms=1, event_bin=100):
                raise ValueError('Unexpected source physical time convention')
            if branch == 'individual_trials':
                ids = data['trial_index'].astype(int)
                if not np.array_equal(np.unique(ids), np.arange(len(labels))) or not np.array_equal(labels[ids], data['direction']):
                    raise ValueError('Individual rows do not match original trials')
                coordinate = 'embedding'
                cubes[condition, method] = aligned_grid(
                    data[f'_mean_coordinates_{coordinate}'],
                    data[f'_mean_directions_{coordinate}'],
                    data[f'_mean_times_{coordinate}'],
                )
                averaging = 'post_embedding'
            else:
                coordinate = 'latent_lmds' if method == 'geotrinity' else 'embedding'
                cubes[condition, method] = aligned_grid(data[coordinate], data['direction'], data['time_index'])
                averaging = 'input'
            source = args.results / method / branch / condition / f'seed_{args.seed}'
            provenance.append(dict(
                condition=condition,
                method=method,
                branch=branch,
                coordinate=coordinate,
                averaging=averaging,
                saved_rows=len(data['direction']),
                evaluation_rows=8 * len(GRID),
                evaluation_time_points=len(GRID),
                original_trials=len(labels),
                trials_per_direction=[int(np.sum(labels == d)) for d in range(8)],
                embedding_sha256=manifest['embedding_sha256'],
                manifest_sha256=sha256(source / 'manifest.json'),
                source=str(source.resolve()),
                data_sha256=hashes,
                source_model_config=manifest.get('config', manifest.get('parameters')),
                supervised=manifest.get('supervised', False),
                fit_implementation_sha256=manifest.get('implementation_sha256'),
                analyzed_dimension=2,
            ))
        print(f'Loaded {condition}: {len(labels)} trials; all methods aligned to 8 × {len(GRID)} means.', flush=True)
    return cubes, behavior, provenance


def temporal_rank_continuity(cube, k):
    """Rank penalty for missing physical-time neighbors, within each direction."""
    cube = np.asarray(cube, dtype=float)
    if cube.shape != (8, len(GRID), 2) or not np.isfinite(cube).all():
        raise ValueError('Expected finite 8 x 29 x 2 trajectories')
    n = len(GRID)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < n / 2:
        raise ValueError('Continuity k must be an integer below N/2')
    time_distance = np.abs(GRID[:, None] - GRID[None, :]).astype(float)
    np.fill_diagonal(time_distance, np.inf)
    expected = np.argsort(time_distance, axis=1, kind='stable')[:, :k]
    denominator = n * k * (2 * n - 3 * k - 1)
    rows = []
    for d, x in enumerate(cube):
        if np.max(np.ptp(x, axis=0)) == 0:
            rows.append(dict(direction=d, k=k, continuity=None, missing_neighbors=None, rank_penalty=None))
            continue
        distance = squareform(pdist(x))
        np.fill_diagonal(distance, np.inf)
        order = np.argsort(distance, axis=1, kind='stable')
        ranks = np.empty((n, n), dtype=int)
        ranks[np.arange(n)[:, None], order] = np.arange(1, n + 1)
        required = ranks[np.arange(n)[:, None], expected]
        penalty = int(np.maximum(required - k, 0).sum())
        rows.append(dict(
            direction=d,
            k=k,
            continuity=float(1 - 2 * penalty / denominator),
            missing_neighbors=int(np.sum(required > k)),
            rank_penalty=penalty,
        ))
    valid = [r['continuity'] for r in rows if r['continuity'] is not None]
    return dict(k=k, continuity=float(np.mean(valid)) if valid else None, valid_directions=len(valid)), rows


def radial_shift_control(cube, hand):
    """Circularly delay the hand reference; use fixed +/-80,100,120 ms controls."""
    radius, scale, _ = radial_profiles(cube)
    target, target_scale, _ = radial_profiles(hand)
    curves = []
    directions = []
    for d, (r, h) in enumerate(zip(radius, target)):
        valid = np.ptp(r) > 1e-12 * scale and np.ptp(h) > 1e-12 * target_scale
        values = {s: float(np.corrcoef(r, np.roll(h, s))[0, 1]) if valid else None for s in SHIFT_STEPS}
        for s, value in values.items():
            curves.append(dict(direction=d, shift_steps=s, shift_ms=s * 20, pearson=value, is_control=s in SHIFT_CONTROL_STEPS))
        control = float(np.mean([values[s] for s in SHIFT_CONTROL_STEPS])) if valid else None
        peak = min(SHIFT_STEPS, key=lambda s: (-values[s], abs(s), s)) * 20 if valid else None
        directions.append(dict(
            direction=d,
            zero_lag_pearson=values[0],
            control_pearson=control,
            delta_pearson=values[0] - control if valid else None,
            peak_shift_ms=peak,
        ))
    summary = []
    for s in SHIFT_STEPS:
        values = [r['pearson'] for r in curves if r['shift_steps'] == s and r['pearson'] is not None]
        summary.append(dict(
            shift_steps=s,
            shift_ms=s * 20,
            pearson=float(np.mean(values)) if values else None,
            valid_directions=len(values),
            is_control=s in SHIFT_CONTROL_STEPS,
        ))
    zero = next(r['pearson'] for r in summary if r['shift_steps'] == 0)
    control_values = [r['control_pearson'] for r in directions if r['control_pearson'] is not None]
    control = float(np.mean(control_values)) if control_values else None
    valid_curve = [r for r in summary if r['pearson'] is not None]
    peak = min(valid_curve, key=lambda r: (-r['pearson'], abs(r['shift_ms']), r['shift_ms']))['shift_ms'] if valid_curve else None
    return dict(
        radial_shift_delta_pearson=zero - control if zero is not None else None,
        radial_shift_control_pearson=control,
        radial_shift_peak_ms=peak,
        radial_shift_valid_directions=len(control_values),
    ), directions, curves, summary


def compare_algorithms(radial_summary, cubes, k):
    rows, neighbors = [], []
    for (condition, method), cube in cubes.items():
        temporal, records = temporal_correspondence(cube, k)
        radial = next(r for r in radial_summary if r['condition'] == condition and r['method'] == method)
        rows.append(dict(radial, evaluation_rows=8 * len(GRID), **temporal))
        neighbors.extend(dict(condition=condition, method=method, **r) for r in records)
    return rows, neighbors


def compare_additional_metrics(rows, cubes, behavior):
    rank_summary, rank_directions, shift_summary, shift_directions, shift_curves = [], [], [], [], []
    for row in rows:
        c, m = row['condition'], row['method']
        for k in CONTINUITY_K:
            result, directions = temporal_rank_continuity(cubes[c, m], k)
            row[f'temporal_rank_continuity_k{k}'] = result['continuity']
            rank_summary.append(dict(condition=c, method=m, **result))
            rank_directions.extend(dict(condition=c, method=m, **r) for r in directions)
        result, directions, curves, summary = radial_shift_control(cubes[c, m], behavior[c])
        row.update(result)
        shift_directions.extend(dict(condition=c, method=m, **r) for r in directions)
        shift_curves.extend(dict(condition=c, method=m, **r) for r in curves)
        shift_summary.extend(dict(condition=c, method=m, **r) for r in summary)
    return rank_summary, rank_directions, shift_summary, shift_directions, shift_curves


def write_algorithm_report(output, rows, *, seed=123):
    f = lambda x: 'NA' if x is None else f'{x:.4f}'
    lines = [
        '# Averaged Trials: Radial Movement Progression and Local Temporal Continuity',
        '',
        f'Existing 2D outputs across five methods for Active/Passive, seed {seed}; compares radial movement progression and local temporal continuity only, including radial time-shift controls and temporal rank continuity. No retraining, decoding, or high-dimensional comparison.',
        '',
        '| Condition | Method | Hand Radius r↑ | Radial NRMSE↓ | Within-Dir Time Gap Ratio↓ | Within-Dir Successor Recall↑ |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(
            f'| {r["condition"].capitalize()} | {AVERAGED_DISPLAY[r["method"]]} | '
            + ' | '.join(f(r[k]) for k in (*RADIAL_FIELDS, 'time_gap_ratio', 'within_direction_successor_recall'))
            + ' |'
        )
    lines += [
        '',
        '## Metric Definitions',
        '',
        '- **Hand Radius Pearson r**: Uses a shared reference center over 8 directions × 5 pre-movement timestamps; correlates each direction\'s 2D radius curve synchronously with true hand radius and averages equally across directions without lag optimization.',
        '- **Radial Progression NRMSE**: Subtracts each direction\'s pre-movement mean radius and divides by its positive full-range radius span, then computes RMSE against the identically defined true hand progression (inward motion is not flipped outward).',
        '- **Within-Direction Time Gap Ratio**: For each point, finds k=10 2D neighbors within the 29 points of the same direction; ratio of actual mean absolute time gap to the ideal mean gap of the k closest physical timestamps (optimal = 1). Mean, median, and P90 are also saved.',
        '- **Within-Direction Successor Recall**: Whether the +20 ms successor belongs to the k within-direction 2D neighbors, averaged across directions without cross-direction search.',
        '',
        '## Output and Reproduction',
        '',
        '- [Summary metrics table](algorithm_visualization_metrics.csv) · [Per-direction radial data](radial_per_direction.csv) · [Per-time radial curves](radial_per_time.csv)',
        '- [Pairwise temporal neighbor data](algorithm_time_neighbors.csv) · [Protocol](protocol.json)',
        '- Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py averaged-metrics`.',
        '',
    ]
    report = '\n'.join(lines)
    for name in ('analysis.md', 'algorithm_visualization_comparison.md', 'radial_analysis.md'):
        (output / name).write_text(report)


def run_averaged_single(args):
    output = args.output
    if output is None:
        raise ValueError('A calculation output directory is required')
    output.mkdir(parents=True, exist_ok=True)
    cubes, behavior, provenance = load_averaged_inputs(args)
    radial_summary, radial_directions, radial_time = radial_comparison(cubes, behavior)
    algorithm_rows, neighbor_rows = compare_algorithms(radial_summary, cubes, args.k)
    rank_summary, rank_directions, shift_summary, shift_directions, shift_curves = compare_additional_metrics(
        algorithm_rows, cubes, behavior
    )
    for r in algorithm_rows:
        r['seed'] = args.seed
    protocol = dict(
        schema_version=4,
        metric_scope='radial_progress_and_local_time',
        seed=args.seed,
        status='complete',
        analysis='existing_main_panel_b',
        two_dimensional_only=True,
        high_dimensional_comparison=False,
        decoding=False,
        implementation_sha256=sha256(Path(__file__)),
        common_time_index=GRID.tolist(),
        helper_sha256={'monkey_analysis/run_plot_calc.py': sha256(Path(__file__))},
        package_versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn')},
        time=dict(bin_width_ms=1, event_bin=100),
        k=args.k,
        successor_interval_ms=20,
        within_direction_time='same k, absolute time-gap distribution; actual mean / theoretical minimum on the common grid',
        temporal_rank_continuity=dict(
            primary_k=5,
            sensitivity_k=[3, 10],
            reference='within-direction physical time',
            penalty='missing time neighbors ranked in 2D',
            ties='stable original time index',
            collapsed_direction='missing',
        ),
        radial_shift=dict(
            shift_steps=list(SHIFT_STEPS),
            control_shift_ms=[s * 20 for s in SHIFT_CONTROL_STEPS],
            delta='r(0) minus mean of six fixed control shifts; equal-direction mean',
            positive_shift='np.roll(hand,+s): delays reference hand by s*20 ms',
            peak='peak of equal-direction mean curve; ties prefer smaller absolute shift then negative',
            inference='descriptive only; circular wraparound retained',
        ),
        radial=dict(
            origin='one shared mean of eight directions and five pre-onset time points',
            radius_scale='RMS over all 232 radii about the pre-onset origin',
            progress='per direction: (radius - pre-onset mean radius) / positive full-time range',
            alignment='same direction, same physical time; no lag optimization',
            aggregate='equal-direction mean; no inferential intervals',
            reference='measured mean hand position; same definitions',
        ),
        uncertainty='single seed; descriptive; no independent time-point inference',
        sources=provenance,
    )
    write_csv(output / 'radial_summary.csv', radial_summary)
    write_csv(output / 'radial_per_direction.csv', radial_directions)
    write_csv(output / 'radial_per_time.csv', radial_time)
    write_csv(output / 'algorithm_visualization_metrics.csv', algorithm_rows)
    write_csv(output / 'algorithm_time_neighbors.csv', neighbor_rows)
    write_csv(output / 'temporal_rank_summary.csv', rank_summary)
    write_csv(output / 'temporal_rank_per_direction.csv', rank_directions)
    write_csv(output / 'radial_shift_summary.csv', shift_summary)
    write_csv(output / 'radial_shift_metrics_per_direction.csv', shift_directions)
    write_csv(output / 'radial_shift_per_direction.csv', shift_curves)
    write_json(
        output / 'algorithm_representation_audit.json',
        dict(two_dimensional_only=True, high_dimensional_comparison=False, metric_scope='radial_progress_and_local_time', sources=provenance),
    )
    arrays = {f'{c}__{m}': x for (c, m), x in cubes.items()}
    arrays.update({f'{c}__hand_position': x for c, x in behavior.items()})
    np.savez_compressed(output / 'aligned_data.npz', time_index=GRID, **arrays)
    write_algorithm_report(output, algorithm_rows, seed=args.seed)
    protocol['rendered'] = False
    protocol['output_sha256'] = {p.name: sha256(p) for p in output.iterdir() if p.is_file() and p.suffix in ('.csv', '.npz')}
    write_json(output / 'protocol.json', protocol)
    print(f'Analysis complete: {output}', flush=True)
    return output


def aggregate_seed_rows(rows, keys, fields, seeds=(123, 456, 789)):
    """Equal-seed means and sample SD; incomplete metrics remain missing."""
    return aggregate_seed_fields(rows, keys, fields, seeds=seeds)


def seed_neighbor_cdf(rows, seeds=(123, 456, 789)):
    """Normalize each seed's empirical CDF before averaging on common gap bins."""
    groups = {}
    for row in rows:
        groups.setdefault((row['condition'], row['method'], int(row['seed'])), []).append(float(row['absolute_time_gap_ms']))
    samples = []
    for (condition, method, seed), values in groups.items():
        if not values or not np.isfinite(values).all():
            raise ValueError('Invalid neighbor gaps')
        for gap in np.arange(0, 561, 20):
            samples.append(dict(
                condition=condition,
                method=method,
                seed=seed,
                absolute_time_gap_ms=int(gap),
                cdf=float(np.mean(np.asarray(values) <= gap)),
            ))
    return aggregate_seed_rows(samples, ('condition', 'method', 'absolute_time_gap_ms'), ('cdf',), seeds)


def run_joint(args):
    output = args.output
    if output is None:
        raise ValueError('A calculation output directory is required')
    output.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or [123, 456, 789]
    collected = {}
    sources = []
    protocols = []
    aligned = dict(time_index=GRID)
    names = (
        'radial_summary', 'radial_per_direction', 'radial_per_time', 'algorithm_visualization_metrics',
        'algorithm_time_neighbors', 'temporal_rank_summary', 'temporal_rank_per_direction',
        'radial_shift_summary', 'radial_shift_metrics_per_direction', 'radial_shift_per_direction',
    )
    for seed in seeds:
        folder = run_averaged_single(SimpleNamespace(**(vars(args) | dict(seed=seed, output=output / 'seeds' / f'seed_{seed}'))))
        protocol = json.loads((folder / 'protocol.json').read_text())
        protocols.append(protocol)
        sources.extend(dict(seed=seed, **row) for row in protocol['sources'])
        for name in names:
            with (folder / f'{name}.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                for field, value in row.items():
                    if value == '':
                        row[field] = None
                    elif field not in ('condition', 'method'):
                        try:
                            row[field] = float(value)
                        except ValueError:
                            pass
                row['seed'] = seed
            collected.setdefault(name, []).extend(rows)
        with np.load(folder / 'aligned_data.npz') as data:
            aligned.update({f'seed_{seed}__{key}': data[key] for key in data.files if key != 'time_index'})
    audit = []
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for condition in CONDITIONS:
        for method in selected_methods:
            group = [r for r in sources if r['condition'] == condition and r['method'] == method]
            if len({json.dumps(r['data_sha256'], sort_keys=True) for r in group}) != 1:
                raise ValueError('Seed raw data fingerprints differ')
            configs = [r['source_model_config'] or {} for r in group]
            common = set.intersection(*map(set, configs))
            ignored = {'seed', 'random_state', 'output_dir', 'device'}
            differences = {
                k: [c[k] for c in configs]
                for k in common - ignored
                if len({json.dumps(c[k], sort_keys=True) for c in configs}) > 1
            }
            implementations = [
                json.loads(value)
                for value in sorted({json.dumps(r['fit_implementation_sha256'], sort_keys=True) for r in group if r['fit_implementation_sha256']})
            ]
            audit.append(dict(
                condition=condition,
                method=method,
                parameter_differences=differences,
                fit_implementation_sha256=implementations,
            ))
    metrics = (
        *RADIAL_FIELDS,
        'within_direction_time_gap_mean_ms',
        'within_direction_time_gap_median_ms',
        'within_direction_time_gap_p90_ms',
        'ideal_time_gap_mean_ms',
        'time_gap_ratio',
        'within_direction_successor_recall',
        'temporal_rank_continuity_k3',
        'temporal_rank_continuity_k5',
        'temporal_rank_continuity_k10',
        'radial_shift_delta_pearson',
        'radial_shift_control_pearson',
        'radial_shift_peak_ms',
    )
    summary = aggregate_seed_rows(collected['algorithm_visualization_metrics'], ('condition', 'method'), metrics, seeds)
    invariants = dict(dimension=2, directions=8, evaluation_rows=8 * len(GRID), within_direction_k=args.k)
    for field, value in invariants.items():
        if any(r[field] != value for r in collected['algorithm_visualization_metrics']):
            raise ValueError(f'Seed evaluation settings differ: {field}')
    for row in summary:
        row.update(invariants)
    curves = aggregate_seed_rows(
        collected['radial_per_time'],
        ('condition', 'method', 'direction', 'time_index', 'time_ms'),
        ('normalized_radius', 'normalized_progress', 'hand_normalized_progress'),
        seeds,
    )
    shifts = aggregate_seed_rows(collected['radial_shift_summary'], ('condition', 'method', 'shift_steps', 'shift_ms'), ('pearson',), seeds)
    ranks = aggregate_seed_rows(collected['temporal_rank_summary'], ('condition', 'method', 'k'), ('continuity',), seeds)
    cdf = seed_neighbor_cdf(collected['algorithm_time_neighbors'], seeds)
    write_csv(output / 'algorithm_visualization_metrics.csv', summary)
    write_csv(output / 'per_seed_metrics.csv', collected['algorithm_visualization_metrics'])
    write_csv(output / 'radial_per_time.csv', curves)
    write_csv(output / 'radial_shift_summary.csv', shifts)
    write_csv(output / 'temporal_rank_summary.csv', ranks)
    write_csv(output / 'neighbor_time_gap_cdf.csv', cdf)
    additional_exports = (
        ('radial_summary', ('condition', 'method'), RADIAL_FIELDS),
        ('radial_per_direction', ('condition', 'method', 'direction', 'angle_degrees'), RADIAL_FIELDS),
        ('temporal_rank_per_direction', ('condition', 'method', 'direction', 'k'), ('continuity', 'missing_neighbors', 'rank_penalty')),
        ('radial_shift_metrics_per_direction', ('condition', 'method', 'direction'), ('zero_lag_pearson', 'control_pearson', 'delta_pearson', 'peak_shift_ms')),
        ('radial_shift_per_direction', ('condition', 'method', 'direction', 'shift_steps', 'shift_ms'), ('pearson',)),
    )
    for name, keys, fields in additional_exports:
        write_csv(output / f'{name}.csv', aggregate_seed_rows(collected[name], keys, fields, seeds))
    write_csv(output / 'algorithm_time_neighbors.csv', collected['algorithm_time_neighbors'])
    write_json(
        output / 'algorithm_representation_audit.json',
        dict(two_dimensional_only=True, seeds=seeds, high_dimensional_comparison=False, sources=sources, config_audit=audit),
    )
    for name, rows in collected.items():
        write_csv(output / f'{name}_all_seeds.csv', rows)
    np.savez_compressed(output / 'aligned_data_by_seed.npz', **aligned)
    fmt = lambda row, field: 'NA' if row[field] is None else f'{row[field]:.4f} ± {row[field + "_sd"]:.4f}'
    lines = [
        '# Averaged Trials: Joint Comparison Across Three Seeds',
        '',
        'Seeds: 123, 456, 789. Metrics are computed per seed and averaged equally across directions first, then averaged equally across the three seeds; ± denotes sample SD across seeds (ddof=1).',
        'Seeds are technical repetitions using the same underlying trials rather than independent animals or recordings; no biological confidence intervals or significance tests are reported here.',
        '',
        'Overview figure is shown in Supplementary Figure S5.',
        '',
        '|Condition|Method|Radius r↑|Successor Recall↑|Shift Δr↑|Radial NRMSE↓|Time Gap Ratio↓|C_time(5)↑|',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    fields = (
        'hand_radius_pearson',
        'within_direction_successor_recall',
        'radial_shift_delta_pearson',
        'radial_profile_nrmse',
        'time_gap_ratio',
        'temporal_rank_continuity_k5',
    )
    for row in summary:
        lines.append('|' + row['condition'] + '|' + AVERAGED_DISPLAY[row['method']] + '|' + '|'.join(fmt(row, f) for f in fields) + '|')
    lines.extend([
        '',
        '## Provenance and Run Consistency',
        '[Protocol and full provenance](protocol.json). Configuration or implementation differences (all original sources retained without retraining baselines):',
    ])
    differences = [r for r in audit if r['parameter_differences'] or len(r['fit_implementation_sha256']) > 1]
    for row in differences:
        lines.append(
            f'- {row["condition"]}/{row["method"]}: parameter differences {json.dumps(row["parameter_differences"], ensure_ascii=False)}; '
            f'distinct implementation hashes: {len(row["fit_implementation_sha256"])}. Dispersion cannot be attributed solely to random seeds.'
        )
    if not differences:
        lines.append('- No differences detected among recorded shared parameters and implementation hashes; unrecorded metadata is not assumed identical.')
    lines.extend([
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py averaged-metrics`; pass `--seed 123` for a single seed.',
        '',
    ])
    for name in ('analysis.md', 'radial_analysis.md', 'algorithm_visualization_comparison.md'):
        (output / name).write_text('\n'.join(lines))
    protocol = dict(
        schema_version=5,
        status='complete',
        seeds=seeds,
        metric_scope='radial_progress_and_local_time',
        aggregation='Equal-seed mean and sample SD (ddof=1) after independent per-seed metrics',
        uncertainty='Technical seed variation, not biological replication or confidence intervals',
        missing='Require all three finite seed values; otherwise mean/SD missing with valid_seeds recorded',
        two_dimensional_only=True,
        high_dimensional_comparison=False,
        decoding=False,
        k=args.k,
        common_time_index=GRID.tolist(),
        implementation_sha256=sha256(Path(__file__)),
        source_protocols=[dict(seed=s, sha256=sha256(output / 'seeds' / f'seed_{s}' / 'protocol.json')) for s in seeds],
        config_audit=audit,
        sources=sources,
        figure_layout=dict(monkey_supp_S5='a: 2 x 6 radial curves; b-e: four columns, Active above Passive, algorithm colors'),
        output_sha256={p.name: sha256(p) for p in output.iterdir() if p.is_file() and p.suffix in ('.csv', '.npz')},
    )
    write_json(output / 'protocol.json', protocol)
    print(f'Joint averaged-trial analysis complete: {output}', flush=True)


def main_averaged_metrics(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override the numerical output directory.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--seed', type=int, choices=(123, 456, 789))
    group.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=('all', *AVERAGED_METHODS),
        default=['geotrinity'],
        help='Methods to evaluate (default: geotrinity; use "all" for full baseline comparison).',
    )
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, AVERAGED_METHODS)
    if not 1 <= args.k < len(GRID) - 1:
        parser.error('--k must be between 1 and 27')
    if args.seeds is not None and (len(args.seeds) != 3 or set(args.seeds) != {123, 456, 789}):
        parser.error('Joint analysis requires seeds 123, 456, 789 exactly once')
    args.seeds = sorted(args.seeds) if args.seeds is not None else None
    destination = args.results / 'figures/calc/averaged_metrics'
    args.output = args.output or (destination if args.seed is None else destination / f'seed_{args.seed}')
    if args.seed is not None:
        return run_averaged_single(args)
    return run_joint(args)


def compute_dispersion(data, condition):
    xy = data['latent_lmds']
    trajectories = mean_trajectories(xy, data['direction'], data['time_index'])
    scale = np.sqrt(np.mean((xy - xy.mean(0)) ** 2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Trial dispersion requires a nondegenerate LMDS layout')
    records = []
    for direction, (times, points) in trajectories.items():
        deviations = []
        for trial in np.unique(data['trial_index'][data['direction'] == direction]):
            mask = data['trial_index'] == trial
            order = np.argsort(data['time_index'][mask])
            if not np.array_equal(data['time_index'][mask][order], times):
                raise ValueError('Incomplete trial support in dispersion panel')
            deviations.append(np.sqrt(np.mean((xy[mask][order] - points) ** 2)) / scale)
        records.append(dict(condition=condition, direction=int(direction), trials=len(deviations), value=float(np.mean(deviations))))
    return records


def prepare_plot_bundle(root, method, branch, condition, seed, *, dimensions=2):
    bundle, manifest = load_bundle(root, method, branch, condition, seed, dimensions=dimensions)
    for name, values in list(bundle.items()):
        if values.ndim != 2 or values.shape[1] not in (2, 3) or len(values) != len(bundle['direction']):
            continue
        # Main-figure post-embedding averages were evaluated in float64.
        means = mean_trajectories(values.astype(np.float64), bundle['direction'], bundle['time_index'])
        bundle[f'_mean_coordinates_{name}'] = np.concatenate([value[1] for value in means.values()])
        bundle[f'_mean_times_{name}'] = np.concatenate([value[0] for value in means.values()])
        bundle[f'_mean_directions_{name}'] = np.concatenate([
            np.full(len(value[0]), direction) for direction, value in means.items()
        ])
    folder = _representation_folder(root, method, branch, condition, seed, dimensions)
    output = calc_root(root) / 'representations' / folder.relative_to(root) / 'embedding.npz'
    _save_prepared(output, bundle, dict(representation=manifest), [folder / 'embedding.npz', folder / 'manifest.json'])
    if method == 'geotrinity' and branch == 'individual_trials' and dimensions == 2 and 'latent_lmds' in bundle:
        rows = compute_dispersion(bundle, condition)
        target = analysis_folder(root, 'dispersion', branch, condition, seed) / 'per_direction.csv'
        write_rows(target, rows)
    return output


def prepare_overview(root, data_root, condition):
    data_root = Path(data_root)
    trials, directions, provenance = load_condition(data_root, condition)
    position_file = data_root / f'label_{condition}_pos.npy'
    positions = np.load(position_file, allow_pickle=False)
    if positions.shape != (len(directions) * 600, 2) or not np.isfinite(positions).all():
        raise ValueError('Positions must be finite (trials*600, 2) arrays.')
    activity = neural_activity_summary(trials, directions)
    average = np.stack([trials[directions == d].mean(0) for d in range(8)])
    arrays = dict(
        positions=positions,
        directions=directions,
        direction_counts=np.bincount(directions, minlength=8),
        direction_activity=average.mean(2),
        **{'activity_' + k: v for k, v in activity.items()},
    )
    _save_prepared(
        calc_root(root) / 'overview' / f'{condition}.npz',
        arrays,
        dict(condition=condition, data_root=str(data_root.resolve()), provenance=provenance, trials=len(trials), neurons=trials.shape[-1]),
        [position_file, data_root / f'spike_{condition}.npy', data_root / f'label_{condition}_ang.npy'],
    )


def figure_readiness(args):
    """Audit every main/supplementary input without rendering or filling gaps."""
    root = args.output_root
    checks = {}

    def required(path, keys=()):
        path = Path(path)
        identity = (path, tuple(keys))
        if identity not in checks:
            try:
                if path.suffix == '.npz' and (path.name in ('embedding.npz', 'plot_data.npz') or path.parent.name == 'overview'):
                    arrays, _ = _load_prepared(path)
                    absent = [key for key in keys if key not in arrays]
                    if absent:
                        raise ValueError('Missing coordinates: ' + ', '.join(absent))
                elif not path.is_file():
                    raise FileNotFoundError(path)
            except (OSError, ValueError, KeyError) as error:
                checks[identity] = [f'{path}: {error}']
            else:
                checks[identity] = []
        return checks[identity]

    def panel(method, branch, condition, seed, dimensions=2, coordinates=None):
        folder = _representation_folder(root, method, branch, condition, seed, dimensions)
        path = calc_root(root) / 'representations' / folder.relative_to(root) / 'embedding.npz'
        return required(path, coordinates or (['latent_lmds'] if method == 'geotrinity' else ['embedding']))

    def comparisons(seed, dimensions=2):
        missing = []
        for condition in ('active', 'passive'):
            for representation in ('averaged_trials', 'individual_trials'):
                methods = ['cebra', 'marble', 'bcne', 'geotrinity']
                if representation == 'averaged_trials':
                    methods.append('tphate')
                for method in methods:
                    branch = 'individual_trials' if method in ('cebra', 'marble') else representation
                    coordinates = None
                    if method == 'geotrinity' and dimensions == 3:
                        coordinates = ['latent_lmds_3d']
                    missing.extend(panel(method, branch, condition, seed, dimensions, coordinates))
        return missing

    def result(missing):
        return dict(ready=not missing, missing=sorted(set(missing)))

    overview = sum((required(calc_root(root) / 'overview' / f'{condition}.npz') for condition in ('active', 'passive')), [])
    figures = {'overview': result(overview)}
    trial_inputs = sum((
        required(path)
        for condition in ('active', 'passive')
        for path in trial_sample_sources(calc_root(root), condition)
    ), [])
    seed_panels = []
    for seed in args.seeds:
        comp = comparisons(seed)
        figures[f'time/seed_{seed}'] = result(comp)
        decoding = sum((
            required(calc_root(root) / f'{NATIVE_EVAL_PANEL_PREFIX}_{name}')
            for name in ('scores.csv', 'protocol.json', 'trajectories.csv')
        ), [])
        native = sum((
            required(calc_root(root) / name)
            for name in ('latent_joint_summary.csv', 'latent_protocol.json', 'joint_summary.csv', 'protocol.json')
        ), [])
        figures[f'main/seed_{seed}'] = result(comp + overview + trial_inputs + decoding + native)
        for branch in BRANCHES:
            for condition in ('active', 'passive'):
                seed_panels.extend(panel('geotrinity', branch, condition, seed, coordinates=['latent_lmds']))
        for condition in args.conditions:
            rec = analysis_folder(root, 'reconstruction', 'individual_trials', condition, seed)
            gen = analysis_folder(root, 'generation', 'individual_trials', condition, seed)
            missing = required(gen / 'plot_data.npz')
            missing += sum((
                required(folder / name)
                for folder, names in (
                    (rec, ('manifest.json', 'geotrinity.npz', 'metrics.csv')),
                    (gen, ('manifest.json', 'trials.npz', 'statistics.npz', 'metrics.csv')),
                )
                for name in names
            ), [])
            figures[f'generation/{condition}/seed_{seed}'] = result(missing)
    figures['seeds'] = result(seed_panels if args.seeds else ['No completed experiment seeds discovered.'])
    if not args.seeds:
        figures['main'] = result(['No completed experiment seeds discovered.'])
    figures['3d/seed_123'] = result(comparisons(123, 3) if 123 in args.seeds else ['Seed 123 was not selected.'])
    representative = 123 if 123 in args.seeds or not args.seeds else args.seeds[0]
    figures['S1'] = figures.get(f'time/seed_{representative}', result(['No completed seeds discovered.']))
    figures['S2'] = figures['seeds']
    figures['S3'] = figures['3d/seed_123']
    for figure, paths in supplementary_sources(root, args.seeds).items():
        figures[figure] = result(sum((required(path) for path in paths), []))
    if not args.seeds:
        figures['S4'] = result(['No completed seeds discovered.'])
    return figures


def run_prepare(args, parser):
    """Prepare requested data; only existing exported representations are scanned."""
    args.seeds = _selected_seeds(args, parser, allow_empty='representations' not in args.tasks)
    count = 0
    if 'overview' in args.tasks:
        for condition in args.conditions:
            prepare_overview(args.output_root, args.data_root, condition)
    if 'representations' in args.tasks:
        for method in args.methods:
            for branch in args.branches:
                for condition in args.conditions:
                    for seed in args.seeds:
                        for dimensions in args.dimensions:
                            if dimensions == 3 and (seed != 123 or (method == 'geotrinity' and 2 in args.dimensions)):
                                continue
                            folder = _representation_folder(args.output_root, method, branch, condition, seed, dimensions)
                            if not (folder / 'manifest.json').is_file():
                                continue
                            prepare_plot_bundle(args.output_root, method, branch, condition, seed, dimensions=dimensions)
                            count += 1
        if count == 0:
            raise FileNotFoundError('No saved representation manifests found for prepare.')
    if 'generation' in args.tasks:
        folders = list((calc_root(args.output_root) / 'generation').glob('*/*/seed_*'))
        for folder in folders:
            if (folder.parent.name not in args.conditions
                    or folder.parent.parent.name not in args.branches
                    or (args.seeds and folder.name not in {f'seed_{seed}' for seed in args.seeds})):
                continue
            if (folder / 'statistics.npz').is_file():
                prepare_generation_plot_data(folder)
    print(f'Prepared calculations in {calc_root(args.output_root)}; representation bundles={count}')


def run_all_calculations(args, parser):
    """Prepare all available main/supplementary inputs without fitting representations."""
    args.seeds = _selected_seeds(args, parser, allow_empty=True)
    if args.k < 1 or args.ae_epochs < 1 or args.trials_per_direction < 2:
        parser.error('Positive k/AE epochs and at least two interpolated trials per direction required.')
    report = dict(seeds=args.seeds, completed=[], reused=[], missing=[], failed=[])

    def perform(stage, identity, operation):
        try:
            operation()
        except Exception as error:
            report['failed'].append(dict(stage=stage, identity=identity, error=f'{type(error).__name__}: {error}'))
            return False
        report['completed'].append(dict(stage=stage, identity=identity))
        return True

    # Export existing GeoTrinity models if necessary; never train or fit missing layouts.
    if 'geotrinity' in args.methods:
        for branch in args.branches:
            for condition in args.conditions:
                for seed in args.seeds:
                    folder = run_dir(args.output_root, 'geotrinity', branch, condition, seed)
                    checkpoint = folder / 'geotrinity.pt'
                    if not checkpoint.is_file():
                        continue
                    manifest = folder / 'manifest.json'
                    existing = json.loads(manifest.read_text()) if manifest.is_file() else {}
                    if (existing.get('status') == 'complete'
                            and existing.get('embedding_sha256')
                            == (sha256(folder / 'embedding.npz') if (folder / 'embedding.npz').is_file() else None)
                            and existing.get('checkpoint_sha256') == sha256(checkpoint)):
                        continue
                    job = SimpleNamespace(**vars(args))
                    job.branches, job.conditions, job.seeds = [branch], [condition], [seed]
                    perform('export', str(checkpoint), lambda job=job: export_trinity(job))

    available = set()
    for condition in args.conditions:
        required = [
            args.data_root / f'{prefix}_{condition}{suffix}.npy'
            for prefix, suffix in (('spike', ''), ('label', '_ang'), ('label', '_pos'))
        ]
        if all(path.is_file() for path in required):
            perform('overview', condition, lambda condition=condition: prepare_overview(
                args.output_root, args.data_root, condition
            ))
        else:
            report['missing'].extend(str(path) for path in required if not path.is_file())
        for method in args.methods:
            for branch in args.branches:
                if (method in ('cebra', 'marble') and branch == 'averaged_trials'
                        or method == 'tphate' and branch == 'individual_trials'):
                    continue
                for seed in args.seeds:
                    for dimensions in (2, 3):
                        if dimensions == 3 and (seed != 123 or method == 'geotrinity'):
                            continue
                        folder = _representation_folder(args.output_root, method, branch, condition, seed, dimensions)
                        if not (folder / 'manifest.json').is_file() or not (folder / 'embedding.npz').is_file():
                            report['missing'].append(str(folder / 'embedding.npz'))
                            continue
                        if perform(
                            'representation',
                            str(folder),
                            lambda method=method, branch=branch, condition=condition, seed=seed, dimensions=dimensions:
                            prepare_plot_bundle(args.output_root, method, branch, condition, seed, dimensions=dimensions),
                        ):
                            if dimensions == 2:
                                available.add((method, branch, condition, seed))
    metrics = SimpleNamespace(**vars(args), available_runs=available)
    if available:
        perform('comparison', 'all available runs', lambda: evaluate(metrics))

    # Reuse complete analyses only when checkpoint, data and analysis settings agree.
    if 'geotrinity' in args.methods:
        for branch in args.branches:
            for condition in args.conditions:
                for seed in args.seeds:
                    checkpoint = run_dir(args.output_root, 'geotrinity', branch, condition, seed) / 'geotrinity.pt'
                    for analysis in ('reconstruction', 'generation'):
                        if analysis == 'generation' and branch != 'individual_trials':
                            continue
                        target = analysis_folder(args.output_root, analysis, branch, condition, seed)
                        if not checkpoint.is_file():
                            report['missing'].append(f'{analysis}: {checkpoint}')
                            continue
                        job = SimpleNamespace(
                            **vars(args),
                            branch=branch,
                            condition=condition,
                            seed=seed,
                            checkpoint=checkpoint,
                            output=target,
                            analysis=analysis,
                        )
                        manifest = target / 'manifest.json'
                        if manifest.is_file():
                            def reuse(job=job, analysis=analysis, manifest=manifest):
                                meta = json.loads(manifest.read_text())
                                expected = dict(
                                    status='complete',
                                    checkpoint_sha256=sha256(job.checkpoint),
                                    branch=job.branch,
                                    condition=job.condition,
                                    seed=job.seed,
                                )
                                if any(meta.get(key) != value for key, value in expected.items()):
                                    raise ValueError(f'Existing analysis differs from this experiment: {manifest}')
                                _, _, provenance = load_condition(job.data_root, job.condition)
                                if any(meta.get('data', {}).get(key) != provenance[key] for key in ('spikes_sha256', 'labels_sha256')):
                                    raise ValueError(f'Existing analysis uses different data: {manifest}')
                                if analysis == 'reconstruction':
                                    if meta.get('ae_epochs') != job.ae_epochs or meta.get('baselines') != job.baselines:
                                        raise ValueError('Existing reconstruction controls/settings differ.')
                                    for name in ('geotrinity', *job.baselines):
                                        if not (job.output / f'{name}.npz').is_file():
                                            raise FileNotFoundError(job.output / f'{name}.npz')
                                else:
                                    if meta.get('trials_per_direction') != job.trials_per_direction:
                                        raise ValueError('Existing interpolation sample count differs.')
                                    prepare_generation_plot_data(job.output)
                                if not (job.output / 'metrics.csv').is_file():
                                    raise FileNotFoundError(job.output / 'metrics.csv')
                                report['reused'].append(str(job.output))

                            perform(analysis, str(target), reuse)
                        else:
                            worker = run_reconstruction if analysis == 'reconstruction' else run_generation
                            perform(analysis, str(target), lambda worker=worker, job=job: worker(job, parser))

    averaged = supplementary_sources(args.output_root, args.seeds)['S5']
    all_averaged_runs = {
        (method, 'individual_trials' if method in ('cebra', 'marble') else 'averaged_trials', condition, seed)
        for method in ('cebra', 'tphate', 'marble', 'bcne', 'geotrinity')
        for condition in ('active', 'passive')
        for seed in (123, 456, 789)
    }
    if not all(path.is_file() for path in averaged) and all_averaged_runs <= available:

        perform(
            'averaged-metrics',
            'S5',
            lambda: main_averaged_metrics([
                '--results',
                str(args.output_root),
                '--data-root',
                str(args.data_root),
                '--methods',
                'all',
                '--k',
                str(args.k),
                '--seeds',
                '123',
                '456',
                '789',
            ]),
        )
    report['figures'] = figure_readiness(args)
    report['missing'] = sorted(set(report['missing']))
    report['status'] = 'complete' if all(item['ready'] for item in report['figures'].values()) and not report['failed'] else 'partial'
    destination = calc_root(args.output_root) / 'preparation_report.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, report)
    print(
        f'Calculation preparation: {report["status"]}; seeds={args.seeds}; '
        f'completed={len(report["completed"])}, missing={len(report["missing"])}, failed={len(report["failed"])}'
    )
    print(f'Figure readiness and missing inputs: {destination}')


def main_pooled_metrics(argv=None):
    """Evaluate pooled Active+Passive GeoTrinity 2D LMDS spread and activity-geometry association."""
    parser = argparse.ArgumentParser(description='Evaluate pooled Active+Passive GeoTrinity embeddings.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output directory (default: <results>/figures/calc/pooled_trials).')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--bootstrap-seed', type=int, default=123)
    args = parser.parse_args(argv)
    args.output_root = args.results
    args.output = args.output or (args.results / 'figures/calc/pooled_trials')
    return run_activity_geometry(args, parser)


def main_trial_embedding_metrics(argv=None):
    """Evaluate whole-trial (trial_as_sample) GeoTrinity 2D Sammon embeddings."""
    from scipy.spatial.distance import cdist, pdist
    from sklearn.metrics import silhouette_samples

    parser = argparse.ArgumentParser(description='Evaluate whole-trial (trial_as_sample) GeoTrinity embeddings.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output directory (default: <results>/figures/calc/trial_as_sample).')
    parser.add_argument('--k', type=int, default=10, help='Neighbors for kNN direction purity.')
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error('--k must be positive')
    calc_dir = args.results / 'figures/calc/trial_as_sample'
    out = args.output or calc_dir
    out.mkdir(parents=True, exist_ok=True)
    summary_rows, trial_rows, sources = [], [], {}
    for condition in CONDITIONS:
        csv_path = calc_dir / f'{condition}_trial_as_sample.csv'
        if not csv_path.is_file():
            raise FileNotFoundError(f'Missing trial_as_sample CSV: {csv_path}')
        with csv_path.open(newline='', encoding='utf-8') as stream:
            records = list(csv.DictReader(stream))
        coords = np.array([[float(r['y0']), float(r['y1'])] for r in records], dtype=float)
        directions = np.array([int(float(r['label'])) for r in records], dtype=int)
        if not np.isfinite(coords).all():
            raise ValueError(f'Non-finite coordinates in {csv_path}')
        sil = silhouette_samples(coords, directions)
        dists = cdist(coords, coords)
        np.fill_diagonal(dists, np.inf)
        k_eff = min(args.k, len(coords) - 1)
        nbrs = np.argpartition(dists, k_eff - 1, axis=1)[:, :k_eff]
        purity = (directions[nbrs] == directions[:, None]).mean(axis=1)
        centroids = np.array([coords[directions == d].mean(0) for d in range(8)])
        centroid_dist = float(np.mean(pdist(centroids)))
        within_spread = float(np.mean([np.sqrt(np.mean(np.sum((coords[directions == d] - centroids[d]) ** 2, axis=1))) for d in range(8)]))
        dir_sil = float(np.mean([sil[directions == d].mean() for d in range(8)]))
        dir_pur = float(np.mean([purity[directions == d].mean() for d in range(8)]))
        summary_rows.append(dict(
            condition=condition,
            method='geotrinity',
            n_trials=len(coords),
            direction_silhouette=dir_sil,
            knn_direction_purity=dir_pur,
            mean_centroid_distance=centroid_dist,
            mean_within_direction_rms=within_spread,
            separation_ratio=centroid_dist / within_spread if within_spread > 0 else None,
        ))
        for i in range(len(coords)):
            trial_rows.append(dict(
                condition=condition,
                method='geotrinity',
                trial_index=i,
                direction=int(directions[i]),
                silhouette=float(sil[i]),
                knn_direction_purity=float(purity[i]),
            ))
        sources[condition] = dict(csv=str(csv_path.resolve()), csv_sha256=sha256(csv_path), n_trials=len(coords))
    write_csv(out / 'trial_embedding_summary.csv', summary_rows)
    write_csv(out / 'trial_embedding_per_trial.csv', trial_rows)
    write_json(out / 'trial_embedding_protocol.json', dict(
        status='complete',
        method='geotrinity',
        k=args.k,
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
    ))
    lines = [
        '# Whole-Trial (trial_as_sample) Embedding Metrics',
        '',
        '| Condition | Trials | Direction Silhouette | kNN Direction Purity | Separation Ratio |',
        '|---|---:|---:|---:|---:|',
    ]
    for r in summary_rows:
        ratio = 'NA' if r['separation_ratio'] is None else f'{r["separation_ratio"]:.4f}'
        lines.append(
            f'| {r["condition"]} | {r["n_trials"]} | {r["direction_silhouette"]:.4f} | '
            f'{r["knn_direction_purity"]:.4f} | {ratio} |'
        )
    (out / 'trial_embedding_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Trial embedding metrics complete: {out}', flush=True)

# =============================================================================
# Full Individual-Trial Structure, Controls, and Cross-Seed Consistency
# =============================================================================

"""Complete single-trial 2D and native structure, controls, and cross-seed consistency for Monkey."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_samples
from itertools import permutations
from sklearn.model_selection import StratifiedKFold

from geotrinity.report.evaluation import (
    evaluate_radial_behavior_correlation,
    evaluate_synchronous_direction_geometry,
    safe_correlation,
    summarize_seed_records,
)
from geotrinity.report.evaluation import partial_distance_rsa
from geotrinity.report.evaluation import fit_linear_alignment
from geotrinity.report.evaluation import evaluate_radial_behavior_correlation

def training_scale(cube, labels):
    groups = [cube[labels == d] for d in range(8)]
    if any(not len(g) for g in groups):
        raise ValueError('Every direction is required')
    center = np.mean([g.mean((0, 1)) for g in groups], axis=0)
    scale = np.sqrt(np.mean([np.mean(np.sum((g - center) ** 2, axis=-1)) for g in groups]))
    if not scale > 0:
        raise ValueError('Training representation is constant')
    return center, float(scale)


KS = (3, 5, 10)
CONTROL = (-6, -5, -4, 4, 5, 6)
INDIVIDUAL_METRICS = {
    'hand_radius_pearson': ('Hand-radius r', True),
    'radial_profile_nrmse': ('Radial progress NRMSE', False),
    'radial_shift_delta': ('Radial shift contrast Δr', True),
    'time_gap_ratio': ('Within-trial time-gap ratio', False),
    'within_trial_successor': ('Within-trial successor recall', True),
    'continuity_k3': ('C_time(3)', True),
    'continuity_k5': ('C_time(5)', True),
    'continuity_k10': ('C_time(10)', True),
    'behavior_rsa_pearson': ('Within-trial behavior RSA', True),
    'behavior_rsa_spearman': ('Within-trial behavior ρ', True),
    'behavior_distance_nrmse': ('Behavior-distance NRMSE', False),
    'time_only_behavior_rsa': ('Time-only behavior RSA', True),
    'behavior_rsa_time_gain': ('RSA minus time-only RSA', True),
    'shape_procrustes_nrmse': ('Trajectory shape NRMSE', False),
    'direction_silhouette': ('Direction silhouette', True),
    'direction_purity': ('Direction-neighbor purity', True),
    'global_successor': ('Global same-trial successor', True),
    'trial_dispersion': ('Trial dispersion', False),
}
GLOBAL_METRICS = {
    'trajectory_relation_spearman': ('Between-trial path relation ρ', True),
    'direction_relation_spearman': ('Between-direction path relation ρ', True),
    'direction_geometry_all': ('Synchronous direction geometry ρ', True),
    'direction_geometry_post': ('Post-onset direction geometry ρ', True),
    'direction_scatter_ratio': ('Direction between/within ratio', True),
}


def correlation(a, b, rank=False):
    return safe_correlation(a, b, rank=rank)


def aligned_trials(x, ids, times, direction, labels, grid, *, dimensions=2):
    """Match original trial/time keys, retaining every original trial."""
    x = np.asarray(x, float)
    ids = np.asarray(ids)
    times = np.asarray(times)
    if x.shape != (len(ids), dimensions) or not np.isfinite(x).all():
        raise ValueError(f'Expected finite {dimensions}D coordinates')
    if not np.array_equal(np.unique(ids), np.arange(len(labels))):
        raise ValueError('Original trial IDs missing')
    if not np.array_equal(labels[ids.astype(int)], direction):
        raise ValueError('Direction/trial identity mismatch')
    result = []
    for trial in range(len(labels)):
        take = np.flatnonzero((ids == trial) & np.isin(times, grid))
        order = take[np.argsort(times[take], kind='stable')]
        if not np.array_equal(times[order], grid):
            raise ValueError(f'Trial {trial}: duplicate or missing common times')
        result.append(x[order])
    return np.stack(result)


def load_inputs(args):
    bundles = {}
    labels = {}
    hands = {}
    sources = []
    common = None
    for c in CONDITIONS:
        lab = args.data_root / f'label_{c}_ang.npy'
        pos = args.data_root / f'label_{c}_pos.npy'
        labels[c] = np.load(lab, allow_pickle=False).reshape(-1).astype(int)
        hands[c] = np.load(pos, allow_pickle=False).reshape(len(labels[c]), 600, 2)
        fingerprints = dict(labels_sha256=sha256(lab), spikes_sha256=sha256(args.data_root / f'spike_{c}.npy'))
        selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
        for m in selected_methods:
            data, manifest = load_bundle(args.results, m, 'individual_trials', c, args.seed)
            if any(manifest['data'][k] != v for k, v in fingerprints.items()):
                raise ValueError(f'Data changed: {m}/{c}')
            if manifest['time'] != dict(bin_width_ms=1, event_bin=100):
                raise ValueError('Physical time convention mismatch')
            key = 'latent_lmds' if m == 'geotrinity' else 'embedding'
            bundle = {name: np.asarray(data[name]) for name in (key, 'trial_index', 'time_index', 'direction')}
            bundles[c, m] = (bundle, key)
            for trial in range(len(labels[c])):
                times = np.unique(bundle['time_index'][bundle['trial_index'] == trial])
                common = times if common is None else np.intersect1d(common, times)
            folder = args.results / m / 'individual_trials' / c / f'seed_{args.seed}'
            sources.append(dict(
                condition=c,
                method=m,
                coordinate=key,
                source=str(folder.resolve()),
                embedding_sha256=manifest['embedding_sha256'],
                manifest_sha256=sha256(folder / 'manifest.json'),
                data_sha256=dict(fingerprints, positions_sha256=sha256(pos)),
                native_rows=len(bundle['trial_index']),
                trials=len(labels[c]),
                supervised=manifest.get('supervised', False),
                config=manifest.get('config', manifest.get('parameters')),
            ))
            del data
    if len(common) < 22 or not np.all(np.diff(common) == 20) or np.sum(common < 100) < 2:
        raise ValueError('Expected common 20-ms support including pre-onset samples')
    cubes = {
        (c, m): aligned_trials(data[key], data['trial_index'], data['time_index'], data['direction'], labels[c], common)
        for (c, m), (data, key) in bundles.items()
    }
    hands = {c: x[:, common] for c, x in hands.items()}
    return cubes, hands, labels, common, sources


def balanced_mean(values, labels):
    values = np.asarray(values, float)
    means = [np.mean(values[(labels == d) & np.isfinite(values)]) for d in range(8) if np.any((labels == d) & np.isfinite(values))]
    return float(np.mean(means)) if means else None


def radial_progress(cube, labels, grid):
    """One direction-balanced shared pre-onset center, then trial-wise progress."""
    center = np.mean([cube[labels == d][:, grid < 100].mean(axis=(0, 1)) for d in range(8)], axis=0)
    radius = np.linalg.norm(cube - center, axis=2)
    scale = np.sqrt(np.mean(radius ** 2))
    span = np.ptp(radius, axis=1)
    valid = span > 1e-12 * max(scale, 1e-12)
    progress = np.full_like(radius, np.nan)
    progress[valid] = (radius[valid] - radius[valid][:, grid < 100].mean(1)[:, None]) / span[valid, None]
    return radius, progress, center


def shape_error(x, hand):
    a = x - x.mean(0)
    b = hand - hand.mean(0)
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an == 0 or bn == 0:
        return None
    a = a / an
    b = b / bn
    u, s, vt = np.linalg.svd(a.T @ b)
    return float(np.linalg.norm(s.sum() * a @ (u @ vt) - b))


def temporal_metrics(x, grid, k):
    n = len(grid)
    if k >= n / 2:
        raise ValueError('Temporal k must be less than N/2')
    distance = squareform(pdist(x))
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind='stable')
    near = order[:, :k]
    gaps = np.abs(grid[:, None] - grid[None, :]).astype(float)
    np.fill_diagonal(gaps, np.inf)
    time_order = np.argsort(gaps, axis=1, kind='stable')
    ranks = np.empty((n, n), int)
    ranks[np.arange(n)[:, None], order] = np.arange(1, n + 1)
    result = dict(
        time_gap_ratio=float(np.mean(np.abs(grid[:, None] - grid[near])) / np.sort(gaps, axis=1)[:, :k].mean()),
        within_trial_successor=float(np.mean([i + 1 in near[i] for i in range(n - 1)])),
    )
    for size in KS:
        wanted = ranks[np.arange(n)[:, None], time_order[:, :size]]
        result[f'continuity_k{size}'] = (
            float(1 - 2 * np.maximum(wanted - size, 0).sum() / (n * size * (2 * n - 3 * size - 1)))
            if np.ptp(x, axis=0).max() > 0
            else None
        )
    return result


def evaluate_trials(cube, hand, labels, grid, k):
    radius, q, center = radial_progress(cube, labels, grid)
    target, hq, hand_center = radial_progress(hand, labels, grid)
    radial_scores = evaluate_radial_behavior_correlation(cube, hand, labels, embedding_center=center, behavior_center=hand_center)
    rows = []
    curves = []
    shift_rows = []
    n = len(grid)
    shift_steps = np.arange(-(n // 2), (n + 1) // 2)
    time_distance = pdist(grid[:, None].astype(float))
    for i, (x, h) in enumerate(zip(cube, hand)):
        a = pdist(x)
        b = pdist(h)
        valid = np.isfinite(q[i]).all() and np.isfinite(hq[i]).all()
        shifts = {int(s): correlation(radius[i], np.roll(target[i], s)) if valid else None for s in shift_steps}
        control = np.mean([shifts[s] for s in CONTROL]) if valid else None
        zero = radial_scores['per_trial'][i]['hand_radius_pearson'] if valid else None
        peak = min(shifts, key=lambda s: (-shifts[s], abs(s), s)) * 20 if valid else None
        rsa = correlation(a, b)
        time_rsa = correlation(time_distance, b)
        distance_scale = float(np.dot(a, b) / np.dot(a, a)) if np.dot(a, a) > 0 else None
        row = dict(
            trial_index=i,
            direction=int(labels[i]),
            hand_radius_pearson=zero,
            radial_profile_nrmse=float(np.sqrt(np.mean((q[i] - hq[i]) ** 2))) if valid else None,
            radial_shift_delta=zero - control if valid else None,
            radial_shift_peak_ms=peak,
            behavior_rsa_pearson=rsa,
            behavior_rsa_spearman=correlation(a, b, True),
            behavior_distance_nrmse=float(np.linalg.norm(distance_scale * a - b) / np.linalg.norm(b))
            if distance_scale is not None and np.linalg.norm(b) > 0
            else None,
            time_only_behavior_rsa=time_rsa,
            behavior_rsa_time_gain=rsa - time_rsa if rsa is not None and time_rsa is not None else None,
            shape_procrustes_nrmse=shape_error(x, h),
            **temporal_metrics(x, grid, k),
        )
        rows.append(row)
        curves.extend(
            dict(trial_index=i, direction=int(labels[i]), time_index=int(t), normalized_progress=clean(q[i, j]), hand_normalized_progress=clean(hq[i, j]))
            for j, t in enumerate(grid)
        )
        shift_rows.extend(
            dict(trial_index=i, direction=int(labels[i]), shift_ms=s * 20, pearson=v, is_control=s in CONTROL)
            for s, v in shifts.items()
        )
    return rows, curves, shift_rows, dict(embedding_center=center.tolist(), hand_center=hand_center.tolist())


def partition_metrics(cube, labels, k):
    n, t, dimensions = cube.shape
    x = cube.reshape(-1, dimensions)
    directions = np.repeat(labels, t)
    distance = squareform(pdist(x))
    scores = silhouette_samples(distance, directions, metric='precomputed')
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind='stable')[:, :k]
    purity = np.mean(directions[order] == directions[:, None], axis=1).reshape(n, t)
    successor = np.array([i + 1 in order[i] for i in range(n * t) if i % t < t - 1]).reshape(n, t - 1)
    means = np.stack([cube[labels == d].mean(axis=(0, 1)) for d in range(8)])
    grand = means.mean(0)
    between = float(np.mean(np.sum((means - grand) ** 2, axis=1)))
    within = float(np.mean([np.mean(np.sum((cube[labels == d] - means[d]) ** 2, axis=2)) for d in range(8)]))
    reference = np.stack([cube[labels == d].mean(axis=0) for d in range(8)])
    rms = np.sqrt(np.mean(np.sum((cube - grand) ** 2, axis=2)))
    dispersion = np.sqrt(np.mean(np.sum((cube - reference[labels]) ** 2, axis=2), axis=1)) / rms if rms > 0 else np.full(n, np.nan)
    rows = [
        dict(
            direction_silhouette=float(scores.reshape(n, t)[i].mean()),
            direction_purity=float(purity[i].mean()),
            global_successor=float(successor[i].mean()),
            trial_dispersion=clean(dispersion[i]),
        )
        for i in range(n)
    ]
    return rows, dict(
        direction_scatter_ratio=between / within if within > 0 else None,
        between_scatter=between,
        within_scatter=within,
    )


def direction_pair_means(values, labels):
    i, j = np.triu_indices(len(labels), 1)
    return np.array([np.mean(values[((labels[i] == a) & (labels[j] == b)) | ((labels[i] == b) & (labels[j] == a))]) for a in range(8) for b in range(a + 1, 8)])


def trajectory_relations(cube, hand, labels, grid):
    n, t, _ = cube.shape
    actual = pdist(cube.reshape(n, -1)) / np.sqrt(t)
    target = pdist(hand.reshape(n, -1)) / np.sqrt(t)
    ad = direction_pair_means(actual, labels)
    hd = direction_pair_means(target, labels)
    all_pairs = []
    i, j = np.triu_indices(n, 1)
    for p, (a, b) in enumerate(zip(i, j)):
        all_pairs.append(dict(
            trial_i=int(a),
            trial_j=int(b),
            direction_i=int(labels[a]),
            direction_j=int(labels[b]),
            embedding_distance=float(actual[p]),
            hand_distance=float(target[p]),
        ))
    direction_pairs = [
        dict(direction_i=a, direction_j=b, embedding_distance=float(ad[p]), hand_distance=float(hd[p]))
        for p, (a, b) in enumerate(((a, b) for a in range(8) for b in range(a + 1, 8)))
    ]
    synchronous = evaluate_synchronous_direction_geometry(cube, hand, labels, grid)
    times = [
        dict(time_index=int(row['time_index']), time_ms=int(row['time_index'] - 100), geometry_spearman=row['geometry_spearman'])
        for row in synchronous['per_time']
    ]
    avg = lambda items: float(np.mean([v for v in items if v is not None])) if any(v is not None for v in items) else None
    summary = dict(
        trajectory_relation_spearman=correlation(actual, target, True),
        direction_relation_spearman=correlation(ad, hd, True),
        direction_geometry_all=avg([r['geometry_spearman'] for r in times]),
        direction_geometry_post=avg([r['geometry_spearman'] for r in times if r['time_index'] >= 100]),
    )
    return summary, all_pairs, direction_pairs, times


def bootstrap_balanced(values, labels, repeats, seed):
    values = np.array([np.nan if x is None else x for x in values], float)
    rng = np.random.default_rng(seed)
    boot = np.zeros(repeats)
    valid = 0
    for d in range(8):
        group = values[(labels == d) & np.isfinite(values)]
        if not len(group):
            continue
        boot += group[rng.integers(len(group), size=(repeats, len(group)))].mean(1)
        valid += 1
    if not valid:
        return None, None, None, 0, 0
    boot /= valid
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return balanced_mean(values, labels), float(lo), float(hi), int(np.isfinite(values).sum()), valid


def summarize_trials(rows, labels, repeats, seed):
    result = []
    directions = []
    for metric in INDIVIDUAL_METRICS:
        values = [r[metric] for r in rows]
        mean, lo, hi, count, groups = bootstrap_balanced(values, labels, repeats, seed)
        result.append(dict(
            metric=metric,
            value=mean,
            ci_low=lo,
            ci_high=hi,
            valid_trials=count,
            valid_directions=groups,
            scope='direction-balanced mean of trial scores; conditional trial bootstrap',
        ))
        for d in range(8):
            valid = [v for v, r in zip(values, rows) if r['direction'] == d and v is not None and np.isfinite(v)]
            directions.append(dict(direction=d, metric=metric, value=float(np.mean(valid)) if valid else None, valid_trials=len(valid)))
    return result, directions


def paired_comparisons(per_trial, labels, repeats, seed, *, methods=METHODS):
    output = []
    if 'geotrinity' not in methods or len(methods) < 2:
        return output
    for c in CONDITIONS:
        reference = [r for r in per_trial if r['condition'] == c and r['method'] == 'geotrinity']
        for m in methods:
            if m == 'geotrinity':
                continue
            other = [r for r in per_trial if r['condition'] == c and r['method'] == m]
            if [r['trial_index'] for r in reference] != [r['trial_index'] for r in other]:
                raise ValueError(f'Mismatched trial ordering for paired comparison: {c}/{m}')
            for metric, (_, higher) in INDIVIDUAL_METRICS.items():
                delta = [
                    a[metric] - b[metric] if a[metric] is not None and b[metric] is not None else None
                    for a, b in zip(reference, other)
                ]
                value, lo, hi, count, groups = bootstrap_balanced(delta, labels[c], repeats, seed)
                output.append(dict(
                    condition=c,
                    baseline=m,
                    metric=metric,
                    trinity_minus_baseline=value,
                    ci_low=lo,
                    ci_high=hi,
                    higher_is_better=higher,
                    valid_trials=count,
                    valid_directions=groups,
                ))
    return output


def cross_condition(direction_pairs, radial_curves, *, methods=METHODS):
    summaries = []
    pairs = []
    curves = []
    norm = lambda v: v / np.sqrt(np.mean(v * v))
    for m in methods:
        model = {}
        hand = {}
        for c in CONDITIONS:
            source = [r for r in direction_pairs if r['condition'] == c and r['method'] == m]
            model[c] = norm(np.array([r['embedding_distance'] for r in source]))
            hand[c] = norm(np.array([r['hand_distance'] for r in source]))
        delta = model['passive'] - model['active']
        target = hand['passive'] - hand['active']
        for p, (a, b) in enumerate(((a, b) for a in range(8) for b in range(a + 1, 8))):
            pairs.append(dict(method=m, direction_i=a, direction_j=b, embedding_change=float(delta[p]), hand_change=float(target[p])))
        errors = []
        for d in range(8):
            means = {}
            for c in CONDITIONS:
                source = [r for r in radial_curves if r['condition'] == c and r['method'] == m and r['direction'] == d]
                for t in sorted({r['time_index'] for r in source}):
                    means[c, t] = [
                        np.mean([r[key] for r in source if r['time_index'] == t and r[key] is not None])
                        for key in ('normalized_progress', 'hand_normalized_progress')
                    ]
            residual = []
            for t in sorted({t for _, t in means}):
                a = means['passive', t][0] - means['active', t][0]
                b = means['passive', t][1] - means['active', t][1]
                curves.append(dict(method=m, direction=d, time_index=t, embedding_progress_change=clean(a), hand_progress_change=clean(b)))
                if np.isfinite(a) and np.isfinite(b):
                    residual.append((a - b) ** 2)
            if residual:
                errors.append(np.sqrt(np.mean(residual)))
        summaries.append(dict(
            method=m,
            relation_change_rmse=float(np.sqrt(np.mean((delta - target) ** 2))),
            relation_change_spearman=correlation(delta, target, True) if np.ptp(delta) > 1e-12 and np.ptp(target) > 1e-12 else None,
            radial_change_nrmse=float(np.mean(errors)) if errors else None,
            valid_directions=len(errors),
        ))
    return summaries, pairs, curves


def write_report(out, summary, cross_rows, protocol):
    fmt = lambda v: 'NA' if v is None else f'{v:.4f}'
    lines = [
        '# Individual Trials: Quantitative Comparison of 2D Representations',
        '',
        f'Compares four methods on Active/Passive, seed {protocol["seed"]}. All scores are computed on per-trial trajectories without pre-averaging embeddings, retraining, diffusion layout computation, or high-dimensional fidelity. T-PHATE lacks individual-trial outputs and is not substituted with averaged trials.',
        '',
    ]
    sections = [
        ('Radial Progression and Temporal Structure', ['hand_radius_pearson', 'radial_profile_nrmse', 'radial_shift_delta', 'time_gap_ratio', 'continuity_k5']),
        ('Behavioral Geometry, Shape, and Direction Separation', ['behavior_rsa_pearson', 'behavior_rsa_time_gain', 'shape_procrustes_nrmse', 'direction_relation_spearman', 'direction_geometry_post', 'direction_silhouette', 'direction_purity', 'trial_dispersion']),
        ('Remaining Metrics', ['within_trial_successor', 'global_successor', 'continuity_k3', 'continuity_k10', 'time_only_behavior_rsa', 'behavior_rsa_spearman', 'behavior_distance_nrmse', 'trajectory_relation_spearman', 'direction_geometry_all', 'direction_scatter_ratio']),
    ]
    methods = protocol.get('methods', list(METHODS))
    for title, fields in sections:
        lines += ['## ' + title, '', '| Condition | Method | ' + ' | '.join(fields) + ' |', '|---|---|' + '|'.join(['---:'] * len(fields)) + '|']
        for c in CONDITIONS:
            for m in methods:
                lines.append(
                    '| ' + c + ' | ' + DISPLAY[m] + ' | '
                    + ' | '.join(fmt(next(r['value'] for r in summary if r['condition'] == c and r['method'] == m and r['metric'] == k)) for k in fields)
                    + ' |'
                )
        lines += ['']
    lines += [
        '## Cross-Condition Structural Changes',
        '',
        '| Method | Relation Change RMSE↓ | Relation Change ρ↑ | Radial Change NRMSE↓ |',
        '|---|---:|---:|---:|',
    ]
    for r in cross_rows:
        lines.append(
            '| ' + DISPLAY[r['method']] + ' | '
            + ' | '.join(fmt(r[k]) for k in ('relation_change_rmse', 'relation_change_spearman', 'radial_change_nrmse'))
            + ' |'
        )
    lines += [
        '',
        '[Per-trial metrics](per_trial.csv) · [Per-direction summary](per_direction.csv) · [Summary and intervals](summary.csv) · [Paired comparisons](paired_comparisons.csv) · [Protocol and provenance](protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py individual-metrics`.',
        '',
    ]
    (out / 'analysis.md').write_text('\n'.join(lines))


def run_individual_single(args):
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    cubes, hands, labels, grid, sources = load_inputs(args)
    trial_rows = []
    summary = []
    per_direction = []
    radial = []
    shifts = []
    trial_pairs = []
    direction_pairs = []
    geometry = []
    centers = []
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for c in CONDITIONS:
        for m in selected_methods:
            print(f'Analyzing {c}/{m}: {len(labels[c])} trials × {len(grid)} times', flush=True)
            rows, curves, shift, center = evaluate_trials(cubes[c, m], hands[c], labels[c], grid, args.k)
            partition, global_values = partition_metrics(cubes[c, m], labels[c], args.k)
            for row, extra in zip(rows, partition):
                row.update(extra)
            add = lambda records: [dict(condition=c, method=m, **r) for r in records]
            trial_rows.extend(add(rows))
            radial.extend(add(curves))
            shifts.extend(add(shift))
            centers.append(dict(condition=c, method=m, **center))
            relation, pairs, dp, times = trajectory_relations(cubes[c, m], hands[c], labels[c], grid)
            trial_pairs.extend(add(pairs))
            direction_pairs.extend(add(dp))
            geometry.extend(add(times))
            global_values.update(relation)
            stats, by_direction = summarize_trials(rows, labels[c], args.bootstrap, args.seed)
            stats.extend(
                dict(metric=k, value=global_values[k], ci_low=None, ci_high=None, valid_trials=len(rows), valid_directions=8, scope='whole-layout descriptive statistic; no trial CI')
                for k in GLOBAL_METRICS
            )
            summary.extend(add(stats))
            per_direction.extend(add(by_direction))
    paired = paired_comparisons(trial_rows, labels, args.bootstrap, args.seed, methods=selected_methods)
    cross_rows, cross_pairs, cross_curves = cross_condition(direction_pairs, radial, methods=selected_methods)
    protocol = dict(
        schema_version=1,
        status='complete',
        seed=args.seed,
        methods=list(selected_methods),
        conditions=list(CONDITIONS),
        missing_methods={'tphate': 'no saved individual_trials results; not replaced by averaged results'},
        grid_bins=grid.tolist(),
        bin_width_ms=1,
        event_bin=100,
        k=args.k,
        continuity_k=list(KS),
        control_shifts_ms=[s * 20 for s in CONTROL],
        bootstrap=args.bootstrap,
        bootstrap_unit='whole trials stratified by direction; fixed fitted layout and fixed shared center',
        aggregation='direction-balanced trial means; geometry aggregates labeled separately',
        no_training=True,
        no_diffusion_layout_computation=True,
        no_high_dimensional_comparison=True,
        no_condition_decoding=True,
        sources=sources,
        radial_centers=centers,
        trial_counts={c: len(labels[c]) for c in CONDITIONS},
        implementation_sha256=sha256(Path(__file__)),
        helper_sha256=sha256(Path(__file__)),
    )
    files = {
        'per_trial.csv': trial_rows,
        'per_direction.csv': per_direction,
        'summary.csv': summary,
        'paired_comparisons.csv': paired,
        'radial_per_time.csv': radial,
        'radial_shift_per_trial.csv': shifts,
        'trajectory_pairs.csv': trial_pairs,
        'direction_relation_pairs.csv': direction_pairs,
        'direction_geometry_per_time.csv': geometry,
        'cross_condition_summary.csv': cross_rows,
        'cross_condition_relation_pairs.csv': cross_pairs,
        'cross_condition_radial_per_time.csv': cross_curves,
    }
    for name, rows in files.items():
        write_csv(out / name, rows)
    np.savez_compressed(
        out / 'aligned_data.npz',
        grid=grid,
        **{f'{c}__{m}': x for (c, m), x in cubes.items()},
        **{f'{c}__hand': x for c, x in hands.items()},
        **{f'{c}__labels': x for c, x in labels.items()},
    )
    write_report(out, summary, cross_rows, protocol)
    protocol['output_sha256'] = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.csv', '.npz')}
    write_json(out / 'protocol.json', protocol)
    print(f'Complete: {out}', flush=True)


def combine_seed_records(records, keys, value_key='value', output_key='value'):
    """One score per seed, then equal-seed mean and sample SD, never pooled trials."""
    return summarize_seed_records(records, keys, value_key=value_key, output_key=output_key)


def run_combined(args):
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or [123, 456, 789]
    per_seed = []
    per_trial = []
    paired = []
    cross = []
    sources = []
    child_protocols = []

    def read(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))

    for seed in seeds:
        child = out / 'seeds' / f'seed_{seed}'
        run_individual_single(SimpleNamespace(**(vars(args) | dict(seed=seed, output=child))))
        for name, destination in (
            ('summary.csv', per_seed),
            ('per_trial.csv', per_trial),
            ('paired_comparisons.csv', paired),
            ('cross_condition_summary.csv', cross),
        ):
            destination.extend(dict(seed=seed, **r) for r in read(child / name))
        protocol = json.loads((child / 'protocol.json').read_text())
        child_protocols.append(protocol)
        sources.extend(dict(seed=seed, **r) for r in protocol['sources'])
    if any(p['grid_bins'] != child_protocols[0]['grid_bins'] or p['trial_counts'] != child_protocols[0]['trial_counts'] for p in child_protocols):
        raise ValueError('Seed time grids/trial populations differ; cannot pool')
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for c in CONDITIONS:
        for m in selected_methods:
            group = [r for r in sources if r['condition'] == c and r['method'] == m]
            if len({json.dumps(r['data_sha256'], sort_keys=True) for r in group}) != 1:
                raise ValueError('Seed input data fingerprints differ')
    config_audit = []
    for c in CONDITIONS:
        for m in selected_methods:
            configs = [r['config'] for r in sources if r['condition'] == c and r['method'] == m]
            common = set.intersection(*map(set, configs))
            ignored = {'seed', 'random_state', 'device', 'output_dir'}
            differences = {
                k: [d[k] for d in configs]
                for k in common - ignored
                if len({json.dumps(d[k], sort_keys=True) for d in configs}) > 1
            }
            config_audit.append(dict(
                condition=c,
                method=m,
                shared_parameter_differences=differences,
                metadata_keys_not_shared=sorted(set.union(*map(set, configs)) - common),
            ))
    summary = combine_seed_records(per_seed, ('condition', 'method', 'metric'))
    joint_paired = (
        combine_seed_records(paired, ('condition', 'baseline', 'metric'), 'trinity_minus_baseline', 'trinity_minus_baseline')
        if paired
        else []
    )
    long_cross = [
        dict(seed=r['seed'], method=r['method'], metric=k, value=r[k])
        for r in cross
        for k in ('relation_change_rmse', 'relation_change_spearman', 'radial_change_nrmse')
    ]
    joint_cross = combine_seed_records(long_cross, ('method', 'metric'))
    by_trial = {}
    for r in per_trial:
        by_trial.setdefault((r['condition'], r['method'], int(r['trial_index']), int(r['direction'])), []).append(r)
    seed_mean_trials = []
    for (c, m, i, d), group in by_trial.items():
        if {int(r['seed']) for r in group} != set(seeds):
            raise ValueError('Trial matching across seeds failed')
        row = dict(condition=c, method=m, trial_index=i, direction=d, seeds=len(group))
        for k in INDIVIDUAL_METRICS:
            vals = [float(r[k]) for r in group if r[k] not in (None, '')]
            row[k] = float(np.mean(vals)) if vals else None
        seed_mean_trials.append(row)
    trial_uncertainty = []
    for c in CONDITIONS:
        for m in selected_methods:
            group = [r for r in seed_mean_trials if r['condition'] == c and r['method'] == m]
            labels = np.array([r['direction'] for r in group])
            stats, _ = summarize_trials(group, labels, args.bootstrap, 123)
            trial_uncertainty.extend(dict(condition=c, method=m, **r) for r in stats)
    write_csv(out / 'per_seed_summary.csv', per_seed)
    write_csv(out / 'per_trial_all_seeds.csv', per_trial)
    write_csv(out / 'joint_summary.csv', summary)
    write_csv(out / 'joint_paired_comparisons.csv', joint_paired)
    write_csv(out / 'joint_cross_condition_summary.csv', joint_cross)
    write_csv(out / 'per_trial_seed_mean.csv', seed_mean_trials)
    write_csv(out / 'trial_bootstrap_on_seed_mean.csv', trial_uncertainty)
    lines = [
        '# Individual Trials: Joint Comparison Across Three Runs',
        '',
        f'Seeds: {seeds}. Metrics are computed per trial within each seed and averaged equally across directions; joint values are equal-weighted means across the three seeds, and ± denotes sample SD across seeds (ddof=1). All per-seed scores are retained without treating repeated trials or time points as independent samples.',
        '',
        'The same 193 Active and 171 Passive trials are processed by all three models (364 distinct trials total). All four methods are compared completely. T-PHATE lacks individual-trial outputs and is not substituted with averaged trials.',
        '',
    ]
    for title, fields in [
        ('Radial Progression and Temporal Continuity', ['hand_radius_pearson', 'radial_profile_nrmse', 'radial_shift_delta', 'continuity_k5', 'time_gap_ratio']),
        ('Behavioral Geometry, Shape, Direction Relations, and Separation', ['behavior_rsa_pearson', 'behavior_rsa_time_gain', 'shape_procrustes_nrmse', 'direction_relation_spearman', 'direction_geometry_post', 'direction_silhouette']),
        ('All Remaining Metrics', [
            k
            for k in (INDIVIDUAL_METRICS | GLOBAL_METRICS)
            if k not in {
                'hand_radius_pearson', 'radial_profile_nrmse', 'radial_shift_delta', 'continuity_k5', 'time_gap_ratio',
                'behavior_rsa_pearson', 'behavior_rsa_time_gain', 'shape_procrustes_nrmse', 'direction_relation_spearman',
                'direction_geometry_post', 'direction_silhouette',
            }
        ]),
    ]:
        lines += ['## ' + title, '', '| Condition | Method | ' + ' | '.join(fields) + ' |', '|---|---|' + '|'.join(['---:'] * len(fields)) + '|']
        for c in CONDITIONS:
            for m in selected_methods:
                vals = [next(r for r in summary if r['condition'] == c and r['method'] == m and r['metric'] == k) for k in fields]
                lines.append(
                    '| ' + c + ' | ' + DISPLAY[m] + ' | '
                    + ' | '.join(f'{r["value"]:.4f} ± {r["seed_sd"]:.4f}' if r['value'] is not None and r['seed_sd'] is not None else 'NA' for r in vals)
                    + ' |'
                )
        lines += ['']
    lines += [
        '## Files',
        '[Joint summary and three-seed values](joint_summary.csv) · [Per-seed summary](per_seed_summary.csv) · [All per-trial data](per_trial_all_seeds.csv)',
        '[Joint paired effects](joint_paired_comparisons.csv) · [Joint cross-condition summary](joint_cross_condition_summary.csv) · [Per-trial cross-seed mean](per_trial_seed_mean.csv)',
        '[Fixed-model trial bootstrap intervals](trial_bootstrap_on_seed_mean.csv) · [Protocol](protocol.json)',
        '',
    ]
    for s in seeds:
        lines.append(f'- [Full report for seed {s}](seeds/seed_{s}/analysis.md)')
    lines += ['', 'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py individual-metrics --seeds 123 456 789`.', '']
    (out / 'analysis.md').write_text('\n'.join(lines))
    protocol = dict(
        schema_version=2,
        status='complete',
        seeds=seeds,
        aggregation='mean and sample SD of direction-balanced per-seed results',
        bootstrap='separate whole-trial bootstrap of same-trial seed-mean scores; fixed models',
        unique_trials=child_protocols[0]['trial_counts'],
        config_audit=config_audit,
        sources=sources,
        no_training=True,
        no_high_dimensional_comparison=True,
        no_diffusion_layout_computation=True,
        child_protocol_sha256={str(s): sha256(out / 'seeds' / f'seed_{s}' / 'protocol.json') for s in seeds},
        implementation_sha256=sha256(Path(__file__)),
    )
    protocol['output_sha256'] = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.suffix == '.csv'}
    write_json(out / 'protocol.json', protocol)
    print(f'Joint analysis complete: {out}', flush=True)


def main_individual_metrics(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--seed', type=int, help='One seed only; default is the joint three-seed analysis')
    group.add_argument('--seeds', type=int, nargs='+', help='Joint seeds (default: 123 456 789)')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--additional-controls-only', action='store_true', help='Compute only the four added controls from audited three-seed aligned layouts')
    parser.add_argument('--seed-consistency-only', action='store_true', help='Fit and evaluate cross-seed affine and global Procrustes maps on whole-trial folds')
    parser.add_argument('--consistency-folds', type=int, default=5)
    parser.add_argument('--cv-seed', type=int, default=123)
    parser.add_argument('--permutations', type=int, default=500, help='Whole-trial label permutations for the added direction-purity control')
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=('all', *METHODS),
        default=['geotrinity'],
        help='Methods to evaluate (default: geotrinity; use "all" for full baseline comparison).',
    )
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, METHODS)
    if args.bootstrap < 100 or args.k < 1:
        parser.error('At least 100 bootstrap draws and positive k required')
    if args.permutations < 100:
        parser.error('At least 100 label permutations required')
    if args.additional_controls_only and args.seed_consistency_only:
        parser.error('Choose one analysis-only mode')
    if args.consistency_folds < 2:
        parser.error('At least two consistency folds required')
    if args.seeds is not None and (len(args.seeds) != 3 or len(set(args.seeds)) != 3 or set(args.seeds) != {123, 456, 789}):
        parser.error('Joint analysis requires seeds 123, 456 and 789')
    if args.seeds is not None:
        args.seeds = sorted(args.seeds)
    if args.seed_consistency_only:
        if args.seed is not None:
            parser.error('Consistency requires all three saved seeds')

        run_consistency(args)
    elif args.additional_controls_only:
        if args.seed is not None:
            parser.error('Added controls use the existing three-seed analysis')

        run_controls(args)
    elif args.seed is None:
        run_combined(args)

        run_controls(args)

        run_consistency(args)
    else:
        run_individual_single(args)


CONTROL_FIELDS = {
    'partial_behavior_rsa': ('Time-controlled behavior RSA', True),
    'cross_trial_time_mae_ms': ('Cross-trial time MAE (ms)', False),
    'behavior_variation_spearman': ('Same-time behavior variation ρ', True),
    'cross_trial_direction_purity': ('Cross-trial direction purity', True),
}
LAGS_MS = (20, 40, 80, 160)


def partial_rsa(x, hand, grid):
    """Pearson RSA after removing intercept and linear physical-time distance."""
    return partial_distance_rsa(x, hand, grid)


def fixed_lag_rsa(x, hand, grid):
    rows = []
    for lag in LAGS_MS:
        pairs = [(i, j) for i in range(len(grid)) for j in range(i + 1, len(grid)) if grid[j] - grid[i] == lag]
        if pairs:
            a = np.array([np.linalg.norm(x[i] - x[j]) for i, j in pairs])
            b = np.array([np.linalg.norm(hand[i] - hand[j]) for i, j in pairs])
            rho = correlation(a, b)
        else:
            rho = None
        rows.append(dict(lag_ms=lag, pairs=len(pairs), pearson=rho))
    return rows


def nearest_stable(distances, candidates, k):
    """Exact top-k with all boundary ties considered; ties use global row ID."""
    if len(candidates) < k:
        raise ValueError('Too few cross-trial candidates')
    values = distances[candidates]
    boundary = np.partition(values, k - 1)[k - 1]
    selected = candidates[values <= boundary]
    return selected[np.lexsort((selected, distances[selected]))[:k]]


def cross_trial_neighbors(cube, labels, grid, k):
    """Exclude the complete query trial for both retrieval and purity."""
    n, t, _ = cube.shape
    flat = cube.reshape(-1, 2)
    trial = np.repeat(np.arange(n), t)
    direction = np.repeat(labels, t)
    distance = squareform(pdist(flat))
    # Mask every sample from the same trial, including non-adjacent time points.
    for i in range(n):
        distance[i * t:(i + 1) * t, i * t:(i + 1) * t] = np.inf
    direction_candidates = {d: np.flatnonzero(direction == d) for d in np.unique(labels)}
    time_neighbors = np.empty((len(flat), k), int)
    direction_neighbors = np.empty_like(time_neighbors)
    all_ids = np.arange(len(flat))
    for i in range(len(flat)):
        candidates = all_ids[trial != trial[i]]
        direction_neighbors[i] = nearest_stable(distance[i], candidates, k)
        candidates = direction_candidates[direction[i]]
        candidates = candidates[trial[candidates] != trial[i]]
        time_neighbors[i] = nearest_stable(distance[i], candidates, k)
    predictions = np.median(grid[time_neighbors % t], axis=1)
    errors = np.abs(predictions - np.tile(grid, n)).reshape(n, t)
    purity = (direction[direction_neighbors] == direction[:, None]).mean(axis=1).reshape(n, t)
    points = [
        dict(
            trial_index=i,
            direction=int(labels[i]),
            time_index=int(time),
            predicted_time=float(predictions[i * t + j]),
            absolute_time_error_ms=float(errors[i, j]),
            cross_trial_direction_purity=float(purity[i, j]),
        )
        for i in range(n)
        for j, time in enumerate(grid)
    ]
    adjacency = np.zeros((n, n))
    np.add.at(adjacency, (np.repeat(trial, k), trial[direction_neighbors].ravel()), 1 / (t * k))
    assert np.allclose(adjacency.sum(axis=1), 1) and np.all(adjacency.diagonal() == 0)
    assert not np.any(trial[time_neighbors] == trial[:, None])
    assert not np.any(trial[direction_neighbors] == trial[:, None])
    return errors.mean(axis=1), purity.mean(axis=1), points, time_neighbors, direction_neighbors, adjacency


def label_permutation_control(adjacency, labels, repeats=500, seed=20261113):
    """Keep the neighbor graph fixed; permute complete-trial direction labels."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=8)
    scores = []
    for i in range(repeats):
        perm = rng.permutation(labels)
        trial_purity = np.sum(adjacency * (perm[:, None] == perm[None, :]), axis=1)
        value = float(np.sum(trial_purity / (8 * counts[perm])))
        scores.append(dict(permutation=i, purity=value))
    return (
        dict(
            null_mean=float(np.mean([r['purity'] for r in scores])),
            null_sd=float(np.std([r['purity'] for r in scores], ddof=1)),
        ),
        scores,
    )


def behavior_variation(cube, hand, labels, grid):
    """Use every unordered pair of distinct trials in each direction/time cell."""
    rows = []
    for d in range(8):
        ids = np.flatnonzero(labels == d)
        if len(ids) < 3:
            raise ValueError('At least three trials per direction are needed for variation geometry')
        for j, t in enumerate(grid):
            a = pdist(cube[ids, j])
            b = pdist(hand[ids, j])
            rows.append(dict(direction=d, time_index=int(t), trials=len(ids), pairs=len(a), spearman=correlation(a, b, True)))

    def average(post):
        means = []
        for d in range(8):
            valid = [
                r['spearman']
                for r in rows
                if r['direction'] == d and (not post or r['time_index'] >= 100) and r['spearman'] is not None
            ]
            if valid:
                means.append(np.mean(valid))
        return float(np.mean(means)) if means else None

    return dict(value=average(False), post_onset=average(True), valid_cells=sum(r['spearman'] is not None for r in rows)), rows


def run_controls(args):
    base = args.output or args.results / 'figures/calc'
    base_protocol = json.loads((base / 'protocol.json').read_text())
    if base_protocol.get('seeds') != [123, 456, 789] or base_protocol.get('status') != 'complete':
        raise ValueError('Complete seed-123/456/789 base analysis required')
    out = base / 'additional_controls'
    out.mkdir(exist_ok=True)
    per_trial = []
    per_seed = []
    all_points = []
    all_lags = []
    lag_seed = []
    cells = []
    null_rows = []
    controls = []
    inputs = []
    constant_mae = None
    for seed in base_protocol['seeds']:
        folder = base / 'seeds' / f'seed_{seed}'
        protocol = json.loads((folder / 'protocol.json').read_text())
        if sha256(folder / 'protocol.json') != base_protocol['child_protocol_sha256'][str(seed)]:
            raise ValueError('Changed child protocol')
        if sha256(folder / 'aligned_data.npz') != protocol['output_sha256']['aligned_data.npz']:
            raise ValueError('Changed aligned data')
        for source in protocol['sources']:
            path = Path(source['source'])
            if sha256(path / 'embedding.npz') != source['embedding_sha256'] or sha256(path / 'manifest.json') != source['manifest_sha256']:
                raise ValueError(f'Changed source: {path}')
        inputs.append(dict(
            seed=seed,
            aligned_data_sha256=sha256(folder / 'aligned_data.npz'),
            protocol_sha256=sha256(folder / 'protocol.json'),
        ))
        neighbor_arrays = {}
        with np.load(folder / 'aligned_data.npz', allow_pickle=False) as data:
            grid = data['grid']
            constant_mae = float(np.mean(np.abs(grid - np.median(grid))))
            for c in CONDITIONS:
                labels = data[f'{c}__labels']
                hand = data[f'{c}__hand']
                selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
                for m in selected_methods:
                    print(f'Additional controls: {seed}/{c}/{m}', flush=True)
                    cube = data[f'{c}__{m}']
                    add = lambda rows: [dict(seed=seed, condition=c, method=m, **r) for r in rows]
                    rows = []
                    for i, (x, h) in enumerate(zip(cube, hand)):
                        rows.append(dict(trial_index=i, direction=int(labels[i]), partial_behavior_rsa=partial_rsa(x, h, grid)))
                        all_lags.extend(add([dict(trial_index=i, direction=int(labels[i]), **r) for r in fixed_lag_rsa(x, h, grid)]))
                    error, purity, points, tn, dn, adj = cross_trial_neighbors(cube, labels, grid, args.k)
                    all_points.extend(add(points))
                    neighbor_arrays[f'{c}__{m}__time'] = tn
                    neighbor_arrays[f'{c}__{m}__direction'] = dn
                    for i, r in enumerate(rows):
                        r.update(cross_trial_time_mae_ms=float(error[i]), cross_trial_direction_purity=float(purity[i]))
                    per_trial.extend(add(rows))
                    variation, cell = behavior_variation(cube, hand, labels, grid)
                    cells.extend(add(cell))
                    for metric in CONTROL_FIELDS:
                        value = (
                            variation['value']
                            if metric == 'behavior_variation_spearman'
                            else balanced_mean([np.nan if r[metric] is None else r[metric] for r in rows], labels)
                        )
                        per_seed.append(dict(seed=seed, condition=c, method=m, metric=metric, value=value))
                    null, permutations = label_permutation_control(adj, labels, args.permutations)
                    null_rows.extend(add(permutations))
                    controls.append(dict(
                        seed=seed,
                        condition=c,
                        method=m,
                        constant_time_mae_ms=constant_mae,
                        observed_time_mae_ms=balanced_mean(error, labels),
                        observed_cross_trial_purity=balanced_mean(purity, labels),
                        **null,
                        purity_minus_null=balanced_mean(purity, labels) - null['null_mean'],
                        variation_post_onset=variation['post_onset'],
                        variation_valid_cells=variation['valid_cells'],
                    ))
                    for lag in LAGS_MS:
                        values = [r for r in all_lags if r['seed'] == seed and r['condition'] == c and r['method'] == m and r['lag_ms'] == lag]
                        val = balanced_mean([np.nan if r['pearson'] is None else r['pearson'] for r in values], labels)
                        lag_seed.append(dict(seed=seed, condition=c, method=m, lag_ms=lag, value=val))
        np.savez_compressed(out / f'neighbors_seed_{seed}.npz', grid=grid, k=args.k, **neighbor_arrays)
    joint = combine_seed_records(per_seed, ('condition', 'method', 'metric'))
    lag_joint = combine_seed_records(lag_seed, ('condition', 'method', 'lag_ms'))
    files = {
        'per_trial.csv': per_trial,
        'per_seed_summary.csv': per_seed,
        'joint_summary.csv': joint,
        'point_retrieval.csv': all_points,
        'fixed_lag_per_trial.csv': all_lags,
        'fixed_lag_summary.csv': lag_joint,
        'variation_per_direction_time.csv': cells,
        'direction_label_permutations.csv': null_rows,
        'controls_per_seed.csv': controls,
    }
    for name, rows in files.items():
        write_csv(out / name, rows)
    lines = [
        '# Individual Trials: Four Additional Control Evaluations',
        '',
        'Computed separately for seeds 123, 456, and 789, then summarized as equal-weighted mean ± sample SD across seeds. Uses all 193 Active and 171 Passive trials without counting the same trial across three seeds as independent samples.',
        '',
        '| Condition | Method | Time-Controlled RSA↑ | Cross-Trial Time MAE (ms)↓ | Synchronous Behavior Variation ρ↑ | Cross-Trial Direction Purity↑ |',
        '|---|---|---:|---:|---:|---:|',
    ]
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for c in CONDITIONS:
        for m in selected_methods:
            values = [next(r for r in joint if r['condition'] == c and r['method'] == m and r['metric'] == metric) for metric in CONTROL_FIELDS]
            lines.append(
                '| ' + c + ' | ' + DISPLAY[m] + ' | '
                + ' | '.join(f'{r["value"]:.4f} ± {r["seed_sd"]:.4f}' if r['value'] is not None and r['seed_sd'] is not None else 'NA' for r in values)
                + ' |'
            )
    lines += [
        '',
        f'- Constant-prediction grid median-time baseline MAE = {constant_mae:.4f} ms (`controls_per_seed.csv`).',
        '',
        '[Per-trial scores](per_trial.csv) · [Per-seed scores](per_seed_summary.csv) · [Joint scores](joint_summary.csv)',
        '[Point retrieval results](point_retrieval.csv) · [Direction/time variation correlation](variation_per_direction_time.csv) · [Fixed-lag scores](fixed_lag_per_trial.csv)',
        '[Permutation controls](direction_label_permutations.csv) · [Baselines and valid counts](controls_per_seed.csv) · [Protocol](protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py individual-metrics --additional-controls-only`.',
        '',
    ]
    (out / 'analysis.md').write_text('\n'.join(lines))
    protocol = dict(
        status='complete',
        seeds=base_protocol['seeds'],
        primary_metrics=list(CONTROL_FIELDS),
        k=args.k,
        fixed_lags_ms=list(LAGS_MS),
        permutations=args.permutations,
        permutation_rng_seed=20261113,
        aggregation='trial scores direction-balanced within seed, then equal-seed mean and sample SD; variation is a group statistic',
        partial_rsa='linear time-distance control with intercept; no nonlinear removal claim',
        neighbor_exclusion='exclude entire query trial; time retrieval additionally conditions on true direction',
        source_inputs=inputs,
        no_training=True,
        no_decoding=True,
        no_speed_metric=True,
        no_high_dimensional_comparison=True,
        implementation_sha256=sha256(Path(__file__)),
        runner_sha256=sha256(Path(__file__)),
    )
    protocol['output_sha256'] = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.csv', '.npz')}
    write_json(out / 'protocol.json', protocol)
    report = base / 'analysis.md'
    text = report.read_text() if report.exists() else ''
    marker = '## Four Additional Control Evaluations'
    if marker not in text:
        report.write_text(text + '\n' + marker + '\n\n[Joint results and definitions](additional_controls/analysis.md) · [Joint CSV](additional_controls/joint_summary.csv)\n')
    print(f'Four controls complete: {out}', flush=True)


SEED_CONSISTENCY_METRICS = ('affine_r2', 'procrustes_nrmse')


def direction_weights(labels, steps):
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    weight = {int(d): 1 / (len(unique) * int(n) * steps) for d, n in zip(unique, counts)}
    return np.repeat([weight[int(d)] for d in labels], steps)


def make_trial_folds(labels, n_splits=5, random_state=123):
    _, counts = np.unique(labels, return_counts=True)
    if not isinstance(n_splits, int) or n_splits < 2 or min(counts) < n_splits:
        raise ValueError('Every direction must have at least one trial per fold')
    fold = np.full(len(labels), -1, int)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for number, (_, test) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        fold[test] = number
    if np.any(fold < 0):
        raise ValueError('Incomplete trial fold assignment')
    return fold


def fit_mapping(x, y, weights, kind):
    """Fit one global map using training points only; row-vector convention."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.asarray(weights, float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 2 or w.shape != (len(x),):
        raise ValueError('Expected paired 2D points and one weight per point')
    if kind not in ('affine', 'procrustes'):
        raise ValueError('Mapping kind must be affine or procrustes')
    return fit_linear_alignment(x, y, kind=kind, weights=w, allow_collapsed=False)


def evaluate_prediction(target, prediction, labels):
    target = np.asarray(target, float)
    prediction = np.asarray(prediction, float)
    if target.shape != prediction.shape or target.ndim != 3 or target.shape[2] != 2:
        raise ValueError('Expected paired trial x time x 2 coordinates')
    weights = direction_weights(labels, target.shape[1])
    flat = target.reshape(-1, 2)
    center = np.sum(weights[:, None] * flat, axis=0)
    variance = float(np.sum(weights[:, None] * (flat - center) ** 2))
    if variance <= 0:
        raise ValueError('Collapsed target layout')
    error = np.sum((prediction - target) ** 2, axis=2)
    sse = float(np.dot(weights, error.ravel()))
    return dict(r2=1 - sse / variance, nrmse=float(np.sqrt(sse / variance)), target_variance=variance, mean_squared_error=sse)


def evaluate_seed_pair(source, target, labels, folds):
    n, t, _ = source.shape
    if source.shape != target.shape or n != len(labels) or n != len(folds):
        raise ValueError('Unmatched trials')
    affine = np.full_like(target, np.nan, dtype=float)
    procrustes = np.full_like(target, np.nan, dtype=float)
    models = []
    fold_scores = []
    for fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        if not len(train) or not len(test):
            raise ValueError('Empty train/test trial set')
        weights = direction_weights(labels[train], t)
        record = dict(fold=int(fold), train_trials=len(train), test_trials=len(test))
        for kind, prediction in (('affine', affine), ('procrustes', procrustes)):
            fit = fit_mapping(source[train].reshape(-1, 2), target[train].reshape(-1, 2), weights, kind)
            prediction[test] = source[test] @ fit['matrix'] + fit['offset']
            scores = evaluate_prediction(target[test], prediction[test], labels[test])
            record[kind + '_r2'] = scores['r2']
            record[kind + '_nrmse'] = scores['nrmse']
            models.append(dict(
                fold=int(fold),
                kind=kind,
                scale=fit['scale'],
                reflection=fit['reflection'],
                m00=float(fit['matrix'][0, 0]),
                m01=float(fit['matrix'][0, 1]),
                m10=float(fit['matrix'][1, 0]),
                m11=float(fit['matrix'][1, 1]),
                b0=float(fit['offset'][0]),
                b1=float(fit['offset'][1]),
            ))
        fold_scores.append(record)
    if not np.isfinite(affine).all() or not np.isfinite(procrustes).all():
        raise ValueError('Incomplete OOF predictions')
    a = evaluate_prediction(target, affine, labels)
    p = evaluate_prediction(target, procrustes, labels)
    pair = dict(affine_r2=a['r2'], procrustes_nrmse=p['nrmse'], target_variance=a['target_variance'], trials=n, time_points=t)
    trial_rows = [
        dict(
            trial_index=i,
            direction=int(labels[i]),
            fold=int(folds[i]),
            affine_normalized_mse=float(np.mean(np.sum((affine[i] - target[i]) ** 2, axis=1)) / a['target_variance']),
            procrustes_normalized_mse=float(np.mean(np.sum((procrustes[i] - target[i]) ** 2, axis=1)) / p['target_variance']),
        )
        for i in range(n)
    ]
    return pair, fold_scores, models, trial_rows, affine, procrustes


def summarize_pairs(pairs, *, methods=METHODS):
    rows = []
    for c in CONDITIONS:
        for m in methods:
            group = [r for r in pairs if r['condition'] == c and r['method'] == m]
            if len(group) != 6:
                raise ValueError('Six directed seed pairs required')
            for metric in SEED_CONSISTENCY_METRICS:
                values = [r[metric] for r in group]
                rows.append(dict(
                    condition=c,
                    method=m,
                    metric=metric,
                    value=float(np.mean(values)),
                    pair_sd=float(np.std(values, ddof=1)),
                    pair_min=min(values),
                    pair_max=max(values),
                    directed_pairs=6,
                ))
    return rows


def run_consistency(args):
    base = args.output or args.results / 'figures/calc'
    parent = json.loads((base / 'protocol.json').read_text())
    if parent.get('status') != 'complete' or parent.get('seeds') != list(SEEDS):
        raise ValueError('Completed three-seed base analysis required')
    out = base / 'seed_consistency'
    out.mkdir(exist_ok=True)
    cubes = {}
    labels = {}
    grid = None
    inputs = []
    for seed in SEEDS:
        folder = base / 'seeds' / f'seed_{seed}'
        protocol = json.loads((folder / 'protocol.json').read_text())
        if sha256(folder / 'protocol.json') != parent['child_protocol_sha256'][str(seed)]:
            raise ValueError('Changed child protocol')
        if sha256(folder / 'aligned_data.npz') != protocol['output_sha256']['aligned_data.npz']:
            raise ValueError('Changed aligned data')
        for source in protocol['sources']:
            source_folder = Path(source['source'])
            if sha256(source_folder / 'embedding.npz') != source['embedding_sha256'] or sha256(source_folder / 'manifest.json') != source['manifest_sha256']:
                raise ValueError(f'Changed native source: {source_folder}')
        inputs.append(dict(
            seed=seed,
            protocol_sha256=sha256(folder / 'protocol.json'),
            aligned_sha256=sha256(folder / 'aligned_data.npz'),
        ))
        with np.load(folder / 'aligned_data.npz', allow_pickle=False) as z:
            if grid is None:
                grid = z['grid'].copy()
            elif not np.array_equal(grid, z['grid']):
                raise ValueError('Seed time supports differ')
            for c in CONDITIONS:
                if c not in labels:
                    labels[c] = z[f'{c}__labels'].copy()
                elif not np.array_equal(labels[c], z[f'{c}__labels']):
                    raise ValueError('Seed trial identities/directions differ')
                selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
                for m in selected_methods:
                    x = z[f'{c}__{m}'].copy()
                    if x.shape != (len(labels[c]), len(grid), 2) or not np.isfinite(x).all():
                        raise ValueError('Expected matched 2D trial paths')
                    cubes[seed, c, m] = x
    folds = {c: make_trial_folds(labels[c], args.consistency_folds, args.cv_seed) for c in CONDITIONS}
    split_rows = [dict(condition=c, trial_index=i, direction=int(labels[c][i]), fold=int(f)) for c in CONDITIONS for i, f in enumerate(folds[c])]
    pairs = []
    fold_rows = []
    maps = []
    trial_rows = []
    prediction_arrays = {}
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for c in CONDITIONS:
        for m in selected_methods:
            print(f'Seed consistency: {c}/{m}', flush=True)
            for source, target in permutations(SEEDS, 2):
                identity = dict(condition=c, method=m, source_seed=source, target_seed=target)
                pair, fold_scores, models, trials, affine, procrustes = evaluate_seed_pair(
                    cubes[source, c, m], cubes[target, c, m], labels[c], folds[c]
                )
                pairs.append(dict(identity, **pair))
                fold_rows.extend(dict(identity, **r) for r in fold_scores)
                maps.extend(dict(identity, **r) for r in models)
                trial_rows.extend(dict(identity, **r) for r in trials)
                prefix = f'{c}__{m}__{source}_to_{target}'
                prediction_arrays[prefix + '__affine'] = affine
                prediction_arrays[prefix + '__procrustes'] = procrustes
    summary = summarize_pairs(pairs, methods=selected_methods)
    files = {
        'summary.csv': summary,
        'directed_pairs.csv': pairs,
        'fold_scores.csv': fold_rows,
        'fitted_maps.csv': maps,
        'per_trial_errors.csv': trial_rows,
        'trial_folds.csv': split_rows,
    }
    for name, rows in files.items():
        write_csv(out / name, rows)
    np.savez_compressed(out / 'oof_predictions.npz', grid=grid, **prediction_arrays)
    lines = [
        '# Across-Seed 2D Representation Consistency: Linear R² and Global Procrustes',
        '',
        f'Uses matched trial/time 2D coordinates across seeds 123, 456, and 789; Active and Passive are evaluated separately with all six directed seed mappings retained. Each mapping uses the same {args.consistency_folds}-fold direction-stratified complete-trial split, fitting transformations on training trials only and predicting held-out trials.',
        '',
        '| Condition | Method | Held-Out Trial Linear R²↑ | Global Procrustes NRMSE↓ |',
        '|---|---|---:|---:|',
    ]
    for c in CONDITIONS:
        for m in selected_methods:
            values = [next(r for r in summary if (r['condition'], r['method'], r['metric']) == (c, m, k)) for k in SEED_CONSISTENCY_METRICS]
            lines.append('| ' + c + ' | ' + DISPLAY[m] + ' | ' + ' | '.join(f'{r["value"]:.4f} ± {r["pair_sd"]:.4f}' for r in values) + ' |')
    lines += [
        '',
        '[Summary](summary.csv) · [All directed seed pairs](directed_pairs.csv) · [Per-fold scores](fold_scores.csv)',
        '[Global transformation parameters](fitted_maps.csv) · [Per-trial normalized squared error](per_trial_errors.csv) · [Trial folds](trial_folds.csv) · [Protocol](protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py individual-metrics --seed-consistency-only`.',
        '',
    ]
    (out / 'analysis.md').write_text('\n'.join(lines))
    protocol = dict(
        status='complete',
        seeds=list(SEEDS),
        methods=list(selected_methods),
        conditions=list(CONDITIONS),
        folds=args.consistency_folds,
        cv_seed=args.cv_seed,
        stratification='trial direction',
        group_unit='whole trial',
        fold_assignment_shared_across_all_maps_and_methods=True,
        fit='training trials only',
        weighting='direction-balanced, uniform trials within direction, uniform times within trial',
        affine='unregularized least squares with intercept',
        procrustes='one global translation, rotation/reflection, uniform nonnegative scale per training fold',
        normalization='direction-weighted target variance of all out-of-fold evaluation points',
        uncertainty='SD across six dependent directed mappings; descriptive, not independent repeats or a CI',
        representation_models_fit_on_all_trials=True,
        no_representation_training=True,
        no_high_dimensional_comparison=True,
        no_behavior_decoding=True,
        source_inputs=inputs,
        grid=grid.tolist(),
        implementation_sha256=sha256(Path(__file__)),
        runner_sha256=sha256(Path(__file__)),
    )
    protocol['output_sha256'] = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.csv', '.npz')}
    write_json(out / 'protocol.json', protocol)
    report = base / 'analysis.md'
    text = report.read_text() if report.exists() else ''
    marker = '## Across-Seed Linear and Global Procrustes Consistency'
    if marker not in text:
        report.write_text(text + '\n' + marker + '\n\n[Full results and definitions](seed_consistency/analysis.md) · [Six directed mappings](seed_consistency/directed_pairs.csv)\n')
    print(f'Seed consistency complete: {out}', flush=True)


NATIVE_METHODS = ('geotrinity', 'cebra', 'marble', 'bcne')
NATIVE_DISPLAY = dict(geotrinity='GeoTrinity (latent)', cebra='CEBRA (pre-output)', marble='MARBLE (pre-output)', bcne='BCNE (pre-output)')


def load_full(root, data_root, method, condition, seed):
    folder = root / method / 'individual_trials' / condition / f'seed_{seed}'
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (manifest.get('status') != 'complete' or manifest.get('method') != method
            or manifest.get('branch') != 'individual_trials' or manifest.get('condition') != condition
            or manifest.get('seed') != seed):
        raise ValueError(f'Invalid full-data identity: {folder}')
    if sha256(folder / 'embedding.npz') != manifest['embedding_sha256']:
        raise ValueError('Changed full-data embedding')
    labels = np.load(data_root / f'label_{condition}_ang.npy', allow_pickle=False).reshape(-1).astype(int)
    hand = np.load(data_root / f'label_{condition}_pos.npy', allow_pickle=False).reshape(len(labels), 600, 2)[:, GRID]
    for key, name in (('spikes_sha256', f'spike_{condition}.npy'), ('labels_sha256', f'label_{condition}_ang.npy')):
        if manifest['data'].get(key) != sha256(data_root / name):
            raise ValueError(f'Changed raw data: {folder}')
    if method != 'geotrinity':
        target = folder / 'latent_features.npz'
        meta = json.loads((folder / 'latent_features.json').read_text())
        if (meta.get('status') != 'complete' or not meta.get('no_training')
                or not meta.get('no_default_parameter_change') or meta.get('inference_device') not in ('cuda', 'cpu')
                or meta.get('scope') != 'full_data_individual_trials'
                or meta.get('sha256') != sha256(target)
                or meta.get('signature', {}).get('embedding_sha256') != manifest['embedding_sha256']
                or meta['signature'].get('model_files') != manifest['model_files']):
            raise ValueError(f'Changed original hidden features: {folder}')
        for name, digest in meta['signature']['model_files'].items():
            if sha256(folder / name) != digest:
                raise ValueError(f'Changed model: {folder / name}')
        coordinate = 'latent'
    else:
        target = folder / 'embedding.npz'
        coordinate = 'latent'
    with np.load(target, allow_pickle=False) as bundle:
        x = np.asarray(bundle[coordinate], dtype=float)
        if x.ndim != 2 or x.shape[1] <= 3 or not np.isfinite(x).all():
            raise ValueError('Native high-dimensional coordinates required; 2D layouts are not substituted')
        cube = aligned_trials(x, bundle['trial_index'], bundle['time_index'], bundle['direction'], labels, GRID, dimensions=x.shape[1])
    source = dict(
        method=method,
        condition=condition,
        seed=seed,
        dimensions=x.shape[1],
        coordinate=coordinate,
        source=str(target),
        sha256=sha256(target),
        manifest_sha256=sha256(folder / 'manifest.json'),
        positions_sha256=sha256(data_root / f'label_{condition}_pos.npy'),
        trials=len(labels),
        native_rows=len(x),
        fit_implementation_sha256=manifest.get('implementation_sha256'),
        config=manifest.get('config', manifest.get('parameters')),
        layer_definition=meta if method != 'geotrinity' else {'layer': 'saved encoder latent', 'no_training': True},
    )
    return folder, cube, hand, labels, source


def evaluate_geometry(cube, hand, labels):
    """All trials contribute to descriptive structure; no decoder is constructed."""
    radius, q, center = radial_progress(cube, labels, GRID)
    target, hq, hand_center = radial_progress(hand, labels, GRID)
    radial_scores = evaluate_radial_behavior_correlation(cube, hand, labels, embedding_center=center, behavior_center=hand_center)
    partition, global_metrics = partition_metrics(cube, labels, 10)
    raw_scatter = {key: global_metrics.pop(key) for key in ('between_scatter', 'within_scatter')}
    n, t, dim = cube.shape
    flat = cube.reshape(-1, dim)
    dist = squareform(pdist(flat))
    all_ids = np.arange(n * t)
    trial_ids = np.repeat(np.arange(n), t)
    point_directions = np.repeat(labels, t)
    purity = []
    for i in range(n * t):
        candidates = all_ids[trial_ids != trial_ids[i]]
        nearest = nearest_stable(dist[i], candidates, 10)
        purity.append(float(np.mean(point_directions[nearest] == point_directions[i])))
    cross_purity = np.asarray(purity).reshape(n, t).mean(axis=1)
    rows = []
    curves = []
    for i, (z, h) in enumerate(zip(cube, hand)):
        a = pdist(z)
        b = pdist(h)
        distance_scale = float(np.dot(a, b) / np.dot(a, a)) if np.dot(a, a) > 0 else None
        zero = radial_scores['per_trial'][i]['hand_radius_pearson']
        control = [correlation(radius[i], np.roll(target[i], s)) for s in (-6, -5, -4, 4, 5, 6)]
        time_rsa = correlation(pdist(GRID[:, None]), b)
        rsa = correlation(a, b)
        valid = np.isfinite(q[i]).all() and np.isfinite(hq[i]).all()
        row = dict(
            trial_index=i,
            direction=int(labels[i]),
            hand_radius_pearson=zero,
            radial_profile_nrmse=float(np.sqrt(np.mean((q[i] - hq[i]) ** 2))) if valid else None,
            radial_shift_delta=zero - float(np.mean(control)) if zero is not None and all(v is not None for v in control) else None,
            behavior_rsa_pearson=rsa,
            behavior_rsa_spearman=correlation(a, b, True),
            behavior_distance_nrmse=float(np.linalg.norm(distance_scale * a - b) / np.linalg.norm(b))
            if distance_scale is not None and np.linalg.norm(b) > 0
            else None,
            time_only_behavior_rsa=time_rsa,
            behavior_rsa_time_gain=rsa - time_rsa if rsa is not None and time_rsa is not None else None,
            partial_behavior_rsa=partial_rsa(z, h, GRID),
            cross_trial_direction_purity=float(cross_purity[i]),
            **temporal_metrics(z, GRID, 10),
            **partition[i],
        )
        rows.append(row)
        curves.extend(
            dict(
                trial_index=i,
                direction=int(labels[i]),
                time_index=int(time),
                normalized_progress=float(q[i, j]) if np.isfinite(q[i, j]) else None,
                hand_normalized_progress=float(hq[i, j]) if np.isfinite(hq[i, j]) else None,
            )
            for j, time in enumerate(GRID)
        )
    relation, pairs, direction_pairs, times = trajectory_relations(cube, hand, labels, GRID)
    global_metrics.update(relation)
    variation, variation_rows = behavior_variation(cube, hand, labels, GRID)
    global_metrics.update(behavior_variation_spearman=variation['value'], behavior_variation_post=variation['post_onset'])
    scores = []
    for metric in rows[0]:
        if metric in ('trial_index', 'direction'):
            continue
        groups = [[r[metric] for r in rows if r['direction'] == d and r[metric] is not None] for d in range(8)]
        scores.append(dict(
            metric=metric,
            value=float(np.mean([np.mean(v) for v in groups])) if all(groups) else None,
            valid_directions=sum(bool(v) for v in groups),
        ))
    scores.extend(dict(metric=k, value=v, valid_directions=8) for k, v in global_metrics.items())
    return (
        scores,
        rows,
        direction_pairs,
        curves,
        times,
        variation_rows,
        dict(embedding_center=center.tolist(), hand_center=hand_center.tolist(), raw_scatter_diagnostics=raw_scatter),
    )


def main_native_structure(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=('all', *NATIVE_METHODS),
        default=['geotrinity'],
        help='Methods to evaluate (default: geotrinity; use "all" for full baseline comparison).',
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[123, 456, 789])
    parser.add_argument('--available-only', action='store_true', help='Explicitly report missing algorithms; never replace missing latent with 2D')
    parser.add_argument('--skip-complete', action='store_true')
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, NATIVE_METHODS)
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    sources, missing, ready = [], [], []
    for method in args.methods:
        errors = []
        for condition in ('active', 'passive'):
            for seed in args.seeds:
                try:
                    _, _, _, _, source = load_full(args.results, args.data_root, method, condition, seed)
                    sources.append(source)
                except FileNotFoundError as error:
                    errors.append(dict(method=method, condition=condition, seed=seed, reason=str(error)))
        if errors:
            missing.extend(errors)
        else:
            ready.append(method)
    write_json(
        out / 'latent_inventory.json',
        dict(requested=args.methods, ready=ready, missing=missing, sources=sources, no_decoding=True, no_pca=True),
    )
    if missing and not args.available_only:
        raise FileNotFoundError(f'Missing full-data high-dimensional exports; see {out / "latent_inventory.json"}')
    all_scores, all_cross = [], []
    for method in ready:
        for seed in args.seeds:
            pair_data, radial_data = {}, {}
            for condition in ('active', 'passive'):
                folder, cube, hand, labels, source = load_full(args.results, args.data_root, method, condition, seed)
                target = folder / 'latent_structure'
                target.mkdir(exist_ok=True)
                signature = dict(
                    source=source,
                    implementation_sha256=sha256(Path(__file__)),
                    metric_implementation_sha256=sha256(Path(__file__)),
                    control_implementation_sha256=sha256(Path(__file__)),
                )
                protocol = target / 'protocol.json'
                cached = False
                if args.skip_complete and protocol.is_file():
                    record = json.loads(protocol.read_text())
                    if record.get('status') == 'complete' and record.get('signature') == signature:
                        if any(sha256(target / name) != digest for name, digest in record['files_sha256'].items()):
                            raise ValueError('Changed structure output')

                        def read(name):
                            with (target / name).open() as stream:
                                items = list(csv.DictReader(stream))
                            for r in items:
                                for k, v in r.items():
                                    if v == '':
                                        r[k] = None
                                    else:
                                        try:
                                            r[k] = float(v)
                                        except ValueError:
                                            pass
                            return items

                        scores = read('summary.csv')
                        direction_pairs = read('direction_pairs.csv')
                        curves = read('radial_per_time.csv')
                        cached = True
                if not cached:
                    scores, trial_rows, direction_pairs, curves, times, variation, centers = evaluate_geometry(cube, hand, labels)
                    for name, items in (
                        ('summary.csv', scores),
                        ('per_trial.csv', trial_rows),
                        ('direction_pairs.csv', direction_pairs),
                        ('radial_per_time.csv', curves),
                        ('direction_geometry_per_time.csv', times),
                        ('behavior_variation.csv', variation),
                    ):
                        write_csv(target / name, items)
                    write_json(protocol, dict(
                        status='complete',
                        signature=signature,
                        scope='full_data_individual_trials',
                        no_decoding=True,
                        no_train_test_split=True,
                        no_pca=True,
                        grid=GRID.tolist(),
                        centers=centers,
                        files_sha256={p.name: sha256(p) for p in target.iterdir() if p.suffix == '.csv'},
                    ))
                info = dict(method=method, condition=condition, seed=seed, dimensions=source['dimensions'])
                all_scores.extend(dict(info, **r) for r in scores)
                pair_data[condition] = direction_pairs
                radial_data[condition] = curves
                print(f'Completed full-data latent structure: {method}/{condition}/seed_{seed}', flush=True)
            cross, _, _ = cross_condition(
                [dict(method=method, condition=c, **r) for c, items in pair_data.items() for r in items],
                [dict(method=method, condition=c, **r) for c, items in radial_data.items() for r in items],
                methods=(method,),
            )
            all_cross.extend(
                dict(seed=seed, method=method, metric=field, value=cross[0][field])
                for field in ('relation_change_rmse', 'relation_change_spearman', 'radial_change_nrmse')
            )
    if not all_scores:
        raise ValueError('No complete full-data latent algorithm is available')
    write_csv(out / 'latent_per_seed_summary.csv', all_scores)
    summary = combine_seed_records(all_scores, ('method', 'condition', 'dimensions', 'metric'))
    write_csv(out / 'latent_joint_summary.csv', summary)
    write_csv(out / 'latent_per_seed_cross_condition.csv', all_cross)
    cross_summary = combine_seed_records(all_cross, ('method', 'metric'))
    write_csv(out / 'latent_joint_cross_condition.csv', cross_summary)
    lines = [
        '# Full-Data Individual Trials: Native Hidden-Space Structure Comparison',
        '',
        'Uses full-data `individual_trials` models and all raw trials only; does not read eval runs, split train/test, train or evaluate decoders, or add PCA.',
        '',
        'Requested: ' + ', '.join(args.methods) + '; available complete methods: ' + ', '.join(ready) + '.',
        'Shared raw time grid is 10, 30, ..., 570; all 193 Active and 171 Passive trials are retained at uniform temporal resolution without pre-averaging trajectories.',
        'All methods use their default trained models: GeoTrinity uses saved encoder latents, and CEBRA/MARBLE/BCNE use hidden-layer activations prior to the output projection.',
        '',
        '|Condition|Method|Dimensions|Metric|Mean|Seed SD|Valid Seeds|',
        '|---|---|---:|---|---:|---:|---:|',
    ]
    for row in summary:
        fmt = lambda v: 'NA' if v is None else f'{v:.4f}'
        lines.append(
            f'|{row["condition"]}|{NATIVE_DISPLAY[row["method"]]}|{row["dimensions"]}|{row["metric"]}|{fmt(row["value"])}|{fmt(row["seed_sd"])}|{row["valid_seeds"]}|'
        )
    if missing:
        lines += [
            '',
            '## Missing High-Dimensional Outputs',
            *['- ' + r['method'] + '/' + r['condition'] + '/seed_' + str(r['seed']) for r in missing],
            'Neither 2D outputs nor newly trained 128D outputs substitute for the original model hidden layers. Once installed, run `baselines/monkey/run_<method>.py --export-full-data-hidden` (or `bash baselines/monkey/run_all.sh --mode export-hidden`) to extract activations from existing models.',
        ]
    lines += ['', 'Per-model CSVs are stored under `latent_structure/` in each full-data model directory; full provenance and hashes are in `latent_inventory.json`.', '']
    (out / 'latent_analysis.md').write_text('\n'.join(lines))
    write_json(out / 'latent_protocol.json', dict(
        status='partial' if missing else 'complete',
        requested=args.methods,
        methods=ready,
        seeds=args.seeds,
        scope='full_data_individual_trials',
        no_decoding=True,
        no_train_test_split=True,
        no_pca=True,
        no_training=True,
        no_default_parameter_change=True,
        missing=missing,
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
    ))

# =============================================================================
# Held-Out Eval, Decoding, Dynamics, and Point-Cloud Metrics
# =============================================================================

"""Held-out/full decoding, direction means, S9 readouts, and Eval geometry/dynamics/point-cloud metrics for Monkey."""
import argparse
import csv
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, silhouette_samples
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from types import SimpleNamespace
from itertools import product
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_samples
from scipy.spatial.distance import cdist, pdist
from scipy.ndimage import gaussian_filter

from geotrinity.report.evaluation import knn_behavior_predictions
from geotrinity.report.evaluation import knn_prefix_predictions
from geotrinity.report.evaluation import circular_angular_mae
from geotrinity.report.evaluation import (
    evaluate_neighborhood_preservation,
    lag_shifted_distance_rsa,
    position_error_metrics,
)

EVAL_METHODS = ('geotrinity', 'cebra', 'marble', 'bcne')


def _add_methods_arg(parser, choices=PLOT_METHODS):
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=('all', *choices),
        default=['geotrinity'],
        help='Methods to evaluate (default: geotrinity; use "all" for full baseline comparison).',
    )
LATENT_DISPLAY = dict(geotrinity='GeoTrinity (latent)', cebra='CEBRA (behavior)', marble='MARBLE', bcne='BCNE (pre-output)')


def load_run(root, data_root, method, condition, seed, *, space='native'):
    folder = root / method / 'individual_trials/eval' / condition / f'seed_{seed}'
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (manifest.get('method') != method or manifest.get('seed') != seed or manifest.get('condition') != condition
            or (manifest.get('status') != 'complete' if method == 'geotrinity' else manifest.get('representation_status') != 'complete')):
        raise ValueError(f'Invalid eval identity or status: {folder}')
    for name in ('embeddings.npz', 'protocol.json', 'config.json', 'split.json'):
        digest = manifest.get('files_sha256', {}).get(name)
        if not digest or sha256(folder / name) != digest:
            raise ValueError(f'Changed eval input: {folder / name}')
    protocol = json.loads((folder / 'protocol.json').read_text())
    labels = np.load(data_root / f'label_{condition}_ang.npy', allow_pickle=False).reshape(-1).astype(int)
    positions = np.load(data_root / f'label_{condition}_pos.npy', allow_pickle=False).reshape(len(labels), 600, 2)
    split = monkey_trial_split(labels)
    if (protocol.get('split') != split or json.loads((folder / 'split.json').read_text()) != split
            or protocol.get('evaluation_scope') != 'inductive_unseen_whole_trials'):
        raise ValueError(f'Unmatched whole-trial split: {folder}')
    for key, name in (
        ('spikes_sha256', f'spike_{condition}.npy'),
        ('labels_sha256', f'label_{condition}_ang.npy'),
        ('positions_sha256', f'label_{condition}_pos.npy'),
    ):
        if protocol['sources'].get(key) != sha256(data_root / name):
            raise ValueError(f'Raw data changed: {folder}')
    coordinate = (
        ('lmds' if method == 'geotrinity' else 'embedding')
        if space == 'visualization'
        else ('latent' if method in ('geotrinity', 'bcne') else 'embedding')
    )
    parts = []
    with np.load(folder / 'embeddings.npz', allow_pickle=False) as bundle:
        for part in ('train', 'test'):
            ids = np.asarray(split[f'{part}_trial_ids'])
            offset = int(ids[0])
            expected_ids = np.repeat(ids, len(GRID))
            expected_times = np.tile(GRID, len(ids))
            if (not np.array_equal(bundle[f'{part}_trial_index'], expected_ids)
                    or not np.array_equal(bundle[f'{part}_time_index'], expected_times)
                    or not np.array_equal(bundle[f'{part}_direction'], labels[expected_ids])):
                raise ValueError(f'Incomplete or mismatched eval anchors: {folder}, {part}')
            feature = np.asarray(bundle[f'{part}_{coordinate}'], dtype=float)
            if (feature.ndim != 2 or len(feature) != len(expected_ids) or not np.isfinite(feature).all()
                    or (feature.shape[1] != 2 if space == 'visualization' else feature.shape[1] <= 3)):
                raise ValueError(f'Unexpected {space} representation: {folder}, {coordinate}')
            behavior = monkey_window_behavior(
                positions[ids],
                labels[ids],
                dict(trial_indices=expected_ids - offset, centers=expected_times),
                trial_offset=offset,
            )
            parts.append(dict(behavior, features=feature))
    if parts[0]['features'].shape[1] != parts[1]['features'].shape[1]:
        raise ValueError('Train/test dimensions differ')
    if np.intersect1d(parts[0]['trial_index'], parts[1]['trial_index']).size:
        raise ValueError('Trial leakage')
    return folder, parts, dict(
        source=str(folder / 'embeddings.npz'),
        embedding_sha256=manifest['files_sha256']['embeddings.npz'],
        protocol_sha256=manifest['files_sha256']['protocol.json'],
        split=split,
        coordinate=coordinate,
        dimensions=parts[0]['features'].shape[1],
        space=space,
        preprocessing=protocol.get('preprocessing'),
        supervision=protocol.get('supervision', 'unsupervised encoder'),
    )


def trial_folds(ids, directions, count=3):
    """Stratify complete training trials; no window of a trial crosses folds."""
    unique = np.unique(ids)
    trial_labels = np.array([directions[ids == trial][0] for trial in unique])
    if any(np.unique(directions[ids == trial]).size != 1 for trial in unique):
        raise ValueError('Changing trial direction')
    assignment = np.empty(len(unique), int)
    rng = np.random.default_rng(20261116)
    for label in np.unique(trial_labels):
        group = np.flatnonzero(trial_labels == label)
        if len(group) < count:
            raise ValueError('Too few training trials for stratified probe validation')
        assignment[rng.permutation(group)] = np.arange(len(group)) % count
    for fold in range(count):
        valid = np.isin(ids, unique[assignment == fold])
        yield np.flatnonzero(~valid), np.flatnonzero(valid)


def linear_predictions(train, test):
    x = train['features']
    query = test['features']
    folds = list(trial_folds(train['trial_index'], train['direction']))
    validation = []
    best_score = -np.inf
    best_C = None
    # Non-convergence invalidates a candidate instead of silently accepting it.
    for C in (0.01, 0.1, 1.0, 10.0):
        scores = []
        for fit, valid in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=2000, random_state=123))
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(x[fit], train['direction'][fit])
            scores.append(balanced_accuracy_score(train['direction'][valid], model.predict(x[valid])))
        score = float(np.mean(scores))
        validation.append(dict(target='direction', parameter='C', value=C, score=score))
        if score > best_score:
            best_C, best_score = C, score
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, class_weight='balanced', max_iter=2000, random_state=123))
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        classifier.fit(x, train['direction'])
    output = dict(direction=classifier.predict(query))
    selected = dict(direction_C=best_C)
    for target in ('position', 'velocity'):
        best_score = -np.inf
        best_alpha = None
        for alpha in (0.1, 1.0, 10.0, 100.0):
            scores = []
            for fit, valid in folds:
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                model.fit(x[fit], train[target][fit])
                score = regression_row(train[target][valid], model.predict(x[valid]))['r2']
                scores.append(score)
            score = float(np.mean(scores))
            validation.append(dict(target=target, parameter='alpha', value=alpha, score=score))
            if score > best_score:
                best_alpha, best_score = alpha, score
        model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
        model.fit(x, train[target])
        output[target] = model.predict(query)
        selected[target + '_alpha'] = best_alpha
    return output, selected, validation


def score_predictions(train, test, predicted):
    truth = test['direction']
    guess = predicted['direction']
    ids = test['trial_index']
    angle = np.abs(truth - guess) * 45.0
    angle = np.minimum(angle, 360 - angle)
    rows = []
    trial_truth = []
    trial_guess = []
    for trial in np.unique(ids):
        mask = ids == trial
        y = int(truth[mask][0])
        vote = int(np.bincount(guess[mask], minlength=8).argmax())
        row = dict(
            trial_index=int(trial),
            direction=y,
            direction_accuracy=float(np.mean(guess[mask] == truth[mask])),
            direction_angle_mae_deg=float(angle[mask].mean()),
            direction_trial_correct=float(vote == y),
        )
        trial_truth.append(y)
        trial_guess.append(vote)
        for target in ('position', 'velocity'):
            row.update({target + '_' + k: v for k, v in regression_row(test[target][mask], predicted[target][mask]).items() if k != 'samples'})
        rows.append(row)
    summary = dict(
        direction_accuracy=float(accuracy_score(truth, guess)),
        direction_balanced_accuracy=float(balanced_accuracy_score(truth, guess)),
        direction_angle_mae_deg=float(angle.mean()),
        direction_trial_accuracy=float(accuracy_score(trial_truth, trial_guess)),
        direction_trial_balanced_accuracy=float(balanced_accuracy_score(trial_truth, trial_guess)),
    )
    for target in ('position', 'velocity'):
        summary.update({target + '_' + k: v for k, v in regression_row(test[target], predicted[target]).items() if k != 'samples'})
    majority = int(np.bincount(train['direction'], minlength=8).argmax())
    summary['train_majority_test_accuracy'] = float(np.mean(truth == majority))
    summary['train_majority_balanced_accuracy'] = float(balanced_accuracy_score(truth, np.full_like(truth, majority)))
    return summary, rows, confusion_matrix(truth, guess, labels=np.arange(8))


def geometry_metrics(train, test):
    """Distance-based metrics valid in arbitrary dimensions; radial centers use train only."""
    x = test['features']
    n = len(np.unique(test['trial_index']))
    dim = x.shape[1]
    cube = x.reshape(n, len(GRID), dim)
    hand = test['position'].reshape(n, len(GRID), 2)
    labels = test['direction'].reshape(n, len(GRID))[:, 0]
    training_cube = train['features'].reshape(-1, len(GRID), dim)
    training_labels = train['direction'].reshape(-1, len(GRID))[:, 0]
    hand_training = train['position'].reshape(-1, len(GRID), 2)
    center = np.mean([training_cube[training_labels == d][:, GRID < 100].mean(axis=(0, 1)) for d in range(8)], axis=0)
    hand_center = np.mean([hand_training[training_labels == d][:, GRID < 100].mean(axis=(0, 1)) for d in range(8)], axis=0)
    rows = []
    silhouette = silhouette_samples(x, test['direction']).reshape(n, len(GRID))
    train_neighbors = NearestNeighbors(n_neighbors=10, algorithm='brute').fit(train['features']).kneighbors(x, return_distance=False)
    purity = (train['direction'][train_neighbors] == test['direction'][:, None]).mean(axis=1).reshape(n, len(GRID))
    for i, (z, h) in enumerate(zip(cube, hand)):
        radius = np.linalg.norm(z - center, axis=1)
        hand_radius = np.linalg.norm(h - hand_center, axis=1)
        distances = pdist(z)
        behavior = pdist(h)
        time = pdist(GRID[:, None])
        design = np.column_stack((np.ones(len(time)), (time - time.mean()) / time.std()))
        rz = distances - design @ np.linalg.lstsq(design, distances, rcond=None)[0]
        rh = behavior - design @ np.linalg.lstsq(design, behavior, rcond=None)[0]
        row = dict(
            trial_index=int(np.unique(test['trial_index'])[i]),
            direction=int(labels[i]),
            hand_radius_pearson=correlation(radius, hand_radius),
            behavior_rsa_pearson=correlation(distances, behavior),
            behavior_rsa_spearman=correlation(distances, behavior, True),
            partial_behavior_rsa=correlation(rz, rh),
            direction_silhouette=float(silhouette[i].mean()),
            train_neighbor_direction_purity=float(purity[i].mean()),
            **temporal_metrics(z, GRID, 10),
        )
        values = [correlation(radius, np.roll(hand_radius, shift)) for shift in (-6, -5, -4, 4, 5, 6)]
        row['radial_shift_delta'] = (
            row['hand_radius_pearson'] - float(np.mean(values))
            if row['hand_radius_pearson'] is not None and all(v is not None for v in values)
            else None
        )
        rows.append(row)
    global_metrics, _, _, _ = trajectory_relations(cube, hand, labels, GRID)
    for field in rows[0]:
        if field in ('trial_index', 'direction'):
            continue
        groups = [[row[field] for row in rows if row['direction'] == d and row[field] is not None] for d in range(8)]
        global_metrics[field] = float(np.mean([np.mean(v) for v in groups])) if all(groups) else None
    return global_metrics, rows


def evaluate_one(args, method, condition, seed):
    folder, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space=args.space)
    out = folder / ('visualization_analysis' if args.space == 'visualization' else 'latent_analysis')
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(
        source=source,
        implementation_sha256=sha256(Path(__file__)),
        decoder_k=args.decoder_k,
        geometry_implementation_sha256=sha256(Path(__file__)),
    )
    previous = out / 'protocol.json'
    if args.skip_complete and previous.is_file():
        record = json.loads(previous.read_text())
        if record.get('status') == 'complete' and record.get('signature') == signature:
            for name, digest in record['files_sha256'].items():
                if sha256(out / name) != digest:
                    raise ValueError(f'Changed analysis output: {out / name}')
            with (out / 'summary.csv').open() as f:
                return list(csv.DictReader(f))
    write_json(previous, dict(status='running', signature=signature))
    continuous, direction = knn_behavior_predictions(
        train['features'],
        test['features'],
        np.column_stack((train['position'], train['velocity'])),
        train['direction'],
        k=args.decoder_k,
    )
    predictions = {'knn': dict(direction=direction, position=continuous[:, :2], velocity=continuous[:, 2:])}
    predictions['linear'], selected, validation = linear_predictions(train, test)
    rows = []
    trial_rows = []
    arrays = {k: test[k] for k in ('trial_index', 'time_index', 'direction', 'position', 'velocity')}
    info = dict(method=method, condition=condition, seed=seed, dimensions=source['dimensions'], space=args.space, scope='heldout_individual_trials')
    for probe, predicted in predictions.items():
        summary, trials, confusion = score_predictions(train, test, predicted)
        rows.extend(dict(info, category='decoding', probe=probe, metric=k, value=v) for k, v in summary.items())
        trial_rows.extend(dict(info, probe=probe, **row) for row in trials)
        for key, value in predicted.items():
            arrays[probe + '_' + key + '_prediction'] = value
        arrays[probe + '_direction_confusion'] = confusion
    geometry, geometry_trials = geometry_metrics(train, test)
    rows.extend(dict(info, category='geometry', probe='none', metric=k, value=v) for k, v in geometry.items())
    write_csv(out / 'summary.csv', rows)
    write_csv(out / 'decoding_per_trial.csv', trial_rows)
    write_csv(out / 'geometry_per_trial.csv', geometry_trials)
    write_csv(out / 'probe_validation.csv', validation)
    np.savez_compressed(out / 'predictions.npz', **arrays)
    write_json(previous, dict(
        status='complete',
        signature=signature,
        selected_parameters=selected,
        decoding='fixed raw-space uniform kNN and train-trial-CV selected standardized linear probes',
        cv='3 complete-trial folds, stratified by direction, inside training partition only',
        no_pca=True,
        no_test_fit=True,
        no_encoder_training=True,
        grid=GRID.tolist(),
        radial_centers='direction-balanced pre-movement centers from training trials only',
        files_sha256={p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != 'protocol.json'},
    ))
    print(f'Completed {args.space} evaluation: {method}/{condition}/seed_{seed} ({source["dimensions"]}D)', flush=True)
    return rows


def combine(args, rows):
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis' / args.space
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'per_seed_summary.csv', rows)
    groups = {}
    for row in rows:
        key = tuple(int(row[k]) if k == 'dimensions' else row[k] for k in ('method', 'condition', 'dimensions', 'space', 'category', 'probe', 'metric'))
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        values = [float(r['value']) for r in group if r['value'] not in (None, '')]
        complete = len(values) == len(args.seeds)
        summary.append(dict(
            zip(('method', 'condition', 'dimensions', 'space', 'category', 'probe', 'metric'), key),
            value=float(np.mean(values)) if complete else None,
            seed_sd=float(np.std(values, ddof=1)) if complete and len(values) > 1 else None,
            valid_seeds=len(values),
            **{f'seed_{r["seed"]}': r['value'] for r in group},
        ))
    write_csv(out / 'joint_summary.csv', summary)
    visualization = args.space == 'visualization'
    display = PLOT_NAMES if visualization else LATENT_DISPLAY
    space_text = (
        'Uses completed 2D eval outputs across methods: CEBRA (behavior), MARBLE, BCNE, and GeoTrinity (LMDS).'
        if visualization
        else 'Uses each method\'s native hidden space from `individual_trials/eval` without adding PCA; actual dimensionality is reported alongside each result.'
    )
    analysis_directory = 'visualization_analysis' if visualization else 'latent_analysis'
    lines = [
        '# Individual-Trial Eval: ' + ('2D Comparison Across Methods' if visualization else 'Native Hidden-Space Comparison'),
        '',
        space_text,
        '',
        'Train/test uses a chronological ~80:20 complete-trial split, with all methods evaluated on the 29 shared time anchors 10, 30, ..., 570. Conditions are fitted independently.',
        '',
        f'Fixed {args.decoder_k}-NN uses Euclidean distance in the current representation; linear LogisticRegression/Ridge standardization and hyperparameters are fitted on training trials only using 3-fold complete-trial direction-stratified CV.',
        '',
        '|Condition|Method|Dimensions|Decoder|Direction BA↑|Trial Direction BA↑|Angle MAE↓|Position R²↑|Velocity R²↑|',
        '|---|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    fields = ('direction_balanced_accuracy', 'direction_trial_balanced_accuracy', 'direction_angle_mae_deg', 'position_r2', 'velocity_r2')
    for condition in args.conditions:
        for method in args.methods:
            for probe in ('linear', 'knn'):
                group = [r for r in summary if r['method'] == method and r['condition'] == condition and r['probe'] == probe]

                def fmt(field):
                    r = next(r for r in group if r['metric'] == field)
                    if r['value'] is None:
                        return 'NA'
                    return f'{r["value"]:.4f}' + (f' ± {r["seed_sd"]:.4f}' if r['seed_sd'] is not None else '')

                lines.append('|' + condition + '|' + display[method] + '|' + str(group[0]['dimensions']) + '|' + probe + '|' + '|'.join(fmt(f) for f in fields) + '|')
    lines += [
        '',
        'Mean ± SD reflects technical variation across seeds; the same trials are processed across models, seeds are not independent animals, and no time-point-level significance testing is performed.',
        f'Full geometry scores are in `joint_summary.csv`; per-point predictions, confusion matrices, per-trial scores, and internal CV scores are saved under `eval/<condition>/seed_<seed>/{analysis_directory}` for each method.',
        '',
    ]
    (out / 'analysis.md').write_text('\n'.join(lines))
    write_json(out / 'protocol.json', dict(
        status='complete',
        methods=args.methods,
        seeds=args.seeds,
        conditions=args.conditions,
        no_pca=True,
        space=args.space,
        scope='individual_trials/eval only',
        implementation_sha256=sha256(Path(__file__)),
        source_protocols={
            f'{m}/{c}/{s}': sha256(args.results / m / 'individual_trials/eval' / c / f'seed_{s}' / ('visualization_analysis' if args.space == 'visualization' else 'latent_analysis') / 'protocol.json')
            for m in args.methods
            for c in args.conditions
            for s in args.seeds
        },
    ))


def main_latent_eval(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser, choices=EVAL_METHODS)
    parser.add_argument('--conditions', nargs='+', choices=('active', 'passive'), default=['active', 'passive'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[123, 456, 789])
    parser.add_argument('--decoder-k', type=int, default=30)
    parser.add_argument('--space', choices=('native', 'visualization'), default='native')
    parser.add_argument('--skip-complete', action='store_true')
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, EVAL_METHODS)
    if args.decoder_k < 1 or any(len(v) != len(set(v)) for v in (args.methods, args.conditions, args.seeds)):
        parser.error('Positive decoder k and unique methods/conditions/seeds required')
    for method in args.methods:
        for condition in args.conditions:
            for seed in args.seeds:
                load_run(args.results, args.data_root, method, condition, seed, space=args.space)
    rows = []
    for method in args.methods:
        for condition in args.conditions:
            for seed in args.seeds:
                rows.extend(evaluate_one(args, method, condition, seed))
    combine(args, rows)


SPACES = ('visualization', 'native')
PARTITIONS = ('train_oof', 'test')
EVAL_TRAIN_TEST_METRICS = ('position_r2', 'direction_balanced_accuracy')
EVAL_TRAIN_TEST_PREFIX = 'individual_trials_eval_train_test'


def use_dense_coordinates(folder, parts, source, method, condition, seed):
    path = folder / 'visualization_embeddings.npz'
    files = json.loads((folder / 'manifest.json').read_text())['files_sha256']
    expected = files.get(path.name)
    if expected is None:
        record = json.loads(path.with_suffix('.json').read_text())
        if ((record['method'], record['condition'], record['seed']) != (method, condition, seed)
                or any(files.get(name) != digest for name, digest in record['inputs_sha256'].items())):
            raise ValueError(f'Inconsistent dense visualization provenance: {path}')
        expected = record['sha256']
    if sha256(path) != expected:
        raise ValueError(f'Changed dense visualization coordinates: {path}')
    with np.load(path, allow_pickle=False) as bundle:
        for name, part in zip(('train', 'test'), parts, strict=True):
            ids = part['trial_index'][::len(GRID)]
            directions = part['direction'][::len(GRID)]
            points = bundle[f'{name}_embedding']
            if (points.shape != (len(ids) * 600, 2) or not np.isfinite(points).all()
                    or not np.array_equal(bundle[f'{name}_trial_index'], np.repeat(ids, 600))
                    or not np.array_equal(bundle[f'{name}_direction'], np.repeat(directions, 600))
                    or not np.array_equal(bundle[f'{name}_time_index'], np.tile(np.arange(600), len(ids)))):
                raise ValueError(f'Misaligned dense coordinates: {path} ({name})')
            cube = points.reshape(len(ids), 600, 2)
            part['features'] = cube[:, GRID].reshape(-1, 2).astype(float)
            if name == 'test':
                part['full_trajectory'] = cube
    source.update(visualization_sha256=expected, visualization_path=str(path))


def load_features(root, data_root, method, condition, seed, space):
    baseline_native = space == 'native' and method != 'geotrinity'
    folder, parts, source = load_run(
        root, data_root, method, condition, seed, space='visualization' if baseline_native else space
    )
    if space == 'visualization' and method in ('cebra', 'bcne') and (folder / 'visualization_embeddings.npz').is_file():
        use_dense_coordinates(folder, parts, source, method, condition, seed)
    if baseline_native:
        path = folder / 'native_eval.npz'
        manifest = folder / 'native_eval.json'
        if not path.is_file() or not manifest.is_file():
            return None, dict(source, space=space, status='missing_native_export', dimensions=None)
        provenance = json.loads(manifest.read_text())
        if ((provenance['method'], provenance['condition'], provenance['seed']) != (method, condition, seed)
                or provenance['training'] is not False
                or provenance['inputs_sha256']['embeddings.npz'] != source['embedding_sha256']
                or provenance['inputs_sha256']['protocol.json'] != source['protocol_sha256']
                or provenance['native_sha256'] != sha256(path)):
            raise ValueError(f'Stale native Eval export: {path}')
        with np.load(path, allow_pickle=False) as native:
            for name, part in zip(('train', 'test'), parts, strict=True):
                if not all(np.array_equal(native[f'{name}_{key}'], part[key]) for key in ('trial_index', 'time_index')):
                    raise ValueError(f'Native feature rows do not match {name}: {path}')
                part['features'] = native[f'{name}_latent']
        dimensions = {part['features'].shape[1] for part in parts}
        if (len(dimensions) != 1 or next(iter(dimensions)) <= 3
                or any(not np.isfinite(part['features']).all() for part in parts)):
            raise ValueError(f'Invalid native features: {path}')
        source.update(space=space, dimensions=next(iter(dimensions)), coordinate='pre_output', native_path=str(path), native_provenance=provenance)
    return parts, dict(source, status='complete')


def predict(train, fit, query):
    position, direction = knn_behavior_predictions(
        train['features'][fit], query, train['position'][fit], train['direction'][fit], k=30
    )
    return position, direction


def split_predictions(train, test):
    train_position = np.empty_like(train['position'])
    train_direction = np.empty_like(train['direction'])
    fold_id = np.full(len(train_direction), -1, dtype=int)
    folds = []
    for index, (fit, heldout) in enumerate(trial_folds(train['trial_index'], train['direction'])):
        if np.intersect1d(train['trial_index'][fit], train['trial_index'][heldout]).size or (fold_id[heldout] >= 0).any():
            raise ValueError('Train decoder folds overlap')
        train_position[heldout], train_direction[heldout] = predict(train, fit, train['features'][heldout])
        fold_id[heldout] = index
        folds.append(np.unique(train['trial_index'][heldout]).tolist())
    if (fold_id < 0).any() or np.intersect1d(train['trial_index'], test['trial_index']).size:
        raise ValueError('Missing Train OOF predictions or overlapping Train/Test trials')
    test_position, test_direction = predict(train, slice(None), test['features'])
    return (
        (train_position, train_direction, fold_id),
        (test_position, test_direction, np.full(len(test_direction), -1, dtype=int)),
    ), folds


def eval_train_test_score(part, position, direction):
    labels = part['direction']
    error = np.linalg.norm(position - part['position'], axis=1)
    angle = np.abs(direction - labels) * 45
    circular = np.minimum(angle, 360 - angle)
    return dict(
        position_r2=regression_row(part['position'], position)['r2'],
        position_mean_euclidean_error=float(error.mean()),
        direction_balanced_accuracy=float(balanced_accuracy_score(labels, direction)),
        direction_circular_mae=float(np.mean([circular[labels == label].mean() for label in range(8)])),
    )


def evaluate_eval_train_test(args, space, calc):
    scores, sources, shared = [], [], {}
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for condition in CONDITIONS:
        for method in selected_methods:
            for seed in SEEDS:
                info = dict(space=space, condition=condition, method=method, seed=seed)
                parts, source = load_features(args.results, args.data_root, method, condition, seed, space)
                sources.append(dict(info, **{key: value for key, value in source.items() if key != 'space'}))
                if parts is None:
                    print(f'{space}/{condition}/{method}/{seed}: no validated native export', flush=True)
                    continue
                predictions, folds = split_predictions(*parts)
                support = dict(split=source['split'], train_validation_trials=folds)
                if shared.setdefault(condition, support) != support:
                    raise ValueError('Train/Test or decoder folds differ across runs')
                arrays = {}
                for split, part, (position, direction, fold) in zip(PARTITIONS, parts, predictions, strict=True):
                    metrics = eval_train_test_score(part, position, direction)
                    scores.extend(
                        dict(info, split=split, metric=k, value=v, dimensions=source['dimensions'],
                             n_trials=len(np.unique(part['trial_index'])), n_anchors=len(direction))
                        for k, v in metrics.items()
                    )
                    arrays.update({
                        f'{split}_{name}': value
                        for name, value in dict(
                            trial_index=part['trial_index'],
                            time_index=part['time_index'],
                            true_position=part['position'],
                            true_direction=part['direction'],
                            decoded_position=position,
                            decoded_direction=direction,
                            fold=fold,
                        ).items()
                    })
                path = calc / f'{space}_{condition}_{method}_seed_{seed}.npz'
                np.savez_compressed(path, **arrays)
                sources[-1].update(prediction_file=str(path), prediction_sha256=sha256(path))
            print(f'{space}/{condition}/{method}: scoring complete', flush=True)
    if not scores:
        raise ValueError(f'No evaluated data: {space}')
    write_csv(calc / f'{space}_per_seed.csv', scores)
    write_json(calc / f'{space}_protocol.json', dict(
        space=space,
        methods=list(selected_methods),
        seeds=list(SEEDS),
        conditions=list(CONDITIONS),
        k=30,
        metric='euclidean',
        weights='uniform',
        grid=GRID.tolist(),
        shared=shared,
        sources=sources,
        train_scope='fixed representation fitted on outer training trials; decoder-only 3-fold direction-stratified whole-trial out-of-fold predictions',
        test_scope='representation and decoder fitted on outer training trials; evaluated on unseen whole trials',
        native='pre-output layer of saved Eval models or original GeoTrinity latent; no extra PCA',
        implementation_sha256=sha256(Path(__file__)),
    ))
    return scores


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('condition', 'method', 'split', 'metric'))
        groups.setdefault(key, {})[row['seed']] = row['value']
    return [
        dict(
            condition=c,
            method=m,
            split=s,
            metric=k,
            n_seeds=len(values),
            mean=float(np.mean(list(values.values()))) if len(values) == len(SEEDS) else None,
            seed_sd=float(np.std(list(values.values()), ddof=1)) if len(values) == len(SEEDS) and len(values) > 1 else None,
            **{f'seed_{seed}': values.get(seed) for seed in SEEDS},
        )
        for (c, m, s, k), values in groups.items()
    ]


def main_eval_train_test(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--spaces', nargs='+', choices=SPACES, default=list(SPACES))
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    calc = args.results / 'figures/calc' / EVAL_TRAIN_TEST_PREFIX
    calc.mkdir(parents=True, exist_ok=True)
    supp = args.results / 'figures/supp'
    supp.mkdir(parents=True, exist_ok=True)
    for space in args.spaces:
        scores = evaluate_eval_train_test(args, space, calc)
        summary = summarize(scores)
        write_csv(calc / f'{space}_summary.csv', summary)
    lines = ['# Monkey Eval Train vs. Test Decoding Comparison', '']
    for space in SPACES:
        if (calc / f'{space}_summary.csv').is_file():
            title = '2D Eval Representation' if space == 'visualization' else 'Native Hidden Space'
            figure = ' · [S6 n–o](monkey_supp_S6.pdf)' if space == 'native' else ''
            lines += [
                f'**{title}**{figure} · [Metrics table](../calc/{EVAL_TRAIN_TEST_PREFIX}/{space}_summary.csv) · '
                f'[Protocol](../calc/{EVAL_TRAIN_TEST_PREFIX}/{space}_protocol.json)',
                '',
            ]
    lines += [
        'All methods share the same chronological 80/20 complete-trial split and shared grid 10, 30, ..., 570 (Active: 154/39 trials; Passive: 136/35 trials). The decoder uses fixed Euclidean distance, uniform weights, and 30 neighbors.',
        '',
        '**Train OOF** runs 3-fold complete-trial direction-stratified CV within the outer training set and scores concatenated out-of-fold predictions on the fixed outer-training representation. **Test** fits the decoder on all outer training trials and scores on held-out complete trials.',
        '',
        '2D space uses saved Eval embeddings (GeoTrinity uses LMDS). Native space uses each baseline\'s pre-output-layer activations and GeoTrinity\'s native latents, keeping native dimensions and coordinates without PCA or axis-wise standardization. Plots show mean and SD only for completed 3-seed records.',
        '',
        'Position R² concatenates all anchors within each partition and averages x and y R² equally. Direction score is mean recall across eight directions. Source tables also include 2D mean Euclidean position error and direction-balanced circular error. MARBLE Eval representations use per-trial offline graphs.',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-decoding`.',
    ]
    if (calc / 'native_protocol.json').is_file():
        native = json.loads((calc / 'native_protocol.json').read_text())
        valid = [s for s in native['sources'] if s['status'] == 'complete']
        lines += ['', f'Verified native hidden layers for {len(valid)}/{len(native["sources"])} runs. All baselines passed reconstruction error checks against saved 2D outputs.']
        rounded = [s for s in valid if 'TF32' in s.get('native_provenance', {}).get('inference_precision', '')]
        if rounded:
            cases = ', '.join(f'{s["method"]}/{s["condition"]}/seed {s["seed"]}' for s in rounded)
            lines += ['', f'{cases} approximated original CUDA convolutions with CPU TF32 rounding. Reconstruction errors and extraction methods are recorded in the native-space protocol.']
    (supp / f'{EVAL_TRAIN_TEST_PREFIX}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


HELDOUT_DECODING_PREFIX = 'individual_trials_decoding'


def prefix_predictions(indices, labels, positions, *, direction_max):
    """Uniform predictions for every integer k, from one sorted neighbor search."""
    return knn_prefix_predictions(
        indices,
        labels,
        positions,
        classes=np.arange(8),
        label_max_k=direction_max,
    )


def validation_curves(
    features,
    labels,
    positions,
    folds,
    *,
    direction_max=200,
    position_max=2500,
    direction_selection='accuracy',
):
    """Tune decoder k using complete training-trial folds; no test inputs."""
    cap = min(len(fit) for fit, _ in folds)
    kd = min(direction_max, cap)
    kp = min(position_max, cap)
    curves = {'direction': [], 'position': []}
    for fit, valid in folds:
        neighbors = NearestNeighbors(n_neighbors=max(kd, kp), metric='euclidean', algorithm='brute').fit(features[fit])
        indices = neighbors.kneighbors(features[valid], return_distance=False)
        predicted, position = prefix_predictions(indices, labels[fit], positions[fit], direction_max=kd)
        if direction_selection == 'accuracy':
            direction_scores = np.mean(predicted == labels[valid, None], axis=0)
        elif direction_selection == 'balanced_accuracy':
            direction_scores = np.mean([np.mean(predicted[labels[valid] == d] == d, axis=0) for d in range(8)], axis=0)
        else:
            raise ValueError('Unknown direction selection metric')
        curves['direction'].append(direction_scores)
        truth = positions[valid]
        variance = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
        if np.any(variance <= 0):
            raise ValueError('Position R² undefined in a validation fold')
        squared = np.sum((position[:, :kp] - truth[:, None, :]) ** 2, axis=0)
        curves['position'].append(np.mean(1 - squared / variance[None, :], axis=1))
    rows = []
    selected = {}
    for task, values in curves.items():
        values = np.asarray(values)
        mean = values.mean(axis=0)
        selected[task] = int(np.argmax(mean) + 1)
        rows.extend(
            dict(task=task, k=i + 1, score=float(score), **{f'fold_{j}': float(values[j, i]) for j in range(len(folds))})
            for i, score in enumerate(mean)
        )
    return selected, rows


def decode(train, test_features, *, direction_max=200, position_max=2500, direction_selection='accuracy'):
    folds = list(trial_folds(train['trial_index'], train['direction']))
    selected, curves = validation_curves(
        train['features'],
        train['direction'],
        train['position'],
        folds,
        direction_max=direction_max,
        position_max=position_max,
        direction_selection=direction_selection,
    )
    maximum = max(selected.values())
    indices = NearestNeighbors(n_neighbors=maximum, metric='euclidean', algorithm='brute').fit(train['features']).kneighbors(test_features, return_distance=False)
    predicted_position = train['position'][indices[:, :selected['position']]].mean(axis=1)
    votes = np.stack([(train['direction'][indices[:, :selected['direction']]] == d).sum(axis=1) for d in range(8)], axis=1)
    predicted_direction = votes.argmax(axis=1)
    fold_records = [
        dict(
            fold=i,
            fit_trial_ids=np.unique(train['trial_index'][fit]).tolist(),
            validation_trial_ids=np.unique(train['trial_index'][valid]).tolist(),
        )
        for i, (fit, valid) in enumerate(folds)
    ]
    return dict(position=predicted_position, direction=predicted_direction), selected, curves, fold_records


def score(test, prediction):
    from geotrinity.report.evaluation import classification_prediction_metrics

    classification = classification_prediction_metrics(test['direction'], prediction['direction'], classes=np.arange(8))
    r = regression_row(test['position'], prediction['position'])
    error = np.linalg.norm(prediction['position'] - test['position'], axis=1)
    metrics = dict(
        position_r2=r['r2'],
        position_r2_x=r['r2_x'],
        position_r2_y=r['r2_y'],
        position_rmse=r['rmse'],
        position_mean_euclidean_error=float(error.mean()),
        position_median_euclidean_error=float(np.median(error)),
        direction_accuracy=classification['accuracy'],
        direction_balanced_accuracy=classification['balanced_accuracy'],
        direction_macro_f1=classification['macro_f1'],
    )
    trials = []
    for trial in np.unique(test['trial_index']):
        take = test['trial_index'] == trial
        r = regression_row(test['position'][take], prediction['position'][take])
        trials.append(dict(
            trial_index=int(trial),
            direction=int(test['direction'][take][0]),
            position_r2=r['r2'],
            position_mean_euclidean_error=float(error[take].mean()),
            direction_accuracy=float(np.mean(test['direction'][take] == prediction['direction'][take])),
        ))
    return metrics, trials, np.asarray(classification['confusion_matrix'])


def report_heldout_decoding(out, joint, *, methods=PLOT_METHODS):
    lines = [
        '# Position and Direction Decoding: Existing 2D Eval',
        '',
        f'[Summary CSV]({HELDOUT_DECODING_PREFIX}_joint_summary.csv)',
        '',
        'Reuses the chronological complete-trial 80/20 split (Active: 154 train / 39 test; Passive: 136 train / 35 test). All four methods and three seeds share identical trial IDs and 29 time anchors; CEBRA is behavior-supervised only.',
        '',
        '|Condition|Method|Position R² ↑|2D Position Error ↓|Direction Accuracy ↑|Balanced Accuracy ↑|',
        '|---|---|---:|---:|---:|---:|',
    ]
    for condition in ('active', 'passive'):
        for method in methods:
            group = {r['metric']: r for r in joint if r['condition'] == condition and r['method'] == method}
            values = [
                'NA'
                if group[k]['value'] is None
                else (
                    f'{group[k]["value"]:.3f} ± {group[k]["seed_sd"]:.3f}'
                    if group[k]['seed_sd'] is not None
                    else f'{group[k]["value"]:.3f}'
                )
                for k in ('position_r2', 'position_mean_euclidean_error', 'direction_accuracy', 'direction_balanced_accuracy')
            ]
            lines.append('|' + '|'.join([condition, PLOT_NAMES[method]] + values) + '|')
    lines += [
        '',
        f'[Per-seed metrics]({HELDOUT_DECODING_PREFIX}_per_seed.csv) · [Per-trial metrics]({HELDOUT_DECODING_PREFIX}_per_trial.csv) · [Selected k]({HELDOUT_DECODING_PREFIX}_selected_k.csv) · '
        f'[Validation curve]({HELDOUT_DECODING_PREFIX}_validation.csv) · [Confusion counts]({HELDOUT_DECODING_PREFIX}_confusion.csv) · [Baselines]({HELDOUT_DECODING_PREFIX}_baselines.csv) · [Protocol]({HELDOUT_DECODING_PREFIX}_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-2d-decoding`.',
    ]
    (out / f'{HELDOUT_DECODING_PREFIX}.md').write_text('\n'.join(lines) + '\n')


def main_heldout_decoding(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    calc = args.results / 'figures/calc' / HELDOUT_DECODING_PREFIX
    calc.mkdir(parents=True, exist_ok=True)
    scores, per_trial, validation, sources, selections, confusions, baselines, all_folds = [], [], [], [], [], [], [], []
    split_reference, samples = {}, {}
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                _, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                info = dict(method=method, condition=condition, seed=seed)
                if condition in split_reference and source['split'] != split_reference[condition]:
                    raise ValueError('Algorithms use different trial splits')
                split_reference[condition] = source['split']
                samples[condition] = dict(
                    training_trials=len(np.unique(train['trial_index'])),
                    test_trials=len(np.unique(test['trial_index'])),
                    anchors=len(GRID),
                )
                prediction, selected, curves, folds = decode(train, test['features'])
                metrics, trials, confusion = score(test, prediction)
                scores.extend(dict(**info, metric=k, value=v) for k, v in metrics.items())
                per_trial.extend(dict(**info, **r) for r in trials)
                validation.extend(dict(**info, **r) for r in curves)
                selections.append(dict(**info, direction_k=selected['direction'], position_k=selected['position']))
                all_folds.append(dict(**info, folds=folds))
                confusions.extend(dict(**info, true_direction=a, predicted_direction=b, count=int(confusion[a, b])) for a in range(8) for b in range(8))
                path = calc / f'{method}_{condition}_seed_{seed}.npz'
                np.savez_compressed(
                    path,
                    trial_index=test['trial_index'],
                    time_index=test['time_index'],
                    direction_true=test['direction'],
                    direction_predicted=prediction['direction'],
                    position_true=test['position'],
                    position_predicted=prediction['position'],
                )
                sources.append(dict(**info, **source, prediction_file=str(path), prediction_sha256=sha256(path)))
                if method == args.methods[0] and seed == 123:
                    mean = np.repeat(train['position'].mean(axis=0)[None, :], len(test['position']), axis=0)
                    majority = int(np.bincount(train['direction'], minlength=8).argmax())
                    baselines.append(dict(
                        condition=condition,
                        position_train_mean_r2=regression_row(test['position'], mean)['r2'],
                        direction_train_majority_accuracy=float(np.mean(test['direction'] == majority)),
                        direction_balanced_chance=0.125,
                    ))
                print(f'kNN 2D eval: {method}/{condition}/{seed}; position k={selected["position"]}, direction k={selected["direction"]}', flush=True)
    joint = combine_seed_records(scores, ('method', 'condition', 'metric'))
    for suffix, rows in (
        ('per_seed', scores),
        ('joint_summary', joint),
        ('per_trial', per_trial),
        ('validation', validation),
        ('selected_k', selections),
        ('confusion', confusions),
        ('baselines', baselines),
    ):
        write_csv(out / f'{HELDOUT_DECODING_PREFIX}_{suffix}.csv', rows)
    protocol = dict(
        status='complete',
        scope='existing individual_trials/eval; 2D decoding only',
        sources=sources,
        methods=list(args.methods),
        seeds=[123, 456, 789],
        samples=samples,
        split=split_reference,
        folds=all_folds,
        representation='CEBRA behavior and MARBLE/BCNE 2D embeddings; GeoTrinity 2D LMDS; no full-fit coordinates',
        encoder_training=False,
        new_pca=False,
        coordinate_alignment=False,
        feature_standardization=False,
        neighbors='uniform Euclidean; fixed existing Euclidean representations; classification vote ties choose smallest direction label',
        validation='three complete-trial direction-stratified folds within outer 80% only; fixed encoder fitted on outer training set; this is decoder-only CV, not nested encoder retraining',
        search='all integer direction k=1..200 and position k=1..2500, capped at smallest CV training sample count; mean fold accuracy / mean fold uniform-average x,y R²; smallest k wins exact ties',
        scoring='all 29 saved anchors on the common grid; position R² on concatenated heldout trials, uniform average of x,y; per-trial R² saved separately; classification on individual anchor labels',
        aggregation='equal seed mean and sample SD; no pooling seed predictions; same split reused for three model seeds, not independent biological replication',
        cebra='existing direction-supervised behavior model; position readout measures position information in direction-supervised representation, not reproduction of paper position-supervised model',
        implementation_sha256=sha256(Path(__file__)),
    )
    write_json(out / f'{HELDOUT_DECODING_PREFIX}_protocol.json', protocol)
    report_heldout_decoding(out, joint, methods=args.methods)


FULL_DECODING_PREFIX = 'individual_trials_full_decoding'
FULL_DECODING_FIELDS = (
    ('direction_balanced_accuracy', 'Direction balanced accuracy ↑', 'Balanced accuracy'),
    ('direction_circular_mae', 'Direction circular error ↓', 'Mean angular error (°)'),
    ('position_r2', 'Position decoding R² ↑', 'Pooled test R²'),
    ('position_nrmse', 'Normalized position error ↓', 'Direction-balanced NRMSE'),
)


def full_scores(train, test, prediction):
    """Add balanced circular error and trial-balanced physical-position NRMSE."""
    metrics, rows, confusion = score(test, prediction)
    train_labels = train['direction'].reshape(-1, len(np.unique(train['time_index'])))[:, 0]
    position = train['position'].reshape(len(train_labels), -1, 2)
    _, scale = training_scale(position, train_labels)
    _, angular = circular_angular_mae(test['direction'], prediction['direction'], step_degrees=45.0, period_degrees=360.0)
    squared = np.sum((test['position'] - prediction['position']) ** 2, axis=1)
    for row in rows:
        take = test['trial_index'] == row['trial_index']
        row['direction_circular_mae'] = float(angular[take].mean())
        row['position_nrmse'] = float(np.sqrt(squared[take].mean()) / scale)
    for key in ('direction_circular_mae', 'position_nrmse'):
        metrics[key] = float(np.mean([np.mean([r[key] for r in rows if r['direction'] == d]) for d in range(8)]))
    metrics['position_pooled_nrmse'] = float(np.sqrt(squared.mean()) / scale)
    metrics['direction_pooled_circular_mae'] = float(angular.mean())
    return metrics, rows, confusion, scale


def report_full_decoding(out, joint, *, methods=PLOT_METHODS):
    lines = [
        '# Full-Data 2D Representations: Position and Direction Readout',
        '',
        f'[Summary CSV]({FULL_DECODING_PREFIX}_joint_summary.csv) · [Direction confusion CSV]({FULL_DECODING_PREFIX}_confusion.csv)',
        '',
        '|Period|Condition|Method|Direction BA ↑|Circular Error (°) ↓|Position R² ↑|Position NRMSE ↓|',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for period in ('all', 'post'):
        for condition in ('active', 'passive'):
            for method in methods:
                group = {r['metric']: r for r in joint if r['period'] == period and r['condition'] == condition and r['method'] == method}
                vals = [
                    'NA'
                    if group[k]['value'] is None
                    else (
                        f'{group[k]["value"]:.3f} ± {group[k]["seed_sd"]:.3f}'
                        if group[k]['seed_sd'] is not None
                        else f'{group[k]["value"]:.3f}'
                    )
                    for k, _, _ in FULL_DECODING_FIELDS
                ]
                lines.append('|' + '|'.join([period, condition, PLOT_NAMES[method]] + vals) + '|')
    lines += [
        '',
        f'[Summary CSV]({FULL_DECODING_PREFIX}_joint_summary.csv) · [Per-trial]({FULL_DECODING_PREFIX}_per_trial.csv) · [Selected k and behavior scale]({FULL_DECODING_PREFIX}_selected_k.csv) · '
        f'[Full CV curve]({FULL_DECODING_PREFIX}_validation.csv) · [Protocol]({FULL_DECODING_PREFIX}_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py full-decoding`.',
    ]
    (out / f'{FULL_DECODING_PREFIX}.md').write_text('\n'.join(lines) + '\n')


def main_full_decoding(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    calc = args.results / 'figures/calc' / FULL_DECODING_PREFIX
    calc.mkdir(parents=True, exist_ok=True)
    scores, trials, validation, selected, confusions, sources, folds, splits = [], [], [], [], [], [], [], {}
    common_grid = None
    for seed in (123, 456, 789):
        cubes, hands, labels, grid, provenance = load_inputs(SimpleNamespace(results=args.results, data_root=args.data_root, seed=seed, methods=args.methods))
        if common_grid is not None and not np.array_equal(common_grid, grid):
            raise ValueError('Common anchors differ across seeds')
        common_grid = grid
        for condition in ('active', 'passive'):
            split = monkey_trial_split(labels[condition])
            splits[condition] = split
            for method in args.methods:
                source = next(r for r in provenance if r['condition'] == condition and r['method'] == method)
                for period, mask in (('all', np.ones(len(grid), dtype=bool)), ('post', grid >= 100)):
                    info = dict(method=method, condition=condition, seed=seed, period=period)
                    parts = []
                    for name in ('train', 'test'):
                        ids = np.asarray(split[name + '_trial_ids'])
                        nt = int(mask.sum())
                        parts.append(dict(
                            features=cubes[condition, method][ids][:, mask].reshape(-1, 2),
                            position=hands[condition][ids][:, mask].reshape(-1, 2),
                            direction=np.repeat(labels[condition][ids], nt),
                            trial_index=np.repeat(ids, nt),
                            time_index=np.tile(grid[mask], len(ids)),
                        ))
                    train, test = parts
                    prediction, selection, curves, fold = decode(train, test['features'], direction_selection='balanced_accuracy')
                    metrics, rows, cm, scale = full_scores(train, test, prediction)
                    scores.extend(dict(**info, metric=k, value=v) for k, v in metrics.items())
                    trials.extend(dict(**info, **r) for r in rows)
                    validation.extend(dict(**info, **r) for r in curves)
                    selected.append(dict(**info, direction_k=selection['direction'], position_k=selection['position'], position_training_rms=scale))
                    folds.append(dict(**info, folds=fold))
                    confusions.extend(dict(**info, true_direction=a, predicted_direction=b, count=int(cm[a, b])) for a in range(8) for b in range(8))
                    path = calc / f'{method}_{condition}_seed_{seed}_{period}.npz'
                    np.savez_compressed(
                        path,
                        trial_index=test['trial_index'],
                        time_index=test['time_index'],
                        direction_true=test['direction'],
                        direction_predicted=prediction['direction'],
                        position_true=test['position'],
                        position_predicted=prediction['position'],
                    )
                    sources.append(dict(**info, representation_source=source, prediction_file=str(path), prediction_sha256=sha256(path)))
                print(f'Complete-data decoding: {method}/{condition}/{seed}', flush=True)
    joint = combine_seed_records(scores, ('method', 'condition', 'period', 'metric'))
    for suffix, rows in (
        ('per_seed', scores),
        ('joint_summary', joint),
        ('per_trial', trials),
        ('validation', validation),
        ('selected_k', selected),
        ('confusion', confusions),
    ):
        write_csv(out / f'{FULL_DECODING_PREFIX}_{suffix}.csv', rows)
    write_json(out / f'{FULL_DECODING_PREFIX}_protocol.json', dict(
        status='complete',
        scope='full-data representation readability; decoder-only 80/20',
        sources=sources,
        split=splits,
        grid=common_grid.tolist(),
        folds=folds,
        methods=list(args.methods),
        seeds=[123, 456, 789],
        encoder_training=False,
        new_pca=False,
        alignment=False,
        scope_warning='encoders fitted on all trials, including decoder-test trials; supervised/grouped representations may also have used their labels; not inductive evaluation',
        decoder='uniform Euclidean kNN; original 2D coordinates; no axis standardization',
        validation='3 complete-trial stratified folds in decoder-training 80%; direction k selected by mean fold balanced accuracy; position by mean fold uniform-output R²',
        search='all integer direction k=1..200; position k=1..2500 capped at smallest CV training size; smallest k on exact ties',
        periods='all29 anchors primary; post24 anchors sensitivity; fit/tune separate decoders within each period',
        metrics='BA: macro direction recall; circular MAE: min absolute angle difference, mean within trial/direction then macro; pooled x/y-average R²; NRMSE: trial RMS Euclidean error divided by direction-balanced physical hand-position RMS of decoder-training trials, macro over directions',
        aggregation='same chronological trial split for all methods/seeds; mean and sample SD across three model runs; not biological replicates',
        implementation_sha256=sha256(Path(__file__)),
        decoder_sha256=sha256(Path(__file__)),
    ))
    report_full_decoding(out, joint, methods=args.methods)


DIRECTION_MEANS_PREFIX = 'individual_trials_full_decoding_direction_mean'


def direction_means(data, grid):
    """Average complete test trials at matched original times; never align paths."""
    ids = np.unique(data['trial_index'])
    truth, predicted, labels = [], [], []
    for trial in ids:
        take = np.flatnonzero(data['trial_index'] == trial)
        take = take[np.argsort(data['time_index'][take], kind='stable')]
        if not np.array_equal(data['time_index'][take], grid):
            raise ValueError(f'Trial {trial}: incomplete or duplicate anchors')
        direction = np.unique(data['direction_true'][take])
        if len(direction) != 1:
            raise ValueError('A trial has multiple direction labels')
        labels.append(int(direction[0]))
        truth.append(data['position_true'][take])
        predicted.append(data['position_predicted'][take])
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    labels = np.asarray(labels)
    if truth.shape != (len(ids), len(grid), 2) or predicted.shape != truth.shape:
        raise ValueError('Expected paired 2D hand positions')
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite position')
    if set(labels) != set(range(8)):
        raise ValueError('All eight test directions required')
    counts = np.bincount(labels, minlength=8)
    return dict(
        truth=np.stack([truth[labels == d].mean(axis=0) for d in range(8)]),
        predicted=np.stack([predicted[labels == d].mean(axis=0) for d in range(8)]),
        counts=counts,
        trial_ids=[ids[labels == d].tolist() for d in range(8)],
    )


def mean_errors(truth, predictions):
    """Keep error of the seed-mean trajectory distinct from mean seed errors."""
    error = np.linalg.norm(predictions - truth[None, :, :, :], axis=-1)
    seed_rmse = np.sqrt(np.mean(error ** 2, axis=2))
    ensemble = predictions.mean(axis=0)
    ensemble_error = np.linalg.norm(ensemble - truth, axis=-1)
    return dict(
        seed_rmse=seed_rmse,
        seed_mae=error.mean(axis=2),
        ensemble_rmse=np.sqrt(np.mean(ensemble_error ** 2, axis=1)),
        ensemble_mae=ensemble_error.mean(axis=1),
    )


def report_direction_means(out, summaries, values, *, methods=PLOT_METHODS):
    lines = [
        '# Direction-Averaged True vs. Decoded Trajectories',
        '',
        '|Condition|Method|3-Seed Mean Trajectory Direction-Mean RMSE|Per-Seed Mean Trajectory RMSE Mean ± SD|',
        '|---|---|---:|---:|',
    ]
    for r in summaries:
        lines.append(
            f'|{r["condition"]}|{PLOT_NAMES[r["method"]]}|{r["ensemble_direction_mean_rmse"]:.3f}|'
            f'{r["mean_seed_direction_mean_rmse"]:.3f} ± {r["seed_sd"]:.3f}|'
        )
    lines += [
        '',
        '|Condition|0°|45°|90°|135°|180°|225°|270°|315°|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in ('active', 'passive'):
        lines.append('|' + c + '|' + '|'.join(map(str, values[methods[0], c, 123]['counts'])) + '|')
    lines += [
        '',
        f'[Direction-mean trajectories CSV]({DIRECTION_MEANS_PREFIX}_trajectories.csv) · [Per-direction errors]({DIRECTION_MEANS_PREFIX}_metrics.csv) · [Summary errors]({DIRECTION_MEANS_PREFIX}_summary.csv) · [Source protocol]({DIRECTION_MEANS_PREFIX}_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py full-direction-means`.',
    ]
    (out / f'{DIRECTION_MEANS_PREFIX}.md').write_text('\n'.join(lines) + '\n')


def main_direction_means(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.results / 'figures/calc'
    protocol_path = figure_source(out, 'individual_trials_full_decoding_protocol.json')
    protocol = json.loads(protocol_path.read_text())
    grid = np.asarray(protocol['grid'])
    if not np.array_equal(grid, np.arange(10, 571, 20)):
        raise ValueError('Expected original full-window 29 anchors')
    sources = [r for r in protocol['sources'] if r['period'] == 'all' and r['method'] in args.methods]
    expected = {(m, c, s) for m in args.methods for c in ('active', 'passive') for s in (123, 456, 789)}
    if len(sources) != len(expected) or {(r['method'], r['condition'], r['seed']) for r in sources} != expected:
        raise ValueError(f'Complete predictions required for methods={args.methods}, two conditions, three seeds')
    values = {}
    references = {}
    source_records = []
    for source in sources:
        method, condition, seed = (source[k] for k in ('method', 'condition', 'seed'))
        path = Path(source['prediction_file'])
        if sha256(path) != source['prediction_sha256']:
            raise ValueError(f'Prediction hash changed: {path}')
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if not np.array_equal(np.unique(data['trial_index']), protocol['split'][condition]['test_trial_ids']):
            raise ValueError('Unexpected decoder-test trial IDs')
        identity = {key: data[key] for key in ('trial_index', 'time_index', 'direction_true', 'position_true')}
        if condition in references:
            if any(not np.array_equal(identity[k], references[condition][k]) for k in identity):
                raise ValueError('Ground truth differs across runs')
        else:
            references[condition] = identity
        values[method, condition, seed] = direction_means(data, grid)
        source_records.append(dict(method=method, condition=condition, seed=seed, path=str(path), sha256=sha256(path)))
    curves, metrics, summaries = [], [], []
    for method in args.methods:
        for condition in ('active', 'passive'):
            group = [values[method, condition, s] for s in (123, 456, 789)]
            truth = group[0]['truth']
            prediction = np.stack([r['predicted'] for r in group])
            ensemble = prediction.mean(axis=0)
            errors = mean_errors(truth, prediction)
            for d in range(8):
                metrics.append(dict(
                    method=method,
                    condition=condition,
                    direction=d,
                    angle_deg=45 * d,
                    test_trials=int(group[0]['counts'][d]),
                    ensemble_rmse=float(errors['ensemble_rmse'][d]),
                    ensemble_mean_euclidean_error=float(errors['ensemble_mae'][d]),
                    mean_seed_rmse=float(errors['seed_rmse'][:, d].mean()),
                    seed_rmse_sd=float(errors['seed_rmse'][:, d].std(ddof=1)),
                    **{f'rmse_seed_{s}': float(errors['seed_rmse'][i, d]) for i, s in enumerate((123, 456, 789))},
                ))
                for t, time in enumerate(grid):
                    curves.append(dict(
                        method=method,
                        condition=condition,
                        direction=d,
                        angle_deg=d * 45,
                        time_index=int(time),
                        time_ms_from_onset=int(time) - 100,
                        test_trials=int(group[0]['counts'][d]),
                        true_x=float(truth[d, t, 0]),
                        true_y=float(truth[d, t, 1]),
                        predicted_x=float(ensemble[d, t, 0]),
                        predicted_y=float(ensemble[d, t, 1]),
                        **{
                            f'seed_{s}_{axis}': float(prediction[i, d, t, j])
                            for i, s in enumerate((123, 456, 789))
                            for j, axis in enumerate(('x', 'y'))
                        },
                    ))
            seed_macro = errors['seed_rmse'].mean(axis=1)
            summaries.append(dict(
                method=method,
                condition=condition,
                ensemble_direction_mean_rmse=float(errors['ensemble_rmse'].mean()),
                mean_seed_direction_mean_rmse=float(seed_macro.mean()),
                seed_sd=float(seed_macro.std(ddof=1)),
                **{f'seed_{s}': float(seed_macro[i]) for i, s in enumerate((123, 456, 789))},
            ))
    write_csv(out / f'{DIRECTION_MEANS_PREFIX}_trajectories.csv', curves)
    write_csv(out / f'{DIRECTION_MEANS_PREFIX}_metrics.csv', metrics)
    write_csv(out / f'{DIRECTION_MEANS_PREFIX}_summary.csv', summaries)
    write_json(out / f'{DIRECTION_MEANS_PREFIX}_protocol.json', dict(
        status='complete',
        sources=source_records,
        source_protocol_sha256=sha256(protocol_path),
        grid=grid.tolist(),
        seeds=[123, 456, 789],
        methods=list(args.methods),
        period='all',
        scope='full-data representation; decoder-test trials only; no refitting',
        trial_counts={c: values[args.methods[0], c, 123]['counts'].tolist() for c in ('active', 'passive')},
        trial_ids={c: values[args.methods[0], c, 123]['trial_ids'] for c in ('active', 'passive')},
        averaging='first decode each trial, then mean within direction at equal original times; mean predicted means across three model seeds; identical ground truth used once',
        error='Euclidean RMSE along each direction-mean trajectory, input hand-position units; ensemble-mean error and mean seed-wise errors reported separately; summaries average eight directions equally',
        uncertainty='light dashed paths are individual model-run means, not trial uncertainty or biological replicates; passive90 has one trial',
        no_alignment=True,
        no_smoothing=True,
        no_training=True,
        implementation_sha256=sha256(Path(__file__)),
    ))
    report_direction_means(out, summaries, values, methods=args.methods)


def load_test_predictions(root, *, methods=PLOT_METHODS):
    calc = root / 'figures/calc' / EVAL_TRAIN_TEST_PREFIX
    protocol_path = calc / 'native_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    grid = np.asarray(protocol['grid'])
    if (not np.array_equal(grid, np.arange(10, 571, 20)) or protocol['k'] != 30
            or protocol['metric'] != 'euclidean' or protocol['weights'] != 'uniform'):
        raise ValueError('Expected the native Eval 29-anchor, uniform Euclidean 30-NN protocol')
    sources = [r for r in protocol['sources'] if r['method'] in methods]
    keys = [(r['condition'], r['method'], r['seed']) for r in sources]
    expected = {(c, m, s) for c in CONDITIONS for m in methods for s in SEEDS}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Incomplete or duplicate native Eval predictions')
    scores, means, truth = [], {}, {}
    for source, (condition, method, seed) in zip(sources, keys, strict=True):
        path = Path(source['prediction_file'])
        if source['status'] != 'complete' or sha256(path) != source['prediction_sha256']:
            raise ValueError(f'Missing or changed Eval prediction: {path}')
        split = protocol['shared'][condition]['split']
        ids = split['test_trial_ids']
        with np.load(path, allow_pickle=False) as saved:
            part = {
                name: saved[f'test_{key}']
                for name, key in (
                    ('trial_index', 'trial_index'),
                    ('time_index', 'time_index'),
                    ('direction', 'true_direction'),
                    ('position', 'true_position'),
                )
            }
            pos, direction = saved['test_decoded_position'], saved['test_decoded_direction']
        if (not np.array_equal(part['trial_index'], np.repeat(ids, len(grid)))
                or not np.array_equal(part['time_index'], np.tile(grid, len(ids)))
                or np.intersect1d(part['trial_index'], split['train_trial_ids']).size):
            raise ValueError(f'Native test trial indices or anchors do not match: {path}')
        reference = truth.setdefault(condition, part)
        if any(not np.array_equal(part[k], reference[k]) for k in part):
            raise ValueError(f'Test ground truth differs: {path}')
        stats = eval_train_test_score(part, pos, direction)
        scores.extend(dict(condition=condition, method=method, seed=seed, split='test', metric=m, value=stats[m]) for m in EVAL_TRAIN_TEST_METRICS)
        means[condition, method, seed] = direction_means(
            dict(
                trial_index=part['trial_index'],
                time_index=part['time_index'],
                direction_true=part['direction'],
                position_true=part['position'],
                position_predicted=pos,
            ),
            grid,
        )
    summary = summarize(scores)
    previous = {
        (r['condition'], r['method'], r['metric']): r
        for r in read_numeric(calc / 'native_summary.csv')
        if r['split'] == 'test' and r['metric'] in EVAL_TRAIN_TEST_METRICS
    }
    for row in summary:
        ref = previous[row['condition'], row['method'], row['metric']]
        np.testing.assert_allclose([row[k] for k in ('mean', 'seed_sd')], [ref[k] for k in ('mean', 'seed_sd')], atol=1e-12, rtol=0)
    curves = []
    for condition in CONDITIONS:
        for method in methods:
            runs = [means[condition, method, seed] for seed in SEEDS]
            prediction = np.stack([r['predicted'] for r in runs])
            mean = prediction.mean(axis=0)
            actual = runs[0]['truth']
            for d in range(8):
                for t, index in enumerate(grid):
                    curves.append(dict(
                        method=method,
                        condition=condition,
                        direction=d,
                        angle_deg=d * 45,
                        time_index=int(index),
                        test_trials=int(runs[0]['counts'][d]),
                        true_x=float(actual[d, t, 0]),
                        true_y=float(actual[d, t, 1]),
                        predicted_x=float(mean[d, t, 0]),
                        predicted_y=float(mean[d, t, 1]),
                        **{
                            f'seed_{seed}_{axis}': float(prediction[s, d, t, j])
                            for s, seed in enumerate(SEEDS)
                            for j, axis in enumerate(('x', 'y'))
                        },
                    ))
    return summary, curves, protocol, protocol_path


def main_native_eval_panels(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    calc = args.results / 'figures/calc'
    summary, curves, protocol, protocol_path = load_test_predictions(args.results, methods=args.methods)
    write_csv(calc / f'{NATIVE_EVAL_PANEL_PREFIX}_scores.csv', summary)
    write_csv(calc / f'{NATIVE_EVAL_PANEL_PREFIX}_trajectories.csv', curves)
    write_json(calc / f'{NATIVE_EVAL_PANEL_PREFIX}_protocol.json', dict(
        status='complete',
        source=str(protocol_path),
        source_sha256=sha256(protocol_path),
        artifacts_sha256={kind: sha256(calc / f'{NATIVE_EVAL_PANEL_PREFIX}_{kind}.csv') for kind in ('scores', 'trajectories')},
        prediction_sha256={f'{r["condition"]}/{r["method"]}/{r["seed"]}': r['prediction_sha256'] for r in protocol['sources']},
        split={condition: r['split'] for condition, r in protocol['shared'].items()},
        grid=protocol['grid'],
        seeds=list(SEEDS),
        representation='native Eval',
        decoder_k=30,
        panels={
            'i': 'test position R²',
            'j': 'test direction balanced accuracy',
            'k': 'Active test direction means',
            'S7a': 'Active and Passive test direction means',
        },
    ))


NAMES = dict(cebra='CEBRA (behavior)', marble='MARBLE', bcne='BCNE', geotrinity='GeoTrinity')
RSA_SHIFTS = np.arange(-5, 6)
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def position_errors(path, expected_hash, test):
    if sha256(path) != expected_hash:
        raise ValueError(f'Prediction checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as saved:
        for key in ('trial_index', 'time_index'):
            if not np.array_equal(saved[f'test_{key}'], test[key]):
                raise ValueError(f'Prediction anchors changed: {path}')
        if not np.array_equal(saved['test_true_position'], test['position']):
            raise ValueError(f'Position targets changed: {path}')
        guess = saved['test_decoded_position']
    if guess.shape != test['position'].shape or not np.isfinite(guess).all():
        raise ValueError(f'Invalid position predictions: {path}')
    scores = position_error_metrics(test['position'], guess)
    return dict(
        mean_euclidean_error=scores['mean_euclidean_error'],
        median_euclidean_error=scores['median_euclidean_error'],
    )


def shifted_rsa(test):
    """Compare identical neural anchor pairs at every lag, without wrapping."""
    margin = int(np.max(np.abs(RSA_SHIFTS)))
    anchors = np.arange(margin, len(GRID) - margin)
    for trial in np.unique(test['trial_index']):
        within = test['trial_index'] == trial
        if not np.array_equal(test['time_index'][within], GRID):
            raise ValueError(f'Unexpected time grid in test trial {trial}')
        position = test['position'][within]
        direction = int(test['direction'][within][0])
        for row in lag_shifted_distance_rsa(test['features'][within], position, RSA_SHIFTS, anchors=anchors):
            yield dict(
                trial=int(trial),
                direction=direction,
                shift_ms=int(row['lag'] * (GRID[1] - GRID[0])),
                rsa=row['pearson'],
            )


def velocity_predictions(train, test):
    """Fit fixed uniform 30-NN and select Ridge alpha only within training trials."""
    x, y = train['features'], train['velocity']
    knn = KNeighborsRegressor(n_neighbors=30, metric='euclidean', algorithm='brute')
    predictions = {'knn30': knn.fit(x, y).predict(test['features'])}
    folds = list(trial_folds(train['trial_index'], train['direction']))
    scores = []
    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        scores.append(float(np.mean([
            regression_row(y[valid], model.fit(x[fit], y[fit]).predict(x[valid]))['r2']
            for fit, valid in folds
        ])))
    selected = ALPHAS[int(np.argmax(scores))]
    model = make_pipeline(StandardScaler(), Ridge(alpha=selected))
    predictions['ridge'] = model.fit(x, y).predict(test['features'])
    return predictions, selected, scores


def neural_reference(spikes, test):
    """Raw spike counts in 20 ms bins centered on the frozen Eval anchors."""
    if spikes.ndim != 2 or len(spikes) % 600:
        raise ValueError('Expected flat 600-bin raw spike trials')
    trials = spikes.reshape(-1, 600, spikes.shape[-1])
    bins = test['time_index'][:, None] + np.arange(-10, 10)
    if bins.min() < 0 or bins.max() >= 600:
        raise ValueError('Neural window crosses a trial boundary')
    return trials[test['trial_index'][:, None], bins].sum(axis=1, dtype=np.float64)


def calculate(root, data_root, output, *, methods=PLOT_METHODS):
    saved_root = root / 'figures/calc' / EVAL_TRAIN_TEST_PREFIX
    protocols = {space: json.loads((saved_root / f'{space}_protocol.json').read_text()) for space in SPACES}
    sources = {}
    for space, protocol in protocols.items():
        if (protocol['space'], protocol['k'], protocol['metric'], protocol['weights']) != (space, 30, 'euclidean', 'uniform'):
            raise ValueError(f'Unexpected position decoder protocol: {space}')
        if tuple(protocol['grid']) != tuple(GRID):
            raise ValueError(f'Unexpected saved prediction grid: {space}')
        for item in protocol['sources']:
            key = (space, item['condition'], item['method'], item['seed'])
            if key in sources:
                raise ValueError(f'Duplicate saved source: {key}')
            sources[key] = item
    spikes = {c: np.load(data_root / f'spike_{c}.npy', mmap_mode='r', allow_pickle=False) for c in CONDITIONS}
    position, neighborhood, shifts, shift_trials, velocity, validation, provenance = ([] for _ in range(7))
    common = {}
    for space, condition, method, seed in product(SPACES, CONDITIONS, methods, SEEDS):
        info = dict(space=space, condition=condition, method=method, seed=seed)
        parts, source = load_features(root, data_root, method, condition, seed, space)
        if parts is None:
            raise FileNotFoundError(f'No validated features: {info}')
        train, test = parts
        item = sources[space, condition, method, seed]
        for field in ('split', 'coordinate', 'dimensions', 'embedding_sha256', 'protocol_sha256', 'visualization_sha256', 'native_provenance'):
            if item.get(field) != source.get(field):
                raise ValueError(f'Saved prediction uses a different source {field}: {info}')
        pred = saved_root / f'{space}_{condition}_{method}_seed_{seed}.npz'
        position.append(dict(info, **position_errors(pred, item['prediction_sha256'], test)))
        identity = np.column_stack((test['trial_index'], test['time_index']))
        if condition not in common:
            common[condition] = (identity, neural_reference(spikes[condition], test))
        elif not np.array_equal(common[condition][0], identity):
            raise ValueError(f'Methods do not share the same test anchors: {info}')
        if space == 'visualization':
            values = evaluate_neighborhood_preservation(common[condition][1], test['features'], k=30)
            if values['trustworthiness'] is None:
                raise ValueError(f'Undefined trustworthiness: {info}')
            neighborhood.append(dict(info, **values))

        trial_rows = list(shifted_rsa(test))
        shift_trials.extend(dict(info, **row) for row in trial_rows)
        for lag in sorted({r['shift_ms'] for r in trial_rows}):
            at_lag = [r for r in trial_rows if r['shift_ms'] == lag and r['rsa'] is not None]
            by_direction = [[r['rsa'] for r in at_lag if r['direction'] == d] for d in range(8)]
            if not all(by_direction):
                raise ValueError(f'RSA is undefined for an entire direction: {info}, {lag} ms')
            shifts.append(dict(
                info,
                shift_ms=lag,
                rsa=float(np.mean([np.mean(v) for v in by_direction])),
                valid_trials=len(at_lag),
                total_trials=len(np.unique(test['trial_index'])),
            ))

        preds, alpha, scores = velocity_predictions(train, test)
        for readout, prediction in preds.items():
            score = regression_row(test['velocity'], prediction)
            velocity.append(dict(
                info,
                readout=readout,
                ridge_alpha=alpha if readout == 'ridge' else None,
                r2=score['r2'],
                r2_x=score['r2_x'],
                r2_y=score['r2_y'],
            ))
        validation.extend(dict(info, alpha=a, mean_validation_r2=score) for a, score in zip(ALPHAS, scores))
        provenance.append(dict(
            info,
            **{k: source[k] for k in ('coordinate', 'dimensions', 'embedding_sha256', 'protocol_sha256')},
            prediction_sha256=item['prediction_sha256'],
            visualization_sha256=source.get('visualization_sha256'),
            native_sha256=(source.get('native_provenance') or {}).get('native_sha256'),
        ))
        print(f'{space}/{condition}/{method}/{seed}', flush=True)

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ('position_errors', position),
        ('neighborhood', neighborhood),
        ('shift_rsa', shifts),
        ('shift_rsa_per_trial', shift_trials),
        ('velocity', velocity),
        ('ridge_validation', validation),
    ]:
        write_csv(output / f'{name}.csv', rows)
    write_json(output / 'protocol.json', dict(
        status='complete',
        seeds=list(SEEDS),
        grid=GRID.tolist(),
        sources=provenance,
        implementation_sha256=sha256(Path(__file__)),
        position='Mean and median Euclidean error on points from the saved uniform Euclidean 30-NN test predictions.',
        position_unit='Input units; no physical conversion verified.',
        neighborhood='Euclidean, k=30, raw unscaled 20 ms spike counts vs saved 2D test coordinates; same anchors and stable ties.',
        rsa='Within-test-trial Pearson correlation of pairwise distances on fixed interior anchors. Positive lag uses later hand position; no wrapping. Equal direction weighting after averaging within direction.',
        shift_ms=(RSA_SHIFTS * (GRID[1] - GRID[0])).tolist(),
        velocity='Within-trial 5 ms Gaussian-smoothed derivative at 1 ms sampling; test x/y R² equally weighted. Fixed Euclidean 30-NN and standardized Ridge selected using three direction-stratified training-trial folds.',
        uncertainty='Mean and sample SD across three technical seeds. No encoder training.',
    ))
    return position, neighborhood, shifts, velocity


def main_supplementary_metrics(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, default=None, help='Defaults to <results-root>/figures/calc/representation_metrics.')
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    tables = args.output or (args.results_root / 'figures/calc/representation_metrics')
    with threadpool_limits(limits=2):
        calculate(args.results_root, args.data_root, tables, methods=args.methods)


EVAL_STRUCTURE_FIELDS = (
    ('direction_silhouette', 'Direction silhouette ↑'),
    ('phase_silhouette_post', 'Same-time silhouette (post) ↑'),
    ('phase_margin_post', 'Direction-template margin (post) ↑'),
    ('phase_purity_post', 'Same-time train-neighbor purity ↑'),
    ('continuity_k5', 'Temporal continuity C(5) ↑'),
    ('time_gap_ratio', 'Time-neighborhood gap ratio ↓'),
    ('within_trial_successor', 'Successor recall @10 ↑'),
    ('continuity_excess', 'Continuity above time shuffle ↑'),
)


def matched_direction_metrics(reference, labels, query, query_labels, *, same_trials=False, k=10):
    """Compare labels at equal physical times; training queries exclude their own trial."""
    if set(labels) != set(range(8)) or set(query_labels) != set(range(8)):
        raise ValueError('All eight directions are required')
    if same_trials and (not np.array_equal(reference, query) or not np.array_equal(labels, query_labels)):
        raise ValueError('Leave-one-trial-out mode requires identical trial order')
    if not 1 <= k < len(reference):
        raise ValueError('Invalid reference neighbor count')
    means = np.stack([reference[labels == d].mean(0) for d in range(8)])
    counts = np.bincount(labels, minlength=8)
    if same_trials and np.any(counts < 2):
        raise ValueError('At least two training trials per direction required')
    result = {key: np.empty(query.shape[:2]) for key in ('phase_silhouette', 'phase_margin', 'phase_purity', 'phase_accuracy')}
    for t in range(query.shape[1]):
        points = query[:, t]
        distances = cdist(points, reference[:, t])
        if same_trials:
            np.fill_diagonal(distances, np.inf)
        neighbors = np.argsort(distances, axis=1, kind='stable')[:, :k]
        result['phase_purity'][:, t] = np.mean(labels[neighbors] == query_labels[:, None], axis=1)
        result['phase_silhouette'][:, t] = silhouette_samples(points, query_labels)
        center_dist = cdist(points, means[:, t])
        if same_trials:
            own = (means[query_labels, t] * counts[query_labels, None] - points) / (counts[query_labels, None] - 1)
            center_dist[np.arange(len(points)), query_labels] = np.linalg.norm(points - own, axis=1)
        own_dist = center_dist[np.arange(len(points)), query_labels].copy()
        result['phase_accuracy'][:, t] = (center_dist.argmin(axis=1) == query_labels).astype(float)
        center_dist[np.arange(len(points)), query_labels] = np.inf
        other = center_dist.min(axis=1)
        denominator = own_dist + other
        result['phase_margin'][:, t] = np.divide(other - own_dist, denominator, out=np.zeros_like(other), where=denominator > 0)
    return result


def shuffled_time_reference(path, permutations):
    rows = [temporal_metrics(path[p], GRID, 10) for p in permutations]
    return {
        key: float(np.mean([r[key] for r in rows])) if all(r[key] is not None for r in rows) else None
        for key in rows[0]
    }


def balanced(rows, field):
    groups = [[r[field] for r in rows if r['direction'] == d and r[field] is not None] for d in range(8)]
    return float(np.mean([np.mean(g) for g in groups])) if all(groups) else None


def report_eval_structure(out, summary, *, methods=PLOT_METHODS):
    lines = [
        '# Separate Comparison of Direction Separation and Trajectory Continuity',
        '',
        '[Joint CSV](structure_joint_summary.csv)',
        '',
        '|Condition|Method|Partition|Metric|3-Seed Mean|Seed SD|',
        '|---|---|---|---|---:|---:|',
    ]
    keys = [k for k, _ in EVAL_STRUCTURE_FIELDS] + ['continuity_k3', 'continuity_k10', 'phase_accuracy_post']
    for condition in ('active', 'passive'):
        for method in methods:
            for partition in ('train', 'test'):
                for field in keys:
                    r = next(
                        r
                        for r in summary
                        if r['method'] == method and r['condition'] == condition and r['partition'] == partition and r['reference'] == 'observed' and r['metric'] == field
                    )
                    if r['value'] is None:
                        continue
                    sd_text = 'NA' if r['seed_sd'] is None else f'{r["seed_sd"]:.4f}'
                    lines.append('|' + '|'.join((condition, PLOT_NAMES[method], partition, field, f'{r["value"]:.4f}', sd_text)) + '|')
    lines += [
        '',
        '[Per-trial](structure_per_trial.csv) · [Time curves](structure_time_curves.csv) · [Protocol](structure_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-structure`.',
    ]
    (out / 'direction_continuity_analysis.md').write_text('\n'.join(lines) + '\n')
    p = out / 'analysis.md'
    if p.exists() and 'direction_continuity_analysis.md' not in p.read_text():
        p.write_text(p.read_text() + '\n## Direction Separation and Continuity\n\n[Separate quantitative comparison](direction_continuity_analysis.md)\n')


def main_eval_structure(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    summaries, per_trial, curves, sources = [], [], [], []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                folder, parts, source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                sources.append(dict(method=method, condition=condition, seed=seed, **source))
                train = parts[0]
                n = len(np.unique(train['trial_index']))
                train_cube = train['features'].reshape(n, len(GRID), 2)
                train_labels = train['direction'].reshape(n, len(GRID))[:, 0]
                saved = folder / 'visualization_analysis'
                protocol = json.loads((saved / 'protocol.json').read_text())
                if sha256(saved / 'geometry_per_trial.csv') != protocol['files_sha256']['geometry_per_trial.csv']:
                    raise ValueError(f'Changed saved geometry: {saved}')
                with (saved / 'geometry_per_trial.csv').open() as stream:
                    old = {int(r['trial_index']): r for r in csv.DictReader(stream)}
                for pi, (part_name, part) in enumerate(zip(('train', 'test'), parts)):
                    ids = np.unique(part['trial_index'])
                    cube = part['features'].reshape(len(ids), len(GRID), 2)
                    labels = part['direction'].reshape(len(ids), len(GRID))[:, 0]
                    info = dict(method=method, condition=condition, seed=seed, partition=part_name)
                    phase = matched_direction_metrics(train_cube, train_labels, cube, labels, same_trials=pi == 0)
                    rows = []
                    null_rows = []
                    for i, path in enumerate(cube):
                        temporal = temporal_metrics(path, GRID, 10)
                        row = dict(**info, trial_index=int(ids[i]), direction=int(labels[i]), **temporal)
                        for key, array in phase.items():
                            row[key + '_all'] = float(array[i].mean())
                            row[key + '_post'] = float(array[i, GRID >= 100].mean())
                        if pi == 1:
                            original = old[int(ids[i])]
                            for key, value in temporal.items():
                                if value is not None and not np.isclose(value, float(original[key]), rtol=0, atol=1e-12):
                                    raise ValueError(f'Cached continuity disagrees: {folder}, {ids[i]}, {key}')
                            row['direction_silhouette'] = float(original['direction_silhouette'])
                            row['train_neighbor_direction_purity'] = float(original['train_neighbor_direction_purity'])
                            rng = np.random.default_rng(20261117 + int(ids[i]) * 100 + (0 if condition == 'active' else 100000))
                            permutations = np.array([rng.permutation(len(GRID)) for _ in range(32)])
                            null = shuffled_time_reference(path, permutations)
                            row['continuity_excess'] = (
                                temporal['continuity_k5'] - null['continuity_k5']
                                if temporal['continuity_k5'] is not None and null['continuity_k5'] is not None
                                else None
                            )
                            null_rows.append(dict(direction=int(labels[i]), **null))
                        else:
                            row['direction_silhouette'] = None
                            row['train_neighbor_direction_purity'] = None
                            row['continuity_excess'] = None
                        rows.append(row)
                    per_trial.extend(rows)
                    for field in rows[0]:
                        if field not in (*info, 'trial_index', 'direction'):
                            summaries.append(dict(**info, reference='observed', metric=field, value=balanced(rows, field)))
                    if null_rows:
                        for field in null_rows[0]:
                            if field != 'direction':
                                summaries.append(dict(**info, reference='time_shuffle', metric=field, value=balanced(null_rows, field)))
                    for t, time in enumerate(GRID):
                        for key, array in phase.items():
                            curves.append(dict(
                                **info,
                                time_index=int(time),
                                time_ms_from_onset=int(time) - 100,
                                metric=key,
                                value=float(np.mean([array[labels == d, t].mean() for d in range(8)])),
                            ))
                print(f'Direction/continuity complete: {method}/{condition}/{seed}', flush=True)
    joint = combine_seed_records(summaries, ('method', 'condition', 'partition', 'reference', 'metric'))
    curve_joint = combine_seed_records(curves, ('method', 'condition', 'partition', 'time_index', 'time_ms_from_onset', 'metric'))
    for name, rows in (('per_seed', summaries), ('joint_summary', joint), ('per_trial', per_trial), ('time_curves', curve_joint)):
        write_csv(out / f'structure_{name}.csv', rows)
    write_json(out / 'structure_protocol.json', dict(
        status='complete',
        methods=list(args.methods),
        seeds=[123, 456, 789],
        scope='existing 2D eval only',
        grid=GRID.tolist(),
        post_onset='original sample index >=100',
        no_encoder_training=True,
        no_new_decoder=True,
        no_pca=True,
        no_alignment=True,
        neighbors=10,
        temporal_null='32 whole-trial internal time permutations; same permutations across algorithms and seeds; point cloud and direction unchanged',
        training_direction_reference='leave own trial out of same-time neighbors and own direction mean',
        test_direction_reference='training trials and training direction means only, at matched original time',
        aggregation='trial scores averaged within direction, then 8 directions equally; mean and sample SD across model seeds',
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
        dependencies_sha256={
            name: sha256(ROOT / name)
            for name in ('monkey_analysis/run_plot_calc.py',)
        },
    ))
    report_eval_structure(out, joint, methods=args.methods)


EVAL_GEOMETRY_PREFIX = 'individual_trials_eval_geometry'
EVENT_BIN = 100
REPRESENTATIVE_SEED = 123
PURITY_K = 30
EVAL_GEOMETRY_METRICS = {
    'post_onset_silhouette': 'Post-onset direction silhouette',
    'train_neighbor_direction_purity': f'Train {PURITY_K}-NN direction purity',
    'continuity_k5': 'Within-trial time continuity (k = 5)',
    'within_trial_successor': 'Next-anchor hit rate (k = 10)',
}


def direction_mean(values, labels):
    return np.stack([values[labels == d].mean(axis=0) for d in np.unique(labels)]).mean(axis=0)


def cached_trial_metrics(folder, source, trial_ids, labels):
    cache = folder / 'visualization_analysis'
    path = cache / 'geometry_per_trial.csv'
    protocol = json.loads((cache / 'protocol.json').read_text())
    if (protocol['status'] != 'complete' or protocol['grid'] != GRID.tolist()
            or protocol['signature']['source'] != source
            or protocol['files_sha256'][path.name] != sha256(path)):
        raise ValueError(f'Stale Eval geometry cache: {cache}')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [(int(row['trial_index']), int(row['direction'])) for row in rows] != list(zip(trial_ids, labels, strict=True)):
        raise ValueError(f'Cache trial labels differ from embeddings: {path}')
    fields = ('direction_silhouette', 'continuity_k5', 'within_trial_successor')
    metrics = {field: np.array([float(row[field]) for row in rows]) for field in fields}
    for field, values in metrics.items():
        low = -1 if field == 'direction_silhouette' else 0
        if not (np.isfinite(values).all() and np.all((values >= low) & (values <= 1))):
            raise ValueError(f'Invalid {field} in {path}')
    return metrics, protocol['files_sha256'][path.name]


def evaluate_eval_geometry(args):
    per_seed, per_trial, per_time, sources = [], [], [], []
    windows, _ = load_eval_window_panels(argparse.Namespace(results=args.results, seeds=[REPRESENTATIVE_SEED]))
    examples, matched = {}, {}
    selected_methods = getattr(args, 'methods', None) or ('geotrinity',)
    for condition, method, seed in product(CONDITIONS, selected_methods, SEEDS):
        folder, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
        dense = method in ('cebra', 'bcne')
        if dense:
            use_dense_coordinates(folder, (train, test), source, method, condition, seed)
        anchors = tuple(test[key] for key in ('trial_index', 'time_index', 'direction'))
        reference = matched.setdefault(condition, anchors)
        if not all(np.array_equal(a, b) for a, b in zip(anchors, reference, strict=True)):
            raise ValueError(f'Mismatched held-out anchors: {folder}')
        trajectory = test['features'].reshape(-1, len(GRID), 2)
        trial_ids = test['trial_index'][::len(GRID)]
        labels = test['direction'][::len(GRID)]
        counts = np.bincount(labels, minlength=8)
        if len(counts) != 8 or np.any(counts == 0):
            raise ValueError(f'Missing held-out directions: {folder}')
        if dense:
            _, rows = geometry_metrics(train, test)
            metrics = {key: np.array([r[key] for r in rows]) for key in ('direction_silhouette', 'continuity_k5', 'within_trial_successor')}
            cache_hash = None
        else:
            metrics, cache_hash = cached_trial_metrics(folder, source, trial_ids, labels)
        neighbors = NearestNeighbors(n_neighbors=PURITY_K, algorithm='brute').fit(train['features'])
        near = neighbors.kneighbors(test['features'], return_distance=False)
        same_direction = train['direction'][near] == test['direction'][:, None]
        metrics['train_neighbor_direction_purity'] = same_direction.mean(axis=1).reshape(-1, len(GRID)).mean(axis=1)
        time_slices = trajectory.transpose(1, 0, 2)
        scores = np.column_stack([silhouette_samples(points, labels) for points in time_slices])
        per_trial_post = scores[:, GRID >= EVENT_BIN].mean(axis=1)
        metrics['post_onset_silhouette'] = per_trial_post
        mean_by_time = direction_mean(scores, labels)
        info = dict(condition=condition, method=method, seed=seed)
        repeated = counts[labels] > 1
        sensitivity = direction_mean(per_trial_post, labels)
        if not repeated.all():
            filtered = [silhouette_samples(points[repeated], labels[repeated]) for points in time_slices[GRID >= EVENT_BIN]]
            sensitivity = direction_mean(np.mean(filtered, axis=0), labels[repeated])
        per_seed.append(dict(
            info,
            test_trials=len(labels),
            post_onset_without_singletons=float(sensitivity),
            **{field: float(direction_mean(values, labels)) for field, values in metrics.items()},
        ))
        for i, trial in enumerate(trial_ids):
            per_trial.append(dict(
                info,
                trial_index=int(trial),
                direction=int(labels[i]),
                **{field: float(values[i]) for field, values in metrics.items()},
            ))
        for time_bin, score in zip(GRID, mean_by_time, strict=True):
            per_time.append(dict(
                info,
                time_bin=int(time_bin),
                time_ms=int(time_bin - EVENT_BIN),
                direction_silhouette=float(score),
            ))
        sources.append(dict(
            info,
            embedding_sha256=source['embedding_sha256'],
            protocol_sha256=source['protocol_sha256'],
            coordinate=source['coordinate'],
            visualization_sha256=source.get('visualization_sha256'),
            geometry_per_trial_sha256=cache_hash,
            test_trials_per_direction=counts.tolist(),
        ))
        if seed == REPRESENTATIVE_SEED:
            full = test.get('full_trajectory', trajectory)
            if method == 'geotrinity':
                panel = windows[condition, 'test', seed]
                full = panel.coordinates.reshape(len(labels), -1, 2)
                sources[-1]['trajectory_sha256'] = sha256(panel.source)
            examples[condition, method] = full, labels
        print(f'{condition}/{method}/seed_{seed}: {len(labels)} test trials', flush=True)
    return per_seed, per_trial, per_time, sources, examples


def main_eval_geometry(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    per_seed, per_trial, per_time, sources, examples = evaluate_eval_geometry(args)
    calc = args.results / 'figures/calc' / EVAL_GEOMETRY_PREFIX
    for name, rows in (('per_seed', per_seed), ('per_trial', per_trial), ('per_time', per_time)):
        write_csv(calc / f'{name}.csv', rows)
    arrays = {}
    for (condition, method), (cube, labels) in examples.items():
        arrays[f'{condition}__{method}__cube'] = cube
        arrays[f'{condition}__{method}__labels'] = labels
    np.savez_compressed(calc / 'trajectories_seed_123.npz', **arrays)
    write_json(calc / 'protocol.json', dict(
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
        grid_bins=GRID.tolist(),
        bin_width_ms=1,
        event_bin=EVENT_BIN,
        seeds=list(SEEDS),
        scope='held-out whole trials, saved 2D coordinates, Euclidean distances',
        post_onset='Same-time silhouette across test trials at each anchor, mean for bins >= 100',
        singleton='Same-time silhouette uses the scikit-learn convention of zero for a singleton trial. '
                  'The sensitivity analysis recomputes silhouette after excluding singleton directions.',
        aggregation='Mean within each direction, then mean across the eight directions. Seeds equally weighted.',
        purity_k=PURITY_K,
        purity=f'Fraction of {PURITY_K} nearest training anchors with the same direction, averaged over all test anchors.',
        continuity='Within each trial, temporal continuity at k=5 and next-anchor hit rate among 10 nearest anchors.',
        trajectories='All test trials at seed 123, all available coordinates per trial. Scores use the shared 29 anchors.',
        training=False,
    ))


EVAL_DIRECTION_TIME_FIELDS = (
    'mean_position_error',
    'point_position_rmse',
    'training_dispersion_ratio',
    'direction_margin',
    'same_time_purity',
    'time_match_mae_ms',
    'time_match_bias_ms',
    'best_time_position_rmse',
    'time_matching_gain',
    'time_match_shuffle_mae_ms',
    'time_match_gain_ms',
)


def direction_time_cells(train, test, train_labels, test_labels):
    """Score every direction/time cell in the original shared coordinate system."""
    _, scale = training_scale(train, train_labels)
    phase = matched_direction_metrics(train, train_labels, test, test_labels)
    rows = []
    for d in range(8):
        reference = train[train_labels == d]
        query = test[test_labels == d]
        if not len(query):
            raise ValueError('Every test direction is required')
        template = reference.mean(0)
        test_mean = query.mean(0)
        squared = np.sum((query - template) ** 2, axis=-1)
        rms = np.sqrt(squared.mean(0))
        expected_variance = (
            np.sum((reference - template) ** 2, axis=(0, 2)) / (len(reference) - 1) * (1 + 1 / len(reference))
            if len(reference) > 1
            else np.full(len(GRID), np.nan)
        )
        distances = np.linalg.norm(query[:, :, None, :] - template[None, None, :, :], axis=-1)
        match = distances.argmin(axis=2)
        best = np.take_along_axis(distances, match[:, :, None], axis=2)[:, :, 0]
        best_rms = np.sqrt(np.mean(best ** 2, axis=0))
        delta = GRID[match] - GRID[None, :]
        shuffled_mae = np.abs(GRID[match][:, :, None] - GRID[None, None, :]).mean(axis=(0, 1))
        for t, time in enumerate(GRID):
            rows.append(dict(
                direction=d,
                time_index=int(time),
                time_ms_from_onset=int(time) - 100,
                train_trials=len(reference),
                test_trials=len(query),
                mean_position_error=float(np.linalg.norm(test_mean[t] - template[t]) / scale),
                point_position_rmse=float(rms[t] / scale),
                training_dispersion_ratio=float(rms[t] / np.sqrt(expected_variance[t])) if expected_variance[t] > 0 else None,
                direction_margin=float(phase['phase_margin'][test_labels == d, t].mean()),
                same_time_purity=float(phase['phase_purity'][test_labels == d, t].mean()),
                time_match_mae_ms=float(np.abs(delta[:, t]).mean()),
                time_match_bias_ms=float(delta[:, t].mean()),
                time_match_shuffle_mae_ms=float(shuffled_mae[t]),
                time_match_gain_ms=float(shuffled_mae[t] - np.abs(delta[:, t]).mean()),
                best_time_position_rmse=float(best_rms[t] / scale),
                time_matching_gain=float(1 - best_rms[t] / rms[t]) if rms[t] > 0 else 0.0,
            ))
    return rows


def report_eval_direction_time(out, overview, *, methods=PLOT_METHODS):
    lines = [
        '# Direction × Time Position Consistency',
        '',
        '|Condition|Method|Period|Position RMSE|Direction Margin|Time Misalignment MAE (ms)|',
        '|---|---|---|---:|---:|---:|',
    ]
    for condition in ('active', 'passive'):
        for method in methods:
            for period in ('all', 'post'):
                group = {
                    r['metric']: r
                    for r in overview
                    if r['method'] == method and r['condition'] == condition and r['period'] == period
                }
                values = [
                    'NA'
                    if group[k]['value'] is None
                    else (
                        f'{group[k]["value"]:.3f} ± {group[k]["seed_sd"]:.3f}'
                        if group[k]['seed_sd'] is not None
                        else f'{group[k]["value"]:.3f}'
                    )
                    for k in ('point_position_rmse', 'direction_margin', 'time_match_mae_ms')
                ]
                lines.append('|' + '|'.join([condition, PLOT_NAMES[method], period] + values) + '|')
    lines += [
        '',
        '[Per-direction/time 3-seed summary](direction_time_joint_summary.csv) · [Per-seed full grid](direction_time_per_seed.csv) · [Overview](direction_time_overview.csv) · [Protocol](direction_time_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-direction-time`.',
    ]
    (out / 'direction_time_analysis.md').write_text('\n'.join(lines) + '\n')
    p = out / 'analysis.md'
    if p.exists() and 'direction_time_analysis.md' not in p.read_text():
        p.write_text(p.read_text() + '\n## Per-Direction, Per-Time Position Consistency\n\n[Direction × time heatmaps and quantification](direction_time_analysis.md)\n')


def main_eval_direction_time(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    cells, sources, behavior = [], [], []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                _, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                a = train['direction'].reshape(-1, len(GRID))[:, 0]
                b = test['direction'].reshape(-1, len(GRID))[:, 0]
                rows = direction_time_cells(
                    train['features'].reshape(-1, len(GRID), 2),
                    test['features'].reshape(-1, len(GRID), 2),
                    a,
                    b,
                )
                cells.extend(dict(method=method, condition=condition, seed=seed, **r) for r in rows)
                sources.append(dict(method=method, condition=condition, seed=seed, **source))
                if method == args.methods[0] and seed == 123:
                    reference = direction_time_cells(
                        train['position'].reshape(-1, len(GRID), 2),
                        test['position'].reshape(-1, len(GRID), 2),
                        a,
                        b,
                    )
                    behavior.extend(dict(condition=condition, **r) for r in reference)
                print(f'Direction/time position complete: {method}/{condition}/{seed}', flush=True)
    scores = [
        {k: r[k] for k in ('method', 'condition', 'seed', 'direction', 'time_index', 'time_ms_from_onset')} | dict(metric=field, value=r[field])
        for r in cells
        for field in EVAL_DIRECTION_TIME_FIELDS
    ]
    joint = combine_seed_records(scores, ('method', 'condition', 'direction', 'time_index', 'time_ms_from_onset', 'metric'))
    write_csv(out / 'direction_time_per_seed.csv', cells)
    write_csv(out / 'direction_time_joint_summary.csv', joint)
    write_csv(out / 'direction_time_behavior_reference.csv', behavior)
    overview = []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                for period in ('all', 'post'):
                    selected = [
                        r
                        for r in cells
                        if r['method'] == method and r['condition'] == condition and r['seed'] == seed and (period == 'all' or r['time_index'] >= 100)
                    ]
                    for field in EVAL_DIRECTION_TIME_FIELDS:
                        values = [r[field] for r in selected if r[field] is not None]
                        overview.append(dict(
                            method=method,
                            condition=condition,
                            seed=seed,
                            period=period,
                            metric=field,
                            value=float(np.mean(values)) if values else None,
                        ))
    overview = combine_seed_records(overview, ('method', 'condition', 'period', 'metric'))
    write_csv(out / 'direction_time_overview.csv', overview)
    write_json(out / 'direction_time_protocol.json', dict(
        status='complete',
        scope='existing 2D eval only',
        methods=list(args.methods),
        seeds=[123, 456, 789],
        grid=GRID.tolist(),
        metrics=list(EVAL_DIRECTION_TIME_FIELDS),
        no_encoder_training=True,
        no_alignment=True,
        no_pca=True,
        normalization='direction-balanced global RMS radius of training samples, separately for each fitted model',
        aggregation='within each direction/time: all heldout trials; scores then averaged over model seeds, never coordinates',
        uncertainty='SD across seeds is computational variation; passive 90 degree has only one heldout trial',
        behavior_reference='same original hand-position metric, computed once per condition; not three independent behavior runs',
        dispersion_reference='sqrt((1+1/n_train)*trace(unbiased training covariance)); undefined zero dispersion left missing',
        time_match='nearest training mean position among all 29 times within correct direction; first index breaks ties; matched time minus query time',
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
    ))
    report_eval_direction_time(out, overview, methods=args.methods)


EVAL_VISUAL_FEATURES_METRICS = (
    ('trajectory_silhouette', 'Whole-trial direction separation ↑'),
    ('region_margin', 'Train/test direction-region margin ↑'),
    ('excess_position_distance', 'Excess train/test displacement ↓'),
)


def visual_features(train, test, labels, query_labels):
    """Return trial scores and direction-balanced summaries without alignment."""
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    labels = np.asarray(labels)
    query_labels = np.asarray(query_labels)
    if train.ndim != 3 or test.shape[1:] != train.shape[1:] or train.shape[2] != 2:
        raise ValueError('Expected matching trial × time × 2 arrays')
    if set(labels) != set(range(8)) or set(query_labels) != set(range(8)):
        raise ValueError('All eight directions are required')
    if any(np.sum(labels == d) < 2 for d in range(8)):
        raise ValueError('At least two training trials per direction required')
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError('Nonfinite coordinates')
    _, scale = training_scale(train, labels)
    nt = train.shape[1]
    flat_train = train.reshape(len(train), -1)
    flat_test = test.reshape(len(test), -1)
    distances = cdist(flat_test, flat_test) / np.sqrt(nt)
    np.fill_diagonal(distances, 0.0)
    silhouette = silhouette_samples(distances, query_labels, metric='precomputed')
    cross = cdist(flat_test, flat_train) / (np.sqrt(nt) * scale)
    internal = cdist(flat_train, flat_train) / (np.sqrt(nt) * scale)
    baselines = {}
    for d in range(8):
        within = internal[np.ix_(labels == d, labels == d)]
        baselines[d] = float(within[~np.eye(len(within), dtype=bool)].mean())
    rows = []
    curves = []
    for i, path in enumerate(test):
        point_distances = cdist(path, train.reshape(-1, 2)).reshape(nt, len(train), nt)
        nearest = point_distances.min(axis=2)
        regions = np.stack([nearest[:, labels == d].mean(axis=1) for d in range(8)], axis=1)
        d = int(query_labels[i])
        own = regions[:, d].copy()
        regions[:, d] = np.inf
        wrong = regions.min(axis=1)
        denominator = own + wrong
        margin = np.divide(wrong - own, denominator, out=np.zeros(nt), where=denominator > 0)
        distance = float(cross[i, labels == d].mean())
        rows.append(dict(
            trial_index=i,
            direction=d,
            trajectory_silhouette=float(silhouette[i]),
            region_margin=float(margin.mean()),
            excess_position_distance=distance - baselines[d],
            test_to_train_distance=distance,
            training_internal_distance=baselines[d],
        ))
        curves.extend(dict(trial_index=i, direction=d, time_offset=t, region_margin=float(margin[t])) for t in range(nt))
    summary = {
        key: float(np.mean([np.mean([r[key] for r in rows if r['direction'] == d]) for d in range(8)]))
        for key, _ in EVAL_VISUAL_FEATURES_METRICS
    }
    return rows, curves, summary


def report_eval_visual_features(out, joint, *, methods=PLOT_METHODS):
    lines = [
        '# 2D Eval Metrics Corresponding to Visual Features',
        '',
        '[Full summary](visual_features_joint_summary.csv)',
        '',
        '|Condition|Method|Period|Trajectory Separation ↑|Region Margin ↑|Excess Shift ↓|',
        '|---|---|---|---:|---:|---:|',
    ]
    for period in ('post', 'all'):
        for condition in ('active', 'passive'):
            for method in methods:
                group = {
                    r['metric']: r
                    for r in joint
                    if r['period'] == period and r['condition'] == condition and r['method'] == method
                }
                values = [
                    'NA'
                    if group[k]['value'] is None
                    else (
                        f'{group[k]["value"]:.3f} ± {group[k]["seed_sd"]:.3f}'
                        if group[k]['seed_sd'] is not None
                        else f'{group[k]["value"]:.3f}'
                    )
                    for k, _ in EVAL_VISUAL_FEATURES_METRICS
                ]
                lines.append('|' + '|'.join([condition, PLOT_NAMES[method], period] + values) + '|')
    lines += [
        '',
        '[Per-trial scores](visual_features_per_trial.csv) · [Region margin time curves](visual_features_time_curves.csv) · [Protocol and provenance](visual_features_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-visual-features`.',
    ]
    (out / 'visual_features_analysis.md').write_text('\n'.join(lines) + '\n')
    index = out / 'analysis.md'
    if index.exists() and 'visual_features_analysis.md' not in index.read_text():
        index.write_text(index.read_text() + '\n## Metrics Mapped to Visual Features\n\n[Trajectory separation, direction region match, and excess shift](visual_features_analysis.md)\n')


def main_eval_visual_features(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    scores, trials, curves, sources = [], [], [], []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                _, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                a = train['features'].reshape(-1, len(GRID), 2)
                b = test['features'].reshape(-1, len(GRID), 2)
                labels = train['direction'].reshape(-1, len(GRID))[:, 0]
                query_labels = test['direction'].reshape(-1, len(GRID))[:, 0]
                ids = test['trial_index'].reshape(-1, len(GRID))[:, 0]
                sources.append(dict(method=method, condition=condition, seed=seed, **source))
                for period, mask in (('post', GRID >= 100), ('all', np.ones(len(GRID), dtype=bool))):
                    info = dict(method=method, condition=condition, seed=seed, period=period)
                    rows, time_rows, summary = visual_features(a[:, mask], b[:, mask], labels, query_labels)
                    trials.extend(dict(**info, **(r | {'trial_index': int(ids[r['trial_index']])})) for r in rows)
                    curves.extend(
                        dict(
                            **info,
                            trial_index=int(ids[r['trial_index']]),
                            direction=r['direction'],
                            time_index=int(GRID[mask][r['time_offset']]),
                            region_margin=r['region_margin'],
                        )
                        for r in time_rows
                    )
                    scores.extend(dict(**info, metric=key, value=value) for key, value in summary.items())
                print(f'Visual features: {method}/{condition}/{seed}', flush=True)
    joint = combine_seed_records(scores, ('method', 'condition', 'period', 'metric'))
    write_csv(out / 'visual_features_per_seed.csv', scores)
    write_csv(out / 'visual_features_joint_summary.csv', joint)
    write_csv(out / 'visual_features_per_trial.csv', trials)
    write_csv(out / 'visual_features_time_curves.csv', curves)
    write_json(out / 'visual_features_protocol.json', dict(
        status='complete',
        methods=list(args.methods),
        seeds=[123, 456, 789],
        sources=sources,
        primary_period='GRID >= 100; 24 anchors, 10 to 470 ms after onset',
        sensitivity_period='all 29 anchors',
        coordinate_policy='original shared 2D coordinates; no alignment, no new PCA, no encoder training',
        silhouette='test whole-trial synchronous RMS-distance silhouette; singleton class score=0',
        region_margin='mean across test times of (nearest wrong direction distance - correct direction distance) / sum; direction distance averages each training trial nearest trajectory-point distance; no true-time conditioning',
        excess_distance='mean test/train same-direction synchronous trajectory RMS distance minus mean distinct training/training same-direction RMS distance; both divided by direction-balanced training RMS radius within the selected period',
        aggregation='test trials averaged within each direction, then eight directions equally; three-seed mean and sample SD; no coordinate averaging',
        uncertainty='model seed SD; same biological trials reused, not independent biological replicates; passive 90 degrees has one test trial',
        implementation_sha256=sha256(Path(__file__)),
    ))
    report_eval_visual_features(out, joint, methods=args.methods)


DYNAMICS_METRICS = ('direction_sw_angle_rho', 'flow_similarity_r', 'speed_profile_r')
DYNAMICS_SHIFTS = (-6, -5, -4, 4, 5, 6)


def projection_axes(dim, count, seed=20261116):
    if dim == 2:
        angles = np.arange(count) * np.pi * ((np.sqrt(5) - 1) / 2)
        return np.column_stack((np.cos(angles), np.sin(angles)))
    axes = np.random.default_rng(seed + dim).normal(size=(count, dim))
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def transport_1d_sorted(a, b):
    """Exact W1 for every projection of two uniformly weighted empirical measures."""
    n, m = len(a), len(b)
    edges = np.unique(np.r_[np.arange(n + 1) / n, np.arange(m + 1) / m])
    mid = (edges[1:] + edges[:-1]) / 2
    ia = np.minimum((mid * n).astype(int), n - 1)
    ib = np.minimum((mid * m).astype(int), m - 1)
    return np.diff(edges) @ np.abs(a[ia] - b[ib])


def direction_transport(cube, labels, projections):
    """Keep every trial/time sample; center and scale all directions together."""
    groups = [cube[labels == d].reshape(-1, cube.shape[-1]) for d in range(8)]
    if any(len(g) == 0 for g in groups):
        raise ValueError('All eight directions required')
    center = np.mean([g.mean(0) for g in groups], axis=0)
    scale = np.sqrt(np.mean([np.mean(np.sum((g - center) ** 2, axis=1)) for g in groups]))
    if not scale > 0:
        raise ValueError('Constant representation')
    axes = projection_axes(cube.shape[-1], projections)
    projected = [np.sort(((g - center) / scale) @ axes.T, axis=0) for g in groups]
    pairs = []
    for a in range(8):
        for b in range(a + 1, 8):
            costs = transport_1d_sorted(projected[a], projected[b])
            pairs.append(dict(
                direction_a=a,
                direction_b=b,
                angle_degrees=min(b - a, 8 - (b - a)) * 45,
                sw1=float(costs[:projections // 2].mean()),
                sw1_double_projections=float(costs.mean()),
                points_a=len(groups[a]),
                points_b=len(groups[b]),
            ))
    return pairs, dict(center=center.tolist(), rms_scale=float(scale))


def increment_similarity(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    good = (na > max(float(na.max()), 1e-30) * 1e-12) & (nb > max(float(nb.max()), 1e-30) * 1e-12)
    a = a[good]
    b = b[good]
    na = na[good]
    nb = nb[good]
    if len(a) < 3:
        return None, int(good.sum())
    upper = np.triu_indices(len(a), 1)
    ca = (a / na[:, None]) @ (a / na[:, None]).T
    cb = (b / nb[:, None]) @ (b / nb[:, None]).T
    return correlation(ca[upper], cb[upper]), int(good.sum())


def trial_dynamics(z, hand, grid=GRID):
    dz = np.diff(z, axis=0)
    dh = np.diff(hand, axis=0)
    dt = np.diff(grid) / 1000
    speed = np.linalg.norm(dz, axis=1) / dt
    target = np.linalg.norm(dh, axis=1) / dt
    flow, valid = increment_similarity(dz, dh)
    speed_r = correlation(speed, target)
    speed_null = [correlation(speed, np.roll(target, s)) for s in DYNAMICS_SHIFTS]
    flow_null = [increment_similarity(dz, np.roll(dh, s, axis=0))[0] for s in DYNAMICS_SHIFTS]
    avg = lambda values: float(np.mean(values)) if all(v is not None for v in values) else None
    sn, fn = avg(speed_null), avg(flow_null)
    row = dict(
        flow_similarity_r=flow,
        speed_profile_r=speed_r,
        valid_increments=valid,
        flow_shift_mean=fn,
        flow_shift_delta=flow - fn if flow is not None and fn is not None else None,
        speed_shift_mean=sn,
        speed_shift_delta=speed_r - sn if speed_r is not None and sn is not None else None,
    )
    return row, speed, target


def direction_balanced(rows, metric):
    groups = [[r[metric] for r in rows if r['direction'] == d and r[metric] is not None] for d in range(8)]
    return (
        float(np.mean([np.mean(g) for g in groups])) if all(groups) else None,
        sum(bool(g) for g in groups),
        sum(len(g) for g in groups),
    )


def report_dynamics(out, summary):
    lines = [
        '# Full Individual-Trial: Distribution Distance and Movement Dynamics Preservation',
        '',
        '[Joint CSV](dynamics_joint_summary.csv) · [Per-seed CSV](dynamics_per_seed.csv)',
        '',
        'Uses existing default models only (Active 193 trials, Passive 171 trials, seeds 123/456/789), retaining 29 raw time anchors at 10, 30, ..., 570 ms per trial. Native hidden layers and original 2D model outputs are evaluated separately; GeoTrinity 2D uses LMDS without refitting projections.',
        '',
        '|Space|Condition|Method|Dimensions|Metric|Mean|Seed SD|Valid Seeds|',
        '|---|---|---|---:|---|---:|---:|---:|',
    ]
    for r in summary:
        fmt = lambda v: 'NA' if v is None else f'{v:.4f}'
        lines.append(
            f'|{r["space"]}|{r["condition"]}|{r["method"]}|{r["dimensions"]}|{r["metric"]}|{fmt(r["value"])}|{fmt(r["seed_sd"])}|{r["valid_seeds"]}|'
        )
    lines += [
        '',
        '[Per-trial](dynamics_per_trial.csv) · [Direction pairs](dynamics_direction_pairs.csv) · [Per-interval speed](dynamics_speed_per_interval.csv) · [Protocol and provenance](dynamics_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py dynamics-metrics`.',
    ]
    (out / 'dynamics_analysis.md').write_text('\n'.join(lines) + '\n')
    index = out / 'analysis.md'
    if index.exists() and 'dynamics_analysis.md' not in index.read_text():
        index.write_text(index.read_text() + '\n## Distribution Distance and Movement Dynamics Preservation\n\n[Three additional dynamics comparisons](dynamics_analysis.md)\n')


def main_dynamics(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--projections', type=int, default=512, help='Primary projection count; sensitivity doubles this')
    _add_methods_arg(parser, choices=NATIVE_METHODS)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, NATIVE_METHODS)
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    if args.projections < 32:
        parser.error('Use at least 32 projections')
    scores, all_trials, all_pairs, all_speeds, sources, normalization = [], [], [], [], [], []
    hand_transport = {}
    for condition in ('active', 'passive'):
        for seed in (123, 456, 789):
            for method in args.methods:
                _, native, hand, labels, source = load_full(args.results, args.data_root, method, condition, seed)
                saved, manifest = load_bundle(args.results, method, 'individual_trials', condition, seed)
                key = 'latent_lmds' if method == 'geotrinity' else 'embedding'
                low = aligned_trials(saved[key], saved['trial_index'], saved['time_index'], saved['direction'], labels, GRID)
                sources.append(dict(**source, visualization_key=key, visualization_embedding_sha256=manifest['embedding_sha256']))
                if condition not in hand_transport:
                    hand_transport[condition] = direction_transport(hand, labels, args.projections * 2)[0]
                hp = hand_transport[condition]
                for space, cube in (('native', native), ('2d', low)):
                    info = dict(space=space, method=method, condition=condition, seed=seed, dimensions=cube.shape[-1])
                    pairs, norm = direction_transport(cube, labels, args.projections * 2)
                    normalization.append(dict(**info, **norm))
                    angle = [r['angle_degrees'] for r in pairs]
                    dist = [r['sw1'] for r in pairs]
                    sensitivity = [r['sw1_double_projections'] for r in pairs]
                    metrics = dict(
                        direction_sw_angle_rho=correlation(dist, angle, True),
                        direction_sw_angle_rho_double=correlation(sensitivity, angle, True),
                        sw_projection_agreement=correlation(dist, sensitivity, True),
                        direction_sw_behavior_rho=correlation(dist, [r['sw1'] for r in hp], True),
                    )
                    all_pairs.extend(dict(**info, **r, hand_sw1=h['sw1']) for r, h in zip(pairs, hp))
                    trials = []
                    for i, (z, h) in enumerate(zip(cube, hand)):
                        row, sp, hsp = trial_dynamics(z, h)
                        trials.append(dict(**info, trial_index=i, direction=int(labels[i]), **row))
                        all_speeds.extend(
                            dict(
                                **info,
                                trial_index=i,
                                direction=int(labels[i]),
                                interval_start=int(GRID[j]),
                                interval_end=int(GRID[j + 1]),
                                speed=float(v),
                                hand_speed=float(hsp[j]),
                            )
                            for j, v in enumerate(sp)
                        )
                    all_trials.extend(trials)
                    for metric in ('flow_similarity_r', 'speed_profile_r', 'flow_shift_mean', 'flow_shift_delta', 'speed_shift_mean', 'speed_shift_delta'):
                        value, valid_dirs, valid_trials = direction_balanced(trials, metric)
                        scores.append(dict(**info, metric=metric, value=value, valid_directions=valid_dirs, valid_trials=valid_trials))
                    for metric, value in metrics.items():
                        scores.append(dict(**info, metric=metric, value=value, valid_directions=8, valid_trials=len(labels)))
                    print(f'Complete: {space}/{method}/{condition}/{seed}', flush=True)
    summary = combine_seed_records(scores, ('space', 'method', 'condition', 'dimensions', 'metric'))
    for filename, rows in (
        ('per_seed', scores),
        ('joint_summary', summary),
        ('per_trial', all_trials),
        ('direction_pairs', all_pairs),
        ('speed_per_interval', all_speeds),
    ):
        write_csv(out / f'dynamics_{filename}.csv', rows)
    write_json(out / 'dynamics_protocol.json', dict(
        status='complete',
        scope='full_individual_trials',
        seeds=[123, 456, 789],
        methods=list(NATIVE_METHODS),
        spaces=['native', '2d'],
        grid=GRID.tolist(),
        primary_metrics=list(DYNAMICS_METRICS),
        primary_projections=args.projections,
        sensitivity_projections=args.projections * 2,
        projection_seed=20261116,
        transport='Sliced Wasserstein-1; exact 1D empirical W1 per projection; not full multidimensional OT',
        weights='Uniform trial and time within each direction; direction-balanced global RMS scale; no per-direction normalization',
        derivative='Forward difference of matched saved samples over actual 20-ms interval; no smoothing or trial-boundary differences',
        zero_increments='Exclude paired increments with either norm <= 1e-12 of within-trial maximum for cosine only; retain all for speed',
        shift_control=dict(shifts=list(DYNAMICS_SHIFTS), units='20-ms intervals', operation='circularly roll hand increments/speed within trial; sensitivity only'),
        aggregation='Within each seed, average trials within each direction then equal-weight all 8 directions; mean and sample SD across 3 seeds',
        no_training=True,
        no_decoding=True,
        no_new_pca=True,
        no_sample_subsampling=True,
        sources=sources,
        normalization=normalization,
        implementation_sha256=sha256(Path(__file__)),
        dependencies_sha256={
            name: sha256(ROOT / name)
            for name in ('monkey_analysis/run_plot_calc.py',)
        },
    ))
    report_dynamics(out, summary)


EVAL_CONSISTENCY_METRICS = (
    ('trial_template_nrmse', 'Trial-to-train template NRMSE ↓'),
    ('direction_template_r2', 'Direction-template R² ↑'),
    ('temporal_geometry_r', 'Within-direction time geometry r ↑'),
    ('direction_geometry_rho', 'Between-direction geometry ρ ↑'),
    ('time_match_mae_ms', 'Same-direction time-match MAE (ms) ↓'),
    ('conditional_sw1', 'Conditional distribution SW1 ↓'),
)



def compare_sets(train, test, train_labels, test_labels, center, scale, axes):
    """Use original coordinates; only the shared training-fitted unit is normalized."""
    a = np.stack([train[train_labels == d].mean(0) for d in range(8)])
    b = np.stack([test[test_labels == d].mean(0) for d in range(8)])
    trials = []
    directions = []
    for d in range(8):
        indices = np.flatnonzero(test_labels == d)
        if not len(indices):
            raise ValueError('Every test direction is required')
        for i in indices:
            error = np.sqrt(np.mean(np.sum((test[i] - a[d]) ** 2, axis=-1))) / scale
            nearest = np.argmin(cdist(test[i], a[d]), axis=1)
            trials.append(dict(
                trial_index=int(i),
                direction=d,
                template_nrmse=float(error),
                time_match_mae_ms=float(np.mean(np.abs(GRID - GRID[nearest]))),
            ))
        x = ((train[train_labels == d].reshape(-1, 2) - center) / scale) @ axes.T
        y = ((test[indices].reshape(-1, 2) - center) / scale) @ axes.T
        sw = transport_1d_sorted(np.sort(x, axis=0), np.sort(y, axis=0))
        directions.append(dict(
            direction=d,
            train_trials=int(np.sum(train_labels == d)),
            test_trials=len(indices),
            template_nrmse=float(np.sqrt(np.mean(np.sum((b[d] - a[d]) ** 2, axis=-1))) / scale),
            temporal_geometry_r=correlation(pdist(a[d]), pdist(b[d])),
            conditional_sw1=float(sw[:len(sw) // 2].mean()),
            conditional_sw1_double=float(sw.mean()),
        ))
    balanced = lambda field: float(np.mean([np.mean([r[field] for r in trials if r['direction'] == d]) for d in range(8)]))
    shape = [r['temporal_geometry_r'] for r in directions]
    result = dict(
        trial_template_nrmse=balanced('template_nrmse'),
        direction_template_r2=regression_row(b.reshape(-1, 2), a.reshape(-1, 2))['r2'],
        temporal_geometry_r=float(np.mean(shape)) if all(v is not None for v in shape) else None,
        direction_geometry_rho=correlation(pdist(a.reshape(8, -1)), pdist(b.reshape(8, -1)), True),
        time_match_mae_ms=balanced('time_match_mae_ms'),
        conditional_sw1=float(np.mean([r['conditional_sw1'] for r in directions])),
        conditional_sw1_double=float(np.mean([r['conditional_sw1_double'] for r in directions])),
    )
    return result, directions, trials


def split_training(labels, test_labels, rng):
    reference = []
    query = []
    for d in range(8):
        candidates = rng.permutation(np.flatnonzero(labels == d))
        count = int(np.sum(test_labels == d))
        if count < 1 or len(candidates) <= count:
            raise ValueError('Too few trials for disjoint matched-count reference')
        query.extend(candidates[:count])
        reference.extend(candidates[count:])
    return np.sort(reference), np.sort(query)


def report_eval_consistency(out, joint, *, methods=PLOT_METHODS):
    lines = [
        '# Train-Test Consistency',
        '',
        '[Joint CSV](consistency_joint_summary.csv)',
        '',
        'Uses original 2D eval coordinates from the same trained model without rotating, translating, rescaling, Procrustes-aligning, or re-embedding the test set. Each model is normalized solely by its direction-balanced training RMS radius.',
        '',
        '|Condition|Method|Metric|Test Mean|Seed SD|In-Train Reference Mean|',
        '|---|---|---|---:|---:|---:|',
    ]
    fmt = lambda v: 'NA' if v is None else f'{v:.4f}'
    for condition in ('active', 'passive'):
        for method in methods:
            for field, _ in EVAL_CONSISTENCY_METRICS:
                r = next(r for r in joint if r['method'] == method and r['condition'] == condition and r['metric'] == field and r['reference'] == 'observed')
                b = next(r for r in joint if r['method'] == method and r['condition'] == condition and r['metric'] == field and r['reference'] == 'train_split')
                lines.append('|' + '|'.join((condition, PLOT_NAMES[method], field, fmt(r['value']), fmt(r['seed_sd']), fmt(b['value']))) + '|')
    lines += [
        '',
        '[Per-direction](consistency_per_direction.csv) · [Per-test-trial](consistency_per_trial.csv) · [Per-seed](consistency_per_seed.csv) · [Protocol](consistency_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-consistency`.',
    ]
    (out / 'train_test_consistency.md').write_text('\n'.join(lines) + '\n')
    index = out / 'analysis.md'
    if index.exists() and 'train_test_consistency.md' not in index.read_text():
        index.write_text(index.read_text() + '\n## Train-Test Consistency\n\n[Consistency analysis and reference](train_test_consistency.md)\n')


def main_eval_consistency(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    axes = projection_axes(2, 256)
    scores, direction_rows, trial_rows, sources, split_records, all_controls = [], [], [], [], {}, []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                _, (train, test), source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                n = len(np.unique(train['trial_index']))
                m = len(np.unique(test['trial_index']))
                x = train['features'].reshape(n, len(GRID), 2)
                y = test['features'].reshape(m, len(GRID), 2)
                labels = train['direction'].reshape(n, len(GRID))[:, 0]
                query_labels = test['direction'].reshape(m, len(GRID))[:, 0]
                center, scale = training_scale(x, labels)
                observed, per_direction, per_trial = compare_sets(x, y, labels, query_labels, center, scale, axes)
                info = dict(method=method, condition=condition, seed=seed)
                scores.extend(dict(**info, reference='observed', metric=k, value=v) for k, v in observed.items())
                direction_rows.extend(dict(**info, **r) for r in per_direction)
                ids = np.unique(test['trial_index'])
                trial_rows.extend(dict(**info, **(r | dict(trial_index=int(ids[r['trial_index']])))) for r in per_trial)
                rng = np.random.default_rng(20261117 + (0 if condition == 'active' else 1000))
                control = []
                splits = []
                for repeat in range(32):
                    fit, query = split_training(labels, query_labels, rng)
                    result, _, _ = compare_sets(x[fit], x[query], labels[fit], labels[query], center, scale, axes)
                    control.append(result)
                    all_controls.extend(dict(**info, repeat=repeat, metric=k, value=v) for k, v in result.items())
                    splits.append(dict(
                        reference_ids=np.unique(train['trial_index'])[fit].tolist(),
                        query_ids=np.unique(train['trial_index'])[query].tolist(),
                    ))
                if condition in split_records:
                    if split_records[condition] != splits:
                        raise ValueError('Across-model pseudo-splits differ')
                else:
                    split_records[condition] = splits
                for field in observed:
                    values = [r[field] for r in control]
                    value = float(np.mean(values)) if all(v is not None for v in values) else None
                    scores.append(dict(**info, reference='train_split', metric=field, value=value))
                sources.append(dict(
                    **info,
                    source=source,
                    center=center.tolist(),
                    scale=scale,
                    train_trials=n,
                    test_trials=m,
                    train_counts=np.bincount(labels, minlength=8).tolist(),
                    test_counts=np.bincount(query_labels, minlength=8).tolist(),
                ))
                print(f'Consistency complete: {method}/{condition}/{seed}', flush=True)
    joint = combine_seed_records(scores, ('method', 'condition', 'reference', 'metric'))
    for name, rows in (
        ('per_seed', scores),
        ('joint_summary', joint),
        ('per_direction', direction_rows),
        ('per_trial', trial_rows),
        ('train_split_repeats', all_controls),
    ):
        write_csv(out / f'consistency_{name}.csv', rows)
    write_json(out / 'consistency_reference_splits.json', split_records)
    write_json(out / 'consistency_protocol.json', dict(
        status='complete',
        scope='existing 2D eval only',
        methods=list(args.methods),
        seeds=[123, 456, 789],
        grid=GRID.tolist(),
        no_model_training=True,
        no_test_alignment=True,
        no_pca=True,
        normalization='One direction-balanced RMS radius and center from all original training samples; same unit in all controls',
        reference='32 disjoint stratified training-only pseudo-holdouts; query trial counts match actual test in each direction; reference is remaining training trials',
        reference_limit='Pseudo-reference has fewer trials than actual full-training reference; descriptive noise reference, not a p value or an exact matched-size null',
        projections=128,
        sensitivity_projections=256,
        template_r2='Mean per-coordinate R2, train direction/time mean is prediction of heldout direction/time mean; no fitted mapping',
        time_match='For each test point, nearest time on training mean trajectory of its true direction; Euclidean distance, first index breaks ties',
        distribution='Per-direction sliced W1 with all trial/time points; average eight directions',
        primary_metrics=[k for k, _ in EVAL_CONSISTENCY_METRICS],
        sources=sources,
        implementation_sha256=sha256(Path(__file__)),
    ))
    report_eval_consistency(out, joint, methods=args.methods)

BANDWIDTH_FACTORS = (0.5, 1.0, 2.0)
NEIGHBORS = (5, 10, 20, 50)


def density_overlap(cube, labels, *, bandwidth, bounds, resolution=257):
    """Gaussian-smoothed histograms approximate equal-bandwidth 2D KDE."""
    if bandwidth <= 0 or resolution < 3:
        raise ValueError('Positive bandwidth and grid resolution >=3 required')
    edges = np.linspace(*bounds, resolution + 1)
    step = edges[1] - edges[0]
    clouds = []
    masses = []
    for d in range(8):
        points = cube[labels == d].reshape(-1, 2)
        if not len(points):
            raise ValueError('All eight directions required')
        hist = np.histogram2d(points[:, 0], points[:, 1], bins=(edges, edges))[0]
        if int(hist.sum()) != len(points):
            raise ValueError('Integration grid omitted points')
        smooth = gaussian_filter(hist / len(points), bandwidth / step, mode='constant', truncate=6.0)
        masses.append(float(smooth.sum()))
        clouds.append(smooth / smooth.sum())
    pairs = [
        dict(direction_a=a, direction_b=b, overlap=float(np.minimum(clouds[a], clouds[b]).sum()))
        for a in range(8)
        for b in range(a + 1, 8)
    ]
    return pairs, masses


def cross_trial_purity(cube, labels, neighbors=NEIGHBORS):
    """Point kNN purity, excluding all positions from the query's own trial."""
    n, nt, _ = cube.shape
    if len(labels) != n or set(labels) != set(range(8)) or not np.isfinite(cube).all():
        raise ValueError('Finite points and all eight trial directions required')
    if min(neighbors) < 1 or max(neighbors) > (n - 1) * nt:
        raise ValueError('Requested k exceeds cross-trial candidates')
    points = cube.reshape(-1, 2)
    ids = np.repeat(np.arange(n), nt)
    point_labels = np.repeat(labels, nt)
    values = {k: np.empty(len(points)) for k in neighbors}
    for start in range(0, len(points), 128):
        end = min(start + 128, len(points))
        distances = cdist(points[start:end], points, metric='sqeuclidean')
        distances[ids[start:end, None] == ids[None, :]] = np.inf
        same = point_labels[start:end, None] == point_labels[None, :]
        thresholds = np.partition(distances, [k - 1 for k in neighbors], axis=1)
        for k in neighbors:
            cutoff = thresholds[:, k - 1, None]
            less = distances < cutoff
            equal = distances == cutoff
            fraction = (k - less.sum(axis=1)) / equal.sum(axis=1)
            values[k][start:end] = ((less & same).sum(axis=1) + fraction * (equal & same).sum(axis=1)) / k
    rows = []
    for k in neighbors:
        trial_purity = values[k].reshape(n, nt).mean(axis=1)
        for i, d in enumerate(labels):
            baseline = (np.sum(labels == d) - 1) / (n - 1)
            rows.append(dict(
                trial_index=i,
                direction=int(d),
                k=k,
                purity=float(trial_purity[i]),
                null_purity=float(baseline),
                adjusted_purity=float((trial_purity[i] - baseline) / (1 - baseline)),
            ))
    return rows


def report_eval_pointcloud(out, joint, *, methods=PLOT_METHODS):
    lines = [
        '# 2D Direction Point-Cloud Partitioning: Overlap and Cross-Trial Local Purity',
        '',
        '[Multiscale full results](pointcloud_joint_summary.csv)',
        '',
        '|Condition|Method|Split|Point-Cloud Overlap ↓|Local Purity ↑|Adjusted Purity ↑|',
        '|---|---|---|---:|---:|---:|',
    ]
    for condition in ('active', 'passive'):
        for method in methods:
            for partition in ('train', 'test'):
                selected = [
                    r
                    for r in joint
                    if r['condition'] == condition and r['method'] == method and r['partition'] == partition and r['period'] == 'post'
                ]
                vals = []
                for metric, parameter in (('density_overlap', 1.0), ('purity', 20), ('adjusted_purity', 20)):
                    r = next(r for r in selected if r['metric'] == metric and r['parameter'] == parameter)
                    vals.append(
                        'NA'
                        if r['value'] is None
                        else (f'{r["value"]:.3f} ± {r["seed_sd"]:.3f}' if r['seed_sd'] is not None else f'{r["value"]:.3f}')
                    )
                lines.append('|' + '|'.join([condition, PLOT_NAMES[method], partition] + vals) + '|')
    lines += [
        '',
        '[Per-direction-pair overlap](pointcloud_direction_pairs.csv) · [Per-trial purity](pointcloud_purity_per_trial.csv) · [Protocol and provenance](pointcloud_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py eval-pointcloud`.',
    ]
    (out / 'pointcloud_analysis.md').write_text('\n'.join(lines) + '\n')
    index = out / 'analysis.md'
    if index.exists() and 'pointcloud_analysis.md' not in index.read_text():
        index.write_text(index.read_text() + '\n## Direction Point-Cloud Partitioning\n\n[Point-cloud overlap and cross-trial local purity](pointcloud_analysis.md)\n')


def main_eval_pointcloud(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc/individual_trials_eval_analysis'
    out.mkdir(parents=True, exist_ok=True)
    scores, pairs, trials, sources, grid_checks = [], [], [], [], []
    for method in args.methods:
        for condition in ('active', 'passive'):
            for seed in (123, 456, 789):
                _, parts, source = load_run(args.results, args.data_root, method, condition, seed, space='visualization')
                sources.append(dict(method=method, condition=condition, seed=seed, **source))
                cubes = [p['features'].reshape(-1, len(GRID), 2) for p in parts]
                labels = [p['direction'].reshape(-1, len(GRID))[:, 0] for p in parts]
                ids = [p['trial_index'].reshape(-1, len(GRID))[:, 0] for p in parts]
                for period, mask in (('post', GRID >= 100), ('all', np.ones(len(GRID), dtype=bool))):
                    center, scale = training_scale(cubes[0][:, mask], labels[0])
                    normalized = [(x[:, mask] - center) / scale for x in cubes]
                    bandwidth = 1 / np.sqrt(2) * len(cubes[0]) ** (-1 / 6)
                    allpoints = np.concatenate([x.reshape(-1, 2) for x in normalized])
                    padding = 6 * bandwidth * max(BANDWIDTH_FACTORS)
                    bounds = (float(allpoints.min() - padding), float(allpoints.max() + padding))
                    for pi, partition in enumerate(('train', 'test')):
                        info = dict(method=method, condition=condition, seed=seed, period=period, partition=partition)
                        for factor in BANDWIDTH_FACTORS:
                            overlap, mass = density_overlap(normalized[pi], labels[pi], bandwidth=bandwidth * factor, bounds=bounds)
                            if min(mass) < 0.99999:
                                raise ValueError(f'Insufficient density integration coverage: {info}')
                            pairs.extend(dict(**info, bandwidth_factor=factor, **r) for r in overlap)
                            scores.append(dict(
                                **info,
                                metric='density_overlap',
                                parameter=factor,
                                value=float(np.mean([r['overlap'] for r in overlap])),
                            ))
                            if factor == 1:
                                fine, _ = density_overlap(normalized[pi], labels[pi], bandwidth=bandwidth, bounds=bounds, resolution=513)
                                error = max(abs(a['overlap'] - b['overlap']) for a, b in zip(overlap, fine))
                                grid_checks.append(dict(**info, max_pair_difference=error, training_bandwidth_rms=bandwidth))
                                if error > 0.01:
                                    raise ValueError(f'KDE grid needs refinement: {info}, error={error}')
                        rows = cross_trial_purity(normalized[pi], labels[pi])
                        trials.extend(dict(**info, **(r | {'trial_index': int(ids[pi][r['trial_index']])})) for r in rows)
                        for k in NEIGHBORS:
                            selected = [r for r in rows if r['k'] == k]
                            for field in ('purity', 'null_purity', 'adjusted_purity'):
                                value = np.mean([np.mean([r[field] for r in selected if r['direction'] == d]) for d in range(8)])
                                scores.append(dict(**info, metric=field, parameter=k, value=float(value)))
                print(f'Point-cloud metrics: {method}/{condition}/{seed}', flush=True)
    keys = ('method', 'condition', 'period', 'partition', 'metric', 'parameter')
    joint = combine_seed_records(scores, keys)
    write_csv(out / 'pointcloud_per_seed.csv', scores)
    write_csv(out / 'pointcloud_joint_summary.csv', joint)
    write_csv(out / 'pointcloud_direction_pairs.csv', pairs)
    write_csv(out / 'pointcloud_purity_per_trial.csv', trials)
    write_csv(out / 'pointcloud_grid_convergence.csv', grid_checks)
    write_json(out / 'pointcloud_protocol.json', dict(
        status='complete',
        sources=sources,
        seeds=[123, 456, 789],
        implementation_sha256=sha256(Path(__file__)),
        no_encoder_training=True,
        no_alignment=True,
        no_new_pca=True,
        periods={'post': 'original index >=100, 24 anchors, primary', 'all': 'all 29 anchors, sensitivity'},
        density='normalized per-direction histogram convolved with isotropic Gaussian; pair overlap integral min(p_a,p_b); mean of 28 pairs',
        bandwidth='training direction-balanced RMS / sqrt(2) * n_training_trials^(-1/6); factors 0.5,1,2; same bandwidth for train/test',
        integration='common square bounds cover train/test + 6 maximum-bandwidth padding; test affects integration coverage only; 257 bins; primary pairwise error vs 513 bins must be <=0.01',
        purity='k=5,10,20,50; exclude entire own trial; no matching-time filter; fractional boundary ties',
        null='eligible same-direction fraction (n_direction_trials-1)/(n_trials-1); adjusted=(purity-null)/(1-null)',
        aggregation='times averaged per trial, trials within direction then eight directions equally, seeds mean ± sample SD',
        caveats='test purity/density use test labels descriptively; no train-only decoding claim; passive90 single test trial has zero eligible same-direction neighbors; seed SD not biological uncertainty',
    ))
    report_eval_pointcloud(out, joint, methods=args.methods)


INDIVIDUAL_POINTCLOUD_PREFIX = 'individual_trials_pointcloud'


def load_main_metrics(root, *, methods=PLOT_METHODS):
    """Load the unchanged individual-trial layout values formerly in main d/e."""
    folder = Path(root) / 'figures/calc/comparison'
    protocol = json.loads((folder / 'protocol.json').read_text())
    if protocol.get('schema_version') != 3 or protocol.get('layout_coordinates', {}).get('geotrinity') != 'latent_lmds':
        raise ValueError('Expected comparison schema 3 and GeoTrinity LMDS coordinates')
    seeds = protocol.get('comparison_seeds', protocol['seeds'])
    if set(seeds) != {123, 456, 789}:
        raise ValueError('Transferred metrics must cover seeds 123, 456, 789')
    with (folder / 'per_seed.csv').open() as stream:
        source = list(csv.DictReader(stream))
    rows = []
    for method in methods:
        for condition in ('active', 'passive'):
            for seed in seeds:
                selected = [
                    r
                    for r in source
                    if r['branch'] == 'individual_trials' and r['method'] == method and r['condition'] == condition and r['space'] == 'layout' and int(r['seed']) == seed
                ]
                if len(selected) != 1:
                    raise ValueError(f'Incomplete transferred metrics: {method}/{condition}/{seed}')
                r = selected[0]
                if r['coordinate'] != ('latent_lmds' if method == 'geotrinity' else 'embedding'):
                    raise ValueError('Transferred metric coordinate mismatch')
                for metric in ('direction_purity', 'successor_recall'):
                    value = float(r[metric])
                    if not np.isfinite(value):
                        raise ValueError('Nonfinite transferred metric')
                    rows.append(dict(method=method, condition=condition, seed=seed, metric=metric, value=value))
    return rows, protocol


def report_individual_pointcloud(out, joint, *, results=RESULTS_ROOT, methods=PLOT_METHODS):
    lines = [
        '# Full Individual-Trial Data: 2D Direction Partitioning',
        '',
        f'[Multiscale results]({INDIVIDUAL_POINTCLOUD_PREFIX}_joint_summary.csv)',
        '',
        '|Condition|Method|Overlap ↓|Raw Purity ↑|Adjusted Purity ↑|',
        '|---|---|---:|---:|---:|',
    ]
    for condition in ('active', 'passive'):
        for method in methods:
            selected = [r for r in joint if r['condition'] == condition and r['method'] == method and r['period'] == 'post']
            values = []
            for metric, param in (('density_overlap', 1.0), ('purity', 20), ('adjusted_purity', 20)):
                r = next(r for r in selected if r['metric'] == metric and r['parameter'] == param)
                values.append(
                    'NA'
                    if r['value'] is None
                    else (f'{r["value"]:.3f} ± {r["seed_sd"]:.3f}' if r['seed_sd'] is not None else f'{r["value"]:.3f}')
                )
            lines.append('|' + '|'.join([condition, PLOT_NAMES[method]] + values) + '|')
    lines += [
        '',
        f'[Migrated metrics per seed]({INDIVIDUAL_POINTCLOUD_PREFIX}_main_metrics_per_seed.csv) · [Migrated metrics summary]({INDIVIDUAL_POINTCLOUD_PREFIX}_main_metrics_joint_summary.csv)',
        f'[Per-direction pairs]({INDIVIDUAL_POINTCLOUD_PREFIX}_direction_pairs.csv) · [Per-trial purity]({INDIVIDUAL_POINTCLOUD_PREFIX}_purity_per_trial.csv) · [Grid convergence]({INDIVIDUAL_POINTCLOUD_PREFIX}_grid_convergence.csv) · [Protocol]({INDIVIDUAL_POINTCLOUD_PREFIX}_protocol.json)',
        '',
        'Reproduction: `pixi run --frozen --no-install -e gpu python monkey_analysis/run_plot_calc.py individual-pointcloud`.',
    ]
    (out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}.md').write_text('\n'.join(lines) + '\n')
    folder = Path(results) / 'figures/calc/comparison'
    write_json(out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}_main_metrics_protocol.json', dict(
        source=str(folder / 'per_seed.csv'),
        source_sha256=sha256(folder / 'per_seed.csv'),
        protocol_sha256=sha256(folder / 'protocol.json'),
        panels={'c': 'former main d: direction_purity', 'd': 'former main e: successor_recall'},
        original_values_unchanged=True,
        implementation_sha256=sha256(Path(__file__)),
    ))


def main_individual_pointcloud(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path)
    _add_methods_arg(parser)
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, PLOT_METHODS)
    out = args.output or args.results / 'figures/calc'
    out.mkdir(parents=True, exist_ok=True)
    scores, pairs, trials, checks, sources = [], [], [], [], []
    common_grid = None
    for seed in (123, 456, 789):
        cubes, _, labels, grid, source = load_inputs(SimpleNamespace(results=args.results, data_root=args.data_root, seed=seed, methods=args.methods))
        common_grid = grid
        sources.extend(dict(seed=seed, **r) for r in source)
        for condition in ('active', 'passive'):
            for method in args.methods:
                for period, mask in (('post', grid >= 100), ('all', np.ones(len(grid), dtype=bool))):
                    info = dict(method=method, condition=condition, seed=seed, period=period)
                    x = cubes[condition, method][:, mask]
                    lab = labels[condition]
                    center, scale = training_scale(x, lab)
                    x = (x - center) / scale
                    h = 1 / np.sqrt(2) * len(x) ** (-1 / 6)
                    bounds = (float(x.min() - 12 * h), float(x.max() + 12 * h))
                    for factor in BANDWIDTH_FACTORS:
                        overlap, mass = density_overlap(x, lab, bandwidth=h * factor, bounds=bounds)
                        if min(mass) < 0.99999:
                            raise ValueError(f'Incomplete KDE coverage: {info}')
                        pairs.extend(dict(**info, bandwidth_factor=factor, **r) for r in overlap)
                        scores.append(dict(
                            **info,
                            metric='density_overlap',
                            parameter=factor,
                            value=float(np.mean([r['overlap'] for r in overlap])),
                        ))
                        if factor == 1:
                            fine, _ = density_overlap(x, lab, bandwidth=h, bounds=bounds, resolution=513)
                            error = max(abs(a['overlap'] - b['overlap']) for a, b in zip(overlap, fine))
                            if error > 0.01:
                                raise ValueError(f'Grid refinement required: {info}, {error}')
                            checks.append(dict(
                                **info,
                                max_pair_difference=error,
                                bandwidth_rms=h,
                                trials=len(x),
                                times=x.shape[1],
                            ))
                    rows = cross_trial_purity(x, lab)
                    trials.extend(dict(**info, **r) for r in rows)
                    for k in NEIGHBORS:
                        selected = [r for r in rows if r['k'] == k]
                        for field in ('purity', 'null_purity', 'adjusted_purity'):
                            value = np.mean([np.mean([r[field] for r in selected if r['direction'] == d]) for d in range(8)])
                            scores.append(dict(**info, metric=field, parameter=k, value=float(value)))
                print(f'Full point cloud: {method}/{condition}/{seed}', flush=True)
    joint = combine_seed_records(scores, ('method', 'condition', 'period', 'metric', 'parameter'))
    for suffix, rows in (
        ('per_seed', scores),
        ('joint_summary', joint),
        ('direction_pairs', pairs),
        ('purity_per_trial', trials),
        ('grid_convergence', checks),
    ):
        write_csv(out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}_{suffix}.csv', rows)
    write_json(out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}_protocol.json', dict(
        status='complete',
        scope='complete individual_trials fits; no eval exports',
        sources=sources,
        seeds=[123, 456, 789],
        methods=list(args.methods),
        grid=common_grid.tolist(),
        coordinates='GeoTrinity latent_lmds; other methods embedding; existing 2D layouts',
        no_encoder_training=True,
        no_new_pca=True,
        no_alignment=True,
        periods={'post': 'original time >=100, primary', 'all': 'all common saved anchors, sensitivity'},
        density='mean overlap integral min(p_a,p_b) over 28 direction pairs; Gaussian-smoothed histograms; all points retained',
        bandwidth='full-data direction-balanced RMS / sqrt(2) * n_trials^(-1/6); factors .5,1,2, baseline1; one shared isotropic bandwidth for directions',
        purity='k=5,10,20,50, baseline20; entire own trial excluded, no time conditioning; fractional boundary ties',
        null='eligible same-direction fraction (n_direction_trials-1)/(n_trials-1); adjusted=(purity-null)/(1-null)',
        grid_check='257 bins vs513; maximum primary-bandwidth pair difference <=.01',
        aggregation='times within trial, trials within direction, then eight directions equally; three-seed mean and sample SD',
        interpretation='descriptive full-data direction separation; not heldout generalization; seed SD is not biological replication',
        implementation_sha256=sha256(Path(__file__)),
        metrics_implementation_sha256=sha256(Path(__file__)),
    ))
    if (args.results / 'figures/calc/comparison/protocol.json').is_file():
        migrated, _ = load_main_metrics(args.results, methods=args.methods)
        migrated_joint = combine_seed_records(migrated, ('method', 'condition', 'metric'))
        write_csv(out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}_main_metrics_per_seed.csv', migrated)
        write_csv(out / f'{INDIVIDUAL_POINTCLOUD_PREFIX}_main_metrics_joint_summary.csv', migrated_joint)
    report_individual_pointcloud(out, joint, results=args.results, methods=args.methods)


def main_comparison(argv=None):
    parser = argparse.ArgumentParser(description='Export GeoTrinity embeddings or evaluate saved Monkey comparison metrics.')
    _add_comparison_options(parser)
    args = parser.parse_args(argv)
    return run_comparison(args, parser)


def main_activity(argv=None):
    parser = argparse.ArgumentParser(description='Compare raw Monkey neural input signal amplitudes across Active/Passive.')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--bootstrap-seed', type=int, default=123)
    args = parser.parse_args(argv)
    return run_activity(args, parser)


def main_reconstruction(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate GeoTrinity training reconstruction and baseline AE (S8 source).')
    _add_analysis_options(parser, analysis='reconstruction')
    parser.add_argument('--ae-epochs', type=int, default=100)
    args = parser.parse_args(argv)
    return run_reconstruction(args, parser)


def main_generation(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate GeoTrinity latent interpolation generation (S8 source).')
    _add_analysis_options(parser, analysis='generation')
    parser.add_argument('--trials-per-direction', type=int, default=10)
    args = parser.parse_args(argv)
    return run_generation(args, parser)


def main_prepare(argv=None):
    parser = argparse.ArgumentParser(description='Prepare cached overview/representation/generation bundles for plotting.')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--methods', nargs='+', choices=('all', 'geotrinity', 'cebra', 'bcne', 'marble', 'tphate'), default=['geotrinity'])
    parser.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--dimensions', nargs='+', type=int, choices=(2, 3), default=[2, 3])
    parser.add_argument('--tasks', nargs='+', choices=('overview', 'representations', 'generation'), default=['overview', 'representations', 'generation'])
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, ('geotrinity', 'cebra', 'bcne', 'marble', 'tphate'))
    return run_prepare(args, parser)


def main_all_calculations(argv=None):
    parser = argparse.ArgumentParser(description='Run end-to-end offline Monkey calculation preparation.')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output-root', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--methods', nargs='+', choices=('all', 'geotrinity', 'cebra', 'bcne', 'marble', 'tphate'), default=['geotrinity'])
    parser.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--dimensions', nargs='+', type=int, choices=(2, 3), default=[2, 3])
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--ae-epochs', type=int, default=100)
    parser.add_argument('--baselines', nargs='*', choices=('template', 'pca', 'ae'), default=['template', 'pca', 'ae'])
    parser.add_argument('--trials-per-direction', type=int, default=10)
    parser.add_argument('--layout-only', action='store_true')
    args = parser.parse_args(argv)
    args.methods = resolve_methods(args.methods, ('geotrinity', 'cebra', 'bcne', 'marble', 'tphate'))
    return run_all_calculations(args, parser)


def main_active_passive_dynamics(argv=None):
    """Compute Active vs. Passive time-resolved decoding (Module 1) and latent dynamics/tangling (Module 2)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.distance import cdist
    from sklearn.metrics import balanced_accuracy_score, r2_score, silhouette_score
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    parser = argparse.ArgumentParser(description='Active vs. Passive time-resolved decoding and latent dynamics.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/active_passive_dynamics).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--decoder-k', type=int, default=30)
    parser.add_argument('--smooth-sigma-ms', type=float, default=10.0)
    parser.add_argument('--tangling-step-ms', type=int, default=5)
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'active_passive_dynamics')
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Module 1: Time-resolved held-out decoding on eval 128D native latents ---
    decoding_rows = []
    for condition in CONDITIONS:
        for seed in args.seeds:
            emb_path = args.results / 'geotrinity/individual_trials/eval' / condition / f'seed_{seed}' / 'embeddings.npz'
            with np.load(emb_path, allow_pickle=False) as z:
                tr_x = z['train_latent'].astype(np.float64)
                te_x = z['test_latent'].astype(np.float64)
                tr_pos = z['train_position'].astype(np.float64)
                te_pos = z['test_position'].astype(np.float64)
                tr_dir = z['train_direction'].astype(np.int64)
                te_dir = z['test_direction'].astype(np.int64)
                te_time = z['test_time_index'].astype(np.int64)

            reg = KNeighborsRegressor(n_neighbors=args.decoder_k, metric='euclidean', weights='uniform').fit(tr_x, tr_pos)
            clf = KNeighborsClassifier(n_neighbors=args.decoder_k, metric='euclidean', weights='uniform').fit(tr_x, tr_dir)
            pred_pos = reg.predict(te_x)
            pred_dir = clf.predict(te_x)

            for t_bin in np.unique(te_time):
                mask = te_time == t_bin
                t_ms = int(t_bin) - 100
                bal_acc = float(balanced_accuracy_score(te_dir[mask], pred_dir[mask]))
                r2_x = float(r2_score(te_pos[mask, 0], pred_pos[mask, 0]))
                r2_y = float(r2_score(te_pos[mask, 1], pred_pos[mask, 1]))
                pos_r2 = 0.5 * (r2_x + r2_y)
                pos_err = float(np.linalg.norm(te_pos[mask] - pred_pos[mask], axis=1).mean())
                dir_sil = float(silhouette_score(te_x[mask], te_dir[mask]))
                decoding_rows.append(dict(
                    condition=condition,
                    seed=seed,
                    time_bin=int(t_bin),
                    time_ms=t_ms,
                    direction_balanced_accuracy=bal_acc,
                    position_r2=pos_r2,
                    position_euclidean_error=pos_err,
                    latent_direction_silhouette=dir_sil,
                ))
    write_csv(out_dir / 'time_resolved_decoding.csv', decoding_rows)

    # --- Module 2: Latent speed and Russo et al. (2018) Trajectory Tangling ---
    speed_rows = []
    tangling_time_rows = []
    tangling_summary_rows = []
    step = max(1, int(args.tangling_step_ms))

    for condition in CONDITIONS:
        for seed in args.seeds:
            emb_path = run_dir(args.results, 'geotrinity', 'individual_trials', condition, seed) / 'embedding.npz'
            with np.load(emb_path, allow_pickle=False) as z:
                lat = z['latent'].astype(np.float64)
                dirs = z['direction'].astype(np.int64)
                times = z['time_index'].astype(np.int64)

            unique_t = np.sort(np.unique(times))
            # Build direction-averaged latent trajectories shaped (8, T, D).
            traj = np.empty((8, len(unique_t), lat.shape[1]), dtype=np.float64)
            for d in range(8):
                for ti, tb in enumerate(unique_t):
                    traj[d, ti] = lat[(dirs == d) & (times == tb)].mean(axis=0)

            smooth = gaussian_filter1d(traj, sigma=args.smooth_sigma_ms, axis=1, mode='nearest')
            vel = np.gradient(smooth, 0.001, axis=1)  # units / second
            spd = np.linalg.norm(vel, axis=2)  # (8, T)
            mean_spd = spd.mean(axis=0)
            sd_spd = spd.std(axis=0, ddof=1)
            for ti, tb in enumerate(unique_t):
                speed_rows.append(dict(
                    condition=condition,
                    seed=seed,
                    time_bin=int(tb),
                    time_ms=int(tb) - 100,
                    speed_mean=float(mean_spd[ti]),
                    speed_dir_sd=float(sd_spd[ti]),
                ))

            # Trajectory tangling Q(t) = max_{t'} ||z_dot(t) - z_dot(t')||^2 / (||z(t) - z(t')||^2 + eps)
            sub_idx = np.arange(0, len(unique_t), step)
            sub_t = unique_t[sub_idx]
            z_sub = smooth[:, sub_idx, :].reshape(-1, lat.shape[1])
            v_sub = vel[:, sub_idx, :].reshape(-1, lat.shape[1])
            eps = 0.1 * float(np.mean(np.sum((z_sub - z_sub.mean(axis=0, keepdims=True)) ** 2, axis=1)))
            d_pos_sq = cdist(z_sub, z_sub, metric='sqeuclidean')
            d_vel_sq = cdist(v_sub, v_sub, metric='sqeuclidean')
            q_all = np.max(d_vel_sq / (d_pos_sq + eps), axis=1).reshape(8, len(sub_t))
            q_mean = q_all.mean(axis=0)
            q_p90_t = np.percentile(q_all, 90, axis=0)
            for ti, tb in enumerate(sub_t):
                tangling_time_rows.append(dict(
                    condition=condition,
                    seed=seed,
                    time_bin=int(tb),
                    time_ms=int(tb) - 100,
                    tangling_mean=float(q_mean[ti]),
                    tangling_p90=float(q_p90_t[ti]),
                ))

            peak_ti = int(np.argmax(mean_spd))
            tangling_summary_rows.append(dict(
                condition=condition,
                seed=seed,
                speed_peak=float(mean_spd[peak_ti]),
                speed_peak_time_ms=int(unique_t[peak_ti]) - 100,
                speed_mean_all=float(mean_spd.mean()),
                tangling_median=float(np.median(q_all)),
                tangling_mean=float(np.mean(q_all)),
                tangling_p90=float(np.percentile(q_all, 90)),
                tangling_max=float(np.max(q_all)),
            ))

    write_csv(out_dir / 'latent_speed.csv', speed_rows)
    write_csv(out_dir / 'trajectory_tangling_time.csv', tangling_time_rows)
    write_csv(out_dir / 'trajectory_tangling_summary.csv', tangling_summary_rows)

    # Aggregate onset latencies and summary statistics across seeds.
    summary = {}
    for condition in CONDITIONS:
        c_dec = [r for r in decoding_rows if r['condition'] == condition]
        times_ms = sorted({r['time_ms'] for r in c_dec})
        acc_by_t = [(t, float(np.mean([r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] == t]))) for t in times_ms]
        r2_by_t = [(t, float(np.mean([r['position_r2'] for r in c_dec if r['time_ms'] == t]))) for t in times_ms]

        def _first_sustained(series, thresh):
            for idx in range(len(series) - 1):
                if series[idx][1] >= thresh and series[idx + 1][1] >= thresh:
                    return series[idx][0]
            return None

        c_tan = [r for r in tangling_summary_rows if r['condition'] == condition]
        pre_acc = [r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] < 0]
        post_acc = [r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] >= 0]
        summary[condition] = dict(
            pre_onset_dir_acc_mean=float(np.mean(pre_acc)),
            post_onset_dir_acc_mean=float(np.mean(post_acc)),
            dir_acc_peak=float(max(v for _, v in acc_by_t)),
            dir_acc_peak_time_ms=int(max(acc_by_t, key=lambda x: x[1])[0]),
            dir_onset_latency_ms_at_025=_first_sustained(acc_by_t, 0.25),
            pos_r2_peak=float(max(v for _, v in r2_by_t)),
            pos_r2_peak_time_ms=int(max(r2_by_t, key=lambda x: x[1])[0]),
            pos_onset_latency_ms_at_020=_first_sustained(r2_by_t, 0.20),
            speed_peak_mean=float(np.mean([r['speed_peak'] for r in c_tan])),
            speed_peak_time_ms_mean=float(np.mean([r['speed_peak_time_ms'] for r in c_tan])),
            tangling_median_mean=float(np.mean([r['tangling_median'] for r in c_tan])),
            tangling_p90_mean=float(np.mean([r['tangling_p90'] for r in c_tan])),
            tangling_p90_sd=float(np.std([r['tangling_p90'] for r in c_tan], ddof=1)),
        )
    write_json(out_dir / 'summary.json', summary)

    # Bilingual Markdown summary report (English + Chinese).
    a, p = summary['active'], summary['passive']
    md = [
        '# Monkey Active vs. Passive Dynamics Report / 主动与被动模式时间动力学分析报告',
        '',
        '## English',
        '',
        '- **Module 1 (Time-resolved held-out decoding, 128D native latent, 30-NN, seeds 123/456/789)**:',
        f'  - Pre-onset (`t < 0 ms`) direction balanced accuracy: Active = `{a["pre_onset_dir_acc_mean"]:.3f}` vs. Passive = `{p["pre_onset_dir_acc_mean"]:.3f}` (chance = `0.125`).',
        f'  - Direction onset latency (sustained ≥ 0.25): Active = `{a["dir_onset_latency_ms_at_025"]} ms` vs. Passive = `{p["dir_onset_latency_ms_at_025"]} ms`.',
        f'  - Peak direction balanced accuracy: Active = `{a["dir_acc_peak"]:.3f}` at `{a["dir_acc_peak_time_ms"]} ms` vs. Passive = `{p["dir_acc_peak"]:.3f}` at `{p["dir_acc_peak_time_ms"]} ms`.',
        f'  - Peak position R²: Active = `{a["pos_r2_peak"]:.3f}` at `{a["pos_r2_peak_time_ms"]} ms` vs. Passive = `{p["pos_r2_peak"]:.3f}` at `{p["pos_r2_peak_time_ms"]} ms`.',
        '- **Module 2 (Latent speed & Russo et al. Trajectory Tangling, 1 ms smooth σ=10 ms)**:',
        f'  - Peak latent speed: Active = `{a["speed_peak_mean"]:.2f}` at `{a["speed_peak_time_ms_mean"]:.1f} ms` vs. Passive = `{p["speed_peak_mean"]:.2f}` at `{p["speed_peak_time_ms_mean"]:.1f} ms`.',
        f'  - Trajectory tangling (median / 90th percentile): Active = `{a["tangling_median_mean"]:.1f} / {a["tangling_p90_mean"]:.1f} ± {a["tangling_p90_sd"]:.1f}` vs. Passive = `{p["tangling_median_mean"]:.1f} / {p["tangling_p90_mean"]:.1f} ± {p["tangling_p90_sd"]:.1f}`.',
        '',
        '## 中文',
        '',
        '- **模块 1（逐时刻留出解码，128D 原生潜空间，30-NN，seeds 123/456/789）**：',
        f'  - 运动前准备期（`t < 0 ms`）方向平衡准确率：Active = `{a["pre_onset_dir_acc_mean"]:.3f}` vs. Passive = `{p["pre_onset_dir_acc_mean"]:.3f}`（随机基线 `0.125`）。',
        f'  - 方向信息出现潜伏期（持续 ≥ 0.25）：Active = `{a["dir_onset_latency_ms_at_025"]} ms` vs. Passive = `{p["dir_onset_latency_ms_at_025"]} ms`。',
        f'  - 方向解码峰值：Active = `{a["dir_acc_peak"]:.3f}`（`{a["dir_acc_peak_time_ms"]} ms`）vs. Passive = `{p["dir_acc_peak"]:.3f}`（`{p["dir_acc_peak_time_ms"]} ms`）。',
        f'  - 位置解码 $R^2$ 峰值：Active = `{a["pos_r2_peak"]:.3f}`（`{a["pos_r2_peak_time_ms"]} ms`）vs. Passive = `{p["pos_r2_peak"]:.3f}`（`{p["pos_r2_peak_time_ms"]} ms`）。',
        '- **模块 2（潜空间速率与 Trajectory Tangling，σ = 10 ms 高斯平滑）**：',
        f'  - 潜空间速率峰值：Active = `{a["speed_peak_mean"]:.2f}`（`{a["speed_peak_time_ms_mean"]:.1f} ms`）vs. Passive = `{p["speed_peak_mean"]:.2f}`（`{p["speed_peak_time_ms_mean"]:.1f} ms`）。',
        f'  - 轨迹缠绕度 Tangling（中位数 / 90 分位）：Active = `{a["tangling_median_mean"]:.1f} / {a["tangling_p90_mean"]:.1f} ± {a["tangling_p90_sd"]:.1f}` vs. Passive = `{p["tangling_median_mean"]:.1f} / {p["tangling_p90_mean"]:.1f} ± {p["tangling_p90_sd"]:.1f}`。',
        '',
    ]
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Active vs. Passive dynamics saved to {out_dir}', flush=True)


def main_active_passive_pooled(argv=None):
    """Compute Active vs. Passive shared-manifold geometry and 2x2 cross-condition transfer (Module 3)."""
    from sklearn.metrics import balanced_accuracy_score, r2_score
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    parser = argparse.ArgumentParser(description='Active vs. Passive shared-manifold geometry and cross-condition transfer.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/active_passive_pooled).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--decoder-k', type=int, default=30)
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'active_passive_pooled')
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load raw positions and chronological 80/20 splits for both conditions.
    cond_pos = {}
    cond_splits = {}
    for condition in CONDITIONS:
        _, labels, _ = load_condition(args.data_root, condition)
        pos = np.load(args.data_root / f'label_{condition}_pos.npy', allow_pickle=False).reshape(len(labels), 600, 2)
        cond_pos[condition] = pos.astype(np.float64)
        cond_splits[condition] = monkey_trial_split(labels)

    grid_29 = np.arange(10, 571, 20, dtype=np.int64)
    grid_curve = np.arange(10, 591, 10, dtype=np.int64)

    radial_rows = []
    transfer_rows = []

    for seed in args.seeds:
        emb_path = args.results / 'geotrinity/pooled_trials' / f'seed_{seed}' / 'embeddings.npz'
        with np.load(emb_path, allow_pickle=False) as z:
            lat = z['latent'].astype(np.float64)
            cond = z['condition'].astype(np.int64)
            dirs = z['direction'].astype(np.int64)
            orig_tid = z['original_trial_id'].astype(np.int64)
            t_idx = z['time_index'].astype(np.int64)

        # Shared pre-onset origin (t < 0 ms, i.e., time_index < 100).
        origin = lat[t_idx < 100].mean(axis=0)

        # Direction-averaged trajectories on 10 ms grid for radial unfolding & alignment.
        mean_traj = np.empty((2, 8, len(grid_curve), lat.shape[1]), dtype=np.float64)
        for ci in (0, 1):
            c_mask = cond == ci
            for d in range(8):
                cd_mask = c_mask & (dirs == d)
                for ti, tb in enumerate(grid_curve):
                    mean_traj[ci, d, ti] = lat[cd_mask & (t_idx == tb)].mean(axis=0)

        for ti, tb in enumerate(grid_curve):
            vec_a = mean_traj[0, :, ti, :] - origin[None, :]
            vec_p = mean_traj[1, :, ti, :] - origin[None, :]
            r_a = float(np.linalg.norm(vec_a, axis=1).mean())
            r_p = float(np.linalg.norm(vec_p, axis=1).mean())
            dist_ap = float(np.linalg.norm(mean_traj[0, :, ti, :] - mean_traj[1, :, ti, :], axis=1).mean())
            denom = np.linalg.norm(vec_a, axis=1) * np.linalg.norm(vec_p, axis=1)
            cos_ap = float(np.mean(np.sum(vec_a * vec_p, axis=1) / np.maximum(denom, 1e-12)))
            radial_rows.append(dict(
                seed=seed,
                time_bin=int(tb),
                time_ms=int(tb) - 100,
                active_radius=r_a,
                passive_radius=r_p,
                active_passive_distance=dist_ap,
                direction_radial_cosine=cos_ap,
            ))

        # 2x2 cross-condition transfer decoding on exact 29-anchor chronological 80/20 splits.
        splits_data = {}
        keep_grid = np.isin(t_idx, grid_29)
        for ci, condition in enumerate(CONDITIONS):
            c_mask = (cond == ci) & keep_grid
            train_ids = set(int(x) for x in cond_splits[condition]['train_trial_ids'])
            test_ids = set(int(x) for x in cond_splits[condition]['test_trial_ids'])
            c_tids = orig_tid[c_mask]
            c_times = t_idx[c_mask]
            c_dirs = dirs[c_mask]
            c_lat = lat[c_mask]
            c_pos = cond_pos[condition][c_tids, c_times]

            tr_m = np.array([int(t) in train_ids for t in c_tids], dtype=bool)
            te_m = np.array([int(t) in test_ids for t in c_tids], dtype=bool)
            splits_data[condition] = dict(
                tr_x=c_lat[tr_m], tr_pos=c_pos[tr_m], tr_dir=c_dirs[tr_m],
                te_x=c_lat[te_m], te_pos=c_pos[te_m], te_dir=c_dirs[te_m],
            )

        for train_cond in CONDITIONS:
            tr = splits_data[train_cond]
            reg = KNeighborsRegressor(n_neighbors=args.decoder_k, metric='euclidean', weights='uniform').fit(tr['tr_x'], tr['tr_pos'])
            clf = KNeighborsClassifier(n_neighbors=args.decoder_k, metric='euclidean', weights='uniform').fit(tr['tr_x'], tr['tr_dir'])
            for test_cond in CONDITIONS:
                te = splits_data[test_cond]
                pred_pos = reg.predict(te['te_x'])
                pred_dir = clf.predict(te['te_x'])
                r2_x = float(r2_score(te['te_pos'][:, 0], pred_pos[:, 0]))
                r2_y = float(r2_score(te['te_pos'][:, 1], pred_pos[:, 1]))
                pos_r2 = 0.5 * (r2_x + r2_y)
                pos_err = float(np.linalg.norm(te['te_pos'] - pred_pos, axis=1).mean())
                bal_acc = float(balanced_accuracy_score(te['te_dir'], pred_dir))
                transfer_rows.append(dict(
                    seed=seed,
                    train_condition=train_cond,
                    test_condition=test_cond,
                    pair=f'{train_cond}->{test_cond}',
                    position_r2=pos_r2,
                    position_euclidean_error=pos_err,
                    direction_balanced_accuracy=bal_acc,
                ))

    write_csv(out_dir / 'pooled_radial_distance.csv', radial_rows)
    write_csv(out_dir / 'cross_condition_transfer.csv', transfer_rows)

    # Aggregate 3-seed summary.
    summary = {'transfer': {}, 'geometry': {}}
    for pair in ('active->active', 'active->passive', 'passive->passive', 'passive->active'):
        sub = [r for r in transfer_rows if r['pair'] == pair]
        summary['transfer'][pair] = {
            f'{m}_mean': float(np.mean([r[m] for r in sub]))
            for m in ('position_r2', 'position_euclidean_error', 'direction_balanced_accuracy')
        } | {
            f'{m}_sd': float(np.std([r[m] for r in sub], ddof=1))
            for m in ('position_r2', 'position_euclidean_error', 'direction_balanced_accuracy')
        }

    post_rad = [r for r in radial_rows if r['time_ms'] >= 0]
    summary['geometry'] = dict(
        post_active_radius_mean=float(np.mean([r['active_radius'] for r in post_rad])),
        post_passive_radius_mean=float(np.mean([r['passive_radius'] for r in post_rad])),
        post_radius_ratio_active_over_passive=float(
            np.mean([r['active_radius'] for r in post_rad]) / np.mean([r['passive_radius'] for r in post_rad])
        ),
        post_active_passive_distance_mean=float(np.mean([r['active_passive_distance'] for r in post_rad])),
        post_direction_radial_cosine_mean=float(np.mean([r['direction_radial_cosine'] for r in post_rad])),
        peak_direction_radial_cosine=float(max(
            np.mean([r['direction_radial_cosine'] for r in radial_rows if r['time_ms'] == t])
            for t in sorted({r['time_ms'] for r in post_rad})
        )),
    )
    write_json(out_dir / 'summary.json', summary)

    tr_s = summary['transfer']
    geo = summary['geometry']
    md = [
        '# Monkey Active vs. Passive Shared-Manifold & Cross-Condition Transfer Report / 共享流形与跨条件迁移分析报告',
        '',
        '## English',
        '',
        f'- **Shared 128D manifold geometry** (`pooled_trials`, seeds 123/456/789, post-onset `t ≥ 0 ms`):',
        f'  - Mean radial displacement from shared pre-onset origin: Active = `{geo["post_active_radius_mean"]:.3f}` vs. Passive = `{geo["post_passive_radius_mean"]:.3f}` (Active/Passive ratio = `{geo["post_radius_ratio_active_over_passive"]:.2f}x`).',
        f'  - Mean same-direction radial cosine alignment between Active and Passive: `{geo["post_direction_radial_cosine_mean"]:.3f}` (peak = `{geo["peak_direction_radial_cosine"]:.3f}`).',
        '- **2×2 Cross-condition held-out decoding** (shared 128D latent, 30-NN, chronological 80/20 split):',
        '',
        '| Train → Test | Position R² (mean ± SD) | Position Error (mean ± SD) | Direction Bal. Acc. (mean ± SD) |',
        '|---|---:|---:|---:|',
    ]
    for pair in ('active->active', 'active->passive', 'passive->passive', 'passive->active'):
        s = tr_s[pair]
        md.append(
            f'| `{pair}` | {s["position_r2_mean"]:.3f} ± {s["position_r2_sd"]:.3f} '
            f'| {s["position_euclidean_error_mean"]:.3f} ± {s["position_euclidean_error_sd"]:.3f} '
            f'| {s["direction_balanced_accuracy_mean"]:.3f} ± {s["direction_balanced_accuracy_sd"]:.3f} |'
        )
    md.extend([
        '',
        '## 中文',
        '',
        f'- **共享 128D 流形几何**（`pooled_trials`，seeds 123/456/789，运动开始后 `t ≥ 0 ms`）：',
        f'  - 相对共享运动前原点的平均径向展开：Active = `{geo["post_active_radius_mean"]:.3f}` vs. Passive = `{geo["post_passive_radius_mean"]:.3f}`（Active/Passive 比值 = `{geo["post_radius_ratio_active_over_passive"]:.2f}x`）。',
        f'  - 同方向径向向量的余弦一致性：均值 `{geo["post_direction_radial_cosine_mean"]:.3f}`（峰值 `{geo["peak_direction_radial_cosine"]:.3f}`）。',
        '- **2×2 跨条件留出迁移解码**（共享 128D 潜空间，固定 30-NN，80/20 完整试次留出）：详见上表。',
        '',
    ])
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Active vs. Passive pooled analysis saved to {out_dir}', flush=True)


def main_active_passive_subspace(argv=None):
    """Compute Active vs. Passive subspace geometry, dimensionality, variance decomposition, and residual coupling (Module 4)."""
    from scipy.linalg import subspace_angles
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold

    parser = argparse.ArgumentParser(description='Active vs. Passive subspace geometry and single-trial residual coupling.')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/active_passive_subspace).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--subspace-k', type=int, default=10)
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'active_passive_subspace')
    out_dir.mkdir(parents=True, exist_ok=True)
    k_sub = int(args.subspace_k)

    def _pca_stats(X: np.ndarray, k_max: int = 20):
        Xc = X - X.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        lam = (s ** 2) / max(len(Xc) - 1, 1)
        pr = float((lam.sum() ** 2) / max(float((lam ** 2).sum()), 1e-12))
        cumvar = np.cumsum(lam) / max(float(lam.sum()), 1e-12)
        return pr, cumvar[:k_max], vt[:k_sub].T, (Xc.T @ Xc) / max(len(Xc) - 1, 1), lam

    def _alignment_index(Q_src: np.ndarray, cov_tgt: np.ndarray, lam_tgt: np.ndarray) -> float:
        denom = float(lam_tgt[:Q_src.shape[1]].sum())
        if denom <= 1e-12:
            return 0.0
        return float(np.trace(Q_src.T @ cov_tgt @ Q_src) / denom)

    def _random_angles_deg(dim: int, k: int, n_draws: int = 50, seed: int = 123) -> np.ndarray:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_draws):
            q1, _ = np.linalg.qr(rng.standard_normal((dim, k)))
            q2, _ = np.linalg.qr(rng.standard_normal((dim, k)))
            draws.append(np.degrees(np.sort(subspace_angles(q1, q2))))
        return np.median(np.asarray(draws), axis=0)

    # Load raw neural spikes and positions for both conditions.
    raw_spikes = {}
    cond_pos = {}
    for condition in CONDITIONS:
        spikes, labels, _ = load_condition(args.data_root, condition, dtype=np.float64)
        pos = np.load(args.data_root / f'label_{condition}_pos.npy', allow_pickle=False).reshape(len(labels), 600, 2)
        raw_spikes[condition] = spikes  # (n_trials, 600, n_neurons)
        cond_pos[condition] = pos.astype(np.float64)

    dim_rows = []
    angle_rows = []
    align_rows = []
    var_rows = []
    resid_rows = []

    # --- 1. Raw neural space (post-onset t >= 100, subsampled every 5 ms for speed) ---
    raw_a = raw_spikes['active'][:, 100::5, :]   # (nA, 100, N)
    raw_p = raw_spikes['passive'][:, 100::5, :]  # (nP, 100, N)
    n_neurons = raw_a.shape[-1]
    raw_a_flat = raw_a.reshape(-1, n_neurons)
    raw_p_flat = raw_p.reshape(-1, n_neurons)
    raw_pool_flat = np.concatenate([raw_a_flat, raw_p_flat], axis=0)

    pr_ra, cv_ra, Qa_raw, cov_ra, lam_ra = _pca_stats(raw_a_flat)
    pr_rp, cv_rp, Qp_raw, cov_rp, lam_rp = _pca_stats(raw_p_flat)
    pr_rpool, cv_rpool, _, _, _ = _pca_stats(raw_pool_flat)
    for cname, pr, cv in (('active', pr_ra, cv_ra), ('passive', pr_rp, cv_rp), ('pooled', pr_rpool, cv_rpool)):
        row = dict(space='raw_neural', seed=0, condition=cname, ambient_dim=n_neurons, participation_ratio=pr)
        for ci_k in range(len(cv)):
            row[f'cumvar_{ci_k + 1}'] = float(cv[ci_k])
        dim_rows.append(row)

    # Raw neural principal angles & alignment index (cross-condition + split-half controls + random baseline)
    _, _, Qa_r1, cov_ra1, lam_ra1 = _pca_stats(raw_a[0::2].reshape(-1, n_neurons))
    _, _, Qa_r2, cov_ra2, lam_ra2 = _pca_stats(raw_a[1::2].reshape(-1, n_neurons))
    _, _, Qp_r1, cov_rp1, lam_rp1 = _pca_stats(raw_p[0::2].reshape(-1, n_neurons))
    _, _, Qp_r2, cov_rp2, lam_rp2 = _pca_stats(raw_p[1::2].reshape(-1, n_neurons))
    rand_raw = _random_angles_deg(n_neurons, k_sub, seed=123)
    for comp, angs in (
        ('active_vs_passive', np.degrees(np.sort(subspace_angles(Qa_raw, Qp_raw)))),
        ('active_split_half', np.degrees(np.sort(subspace_angles(Qa_r1, Qa_r2)))),
        ('passive_split_half', np.degrees(np.sort(subspace_angles(Qp_r1, Qp_r2)))),
        ('random_baseline', rand_raw),
    ):
        for idx_k, deg in enumerate(angs):
            angle_rows.append(dict(space='raw_neural', seed=0, comparison=comp, angle_index=idx_k + 1, angle_deg=float(deg)))

    for pair_name, score in (
        ('active_on_passive', _alignment_index(Qa_raw, cov_rp, lam_rp)),
        ('passive_on_active', _alignment_index(Qp_raw, cov_ra, lam_ra)),
        ('active_split_half', 0.5 * (_alignment_index(Qa_r1, cov_ra2, lam_ra2) + _alignment_index(Qa_r2, cov_ra1, lam_ra1))),
        ('passive_split_half', 0.5 * (_alignment_index(Qp_r1, cov_rp2, lam_rp2) + _alignment_index(Qp_r2, cov_rp1, lam_rp1))),
    ):
        align_rows.append(dict(space='raw_neural', seed=0, pair=pair_name, alignment_index=float(score)))

    # --- 2. Shared 128D GeoTrinity latent (pooled_trials, seeds 123/456/789) ---
    grid_post = np.arange(100, 591, 10, dtype=np.int64)
    grid_29 = np.arange(10, 571, 20, dtype=np.int64)
    rand_lat = _random_angles_deg(128, k_sub, seed=123)

    for seed in args.seeds:
        emb_path = args.results / 'geotrinity/pooled_trials' / f'seed_{seed}' / 'embeddings.npz'
        with np.load(emb_path, allow_pickle=False) as z:
            lat = z['latent'].astype(np.float64)
            cond = z['condition'].astype(np.int64)
            dirs = z['direction'].astype(np.int64)
            orig_tid = z['original_trial_id'].astype(np.int64)
            t_idx = z['time_index'].astype(np.int64)

        post_m = t_idx >= 100
        lat_a = lat[post_m & (cond == 0)]
        lat_p = lat[post_m & (cond == 1)]
        lat_pool = lat[post_m]

        pr_la, cv_la, Qa_lat, cov_la, lam_la = _pca_stats(lat_a)
        pr_lp, cv_lp, Qp_lat, cov_lp, lam_lp = _pca_stats(lat_p)
        pr_lpool, cv_lpool, _, _, _ = _pca_stats(lat_pool)
        for cname, pr, cv in (('active', pr_la, cv_la), ('passive', pr_lp, cv_lp), ('pooled', pr_lpool, cv_lpool)):
            row = dict(space='pooled_latent', seed=seed, condition=cname, ambient_dim=lat.shape[1], participation_ratio=pr)
            for ci_k in range(len(cv)):
                row[f'cumvar_{ci_k + 1}'] = float(cv[ci_k])
            dim_rows.append(row)

        # Split-half controls by even/odd original trial ID.
        even_m = (orig_tid % 2) == 0
        _, _, Qa_l1, cov_la1, lam_la1 = _pca_stats(lat[post_m & (cond == 0) & even_m])
        _, _, Qa_l2, cov_la2, lam_la2 = _pca_stats(lat[post_m & (cond == 0) & (~even_m)])
        _, _, Qp_l1, cov_lp1, lam_lp1 = _pca_stats(lat[post_m & (cond == 1) & even_m])
        _, _, Qp_l2, cov_lp2, lam_lp2 = _pca_stats(lat[post_m & (cond == 1) & (~even_m)])

        for comp, angs in (
            ('active_vs_passive', np.degrees(np.sort(subspace_angles(Qa_lat, Qp_lat)))),
            ('active_split_half', np.degrees(np.sort(subspace_angles(Qa_l1, Qa_l2)))),
            ('passive_split_half', np.degrees(np.sort(subspace_angles(Qp_l1, Qp_l2)))),
            ('random_baseline', rand_lat),
        ):
            for idx_k, deg in enumerate(angs):
                angle_rows.append(dict(space='pooled_latent', seed=seed, comparison=comp, angle_index=idx_k + 1, angle_deg=float(deg)))

        for pair_name, score in (
            ('active_on_passive', _alignment_index(Qa_lat, cov_lp, lam_lp)),
            ('passive_on_active', _alignment_index(Qp_lat, cov_la, lam_la)),
            ('active_split_half', 0.5 * (_alignment_index(Qa_l1, cov_la2, lam_la2) + _alignment_index(Qa_l2, cov_la1, lam_la1))),
            ('passive_split_half', 0.5 * (_alignment_index(Qp_l1, cov_lp2, lam_lp2) + _alignment_index(Qp_l2, cov_lp1, lam_lp1))),
        ):
            align_rows.append(dict(space='pooled_latent', seed=seed, pair=pair_name, alignment_index=float(score)))

        # Orthogonal ANOVA variance decomposition of balanced (2 x 8 x T_post) condition-direction-time means.
        cell_means = np.empty((2, 8, len(grid_post), lat.shape[1]), dtype=np.float64)
        for ci in (0, 1):
            for d in range(8):
                cd_m = (cond == ci) & (dirs == d)
                for ti, tb in enumerate(grid_post):
                    cell_means[ci, d, ti] = lat[cd_m & (t_idx == tb)].mean(axis=0)
        grand = cell_means.mean(axis=(0, 1, 2), keepdims=True)
        m_t = cell_means.mean(axis=(0, 1), keepdims=True)
        m_ct = cell_means.mean(axis=1, keepdims=True)
        m_dt = cell_means.mean(axis=0, keepdims=True)

        ss_total_struct = float(np.sum((cell_means - grand) ** 2))
        ss_time = float(np.sum((m_t - grand) ** 2)) * (2 * 8)
        ss_cond = float(np.sum((m_ct - m_t) ** 2)) * 8
        ss_dir = float(np.sum((m_dt - m_t) ** 2)) * 2
        ss_inter = float(np.sum((cell_means - m_ct - m_dt + m_t) ** 2))

        # Also measure structured vs. single-trial residual variance on grid_post.
        on_grid = np.isin(t_idx, grid_post)
        t_map = {int(tb): ti for ti, tb in enumerate(grid_post)}
        g_lat = lat[on_grid]
        g_c = cond[on_grid]
        g_d = dirs[on_grid]
        g_ti = np.array([t_map[int(tb)] for tb in t_idx[on_grid]], dtype=np.int64)
        pred_struct = cell_means[g_c, g_d, g_ti]
        tot_var = float(np.sum((g_lat - g_lat.mean(axis=0, keepdims=True)) ** 2))
        res_var = float(np.sum((g_lat - pred_struct) ** 2))
        struct_frac = 1.0 - res_var / max(tot_var, 1e-12)

        var_rows.append(dict(
            seed=seed,
            time_shared_frac=ss_time / max(ss_total_struct, 1e-12),
            condition_shift_frac=ss_cond / max(ss_total_struct, 1e-12),
            direction_shared_frac=ss_dir / max(ss_total_struct, 1e-12),
            condition_x_direction_frac=ss_inter / max(ss_total_struct, 1e-12),
            structured_of_total_frac=float(struct_frac),
            trial_residual_of_total_frac=float(1.0 - struct_frac),
        ))

        # Within-direction single-trial residual coupling (5-fold trial-grouped RidgeCV on 29-anchor grid).
        alphas = np.logspace(-1, 4, 12)
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for ci, condition in enumerate(CONDITIONS):
            c_mask_all = cond == ci
            pos_arr = cond_pos[condition]
            unique_trials = np.unique(orig_tid[c_mask_all])
            folds = list(kf.split(unique_trials))
            for tb in grid_29:
                m_t_bin = c_mask_all & (t_idx == tb)
                X_bin = lat[m_t_bin].copy()
                tids_bin = orig_tid[m_t_bin]
                dirs_bin = dirs[m_t_bin]
                Y_bin = pos_arr[tids_bin, tb].copy()
                # Subtract within-(condition, direction, time) means to isolate single-trial residuals.
                for d in range(8):
                    dm = dirs_bin == d
                    if dm.sum() > 1:
                        X_bin[dm] -= X_bin[dm].mean(axis=0, keepdims=True)
                        Y_bin[dm] -= Y_bin[dm].mean(axis=0, keepdims=True)
                preds = np.zeros_like(Y_bin)
                for tr_idx, te_idx in folds:
                    tr_tids = set(unique_trials[tr_idx].tolist())
                    tr_m = np.array([int(t) in tr_tids for t in tids_bin], dtype=bool)
                    te_m = ~tr_m
                    model = RidgeCV(alphas=alphas).fit(X_bin[tr_m], Y_bin[tr_m])
                    preds[te_m] = model.predict(X_bin[te_m])
                r2_x = float(r2_score(Y_bin[:, 0], preds[:, 0]))
                r2_y = float(r2_score(Y_bin[:, 1], preds[:, 1]))
                rx = float(np.corrcoef(Y_bin[:, 0], preds[:, 0])[0, 1])
                ry = float(np.corrcoef(Y_bin[:, 1], preds[:, 1])[0, 1])
                resid_rows.append(dict(
                    seed=seed,
                    condition=condition,
                    time_bin=int(tb),
                    time_ms=int(tb) - 100,
                    residual_r2=0.5 * (r2_x + r2_y),
                    residual_pearson=0.5 * (rx + ry),
                ))

    write_csv(out_dir / 'subspace_dimensionality.csv', dim_rows)
    write_csv(out_dir / 'principal_angles.csv', angle_rows)
    write_csv(out_dir / 'alignment_index.csv', align_rows)
    write_csv(out_dir / 'variance_decomposition.csv', var_rows)
    write_csv(out_dir / 'residual_coupling.csv', resid_rows)

    # Aggregate summary.json
    def _ms(vals):
        return dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    summary = {
        'dimensionality': {
            'raw_neural': {
                c: float(next(r['participation_ratio'] for r in dim_rows if r['space'] == 'raw_neural' and r['condition'] == c))
                for c in ('active', 'passive', 'pooled')
            },
            'pooled_latent': {
                c: _ms([r['participation_ratio'] for r in dim_rows if r['space'] == 'pooled_latent' and r['condition'] == c])
                for c in ('active', 'passive', 'pooled')
            },
        },
        'principal_angles_k10_mean_deg': {
            space: {
                comp: _ms([
                    float(np.mean([r['angle_deg'] for r in angle_rows if r['space'] == space and r['comparison'] == comp and r['seed'] == s]))
                    for s in (args.seeds if space == 'pooled_latent' else [0])
                ])
                for comp in ('active_vs_passive', 'active_split_half', 'passive_split_half', 'random_baseline')
            }
            for space in ('pooled_latent', 'raw_neural')
        },
        'alignment_index': {
            space: {
                pair: _ms([r['alignment_index'] for r in align_rows if r['space'] == space and r['pair'] == pair])
                for pair in ('active_on_passive', 'passive_on_active', 'active_split_half', 'passive_split_half')
            }
            for space in ('pooled_latent', 'raw_neural')
        },
        'variance_decomposition': {
            k: _ms([r[k] for r in var_rows])
            for k in ('time_shared_frac', 'condition_shift_frac', 'direction_shared_frac',
                      'condition_x_direction_frac', 'structured_of_total_frac')
        },
        'residual_coupling_post': {
            c: {
                'mean_r2': _ms([
                    float(np.mean([r['residual_r2'] for r in resid_rows if r['condition'] == c and r['seed'] == s and r['time_ms'] >= 0]))
                    for s in args.seeds
                ]),
                'peak_r2': _ms([
                    float(max(r['residual_r2'] for r in resid_rows if r['condition'] == c and r['seed'] == s and r['time_ms'] >= 0))
                    for s in args.seeds
                ]),
                'mean_pearson': _ms([
                    float(np.mean([r['residual_pearson'] for r in resid_rows if r['condition'] == c and r['seed'] == s and r['time_ms'] >= 0]))
                    for s in args.seeds
                ]),
            }
            for c in CONDITIONS
        },
    }
    write_json(out_dir / 'summary.json', summary)

    # Bilingual report.md (English + Chinese)
    d_lat = summary['dimensionality']['pooled_latent']
    d_raw = summary['dimensionality']['raw_neural']
    ang_lat = summary['principal_angles_k10_mean_deg']['pooled_latent']
    ang_raw = summary['principal_angles_k10_mean_deg']['raw_neural']
    al_lat = summary['alignment_index']['pooled_latent']
    al_raw = summary['alignment_index']['raw_neural']
    vd = summary['variance_decomposition']
    rc = summary['residual_coupling_post']

    md = [
        '# Monkey Active vs. Passive Subspace Geometry & Residual Coupling Report / 子空间几何与单试次残差耦合分析报告',
        '',
        '## English',
        '',
        '### 1. Intrinsic Dimensionality (Participation Ratio, post-onset `t ≥ 0 ms`)',
        f'- **Shared 128D GeoTrinity latent**: Active = `{d_lat["active"]["mean"]:.2f} ± {d_lat["active"]["sd"]:.2f}`, '
        f'Passive = `{d_lat["passive"]["mean"]:.2f} ± {d_lat["passive"]["sd"]:.2f}`, '
        f'Pooled = `{d_lat["pooled"]["mean"]:.2f} ± {d_lat["pooled"]["sd"]:.2f}`.',
        f'- **Raw neural space ({n_neurons} neurons)**: Active = `{d_raw["active"]:.2f}`, '
        f'Passive = `{d_raw["passive"]:.2f}`, Pooled = `{d_raw["pooled"]:.2f}`.',
        '',
        f'### 2. Subspace Principal Angles (top-{k_sub} PCA subspaces, mean angle in degrees)',
        f'- **Shared 128D latent**: Active vs. Passive = `{ang_lat["active_vs_passive"]["mean"]:.1f}° ± {ang_lat["active_vs_passive"]["sd"]:.1f}°` '
        f'(Active split-half = `{ang_lat["active_split_half"]["mean"]:.1f}°`, Passive split-half = `{ang_lat["passive_split_half"]["mean"]:.1f}°`, '
        f'random 128D baseline = `{ang_lat["random_baseline"]["mean"]:.1f}°`).',
        f'- **Raw neural space**: Active vs. Passive = `{ang_raw["active_vs_passive"]["mean"]:.1f}°` '
        f'(Active split-half = `{ang_raw["active_split_half"]["mean"]:.1f}°`, Passive split-half = `{ang_raw["passive_split_half"]["mean"]:.1f}°`, '
        f'random baseline = `{ang_raw["random_baseline"]["mean"]:.1f}°`).',
        '',
        f'### 3. Elsayed Subspace Alignment Index (top-{k_sub} subspaces)',
        f'- **Shared 128D latent**: Active→Passive = `{al_lat["active_on_passive"]["mean"]:.3f} ± {al_lat["active_on_passive"]["sd"]:.3f}`, '
        f'Passive→Active = `{al_lat["passive_on_active"]["mean"]:.3f} ± {al_lat["passive_on_active"]["sd"]:.3f}` '
        f'(split-half controls: Active `{al_lat["active_split_half"]["mean"]:.3f}`, Passive `{al_lat["passive_split_half"]["mean"]:.3f}`).',
        f'- **Raw neural space**: Active→Passive = `{al_raw["active_on_passive"]["mean"]:.3f}`, '
        f'Passive→Active = `{al_raw["passive_on_active"]["mean"]:.3f}` '
        f'(split-half controls: Active `{al_raw["active_split_half"]["mean"]:.3f}`, Passive `{al_raw["passive_split_half"]["mean"]:.3f}`).',
        '',
        '### 4. Orthogonal Variance Decomposition (post-onset structured 128D latent variance)',
        f'- Shared time progression: `{100 * vd["time_shared_frac"]["mean"]:.1f}% ± {100 * vd["time_shared_frac"]["sd"]:.1f}%`',
        f'- Condition-mean shift (Active − Passive): `{100 * vd["condition_shift_frac"]["mean"]:.1f}% ± {100 * vd["condition_shift_frac"]["sd"]:.1f}%`',
        f'- Shared direction modulation: `{100 * vd["direction_shared_frac"]["mean"]:.1f}% ± {100 * vd["direction_shared_frac"]["sd"]:.1f}%`',
        f'- Condition × Direction interaction: `{100 * vd["condition_x_direction_frac"]["mean"]:.1f}% ± {100 * vd["condition_x_direction_frac"]["sd"]:.1f}%`',
        f'- Structured fraction of total post-onset variance: `{100 * vd["structured_of_total_frac"]["mean"]:.1f}% ± {100 * vd["structured_of_total_frac"]["sd"]:.1f}%`',
        '',
        '### 5. Within-Direction Single-Trial Residual Coupling (5-fold trial-CV Ridge, post-onset `t ≥ 0 ms`)',
        f'- **Active**: mean residual $R^2$ = `{rc["active"]["mean_r2"]["mean"]:.3f} ± {rc["active"]["mean_r2"]["sd"]:.3f}` '
        f'(peak = `{rc["active"]["peak_r2"]["mean"]:.3f} ± {rc["active"]["peak_r2"]["sd"]:.3f}`, mean $r$ = `{rc["active"]["mean_pearson"]["mean"]:.3f}`).',
        f'- **Passive**: mean residual $R^2$ = `{rc["passive"]["mean_r2"]["mean"]:.3f} ± {rc["passive"]["mean_r2"]["sd"]:.3f}` '
        f'(peak = `{rc["passive"]["peak_r2"]["mean"]:.3f} ± {rc["passive"]["peak_r2"]["sd"]:.3f}`, mean $r$ = `{rc["passive"]["mean_pearson"]["mean"]:.3f}`).',
        '',
        '## 中文',
        '',
        '### 1. 内在维度（参与率 Participation Ratio，运动开始后 `t ≥ 0 ms`）',
        f'- **共享 128D 潜空间**：Active = `{d_lat["active"]["mean"]:.2f} ± {d_lat["active"]["sd"]:.2f}`，'
        f'Passive = `{d_lat["passive"]["mean"]:.2f} ± {d_lat["passive"]["sd"]:.2f}`，'
        f'Pooled = `{d_lat["pooled"]["mean"]:.2f} ± {d_lat["pooled"]["sd"]:.2f}`。',
        f'- **原始神经元空间（{n_neurons} 神经元）**：Active = `{d_raw["active"]:.2f}`，'
        f'Passive = `{d_raw["passive"]:.2f}`，Pooled = `{d_raw["pooled"]:.2f}`。',
        '',
        f'### 2. 子空间主夹角（前 {k_sub} 维 PCA 子空间平均夹角）',
        f'- **共享 128D 潜空间**：Active vs. Passive = `{ang_lat["active_vs_passive"]["mean"]:.1f}° ± {ang_lat["active_vs_passive"]["sd"]:.1f}°`'
        f'（Active 同条件半折对照 `{ang_lat["active_split_half"]["mean"]:.1f}°`，Passive 同条件半折对照 `{ang_lat["passive_split_half"]["mean"]:.1f}°`，'
        f'随机 128D 基线 `{ang_lat["random_baseline"]["mean"]:.1f}°`）。',
        f'- **原始神经元空间**：Active vs. Passive = `{ang_raw["active_vs_passive"]["mean"]:.1f}°`'
        f'（Active 半折 `{ang_raw["active_split_half"]["mean"]:.1f}°`，Passive 半折 `{ang_raw["passive_split_half"]["mean"]:.1f}°`，'
        f'随机基线 `{ang_raw["random_baseline"]["mean"]:.1f}°`）。',
        '',
        f'### 3. Elsayed 子空间对齐指数（前 {k_sub} 维子空间）',
        f'- **共享 128D 潜空间**：Active→Passive = `{al_lat["active_on_passive"]["mean"]:.3f} ± {al_lat["active_on_passive"]["sd"]:.3f}`，'
        f'Passive→Active = `{al_lat["passive_on_active"]["mean"]:.3f} ± {al_lat["passive_on_active"]["sd"]:.3f}`'
        f'（同条件半折对照：Active `{al_lat["active_split_half"]["mean"]:.3f}`，Passive `{al_lat["passive_split_half"]["mean"]:.3f}`）。',
        f'- **原始神经元空间**：Active→Passive = `{al_raw["active_on_passive"]["mean"]:.3f}`，'
        f'Passive→Active = `{al_raw["passive_on_active"]["mean"]:.3f}`'
        f'（同条件半折对照：Active `{al_raw["active_split_half"]["mean"]:.3f}`，Passive `{al_raw["passive_split_half"]["mean"]:.3f}`）。',
        '',
        '### 4. 运动后结构化方差的正交分解（共享 128D 潜空间）',
        f'- 共享时间演化：`{100 * vd["time_shared_frac"]["mean"]:.1f}% ± {100 * vd["time_shared_frac"]["sd"]:.1f}%`',
        f'- 纯条件均值平移（Active − Passive）：`{100 * vd["condition_shift_frac"]["mean"]:.1f}% ± {100 * vd["condition_shift_frac"]["sd"]:.1f}%`',
        f'- 共享方向调制：`{100 * vd["direction_shared_frac"]["mean"]:.1f}% ± {100 * vd["direction_shared_frac"]["sd"]:.1f}%`',
        f'- 条件 × 方向交互项：`{100 * vd["condition_x_direction_frac"]["mean"]:.1f}% ± {100 * vd["condition_x_direction_frac"]["sd"]:.1f}%`',
        f'- 结构化方差占总方差比例：`{100 * vd["structured_of_total_frac"]["mean"]:.1f}% ± {100 * vd["structured_of_total_frac"]["sd"]:.1f}%`',
        '',
        '### 5. 同方向内单试次残差行为耦合（5 折试次交叉验证 Ridge，`t ≥ 0 ms`）',
        f'- **Active**：平均残差 $R^2$ = `{rc["active"]["mean_r2"]["mean"]:.3f} ± {rc["active"]["mean_r2"]["sd"]:.3f}`'
        f'（峰值 `{rc["active"]["peak_r2"]["mean"]:.3f} ± {rc["active"]["peak_r2"]["sd"]:.3f}`，平均 $r$ = `{rc["active"]["mean_pearson"]["mean"]:.3f}`）。',
        f'- **Passive**：平均残差 $R^2$ = `{rc["passive"]["mean_r2"]["mean"]:.3f} ± {rc["passive"]["mean_r2"]["sd"]:.3f}`'
        f'（峰值 `{rc["passive"]["peak_r2"]["mean"]:.3f} ± {rc["passive"]["peak_r2"]["sd"]:.3f}`，平均 $r$ = `{rc["passive"]["mean_pearson"]["mean"]:.3f}`）。',
        '',
    ]
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Active vs. Passive subspace analysis saved to {out_dir}', flush=True)


def main_method_benchmark(argv=None):
    """Cross-algorithm benchmark: time-resolved decoding, common-grid tangling, 2D fidelity & generalization gap, paired trial stats, and runtime."""
    from scipy.spatial.distance import cdist
    from scipy.stats import wilcoxon
    from sklearn.metrics import balanced_accuracy_score, r2_score

    parser = argparse.ArgumentParser(description='Cross-algorithm Monkey benchmark (items 1, 3, 4, 5).')
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/method_benchmark).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--n-bootstrap', type=int, default=10000)
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'method_benchmark')
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = calc_root(args.results) / 'individual_trials_eval_train_test'
    methods = ('cebra', 'marble', 'bcne', 'geotrinity')
    baselines = ('cebra', 'marble', 'bcne')
    grid_29 = np.arange(10, 571, 20, dtype=np.int64)

    def _holm_adjust(pvals):
        n = len(pvals)
        order = np.argsort(pvals)
        adj = np.empty(n, dtype=np.float64)
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, float(pvals[idx]) * (n - rank))
            running = max(running, val)
            adj[idx] = running
        return adj.tolist()

    def _first_sustained(series, thresh):
        for idx in range(len(series) - 1):
            if series[idx][1] >= thresh and series[idx + 1][1] >= thresh:
                return int(series[idx][0])
        return None

    # --- Item 1a: Time-resolved held-out native decoding across all 4 methods ---
    decoding_rows = []
    for condition in CONDITIONS:
        for method in methods:
            for seed in args.seeds:
                npz_path = eval_dir / f'native_{condition}_{method}_seed_{seed}.npz'
                with np.load(npz_path, allow_pickle=False) as d:
                    t_idx = d['test_time_index'].astype(np.int64)
                    y_pos = d['test_true_position'].astype(np.float64)
                    p_pos = d['test_decoded_position'].astype(np.float64)
                    y_dir = d['test_true_direction'].astype(np.int64)
                    p_dir = d['test_decoded_direction'].astype(np.int64)
                for tb in np.sort(np.unique(t_idx)):
                    mask = t_idx == tb
                    r2_x = float(r2_score(y_pos[mask, 0], p_pos[mask, 0]))
                    r2_y = float(r2_score(y_pos[mask, 1], p_pos[mask, 1]))
                    decoding_rows.append(dict(
                        condition=condition,
                        method=method,
                        seed=seed,
                        time_bin=int(tb),
                        time_ms=int(tb) - 100,
                        direction_balanced_accuracy=float(balanced_accuracy_score(y_dir[mask], p_dir[mask])),
                        position_r2=0.5 * (r2_x + r2_y),
                        position_euclidean_error=float(np.linalg.norm(y_pos[mask] - p_pos[mask], axis=1).mean()),
                    ))
    write_csv(out_dir / 'time_resolved_decoding_all_methods.csv', decoding_rows)

    # --- Item 1b: Common-grid (29-anchor) Russo et al. (2018) Trajectory Tangling ---
    tangling_rows = []
    tangling_time_rows = []
    for condition in CONDITIONS:
        for method in methods:
            fname = 'embedding.npz' if method == 'geotrinity' else 'latent_features.npz'
            for seed in args.seeds:
                src = run_dir(args.results, method, 'individual_trials', condition, seed) / fname
                with np.load(src, allow_pickle=False) as z:
                    lat = z['latent'].astype(np.float64)
                    dirs = z['direction'].astype(np.int64)
                    times = z['time_index'].astype(np.int64)
                traj = np.empty((8, len(grid_29), lat.shape[1]), dtype=np.float64)
                for d_i in range(8):
                    d_mask = dirs == d_i
                    for ti, tb in enumerate(grid_29):
                        pts = lat[d_mask & (times == tb)]
                        if len(pts) == 0:
                            raise ValueError(f'Missing anchor {tb} for {condition}/{method}/seed_{seed}/dir_{d_i}')
                        traj[d_i, ti] = pts.mean(axis=0)
                vel = np.gradient(traj, 0.020, axis=1)  # 20 ms common grid step -> units / second
                z_flat = traj.reshape(-1, lat.shape[1])
                v_flat = vel.reshape(-1, lat.shape[1])
                eps = 0.1 * float(np.mean(np.sum((z_flat - z_flat.mean(axis=0, keepdims=True)) ** 2, axis=1)))
                d_pos_sq = cdist(z_flat, z_flat, metric='sqeuclidean')
                d_vel_sq = cdist(v_flat, v_flat, metric='sqeuclidean')
                q_all = np.max(d_vel_sq / (d_pos_sq + eps), axis=1).reshape(8, len(grid_29))
                q_mean_t = q_all.mean(axis=0)
                q_p90_t = np.percentile(q_all, 90, axis=0)
                for ti, tb in enumerate(grid_29):
                    tangling_time_rows.append(dict(
                        condition=condition,
                        method=method,
                        seed=seed,
                        time_bin=int(tb),
                        time_ms=int(tb) - 100,
                        tangling_mean=float(q_mean_t[ti]),
                        tangling_p90=float(q_p90_t[ti]),
                    ))
                tangling_rows.append(dict(
                    condition=condition,
                    method=method,
                    seed=seed,
                    latent_dim=int(lat.shape[1]),
                    tangling_median=float(np.median(q_all)),
                    tangling_mean=float(np.mean(q_all)),
                    tangling_p90=float(np.percentile(q_all, 90)),
                    tangling_max=float(np.max(q_all)),
                ))
    write_csv(out_dir / 'trajectory_tangling_all_methods.csv', tangling_rows)
    write_csv(out_dir / 'trajectory_tangling_time_all_methods.csv', tangling_time_rows)

    # --- Item 3: 2D Visualization Fidelity & Inductive Generalization Gap ---
    per_seed_lookup = {}
    for space in ('native', 'visualization'):
        with (eval_dir / f'{space}_per_seed.csv').open(newline='') as fh:
            for row in csv.DictReader(fh):
                key = (space, row['condition'], row['method'], int(row['seed']), row['split'], row['metric'])
                per_seed_lookup[key] = float(row['value'])

    fidelity_rows = []
    target_metrics = ('position_r2', 'direction_balanced_accuracy', 'position_mean_euclidean_error')
    for condition in CONDITIONS:
        for method in methods:
            for metric in target_metrics:
                for seed in args.seeds:
                    nat_oof = per_seed_lookup[('native', condition, method, seed, 'train_oof', metric)]
                    nat_test = per_seed_lookup[('native', condition, method, seed, 'test', metric)]
                    vis_oof = per_seed_lookup[('visualization', condition, method, seed, 'train_oof', metric)]
                    vis_test = per_seed_lookup[('visualization', condition, method, seed, 'test', metric)]
                    retention_ratio = (vis_test / nat_test) if abs(nat_test) > 1e-12 else None
                    fidelity_rows.append(dict(
                        condition=condition,
                        method=method,
                        metric=metric,
                        seed=seed,
                        native_oof=nat_oof,
                        native_test=nat_test,
                        native_gap_oof_minus_test=nat_oof - nat_test,
                        vis_oof=vis_oof,
                        vis_test=vis_test,
                        vis_gap_oof_minus_test=vis_oof - vis_test,
                        vis_minus_native_test=vis_test - nat_test,
                        vis_over_native_test_ratio=retention_ratio,
                    ))
    write_csv(out_dir / 'fidelity_and_generalization_gap.csv', fidelity_rows)

    # --- Item 4: Per-trial paired significance tests (GeoTrinity vs. each baseline) ---
    rng = np.random.default_rng(123)
    sig_rows = []
    for space in ('native', 'visualization'):
        for condition in CONDITIONS:
            # Compute per-trial held-out scores averaged across seeds.
            trial_scores = {m: {'position_euclidean_error': [], 'direction_accuracy': []} for m in methods}
            ref_trials = None
            for method in methods:
                seed_pos, seed_dir = [], []
                for seed in args.seeds:
                    npz_path = eval_dir / f'{space}_{condition}_{method}_seed_{seed}.npz'
                    with np.load(npz_path, allow_pickle=False) as d:
                        tids = d['test_trial_index'].astype(np.int64)
                        y_pos = d['test_true_position'].astype(np.float64)
                        p_pos = d['test_decoded_position'].astype(np.float64)
                        y_dir = d['test_true_direction'].astype(np.int64)
                        p_dir = d['test_decoded_direction'].astype(np.int64)
                    uniq_tids = np.sort(np.unique(tids))
                    if ref_trials is None:
                        ref_trials = uniq_tids
                    elif not np.array_equal(uniq_tids, ref_trials):
                        raise ValueError(f'Held-out trial mismatch for {space}/{condition}/{method}/seed_{seed}')
                    per_t_pos = np.array([
                        float(np.linalg.norm(y_pos[tids == tid] - p_pos[tids == tid], axis=1).mean())
                        for tid in uniq_tids
                    ])
                    per_t_dir = np.array([
                        float(np.mean(y_dir[tids == tid] == p_dir[tids == tid]))
                        for tid in uniq_tids
                    ])
                    seed_pos.append(per_t_pos)
                    seed_dir.append(per_t_dir)
                trial_scores[method]['position_euclidean_error'] = np.mean(seed_pos, axis=0)
                trial_scores[method]['direction_accuracy'] = np.mean(seed_dir, axis=0)

            n_trials = len(ref_trials)
            for metric, lower_is_better in (('position_euclidean_error', True), ('direction_accuracy', False)):
                g_vals = trial_scores['geotrinity'][metric]
                group_rows = []
                raw_pvals = []
                for base in baselines:
                    b_vals = trial_scores[base][metric]
                    diff = g_vals - b_vals
                    mean_diff = float(np.mean(diff))
                    sd_diff = float(np.std(diff, ddof=1))
                    cohen_dz = mean_diff / sd_diff if sd_diff > 1e-12 else 0.0
                    if np.allclose(diff, 0.0):
                        w_stat, p_val = 0.0, 1.0
                    else:
                        res = wilcoxon(g_vals, b_vals, alternative='two-sided')
                        w_stat, p_val = float(res.statistic), float(res.pvalue)
                    boot_idx = rng.integers(0, n_trials, size=(args.n_bootstrap, n_trials))
                    boot_means = diff[boot_idx].mean(axis=1)
                    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
                    win_rate = float(np.mean(g_vals < b_vals) if lower_is_better else np.mean(g_vals > b_vals))
                    raw_pvals.append(p_val)
                    group_rows.append(dict(
                        space=space,
                        condition=condition,
                        metric=metric,
                        baseline=base,
                        n_trials=n_trials,
                        geotrinity_mean=float(np.mean(g_vals)),
                        baseline_mean=float(np.mean(b_vals)),
                        mean_diff_geotrinity_minus_baseline=mean_diff,
                        ci95_low=float(ci_lo),
                        ci95_high=float(ci_hi),
                        cohen_dz=float(cohen_dz),
                        geotrinity_win_rate=win_rate,
                        wilcoxon_stat=w_stat,
                        p_value=p_val,
                    ))
                adj_pvals = _holm_adjust(raw_pvals)
                for row, p_adj in zip(group_rows, adj_pvals, strict=True):
                    row['p_value_holm'] = p_adj
                    sig_rows.append(row)
    write_csv(out_dir / 'paired_trial_significance.csv', sig_rows)

    # --- Item 5: Runtime & memory/VRAM benchmark from manifests ---
    runtime_rows = []
    specs = [
        ('cebra', 'individual_trials'),
        ('marble', 'individual_trials'),
        ('bcne', 'individual_trials'),
        ('geotrinity', 'individual_trials'),
        ('tphate', 'averaged_trials'),
        ('cebra', 'eval'),
        ('marble', 'eval'),
        ('bcne', 'eval'),
        ('geotrinity', 'eval'),
    ]
    for method, branch in specs:
        for condition in CONDITIONS:
            for seed in args.seeds:
                mf = run_dir(args.results, method, branch, condition, seed) / 'manifest.json'
                if not mf.is_file():
                    continue
                meta = json.loads(mf.read_text())
                runtime_rows.append(dict(
                    method=method,
                    branch=branch,
                    condition=condition,
                    seed=seed,
                    elapsed_seconds=meta.get('elapsed_seconds'),
                    process_peak_rss_mb=meta.get('process_peak_rss_mb'),
                    peak_cuda_allocated_mb=meta.get('peak_cuda_allocated_mb'),
                    device=meta.get('device') or ('cuda' if meta.get('peak_cuda_allocated_mb') else ''),
                ))
    write_csv(out_dir / 'runtime_resources.csv', runtime_rows)

    # --- Aggregate structured summary ---
    summary = {'time_resolved': {}, 'tangling': {}, 'fidelity_gap': {}, 'paired_sig': {}, 'runtime': {}}
    for condition in CONDITIONS:
        summary['time_resolved'][condition] = {}
        summary['tangling'][condition] = {}
        summary['fidelity_gap'][condition] = {}
        for method in methods:
            c_dec = [r for r in decoding_rows if r['condition'] == condition and r['method'] == method]
            ts = sorted({r['time_ms'] for r in c_dec})
            acc_t = [(t, float(np.mean([r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] == t]))) for t in ts]
            r2_t = [(t, float(np.mean([r['position_r2'] for r in c_dec if r['time_ms'] == t]))) for t in ts]
            summary['time_resolved'][condition][method] = dict(
                pre_onset_dir_acc=float(np.mean([r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] < 0])),
                post_onset_dir_acc=float(np.mean([r['direction_balanced_accuracy'] for r in c_dec if r['time_ms'] >= 0])),
                dir_onset_latency_ms=_first_sustained(acc_t, 0.25),
                dir_peak=float(max(v for _, v in acc_t)),
                dir_peak_ms=int(max(acc_t, key=lambda x: x[1])[0]),
                pos_r2_peak=float(max(v for _, v in r2_t)),
                pos_r2_peak_ms=int(max(r2_t, key=lambda x: x[1])[0]),
            )
            c_tan = [r for r in tangling_rows if r['condition'] == condition and r['method'] == method]
            summary['tangling'][condition][method] = dict(
                latent_dim=int(c_tan[0]['latent_dim']),
                median_mean=float(np.mean([r['tangling_median'] for r in c_tan])),
                p90_mean=float(np.mean([r['tangling_p90'] for r in c_tan])),
                p90_sd=float(np.std([r['tangling_p90'] for r in c_tan], ddof=1)),
            )
            summary['fidelity_gap'][condition][method] = {}
            for metric in ('position_r2', 'direction_balanced_accuracy'):
                c_fid = [r for r in fidelity_rows if r['condition'] == condition and r['method'] == method and r['metric'] == metric]
                summary['fidelity_gap'][condition][method][metric] = dict(
                    native_oof=float(np.mean([r['native_oof'] for r in c_fid])),
                    native_test=float(np.mean([r['native_test'] for r in c_fid])),
                    native_gap=float(np.mean([r['native_gap_oof_minus_test'] for r in c_fid])),
                    vis_test=float(np.mean([r['vis_test'] for r in c_fid])),
                    vis_minus_native=float(np.mean([r['vis_minus_native_test'] for r in c_fid])),
                )

    for r in sig_rows:
        if r['space'] == 'native':
            summary['paired_sig'][f'{r["condition"]}:{r["metric"]}:vs_{r["baseline"]}'] = dict(
                mean_diff=r['mean_diff_geotrinity_minus_baseline'],
                ci95=[r['ci95_low'], r['ci95_high']],
                cohen_dz=r['cohen_dz'],
                win_rate=r['geotrinity_win_rate'],
                p_holm=r['p_value_holm'],
            )

    for method, branch in (('cebra', 'individual_trials'), ('marble', 'individual_trials'),
                           ('bcne', 'individual_trials'), ('geotrinity', 'individual_trials'),
                           ('tphate', 'averaged_trials')):
        sub = [r for r in runtime_rows if r['method'] == method and r['branch'] == branch and r['elapsed_seconds'] is not None]
        if sub:
            cuda_vals = [r['peak_cuda_allocated_mb'] for r in sub if r['peak_cuda_allocated_mb'] is not None]
            summary['runtime'][f'{method}:{branch}'] = dict(
                elapsed_mean_s=float(np.mean([r['elapsed_seconds'] for r in sub])),
                elapsed_sd_s=float(np.std([r['elapsed_seconds'] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                rss_mean_mb=float(np.mean([r['process_peak_rss_mb'] for r in sub if r['process_peak_rss_mb'] is not None])),
                cuda_mean_mb=float(np.mean(cuda_vals)) if cuda_vals else None,
            )
    write_json(out_dir / 'summary.json', summary)

    # --- Bilingual Markdown report (English + Chinese) ---
    md = [
        '# Monkey Cross-Algorithm Benchmark Report / 猴脑跨算法综合评测报告',
        '',
        '## English',
        '',
        '### 1. Time-Resolved Held-Out Decoding & Common-Grid (29-Anchor) Trajectory Tangling',
        '',
        '| Condition | Method | Pre-onset Dir Acc (`t<0`) | Dir Onset Latency (≥0.25) | Peak Dir Acc (@ms) | Peak Pos R² (@ms) | Tangling P90 (mean ± SD) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for cond in CONDITIONS:
        for m in methods:
            tr = summary['time_resolved'][cond][m]
            tg = summary['tangling'][cond][m]
            lat_s = 'NA' if tr['dir_onset_latency_ms'] is None else f'{tr["dir_onset_latency_ms"]} ms'
            md.append(
                f'| {cond.capitalize()} | `{m}` | {tr["pre_onset_dir_acc"]:.3f} | {lat_s} '
                f'| {tr["dir_peak"]:.3f} ({tr["dir_peak_ms"]}) | {tr["pos_r2_peak"]:.3f} ({tr["pos_r2_peak_ms"]}) '
                f'| {tg["p90_mean"]:.1f} ± {tg["p90_sd"]:.1f} |'
            )

    md.extend([
        '',
        '### 2. Inductive Generalization Gap (`OOF − Test`) & 2D Visualization Fidelity (`2D − Native`)',
        '',
        '| Condition | Method | Native Pos R² (OOF / Test / Gap) | 2D Pos R² (Test / Δ vs Native) | Native Dir Acc (OOF / Test / Gap) | 2D Dir Acc (Test / Δ vs Native) |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for cond in CONDITIONS:
        for m in methods:
            fp = summary['fidelity_gap'][cond][m]['position_r2']
            fd = summary['fidelity_gap'][cond][m]['direction_balanced_accuracy']
            md.append(
                f'| {cond.capitalize()} | `{m}` '
                f'| {fp["native_oof"]:.3f} / {fp["native_test"]:.3f} / {fp["native_gap"]:+.3f} '
                f'| {fp["vis_test"]:.3f} ({fp["vis_minus_native"]:+.3f}) '
                f'| {fd["native_oof"]:.3f} / {fd["native_test"]:.3f} / {fd["native_gap"]:+.3f} '
                f'| {fd["vis_test"]:.3f} ({fd["vis_minus_native"]:+.3f}) |'
            )

    md.extend([
        '',
        '### 3. Per-Trial Paired Significance Tests (Native Held-Out: GeoTrinity vs. Baselines)',
        '',
        '| Condition | Metric | Baseline | GeoTrinity − Baseline [95% CI] | Cohen dz | Win Rate | Wilcoxon p (Holm) |',
        '|---|---|---|---:|---:|---:|---:|',
    ])
    for r in sig_rows:
        if r['space'] != 'native':
            continue
        md.append(
            f'| {r["condition"].capitalize()} | `{r["metric"]}` | `{r["baseline"]}` '
            f'| {r["mean_diff_geotrinity_minus_baseline"]:+.3f} [{r["ci95_low"]:+.3f}, {r["ci95_high"]:+.3f}] '
            f'| {r["cohen_dz"]:+.2f} | {100.0 * r["geotrinity_win_rate"]:.1f}% | {r["p_value_holm"]:.3e} |'
        )

    md.extend([
        '',
        '### 4. Runtime & Memory Footprint (Mean ± SD across seeds & conditions)',
        '',
        '| Method (Branch) | Elapsed Time (s) | Peak Host RSS (MiB) | Peak CUDA Alloc (MiB) |',
        '|---|---:|---:|---:|',
    ])
    for key, val in summary['runtime'].items():
        cuda_s = 'NA' if val['cuda_mean_mb'] is None else f'{val["cuda_mean_mb"]:.1f}'
        md.append(
            f'| `{key}` | {val["elapsed_mean_s"]:.1f} ± {val["elapsed_sd_s"]:.1f} | {val["rss_mean_mb"]:.1f} | {cuda_s} |'
        )

    md.extend([
        '',
        '## 中文',
        '',
        '- **逐时刻留出解码与统一 29 锚点轨迹缠绕度（Trajectory Tangling）**：在完全一致的 29 个时间锚点（`-90..+470 ms`）上比较 4 种算法（`cebra`、`marble`、`bcne`、`geotrinity`）的原生潜空间留出解码动态与 Russo et al. (2018) 轨迹缠绕度（详见上表 1）。',
        '- **归纳泛化落差（`OOF − Test`）与 2D 可视化保真度（`2D − Native`）**：量化各算法从训练折外（OOF）到留出测试试次（Test）的泛化衰减，以及从原生高维潜空间投影到 2D 可视化空间后的行为解码保留度（详见上表 2）。',
        '- **试次级配对显著性检验（Active `N=39` / Passive `N=35` 留出试次）**：将每个留出试次的 3 个随机种子结果取均值后，对 GeoTrinity 与各基线执行双侧配对 Wilcoxon 符号秩检验、10,000 次配对自助法 95% 置信区间、配对效应量 Cohen\'s $d_z$ 及 Holm-Bonferroni 多重比较校正（详见上表 3）。',
        '- **计算耗时与内存开销**：汇总各算法在 `individual_trials`（及 `tphate` 在 `averaged_trials`）上的平均运行时间、进程峰值 RSS 内存与 GPU 显存峰值（详见上表 4）。',
        '',
    ])
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Cross-algorithm benchmark saved to {out_dir}', flush=True)


def _slerp_latent_batch(z0, z1, alpha):
    """Spherical linear interpolation along the last axis with linear norm interpolation."""
    import torch

    n0 = torch.linalg.norm(z0, dim=-1, keepdim=True).clamp_min(1e-8)
    n1 = torch.linalg.norm(z1, dim=-1, keepdim=True).clamp_min(1e-8)
    u0 = z0 / n0
    u1 = z1 / n1
    dot = (u0 * u1).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    a = torch.as_tensor(alpha, device=z0.device, dtype=z0.dtype)
    w0 = torch.sin((1.0 - a) * omega) / sin_omega.clamp_min(1e-6)
    w1 = torch.sin(a * omega) / sin_omega.clamp_min(1e-6)
    small = sin_omega < 1e-4
    u_interp = torch.where(small, (1.0 - a) * u0 + a * u1, w0 * u0 + w1 * u1)
    u_interp = u_interp / torch.linalg.norm(u_interp, dim=-1, keepdim=True).clamp_min(1e-8)
    norm_interp = (1.0 - a) * n0 + a * n1
    return u_interp * norm_interp


def _extract_decoder_features(trials: np.ndarray) -> np.ndarray:
    """Bin movement-window neural activity (0..450 ms -> 9 x 50 ms bins) for real-data direction decoding."""
    window = np.asarray(trials[:, 100:550, :], dtype=np.float64)
    binned = window.reshape(len(window), 9, 50, window.shape[2]).mean(axis=2)
    return binned.reshape(len(window), -1)


def _circular_angle_deg(probs: np.ndarray) -> np.ndarray:
    """Compute circular mean decoded direction in degrees [0, 360) from 8-direction probabilities."""
    angles = np.deg2rad(np.arange(8, dtype=np.float64) * 45.0)
    sin_m = probs @ np.sin(angles)
    cos_m = probs @ np.cos(angles)
    return np.rad2deg(np.arctan2(sin_m, cos_m)) % 360.0


def _circular_error_deg(pred_deg: np.ndarray, target_deg: float | np.ndarray) -> np.ndarray:
    """Shortest angular error in degrees in [0, 180]."""
    return np.abs((np.asarray(pred_deg, dtype=np.float64) - target_deg + 180.0) % 360.0 - 180.0)


def _corr_matrix_r(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    """Pearson correlation between upper triangles (k=1) of two square correlation matrices."""
    idx = np.triu_indices(mat_a.shape[0], k=1)
    a = np.asarray(mat_a[idx], dtype=np.float64)
    b = np.asarray(mat_b[idx], dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) < 1e-12 or np.std(b[valid]) < 1e-12:
        return float('nan')
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def _spectrum_matched_surrogate(real_d: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Direction mean plus phase-randomized residual surrogate with matched channel power spectra."""
    mean = real_d.mean(axis=0)
    residual = real_d - mean
    chosen = rng.integers(len(real_d), size=n_samples)
    spectrum = np.fft.rfft(residual[chosen], axis=1)
    phase = rng.uniform(-np.pi, np.pi, size=spectrum.shape)
    phase[:, 0] = np.angle(spectrum[:, 0])
    if real_d.shape[1] % 2 == 0:
        phase[:, -1] = np.angle(spectrum[:, -1])
    noise = np.fft.irfft(np.abs(spectrum) * np.exp(1j * phase), n=real_d.shape[1], axis=1)
    return (mean + noise).astype(np.float32)


def main_interpolation_analysis(argv=None):
    """Evaluate cross-direction intermediate synthesis (Item 1) and variance-preserving same-direction interpolation (Item 3)."""
    from collections import defaultdict
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from geotrinity.report.evaluation import temporal_activity_statistics

    parser = argparse.ArgumentParser(
        description='Monkey interpolation-generation analysis: cross-direction synthesis and variance-preserving interpolation.'
    )
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/interpolation_analysis).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n-cross', type=int, default=15, help='Pairs per target direction for (d-1, d+1) -> d synthesis.')
    parser.add_argument('--n-sweep', type=int, default=15, help='Pairs for continuous 0->90 deg alpha sweep.')
    parser.add_argument('--n-same', type=int, default=20, help='Pairs per direction for same-direction variance preservation.')
    parser.add_argument('--local-k', type=int, default=5, help='Number of latent nearest neighbors for local VP interpolation.')
    parser.add_argument('--summarize-only', action='store_true', help='Rebuild summary.json and report.md from existing CSVs.')
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'interpolation_analysis')
    out_dir.mkdir(parents=True, exist_ok=True)

    cross_rows = []
    sweep_rows = []
    same_rows = []
    decoder_cv_rows = []
    alphas_sweep = np.linspace(0.0, 1.0, 9)

    if args.summarize_only:
        def _load_num_csv(path):
            with path.open(newline='', encoding='utf-8') as fh:
                out = []
                for row in csv.DictReader(fh):
                    parsed = {}
                    for k, v in row.items():
                        try:
                            parsed[k] = int(v) if k in ('seed', 'target_direction', 'direction', 'n_trials') else float(v)
                        except ValueError:
                            parsed[k] = v
                    out.append(parsed)
                return out

        cross_rows = _load_num_csv(out_dir / 'cross_direction_synthesis.csv')
        sweep_rows = _load_num_csv(out_dir / 'cross_direction_alpha_sweep.csv')
        same_rows = _load_num_csv(out_dir / 'same_direction_variance.csv')
        decoder_cv_rows = _load_num_csv(out_dir / 'real_decoder_cv.csv')

    for condition in ([] if args.summarize_only else CONDITIONS):
        for seed in args.seeds:
            ckpt = args.results / 'geotrinity/individual_trials' / condition / f'seed_{seed}' / 'geotrinity.pt'
            print(f'[interpolation-analysis] {condition} seed={seed} loading {ckpt}', flush=True)
            model, real, labels, _ = load_trinity_run(ckpt, condition, 'individual_trials', args.data_root, args.device)
            latent = model.encode(model.train_windows_data)
            all_ids = np.arange(len(labels), dtype=np.int64)
            bank, pool, _times, gather = model._aligned_trial_latents(all_ids, latent, minimum_trials=2)
            pool_np = as_numpy(pool).astype(np.int64)
            id_to_row = {int(tid): idx for idx, tid in enumerate(pool_np)}

            # Fit real-data-only direction decoder (standardized 50 ms binned movement-window activity).
            X_real = _extract_decoder_features(real)
            decoder = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.5, max_iter=500, random_state=seed),
            )
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            cv_acc = float(cross_val_score(decoder, X_real, labels, cv=cv, scoring='accuracy').mean())
            decoder.fit(X_real, labels)
            decoder_cv_rows.append(dict(condition=condition, seed=seed, real_cv_accuracy=cv_acc))

            # Precompute real direction statistics and row indices.
            dir_tids = {}
            dir_rows = {}
            real_stats = {}
            real_means = {}
            real_nn = {}
            for d in range(8):
                tids = np.array([int(t) for t in np.flatnonzero(labels == d) if int(t) in id_to_row], dtype=np.int64)
                dir_tids[d] = tids
                dir_rows[d] = np.array([id_to_row[int(t)] for t in tids], dtype=np.int64)
                real_d = real[tids]
                real_stats[d] = temporal_activity_statistics(real_d)
                real_means[d] = real_d.mean(axis=0)
                real_nn[d] = NearestNeighbors(n_neighbors=1).fit(real_d.reshape(len(real_d), -1))

            rng = np.random.default_rng(seed * 100 + (0 if condition == 'active' else 1))

            # -----------------------------------------------------------------
            # Part A1: Cross-direction intermediate synthesis (d-1, d+1) -> d
            # -----------------------------------------------------------------
            for d in range(8):
                d_prev = (d - 1) % 8
                d_next = (d + 1) % 8
                idx_p = rng.integers(len(dir_rows[d_prev]), size=args.n_cross)
                idx_n = rng.integers(len(dir_rows[d_next]), size=args.n_cross)
                rows_p = dir_rows[d_prev][idx_p]
                rows_n = dir_rows[d_next][idx_n]
                tids_p = dir_tids[d_prev][idx_p]
                tids_n = dir_tids[d_next][idx_n]

                z0 = bank[torch.as_tensor(rows_p, device=bank.device, dtype=torch.long)]
                z1 = bank[torch.as_tensor(rows_n, device=bank.device, dtype=torch.long)]
                z_lin = 0.5 * z0 + 0.5 * z1
                z_slerp = _slerp_latent_batch(z0, z1, 0.5)

                trials_lin = as_numpy(model._decode_trial_latents(z_lin, gather)['series']).astype(np.float32)
                trials_slerp = as_numpy(model._decode_trial_latents(z_slerp, gather)['series']).astype(np.float32)
                trials_inp = (0.5 * real[tids_p] + 0.5 * real[tids_n]).astype(np.float32)

                target_deg = 45.0 * d
                real_mean_flat = real_means[d].reshape(-1)
                real_corr = real_stats[d]['channel_correlation']

                for method_name, synth in (
                    ('latent_linear', trials_lin),
                    ('latent_slerp', trials_slerp),
                    ('input_linear', trials_inp),
                ):
                    X_gen = _extract_decoder_features(synth)
                    probs = decoder.predict_proba(X_gen)
                    preds = np.argmax(probs, axis=1)
                    pred_deg = _circular_angle_deg(probs)
                    ang_err = _circular_error_deg(pred_deg, target_deg)
                    step_diff = np.minimum((preds - d) % 8, (d - preds) % 8)
                    gen_mean_flat = synth.mean(axis=0).reshape(-1)
                    mean_r = float(np.corrcoef(gen_mean_flat, real_mean_flat)[0, 1])
                    gen_stats = temporal_activity_statistics(synth)
                    corr_r = _corr_matrix_r(gen_stats['channel_correlation'], real_corr)
                    cross_rows.append(dict(
                        condition=condition,
                        seed=seed,
                        target_direction=d,
                        method=method_name,
                        n_trials=len(synth),
                        target_hit_rate=float(np.mean(preds == d)),
                        within_45_rate=float(np.mean(step_diff <= 1)),
                        angular_mae_deg=float(np.mean(ang_err)),
                        target_prob=float(np.mean(probs[:, d])),
                        mean_activity_r=mean_r,
                        neuron_corr_r=corr_r,
                    ))

            # -----------------------------------------------------------------
            # Part A2: Continuous alpha-sweep 0 deg -> 90 deg (d=0 -> d=2)
            # -----------------------------------------------------------------
            idx_0 = rng.integers(len(dir_rows[0]), size=args.n_sweep)
            idx_2 = rng.integers(len(dir_rows[2]), size=args.n_sweep)
            rows_0 = dir_rows[0][idx_0]
            rows_2 = dir_rows[2][idx_2]
            tids_0 = dir_tids[0][idx_0]
            tids_2 = dir_tids[2][idx_2]
            z0_sw = bank[torch.as_tensor(rows_0, device=bank.device, dtype=torch.long)]
            z2_sw = bank[torch.as_tensor(rows_2, device=bank.device, dtype=torch.long)]
            real_45_flat = real_means[1].reshape(-1)

            for alpha in alphas_sweep:
                a_f = float(alpha)
                target_ang = 90.0 * a_f
                z_lin_a = (1.0 - a_f) * z0_sw + a_f * z2_sw
                z_slerp_a = _slerp_latent_batch(z0_sw, z2_sw, a_f)
                t_lin_a = as_numpy(model._decode_trial_latents(z_lin_a, gather)['series']).astype(np.float32)
                t_slerp_a = as_numpy(model._decode_trial_latents(z_slerp_a, gather)['series']).astype(np.float32)
                t_inp_a = ((1.0 - a_f) * real[tids_0] + a_f * real[tids_2]).astype(np.float32)

                for method_name, synth in (
                    ('latent_linear', t_lin_a),
                    ('latent_slerp', t_slerp_a),
                    ('input_linear', t_inp_a),
                ):
                    probs = decoder.predict_proba(_extract_decoder_features(synth))
                    pred_deg = _circular_angle_deg(probs)
                    # Circular mean angle across the n_sweep trials in [0, 360)
                    rad = np.deg2rad(pred_deg)
                    mean_deg = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
                    if mean_deg > 270.0:
                        mean_deg -= 360.0
                    ang_mae = float(np.mean(_circular_error_deg(pred_deg, target_ang)))
                    mean_r_45 = float(np.corrcoef(synth.mean(axis=0).reshape(-1), real_45_flat)[0, 1])
                    sweep_rows.append(dict(
                        condition=condition,
                        seed=seed,
                        alpha=a_f,
                        target_angle_deg=target_ang,
                        method=method_name,
                        decoded_angle_deg=mean_deg,
                        angular_mae_deg=ang_mae,
                        prob_dir0=float(np.mean(probs[:, 0])),
                        prob_dir45=float(np.mean(probs[:, 1])),
                        prob_dir90=float(np.mean(probs[:, 2])),
                        mean_activity_r_45=mean_r_45,
                    ))

            # -----------------------------------------------------------------
            # Part B: Variance-preserving same-direction interpolation (Item 3)
            # -----------------------------------------------------------------
            for d in range(8):
                rows_d = dir_rows[d]
                tids_d = dir_tids[d]
                n_d = len(rows_d)
                z_d = bank[torch.as_tensor(rows_d, device=bank.device, dtype=torch.long)]
                mu_d = z_d.mean(dim=0, keepdim=True)

                # Random distinct pairs for latent_linear and latent_vp
                i_rand = rng.integers(n_d, size=args.n_same)
                j_off = rng.integers(1, n_d, size=args.n_same)
                j_rand = (i_rand + j_off) % n_d
                alpha_np = rng.uniform(0.15, 0.85, size=args.n_same).astype(np.float32)
                alpha_t = torch.as_tensor(alpha_np, device=bank.device, dtype=bank.dtype).view(-1, 1, 1)

                zi = z_d[torch.as_tensor(i_rand, device=bank.device, dtype=torch.long)]
                zj = z_d[torch.as_tensor(j_rand, device=bank.device, dtype=torch.long)]

                # 1. Standard convex linear
                z_lin = (1.0 - alpha_t) * zi + alpha_t * zj

                # 2. Global variance-preserving around direction mean
                di = zi - mu_d
                dj = zj - mu_d
                vp_scale = torch.sqrt((1.0 - alpha_t) ** 2 + alpha_t ** 2).clamp_min(1e-6)
                z_vp = mu_d + ((1.0 - alpha_t) * di + alpha_t * dj) / vp_scale

                # 3. Local k-NN variance-preserving (exact correlation-adjusted scale)
                z_flat = z_d.reshape(n_d, -1)
                dist_mat = torch.cdist(z_flat, z_flat)
                dist_mat.fill_diagonal_(float('inf'))
                k_eff = min(args.local_k, n_d - 1)
                knn_idx = torch.topk(dist_mat, k=k_eff, largest=False, dim=1).indices.cpu().numpy()
                i_loc = rng.integers(n_d, size=args.n_same)
                j_loc = np.array([knn_idx[idx, rng.integers(k_eff)] for idx in i_loc], dtype=np.int64)
                zi_l = z_d[torch.as_tensor(i_loc, device=bank.device, dtype=torch.long)]
                zj_l = z_d[torch.as_tensor(j_loc, device=bank.device, dtype=torch.long)]
                di_l = zi_l - mu_d
                dj_l = zj_l - mu_d
                di_f = di_l.reshape(args.n_same, -1)
                dj_f = dj_l.reshape(args.n_same, -1)
                rho = (di_f * dj_f).sum(dim=1) / (
                    torch.linalg.norm(di_f, dim=1) * torch.linalg.norm(dj_f, dim=1)
                ).clamp_min(1e-8)
                rho = rho.clamp(-0.95, 0.99).view(-1, 1, 1)
                loc_scale = torch.sqrt(
                    ((1.0 - alpha_t) ** 2 + alpha_t ** 2 + 2.0 * alpha_t * (1.0 - alpha_t) * rho).clamp_min(1e-6)
                )
                z_loc_vp = mu_d + ((1.0 - alpha_t) * di_l + alpha_t * dj_l) / loc_scale

                t_lin = as_numpy(model._decode_trial_latents(z_lin, gather)['series']).astype(np.float32)
                t_vp = as_numpy(model._decode_trial_latents(z_vp, gather)['series']).astype(np.float32)
                t_loc_vp = as_numpy(model._decode_trial_latents(z_loc_vp, gather)['series']).astype(np.float32)
                t_noise = _spectrum_matched_surrogate(real[tids_d], args.n_same, rng)

                real_var = float(real_stats[d]['between_trial_variance'].mean())
                real_acf = real_stats[d]['autocorrelation'].mean(axis=1)
                real_corr = real_stats[d]['channel_correlation']
                scale_elem = np.sqrt(float(real.shape[1] * real.shape[2]))

                for method_name, synth in (
                    ('latent_linear', t_lin),
                    ('latent_vp', t_vp),
                    ('latent_local_vp', t_loc_vp),
                    ('template_noise', t_noise),
                ):
                    g_stats = temporal_activity_statistics(synth)
                    gen_var = float(g_stats['between_trial_variance'].mean())
                    var_ratio = gen_var / max(real_var, 1e-12)
                    corr_r = _corr_matrix_r(g_stats['channel_correlation'], real_corr)
                    acf_rmse = float(np.sqrt(np.mean((g_stats['autocorrelation'].mean(axis=1) - real_acf) ** 2)))
                    preds = decoder.predict(_extract_decoder_features(synth))
                    dec_acc = float(np.mean(preds == d))
                    nearest = real_nn[d].kneighbors(synth.reshape(len(synth), -1))[0][:, 0] / scale_elem
                    same_rows.append(dict(
                        condition=condition,
                        seed=seed,
                        direction=d,
                        method=method_name,
                        n_trials=len(synth),
                        variance_ratio=var_ratio,
                        between_trial_variance=gen_var,
                        real_between_trial_variance=real_var,
                        neuron_corr_r=corr_r,
                        acf_rmse=acf_rmse,
                        decoder_accuracy=dec_acc,
                        nearest_rmse=float(np.mean(nearest)),
                    ))

    if not args.summarize_only:
        write_rows(out_dir / 'cross_direction_synthesis.csv', cross_rows)
        write_rows(out_dir / 'cross_direction_alpha_sweep.csv', sweep_rows)
        write_rows(out_dir / 'same_direction_variance.csv', same_rows)
        write_rows(out_dir / 'real_decoder_cv.csv', decoder_cv_rows)

    # Aggregate summary by condition and method (mean +/- SD across seeds, averaging directions within each seed first).
    def _agg_seed_means(rows, group_keys, metrics):
        by_seed = defaultdict(list)
        for r in rows:
            by_seed[tuple(r[k] for k in (*group_keys, 'seed'))].append(r)
        by_group = defaultdict(list)
        for key, items in by_seed.items():
            gkey = key[:-1]
            seed_rec = {m: float(np.nanmean([x[m] for x in items])) for m in metrics}
            by_group[gkey].append(seed_rec)
        out = {}
        for gkey, s_recs in sorted(by_group.items()):
            label = '__'.join(str(x) for x in gkey)
            rec = {}
            for m in metrics:
                vals = np.array([r[m] for r in s_recs], dtype=np.float64)
                rec[f'{m}_mean'] = float(np.nanmean(vals))
                rec[f'{m}_sd'] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[label] = rec
        return out

    cross_metrics = ['target_hit_rate', 'within_45_rate', 'angular_mae_deg', 'target_prob', 'mean_activity_r', 'neuron_corr_r']
    same_metrics = ['variance_ratio', 'neuron_corr_r', 'acf_rmse', 'decoder_accuracy', 'nearest_rmse']
    cross_summary = _agg_seed_means(cross_rows, ('condition', 'method'), cross_metrics)
    same_summary = _agg_seed_means(same_rows, ('condition', 'method'), same_metrics)
    decoder_summary = {
        cond: {
            'real_cv_accuracy_mean': float(np.mean([r['real_cv_accuracy'] for r in decoder_cv_rows if r['condition'] == cond])),
            'real_cv_accuracy_sd': float(np.std([r['real_cv_accuracy'] for r in decoder_cv_rows if r['condition'] == cond], ddof=1)) if len(args.seeds) > 1 else 0.0,
        }
        for cond in CONDITIONS
    }

    summary = dict(
        seeds=args.seeds,
        n_cross=args.n_cross,
        n_sweep=args.n_sweep,
        n_same=args.n_same,
        local_k=args.local_k,
        real_decoder_cv=decoder_summary,
        cross_direction_synthesis=cross_summary,
        same_direction_variance=same_summary,
    )
    write_json(out_dir / 'summary.json', summary)

    # Bilingual (English + Chinese) report.md
    md = [
        '# Monkey Interpolation Generation Analysis / 猕猴插值生成分析',
        '',
        '## English',
        '',
        f'- **Scope**: `individual_trials` (`active`, `passive`), seeds `{args.seeds}`, zero retraining.',
        f'- **Real-data-only decoder (5-fold CV accuracy)**: Active = `{decoder_summary["active"]["real_cv_accuracy_mean"]:.3f} ± {decoder_summary["active"]["real_cv_accuracy_sd"]:.3f}`, Passive = `{decoder_summary["passive"]["real_cv_accuracy_mean"]:.3f} ± {decoder_summary["passive"]["real_cv_accuracy_sd"]:.3f}`.',
        '',
        '### 1. Cross-Direction Intermediate Synthesis `(d-1, d+1) -> d`',
        '',
        '| Condition | Method | Exact Target Hit | Within 45° | Angular MAE (°) | Target Prob | Mean Activity r | 65×65 Corr r |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for cond in CONDITIONS:
        for method in ('latent_linear', 'latent_slerp', 'input_linear'):
            s = cross_summary[f'{cond}__{method}']
            md.append(
                f'| {cond} | `{method}` | {s["target_hit_rate_mean"]:.3f} ± {s["target_hit_rate_sd"]:.3f} | '
                f'{s["within_45_rate_mean"]:.3f} ± {s["within_45_rate_sd"]:.3f} | '
                f'{s["angular_mae_deg_mean"]:.1f} ± {s["angular_mae_deg_sd"]:.1f} | '
                f'{s["target_prob_mean"]:.3f} ± {s["target_prob_sd"]:.3f} | '
                f'{s["mean_activity_r_mean"]:.3f} ± {s["mean_activity_r_sd"]:.3f} | '
                f'{s["neuron_corr_r_mean"]:.3f} ± {s["neuron_corr_r_sd"]:.3f} |'
            )

    md.extend([
        '',
        '### 2. Variance-Preserving Same-Direction Interpolation',
        '',
        '| Condition | Method | Var Ratio (gen/real) | 65×65 Corr r | ACF RMSE | Decoder Acc | Nearest RMSE |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for cond in CONDITIONS:
        for method in ('latent_linear', 'latent_vp', 'latent_local_vp', 'template_noise'):
            s = same_summary[f'{cond}__{method}']
            md.append(
                f'| {cond} | `{method}` | {s["variance_ratio_mean"]:.3f} ± {s["variance_ratio_sd"]:.3f} | '
                f'{s["neuron_corr_r_mean"]:.3f} ± {s["neuron_corr_r_sd"]:.3f} | '
                f'{s["acf_rmse_mean"]:.4f} ± {s["acf_rmse_sd"]:.4f} | '
                f'{s["decoder_accuracy_mean"]:.3f} ± {s["decoder_accuracy_sd"]:.3f} | '
                f'{s["nearest_rmse_mean"]:.4f} ± {s["nearest_rmse_sd"]:.4f} |'
            )

    md.extend([
        '',
        '## 中文',
        '',
        f'- **评估范围**：`individual_trials`（`active` 与 `passive`），随机种子 `{args.seeds}`，零重训。',
        f'- **仅真实数据训练的神经解码器（5 折交叉验证准确率）**：Active = `{decoder_summary["active"]["real_cv_accuracy_mean"]:.3f} ± {decoder_summary["active"]["real_cv_accuracy_sd"]:.3f}`，Passive = `{decoder_summary["passive"]["real_cv_accuracy_mean"]:.3f} ± {decoder_summary["passive"]["real_cv_accuracy_sd"]:.3f}`。',
        '- **实验 1（跨方向中间合成 `(d-1, d+1) -> d` 与 `0° -> 90°` 连续 α 扫描）**：比较潜空间线性插值（`latent_linear`）、潜空间球面线性插值（`latent_slerp`）与原始输入空间线性混合（`input_linear`）在目标方向命中率、45° 内命中率、圆周角度平均绝对误差（Angular MAE）、方向均值活动相关性及 65×65 神经元两两相关矩阵保真度上的差异（详见上表 1 及 `cross_direction_alpha_sweep.csv`）。',
        '- **实验 3（同方向保方差插值）**：比较常规凸线性插值（`latent_linear`）、方向均值中心化保方差插值（`latent_vp`）、局部 k-NN 相关性校正保方差插值（`latent_local_vp`，`k='
        + f'{args.local_k}`）以及频谱匹配相位随机化替代基线（`template_noise`）在试次间方差比（`Var_gen / Var_real`，理想值 `1.0`）、65×65 神经元协同相关保真度、时间自相关 ACF RMSE 与闭环解码准确率上的权衡（详见上表 2）。',
        '',
    ])
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Interpolation analysis saved to {out_dir}', flush=True)


def main_interpolation_visuals(argv=None):
    """Export low-dimensional (2D latent_lmds) trajectories and neural signals for interpolation visualization."""
    import torch
    from geotrinity.utils.layout import apply_layout_orientation

    parser = argparse.ArgumentParser(
        description='Export 2D latent_lmds and neural-signal visual bundle for interpolation figures.'
    )
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output .npz path.')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n-same', type=int, default=20)
    parser.add_argument('--n-cross', type=int, default=15)
    parser.add_argument('--local-k', type=int, default=5)
    args = parser.parse_args(argv)

    out_dir = calc_root(args.results) / 'interpolation_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output or (out_dir / f'visual_bundle_seed{args.seed}.npz')

    bundle = dict(seed=np.asarray(args.seed, dtype=np.int64))
    cross_alphas = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)

    for condition in CONDITIONS:
        ckpt = args.results / 'geotrinity/individual_trials' / condition / f'seed_{args.seed}' / 'geotrinity.pt'
        print(f'[interpolation-visuals] {condition} seed={args.seed} loading {ckpt}', flush=True)
        model, real, labels, _ = load_trinity_run(ckpt, condition, 'individual_trials', args.data_root, args.device)
        latent = model.encode(model.train_windows_data)
        all_ids = np.arange(len(labels), dtype=np.int64)
        bank, pool, _times, gather = model._aligned_trial_latents(all_ids, latent, minimum_trials=2)
        pool_np = as_numpy(pool).astype(np.int64)
        id_to_row = {int(tid): idx for idx, tid in enumerate(pool_np)}
        trial_dirs = labels[pool_np]

        proj_model = model._parametric_latent_models.get('lmds')
        alignment = model._latent_layout_alignments.get('lmds')
        if proj_model is None:
            raise RuntimeError(f'Missing parametric LMDS projection network in {ckpt}.')

        def _project_xy(z_tensor: torch.Tensor) -> np.ndarray:
            shape = z_tensor.shape[:-1]
            flat = z_tensor.reshape(-1, z_tensor.shape[-1])
            xy = proj_model.transform(flat, 2048, output_device=model.device)
            if alignment is not None:
                xy = apply_layout_orientation(xy, *alignment)
            return as_numpy(xy).reshape(*shape, 2).astype(np.float32)

        real_xy = _project_xy(bank)
        dir_mean_xy = np.stack([real_xy[trial_dirs == d].mean(axis=0) for d in range(8)], axis=0)
        bundle[f'{condition}_real_xy'] = real_xy
        bundle[f'{condition}_real_dir'] = trial_dirs.astype(np.int64)
        bundle[f'{condition}_dir_mean_xy'] = dir_mean_xy.astype(np.float32)

        dir_tids = {d: np.array([int(t) for t in np.flatnonzero(labels == d) if int(t) in id_to_row], dtype=np.int64) for d in range(8)}
        dir_rows = {d: np.array([id_to_row[int(t)] for t in dir_tids[d]], dtype=np.int64) for d in range(8)}

        # Representative 0 deg and 90 deg trials (closest to their respective latent direction means)
        def _rep_row(d):
            rows_d = dir_rows[d]
            zd = bank[torch.as_tensor(rows_d, device=bank.device, dtype=torch.long)]
            mu = zd.mean(dim=0, keepdim=True)
            dists = torch.linalg.norm((zd - mu).reshape(len(rows_d), -1), dim=1)
            return int(rows_d[int(torch.argmin(dists).item())])

        r0, r2 = _rep_row(0), _rep_row(2)
        z_rep0 = bank[r0 : r0 + 1]
        z_rep2 = bank[r2 : r2 + 1]
        z_cross_lin = torch.cat([(1.0 - float(a)) * z_rep0 + float(a) * z_rep2 for a in cross_alphas], dim=0)
        z_cross_slerp = torch.cat([_slerp_latent_batch(z_rep0, z_rep2, float(a)) for a in cross_alphas], dim=0)
        bundle[f'{condition}_cross_alphas'] = cross_alphas.astype(np.float32)
        bundle[f'{condition}_cross_linear_xy'] = _project_xy(z_cross_lin)
        bundle[f'{condition}_cross_slerp_xy'] = _project_xy(z_cross_slerp)

        # Cross-direction (0 deg + 90 deg -> 45 deg) signal averages across n_cross pairs
        rng = np.random.default_rng(args.seed * 100 + (0 if condition == 'active' else 1))
        idx_0 = rng.integers(len(dir_rows[0]), size=args.n_cross)
        idx_2 = rng.integers(len(dir_rows[2]), size=args.n_cross)
        z0_c = bank[torch.as_tensor(dir_rows[0][idx_0], device=bank.device, dtype=torch.long)]
        z2_c = bank[torch.as_tensor(dir_rows[2][idx_2], device=bank.device, dtype=torch.long)]
        t_cross_lin = as_numpy(model._decode_trial_latents(0.5 * z0_c + 0.5 * z2_c, gather)['series']).astype(np.float32)
        t_cross_slerp = as_numpy(model._decode_trial_latents(_slerp_latent_batch(z0_c, z2_c, 0.5), gather)['series']).astype(np.float32)
        real_d0 = real[dir_tids[0]]
        real_d45 = real[dir_tids[1]]
        real_d90 = real[dir_tids[2]]
        # Select neuron with strongest 45 deg specificity (variance of d45 mean)
        best_ch_45 = int(np.argmax(real_d45.mean(axis=0).var(axis=0)))
        bundle[f'{condition}_best_ch_45'] = np.asarray(best_ch_45, dtype=np.int64)
        bundle[f'{condition}_cross_sig_d0'] = real_d0[:, :, best_ch_45].mean(axis=0).astype(np.float32)
        bundle[f'{condition}_cross_sig_d45'] = real_d45[:, :, best_ch_45].mean(axis=0).astype(np.float32)
        bundle[f'{condition}_cross_sig_d90'] = real_d90[:, :, best_ch_45].mean(axis=0).astype(np.float32)
        bundle[f'{condition}_cross_sig_lin'] = t_cross_lin[:, :, best_ch_45].mean(axis=0).astype(np.float32)
        bundle[f'{condition}_cross_sig_slerp'] = t_cross_slerp[:, :, best_ch_45].mean(axis=0).astype(np.float32)

        # Same-direction d=0: real vs. latent_linear vs. latent_vp (new default) vs. latent_local_vp vs. template_noise
        rows_d0 = dir_rows[0]
        n_d0 = len(rows_d0)
        z_d0 = bank[torch.as_tensor(rows_d0, device=bank.device, dtype=torch.long)]
        mu_d0 = z_d0.mean(dim=0, keepdim=True)

        lin_out = model.interpolate_latent(z_d0, n_samples=args.n_same, weight_range=(0.15, 0.85), seed=args.seed, mode='linear')
        vp_out = model.interpolate_latent(z_d0, n_samples=args.n_same, weight_range=(0.15, 0.85), seed=args.seed, mode='vp')
        z_same_lin = lin_out['latent']
        z_same_vp = vp_out['latent']

        # Local k-NN VP
        z_flat = z_d0.reshape(n_d0, -1)
        dist_mat = torch.cdist(z_flat, z_flat)
        dist_mat.fill_diagonal_(float('inf'))
        k_eff = min(args.local_k, n_d0 - 1)
        knn_idx = torch.topk(dist_mat, k=k_eff, largest=False, dim=1).indices.cpu().numpy()
        i_loc = rng.integers(n_d0, size=args.n_same)
        j_loc = np.array([knn_idx[idx, rng.integers(k_eff)] for idx in i_loc], dtype=np.int64)
        alpha_t = torch.as_tensor(rng.uniform(0.15, 0.85, size=args.n_same), device=bank.device, dtype=bank.dtype).view(-1, 1, 1)
        di_l = z_d0[torch.as_tensor(i_loc, device=bank.device, dtype=torch.long)] - mu_d0
        dj_l = z_d0[torch.as_tensor(j_loc, device=bank.device, dtype=torch.long)] - mu_d0
        di_f, dj_f = di_l.reshape(args.n_same, -1), dj_l.reshape(args.n_same, -1)
        rho = ((di_f * dj_f).sum(dim=1) / (torch.linalg.norm(di_f, dim=1) * torch.linalg.norm(dj_f, dim=1)).clamp_min(1e-8)).clamp(-0.95, 0.99).view(-1, 1, 1)
        loc_scale = torch.sqrt(((1.0 - alpha_t) ** 2 + alpha_t ** 2 + 2.0 * alpha_t * (1.0 - alpha_t) * rho).clamp_min(1e-6))
        z_same_loc_vp = mu_d0 + ((1.0 - alpha_t) * di_l + alpha_t * dj_l) / loc_scale

        bundle[f'{condition}_same_real_xy'] = real_xy[rows_d0]
        bundle[f'{condition}_same_linear_xy'] = _project_xy(z_same_lin)
        bundle[f'{condition}_same_vp_xy'] = _project_xy(z_same_vp)
        bundle[f'{condition}_same_local_vp_xy'] = _project_xy(z_same_loc_vp)

        t_same_lin = as_numpy(model._decode_trial_latents(z_same_lin, gather)['series']).astype(np.float32)
        t_same_vp = as_numpy(model._decode_trial_latents(z_same_vp, gather)['series']).astype(np.float32)
        t_same_noise = _spectrum_matched_surrogate(real_d0, args.n_same, rng)

        best_ch = int(np.argmax(real_d0.mean(axis=0).var(axis=0)))
        bundle[f'{condition}_best_ch'] = np.asarray(best_ch, dtype=np.int64)
        for tag, arr in (
            ('real', real_d0),
            ('lin', t_same_lin),
            ('vp', t_same_vp),
            ('noise', t_same_noise),
        ):
            bundle[f'{condition}_sig_{tag}_mean'] = arr[:, :, best_ch].mean(axis=0).astype(np.float32)
            bundle[f'{condition}_sig_{tag}_std'] = arr[:, :, best_ch].std(axis=0).astype(np.float32)

        # 65-channel population heatmaps sorted by real d=0 mean peak latency
        real_mean_d0 = real_d0.mean(axis=0)  # (600, 65)
        hm_order = np.argsort(np.argmax(real_mean_d0[100:, :], axis=0))
        rep_real_idx = int(np.argmin(np.mean((real_d0 - real_mean_d0[None]) ** 2, axis=(1, 2))))
        rep_vp_idx = int(np.argmin(np.mean((t_same_vp - real_mean_d0[None]) ** 2, axis=(1, 2))))
        rep_noise_idx = int(np.argmin(np.mean((t_same_noise - real_mean_d0[None]) ** 2, axis=(1, 2))))
        bundle[f'{condition}_hm_order'] = hm_order.astype(np.int64)
        bundle[f'{condition}_hm_real_trial'] = real_d0[rep_real_idx][:, hm_order].T.astype(np.float32)
        bundle[f'{condition}_hm_vp_trial'] = t_same_vp[rep_vp_idx][:, hm_order].T.astype(np.float32)
        bundle[f'{condition}_hm_noise_trial'] = t_same_noise[rep_noise_idx][:, hm_order].T.astype(np.float32)

    np.savez_compressed(out_path, **bundle)
    print(f'Interpolation visual bundle saved to {out_path}', flush=True)


def main_generation_benchmark(argv=None):
    """Benchmark GeoTrinity (latent_vp) against classical time-series generation baselines on Monkey individual_trials."""
    from collections import defaultdict
    import time
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import NearestNeighbors
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from geotrinity.report.evaluation import temporal_activity_statistics
    from monkey_analysis.generation_baselines import (
        generate_pca_gaussian,
        train_and_generate_ddpm_1d,
        train_and_generate_seq_vae,
    )

    parser = argparse.ArgumentParser(
        description='Benchmark GeoTrinity latent_vp against PCA-Gaussian, Seq-VAE, 1D-DDPM, and Template+noise.'
    )
    parser.add_argument('--results', type=Path, default=RESULTS_ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/monkey')
    parser.add_argument('--output', type=Path, help='Override output dir (default: <results>/figures/calc/generation_benchmark).')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n-per-dir', type=int, default=20)
    parser.add_argument('--vae-epochs', type=int, default=300)
    parser.add_argument('--ddpm-epochs', type=int, default=600)
    args = parser.parse_args(argv)

    out_dir = args.output or (calc_root(args.results) / 'generation_benchmark')
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    timing_rows = []
    visual_bundle = {}

    for condition in CONDITIONS:
        for seed in args.seeds:
            ckpt = args.results / 'geotrinity/individual_trials' / condition / f'seed_{seed}' / 'geotrinity.pt'
            print(f'[generation-benchmark] {condition} seed={seed} loading {ckpt}', flush=True)
            model, real, labels, _ = load_trinity_run(ckpt, condition, 'individual_trials', args.data_root, args.device)
            latent = model.encode(model.train_windows_data)

            # Real-data-only direction decoder
            X_real = _extract_decoder_features(real)
            decoder = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, random_state=seed),
            )
            decoder.fit(X_real, labels)

            real_stats = {}
            real_nn = {}
            for d in range(8):
                real_d = real[labels == d]
                real_stats[d] = temporal_activity_statistics(real_d)
                real_nn[d] = NearestNeighbors(n_neighbors=1).fit(real_d.reshape(len(real_d), -1))

            # 1. GeoTrinity (default latent_vp) & 2. GeoTrinity (linear ablation)
            generated_by_method = {}
            for m_key, m_mode in (('geotrinity_vp', 'vp'), ('geotrinity_linear', 'linear')):
                t0 = time.perf_counter()
                parts, y_parts = [], []
                for d in range(8):
                    pool = np.flatnonzero(labels == d)
                    out = model.interpolate_trials(
                        trial_ids=pool,
                        n_samples=args.n_per_dir,
                        weight_range=(0.15, 0.85),
                        seed=seed + d,
                        mode=m_mode,
                        latent=latent,
                    )
                    parts.append(as_numpy(out['series']).astype(np.float32))
                    y_parts.extend([d] * args.n_per_dir)
                gen_sec = time.perf_counter() - t0
                generated_by_method[m_key] = (np.concatenate(parts, axis=0), np.asarray(y_parts, dtype=np.int64))
                timing_rows.append(dict(condition=condition, seed=seed, method=m_key, train_seconds=0.0, gen_seconds=gen_sec))

            # 3. PCA-Gaussian
            pca_x, pca_y, pca_sec = generate_pca_gaussian(real, labels, args.n_per_dir, seed=seed)
            generated_by_method['pca_gaussian'] = (pca_x, pca_y)
            timing_rows.append(dict(condition=condition, seed=seed, method='pca_gaussian', train_seconds=0.0, gen_seconds=pca_sec))

            # 4. Conditional Seq-VAE
            vae_x, vae_y, vae_tr, vae_gen = train_and_generate_seq_vae(
                real, labels, args.n_per_dir, seed=seed, device=args.device, epochs=args.vae_epochs,
            )
            generated_by_method['seq_vae'] = (vae_x, vae_y)
            timing_rows.append(dict(condition=condition, seed=seed, method='seq_vae', train_seconds=vae_tr, gen_seconds=vae_gen))

            # 5. Conditional 1D-DDPM
            ddpm_x, ddpm_y, ddpm_tr, ddpm_gen = train_and_generate_ddpm_1d(
                real, labels, args.n_per_dir, seed=seed, device=args.device, epochs=args.ddpm_epochs,
            )
            generated_by_method['ddpm_1d'] = (ddpm_x, ddpm_y)
            timing_rows.append(dict(condition=condition, seed=seed, method='ddpm_1d', train_seconds=ddpm_tr, gen_seconds=ddpm_gen))

            # 6. Template + phase-noise surrogate
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed * 100 + (0 if condition == 'active' else 1))
            n_parts, ny_parts = [], []
            for d in range(8):
                n_parts.append(_spectrum_matched_surrogate(real[labels == d], args.n_per_dir, rng))
                ny_parts.extend([d] * args.n_per_dir)
            noise_sec = time.perf_counter() - t0
            generated_by_method['template_noise'] = (np.concatenate(n_parts, axis=0), np.asarray(ny_parts, dtype=np.int64))
            timing_rows.append(dict(condition=condition, seed=seed, method='template_noise', train_seconds=0.0, gen_seconds=noise_sec))

            scale_elem = np.sqrt(float(real.shape[1] * real.shape[2]))
            for m_key, (synth_all, synth_y) in generated_by_method.items():
                for d in range(8):
                    synth = synth_all[synth_y == d]
                    g_stats = temporal_activity_statistics(synth)
                    real_var = float(real_stats[d]['between_trial_variance'].mean())
                    gen_var = float(g_stats['between_trial_variance'].mean())
                    var_ratio = gen_var / max(real_var, 1e-12)
                    corr_r = _corr_matrix_r(g_stats['channel_correlation'], real_stats[d]['channel_correlation'])
                    acf_rmse = float(np.sqrt(np.mean((g_stats['autocorrelation'].mean(axis=1) - real_stats[d]['autocorrelation'].mean(axis=1)) ** 2)))
                    preds = decoder.predict(_extract_decoder_features(synth))
                    dec_acc = float(np.mean(preds == d))
                    nearest = real_nn[d].kneighbors(synth.reshape(len(synth), -1))[0][:, 0] / scale_elem
                    metric_rows.append(dict(
                        condition=condition,
                        seed=seed,
                        direction=d,
                        method=m_key,
                        n_trials=len(synth),
                        variance_ratio=var_ratio,
                        neuron_corr_r=corr_r,
                        acf_rmse=acf_rmse,
                        decoder_accuracy=dec_acc,
                        nearest_rmse=float(np.mean(nearest)),
                    ))

            if seed == 123:
                real_d0 = real[labels == 0]
                best_ch = int(np.argmax(real_d0.mean(axis=0).var(axis=0)))
                real_mean_d0 = real_d0.mean(axis=0)
                hm_order = np.argsort(np.argmax(real_mean_d0[100:, :], axis=0))
                visual_bundle[f'{condition}_best_ch'] = np.asarray(best_ch, dtype=np.int64)
                visual_bundle[f'{condition}_real_mean'] = real_d0[:, :, best_ch].mean(axis=0).astype(np.float32)
                visual_bundle[f'{condition}_real_std'] = real_d0[:, :, best_ch].std(axis=0).astype(np.float32)
                rep_r = int(np.argmin(np.mean((real_d0 - real_mean_d0[None]) ** 2, axis=(1, 2))))
                visual_bundle[f'{condition}_hm_real'] = real_d0[rep_r][:, hm_order].T.astype(np.float32)
                for m_key, (synth_all, synth_y) in generated_by_method.items():
                    s_d0 = synth_all[synth_y == 0]
                    visual_bundle[f'{condition}_{m_key}_mean'] = s_d0[:, :, best_ch].mean(axis=0).astype(np.float32)
                    visual_bundle[f'{condition}_{m_key}_std'] = s_d0[:, :, best_ch].std(axis=0).astype(np.float32)
                    rep_m = int(np.argmin(np.mean((s_d0 - real_mean_d0[None]) ** 2, axis=(1, 2))))
                    visual_bundle[f'{condition}_hm_{m_key}'] = s_d0[rep_m][:, hm_order].T.astype(np.float32)

    write_rows(out_dir / 'generation_benchmark.csv', metric_rows)
    write_rows(out_dir / 'timing.csv', timing_rows)
    if visual_bundle:
        np.savez_compressed(out_dir / 'visual_seed123.npz', **visual_bundle)

    metrics = ['variance_ratio', 'neuron_corr_r', 'acf_rmse', 'decoder_accuracy', 'nearest_rmse']
    methods_order = ('geotrinity_vp', 'geotrinity_linear', 'pca_gaussian', 'seq_vae', 'ddpm_1d', 'template_noise')
    by_seed = defaultdict(list)
    for r in metric_rows:
        by_seed[(r['condition'], r['method'], r['seed'])].append(r)
    summary = {}
    for cond in CONDITIONS:
        for m in methods_order:
            s_recs = [
                {k: float(np.nanmean([x[k] for x in by_seed[(cond, m, s)]])) for k in metrics}
                for s in args.seeds if (cond, m, s) in by_seed
            ]
            t_recs = [r for r in timing_rows if r['condition'] == cond and r['method'] == m]
            rec = {}
            for k in metrics:
                vals = np.array([r[k] for r in s_recs], dtype=np.float64)
                rec[f'{k}_mean'] = float(np.nanmean(vals))
                rec[f'{k}_sd'] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            rec['train_seconds_mean'] = float(np.mean([r['train_seconds'] for r in t_recs]))
            rec['gen_seconds_mean'] = float(np.mean([r['gen_seconds'] for r in t_recs]))
            summary[f'{cond}__{m}'] = rec

    write_json(out_dir / 'summary.json', dict(seeds=args.seeds, n_per_dir=args.n_per_dir, summary=summary))

    md = [
        '# Monkey Neural Time-Series Generation Benchmark / 猕猴神经时序生成基线对比',
        '',
        '## English',
        '',
        f'- **Scope**: `individual_trials` (`active`, `passive`), seeds `{args.seeds}`, `{args.n_per_dir}` generated trials per direction × 8 directions.',
        '- **Baselines**: GeoTrinity (`latent_vp` default & `latent_linear` ablation, zero extra training), `PCA-Gaussian` (functional PCA linear latent Gaussian), `Seq-VAE` (direction-conditioned 1D-CNN β-VAE), `1D-DDPM` (direction-conditioned 1D-UNet denoising diffusion), `Template + noise` (spectrum-matched phase-randomized surrogate).',
        '',
        '| Condition | Method | Var Ratio (→1.0) | 65×65 Corr r | ACF RMSE | Decoder Acc | Nearest RMSE | Extra Train (s) | Gen (s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cond in CONDITIONS:
        for m in methods_order:
            s = summary[f'{cond}__{m}']
            md.append(
                f'| {cond} | `{m}` | {s["variance_ratio_mean"]:.3f} ± {s["variance_ratio_sd"]:.3f} | '
                f'{s["neuron_corr_r_mean"]:.3f} ± {s["neuron_corr_r_sd"]:.3f} | '
                f'{s["acf_rmse_mean"]:.4f} ± {s["acf_rmse_sd"]:.4f} | '
                f'{s["decoder_accuracy_mean"]:.3f} ± {s["decoder_accuracy_sd"]:.3f} | '
                f'{s["nearest_rmse_mean"]:.4f} ± {s["nearest_rmse_sd"]:.4f} | '
                f'{s["train_seconds_mean"]:.1f} | {s["gen_seconds_mean"]:.2f} |'
            )
    md.extend([
        '',
        '## 中文',
        '',
        f'- **评估范围**：Monkey `individual_trials`（`active` 与 `passive`），随机种子 `{args.seeds}`，每方向生成 `{args.n_per_dir}` 条试次（共 8 方向）。',
        '- **对比方法**：GeoTrinity（`geotrinity_vp` 默认保方差与 `geotrinity_linear` 消融，零额外生成训练）、`pca_gaussian`（经典线性主成分高斯采样）、`seq_vae`（方向条件 1D-CNN 变分自编码器）、`ddpm_1d`（方向条件 1D-UNet 去噪扩散概率模型）、`template_noise`（频谱匹配相位随机化替代基线）。',
        '- **统一指标**：试次间方差比（越接近 `1.0` 越好）、65×65 神经元两两相关矩阵保真度 $r$、时间自相关 ACF RMSE、仅真实数据训练的闭环方向解码准确率、最近真实试次 RMSE 及额外训练/推理耗时（详见上表）。',
        '',
    ])
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Generation benchmark saved to {out_dir}', flush=True)


# =============================================================================
# Unified CLI Dispatcher
# =============================================================================

TASKS: dict[str, tuple[object, str]] = {
    # Primary data-form entrypoints
    "individual": (main_individual_metrics, "Individual-trial 2D structure, controls, and cross-seed consistency"),
    "averaged": (main_averaged_metrics, "Averaged-trial radial progression and temporal continuity"),
    "pooled": (main_pooled_metrics, "Pooled Active+Passive spread and activity-geometry association"),
    "trial-embedding": (main_trial_embedding_metrics, "Whole-trial (trial_as_sample) direction separation metrics"),
    "eval": (main_eval_train_test, "Held-out 80/20 Train OOF vs. Test decoding"),
    # Preparation, export, reconstruction, and generation tasks
    "comparison": (main_comparison, "Export GeoTrinity embeddings (--action export) or evaluate comparison metrics"),
    "prepare": (main_prepare, "Prepare cached overview, representation, and generation bundles for plotting"),
    "activity": (main_activity, "Compare raw input neural signal amplitudes across Active/Passive"),
    "reconstruction": (main_reconstruction, "Evaluate GeoTrinity training reconstruction and baseline AE (S8)"),
    "generation": (main_generation, "Evaluate GeoTrinity latent interpolation generation (S8)"),
    "all": (main_all_calculations, "Prepare all available main/supplementary calculation outputs"),
    # Detailed / secondary calculation tasks
    "individual-metrics": (main_individual_metrics, "Alias for `individual`"),
    "averaged-metrics": (main_averaged_metrics, "Alias for `averaged`"),
    "pooled-metrics": (main_pooled_metrics, "Alias for `pooled`"),
    "trial-embedding-metrics": (main_trial_embedding_metrics, "Alias for `trial-embedding`"),
    "native-structure": (main_native_structure, "Full-data native hidden-space structure"),
    "latent-eval": (main_latent_eval, "Held-out eval comparison in native or 2D space"),
    "eval-decoding": (main_eval_train_test, "Alias for `eval`"),
    "eval-2d-decoding": (main_heldout_decoding, "2D held-out position and direction decoding"),
    "full-decoding": (main_full_decoding, "Full-data 2D position and direction readout"),
    "full-direction-means": (main_direction_means, "Full-data direction-averaged decoded trajectories"),
    "native-eval-panels": (main_native_eval_panels, "Main-figure i-k and S7a held-out native Eval tables"),
    "supplementary-metrics": (main_supplementary_metrics, "Hidden vs. 2D position error and velocity decoding (S9)"),
    "eval-structure": (main_eval_structure, "Eval direction separation and trajectory continuity"),
    "eval-geometry": (main_eval_geometry, "Eval geometry comparisons"),
    "eval-direction-time": (main_eval_direction_time, "Eval direction x time position consistency"),
    "eval-visual-features": (main_eval_visual_features, "Eval visual-feature metrics"),
    "dynamics-metrics": (main_dynamics, "Full-data distribution distance and movement dynamics"),
    "eval-consistency": (main_eval_consistency, "Train-test coordinate consistency without alignment"),
    "eval-pointcloud": (main_eval_pointcloud, "Eval 2D direction point-cloud overlap and purity"),
    "individual-pointcloud": (main_individual_pointcloud, "Full individual-trial 2D direction point-cloud metrics"),
    "active-passive-dynamics": (main_active_passive_dynamics, "Active vs. Passive time-resolved decoding and latent dynamics/tangling"),
    "active-passive-pooled": (main_active_passive_pooled, "Active vs. Passive shared-manifold geometry and 2x2 cross-condition transfer"),
    "active-passive-subspace": (main_active_passive_subspace, "Active vs. Passive subspace principal angles, dimensionality, variance decomposition, and residual coupling"),
    "method-benchmark": (main_method_benchmark, "Cross-algorithm benchmark: time-resolved decoding, tangling, fidelity/gap, paired trial stats, and runtime"),
    "interpolation-analysis": (main_interpolation_analysis, "Cross-direction intermediate synthesis and variance-preserving same-direction interpolation"),
    "interpolation-visuals": (main_interpolation_visuals, "Export 2D latent_lmds and neural-signal bundle for interpolation visualization"),
    "generation-benchmark": (main_generation_benchmark, "Benchmark GeoTrinity latent_vp against PCA-Gaussian, Seq-VAE, 1D-DDPM, and Template+noise"),
}


def _usage() -> str:
    lines = [
        "usage: python monkey_analysis/run_plot_calc.py <task> [args...]",
        "",
        "All tasks default to `--methods geotrinity` and write to `results/monkey/figures/calc/`.",
        "Pass `--methods all` to include baseline methods for comparison figures.",
        "",
        "Primary tasks (by Monkey data form):",
    ]
    for name in ("individual", "averaged", "pooled", "trial-embedding", "eval"):
        lines.append(f"  {name:<24} {TASKS[name][1]}")
    lines.append("")
    lines.append("Additional tasks:")
    for name, (_, desc) in TASKS.items():
        if name not in ("individual", "averaged", "pooled", "trial-embedding", "eval"):
            lines.append(f"  {name:<24} {desc}")
    lines.append("")
    lines.append("Run `python monkey_analysis/run_plot_calc.py <task> --help` for task options.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return
    task, rest = args[0], args[1:]
    if task not in TASKS:
        print(f"Unknown task: {task}\n\n{_usage()}", file=sys.stderr)
        raise SystemExit(2)
    func, _ = TASKS[task]
    func(rest)


if __name__ == "__main__":
    main()
