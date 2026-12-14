"""Shared framework-independent CLI and exports for separately run rat baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

BASELINES_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASELINES_ROOT.parent
RATS = ("achilles", "buddy", "cicero", "gatsby")
SEEDS = (123, 456, 789)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_data(path):
    import joblib
    import numpy as np

    archive = joblib.load(path)
    if not isinstance(archive, dict) or not {"spikes", "position"} <= archive.keys():
        raise ValueError("Rat data requires spikes and position")
    x, y = np.asarray(archive["spikes"]), np.asarray(archive["position"])
    if x.ndim != 2 or x.shape[1] < 1 or y.ndim != 2 or y.shape[1] < 3 or len(x) != len(y):
        raise ValueError("Expected aligned activity and position/rightward/leftward arrays")
    if any((not np.issubdtype(a.dtype, np.number) and not np.issubdtype(a.dtype, np.bool_))
           or np.iscomplexobj(a) for a in (x, y)):
        raise ValueError("Activity and labels must contain real numeric values")
    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any():
        raise ValueError("Activity must be finite, nonnegative and nonempty; labels must be finite")
    if not np.isin(y[:, 1:3], [0, 1]).all() or not (y[:, 1:3].sum(1) == 1).all():
        raise ValueError("Direction columns must be mutually exclusive binary labels")
    digest = hashlib.sha256()
    for key, array in (("spikes", x), ("position", y)):
        a = np.ascontiguousarray(array)
        digest.update(str((key, a.shape, str(a.dtype))).encode())
        digest.update(memoryview(a).cast("B"))
    return np.ascontiguousarray(x), np.ascontiguousarray(y), digest.hexdigest()


def export_embedding(path, coordinates, indices, labels, *, starts=None, ends=None, dimensions=2):
    import numpy as np

    z = np.asarray(coordinates)
    rows = np.asarray(indices, dtype=np.int64)
    starts = rows if starts is None else np.asarray(starts, dtype=np.int64)
    ends = rows if ends is None else np.asarray(ends, dtype=np.int64)
    if z.shape != (len(rows), dimensions) or not np.isfinite(z).all() or not len(rows):
        raise ValueError("Expected nonempty finite embeddings of the requested dimension aligned with source indices")
    if len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= len(labels):
        raise ValueError("Source indices must be unique and inside the original recording")
    if (starts.shape != rows.shape or ends.shape != rows.shape or (starts > rows).any()
            or (ends < rows).any() or starts.min() < 0 or ends.max() >= len(labels)):
        raise ValueError("Invalid source context intervals")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial_index", "time_index", "window_start", "window_end",
                         *[f"embedding_{i + 1}" for i in range(dimensions)], "position", "direction"])
        writer.writerows(zip(np.zeros(len(rows), dtype=np.int64), rows, starts, ends, *z.T,
                             labels[rows, 0], labels[rows, 1].astype(np.int64)))


def plot_embedding(csv_path, png_path, title):
    """Render the saved CSV, colored by position and original time-bin index."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    data = np.atleast_1d(np.genfromtxt(csv_path, delimiter=",", names=True))
    figure = Figure(figsize=(10, 4.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    try:
        is_3d = "embedding_3" in data.dtype.names
        position_ax, time_ax = figure.subplots(1, 2, subplot_kw={"projection": "3d"} if is_3d else {})
        coordinates = [data["embedding_1"], data["embedding_2"]]
        if is_3d:
            coordinates.append(data["embedding_3"])
        points = position_ax.scatter(
            *coordinates, c=data["position"],
            cmap="viridis", s=3, linewidths=0, alpha=0.8,
        )
        figure.colorbar(points, ax=position_ax, label="Position (m)")
        position_ax.set_title("Position")
        time_points = time_ax.scatter(
            *coordinates, c=data["time_index"],
            cmap="plasma", s=3, linewidths=0, alpha=0.8,
        )
        time_ax.set_title("Time")
        figure.colorbar(time_points, ax=time_ax, label="Time (source bin index)")
        for ax in (position_ax, time_ax):
            ax.set_xlabel("Embedding 1")
            ax.set_ylabel("Embedding 2")
            if is_3d:
                ax.set_zlabel("Embedding 3")
                ax.set_box_aspect((1, 1, 1))
            else:
                ax.set_aspect("equal", adjustable="box")
        figure.suptitle(title)
        figure.savefig(Path(png_path).with_suffix(".pdf"), dpi=300)
        figure.savefig(png_path, dpi=300)
    finally:
        figure.clear()


def seed_framework(seed, framework, device):
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/geotrinity-rat-baseline-matplotlib")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if framework == "torch":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    elif framework == "tensorflow":
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.random.set_seed(seed)
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)


def parser_for(method):
    parser = argparse.ArgumentParser(description=f"Independent {method.upper()} rat baseline")
    parser.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--mode", choices=("full",) if method == "tphate" else ("full", "eval"), default="full")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data",
                        help="Data root containing rat/; relative paths resolve from the project root (default: data)")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "rat")
    parser.add_argument("--device", choices=("auto", "cpu") if method == "tphate" else ("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-complete", action="store_true")
    if method == "cebra":
        parser.add_argument("--max-iterations", type=int, default=None,
                            help="Override iterations for all outputs (default: 5000 for 2D/3D, 10000 for 32D)")
    if method in ("marble", "bcne"):
        parser.add_argument("--epochs", type=int, default=100 if method == "marble" else None,
                            help="Maximum epochs (BCNE: 400 per stage; MARBLE: 100)")
    if method == "bcne":
        parser.add_argument("--patience", type=int, default=None,
                            help="Early-stopping patience (default 50)")
        parser.add_argument("--balance", type=int, default=None,
                            help="Consecutive batch count (default 3; Achilles full uses batch=2000)")
    return parser


def run_cli(method, adapter, parameters, framework=None, argv=None, *, output_dimension=2):
    if output_dimension not in ((2, 3, 32) if method in ("cebra", "marble") else (2, 3) if method in ("bcne", "tphate") else (2,)):
        raise ValueError("Unsupported output dimension")
    suffix = "" if output_dimension == 2 else f"_{output_dimension}D"
    parser = parser_for(method)
    args = parser.parse_args(argv)
    import numpy as np
    data_root = args.data_root if args.data_root.is_absolute() else PROJECT_ROOT / args.data_root
    data_root = data_root.resolve()
    seeds = args.seeds or ([args.seed] if args.seed is not None else list(SEEDS))
    if len(set(seeds)) != len(seeds) or len(set(args.rats)) != len(args.rats):
        parser.error("Animals and seeds must be unique")
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("Seeds must be integers from 0 to 2**32 - 1")
    for key in ("epochs", "max_iterations", "balance", "patience"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    for rat in args.rats:
        if method == "tphate" and rat == "cicero":
            print("Skipping T-PHATE for cicero: full-recording computation is too costly.", flush=True)
            continue
        data_path = data_root / "rat" / f"{rat}.jl"
        if not data_path.is_file():
            raise FileNotFoundError(
                f"Missing Rat data: {data_path}; use --data-root <directory containing rat/>"
            )
        x, labels, fingerprint = load_data(data_path)
        split = len(x) if args.mode == "full" else int(len(x) * .8)
        if split < 2 or (args.mode == "eval" and len(x) - split < 2):
            raise ValueError("Train and test segments need at least two samples")
        run_args = argparse.Namespace(**{**vars(args), "rat": rat, "output_dimension": output_dimension})
        for seed in seeds:
            if method in ("cebra", "marble", "bcne", "tphate") and output_dimension == 3 and seed != 123:
                continue
            folder = args.output_root.resolve() / method / rat / args.mode / f"seed_{seed}"
            settings = parameters(run_args, seed)
            config = {"rat": rat, "method": method, "mode": args.mode, "seed": seed,
                      "data_sha256": fingerprint, "device": args.device, "parameters": settings}
            config = json.loads(json.dumps(config))
            manifest_path, config_path = folder / f"manifest{suffix}.json", folder / f"config{suffix}.json"
            if manifest_path.exists() or config_path.exists() or (folder.exists() and not suffix):
                if (args.skip_complete and config_path.is_file() and manifest_path.is_file()
                        and json.loads(config_path.read_text()) == config
                        and json.loads(manifest_path.read_text())["status"] == "complete"):
                    recorded = json.loads(manifest_path.read_text())
                    if recorded.get("schema_version") != 3:
                        raise ValueError(f"Run requires schema_version=3: {folder}")
                    if not all((folder / p).is_file() for p in recorded["files"]):
                        raise FileNotFoundError(f"Completed run has missing exports: {folder}")
                    if any(file_sha256(folder / p) != digest
                           for p, digest in recorded.get('file_sha256', {}).items()):
                        raise ValueError(f'Completed run has modified or corrupted exports: {folder}')
                    print(f"Complete, skipping: {folder}")
                    continue
                raise FileExistsError(f"Existing/incompatible/incomplete run: {folder}; select another output root")
            if suffix and folder.exists() and any(folder.glob(f"*{suffix}.*")):
                raise FileExistsError(f"Existing untracked {suffix} files in {folder}")
            folder.mkdir(parents=True, exist_ok=bool(suffix))
            write_json(config_path, config)
            manifest = {"rat": rat, "method": method, "mode": args.mode, "seed": seed,
                        "status": "running", "data_sha256": fingerprint, "raw_samples": len(x),
                        "neurons": x.shape[1], "split_index": split,
                        "test_ratio": .2 if args.mode == "eval" else 0,
                        "position_unit": "m", "embedding_dim": output_dimension, "schema_version": 3,
                        "direction_classes": {"0": "leftward", "1": "rightward"}}
            write_json(manifest_path, manifest)
            print(f"Running {method} {rat} {args.mode} seed={seed} dim={output_dimension}: {folder}", flush=True)
            started = time.perf_counter()
            try:
                seed_framework(seed, framework, args.device)
                result = adapter(x[:split], x[split:] if args.mode == "eval" else None,
                                 labels[:split], folder, settings, args.device)
                files, counts = [], {}
                for name in ("train", "test"):
                    if name not in result:
                        continue
                    part = result[name]
                    offset = 0 if name == "train" else split
                    rows = np.asarray(part["indices"], dtype=np.int64) + offset
                    lower, upper = (0, split) if name == "train" else (split, len(x))
                    starts = np.asarray(part.get("starts", part["indices"]), dtype=np.int64) + offset
                    ends = np.asarray(part.get("ends", part["indices"]), dtype=np.int64) + offset
                    if rows.min() < lower or rows.max() >= upper or starts.min() < lower or ends.max() >= upper:
                        raise ValueError("Embedding context crosses a train/test boundary")
                    stem = f"{method}_embedding" if args.mode == "full" else f"{method}_{name}_embedding"
                    stem += suffix
                    filename = f"{stem}.csv"
                    export_embedding(folder / filename, part["embedding"], rows, labels, starts=starts, ends=ends, dimensions=output_dimension)
                    png_filename = f"{stem}.png"
                    segment = "full" if args.mode == "full" else name
                    files.append(filename)
                    if output_dimension <= 3:
                        plot_embedding(folder / filename, folder / png_filename,
                                       f"{method.upper()} | {rat} | {segment} | seed={seed} | {output_dimension}D")
                        files.extend([f"{stem}.pdf", png_filename])
                    counts[f"{name}_samples"] = len(rows)
                    counts[f"{name}_unrepresented_anchors"] = upper - lower - len(rows)
                if "train" not in result or (args.mode == "eval" and "test" not in result):
                    raise ValueError("Adapter did not return every requested data split")
                files.extend(result.get("files", []))
                if not all((folder / filename).is_file() for filename in files):
                    raise FileNotFoundError("Adapter did not save every declared output file")
                manifest.update(status="complete", execution_seconds=time.perf_counter() - started,
                                files=files, file_sha256={name: file_sha256(folder / name) for name in files}, **counts)
                write_json(manifest_path, manifest)
            except (Exception, KeyboardInterrupt) as error:
                manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(manifest_path, manifest)
                raise


def extract_hidden(method, *, rats=RATS, seeds=SEEDS, modes=("full", "eval"),
                   data_root=None, output_root=None, skip_missing=True):
    """Extract pre-projection features from saved Rat models into hidden_features.npz."""
    import joblib
    import numpy as np

    if method not in ("cebra", "marble", "bcne"):
        raise ValueError(f"Unsupported hidden-feature method: {method}")
    data_base = PROJECT_ROOT / "data" if data_root is None else Path(data_root)
    if not data_base.is_absolute():
        data_base = PROJECT_ROOT / data_base
    results_base = PROJECT_ROOT / "results/rat" if output_root is None else Path(output_root)
    model_file_map = {"cebra": "model.pt", "marble": "model.pth", "bcne": "model.h5"}

    for rat in rats:
        archive = joblib.load(data_base / "rat" / f"{rat}.jl")
        raw = np.asarray(archive["spikes"])
        for mode in modes:
            for seed in seeds:
                folder = results_base / method / rat / mode / f"seed_{seed}"
                manifest_path = folder / "manifest.json"
                model_path = folder / model_file_map[method]
                if not manifest_path.is_file() or not model_path.is_file():
                    if skip_missing:
                        continue
                    raise FileNotFoundError(f"Missing saved Rat run for hidden extraction: {folder}")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                boundary = manifest.get("split_index")
                inputs = {"train": raw} if mode == "full" else {"train": raw[:boundary], "test": raw[boundary:]}
                result, info = {}, {}
                if method == "cebra":
                    import torch
                    import cebra
                    from cebra.integrations.sklearn.cebra import _load_cebra_with_sklearn_backend
                    target_device = "cuda" if torch.cuda.is_available() else "cpu"
                    checkpoint = torch.load(model_path, map_location=target_device, weights_only=False)
                    checkpoint["args"]["device"] = target_device
                    checkpoint["state"]["device_"] = target_device
                    model = _load_cebra_with_sklearn_backend(checkpoint)
                    model.to(target_device)
                    conv = [m for m in model.model_.modules() if isinstance(m, torch.nn.Conv1d)][-1]
                    captured = []

                    def capture(module, inp):
                        x = inp[0].detach().cpu()
                        features = x.unfold(2, module.kernel_size[0], module.stride[0])
                        captured.append(features.permute(0, 2, 1, 3).reshape(-1, features.shape[1] * features.shape[3]).numpy())

                    hook = conv.register_forward_pre_hook(capture)
                    try:
                        for split, values in inputs.items():
                            captured.clear()
                            output = model.transform(values)
                            result[split] = (np.concatenate(captured), output, np.arange(len(values)))
                    finally:
                        hook.remove()
                    info["layer"] = "input to final Conv1d, flattened across its temporal kernel"
                elif method == "marble":
                    import torch
                    import MARBLE
                    from run_marble import convert_spikes_to_rates
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    pca = joblib.load(folder / "pca.joblib")
                    n_eigs = 100 if rat == "cicero" else None
                    graphs = {}
                    for split, values in inputs.items():
                        graphs[split], _ = convert_spikes_to_rates(values.T, pca=pca, number_of_eigenvectors=n_eigs)
                    model = MARBLE.net(graphs["train"], loadpath=str(model_path))
                    model.eval()
                    captured = []
                    hook = model.enc.lins[-1].register_forward_pre_hook(
                        lambda module, inp: captured.append(inp[0].detach().cpu().numpy())
                    )
                    try:
                        for split, graph in graphs.items():
                            captured.clear()
                            output = model.transform(graph)
                            result[split] = (np.concatenate(captured), output.emb.cpu().numpy(), output.sample_ind.cpu().numpy())
                    finally:
                        hook.remove()
                    info["layer"] = "input to final encoder MLP linear projection"
                else:
                    import tensorflow as tf
                    from run_bcne import add_bcne_to_path, transform_projection
                    add_bcne_to_path()
                    state = joblib.load(folder / "preprocessing.joblib")
                    model = tf.keras.models.load_model(model_path, compile=False)
                    extractor = tf.keras.Model(model.input, [model.get_layer("output").input, model.output])
                    for split, values in inputs.items():
                        hidden, output = extractor.predict(transform_projection(state, values), batch_size=512, verbose=0)
                        result[split] = (hidden, output, np.arange(len(values)))
                    info["layer"] = "input to final output Dense projection"

                arrays = {}
                for split, (hidden, output, rows) in result.items():
                    csv_name = f"{method}_embedding.csv" if mode == "full" else f"{method}_{split}_embedding.csv"
                    table = np.atleast_1d(np.genfromtxt(folder / csv_name, delimiter=",", names=True))
                    offset = boundary if split == "test" else 0
                    times = np.asarray(rows, dtype=np.int64) + offset
                    order = np.argsort(times)
                    mask = np.isin(times[order], table["time_index"].astype(np.int64))
                    kept = order[mask]
                    np.testing.assert_array_equal(times[kept], table["time_index"].astype(np.int64))
                    expected = np.column_stack([table["embedding_1"], table["embedding_2"]])
                    error = float(np.max(np.abs(output[kept] - expected)))
                    scale = max(float(np.ptp(expected, axis=0).max()), 1.0)
                    rms = float(np.sqrt(np.mean((output[kept] - expected) ** 2)))
                    if error > 5e-3 * scale or rms > 1e-3 * scale:
                        raise ValueError(f"{method}/{rat}/{mode}/{split}: reproduced output differs (max={error})")
                    if hidden.ndim != 2 or hidden.shape[1] <= 2 or not np.isfinite(hidden).all():
                        raise ValueError("Invalid hidden features")
                    arrays[f"{split}_latent"] = hidden[kept]
                    arrays[f"{split}_time_index"] = times[kept]
                    info[f"{split}_output_max_difference"] = error
                    info[f"{split}_output_rms_difference"] = rms
                    info[f"{split}_output_range_scaled_max_difference"] = error / scale

                target = folder / "hidden_features.npz"
                np.savez_compressed(target, **arrays)
                info.update(
                    method=method,
                    rat=rat,
                    mode=mode,
                    seed=seed,
                    split_index=boundary,
                    dimensions=int(arrays["train_latent"].shape[1]),
                    source=str(folder),
                    data_sha256=manifest.get("data_sha256"),
                    model_sha256=file_sha256(model_path),
                    feature_sha256=file_sha256(target),
                    extraction="saved model inference only; features immediately before 2D projection",
                    n_train=len(arrays["train_latent"]),
                    n_test=len(arrays["test_latent"]) if "test_latent" in arrays else 0,
                )
                write_json(folder / "hidden_features_metadata.json", info)
                if rat == "achilles" and mode == "eval" and seed == 123:
                    destination = results_base / "figures/calc"
                    destination.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(destination / f"rat_{method}_hidden_features.npz", **arrays)
                    write_json(destination / f"rat_{method}_hidden_features_metadata.json", info)
                print(f"[INFO] Exported hidden features: {target} (dim={info['dimensions']})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract saved Rat baseline hidden features without training.")
    parser.add_argument("method", choices=("cebra", "marble", "bcne"))
    parser.add_argument("--rats", nargs="+", choices=RATS, default=list(RATS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--modes", nargs="+", choices=("full", "eval"), default=["full", "eval"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--strict", action="store_true", help="Fail if any requested run is missing.")
    cli_args = parser.parse_args()
    extract_hidden(
        cli_args.method,
        rats=cli_args.rats,
        seeds=cli_args.seeds,
        modes=cli_args.modes,
        data_root=cli_args.data_root,
        output_root=cli_args.output_root,
        skip_missing=not cli_args.strict,
    )
