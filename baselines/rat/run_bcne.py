#!/usr/bin/env python
"""Run recursive BCNE in its separate TensorFlow 2.5 environment."""
from common import run_cli


def add_bcne_to_path():
    """Locate the upstream modules configured by the Pixi environment."""
    import os
    from pathlib import Path
    import sys

    fallback = Path(__file__).resolve().parents[1] / ".pixi" / "sources" / "BCNE"
    source = Path(os.environ.get("BCNE_SOURCE_DIR", str(fallback))).resolve()
    if not (source / "recursiveBCN_utils.py").is_file():
        raise RuntimeError("BCNE source is missing; run: pixi run -e bcne bcne-install")
    sys.path.insert(0, str(source))
    return source


def training_batches(n, settings):
    """Partition chronological samples into equal-size batches, dropping the tail."""
    import numpy as np
    policy = settings['batch_policy']
    batch_size = 2000 if policy == 'achilles_2000' else n // settings['balance']
    if batch_size < 31 or n < batch_size:
        raise ValueError('BCNE requires at least one full batch of 31 samples (Achilles full: 2000)')
    retained = n // batch_size * batch_size if policy == 'achilles_2000' else batch_size * settings['balance']
    return retained, [np.arange(start, start + batch_size) for start in range(0, retained, batch_size)]


def temporal_transform(x, weights):
    """Apply TimeCORR's normalized lag kernel in blocks, without an N-by-N allocation."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights)[:len(x)].copy()
    if len(weights) < 2 or not np.any(weights[1:] > 0):
        raise ValueError("BCNE fitted autocorrelation has no positive nonzero lag")
    weights[0] = 0
    projected = np.empty_like(x)
    columns = np.arange(len(x))
    for start in range(0, len(x), 256):
        end = min(start + 256, len(x))
        lag = np.abs(np.arange(start, end)[:, None] - columns[None, :])
        kernel = np.zeros(lag.shape, dtype=np.float64)
        valid = lag < len(weights)
        kernel[valid] = weights[lag[valid]]
        denominator = kernel.sum(axis=1, keepdims=True)
        if (denominator <= 0).any():
            raise ValueError("BCNE temporal kernel has unsupported query rows")
        kernel /= denominator
        if start == 0:
            kernel[0, 1], kernel[1, 0] = kernel[1, 0], kernel[0, 1]
        projected[start:end] = kernel @ x
    return projected


def fit_spatial_mapping(x, rows, columns):
    import numpy as np
    from spatial_pro import createInteractionMatrix, createMeshDistance
    from spatial_OPT import create_space_distributions, gromov_wasserstein_adjusted_norm

    size = x.shape[1]
    interaction = createInteractionMatrix(x, metric="correlation")
    if not np.isfinite(interaction).all():
        raise ValueError("Nonfinite BCNE training channel correlations")
    distance = createMeshDistance(rows, columns)[:size, :size]
    p, q = create_space_distributions(size, size)
    return gromov_wasserstein_adjusted_norm(
        np.zeros((size, size)), interaction, distance, p, q,
        loss_fun="kl_loss", epsilon=0., max_iter=200) * (rows * columns)


def transform_projection(state, x, *, temporal=None):
    import numpy as np
    if x.shape[1] != state["input_channels"]:
        raise ValueError("BCNE query channel count differs from fitted data")
    if temporal is None:
        if state.get("temporal_method") == "upstream_timecorr":
            add_bcne_to_path()
            from temporal_pro import TimeCORR
            temporal = TimeCORR(X=x, smooth_window=1) @ x
        else:
            temporal = temporal_transform(x, state["lag_weights"])
    projected = temporal[:, state["selected_channels"]] @ state["spatial_matrix"]
    flat = np.zeros((len(x), state["rows"] * state["columns"]), dtype=np.float64)
    flat[:, :projected.shape[1]] = projected
    maps = flat.reshape(len(x), state["columns"], state["rows"]).transpose(0, 2, 1)[..., None]
    if state.get("upstream_final_map_zero", False) and len(maps):
        maps[-1] = 0
    return maps


def fit_projection(x, rows=10, columns=10, *, upstream_final_map_zero=False, upstream_timecorr=False):
    import numpy as np
    from statsmodels.tsa.stattools import acf

    x = np.asarray(x, dtype=np.float64)
    if upstream_timecorr:
        from temporal_pro import TimeCORR
        weights = None
        temporal = TimeCORR(X=x, smooth_window=1) @ x
    else:
        varying = np.flatnonzero(x.std(0) > 0)
        if len(varying) < 2:
            raise ValueError("BCNE requires at least two varying training channels")
        average = np.mean([acf(x[:, channel], fft=False, nlags=len(x) - 1, missing="drop")
                           for channel in varying], axis=0)
        negative = np.flatnonzero(average < 0)
        if not len(negative):
            raise ValueError('BCNE autocorrelation has no negative crossing')
        weights = average[:int(negative[0])].copy()
        weights[0] = 0
        temporal = temporal_transform(x, weights)
    selected = np.arange(x.shape[1])
    if x.shape[1] > rows * columns:
        selected = np.flatnonzero(temporal.var(0) > 0)[:rows * columns]
    if len(selected) < 2:
        raise ValueError("BCNE requires at least two varying temporal channels")
    state = {"rows": rows, "columns": columns, "input_channels": x.shape[1],
             "lag_weights": weights, "selected_channels": selected,
             "upstream_final_map_zero": upstream_final_map_zero,
             "temporal_method": "upstream_timecorr" if upstream_timecorr else "fitted_lag_weights",
             "spatial_matrix": fit_spatial_mapping(temporal[:, selected], rows, columns)}
    projected = transform_projection(state, x, temporal=temporal)
    if not np.isfinite(projected).all():
        raise ValueError("Nonfinite BCNE projected inputs")
    return state, projected


def parameters(args, seed):
    rat = args.rat
    grid = {'achilles': 10, 'buddy': 6, 'cicero': 7, 'gatsby': 8}[rat]
    epochs = args.epochs if args.epochs is not None else 400
    patience = args.patience if args.patience is not None else 50
    balance = args.balance if args.balance is not None else 3
    policy = 'achilles_2000' if args.mode == 'full' and rat == 'achilles' else 'trim_to_balance'
    return {"max_epochs": epochs, "patience": patience, "balance": balance,
            "rows": grid, "columns": grid, "learning_rate": .0005,
            "batch_policy": policy, "smooth_window": 1,
            "preprocessing_version": ("directory-v6-eval-upstream-timecorr"
                                      if args.mode == "eval" and rat != "cicero"
                                      else "directory-v5-cicero-block"),
            "constraint_layers": [None, "Dense1", "Dense2", "Dense3"],
            "output_dimension": getattr(args, "output_dimension", 2), "HD_type": "hippo", "perplexity": 30,
            "loss_implementation": ("bcne_fixed_batch_direct_distance"
                                    if rat == "achilles" and getattr(args, "output_dimension", 2) == 2
                                    and ((args.mode == "full" and seed == 789)
                                         or (args.mode == "eval" and seed in (123, 789)))
                                    else "bcne_upstream_fixed_batch"),
            "checkpoint_selection": "bcne_initial_100_sum_batch_losses",
            "upstream_final_map_zero": args.mode == "full",
            "upstream_timecorr": rat != "cicero",
            "hidden_export": "pre_output_dense_v1"}


def create_stable_kl_divergence(batch_size, low_dim):
    """BCNE KL using coordinate differences, matching Monkey stable-loss."""
    import tensorflow as tf

    def KLdivergence(P, Y):
        distances = tf.square(Y[:, None, 0] - Y[None, :, 0])
        for axis in range(1, low_dim):
            distances += tf.square(Y[:, None, axis] - Y[None, :, axis])
        alpha = tf.cast(low_dim - 1, Y.dtype)
        q = tf.pow(1 + distances / alpha, -(alpha + 1) / 2)
        q *= 1 - tf.eye(batch_size, dtype=Y.dtype)
        q /= tf.reduce_sum(q)
        eps = tf.cast(1e-15, Y.dtype)
        q = tf.maximum(q, eps)
        p = tf.cast(P, Y.dtype)
        return tf.reduce_sum(p * tf.math.log((p + eps) / (q + eps)))

    return KLdivergence


class NonfiniteTrainingLoss(ValueError):
    """A non-finite model training loss, eligible for a stable-loss retry."""


def _fit_once(train, test, labels, folder, settings, device):
    import joblib
    import numpy as np
    import tensorflow as tf

    add_bcne_to_path()
    from recursiveBCN_utils import calculate_P, create_model, create_kl_divergence

    if device == "cuda" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("CUDA requested but TensorFlow has no visible GPU")
    dimension = settings["output_dimension"]
    suffix = "" if dimension == 2 else f"_{dimension}D"
    split_index = len(train)
    retained, batches = training_batches(len(train), settings)
    print(f'BCNE effective configuration: grid={settings["rows"]}x{settings["columns"]}, '
          f'train_samples={len(train)}, retained={retained}, '
          f'query_samples={0 if test is None else len(test)}, '
          f'batch_policy={settings["batch_policy"]}, balance={settings["balance"]}, '
          f'batch_sizes={[len(batch) for batch in batches]}, '
          f'max_epochs={settings["max_epochs"]}, patience={settings["patience"]}, '
          f'learning_rate={settings["learning_rate"]}, smooth_window={settings["smooth_window"]}, '
          f'probabilities={settings.get("probability_method", "upstream calculate_P")} '
          f'(effective tol={settings.get("actual_tol", 30)}, perplexity=30.0)', flush=True)
    train = train[:retained]
    state, train_input = fit_projection(train, settings["rows"], settings["columns"],
                                        upstream_final_map_zero=settings["upstream_final_map_zero"],
                                        upstream_timecorr=settings["upstream_timecorr"])
    joblib.dump(state, folder / f"preprocessing{suffix}.joblib")
    model = create_model((settings["rows"], settings["columns"], 1), final_units=dimension)
    loss_factory = {"bcne_fixed_batch_direct_distance": create_stable_kl_divergence,
                    "bcne_upstream_fixed_batch": create_kl_divergence}[settings["loss_implementation"]]
    kl_loss = loss_factory(len(batches[0]), dimension)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
                  loss=kl_loss, run_eagerly=True)
    training_history = []
    for stage, layer in enumerate(settings["constraint_layers"]):
        if layer is None:
            features = train_input.reshape(len(train_input), -1)
        else:
            extractor = tf.keras.Model(model.input, model.get_layer(layer).output)
            features = extractor.predict(train_input, batch_size=512, verbose=0)
        probabilities = [calculate_P(features[batch], len(batch), settings["HD_type"])
                         for batch in batches]
        if not all(np.isfinite(p).all() and p.sum() > 0 for p in probabilities):
            raise ValueError("BCNE batch probabilities are nonfinite or empty")
        best, waiting = 100.0, 0
        best_path = folder / f"best_stage{suffix}.h5"
        for epoch in range(settings["max_epochs"]):
            losses = []
            for batch_number, (batch, p) in enumerate(zip(batches, probabilities), start=1):
                model.reset_metrics()
                loss = float(np.asarray(model.train_on_batch(train_input[batch], p)).reshape(-1)[0])
                if not np.isfinite(loss):
                    raise NonfiniteTrainingLoss(f"BCNE nonfinite loss: stage={stage}, epoch={epoch + 1}, "
                                     f"batch={batch_number}, loss={loss}")
                losses.append(loss)
            total_loss = float(np.sum(losses))
            mean_loss = total_loss / len(batches)
            training_history.append({"stage": stage, "epoch": epoch + 1, "loss": mean_loss, "total_loss": total_loss})
            print(f"BCNE stage={stage} epoch={epoch+1} loss={mean_loss:.6g}", flush=True)
            if total_loss < best:
                best, waiting = total_loss, 0
                model.save(best_path)
            else:
                waiting += 1
            if waiting >= settings["patience"]:
                break
        if not best_path.exists():
            raise RuntimeError("BCNE did not save a checkpoint: summed loss never fell below 100")
        model = tf.keras.models.load_model(best_path, custom_objects={"KLdivergence": kl_loss})
        model.run_eagerly = True
    # No loss closure is required to load this encoder for inference.
    model.save(folder / f"model{suffix}.h5", include_optimizer=False)
    best_path.unlink()
    from common import write_json
    write_json(folder / f"training_history{suffix}.json", training_history)
    write_json(folder / f"batch_sizes{suffix}.json", [len(batch) for batch in batches])
    def transform(values, projected):
        rows = np.arange(len(values))
        return {"embedding": model.predict(projected, batch_size=512, verbose=0), "indices": rows,
                "starts": np.zeros(len(rows), dtype=np.int64),
                "ends": np.full(len(rows), len(values) - 1, dtype=np.int64)}
    result = {"train": transform(train, train_input),
              "files": [f"model{suffix}.h5", f"preprocessing{suffix}.joblib",
                        f"training_history{suffix}.json", f"batch_sizes{suffix}.json"]}
    hidden_model = tf.keras.Model(model.input, model.get_layer("output").input)
    hidden = {
        "train_latent": hidden_model.predict(train_input, batch_size=512, verbose=0),
        "train_time_index": np.arange(len(train), dtype=np.int64),
    }
    if test is not None:
        test_input = transform_projection(state, test)
        result["test"] = transform(test, test_input)
        hidden.update(test_latent=hidden_model.predict(test_input, batch_size=512, verbose=0),
                      test_time_index=np.arange(split_index, split_index + len(test), dtype=np.int64))
    for name in ("train_latent", "test_latent"):
        if name in hidden and (hidden[name].ndim != 2 or not np.isfinite(hidden[name]).all()):
            raise ValueError("Invalid BCNE hidden features")
    np.savez_compressed(folder / f"hidden_features{suffix}.npz", **hidden)
    metadata = {"method": "bcne", "layer": "input to final output Dense projection",
                "dimensions": int(hidden["train_latent"].shape[1]),
                "source": str(folder), "mode": "eval" if test is not None else "full",
                "split_index": split_index, "n_train": len(train),
                "n_test": len(test) if test is not None else 0,
                "extraction": "trained model inference; features immediately before output projection"}
    write_json(folder / f"hidden_features_metadata{suffix}.json", metadata)
    result["files"].extend([f"hidden_features{suffix}.npz", f"hidden_features_metadata{suffix}.json"])
    if dimension == 2 and test is not None and folder.parent.parent.name == "achilles" and folder.name == "seed_123":
        calc = folder.parents[3] / "figures" / "calc"
        calc.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(calc / "rat_bcne_hidden_features.npz", **hidden)
        write_json(calc / "rat_bcne_hidden_features_metadata.json", metadata)
    return result



def fit(train, test, labels, folder, settings, device):
    """Retry once from scratch with stable KL after an upstream nonfinite loss."""
    try:
        return _fit_once(train, test, labels, folder, settings, device)
    except NonfiniteTrainingLoss as error:
        if settings["loss_implementation"] == "bcne_fixed_batch_direct_distance":
            raise
        reason = str(error)

    import gc
    import random
    import numpy as np
    import tensorflow as tf
    from common import write_json

    dimension = settings["output_dimension"]
    suffix = "" if dimension == 2 else f"_{dimension}D"
    failed_best = folder / f"best_stage{suffix}.h5"
    saved_best = folder / f"best_stage_before_stable{suffix}.h5"
    if failed_best.exists():
        failed_best.replace(saved_best)
    recovery_path = folder / f"loss_recovery{suffix}.json"
    recovery = {"status": "retrying", "reason": reason,
                "initial_loss_implementation": settings["loss_implementation"],
                "retry_loss_implementation": "bcne_fixed_batch_direct_distance",
                "retry_from": "start with same seed", "prior_best_checkpoint": saved_best.name if saved_best.exists() else None}
    write_json(recovery_path, recovery)
    print(f"{reason}; retrying from scratch with stable KL", flush=True)
    tf.keras.backend.clear_session()
    gc.collect()
    seed = int(folder.name.removeprefix("seed_"))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    retry_settings = dict(settings, loss_implementation="bcne_fixed_batch_direct_distance")
    try:
        result = _fit_once(train, test, labels, folder, retry_settings, device)
    except Exception as error:
        recovery.update(status="failed", retry_error=f"{type(error).__name__}: {error}")
        write_json(recovery_path, recovery)
        raise
    recovery["status"] = "complete"
    write_json(recovery_path, recovery)
    result["files"].append(recovery_path.name)
    if saved_best.exists():
        result["files"].append(saved_best.name)
    result["loss_recovery"] = recovery
    return result


def main(argv=None):
    import argparse
    import sys
    from common import parser_for
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3), default=[2, 3])
    selected, remaining = selector.parse_known_args(sys.argv[1:] if argv is None else argv)
    if len(set(selected.output_dimensions)) != len(selected.output_dimensions):
        selector.error("Output dimensions must be unique")
    if "--help" in remaining or "-h" in remaining:
        parser = parser_for("bcne")
        parser.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3), default=[2, 3],
                            help="Independent model outputs; 3D runs only for seed 123")
        parser.parse_args(remaining)
    for dimension in selected.output_dimensions:
        run_cli("bcne", fit, parameters, "tensorflow", argv=remaining, output_dimension=dimension)


if __name__ == "__main__":
    main()
