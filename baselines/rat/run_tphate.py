#!/usr/bin/env python
"""Run full-recording T-PHATE rat embeddings in the T-PHATE environment."""
from common import run_cli


def parameters(args, seed):
    settings = {"knn": 60 if getattr(args, "rat", None) == "buddy" else 30, "decay": 40,
            "t": 30 if getattr(args, "rat", None) == "cicero" else "auto", "n_landmark": None,
            "mds": "metric", "mds_solver": "sgd", "n_jobs": -1,
            "random_state": seed, "smooth_window": 1, "verbose": 1, "n_components": getattr(args, "output_dimension", 2)}
    if getattr(args, "rat", None) == "cicero":
        settings["knn_max"] = 60
    return settings


def fit(train, test, labels, folder, settings, device):
    import joblib
    import numpy as np
    import tphate

    if test is not None:
        raise ValueError("T-PHATE only supports the full-data workflow here")
    if settings['t'] == 'auto' and len(train) * len(train) > np.iinfo(np.int32).max:
        raise ValueError('T-PHATE auto-t full SVD exceeds the 32-bit index limit for this sample count')
    model = tphate.TPHATE(**settings, n_pca=min(100, train.shape[1]))
    embedding = model.fit_transform(np.asarray(train, dtype=np.float64))
    suffix = "" if settings["n_components"] == 2 else f"_{settings['n_components']}D"
    model_name = f"model{suffix}.joblib"
    joblib.dump(model, folder / model_name)
    rows = np.arange(len(train))
    return {"train": {"embedding": embedding, "indices": rows,
                      "starts": np.zeros(len(rows), dtype=np.int64),
                      "ends": np.full(len(rows), len(train) - 1, dtype=np.int64)},
            "files": [model_name]}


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
        parser = parser_for("tphate")
        parser.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3), default=[2, 3],
                            help="Independent outputs; 3D runs only for seed 123")
        parser.parse_args(remaining)
    for dimension in selected.output_dimensions:
        run_cli("tphate", fit, parameters, argv=remaining, output_dimension=dimension)


if __name__ == "__main__":
    main()
