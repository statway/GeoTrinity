#!/usr/bin/env python
"""Run CEBRA's behavior-assisted rat baseline in the CEBRA environment."""
from common import run_cli


def parameters(args, seed):
    return {"model_architecture": "offset10-model", "batch_size": 512,
            "learning_rate": 3e-4, "temperature": 1, "max_iterations": args.max_iterations if args.max_iterations is not None else (10000 if getattr(args, "output_dimension", 2) == 32 else 5000),
            "distance": "cosine", "time_offsets": 10, "conditional": "time_delta",
            "output_dimension": getattr(args, "output_dimension", 2), "verbose": True}


def fit(train, test, labels, folder, settings, device):
    import cebra
    import numpy as np
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selected_device = "cuda_if_available" if device == "auto" else device
    model = cebra.CEBRA(**settings, device=selected_device)
    model.fit(train, labels)
    suffix = "" if settings["output_dimension"] == 2 else f"_{settings['output_dimension']}D"
    model_name = f"model{suffix}.pt"
    model.save(folder / model_name)
    offset = model.model_.get_offset()
    def transform(values):
        rows = np.arange(len(values))
        return {"embedding": model.transform(values), "indices": rows,
                "starts": np.maximum(0, rows - offset.left),
                "ends": np.minimum(len(values) - 1, rows + offset.right - 1)}
    result = {"train": transform(train), "files": [model_name]}
    if test is not None:
        result["test"] = transform(test)
    return result


def main(argv=None):
    import argparse
    import sys
    from common import parser_for
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3, 32), default=[2, 3, 32])
    selected, remaining = selector.parse_known_args(sys.argv[1:] if argv is None else argv)
    if len(set(selected.output_dimensions)) != len(selected.output_dimensions):
        selector.error("Output dimensions must be unique")
    if "--help" in remaining or "-h" in remaining:
        parser = parser_for("cebra")
        parser.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3, 32), default=[2, 3, 32],
                            help="Independent model outputs; 3D runs only for seed 123")
        parser.parse_args(remaining)
    for dimension in selected.output_dimensions:
        run_cli("cebra", fit, parameters, "torch", argv=remaining, output_dimension=dimension)


if __name__ == "__main__":
    main()
