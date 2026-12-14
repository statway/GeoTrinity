#!/usr/bin/env python
"""Run the MARBLE rat baseline in its separate PyTorch/PyG environment."""
from common import run_cli


def convert_spikes_to_rates(spikes, pca=None, pca_n=10, delta=1.5, kernel_width=10,
                            number_of_eigenvectors=None):
    """Preserve the upstream rat example's rates, PCA and forward differences."""
    import numpy as np
    from elephant.kernels import GaussianKernel
    from elephant.statistics import instantaneous_rate
    from quantities import ms
    import neo
    from sklearn.decomposition import PCA
    import MARBLE

    print("Converting spikes to rates... this may take a few minutes.")
    kernel = GaussianKernel(kernel_width * ms)
    rates = []
    for spikes_for_neuron in spikes:
        times = np.where(spikes_for_neuron)[0]
        train = neo.SpikeTrain(times, units="ms", t_stop=len(spikes_for_neuron))
        rate = instantaneous_rate(train, kernel=kernel, sampling_period=1. * ms).magnitude
        rates.append(rate.T)
    rates = np.vstack(rates)
    if pca is None:
        pca = PCA(n_components=pca_n)
        rates_pca = pca.fit_transform(rates.T)
    else:
        rates_pca = pca.transform(rates.T)
    data = MARBLE.construct_dataset(
        anchor=rates_pca[:-1, :], vector=np.diff(rates_pca, axis=0), k=15, delta=delta,
        number_of_eigenvectors=number_of_eigenvectors,
    )
    return data, pca


def parameters(args, seed):
    settings = {"epochs": args.epochs, "order": 1, "lr": .01, "batch_size": 64,
            "hidden_channels": [64], "inner_product_features": False,
            "batch_norm": "batch_norm", "vec_norm": False, "emb_norm": True,
            "diffusion": False, "include_positions": True, "dropout": 0.,
            "momentum": .9, "frac_sampled_nb": -1, "include_self": True,
            "bias": True, "seed": seed, "dim_signal": 10, "dim_emb": 10,
            "n_sampled_nb": -1, "out_channels": getattr(args, "output_dimension", 2)}
    if getattr(args, "rat", None) == "cicero":
        settings["number_of_eigenvectors"] = 100
    return settings


def fit(train, test, labels, folder, settings, device):
    from pathlib import Path
    import shutil
    from tempfile import TemporaryDirectory
    import joblib
    import MARBLE
    import numpy as np
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if train.shape[1] < 10 or len(train) <= 16:
        raise ValueError("MARBLE configuration requires at least 10 neurons and 17 training bins")
    dimension = settings["out_channels"]
    suffix = "" if dimension == 2 else f"_{dimension}D"
    model_params = settings.copy()
    number_of_eigenvectors = model_params.pop("number_of_eigenvectors", None)
    train_graph, pca = convert_spikes_to_rates(
        train.T, pca_n=10, number_of_eigenvectors=number_of_eigenvectors,
    )
    model = MARBLE.net(train_graph, params=model_params)
    with TemporaryDirectory(prefix="rat-marble-") as temporary:
        model.fit(train_graph, outdir=temporary)
        checkpoints = list(Path(temporary).glob("best_model_*.pth"))
        if len(checkpoints) != 1:
            raise RuntimeError("Expected one best MARBLE checkpoint")
        shutil.copy2(checkpoints[0], folder / f"model{suffix}.pth")
    model.eval()
    joblib.dump(pca, folder / f"pca{suffix}.joblib")
    def transform(graph, length):
        transformed = model.transform(graph)
        rows = transformed.sample_ind.detach().cpu().numpy().astype(np.int64)
        if rows.max() >= length - 1:
            raise ValueError("MARBLE source indices exceed forward-difference support")
        # Graph features can use the whole segment; never claim pointwise causality.
        return {"embedding": transformed.emb.detach().cpu().numpy(), "indices": rows,
                "starts": np.zeros(len(rows), dtype=np.int64),
                "ends": np.full(len(rows), length - 1, dtype=np.int64)}
    result = {"train": transform(train_graph, len(train)), "files": [f"model{suffix}.pth", f"pca{suffix}.joblib"]}
    if test is not None:
        if len(test) <= 16:
            raise ValueError("MARBLE query graph requires at least 17 bins")
        test_graph, _ = convert_spikes_to_rates(
            test.T, pca=pca, number_of_eigenvectors=number_of_eigenvectors,
        )
        result["test"] = transform(test_graph, len(test))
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
        parser = parser_for("marble")
        parser.add_argument("--output-dimensions", nargs="+", type=int, choices=(2, 3, 32), default=[2, 3, 32],
                            help="Independent models; 3D runs only for seed 123")
        parser.parse_args(remaining)
    for dimension in selected.output_dimensions:
        run_cli("marble", fit, parameters, "torch", argv=remaining, output_dimension=dimension)


if __name__ == "__main__":
    main()
