#!/usr/bin/env python3
"""MARBLE unseen-trial export: training-only PCA and direction-free trial graphs."""
if __package__:
    from .common import heldout_cli
else:
    from common import heldout_cli


def fit(train, directions, test, folder, args, seed):
    import os
    # MARBLE chooses its own CUDA device internally. Hide CUDA before importing it
    # when CPU is explicitly requested (this entrypoint is a dedicated process).
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import joblib
    import MARBLE
    import numpy as np
    import torch
    from scipy.signal import savgol_filter
    from sklearn.decomposition import PCA

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    def bin_trials(trials):
        binned = trials.reshape(len(trials), 30, 20, trials.shape[2]).mean(2)
        return savgol_filter(binned, 9, 2, axis=1).astype(np.float32)

    train_binned = bin_trials(train)
    pca = PCA(n_components=5, svd_solver='full')
    train_projected = pca.fit_transform(train_binned.reshape(-1, train.shape[2])).reshape(len(train), 30, 5)
    joblib.dump(pca, folder/'pca.joblib')

    def graph(projected, graph_seed):
        # Each disconnected graph is one trial, with 29 field anchors. Labels
        # identify rows only; behavioral direction is never a graph input.
        return MARBLE.construct_dataset(
            anchor=[trial[:-1].astype(np.float32) for trial in projected],
            vector=[np.diff(trial, axis=0).astype(np.float32) for trial in projected],
            label=[np.arange(i*29, (i+1)*29) for i in range(len(projected))],
            k=args.graph_k, spacing=0., delta=1.5, seed=graph_seed)

    training_graph = graph(train_projected, seed)
    params = dict(epochs=args.epochs, order=2, hidden_channels=100,
                  inner_product_features=False, diffusion=True, out_channels=2, seed=seed)
    model = MARBLE.net(training_graph, params=params)
    with TemporaryDirectory(prefix='monkey-marble-eval-') as temporary:
        model.fit(training_graph, outdir=temporary)
        checkpoints = list(Path(temporary).glob('best_model_*.pth'))
        if len(checkpoints) != 1:
            raise RuntimeError('Expected one MARBLE training-only best checkpoint')
        shutil.copy2(checkpoints[0], folder/'model.pth')
    # Explicitly load the selected training checkpoint; never select by test loss.
    model = MARBLE.net(training_graph, loadpath=str(folder/'model.pth'))
    model.eval()

    def transform(dataset, count):
        with torch.no_grad():
            transformed = model.transform(dataset)
        rows = transformed.label.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if not np.array_equal(np.sort(rows), np.arange(count*29)):
            raise ValueError('MARBLE changed or duplicated original graph row IDs')
        embedding = transformed.emb.detach().cpu().numpy()[np.argsort(rows)]
        return embedding.reshape(count, 29, 2)

    train_embedding = transform(training_graph, len(train))
    # Fit and training export finish before any test graph is constructed.
    test_binned = bin_trials(test)
    test_projected = pca.transform(test_binned.reshape(-1, test.shape[2])).reshape(len(test), 30, 5)
    return dict(train=train_embedding, test=transform(graph(test_projected, seed), len(test)), metadata=dict(
        parameters=params, construct_parameters=dict(k=args.graph_k, spacing=0., delta=1.5),
        pca='5 components, fitted on training bins only; fixed transform for test',
        preprocessing='20-bin means; per-trial Savitzky-Golay window=9/order=2; within-trial differences',
        graph_scope='one disconnected graph per trial; identical rule in both partitions; no direction input',
        protocol_variant='trial-local graphs replace full-data direction-grouped graphs',
        test_context='offline complete unseen trial; no train/test joint graph or test weight optimization',
        device='cuda' if torch.cuda.is_available() else 'cpu'))


if __name__ == '__main__':
    heldout_cli('marble', fit)
