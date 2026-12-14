"""Monkey MARBLE: 20 ms binning of pre-smoothed data, trial-local smoothing and differences."""
if __package__:
    from .common import baseline_cli, write_json
else:
    from common import baseline_cli, write_json


def fit(trials, directions, folder, args, seed):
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
    n, length, channels = trials.shape
    if length % 20:
        raise ValueError('MARBLE requires complete 20-bin bins')
    # CEBRA Area 2 reaching data are already smoothed with a 40 ms Gaussian.
    binned = trials.reshape(n, length // 20, 20, channels).mean(2)
    binned = savgol_filter(binned, 9, 2, axis=1).astype(np.float32)
    pca = PCA(n_components=5, svd_solver='full')
    projected = pca.fit_transform(binned.reshape(-1, channels)).reshape(n, -1, 5)
    order = np.argsort(directions, kind='stable')
    projected = projected[order]
    per_trial = projected.shape[1] - 1
    anchors = projected[:, :-1].reshape(-1, 5).astype(np.float32)
    vectors = np.diff(projected, axis=1).reshape(-1, 5).astype(np.float32)
    cuts = np.cumsum(np.bincount(directions, minlength=8) * per_trial)[:-1]
    k = 15 if args.current_branch == 'averaged_trials' else 30
    if np.min(np.bincount(directions, minlength=8) * per_trial) <= k:
        raise ValueError(f'Each direction graph needs more than {k} nodes')
    graph = MARBLE.construct_dataset(anchor=np.split(anchors, cuts), vector=np.split(vectors, cuts),
                                    label=np.split(np.arange(len(anchors)), cuts),
                                    k=k, spacing=0., delta=1.5, seed=seed)
    params = dict(epochs=args.epochs, order=2, hidden_channels=100,
                  inner_product_features=False, diffusion=True, out_channels=args.current_dimension, seed=seed)
    model = MARBLE.net(graph, params=params)
    with TemporaryDirectory(prefix='monkey-marble-') as temporary:
        model.fit(graph, outdir=temporary)
        checkpoints = list(Path(temporary).glob('best_model_*.pth'))
        if len(checkpoints) != 1:
            raise RuntimeError('Expected one MARBLE best model')
        shutil.copy2(checkpoints[0], folder / 'model.pth')
    model.eval()
    transformed = model.transform(graph)
    rows = transformed.label.detach().cpu().numpy().astype(np.int64)
    joblib.dump(pca, folder / 'pca.joblib')
    return dict(embedding=transformed.emb.detach().cpu().numpy(),
                trial_index=np.repeat(order, per_trial)[rows],
                direction=np.repeat(directions[order], per_trial)[rows],
                time_index=np.tile(10 + np.arange(per_trial) * 20, n)[rows],
                metadata=dict(parameters=params, construct_parameters=dict(k=k, spacing=0., delta=1.5),
                              bin_ms=20, pca_components=5, smoothing='20 ms mean bins; Savitzky-Golay window=9 order=2 per trial; input assumed CEBRA 40 ms Gaussian-smoothed',
                              supervision_note='Graphs grouped by original direction, matching notebook'))


def extract_hidden(trials, directions, folder, args, seed):
    import joblib
    import MARBLE
    import numpy as np
    import torch
    from scipy.signal import savgol_filter

    device = 'cuda' if args.device in ('auto', 'cuda') and torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    n, length, channels = trials.shape
    binned = trials.reshape(n, length // 20, 20, channels).mean(2)
    binned = savgol_filter(binned, 9, 2, axis=1).astype(np.float32)
    pca = joblib.load(folder / 'pca.joblib')
    projected = pca.transform(binned.reshape(-1, channels)).reshape(n, -1, 5)
    order = np.argsort(directions, kind='stable')
    projected = projected[order]
    per_trial = projected.shape[1] - 1
    anchors = projected[:, :-1].reshape(-1, 5).astype(np.float32)
    vectors = np.diff(projected, axis=1).reshape(-1, 5).astype(np.float32)
    cuts = np.cumsum(np.bincount(directions, minlength=8) * per_trial)[:-1]
    graph = MARBLE.construct_dataset(
        anchor=np.split(anchors, cuts), vector=np.split(vectors, cuts),
        label=np.split(np.arange(len(anchors)), cuts),
        k=30, spacing=0.0, delta=1.5, seed=seed,
    )
    model = MARBLE.net(graph, loadpath=str(folder / 'model.pth'))
    model.eval()
    captured = []
    hook = model.enc.lins[-1].register_forward_pre_hook(
        lambda module, inp: captured.append(inp[0].detach().cpu().numpy())
    )
    try:
        transformed = model.transform(graph)
    finally:
        hook.remove()
    rows = transformed.label.detach().cpu().numpy().astype(np.int64)
    return dict(
        latent=np.concatenate(captured, axis=0),
        trial_index=np.repeat(order, per_trial)[rows],
        direction=np.repeat(directions[order], per_trial)[rows],
        time_index=np.tile(10 + np.arange(per_trial) * 20, n)[rows],
        inference_device=device,
        layer='input to final encoder MLP linear projection',
    )


if __name__ == '__main__':
    baseline_cli('marble', fit, extract_hidden=extract_hidden)
