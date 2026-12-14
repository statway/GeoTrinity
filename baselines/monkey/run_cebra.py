"""Direction-supervised Monkey CEBRA; no notebook or vendored-source imports."""
if __package__:
    from .common import baseline_cli, write_json
else:
    from common import baseline_cli, write_json


def fit(trials, directions, folder, args, seed):
    import cebra
    import numpy as np
    import torch
    torch.manual_seed(seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    n, length, channels = trials.shape
    neural = trials.reshape(-1, channels)
    labels = np.repeat(directions, length)
    params = dict(model_architecture='offset10-model-mse', batch_size=512, learning_rate=5e-5,
                  temperature=.01, max_iterations=args.max_iterations, time_offsets=10,
                  conditional='time_delta', distance='euclidean', output_dimension=args.current_dimension,
                  device='cuda_if_available' if args.device == 'auto' else args.device, verbose=True)
    model = cebra.CEBRA(**params)
    model.fit(neural, labels)
    model.save(folder / 'model.pt')
    return dict(embedding=model.transform(neural), trial_index=np.repeat(np.arange(n), length),
                direction=labels, time_index=np.tile(np.arange(length), n),
                metadata=dict(parameters=params, temporal_scope='Flattened trials, matching existing notebook; temporal context can cross trial boundaries'))


def extract_hidden(trials, directions, folder, args, seed):
    import numpy as np
    import torch
    from cebra.integrations.sklearn.cebra import _load_cebra_with_sklearn_backend

    device = 'cuda' if args.device in ('auto', 'cuda') and torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(folder / 'model.pt', map_location=device, weights_only=False)
    checkpoint['args']['device'] = device
    checkpoint['state']['device_'] = device
    model = _load_cebra_with_sklearn_backend(checkpoint)
    model.to(device)
    conv = [m for m in model.model_.modules() if isinstance(m, torch.nn.Conv1d)][-1]
    captured = []

    def capture(module, inp):
        x = inp[0].detach().cpu()
        feats = x.unfold(2, module.kernel_size[0], module.stride[0])
        captured.append(feats.permute(0, 2, 1, 3).reshape(-1, feats.shape[1] * feats.shape[3]).numpy())

    n, length, channels = trials.shape
    neural = trials.reshape(-1, channels)
    hook = conv.register_forward_pre_hook(capture)
    try:
        model.transform(neural)
    finally:
        hook.remove()
    return dict(
        latent=np.concatenate(captured, axis=0),
        trial_index=np.repeat(np.arange(n), length),
        direction=np.repeat(directions, length),
        time_index=np.tile(np.arange(length), n),
        inference_device=device,
        layer='input to final Conv1d, flattened across its temporal kernel',
    )


if __name__ == '__main__':
    baseline_cli('cebra', fit, extract_hidden=extract_hidden)
