#!/usr/bin/env python3
"""Direction-supervised CEBRA with trial-local context; export held-out 2D embeddings."""
if __package__:
    from .common import heldout_cli
else:
    from common import heldout_cli


def fit(train, directions, test, folder, args, seed):
    import cebra.data
    import cebra.models
    import cebra.solver
    import numpy as np
    import torch
    from cebra.integrations.sklearn.dataset import SklearnDataset
    from cebra.models.criterions import FixedEuclideanInfoNCE

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    architecture = 'offset10-model-mse'
    params = dict(num_neurons=train.shape[2], num_units=32, num_output=2)
    model = cebra.models.init(architecture, **params).to(device)
    offset = model.get_offset()
    window_length = offset.left + offset.right
    left = (window_length-1)//2
    right = window_length-left

    class TrialDataset(SklearnDataset):
        """Clamp receptive fields at each trial edge, never at concatenated edges."""

        def __getitem__(self, index):
            index = torch.as_tensor(index, device=self.device, dtype=torch.long)
            start = (index // 600) * 600
            expanded = index[:, None] + torch.arange(-left, right,
                                                       device=self.device)[None, :]
            expanded = torch.maximum(start[:, None], torch.minimum(expanded, start[:, None]+599))
            return self.neural[expanded].transpose(2, 1)

    dataset = TrialDataset(train.reshape(-1, train.shape[2]),
                           (np.repeat(directions, 600),), device=device)
    dataset.configure_for(model)
    # DiscreteDataLoader is CEBRA's direction-conditioned sampler: positives can
    # share direction across training trials; it makes no cross-trial time pairs.
    loader = cebra.data.DiscreteDataLoader(dataset=dataset, num_steps=args.max_iterations,
                                         batch_size=args.batch_size)
    criterion = FixedEuclideanInfoNCE(temperature=.01).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    solver = cebra.solver.SingleSessionSolver(model=model, criterion=criterion,
                                             optimizer=optimizer).to(device)
    solver.fit(loader)
    torch.save(dict(architecture=architecture, parameters=params, state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(), seed=seed,
                    offset=dict(left=left, right=right),
                    anchor='original lower-center sample index'), folder/'model.pt')
    model.eval()

    def transform(trials):
        outputs = []
        # Use exactly the training receptive field convention at inference.
        grid = np.arange(10, 571, 20)
        indices = np.clip(grid[:, None]+np.arange(-left, right)[None, :], 0, 599)
        with torch.no_grad():
            for trial in trials:
                windows = torch.as_tensor(trial[indices], dtype=torch.float32, device=device).transpose(2, 1)
                z = model(windows)
                if z.ndim == 3 and z.shape[-1] == 1:
                    z = z.squeeze(-1)
                outputs.append(z.cpu().numpy())
        return np.stack(outputs)

    return dict(train=transform(train), test=transform(test), metadata=dict(
        architecture=architecture, parameters=params, device=device, learning_rate=5e-5,
        temperature=.01, iterations=args.max_iterations, batch_size=args.batch_size,
        sampler='CEBRA DiscreteDataLoader; training direction supervision only',
        temporal_scope='600-bin trial-local receptive fields with edge replication',
        anchor=dict(convention='original lower-center sample index', left=left, right=right),
        preprocessing='raw float32; no learned scaling; no test-label input',
        checkpoint='PyTorch state dictionary, reconstructed with cebra.models.init; not sklearn CEBRA.load'))


if __name__ == '__main__':
    heldout_cli('cebra', fit)
