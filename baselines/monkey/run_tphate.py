"""Monkey T-PHATE: direction-averaged trials only, preserving 1 ms bins."""
if __package__:
    from .common import baseline_cli, write_json
else:
    from common import baseline_cli, write_json


def fit(trials, directions, folder, args, seed):
    if args.current_branch != 'averaged_trials':
        raise ValueError('T-PHATE only supports averaged_trials in this workflow')
    import joblib
    import numpy as np
    import tphate
    n, length, channels = trials.shape
    samples = n * length
    if samples < 12:
        raise ValueError('T-PHATE requires at least 12 samples with knn=10')
    if samples * samples > np.iinfo(np.int32).max:
        raise ValueError('T-PHATE auto-t full SVD exceeds the 32-bit index limit; reduce the number of input samples')
    print(f'T-PHATE: {samples} samples, bin=1 ms; one dense float64 matrix '
          f'= {samples * samples * 8 / 1024**3:.2f} GiB; multiple matrices are needed.', flush=True)
    params = dict(n_components=args.current_dimension, knn=10, decay=40, t='auto', n_landmark=None,
                  n_pca=min(100, channels), mds='metric', mds_solver='sgd', n_jobs=-1,
                  random_state=seed, smooth_window=1, verbose=1)
    model = tphate.TPHATE(**params)
    xy = model.fit_transform(trials.reshape(-1, channels).astype(np.float64))
    joblib.dump(model, folder / 'model.joblib')
    return dict(embedding=xy, trial_index=np.repeat(np.arange(n), length),
                direction=np.repeat(directions, length),
                time_index=np.tile(np.arange(length), n),
                metadata=dict(parameters=params, bin_ms=1,
                              temporal_scope='Concatenated trajectories; autocorrelation includes trial/direction boundaries'))


if __name__ == '__main__':
    baseline_cli('tphate', fit)
