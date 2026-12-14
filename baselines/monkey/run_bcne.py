"""Monkey BCNE average and all-trial workflows, using Pixi-installed source."""
if __package__:
    from .common import baseline_cli, write_json, export_tables_and_figures
else:
    from common import baseline_cli, write_json, export_tables_and_figures


def source_directory():
    import os
    import sys
    from pathlib import Path
    source = Path(os.environ.get('BCNE_SOURCE_DIR', str(Path(__file__).resolve().parents[1] / '.pixi/sources/BCNE'))).resolve()
    if not (source / 'recursiveBCN_utils.py').is_file():
        raise RuntimeError('BCNE missing: run `pixi run -e bcne bcne-install` in baselines/')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return source


def fit_spatial_map(data, grid):
    """Use the upstream spatial solver while retaining its learned projection."""
    import numpy as np
    source_directory()
    from spatial_pro import createMeshDistance, createInteractionMatrix
    from spatial_OPT import create_space_distributions, gromov_wasserstein_adjusted_norm
    features = data.shape[1]
    if not 1 < features <= grid * grid:
        raise ValueError('Spatial projection requires 2..grid**2 channels')
    interaction = createInteractionMatrix(data, metric='correlation')
    if not np.isfinite(interaction).all():
        raise ValueError('Nonfinite BCNE channel correlations')
    p, q = create_space_distributions(features, features)
    projection = gromov_wasserstein_adjusted_norm(
        np.zeros((features, features)), interaction,
        createMeshDistance(grid, grid)[:features, :features], p, q,
        loss_fun='kl_loss', epsilon=0., max_iter=200) * (grid * grid)
    return apply_spatial_map(data, projection, grid), projection


def apply_spatial_map(data, projection, grid):
    import numpy as np
    data, projection = np.asarray(data), np.asarray(projection)
    if (data.ndim != 2 or projection.ndim != 2 or data.shape[1] != projection.shape[0]
            or grid < 1 or projection.shape[1] > grid * grid
            or not np.isfinite(data).all() or not np.isfinite(projection).all()):
        raise ValueError('Invalid data or saved BCNE spatial projection')
    padded = np.zeros((len(data), grid * grid))
    padded[:, :projection.shape[1]] = data @ projection
    return padded.reshape(len(data), grid, grid).transpose(0, 2, 1)[..., None]


def prepare_trials(trials, directions, branch):
    """Directory preprocessing per direction mean, or per complete individual trial."""
    import numpy as np
    source_directory()
    from temporal_pro import TimeCORR
    if branch not in ('averaged_trials', 'individual_trials'):
        raise ValueError('Unknown BCNE trial branch')
    n, length, channels = trials.shape
    average = branch == 'averaged_trials'
    if average and (n != 8 or not np.array_equal(directions, np.arange(8))):
        raise ValueError('Averaged BCNE requires one trajectory for each direction 0..7')
    order = np.arange(n - 1, -1, -1) if average else np.arange(n)
    prepared, items = [], {}
    for index in order:
        trial = trials[index]
        temporal = TimeCORR(trial, smooth_window=1) @ trial
        selected = np.flatnonzero(temporal.var(0) > 0)[:64] if channels > 64 else np.arange(channels)
        maps, projection = fit_spatial_map(temporal[:, selected], 8)
        # Match upstream construct_neuromap, which leaves the last map zero.
        maps[-1] = 0
        lower, upper = float(maps.min()), float(maps.max())
        if upper <= lower or not np.isfinite(maps).all():
            raise ValueError(f'Invalid BCNE projection for trajectory {index}')
        prepared.append((maps - lower) / (upper - lower))
        items[int(index)] = dict(selected_channels=selected, temporal_channels=np.arange(channels),
                                spatial_projection=projection, bounds=[lower, upper], smooth_window=1)
    state = dict(branch=branch, grid=8, temporal_policy='Recompute TimeCORR per trajectory before channel selection',
                 normalization='per-direction min/max' if average else 'per-trial min/max',
                 input_channels=channels, trajectory_length=length, upstream_final_map_zero=True)
    state['directions' if average else 'trials'] = items
    return (np.concatenate(prepared), np.repeat(order, length),
            np.repeat(directions[order], length), state)


def transform_trials(trials, directions, state, trial_indices=None):
    """Reuse saved trajectory maps/scaling; individual queries identify reference trial slots."""
    import numpy as np
    trials, directions = np.asarray(trials), np.asarray(directions)
    if (trials.ndim != 3 or not len(trials) or trials.shape[1] < 2
            or directions.shape != (len(trials),) or not np.isfinite(trials).all()
            or not np.issubdtype(directions.dtype, np.integer)
            or not np.isin(directions, np.arange(8)).all()
            or state.get('branch') not in ('averaged_trials', 'individual_trials')
            or trials.shape[2] != state.get('input_channels')):
        raise ValueError('Expected finite trials with fitted channel count and one direction (0..7) per trial')
    if state['branch'] == 'individual_trials':
        if trial_indices is None:
            if len(trials) != len(state['trials']):
                raise ValueError('Specify trial_indices to select saved reference trial maps')
            trial_indices = np.arange(len(trials))
        trial_indices = np.asarray(trial_indices)
        if (trial_indices.shape != (len(trials),) or not np.issubdtype(trial_indices.dtype, np.integer)
                or any(int(index) not in state['trials'] for index in trial_indices)):
            raise ValueError('Invalid saved reference trial indices')
    source_directory()
    from temporal_pro import TimeCORR
    output = []
    for index, (trial, direction) in enumerate(zip(trials, directions)):
        item = (state['directions'][int(direction)] if state['branch'] == 'averaged_trials'
                else state['trials'][int(trial_indices[index])])
        selected = trial[:, item['selected_channels']]
        temporal_input = trial[:, item['temporal_channels']]
        if np.count_nonzero(temporal_input.std(0) > 0) < 2:
            raise ValueError('Insufficient varying channels for TimeCORR')
        temporal = TimeCORR(temporal_input, smooth_window=1) @ selected
        maps = apply_spatial_map(temporal, item['spatial_projection'], state['grid'])
        if state.get('upstream_final_map_zero', False):
            maps[-1] = 0
        lower, upper = item['bounds']
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError('Invalid saved BCNE normalization bounds')
        output.append((maps - lower) / (upper - lower))
    return np.concatenate(output)


def create_stable_kl_divergence(batch_size, low_dim=2):
    """The upstream KL objective with distances computed by subtraction."""
    import tensorflow as tf
    if low_dim not in (2, 3):
        raise ValueError('BCNE output dimension must be 2 or 3')

    def KLdivergence(p, y):
        # The Gram-matrix formula can produce negative squared distances in
        # float32. Direct coordinate differences avoid that cancellation.
        distances = tf.square(y[:, None, 0] - y[None, :, 0])
        for axis in range(1, low_dim):
            distances += tf.square(y[:, None, axis] - y[None, :, axis])
        alpha = tf.cast(low_dim - 1, y.dtype)
        q = tf.pow(1 + distances / alpha, -(alpha + 1) / 2)
        q *= 1 - tf.eye(batch_size, dtype=y.dtype)
        q /= tf.reduce_sum(q)
        eps = tf.cast(1e-15, y.dtype)
        q = tf.maximum(q, eps)
        p = tf.cast(p, y.dtype)
        return tf.reduce_sum(p * tf.math.log((p + eps) / (q + eps)))

    return KLdivergence


def fit(trials, directions, folder, args, seed):
    import subprocess
    import joblib
    import numpy as np
    import tensorflow as tf
    source = source_directory()
    from recursiveBCN_utils import create_model, calculate_P, create_kl_divergence
    if args.device == 'cpu':
        tf.config.set_visible_devices([], 'GPU')
    if args.device == 'cuda' and not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('CUDA requested but unavailable')
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.backend.clear_session()
    tf.config.run_functions_eagerly(True)
    tf.random.set_seed(seed)
    n, length, channels = trials.shape
    branch = args.current_branch
    values, trial_ids, labels, preprocessing = prepare_trials(trials, directions, branch)
    batch_size = len(values) if branch == 'averaged_trials' else length
    if batch_size < 31:
        raise ValueError('BCNE requires at least 31 samples per batch for perplexity 30')
    grid = 8
    train = values
    dimension = args.current_dimension
    model = create_model((grid, grid, 1), final_units=dimension)
    loss = (create_stable_kl_divergence(batch_size, dimension) if args.stable_loss
            else create_kl_divergence(batch_size, dimension))
    if args.stable_loss:
        print('BCNE: stable KL enabled; squared distances use direct coordinate differences.', flush=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss=loss)
    history = []
    for stage, layer in enumerate((None, 'Dense1', 'Dense2', 'Dense3')):
        if stage > 0:
            model = tf.keras.models.load_model(checkpoint, custom_objects={'KLdivergence': loss})
        features = train.reshape(len(train), -1) if layer is None else tf.keras.Model(
            model.input, model.get_layer(layer).output).predict(train, verbose=0)
        probabilities = [calculate_P(features[start:start + batch_size], batch_size, 'monkey')
                         for start in range(0, len(train), batch_size)]
        if not all(np.isfinite(p).all() and p.sum() > 0 for p in probabilities):
            raise ValueError('Invalid BCNE affinity probabilities')
        best, waiting = 100, 0
        checkpoint = folder / f'model_stage_{stage + 1}.h5'
        for epoch in range(args.epochs):
            losses = []
            for batch, start in enumerate(range(0, len(train), batch_size)):
                batch_loss = float(model.train_on_batch(train[start:start + batch_size], probabilities[batch]))
                losses.append(batch_loss)
            total_loss = float(np.sum(losses))
            value = total_loss / len(losses)
            history.append(dict(stage=stage, epoch=epoch + 1, loss=value))
            print(f"BCNE stage={stage} epoch={epoch + 1} loss={value:.6g}", flush=True)
            if total_loss < best:
                best, waiting = total_loss, 0
                model.save(checkpoint)
            else:
                waiting += 1
            if waiting >= 20:
                break
    # Match test_monkey: evaluate all four saved best stage models on the input.
    stage_results, additional_exports = {}, []
    export_trial_ids = labels if branch == 'averaged_trials' else trial_ids
    time_index = np.tile(np.arange(length), n)
    for stage in range(1, 5):
        checkpoint = folder / f'model_stage_{stage}.h5'
        if not checkpoint.is_file():
            raise RuntimeError(f'BCNE stage {stage} did not produce a best checkpoint')
        model = tf.keras.models.load_model(checkpoint, compile=False)
        embedding = model.predict(values, verbose=0)
        if embedding.shape != (len(values), dimension) or not np.isfinite(embedding).all():
            raise ValueError(f'Invalid BCNE embedding from stage {stage}')
        stem = f'bcne_stage_{stage}'
        npz_name = f'{stem}_embedding.npz'
        np.savez_compressed(folder / npz_name, embedding=embedding, trial_index=export_trial_ids,
                            direction=labels, time_index=time_index)
        exports = [npz_name, *export_tables_and_figures(
            folder, stem, embedding, export_trial_ids, labels, time_index,
            averaged=branch == 'averaged_trials', time_metadata=dict(bin_width_ms=1, event_bin=100))]
        additional_exports.extend(exports)
        stage_results[f'stage_{stage}'] = dict(model=checkpoint.name, exports=exports)
    model.save(folder / 'model.h5', include_optimizer=False)
    joblib.dump(preprocessing, folder / 'preprocessing.joblib')
    write_json(folder / 'history.json', history)
    return dict(embedding=embedding, trial_index=trial_ids,
                direction=labels, time_index=time_index, additional_exports=additional_exports,
                metadata=dict(parameters=dict(epochs=args.epochs, patience=20, learning_rate=5e-4,
                                              recursion=[None, 'Dense1', 'Dense2', 'Dense3'], batch_size=batch_size,
                                              output_dimension=dimension, early_stopping_initial_loss=100,
                                              early_stopping_monitor='sum of batch losses',
                                              checkpoint_restore='before next stage and final export',
                                              final_model='best checkpoint of stage 3',
                                              execution_mode='global eager',
                                              loss_mask='tensor' if args.stable_loss else 'original per-call variable',
                                              input_dtype=str(trials.dtype), prepared_dtype=str(values.dtype),
                                              affinity_dtype=str(probabilities[0].dtype)),
                              stage_results=stage_results,
                              preprocessing=dict(grid=grid, normalization=preprocessing.get('normalization', 'global quantiles'),
                                                 temporal_policy=preprocessing['temporal_policy']), source_revision=subprocess.check_output(
                                  ['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()))


def extract_hidden(trials, directions, folder, args, seed):
    import joblib
    import numpy as np
    import tensorflow as tf

    if args.device == 'cpu':
        tf.config.set_visible_devices([], 'GPU')
    source_directory()
    state = joblib.load(folder / 'preprocessing.joblib')
    maps = transform_trials(trials, directions, state)
    model = tf.keras.models.load_model(str(folder / 'model.h5'), compile=False)
    extractor = tf.keras.Model(model.input, model.get_layer('output').input)
    hidden = np.asarray(extractor.predict(maps, batch_size=600, verbose=0))
    n, length, _ = trials.shape
    return dict(
        latent=hidden,
        trial_index=np.repeat(np.arange(n), length),
        direction=np.repeat(directions, length),
        time_index=np.tile(np.arange(length), n),
        inference_device='cuda' if tf.config.get_visible_devices('GPU') else 'cpu',
        layer='input to final output Dense projection',
    )


if __name__ == '__main__':
    baseline_cli('bcne', fit, extract_hidden=extract_hidden)
