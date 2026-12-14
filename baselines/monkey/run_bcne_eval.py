#!/usr/bin/env python3
"""BCNE unseen-trial evaluation variant with frozen training-only preprocessing.

Run in the BCNE Pixi environment. Only fit/export happens here; use the GeoTrinity
environment's `monkey_analysis/run_plot_calc.py eval --methods all` for shared metrics.
"""
if __package__:
    from .common import heldout_cli, sha256, write_json
    from .run_bcne import source_directory, fit_spatial_map, apply_spatial_map, create_stable_kl_divergence
else:
    from common import heldout_cli, sha256, write_json
    from run_bcne import source_directory, fit_spatial_map, apply_spatial_map, create_stable_kl_divergence


def fit_preprocessing(trials):
    """Learn one temporal operator, channel selection, spatial map and scale."""
    import numpy as np
    source_directory()
    from temporal_pro import TimeCORR

    trials = np.asarray(trials)
    if (trials.ndim != 3 or not len(trials) or trials.shape[1] != 600
            or trials.shape[2] < 2 or not np.isfinite(trials).all()):
        raise ValueError('Training input must be finite (trials,600,neurons)')
    operator = np.zeros((600, 600), dtype=np.float64)
    for index, trial in enumerate(trials):
        temporal = np.asarray(TimeCORR(trial, smooth_window=1), dtype=np.float64)
        if temporal.shape != operator.shape or not np.isfinite(temporal).all():
            raise ValueError(f'Invalid training TimeCORR operator for trial {index}')
        operator += temporal / len(trials)
    transformed = np.matmul(operator, trials)
    if not np.isfinite(transformed).all():
        raise ValueError('Nonfinite temporally transformed training data')
    selected = np.flatnonzero(transformed.reshape(-1, trials.shape[2]).var(0) > 0)[:64]
    if len(selected) < 2:
        raise ValueError('BCNE requires at least two varying training channels')
    maps, projection = fit_spatial_map(transformed[..., selected].reshape(-1, len(selected)), 8)
    maps = maps.reshape(len(trials), 600, 8, 8, 1)
    maps[:, -1] = 0  # Preserve upstream's final-map-zero convention in both splits.
    lower, upper = float(maps.min()), float(maps.max())
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError('Invalid training spatial map or global normalization range')
    state = dict(schema_version=1, variant='frozen_training_preprocessing', grid=8,
                 trajectory_length=600, input_channels=trials.shape[2],
                 temporal_operator=operator, selected_channels=selected,
                 spatial_projection=projection, bounds=[lower, upper],
                 upstream_final_map_zero=True, clip=False)
    values = ((maps-lower)/(upper-lower)).astype(np.float32).reshape(-1, 8, 8, 1)
    if not np.isfinite(values).all():
        raise ValueError('Training maps overflow float32')
    return values, state


def transform_preprocessing(trials, state):
    """Apply saved training state to new whole trials, without labels or fitting."""
    import numpy as np
    trials = np.asarray(trials)
    if (trials.ndim != 3 or not len(trials)
            or trials.shape[1:] != (state['trajectory_length'], state['input_channels'])
            or not np.isfinite(trials).all()):
        raise ValueError('New trials must match fitted temporal length and neural channels')
    temporal = np.matmul(state['temporal_operator'], trials[..., state['selected_channels']])
    maps = apply_spatial_map(temporal.reshape(-1, len(state['selected_channels'])),
                             state['spatial_projection'], state['grid'])
    maps = maps.reshape(len(trials), 600, 8, 8, 1)
    if state['upstream_final_map_zero']:
        maps[:, -1] = 0
    lower, upper = state['bounds']
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError('Invalid saved normalization bounds')
    # Do not clip held-out values to the training range or recompute test bounds.
    values = ((maps-lower)/(upper-lower)).astype(np.float32).reshape(-1, 8, 8, 1)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite maps after fixed preprocessing')
    return values


def fit(train, directions, test, folder, args, seed):
    import joblib
    import numpy as np
    import tensorflow as tf
    source = source_directory()
    from recursiveBCN_utils import create_model, calculate_P

    if args.device == 'cpu':
        tf.config.set_visible_devices([], 'GPU')
    devices = tf.config.list_physical_devices('GPU')
    if args.device == 'cuda' and not devices:
        raise RuntimeError('CUDA requested but unavailable')
    for gpu in tf.config.get_visible_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.backend.clear_session()
    tf.config.run_functions_eagerly(True)
    tf.random.set_seed(seed)
    values, preprocessing = fit_preprocessing(train)
    joblib.dump(preprocessing, folder/'preprocessing.joblib')
    batch_size = 600
    loss = create_stable_kl_divergence(batch_size, low_dim=2)
    model = create_model((8, 8, 1), final_units=2)
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss=loss)
    history = []
    for stage, layer in enumerate((None, 'Dense1', 'Dense2', 'Dense3'), start=1):
        if stage > 1:
            model = tf.keras.models.load_model(str(checkpoint), custom_objects={'KLdivergence': loss})
        features = (values.reshape(len(values), -1) if layer is None else tf.keras.Model(
            model.input, model.get_layer(layer).output).predict(values, batch_size=batch_size, verbose=0))
        probabilities = [calculate_P(features[start:start+batch_size], batch_size, 'monkey')
                         for start in range(0, len(values), batch_size)]
        if not all(np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0 for p in probabilities):
            raise ValueError(f'Invalid training affinity probabilities in stage {stage}')
        best, waiting = float('inf'), 0
        checkpoint = folder/f'model_stage_{stage}.h5'
        for epoch in range(args.epochs):
            losses = [float(model.train_on_batch(values[start:start+batch_size], probabilities[batch]))
                      for batch, start in enumerate(range(0, len(values), batch_size))]
            total = float(np.sum(losses))
            if not np.isfinite(total):
                raise ValueError(f'Nonfinite BCNE training loss, stage {stage}, epoch {epoch+1}')
            history.append(dict(stage=stage, epoch=epoch+1, loss=total/len(losses), summed_loss=total))
            print(f'BCNE eval stage={stage} epoch={epoch+1} loss={total/len(losses):.6g}', flush=True)
            if total < best:
                best, waiting = total, 0
                model.save(str(checkpoint))
            else:
                waiting += 1
            if waiting >= 20:
                break
        write_json(folder/'history.json', history)
        if not checkpoint.is_file():
            raise RuntimeError(f'No finite training checkpoint for stage {stage}')

    # Stage four is fixed a priori. Held-out data are first transformed here.
    model = tf.keras.models.load_model(str(checkpoint), compile=False)
    extractor = tf.keras.Model(model.input, [model.get_layer('output').input, model.output])
    grid = np.arange(10, 571, 20)

    def predict(maps, count):
        hidden, z = extractor.predict(maps, batch_size=batch_size, verbose=0)
        hidden, z = np.asarray(hidden), np.asarray(z)
        if z.shape != (count*600, 2) or not np.isfinite(z).all() or not np.isfinite(hidden).all():
            raise ValueError('Invalid 2D or hidden BCNE predictions')
        return z.reshape(count, 600, 2)[:, grid], hidden.reshape(count, 600, -1)[:, grid]

    training_embedding, training_latent = predict(values, len(train))
    testing_embedding, testing_latent = predict(transform_preprocessing(test, preprocessing), len(test))
    sources = {name: sha256(source/name) for name in (
        'recursiveBCN_utils.py', 'temporal_pro.py', 'spatial_pro.py', 'spatial_OPT.py')}
    write_json(folder/'bcne_source.json', dict(path=str(source), files_sha256=sources))
    return dict(train=training_embedding, test=testing_embedding,
                train_latent=training_latent, test_latent=testing_latent, metadata=dict(
        protocol_variant='BCNE with frozen training-only preprocessing; differs from per-trial adaptive full-data runner',
        temporal_policy='mean TimeCORR(smooth_window=1) of training trials; frozen 600x600 operator',
        spatial_policy='one 8x8 projection fitted to all temporally transformed training samples',
        selected_channels=preprocessing['selected_channels'].tolist(),
        normalization='global training min/max; fixed for test; no clipping',
        upstream_final_map_zero=True, supervision='none', device='cuda' if tf.config.get_visible_devices('GPU') else 'cpu',
        parameters=dict(epochs=args.epochs, patience=20, learning_rate=5e-4, batch_size=batch_size,
                        recursion=[None, 'Dense1', 'Dense2', 'Dense3'], output_dimension=2,
                        early_stopping_initial_loss='infinity', monitor='summed training batch loss',
                        loss='stable KL with direct squared coordinate differences', selected_stage=4),
        source_files_sha256=sources,
        test_context='offline whole trial; fixed temporal operator, spatial projection, scaling and CNN'))


if __name__ == '__main__':
    heldout_cli('bcne', fit)
