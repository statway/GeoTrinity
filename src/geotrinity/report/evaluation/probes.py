from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

from ..export import PrintLogger
from .geometry import evaluate_target_distances
from .metrics import _fit_with_convergence_report


def _import_threadpool_limits():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits
    except ModuleNotFoundError as error:
        if error.name != 'threadpoolctl':
            raise
        raise ModuleNotFoundError(
            "Latent classification evaluation requires threadpoolctl. "
            "Install it with `python -m pip install threadpoolctl`, "
            "or install GeoTrinity with the evaluation extra: `python -m pip install -e '.[evaluation]'`."
        ) from error


def evaluate_latent_classification(train_latent, train_labels, test_latent, test_labels,
                                   random_state=123, *, mlp_seeds=(123, 456, 789),
                                   max_epochs=500, patience=30, full_train=False,
                                   linear_C=1.0, mlp_backend='sklearn', mlp_device='auto',
                                   mlp_batch_size=1024, logger=None):
    """Frozen probes: validation-selected linear/MLP on raw and scaled latents.

    Validation is held out from probe fitting, not from encoder training.
    Test labels are used only to score the selected models. Returns JSON-ready
    metrics and aligned prediction/split arrays for NPZ persistence.
    full_train=True uses fixed parameters and all training samples, without
    validation selection; an empty mlp_seeds tuple then requests linear only.
    """
    import copy
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    threadpool_limits = _import_threadpool_limits()
    active_logger = PrintLogger() if logger is None else logger

    def array(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    x, xt = array(train_latent), array(test_latent)
    x, xt = x.reshape(len(x), -1), xt.reshape(len(xt), -1)
    y, yt = array(train_labels).ravel(), array(test_labels).ravel()
    if len(x) != len(y) or len(xt) != len(yt) or x.shape[1] != xt.shape[1]:
        raise ValueError('Latent shapes and label counts must match.')
    if not np.isfinite(x).all() or not np.isfinite(xt).all():
        raise ValueError('Latents must be finite.')
    if full_train:
        if max_epochs < 1 or not np.isfinite(linear_C) or linear_C <= 0:
            raise ValueError('Positive epoch budget and finite positive linear_C are required.')
        return _evaluate_full_train_probes(x, y, xt, yt, random_state,
                                           mlp_seeds, max_epochs, linear_C,
                                           mlp_backend, mlp_device, mlp_batch_size,
                                           logger=active_logger)
    if mlp_backend != 'sklearn':
        raise ValueError('The torch backend requires full_train=True.')
    if max_epochs < 1 or patience < 1 or not mlp_seeds:
        raise ValueError('Positive epoch/patience budgets and MLP seeds are required.')
    fit, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y,
                                random_state=random_state)
    classes = np.unique(y)
    metrics = {'protocol': {
        'version': 1, 'hidden_dim': 128, 'split_seed': random_state,
        'mlp_seeds': list(mlp_seeds), 'fit_samples': len(fit), 'validation_samples': len(val),
        'test_samples': len(yt), 'max_epochs': max_epochs, 'patience': patience,
        'min_delta': 1e-4, 'linear_C': [.01, .1, 1, 10],
        'mlp_solver': 'adam', 'mlp_activation': 'relu',
        'mlp_learning_rate_init': .001, 'mlp_alpha': .0001,
        'mlp_batch_size': min(200, len(fit)),
        'linear_max_iter': 2000, 'linear_tol': 1e-5,
        'selection': 'validation log loss; no refitting on validation samples',
        'scaler_fit': 'probe fit subset only',
        'scope': 'Frozen encoder; validation held out only from probe fitting.',
    }}
    arrays = {'fit_indices': fit, 'validation_indices': val, 'test_labels': yt}

    def score(model, test, key):
        pred = model.predict(test)
        arrays[key] = pred
        return {'accuracy': float(accuracy_score(yt, pred)),
                'macro_f1': float(f1_score(yt, pred, average='macro', zero_division=0))}

    with threadpool_limits(limits=1):
        for scale in ('raw', 'scaled'):
            train, test = x, xt
            if scale == 'scaled':
                scaler = StandardScaler().fit(x[fit])
                train, test = scaler.transform(x), scaler.transform(xt)
                arrays['scaler_mean'], arrays['scaler_scale'] = scaler.mean_, scaler.scale_
            xf, xv = train[fit], train[val]
            best_loss, best_model, best_c = float('inf'), None, None
            trials = []
            for c in (.01, .1, 1, 10):
                model = LogisticRegression(C=c, max_iter=2000, tol=1e-5, random_state=random_state)
                model.fit(xf, y[fit])
                loss = float(log_loss(y[val], model.predict_proba(xv), labels=classes))
                trials.append({'C': c, 'validation_loss': loss,
                               'iterations': int(model.n_iter_.max())})
                if loss < best_loss:
                    best_loss, best_model, best_c = loss, model, c
            linear = score(best_model, test, f'{scale}_linear')
            linear.update(selected_C=best_c, validation_loss=best_loss, candidates=trials)
            metrics[scale] = {'linear': linear, 'mlp': {}}
            for seed in mlp_seeds:
                model = MLPClassifier(hidden_layer_sizes=(128,), batch_size=min(200, len(fit)),
                                      learning_rate_init=.001, alpha=.0001, random_state=seed)
                best_loss, best_model, best_epoch, stale = float('inf'), None, 0, 0
                for epoch in range(1, max_epochs + 1):
                    model.partial_fit(xf, y[fit], classes=classes)
                    loss = float(log_loss(y[val], model.predict_proba(xv), labels=classes))
                    if loss < best_loss - 1e-4:
                        best_loss, best_model, best_epoch, stale = loss, copy.deepcopy(model), epoch, 0
                    else:
                        stale += 1
                    if epoch % 50 == 0:
                        active_logger.info(f'{scale} MLP seed={seed} epoch={epoch}, validation_loss={loss:.6f}')
                    if stale >= patience:
                        break
                result = score(best_model, test, f'{scale}_mlp_{seed}')
                result.update(hidden_dim=128, best_epoch=best_epoch, iterations=epoch,
                              reached_max_iter=epoch == max_epochs, validation_loss=best_loss)
                metrics[scale]['mlp'][str(seed)] = result
            metrics[scale]['mlp_mean_accuracy'] = float(np.mean([
                r['accuracy'] for r in metrics[scale]['mlp'].values()]))
    return metrics, arrays


def _evaluate_full_train_probes(x, y, xt, yt, random_state, mlp_seeds,
                                max_epochs, linear_C, mlp_backend='sklearn',
                                mlp_device='auto', mlp_batch_size=1024,
                                *, logger=None):
    """Fit fixed linear/MLP probes on all train rows; score official test rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    import sklearn
    threadpool_limits = _import_threadpool_limits()
    active_logger = PrintLogger() if logger is None else logger

    if mlp_backend not in ('sklearn', 'torch'):
        raise ValueError('mlp_backend must be sklearn or torch.')
    if mlp_batch_size < 1:
        raise ValueError('mlp_batch_size must be positive.')
    metrics = {'protocol': {
        'version': 4, 'random_state': random_state, 'sklearn_version': sklearn.__version__,
        'fit_samples': len(y), 'validation_samples': 0, 'test_samples': len(yt),
        'linear_C': linear_C, 'linear_max_iter': 2000, 'linear_tol': 1e-5,
        'hidden_dim': 128, 'mlp_seeds': list(mlp_seeds), 'max_epochs': max_epochs,
        'mlp_solver': 'adam', 'mlp_activation': 'relu',
        'mlp_learning_rate_init': .001, 'mlp_alpha': .0001,
        'mlp_batch_size': min(200 if mlp_backend == 'sklearn' else mlp_batch_size, len(y)),
        'mlp_backend': mlp_backend, 'mlp_early_stopping': False,
        'mlp_tol': 1e-4, 'mlp_n_iter_no_change': 10,
        'selection': 'Fixed parameters; no validation or test-based selection',
        'scaler_fit': 'All training samples only',
        'scope': 'Frozen encoder; all training embeddings used for probe fitting.',
    }}
    arrays = {'fit_indices': np.arange(len(y)),
              'validation_indices': np.empty(0, dtype=np.int64), 'test_labels': yt}

    def score(model, test, key):
        predictions = model.predict(test)
        arrays[key] = predictions
        return {'accuracy': float(accuracy_score(yt, predictions)),
                'macro_f1': float(f1_score(yt, predictions, average='macro', zero_division=0)),
                'iterations': int(np.max(model.n_iter_))}

    with threadpool_limits(limits=1):
        for scale in ('raw', 'scaled'):
            train, test = x, xt
            if scale == 'scaled':
                scaler = StandardScaler().fit(x)
                train, test = scaler.transform(x), scaler.transform(xt)
                arrays['scaler_mean'], arrays['scaler_scale'] = scaler.mean_, scaler.scale_
            linear = LogisticRegression(C=linear_C, max_iter=2000, tol=1e-5,
                                        random_state=random_state)
            convergence = _fit_with_convergence_report(linear, train, y)
            result = score(linear, test, f'{scale}_linear')
            result.update(convergence)
            result['C'] = linear_C
            metrics[scale] = {'linear': result, 'mlp': {}}
            for seed in mlp_seeds:
                active_logger.info(f'Evaluating Label Accuracy: {scale} MLP, backend={mlp_backend}, seed={seed}')
                if mlp_backend == 'torch':
                    result, predictions = evaluate_latent_mlp_torch(
                        train, y, test, yt, random_state=seed, device=mlp_device,
                        batch_size=mlp_batch_size, max_epochs=max_epochs,
                        logger=active_logger)
                    arrays[f'{scale}_mlp_{seed}'] = predictions
                else:
                    model = MLPClassifier(hidden_layer_sizes=(128,), batch_size=min(200, len(y)),
                                          learning_rate_init=.001, alpha=.0001, random_state=seed,
                                          max_iter=max_epochs, early_stopping=False)
                    convergence = _fit_with_convergence_report(model, train, y)
                    result = score(model, test, f'{scale}_mlp_{seed}')
                    result.update(convergence)
                    result.update(hidden_dim=128, reached_max_iter=model.n_iter_ >= max_epochs,
                                  backend='sklearn', device='cpu')
                metrics[scale]['mlp'][str(seed)] = result
            if mlp_seeds:
                metrics[scale]['mlp_mean_accuracy'] = float(np.mean([
                    result['accuracy'] for result in metrics[scale]['mlp'].values()]))
    return metrics, arrays


def evaluate_latent_mlp_torch(train_latent, train_labels, test_latent, test_labels,
                              random_state=123, *, device='auto', batch_size=1024,
                              max_epochs=500, tol=1e-4, n_iter_no_change=10,
                              logger=None):
    """Fit a 128-unit ReLU probe on all train rows, using train-loss stopping only.

    Features reside on the selected device; no test data is used during fitting.
    This is a distinct evaluation backend, not numerically equivalent to sklearn.
    An integer seed isolates RNG state; None advances the caller's random stream.
    """
    from time import perf_counter
    from sklearn.metrics import f1_score
    from ...utils.dataloader import isolated_random_state
    active_logger = PrintLogger() if logger is None else logger

    def array(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    x, xt = array(train_latent), array(test_latent)
    if not len(x) or not len(xt):
        raise ValueError('Train and test embeddings must be nonempty.')
    x = np.asarray(x, dtype=np.float32).reshape(len(x), -1)
    xt = np.asarray(xt, dtype=np.float32).reshape(len(xt), -1)
    y, yt = array(train_labels).ravel(), array(test_labels).ravel()
    if len(x) != len(y) or len(xt) != len(yt) or x.shape[1] != xt.shape[1]:
        raise ValueError('Latent shapes and label counts must match.')
    if not np.isfinite(x).all() or not np.isfinite(xt).all():
        raise ValueError('Latents must be finite.')
    if batch_size < 1 or max_epochs < 1 or n_iter_no_change < 1 or not np.isfinite(tol) or tol < 0:
        raise ValueError('Positive training budgets and finite nonnegative tol are required.')
    classes, encoded_y = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError('MLP requires at least two training classes.')
    resolved = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                            if device == 'auto' else device)
    if resolved.type not in ('cpu', 'cuda'):
        raise ValueError('MLP device must be cpu, cuda or auto.')
    if resolved.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested for MLP evaluation but is unavailable.')
    batch_size = min(batch_size, len(x))
    active_logger.info(f'Torch MLP: device={resolved}, samples={len(x)}, batch_size={batch_size}, max_epochs={max_epochs}')
    if resolved.type == 'cuda':
        torch.cuda.init()
    with isolated_random_state(random_state):
        model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
                                    torch.nn.Linear(128, len(classes))).to(resolved)
        for layer in (model[0], model[2]):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8)
        features = torch.as_tensor(np.ascontiguousarray(x), device=resolved)
        targets = torch.as_tensor(encoded_y, dtype=torch.long, device=resolved)
        if resolved.type == 'cuda':
            torch.cuda.synchronize(resolved)
        started = perf_counter()
        best_loss, stale = float('inf'), 0
        stopped = False
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(len(x), device=resolved)
            total_loss = torch.zeros((), device=resolved)
            for indices in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                logits = model(features[indices])
                loss = torch.nn.functional.cross_entropy(logits, targets[indices])
                # Match the declared sklearn-style alpha penalty, excluding biases.
                penalty = model[0].weight.square().sum() + model[2].weight.square().sum()
                loss = loss + .0001 * penalty / (2 * len(indices))
                loss.backward()
                optimizer.step()
                total_loss += loss.detach() * len(indices)
            train_loss = float((total_loss / len(x)).item())
            if not np.isfinite(train_loss):
                raise RuntimeError('Non-finite Torch MLP training loss.')
            stale = stale + 1 if train_loss > best_loss - tol else 0
            best_loss = min(best_loss, train_loss)
            if epoch == 1 or epoch % 100 == 0 or epoch == max_epochs:
                active_logger.info(f'Torch MLP epoch={epoch}/{max_epochs}, train_loss={train_loss:.6f}')
            if stale >= n_iter_no_change:
                stopped = True
                break
        if resolved.type == 'cuda':
            torch.cuda.synchronize(resolved)
        seconds = perf_counter() - started
        model.eval()
        with torch.inference_mode():
            predictions = np.concatenate([
                model(torch.as_tensor(np.ascontiguousarray(batch), device=resolved)).argmax(1).cpu().numpy()
                for batch in np.array_split(xt, max(1, (len(xt) + batch_size - 1) // batch_size))
            ])
        predictions = classes[predictions]
    result = {
        'accuracy': float(accuracy_score(yt, predictions)),
        'macro_f1': float(f1_score(yt, predictions, average='macro', zero_division=0)),
        'backend': 'torch', 'device': str(resolved), 'torch_version': str(torch.__version__),
        'hidden_dim': 128, 'iterations': epoch, 'fit_seconds': seconds,
        'converged': stopped, 'convergence_warnings': ([] if stopped else ['Maximum epoch budget reached']),
        'reached_max_iter': epoch == max_epochs, 'final_train_loss': train_loss,
        'protocol': {'max_epochs': max_epochs, 'batch_size': batch_size, 'random_state': random_state,
                     'learning_rate': .001, 'alpha': .0001, 'optimizer': 'Adam',
                     'initialization': 'Xavier uniform weights; zero biases',
                     'stopping': 'Training objective only; no validation or test selection',
                     'tol': tol, 'n_iter_no_change': n_iter_no_change,
                     'fit_samples': len(y), 'test_samples': len(yt)},
    }
    active_logger.info(f'Torch MLP finished: epochs={epoch}, fit_seconds={seconds:.2f}, accuracy={result["accuracy"]:.6f}')
    return result, predictions


def save_mlp_backend_results(output, classification, arrays):
    """Preserve backend-specific metrics and predictions when changing backends."""
    from pathlib import Path
    import json
    output = Path(output)
    backend = classification['protocol']['mlp_backend']
    (output / f'mlp_{backend}.json').write_text(json.dumps(classification, indent=2), encoding='utf-8')
    np.savez_compressed(output / f'mlp_{backend}_predictions.npz',
                        **{key: value for key, value in arrays.items()
                           if '_mlp_' in key or key == 'test_labels'})


def evaluate_latent_mlp_classifier(train_latent, train_labels, test_latent, test_labels,
                                   random_state=123):
    """Fit a standard MLP probe on frozen training embeddings only."""
    from sklearn.metrics import f1_score
    from time import perf_counter
    clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500,
                        random_state=random_state)
    started = perf_counter()
    convergence = _fit_with_convergence_report(clf, np.asarray(train_latent), np.asarray(train_labels).ravel())
    seconds = perf_counter()-started
    predictions = clf.predict(np.asarray(test_latent))
    return {'accuracy': float(accuracy_score(test_labels, predictions)),
            'macro_f1': float(f1_score(test_labels, predictions, average='macro')),
            'fit_seconds': seconds, 'iterations': int(clf.n_iter_),
            **convergence, 'hidden_dim': 128, 'max_iter': 500}, predictions


def evaluate_unseen_classes(test_labels, predictions, encoder_train_labels):
    """Requires actual encoder training labels, not probe training labels.

    Probe training may include held-out classes, as in the Wormhole protocol.
    """
    labels = np.asarray(test_labels).ravel()
    unseen = ~np.isin(labels, np.unique(encoder_train_labels))
    if not unseen.any():
        return {'status': 'not_applicable', 'reason': 'Encoder training contains all test classes.'}
    return {'status': 'ok', 'classes': np.unique(labels[unseen]).tolist(),
            'samples': int(unseen.sum()),
            'accuracy': float(accuracy_score(labels[unseen], np.asarray(predictions)[unseen]))}


def evaluate_saved_downstream(shared, directory, random_state=123):
    """Evaluate saved encodings; explicitly mark experiments requiring new artifacts."""
    import json
    from pathlib import Path
    shared, directory = Path(shared), Path(directory)
    with np.load(shared/'data.npz') as data, np.load(directory/'generated.npz') as generated:
        mlp, predictions = evaluate_latent_mlp_classifier(
            generated['train_latent'], data['train_labels'],
            generated['test_latent'], data['test_labels'], random_state)
        result = {'frozen_mlp': mlp}
        target = shared/'test_diffusion_probabilities.npy'
        result['test_target_distance'] = (
            evaluate_target_distances(
                generated['test_latent'], np.load(target),
                random_state=random_state, reference_is_probabilities=True,
            )
            if target.exists() else {'status': 'missing', 'reason':
                'Need test_diffusion_probabilities.npy from the training-fitted diffusion extension; do not refit on test.'})
        provenance = directory/'encoder_train_labels.npy'
        result['unseen_classes'] = (
            evaluate_unseen_classes(data['test_labels'], predictions, np.load(provenance))
            if provenance.exists() else {'status': 'missing', 'reason':
                'Requires a class-held-out encoder experiment and its encoder_train_labels.npy.'})
        if 'paths' in generated.files:
            result['fixed_interpolation'] = {'pairs': data['pairs'].tolist(),
                'path_shape': list(generated['paths'].shape),
                'source': str(directory/'generated.npz'),
                'scope': 'Preselected test endpoint pairs; rendered by the figure script.'}
    runtime = directory/'runtime.json'
    result['efficiency'] = json.loads(runtime.read_text()) if runtime.exists() else {'status': 'missing'}
    result['efficiency']['scope'] = 'Saved training timing; excludes unrecorded preprocessing and inference.'
    return result
