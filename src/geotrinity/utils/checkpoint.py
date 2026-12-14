"""Checkpoint serialization, integrity validation, and state restoration."""
from __future__ import annotations

import ctypes
import hashlib
import os
import pickle
import tempfile
import types
from copy import copy
from typing import Any

import torch
from torch import Tensor

from .parametric import LatentProjectionMLP, resolve_hidden_dims, validate_parametric_config
from .dataloader import isolated_random_state
from .landmarks import parse_landmarks_config

CHECKPOINT_TENSOR_FIELDS = (
    'centroids', 'cluster_labels', 'sample_sigmas', 'landmark_sigmas', 'R_c', 'R', 'm_sc',
    'Y_diffusion', 'Y_latent', 'latent_layout_reference',
    'pca_mean', 'pca_components', 'kernel', 'kernel_features',
)

CHECKPOINT_LAYOUT_FIELDS = (
    'diffusion_layouts', 'latent_layouts', '_latent_layout_states',
    '_latent_layout_multi', '_latent_umap_model',
    '_latent_label_source', '_latent_label_metadata',
)


def move_nested_tensors_to_cpu(value: Any) -> Any:
    """Recursively detach and move Tensor values inside checkpoints to CPU."""
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: move_nested_tensors_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [move_nested_tensors_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_nested_tensors_to_cpu(item) for item in value)
    return value


def move_nested_tensors_to_device(value: Any, device: torch.device | str) -> Any:
    """Recursively move Tensor values inside nested containers to ``device``."""
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_nested_tensors_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_nested_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_nested_tensors_to_device(item, device) for item in value)
    return value


def training_data_fingerprint(train_data: Tensor) -> tuple[tuple[int, ...], str, str]:
    data = train_data.detach().cpu().contiguous()
    # The tensor owns this CPU buffer for the duration of hashing; no copy
    # or serialization header is needed, preserving existing checkpoint IDs.
    raw_bytes = (ctypes.c_ubyte * (data.numel() * data.element_size())).from_address(data.data_ptr())
    return (tuple(data.shape), str(data.dtype),
            hashlib.sha256(memoryview(raw_bytes)).hexdigest())


def save_checkpoint(
    trainer: Any,
    path: str,
    *,
    artifacts: dict[str, Any] | None = None,
    stage: str | None = None,
) -> None:
    """Save model state and optional result artifacts in one atomic checkpoint."""
    if trainer.kernel is not None:
        trainer._validate_fitted_diffusion(trainer.config)
    checkpoint: dict[str, Any] = {
        "config": trainer.config,
        "checkpoint_architecture": "independent-encoder-v1",
        "resolved_diffusion_t": getattr(trainer, "resolved_diffusion_t", None),
    }
    checkpoint['training_sequence_fingerprint'] = training_data_fingerprint(trainer.train_data)

    if trainer.transformer_model is not None:
        if trainer.transformer_config is None:
            raise RuntimeError("Cannot save Transformer without its construction config.")
        checkpoint["transformer_config"] = trainer.transformer_config
        checkpoint["transformer_input_shape"] = trainer._transformer_input_shape
        checkpoint["transformer_state_dict"] = move_nested_tensors_to_cpu(
            trainer.transformer_model.state_dict()
        )
        checkpoint["transformer_output_scaling"] = {
            "scale_out": trainer.transformer_model.scale_out,
            "min_val": trainer.transformer_model.min_val,
            "max_val": trainer.transformer_model.max_val,
        }

    for attr in CHECKPOINT_TENSOR_FIELDS:
        val = getattr(trainer, attr)
        if val is not None:
            checkpoint[attr] = val.detach().cpu()

    for name in CHECKPOINT_LAYOUT_FIELDS:
        checkpoint[name] = move_nested_tensors_to_cpu(getattr(trainer, name))
    alignments = getattr(trainer, '_latent_layout_alignments', {})
    if alignments:
        checkpoint['_latent_layout_alignments'] = move_nested_tensors_to_cpu(alignments)
    parametric_states = {}
    expected_parametric = {method for method, (cfg, _) in trainer._latent_layout_states.items()
                           if cfg.parametric_latent_layout}
    if set(trainer._parametric_latent_models) != expected_parametric:
        raise ValueError('Parametric latent networks do not match the fitted layout methods.')
    for method, model in trainer._parametric_latent_models.items():
        parametric_states[method] = model.checkpoint()
    if parametric_states:
        checkpoint['parametric_latent_states'] = move_nested_tensors_to_cpu(parametric_states)
    checkpoint.update({
        name: move_nested_tensors_to_cpu(getattr(trainer, name))
        for name in trainer._checkpoint_extra_fields
    })
    if artifacts is not None:
        checkpoint["artifacts"] = move_nested_tensors_to_cpu(artifacts)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp",
        dir=os.path.dirname(os.path.abspath(path)),
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    msg = (
        f"[Checkpoint] saved -> {path}"
        if stage is None
        else f"[Checkpoint] saved (stage={stage}) -> {path}"
    )
    if hasattr(trainer, "_log"):
        trainer._log(msg, level=1)
    else:
        trainer.logger.info(msg)


def restore_parametric_latent_models(trainer: Any, checkpoint: dict[str, Any], path: str) -> None:
    states = checkpoint.get('parametric_latent_states', {})
    expected = {method for method, (cfg, _) in trainer._latent_layout_states.items()
                if cfg.parametric_latent_layout}
    if not isinstance(states, dict) or set(states) != expected:
        raise ValueError('Checkpoint parametric latent networks do not match fitted layout methods.')
    trainer._parametric_latent_models = {}
    for method, state in states.items():
        cfg = trainer._latent_layout_states[method][0]
        validate_parametric_config(cfg)
        if state['output_dim'] != cfg.vis_dim:
            raise ValueError('Checkpoint parametric output dimension differs from its fitted layout.')
        if tuple(state['hidden_dims']) != resolve_hidden_dims(state['input_dim'], cfg.parametric_hidden_dims):
            raise ValueError('Checkpoint parametric hidden widths differ from its fitted layout.')
        if state['backend'] == 'torch' and method != 'umap':
            model = LatentProjectionMLP.from_checkpoint(state, trainer.device)
        elif state['backend'] == 'fcarli_umap' and method == 'umap':
            from ..parametric_umap.parametric_umap import VendoredParametricUMAP
            model = VendoredParametricUMAP.from_checkpoint(state, trainer.device)
        else:
            raise ValueError('Unknown parametric layout backend/method combination.')
        trainer._parametric_latent_models[method] = model


def validate_loaded_state(trainer: Any, *, has_model: bool) -> None:
    """Validate restored training graph and independent model before committing a checkpoint."""
    lm_spec = parse_landmarks_config(trainer.config.landmarks)
    mode = None if trainer.kernel is None else ("sample" if lm_spec is None else "landmark")
    graph_fields = ('kernel_features', 'kernel', 'sample_sigmas', 'R', 'R_c',
                    'centroids', 'cluster_labels', 'm_sc', 'pca_mean', 'pca_components')
    if mode is None and any(getattr(trainer, name) is not None for name in graph_fields):
        raise ValueError("Checkpoint has incomplete diffusion graph state.")
    if mode is not None:
        inputs = trainer._training_inputs()
        n_samples = len(inputs)
        input_dim = torch.tensor(inputs.shape[1:], dtype=torch.int64, device='cpu').prod().item()
        n_nodes = n_samples if mode == 'sample' else lm_spec[1]

        def check(name, shape, *, nonnegative=False, probability_rows=False, positive_rows=False):
            value = getattr(trainer, name)
            if not isinstance(value, Tensor) or tuple(value.shape) != tuple(shape):
                raise ValueError(f"Checkpoint {name} must have shape {tuple(shape)}.")
            values = value if value.layout == torch.strided else value.to_sparse_coo().coalesce().values()
            if not torch.isfinite(values).all() or (nonnegative and (values < 0).any()):
                raise ValueError(f"Checkpoint {name} must contain finite"
                                 + (" nonnegative values." if nonnegative else " values."))
            if probability_rows or positive_rows:
                mass = (value.sum(1) if value.layout == torch.strided
                        else torch.sparse.sum(value.to_sparse_coo(), dim=1).to_dense())
                if (mass <= 0).any() or (probability_rows and not torch.allclose(
                        mass, torch.ones_like(mass), rtol=1e-4, atol=1e-6)):
                    raise ValueError(f"Checkpoint {name} has invalid probability row sums.")

        features = trainer.kernel_features
        if not isinstance(features, Tensor) or features.ndim != 2 or features.shape[1] == 0:
            raise ValueError("Checkpoint kernel_features must be a nonempty feature matrix.")
        feature_dim = features.shape[1]
        check('kernel_features', (n_samples, feature_dim))
        check('kernel', (n_nodes, n_nodes), nonnegative=True)
        check('sample_sigmas', (n_samples,), nonnegative=True)
        if (trainer.sample_sigmas <= 0).any():
            raise ValueError("Checkpoint sample_sigmas must be positive.")
        if trainer.config.graph_pca is not None:
            check('pca_mean', (1, input_dim))
            check('pca_components', (input_dim, feature_dim))
        elif trainer.pca_mean is not None or trainer.pca_components is not None or feature_dim != input_dim:
            raise ValueError("Checkpoint feature dimensions/PCA state disagree with its configuration.")
        if mode == 'sample':
            if lm_spec is not None or any(getattr(trainer, name) is not None
                    for name in ('centroids', 'cluster_labels', 'm_sc', 'R_c')):
                raise ValueError("Checkpoint sample mode contains inconsistent landmark state.")
            check('R', (n_samples, n_samples), nonnegative=True, probability_rows=True)
        else:
            if lm_spec is None or trainer.R is not None:
                raise ValueError("Checkpoint landmark mode disagrees with its configuration/state.")
            check('centroids', (n_nodes, feature_dim))
            check('R_c', (n_nodes, n_nodes), nonnegative=True, probability_rows=True)
            check('m_sc', (n_samples, n_nodes), nonnegative=True, positive_rows=True)
            check('cluster_labels', (n_samples,))
            labels = trainer.cluster_labels
            if labels.dtype != torch.long or ((labels < 0) | (labels >= n_nodes)).any():
                raise ValueError("Checkpoint cluster_labels must contain integer landmark IDs in range.")
    if has_model:
        model = trainer.transformer_model
        for name, value in model.state_dict().items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Checkpoint Transformer tensor {name} must contain finite values.")
        if not isinstance(model.scale_out, bool):
            raise ValueError("Checkpoint scale_out must be a bool.")
        if model.scale_out:
            for name in ("min_val", "max_val"):
                value = getattr(model, name)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not torch.isfinite(torch.as_tensor(value, dtype=torch.float64, device='cpu'))):
                    raise ValueError(f"Checkpoint {name} must be a finite number.")
                if model.max_val < model.min_val:
                    raise ValueError("Checkpoint max_val must be greater than or equal to min_val.")


def restore_checkpoint(trainer: Any, checkpoint: dict[str, Any]) -> None:
    """Validate and restore a checkpoint on a disposable trainer copy."""
    if checkpoint.get('checkpoint_architecture') != 'independent-encoder-v1':
        raise ValueError("Unsupported checkpoint_architecture: expected independent-encoder-v1.")
    fingerprint = checkpoint.get('training_sequence_fingerprint')
    if fingerprint is None:
        raise ValueError("Checkpoint has no training data fingerprint; "
                         "save a new checkpoint with the current implementation.")
    if fingerprint != training_data_fingerprint(trainer.train_data):
        raise ValueError("Checkpoint training data differs from train_data "
                         "(values, shape or ordering). Supply the original training data.")
    required = {'config', 'checkpoint_architecture'}
    required.update(CHECKPOINT_LAYOUT_FIELDS)
    required.update(trainer._checkpoint_extra_fields)
    if 'transformer_state_dict' in checkpoint:
        required.update({'transformer_config', 'transformer_input_shape',
                         'transformer_output_scaling'})
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(sorted(missing))}")
    trainer.config = checkpoint['config'].replace(device=str(trainer.device), output_dir=trainer.output_dir)
    trainer._restore_checkpoint_extras(checkpoint)
    trainer._reset_fitted_state()
    trainer.resolved_diffusion_t = checkpoint.get('resolved_diffusion_t')
    for name in CHECKPOINT_LAYOUT_FIELDS:
        value = checkpoint[name]
        if name in ("diffusion_layouts", "latent_layouts"):
            value = move_nested_tensors_to_device(value, trainer.device)
        setattr(trainer, name, value)
    trainer._latent_layout_alignments = move_nested_tensors_to_device(
        checkpoint.get("_latent_layout_alignments", {}), trainer.device,
    )

    for attr in CHECKPOINT_TENSOR_FIELDS:
        value = checkpoint.get(attr)
        if value is not None and not isinstance(value, Tensor):
            raise ValueError(f"Checkpoint {attr} must be a tensor.")
        setattr(trainer, attr, None if value is None else value.to(trainer.device))
    if not isinstance(trainer._latent_layout_states, dict) or not isinstance(trainer.latent_layouts, dict):
        raise ValueError("Checkpoint latent layout states and coordinates must be dictionaries.")
    if tuple(trainer._latent_layout_states) != tuple(trainer.latent_layouts) or (
        bool(trainer._latent_layout_states) != (trainer.Y_latent is not None)
    ):
        raise ValueError("Checkpoint latent layout states do not match fitted coordinates.")
    if trainer._latent_layout_states and (
        trainer._latent_label_source not in {'default', 'custom', 'input', 'time'}
        or not isinstance(trainer._latent_label_metadata, dict)
    ):
        raise ValueError("Checkpoint latent layout must contain its label source and metadata.")
    if trainer.kernel is not None:
        trainer._diffusion_config = trainer.config
        trainer._diffusion_input_versions = trainer._capture_diffusion_input_versions()

    if "transformer_state_dict" in checkpoint:
        model_cfg = checkpoint["transformer_config"].replace(
            device=str(trainer.device), output_dir=trainer.output_dir)
        trainer._build_transformer_model(model_cfg)
        saved_shape = checkpoint["transformer_input_shape"]
        if tuple(saved_shape) != trainer._transformer_input_shape:
            raise ValueError("Checkpoint Transformer input shape differs from loader data.")
        trainer.transformer_model.load_state_dict(checkpoint["transformer_state_dict"])
        scaling = checkpoint["transformer_output_scaling"]
        for name in ("scale_out", "min_val", "max_val"):
            setattr(trainer.transformer_model, name, scaling[name])
        trainer.transformer_model.to(trainer.device)
        trainer.transformer_model.eval()

    validate_loaded_state(trainer, has_model="transformer_state_dict" in checkpoint)
    # Labels annotate geometry; restore their mapping from the current inputs.
    trainer._prepare_input_labels(
        trainer.train_data, trainer.train_labels_raw, trainer.test_data, trainer.test_labels_raw)
    trainer._rebind_layout_label_metadata()


class _LegacyTrinityUnpickler(pickle.Unpickler):
    """Map legacy ``trinity.*`` module paths to ``geotrinity.*`` when loading checkpoints."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "trinity":
            module = "geotrinity"
        elif module.startswith("trinity."):
            module = "geotrinity." + module[len("trinity."):]
        return super().find_class(module, name)


_LEGACY_PICKLE_MODULE = types.SimpleNamespace(
    **{k: getattr(pickle, k) for k in dir(pickle)},
)
_LEGACY_PICKLE_MODULE.Unpickler = _LegacyTrinityUnpickler


def torch_load_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: Any = "cpu",
    mmap: bool = False,
) -> Any:
    """Load a GeoTrinity checkpoint, transparently supporting legacy ``trinity.*`` pickles."""
    kwargs: dict[str, Any] = {
        "map_location": map_location,
        "weights_only": False,
        "pickle_module": _LEGACY_PICKLE_MODULE,
    }
    if mmap:
        kwargs["mmap"] = True
    return torch.load(path, **kwargs)


def load_checkpoint(trainer: Any, path: str) -> None:
    """Restore into separate state and commit only after loading succeeds."""
    caller_cfg = trainer.config
    checkpoint = torch_load_checkpoint(path, map_location="cpu")
    candidate = copy(trainer)
    with isolated_random_state(trainer.config.seed):
        restore_checkpoint(candidate, checkpoint)
        restore_parametric_latent_models(candidate, checkpoint, path)
    trainer.__dict__ = candidate.__dict__
    msg = f"[Checkpoint] loaded <- {path}"
    if hasattr(trainer, "_log"):
        trainer._log(msg, level=1, cfg=caller_cfg)
    else:
        trainer.logger.info(msg)
