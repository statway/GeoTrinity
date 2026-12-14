from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@lru_cache(maxsize=16)
def _upper_triangle_indices(
    batch_size: int,
    device: torch.device,
) -> Tensor:
    """Cache pair indices reused by fixed-size training batches."""
    return torch.triu_indices(
        batch_size,
        batch_size,
        offset=1,
        device=device,
    )


def pairwise_structure_loss(
    latent: Tensor,
    target: Tensor | None = None,
    *,
    target_distances: Tensor | None = None,
) -> Tensor:
    """Compute plain MDS MSE against pairwise target distances."""
    if latent.dim() != 2 or (target is not None and target.dim() != 2):
        raise ValueError("latent and target must be 2D tensors.")
    if target is not None and latent.shape[0] != target.shape[0]:
        raise ValueError("latent and target must have the same batch size.")
    if latent.shape[0] < 2:
        return latent.sum() * 0.0

    latent_dist = torch.cdist(latent, latent, p=2)
    if target_distances is None:
        if target is None:
            raise ValueError("Provide target or target_distances.")
        target_dist = torch.cdist(target, target, p=2)
    else:
        if target_distances.shape != (latent.shape[0], latent.shape[0]):
            raise ValueError("target_distances must be square with one row per sample.")
        target_dist = target_distances
    pair_indices = _upper_triangle_indices(latent.shape[0], latent.device)
    rows, cols = pair_indices
    d_hat = latent_dist[rows, cols]
    d_target = target_dist[rows, cols].to(dtype=d_hat.dtype)
    return F.mse_loss(d_hat, d_target)


def reconstruction_mse_loss(
    inputs: Tensor,
    outputs: Tensor,
    *,
    data_var: float = 1.0,
) -> Tensor:
    """Compute dimensionless reconstruction NMSE normalized by training-set variance."""
    if inputs.shape != outputs.shape:
        raise ValueError("inputs and outputs must have the same shape.")
    if (
        isinstance(data_var, bool)
        or not isinstance(data_var, (int, float))
        or not torch.isfinite(torch.as_tensor(data_var, dtype=torch.float64, device="cpu"))
        or data_var <= 0
    ):
        raise ValueError("data_var must be a finite positive number.")
    return F.mse_loss(outputs, inputs) / data_var


def batch_transformer_loss(
    inputs: Tensor,
    latent: Tensor,
    outputs: Tensor,
    target_features: Tensor | None = None,
    *,
    structure_weight: float = 1.0,
    recon_weight: float = 1.0,
    target_distances: Tensor | None = None,
    data_var: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    # Retain structure metrics for ablations without building unused gradients.
    with torch.set_grad_enabled(torch.is_grad_enabled() and structure_weight != 0):
        structure_loss = pairwise_structure_loss(
            latent,
            target_features,
            target_distances=target_distances,
        )
    with torch.set_grad_enabled(torch.is_grad_enabled() and recon_weight != 0):
        recon_loss = reconstruction_mse_loss(inputs, outputs, data_var=data_var)
    total_loss = structure_weight * structure_loss + recon_weight * recon_loss
    return total_loss, {
        "transformer_structure_loss": structure_loss.detach(),
        "transformer_recon_loss": recon_loss.detach(),
    }


class _ResidualMLPBlock(nn.Module):
    """Pre-LN GELU residual FFN block used for single-token sequences and MLP decoders."""

    def __init__(self, emb_dim: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ffn(self.norm(x))


def _build_sequence_blocks(n_tokens: int, config, *, force_mlp: bool = False) -> nn.ModuleList:
    """Build unified Pre-LN GELU attention blocks or residual MLP blocks."""
    num_layers = config.num_layers
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 0:
        raise ValueError("num_layers must be a nonnegative integer.")
    mlp_dim = config.resolved_mlp_dim if hasattr(config, "resolved_mlp_dim") else (
        2 * config.emb_dim if config.mlp_dim is None else config.mlp_dim
    )
    if n_tokens > 1 and not force_mlp:
        return nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=config.emb_dim,
                    nhead=config.num_heads,
                    dim_feedforward=mlp_dim,
                    dropout=config.attention_dropout_rate,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
    return nn.ModuleList(
        [
            _ResidualMLPBlock(
                config.emb_dim,
                mlp_dim,
                config.attention_dropout_rate,
            )
            for _ in range(num_layers)
        ]
    )


def _normalize_image_patch_size(
    image_patch_size: int | tuple[int, int] | list[int] | None,
) -> tuple[int, int] | None:
    """Validate and normalize an optional spatial patch size to (patch_h, patch_w)."""
    if image_patch_size is None:
        return None
    if isinstance(image_patch_size, bool):
        raise ValueError("image_patch_size must be a positive int, a (patch_h, patch_w) pair, or None.")
    if isinstance(image_patch_size, int):
        if image_patch_size < 1:
            raise ValueError("image_patch_size must be positive.")
        return (image_patch_size, image_patch_size)
    if isinstance(image_patch_size, (tuple, list)) and len(image_patch_size) == 2:
        patch_h, patch_w = image_patch_size
        if (
            isinstance(patch_h, bool)
            or isinstance(patch_w, bool)
            or not isinstance(patch_h, int)
            or not isinstance(patch_w, int)
            or patch_h < 1
            or patch_w < 1
        ):
            raise ValueError("image_patch_size entries must be positive integers.")
        return (patch_h, patch_w)
    raise ValueError("image_patch_size must be a positive int, a (patch_h, patch_w) pair, or None.")


class TokenAutoencoder(nn.Module):
    """Unified Pre-LN GELU per-sample Transformer autoencoder.

    Supports three lightweight tokenization views:
    - ``"time_patch"`` when ``time_patch_size`` is provided for 2D ``(T, C)`` windows;
    - ``"image_patch_grid"`` for 2D ``(H, W)`` or 3D ``(C, H, W)`` inputs (automatically
      adapting up to a 4x4 grid by default, or using an explicit ``image_patch_size``,
      with zero-padding/cropping for non-divisible spatial dimensions);
    - ``"sample"`` single-token representation for general vectors and shapes.

    Multi-token encoders aggregate tokens with single-query attention pooling;
    each sample is encoded independently and diffusion geometry enters only via
    the pairwise structure loss.
    """

    def __init__(
        self,
        config,
        input_shape: tuple[int, ...],
        *,
        time_patch_size: int | None = None,
        image_patch_size: int | tuple[int, int] | None = None,
        scale_out: bool = False,
        min_val: float = -1.0,
        max_val: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_shape = tuple(int(v) for v in input_shape)
        if not self.input_shape or any(v <= 0 for v in self.input_shape):
            raise ValueError("input_shape must contain positive dimensions.")
        self.emb_dim = int(config.emb_dim)
        self.total_features = int(torch.tensor(self.input_shape).prod().item())
        decoder_type = config.decoder_type.lower()
        if decoder_type not in {"transformer", "mlp"}:
            raise ValueError("decoder_type must be one of: transformer, mlp.")
        self.decoder_type = decoder_type

        if time_patch_size is not None and image_patch_size is not None:
            raise ValueError("Cannot specify both time_patch_size and image_patch_size.")

        if time_patch_size is None and image_patch_size is None:
            image_patch_size = getattr(config, "image_patch_size", None)
        normalized_image_patch = _normalize_image_patch_size(image_patch_size)
        if time_patch_size is None and normalized_image_patch is not None and len(self.input_shape) not in (2, 3):
            raise ValueError("image_patch_size requires 2D (H, W) or 3D (C, H, W) inputs.")

        self.patch_channels: int | None = None
        self.patch_grid: tuple[int, int] | None = None
        self.patch_shape: tuple[int, int] | None = None
        self.patch_pad: tuple[int, int] = (0, 0)
        self.image_patch_size: tuple[int, int] | None = normalized_image_patch
        self.time_steps: int | None = None
        self.num_variates: int | None = None
        self.time_patch_size: int | None = None

        if time_patch_size is not None:
            if len(self.input_shape) != 2:
                raise ValueError("time_patch tokenization requires 2D (time_steps, channels) inputs.")
            if isinstance(time_patch_size, bool) or not isinstance(time_patch_size, int) or time_patch_size < 1:
                raise ValueError("time_patch_size must be a positive integer.")
            time_steps, num_variates = self.input_shape
            if time_steps % time_patch_size != 0:
                raise ValueError("time_patch_size must divide time_steps without dropping time points.")
            self.tokenization = "time_patch"
            self.time_steps = time_steps
            self.num_variates = num_variates
            self.time_patch_size = time_patch_size
            self.n_encoder_tokens = time_steps // time_patch_size
            self.encoder_token_dim = time_patch_size * num_variates
            self.n_decoder_tokens = self.n_encoder_tokens
            self.decoder_token_dim = self.encoder_token_dim
        elif len(self.input_shape) in (2, 3) and (
            normalized_image_patch is not None
            or self.input_shape[-2] > 1
            or self.input_shape[-1] > 1
        ):
            self.tokenization = "image_patch_grid"
            if len(self.input_shape) == 3:
                self.patch_channels = self.input_shape[0]
                height, width = self.input_shape[1], self.input_shape[2]
            else:
                height, width = self.input_shape[0], self.input_shape[1]
            if normalized_image_patch is not None:
                patch_h, patch_w = normalized_image_patch
            else:
                target_h, target_w = min(4, height), min(4, width)
                patch_h = (height + target_h - 1) // target_h
                patch_w = (width + target_w - 1) // target_w
            grid_h = (height + patch_h - 1) // patch_h
            grid_w = (width + patch_w - 1) // patch_w
            self.patch_grid = (grid_h, grid_w)
            self.patch_shape = (patch_h, patch_w)
            self.patch_pad = (grid_h * patch_h - height, grid_w * patch_w - width)
            self.n_encoder_tokens = grid_h * grid_w
            channel_mul = 1 if self.patch_channels is None else self.patch_channels
            self.encoder_token_dim = channel_mul * patch_h * patch_w
            self.n_decoder_tokens = self.n_encoder_tokens
            self.decoder_token_dim = self.encoder_token_dim
        else:
            self.tokenization = "sample"
            self.n_encoder_tokens = 1
            self.encoder_token_dim = self.total_features
            self.n_decoder_tokens = 1
            self.decoder_token_dim = self.total_features

        self.num_tokens = self.n_encoder_tokens
        self.n_time_patches = self.n_encoder_tokens

        d = self.emb_dim
        self.input_proj = nn.Linear(self.encoder_token_dim, d)
        if self.n_encoder_tokens > 1:
            self.encoder_position_embedding = nn.Parameter(
                torch.zeros(1, self.n_encoder_tokens, d)
            )
            nn.init.trunc_normal_(self.encoder_position_embedding, std=0.02)
            self.pool_query = nn.Parameter(torch.zeros(d, 1))
        else:
            self.encoder_position_embedding = None
            self.pool_query = None

        self.encoder = _build_sequence_blocks(self.n_encoder_tokens, config)
        self.encoder_norm = nn.LayerNorm(d)
        mlp_dim = config.resolved_mlp_dim if hasattr(config, "resolved_mlp_dim") else (
            2 * d if config.mlp_dim is None else config.mlp_dim
        )
        self.encoder_post = nn.Sequential(
            nn.Linear(d, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, d),
        )

        self.decoder_expand = nn.Linear(d, self.n_decoder_tokens * d)
        self.decoder = _build_sequence_blocks(
            self.n_decoder_tokens,
            config,
            force_mlp=(self.decoder_type == "mlp"),
        )
        self.decoder_norm = nn.LayerNorm(d)
        self.output_proj = nn.Linear(d, self.decoder_token_dim)

        self.scale_out = scale_out
        self.min_val = min_val
        self.max_val = max_val

    def _tokenize(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != len(self.input_shape) + 1 or tuple(inputs.shape[1:]) != self.input_shape:
            raise ValueError(
                f"Expected inputs shaped (B, {self.input_shape}), got {tuple(inputs.shape)}."
            )
        batch_size = inputs.shape[0]
        if self.tokenization == "time_patch":
            return inputs.reshape(batch_size, self.n_encoder_tokens, self.encoder_token_dim)
        if self.tokenization == "image_patch_grid":
            assert self.patch_grid is not None
            assert self.patch_shape is not None
            grid_h, grid_w = self.patch_grid
            patch_h, patch_w = self.patch_shape
            pad_h, pad_w = self.patch_pad
            if pad_h or pad_w:
                inputs = F.pad(inputs, (0, pad_w, 0, pad_h))
            if self.patch_channels is not None:
                return (
                    inputs.reshape(
                        batch_size,
                        self.patch_channels,
                        grid_h,
                        patch_h,
                        grid_w,
                        patch_w,
                    )
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(batch_size, self.n_encoder_tokens, self.encoder_token_dim)
                )
            return (
                inputs.reshape(
                    batch_size,
                    grid_h,
                    patch_h,
                    grid_w,
                    patch_w,
                )
                .permute(0, 1, 3, 2, 4)
                .reshape(batch_size, self.n_encoder_tokens, self.encoder_token_dim)
            )
        return inputs.reshape(batch_size, 1, self.total_features)

    def _restore_shape(self, tokens: Tensor) -> Tensor:
        batch_size = tokens.shape[0]
        if self.tokenization == "image_patch_grid":
            assert self.patch_grid is not None
            assert self.patch_shape is not None
            grid_h, grid_w = self.patch_grid
            patch_h, patch_w = self.patch_shape
            pad_h, pad_w = self.patch_pad
            padded_h, padded_w = grid_h * patch_h, grid_w * patch_w
            if self.patch_channels is not None:
                restored = (
                    tokens.reshape(
                        batch_size,
                        grid_h,
                        grid_w,
                        self.patch_channels,
                        patch_h,
                        patch_w,
                    )
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(batch_size, self.patch_channels, padded_h, padded_w)
                )
                if pad_h or pad_w:
                    restored = restored[:, :, :self.input_shape[1], :self.input_shape[2]].contiguous()
                return restored
            restored = (
                tokens.reshape(
                    batch_size,
                    grid_h,
                    grid_w,
                    patch_h,
                    patch_w,
                )
                .permute(0, 1, 3, 2, 4)
                .reshape(batch_size, padded_h, padded_w)
            )
            if pad_h or pad_w:
                restored = restored[:, :self.input_shape[0], :self.input_shape[1]].contiguous()
            return restored
        return tokens.reshape(batch_size, *self.input_shape)

    def _apply_output_scaling(self, output: Tensor) -> Tensor:
        if self.scale_out:
            return torch.sigmoid(output) * (self.max_val - self.min_val) + self.min_val
        return output

    def encode(self, inputs: Tensor) -> Tensor:
        x = self.input_proj(self._tokenize(inputs))
        if self.encoder_position_embedding is not None:
            x = x + self.encoder_position_embedding
        for layer in self.encoder:
            x = layer(x)
        x = self.encoder_norm(x)
        if self.pool_query is not None:
            scores = torch.matmul(x, self.pool_query) * (self.emb_dim ** -0.5)
            weights = torch.softmax(scores, dim=1)
            pooled = (weights * x).sum(dim=1)
        else:
            pooled = x.squeeze(1)
        return self.encoder_post(pooled)

    def decode(self, latent: Tensor) -> Tensor:
        if latent.dim() != 2 or latent.shape[1] != self.emb_dim:
            raise ValueError(f"latent must have shape (B, {self.emb_dim}).")
        x = self.decoder_expand(latent).reshape(
            latent.shape[0], self.n_decoder_tokens, self.emb_dim
        )
        for layer in self.decoder:
            x = layer(x)
        x = self.output_proj(self.decoder_norm(x))
        return self._apply_output_scaling(self._restore_shape(x))

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.encode(inputs)
        return latent, self.decode(latent)


Transformer = TokenAutoencoder
