"""Small independent latent projection networks and portable tensor state."""
from __future__ import annotations

import torch
from torch import nn


def validate_parametric_config(cfg):
    if not isinstance(cfg.parametric_latent_layout, bool):
        raise TypeError('parametric_latent_layout must be a bool.')
    widths = cfg.parametric_hidden_dims
    if widths is not None:
        if not isinstance(widths, tuple):
            raise TypeError('parametric_hidden_dims must be None or a tuple.')
        if len(widths) not in (2, 3):
            raise ValueError('parametric_hidden_dims must contain 2 or 3 hidden widths.')
        if any(isinstance(w, bool) or not isinstance(w, int) for w in widths):
            raise TypeError('parametric_hidden_dims must contain integers.')
        if any(w < 1 for w in widths):
            raise ValueError('parametric_hidden_dims must contain positive widths.')
    lr = cfg.parametric_lr
    try:
        scalar = torch.as_tensor(lr, device='cpu')
        if scalar.ndim != 0 or scalar.dtype == torch.bool or scalar.is_complex():
            raise ValueError('Expected a real scalar learning rate.')
        scalar = torch.as_tensor(lr, dtype=torch.float64, device='cpu')
    except (TypeError, ValueError, RuntimeError, OverflowError) as error:
        raise ValueError('parametric_lr must be finite and positive.') from error
    if not torch.isfinite(scalar) or scalar <= 0:
        raise ValueError('parametric_lr must be finite and positive.')


def resolve_hidden_dims(input_dim, configured):
    """Default to two equal hidden layers, each at least 32 units wide."""
    return configured if configured is not None else (max(32, input_dim),) * 2


class _PreLNResidualBlock(nn.Module):
    """Pre-LN GELU residual block: skip(x) + Linear(GELU(Linear(LayerNorm(x))))."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(self.act(self.fc1(self.norm(x))))


class LatentProjectionMLP(nn.Module):
    """A pointwise Pre-LN residual MLP with PCA-initialized linear skip and fixed scalar normalization."""
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.output_dim = output_dim
        layers, previous = [], input_dim
        for width in self.hidden_dims:
            layers.append(_PreLNResidualBlock(previous, width))
            previous = width
        layers.append(nn.LayerNorm(previous))
        layers.append(nn.Linear(previous, output_dim))
        self.network = nn.Sequential(*layers)
        self.linear_skip = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.zeros_(self.linear_skip.weight)
        self.register_buffer('input_mean', torch.zeros(input_dim))
        self.register_buffer('input_scale', torch.ones(()))
        self.register_buffer('output_mean', torch.zeros(output_dim))
        self.register_buffer('output_scale', torch.ones(()))
        self.loss_parameters = {}

    @torch.no_grad()
    def init_pca_residual(self, latent):
        """Initialize linear_skip to metric PCA on normalized latents and zero the MLP head.

        At epoch 0 the projection matches classical MDS / metric PCA on Euclidean
        latent distances, placing optimization in the global principal-axis basin
        while allowing the MLP to learn smooth nonlinear refinements from step 1.
        """
        normalized = ((latent.detach().to(self.input_mean) - self.input_mean) * self.input_scale).double()
        self.linear_skip.weight.zero_()
        if normalized.ndim == 2 and normalized.shape[0] > 1 and normalized.shape[1] > 0:
            rank = min(self.output_dim, normalized.shape[0] - 1, normalized.shape[1])
            if normalized.shape[1] <= normalized.shape[0]:
                cov = normalized.T @ normalized
                eigvals, eigvecs = torch.linalg.eigh(cov)
                top_vals = eigvals[-rank:].flip(0).clamp_min(0.0)
                singular_values = top_vals.sqrt()
                basis = eigvecs[:, -rank:].flip(1)
            else:
                _, singular_values, vh = torch.linalg.svd(normalized, full_matrices=False)
                singular_values = singular_values[:rank]
                basis = vh[:rank].T
            if singular_values.numel() > 0 and float(singular_values.max()) > 0:
                cutoff = singular_values.max() * (max(normalized.shape) * torch.finfo(normalized.dtype).eps)
                basis = basis.clone()
                # Deterministic sign convention: largest-magnitude entry per component is positive.
                pivot = basis.abs().argmax(dim=0)
                signs = torch.where(basis[pivot, torch.arange(rank, device=basis.device)] < 0, -1.0, 1.0)
                basis = basis * signs
                basis[:, singular_values <= cutoff] = 0
                self.linear_skip.weight[:rank].copy_(basis.T.to(self.linear_skip.weight))
        head = self.network[-1]
        nn.init.zeros_(head.weight)
        if head.bias is not None:
            nn.init.zeros_(head.bias)

    @torch.no_grad()
    def init_from_projection(self, source: 'LatentProjectionMLP', projection: torch.Tensor) -> None:
        """Copy trunk weights from a higher-dim model and linearly project its output heads.

        ``projection`` has shape ``(self.output_dim, source.output_dim)``.
        """
        if source.input_dim != self.input_dim or source.hidden_dims != self.hidden_dims:
            raise ValueError('Source and target LatentProjectionMLP must share input_dim and hidden_dims.')
        if projection.shape != (self.output_dim, source.output_dim):
            raise ValueError(
                f'Expected projection of shape {(self.output_dim, source.output_dim)}, got {tuple(projection.shape)}.'
            )
        self.input_mean.copy_(source.input_mean)
        self.input_scale.copy_(source.input_scale)
        for dst_mod, src_mod in zip(self.network[:-1], source.network[:-1]):
            dst_mod.load_state_dict(src_mod.state_dict())
        proj = projection.to(device=source.linear_skip.weight.device, dtype=torch.float64)
        self.linear_skip.weight.copy_((proj @ source.linear_skip.weight.double()).to(self.linear_skip.weight))
        src_head = source.network[-1]
        dst_head = self.network[-1]
        dst_head.weight.copy_((proj @ src_head.weight.double()).to(dst_head.weight))
        if dst_head.bias is not None and src_head.bias is not None:
            dst_head.bias.copy_((proj @ src_head.bias.double()).to(dst_head.bias))
        self.output_mean.zero_()
        self.output_scale.fill_(1.0)

    def forward(self, latent):
        normalized = (latent - self.input_mean) * self.input_scale
        raw = self.linear_skip(normalized) + self.network(normalized)
        return (raw - self.output_mean) * self.output_scale

    @torch.no_grad()
    def transform(self, latent, batch_size=1024, *, output_device=None):
        if latent.ndim != 2 or latent.shape[1] != self.input_dim:
            raise ValueError('Latent dimensionality must match the fitted projection network.')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('eval_batch_size must be positive.')
        target_device = self.input_mean.device if output_device is None else torch.device(output_device)
        self.eval()
        if not len(latent):
            return self.input_mean.new_empty((0, self.output_dim), device=target_device)
        points = torch.cat([
            self(batch.to(self.input_mean)).detach().to(target_device)
            for batch in latent.split(batch_size)
        ])
        if not torch.isfinite(points).all():
            raise FloatingPointError('Non-finite parametric projection coordinates.')
        return points

    def checkpoint(self):
        return dict(backend='torch',
                    input_dim=self.input_dim, hidden_dims=self.hidden_dims,
                    output_dim=self.output_dim, loss_parameters=dict(self.loss_parameters),
                    state_dict={k: v.detach().cpu().clone() for k, v in self.state_dict().items()})

    @classmethod
    def from_checkpoint(cls, state, device):
        model = cls(
            state['input_dim'], state['hidden_dims'], state['output_dim'],
        ).to(device)
        model.load_state_dict(state['state_dict'], strict=True)
        if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError('Checkpoint parametric projection contains non-finite tensors.')
        if model.input_scale <= 0 or model.output_scale <= 0:
            raise ValueError('Checkpoint parametric projection scales must be positive.')
        model.loss_parameters = dict(state['loss_parameters'])
        return model.eval()
