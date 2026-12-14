# Vendored from https://github.com/fcarli/parametric_umap/tree/main/parametric_umap
# Upstream commit: 8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6
# Local adaptations are documented in UPSTREAM.md; BSD-3-Clause, see LICENSE.
# Curve target adapted from umap-learn 0.5.12; BSD-3-Clause, see LICENSE.
# Copyright (c) 2017 Leland McInnes; the corresponding notice is retained in LICENSE.
"""Projection network, fitted UMAP curve and differentiable training objectives."""
from functools import lru_cache

import torch
from torch import nn


class _PreLNResidualBlock(nn.Module):
    """Pre-LN residual block: skip(x) + Linear(Act(Linear(Norm(x))))."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        activation: str = "gelu",
        use_batchnorm: bool = False,
        use_dropout: bool = False,
        dropout_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, dtype=torch.float32)
        self.fc1 = nn.Linear(in_dim, out_dim, dtype=torch.float32)
        self.bn = nn.BatchNorm1d(out_dim, dtype=torch.float32) if use_batchnorm else nn.Identity()
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.drop = nn.Dropout(dropout_prob) if use_dropout else nn.Identity()
        self.fc2 = nn.Linear(out_dim, out_dim, dtype=torch.float32)
        self.skip = (
            nn.Identity()
            if in_dim == out_dim
            else nn.Linear(in_dim, out_dim, bias=False, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(self.drop(self.act(self.bn(self.fc1(self.norm(x))))))


class MLP(nn.Module):
    """Pre-LN residual MLP with PCA-initialized linear skip for Parametric UMAP."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        use_batchnorm: bool = False,
        use_dropout: bool = False,
        dropout_prob: float = 0.5,
        hidden_dims: tuple[int, ...] | None = None,
        activation: str = "relu",
    ) -> None:
        """Initialize the Pre-LN residual MLP with the given architecture configuration."""
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims) if hidden_dims is not None else (hidden_dim,) * num_layers
        self.activation = activation
        if not self.hidden_dims or any(isinstance(w, bool) or not isinstance(w, int) or w < 1
                                       for w in self.hidden_dims):
            raise ValueError('hidden_dims must contain positive integer widths')
        if activation not in ('relu', 'gelu'):
            raise ValueError('activation must be relu or gelu')
        layers: list[nn.Module] = []
        in_dim = input_dim

        for width in self.hidden_dims:
            layers.append(
                _PreLNResidualBlock(
                    in_dim,
                    width,
                    activation=activation,
                    use_batchnorm=use_batchnorm,
                    use_dropout=use_dropout,
                    dropout_prob=dropout_prob,
                )
            )
            in_dim = width

        layers.append(nn.LayerNorm(in_dim, dtype=torch.float32))
        layers.append(nn.Linear(in_dim, output_dim, dtype=torch.float32))

        self.model = nn.Sequential(*layers)
        self.linear_skip = nn.Linear(input_dim, output_dim, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.linear_skip.weight)
        self.initialization = 'torch_linear_default'

    @torch.no_grad()
    def init_pca_residual(self, x: torch.Tensor, target_std: float = 3.0) -> None:
        """Initialize linear_skip to metric PCA on x and zero-init the MLP head.

        Preserves natural principal-axis variance ratios scaled to ``target_std``
        so epoch 0 avoids origin collapse and negative-sampling repulsion spikes.
        """
        values = torch.as_tensor(x, dtype=torch.float64, device=self.linear_skip.weight.device)
        self.linear_skip.weight.zero_()
        if values.ndim == 2 and values.shape[0] > 1 and values.shape[1] > 0:
            centered = values - values.mean(dim=0, keepdim=True)
            out_dim = self.linear_skip.out_features
            rank = min(out_dim, centered.shape[0] - 1, centered.shape[1])
            if centered.shape[1] <= centered.shape[0]:
                cov = centered.T @ centered
                eigvals, eigvecs = torch.linalg.eigh(cov)
                singular_values = eigvals[-rank:].flip(0).clamp_min(0.0).sqrt()
                basis = eigvecs[:, -rank:].flip(1)
            else:
                _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
                singular_values = singular_values[:rank]
                basis = vh[:rank].T
            if singular_values.numel() > 0 and float(singular_values.max()) > 0:
                cutoff = singular_values.max() * (max(centered.shape) * torch.finfo(centered.dtype).eps)
                basis = basis.clone()
                pivot = basis.abs().argmax(dim=0)
                signs = torch.where(basis[pivot, torch.arange(rank, device=basis.device)] < 0, -1.0, 1.0)
                basis = basis * signs
                basis[:, singular_values <= cutoff] = 0
                projected = centered @ basis
                rms = float(projected.square().mean().sqrt())
                scale = (target_std / rms) if rms > 0 else 1.0
                self.linear_skip.weight[:rank].copy_((basis.T * scale).to(self.linear_skip.weight))
        head = self.model[-1]
        nn.init.zeros_(head.weight)
        if head.bias is not None:
            nn.init.zeros_(head.bias)
        self.initialization = 'pca_residual'

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim)

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim)

        """
        return self.linear_skip(x) + self.model(x)


def find_ab_params(spread=1.0, min_dist=0.1, *, device=None):
    """Fit 1/(1+a*d**(2*b)) to the official 300-point decay target.

    Only the curve target and sampling rule follow the official function;
    optimization uses Torch L-BFGS rather than SciPy curve_fit.
    """
    from .graph import resolve_device
    device = str(resolve_device(device))
    spread, min_dist = float(spread), float(min_dist)
    values = torch.tensor([spread, min_dist], dtype=torch.float32, device=device)
    if not torch.isfinite(values[0]) or spread <= 0:
        raise ValueError('spread must be finite and positive.')
    if not torch.isfinite(values[1]) or not 0 <= min_dist <= spread:
        raise ValueError('min_dist must lie between zero and spread.')
    return _fit_ab_params(spread, min_dist, device)


@lru_cache(maxsize=128)
def _fit_ab_params(spread, min_dist, device):
    # Normalize the distance grid for a well-conditioned fit even when spread
    # is very small/large. c=a*spread**(2*b); optimize log(c), log(b).
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.linspace(0., 3., 300, dtype=torch.float32, device=device)
        offset = min_dist / spread
        target = torch.exp(-(x-offset).clamp_min(0))
        log_x = x[1:].log()
        parameters = torch.zeros(2, dtype=torch.float32, device=device, requires_grad=True)
        optimizer = torch.optim.LBFGS([parameters], lr=1., max_iter=256, max_eval=512,
            tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')

        def loss_value():
            b = parameters[1].exp()
            prediction = torch.cat((torch.ones(1, dtype=torch.float32, device=device),
                                    torch.sigmoid(-(parameters[0] + 2*b*log_x))))
            return (prediction-target).square().mean()

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite UMAP curve fit.')
            loss.backward()
            return loss

        optimizer.step(closure)
        loss = loss_value()
        gradient, = torch.autograd.grad(loss, parameters)
        b = parameters[1].exp()
        spread_tensor = parameters.new_tensor(spread)
        a = (parameters[0] - 2*b*spread_tensor.log()).exp()
        if (not torch.isfinite(a) or a <= 0 or not torch.isfinite(b) or b <= 0
                or not torch.isfinite(gradient).all() or gradient.abs().max().item() > 1e-5
                or not torch.isfinite(loss) or loss.item() > .02):
            raise FloatingPointError('UMAP curve fit did not converge to a finite solution.')
        return a.item(), b.item()


@lru_cache(maxsize=128)
def _log_curve_constant(a, b, device):
    # Cache scalar constants per curve/device, avoiding repeated synchronization.
    values = torch.tensor([a, b], dtype=torch.float32, device=device)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError('UMAP a and b must be finite and positive.')
    return values[0].log().item()


def compute_umap_logits(
    differences: torch.Tensor, a: float, b: float,
) -> torch.Tensor:
    """Return -log(a) - b * log(squared_distance + 1e-12).

    Smooth squared distance before its fractional power, so b < 1 also has
    finite derivatives at zero. Log-space evaluation avoids power overflow and
    probability rounding near q=1. No additive logit epsilon is used.
    Exact coincidences still have zero gradient.
    """
    a, b = float(a), float(b)
    log_a = _log_curve_constant(a, b, str(differences.device))
    squared = differences.to(torch.float32).square().sum(dim=-1)
    return -log_a - b * torch.log(squared + 1e-12)


def compute_umap_probabilities(differences: torch.Tensor, a: float, b: float) -> torch.Tensor:
    """Return the regularized UMAP probability used by the logit loss."""
    return torch.sigmoid(compute_umap_logits(differences, a, b))


def compute_correlation_loss(X_distances: torch.Tensor, Z_distances: torch.Tensor) -> torch.Tensor:
    """Compute the negative Pearson correlation between distances in input and embedding spaces.

    This function calculates the Pearson correlation coefficient between distances in the
    original space (X_distances) and distances in the embedding space (Z_distances),
    and returns its negative value since we want to maximize the correlation during
    optimization.

    Parameters
    ----------
    X_distances : torch.Tensor
        Distances in input space, shape (batch_size,)
    Z_distances : torch.Tensor
        Distances in embedding space, shape (batch_size,)

    Returns
    -------
    torch.Tensor
        Negative Pearson correlation coefficient between X_distances and Z_distances

    Notes
    -----
    The correlation is computed using the formula:
        corr = (E[XZ] - E[X]E[Z]) / (std(X) * std(Z))
    where E[] denotes expectation and std() denotes standard deviation.

    """
    X_distances = X_distances.to(torch.float32)
    Z_distances = Z_distances.to(torch.float32)
    # Compute means
    X_mean = X_distances.mean()
    Z_mean = Z_distances.mean()

    # Center the variables
    X_centered = X_distances - X_mean
    Z_centered = Z_distances - Z_mean

    # Compute correlation
    numerator = (X_centered * Z_centered).mean()
    # Clamp variance before sqrt: sqrt(0) otherwise produces NaN gradients
    # even when its output is subsequently clamped. Preserve the 1e-8 std floor.
    X_std = X_centered.square().mean().clamp_min(1e-16).sqrt()
    Z_std = Z_centered.square().mean().clamp_min(1e-16).sqrt()

    correlation = numerator / (X_std * Z_std)

    # Return negative correlation as we want to maximize correlation
    return -correlation


def compute_batch_loss(src_values, dst_values, src_embeddings, dst_embeddings,
                       negative_batch, *, a, b, correlation_weight=0., return_statistics=False,
                       statistics_out=None):
    """Compute the masked batch objective and optional detached loss statistics."""
    differences = (src_embeddings[negative_batch['source_rows']].to(torch.float32) -
                   dst_embeddings[negative_batch['destination_rows']].to(torch.float32))
    # Mask instead of boolean-indexing CUDA tensors: no dynamic output
    # allocation or additional host synchronization is needed per batch.
    terms = torch.nn.functional.binary_cross_entropy_with_logits(
        compute_umap_logits(differences, a, b), negative_batch['targets'].to(torch.float32),
        reduction='none')
    count = len(src_embeddings)
    positive_sum = terms[:count].sum()
    negative_sum = (terms[count:].view(count, -1) * negative_batch['negative_valid']).sum()
    valid_count = negative_batch['valid_count'].to(torch.float32)
    umap_loss = (positive_sum + negative_sum) / valid_count
    loss = umap_loss
    if correlation_weight != 0:
        input_distances = torch.linalg.vector_norm(
            src_values.to(torch.float32) - dst_values.to(torch.float32), dim=1,
        )
        embedding_distances = torch.linalg.vector_norm(differences[:count], dim=1)
        loss = loss + correlation_weight * compute_correlation_loss(
            input_distances, embedding_distances,
        )
    if statistics_out is not None:
        # Raw per-batch values: aggregate weighting and ratios once per round.
        with torch.no_grad():
            torch.stack((positive_sum, negative_sum, valid_count,
                         loss.detach() - umap_loss.detach(), loss.detach(),
                         negative_batch['no_candidate_count'].to(torch.float32),
                         negative_batch['unique_negative_count'].to(torch.float32)), out=statistics_out)
    if return_statistics:
        with torch.no_grad():
            statistics = torch.stack((positive_sum, negative_sum,
                valid_count - count,
                positive_sum / valid_count,
                negative_sum / valid_count, loss.detach() - umap_loss.detach(),
                negative_batch['no_candidate_count'].to(torch.float32),
                negative_batch['unique_negative_count'].to(torch.float32)))
        return loss, statistics
    return loss
