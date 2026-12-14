import math
import torch
from torch import Tensor, linalg
from typing import Callable

from .losses import diffusion_similarity


def parse_graph_pca_config(
    graph_pca: int | float | tuple[int | None, float | None] | list[Any] | None,
) -> tuple[int | None, float | None] | None:
    """Validate and normalize a ``graph_pca`` specification into ``(pca_components, pca_energy)`` or ``None``."""
    if graph_pca is None:
        return None
    if isinstance(graph_pca, bool):
        raise TypeError("graph_pca must be None, a positive int, a float in (0, 1], or a (components, energy) pair.")
    if isinstance(graph_pca, int):
        if graph_pca < 1:
            raise ValueError("graph_pca component count must be a positive integer.")
        return (graph_pca, None)
    if isinstance(graph_pca, float):
        if not torch.isfinite(torch.as_tensor(graph_pca, dtype=torch.float64, device="cpu")) or not 0.0 < graph_pca <= 1.0:
            raise ValueError("graph_pca explained variance target must be finite and in (0, 1].")
        return (None, graph_pca)
    if isinstance(graph_pca, (tuple, list)):
        if len(graph_pca) != 2:
            raise ValueError("graph_pca tuple must have length 2: (max_components, target_energy).")
        comp, energy = graph_pca
        if comp is not None:
            if isinstance(comp, bool) or not isinstance(comp, int):
                raise TypeError("graph_pca max_components must be a positive int or None.")
            if comp < 1:
                raise ValueError("graph_pca max_components must be a positive int or None.")
        if energy is not None:
            if isinstance(energy, bool) or not isinstance(energy, (int, float)):
                raise TypeError("graph_pca target_energy must be finite and in (0, 1] or None.")
            energy = float(energy)
            if not torch.isfinite(torch.as_tensor(energy, dtype=torch.float64, device="cpu")) or not 0.0 < energy <= 1.0:
                raise ValueError("graph_pca target_energy must be finite and in (0, 1] or None.")
        if comp is None and energy is None:
            raise ValueError("graph_pca tuple cannot be (None, None); pass None to disable PCA.")
        return (comp, energy)
    raise TypeError("graph_pca must be None, a positive int, a float in (0, 1], or a (components, energy) pair.")


def pca_torch(
    X: Tensor,
    pca_components: int | None = 100,
    pca_energy: float | None = 1-1e-5,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    PCA implementation using PyTorch, consistent with initialize_y_with_pca.

    Parameters
    ----------
    X : Tensor
        Input data of shape (n_samples, n_features)
    pca_components : int or None
        Maximum number of retained components. ``None`` removes the cap when
        ``pca_energy`` is provided.
    pca_energy : float or None
        Target cumulative explained variance in ``(0, 1]``. If the target
        cannot be reached within ``pca_components``, retain the component cap.
    log_fn : callable or None
        Optional progress logger. No messages are printed when omitted.

    Returns
    -------
    X_transformed, mean, components : tuple[Tensor, Tensor, Tensor]
        Transformed data, training-feature mean, and retained PCA basis.
    """
    X = X.reshape(X.shape[0], -1)
    if not X.is_floating_point():
        X = X.float()

    n_samples, n_features = X.shape
    if n_samples < 2:
        raise ValueError("PCA requires at least two samples.")
    if n_features < 1:
        raise ValueError("PCA requires at least one feature.")

    rank_max = min(n_samples - 1, n_features)

    if pca_components is not None:
        if isinstance(pca_components, bool) or not isinstance(pca_components, int):
            raise TypeError("pca_components must be an integer or None.")
        if pca_components < 1:
            raise ValueError("pca_components must be positive or None.")
        component_cap = min(pca_components, rank_max)
    else:
        component_cap = rank_max

    if pca_energy is not None and not 0 < pca_energy <= 1:
        raise ValueError("pca_energy must be in (0, 1] or None.")

    chunk_size = 4096
    mean = torch.zeros((1, n_features), device=X.device, dtype=torch.float64)
    for start in range(0, n_samples, chunk_size):
        mean.add_(X[start : start + chunk_size].double().sum(dim=0, keepdim=True))
    mean = (mean / n_samples).to(dtype=X.dtype)

    total_energy = torch.zeros((), device=X.device, dtype=torch.float64)
    for start in range(0, n_samples, chunk_size):
        chunk = X[start : start + chunk_size] - mean
        total_energy.add_(chunk.double().square().sum())
    if not torch.isfinite(total_energy):
        raise ValueError("PCA requires finite input data.")
    if total_energy <= torch.finfo(X.dtype).tiny:
        raise ValueError("PCA requires data with positive total variance.")
    total_energy = total_energy.to(dtype=X.dtype)

    def matmul_centered(right: Tensor) -> Tensor:
        out = torch.empty((n_samples, right.shape[1]), device=X.device, dtype=X.dtype)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            out[start:end] = (X[start:end] - mean) @ right
        return out

    def rmatmul_centered(left: Tensor) -> Tensor:
        out = torch.zeros((n_features, left.shape[1]), device=X.device, dtype=X.dtype)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            out.add_((X[start:end] - mean).T @ left[start:end])
        return out

    q_search = min(rank_max, max(component_cap + 8, int(component_cap * 1.1)))
    omega = torch.randn((n_features, q_search), device=X.device, dtype=X.dtype)
    q_basis, _ = torch.linalg.qr(matmul_centered(omega))
    for _ in range(2):
        z_basis, _ = torch.linalg.qr(rmatmul_centered(q_basis))
        q_basis, _ = torch.linalg.qr(matmul_centered(z_basis))
    projected = rmatmul_centered(q_basis).T
    _, singular_values, vh = torch.linalg.svd(projected, full_matrices=False)
    singular_values = singular_values[:component_cap]
    components = vh[:component_cap].T

    keep_dim = component_cap
    if pca_energy is not None:
        energy_cumsum = torch.cumsum(singular_values.square(), dim=0) / total_energy
        energy_cumsum = energy_cumsum.clamp(max=1.0)
        cap_energy = float(energy_cumsum[-1].item())

        if cap_energy < pca_energy:
            if log_fn is not None:
                log_fn(
                    f"Graph PCA: dimensions={n_features}->{component_cap}, energy={cap_energy:.6f}, "
                    f"target={pca_energy:.6f} (component cap reached)"
                )
        else:
            target = torch.tensor(
                pca_energy,
                device=energy_cumsum.device,
                dtype=energy_cumsum.dtype,
            )
            keep_dim = int(torch.searchsorted(energy_cumsum, target).item()) + 1
            keep_dim = min(keep_dim, component_cap)
            retained_energy = float(energy_cumsum[keep_dim - 1].item())
            if log_fn is not None:
                log_fn(f"Graph PCA: dimensions={n_features}->{keep_dim}, energy={retained_energy:.6f}, target={pca_energy:.6f}")
    elif log_fn is not None:
        log_fn(f"Graph PCA: dimensions={n_features}->{keep_dim}, target=None")

    retained_components = components[:, :keep_dim]
    transformed = matmul_centered(retained_components)
    return transformed, mean, retained_components


def kernel_decomposition(
    kernel: Tensor,
    *,
    psd: bool = False,
    sq_bandwidths: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return spectral factors and eigenvalues of the Markov operator or variable-bandwidth Laplacian.

    When ``sq_bandwidths`` is ``None`` (default), decomposes the symmetric normalized
    affinity ``S = D^{-1/2} K D^{-1/2}`` and returns ``(Phi, lamb, Psi)`` where
    ``P = D^{-1} K = Phi @ diag(lamb) @ Psi`` and ``L_rw = I - P`` has eigenvalues
    ``1 - lamb`` in ``[0, 2]``.

    When ``sq_bandwidths`` (positive local squared bandwidths ``sigma_i^2``) is
    provided, decomposes the Berry-Harlim variable-bandwidth Laplacian
    ``L_vb = Sigma_hat^{-2} (I - D^{-1} K)`` with geometric-mean-normalized
    ``sigma_hat_i^2 = sigma_i^2 / exp(mean(log sigma^2))`` via the symmetric
    conjugate ``M^{-1/2} (D - K) M^{-1/2}`` (``M = diag(d * sigma_hat^2)``),
    returning ``(Phi, lap_eigs, Psi)`` with real nonnegative eigenvalues
    ``lap_eigs >= 0`` (pass ``laplacian_eigs=True`` to ``diffusion_embedding``).
    """

    if kernel.layout != torch.strided:
        kernel = kernel.to_dense()

    d = kernel.sum(dim=1)
    if sq_bandwidths is not None:
        sig = sq_bandwidths.to(device=kernel.device, dtype=torch.float64)
        if sig.ndim != 1 or sig.shape[0] != kernel.shape[0] or not torch.isfinite(sig).all() or (sig <= 0).any():
            raise ValueError("sq_bandwidths must be a 1D tensor of finite positive values matching kernel size.")
        log_mean = sig.log().mean()
        sig_hat = (sig.log() - log_mean).exp()
        m = d.double() * sig_hat
        km = m.sqrt()
        inv_km = torch.zeros_like(km)
        nonzero = km > 0
        inv_km[nonzero] = km[nonzero].reciprocal()

        L_sym = -kernel.double() * inv_km[:, None] * inv_km[None, :]
        diag_vals = torch.zeros_like(sig_hat)
        diag_vals[nonzero] = sig_hat[nonzero].reciprocal()
        L_sym.diagonal().add_(diag_vals)
        L_sym = (L_sym + L_sym.T) * 0.5

        lap_eigs, u = linalg.eigh(L_sym)
        lap_eigs = lap_eigs.clamp_min(0.0)
        idx = lap_eigs.argsort(descending=False)
        lap_eigs = lap_eigs[idx]
        u = u[:, idx]

        Phi = (u * inv_km[:, None]).to(dtype=kernel.dtype)
        Psi = (u.T * km[None, :]).to(dtype=kernel.dtype)
        return Phi, lap_eigs.to(dtype=kernel.dtype), Psi

    kd = d.sqrt()
    inv_kd = torch.zeros_like(kd)
    nonzero = kd > 0
    inv_kd[nonzero] = kd[nonzero].reciprocal()

    Mp = kernel * inv_kd[:, None] * inv_kd[None, :]
    Mp = (Mp + Mp.T) * 0.5

    lamb, u = linalg.eigh(Mp)

    idx = lamb.argsort(descending=True)
    lamb = lamb[idx].clamp(0.0 if psd else -1.0, 1.0)
    u = u[:, idx]

    Phi = u * inv_kd[:, None]
    Psi = u.T * kd[None, :]

    # Keep signed eigenvalues so L_rw = I - P has exact nonnegative spectrum (1 - lamb).
    return Phi, lamb, Psi


def select_spectral_dimension_peak_t(
    lamb: Tensor,
    *,
    laplacian_eigs: bool = False,
    t_min: float = 1.0,
    t_max: float = 200.0,
    n_grid: int = 400,
) -> float:
    """Select the diffusion time ``t*`` maximizing spectral dimension ``d_S(t)``.

    Used by ``t="auto"`` as the upper bound of the scale-invariant Haar interval
    ``(1.0, t*)`` (falling back to single-scale ``1.0`` when ``t* == 1.0``).
    Evaluates ``d_S(t) = -2 d(ln Tr(exp(-t L_rw))) / d(ln t)`` in closed form
    as ``2 t * sum(mu * exp(-t * mu)) / sum(exp(-t * mu))`` over a log-spaced
    grid ``[t_min, t_max]`` (default ``[1.0, 200.0]``). Falls back to ``1.0`` if
    all eigenvalues are zero.
    """
    for name, val in (("t_min", t_min), ("t_max", t_max)):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not torch.isfinite(torch.as_tensor(val, dtype=torch.float64, device="cpu"))
            or float(val) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive real number.")
    if float(t_max) <= float(t_min):
        raise ValueError("t_max must be strictly greater than t_min.")
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 2:
        raise ValueError("n_grid must be an integer >= 2.")

    if laplacian_eigs:
        mu = lamb.double().clamp_min(0.0)
    else:
        mu = (1.0 - lamb.double().clamp(-1.0, 1.0)).clamp(0.0, 2.0)
    if mu.numel() == 0 or not bool((mu > 0.0).any()):
        return 1.0

    ts = torch.logspace(
        torch.tensor(float(t_min), dtype=torch.float64).log10().item(),
        torch.tensor(float(t_max), dtype=torch.float64).log10().item(),
        n_grid,
        dtype=torch.float64,
        device=mu.device,
    )
    expo = torch.exp(-ts[:, None] * mu[None, :])
    z_t = expo.sum(dim=1).clamp_min(1e-300)
    num = (expo * mu[None, :]).sum(dim=1)
    d_s = 2.0 * ts * num / z_t
    best_idx = int(torch.argmax(d_s).item())
    return float(ts[best_idx].item())


def _validate_diffusion_times(
    t1: float | None,
    t2: float | None,
    t: float | tuple[float, float] | list[float] | None = None,
) -> None:
    """Validate the active single time or continuous diffusion interval (0 < t1 <= t2)."""
    if t is not None:
        if isinstance(t, (tuple, list)):
            if len(t) != 2:
                raise ValueError("t interval must be a 2-tuple (t1, t2) with 0 < t1 <= t2.")
            t1, t2 = t[0], t[1]
            t = None
    times = {"t": t} if t is not None else {"t1": t1, "t2": t2}
    for name, value in times.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a finite positive real number.")
        if not torch.isfinite(torch.as_tensor(value, dtype=torch.float64, device="cpu")) or float(value) <= 0.0:
            raise ValueError(f"{name} must be a finite positive real number.")
    if t is None and float(t2) < float(t1):
        raise ValueError("t2 must be greater than or equal to t1.")


def parse_diffusion_time_config(
    t: float | str | tuple[float, float] | list[float],
) -> tuple[str, None] | tuple[float, float]:
    """Validate and normalize a config ``t`` specification.

    Accepts ``"auto"``, a positive real scalar ``t``, or a 2-tuple/list
    ``(t1, t2)`` with ``0 < t1 <= t2``. Returns ``("auto", None)`` or
    ``(t_low, t_high)`` where ``t_low == t_high`` denotes single-scale diffusion.
    """
    if isinstance(t, str):
        if t != "auto":
            raise ValueError(
                "t must be 'auto', a finite positive real number, or a (t1, t2) pair with 0 < t1 <= t2."
            )
        return ("auto", None)
    if isinstance(t, (tuple, list)):
        if len(t) != 2:
            raise ValueError("t interval must be a 2-tuple (t1, t2) with 0 < t1 <= t2.")
        _validate_diffusion_times(t[0], t[1])
        return (float(t[0]), float(t[1]))
    _validate_diffusion_times(None, None, t)
    val = float(t)
    return (val, val)


_EULER_GAMMA = 0.577215664901532860606512090082402431


def _exp1_torch(x: Tensor) -> Tensor:
    """Evaluate the exponential integral E_1(x) for positive float64 tensors in pure PyTorch.

    Uses the power series for ``0 < x <= 1.5`` and the even-contracted continued
    fraction (modified Lentz) for ``x > 1.5``, achieving ~1e-15 relative accuracy
    on both CPU and CUDA without SciPy or host transfers.
    """
    x = x.to(dtype=torch.float64)
    out = torch.zeros_like(x)

    small = (x > 0.0) & (x <= 1.5)
    if bool(small.any()):
        xs = x[small]
        term = -xs
        series = term
        for k in range(2, 26):
            term = term * (-xs) / float(k)
            series = series + term / float(k)
        out[small] = -_EULER_GAMMA - torch.log(xs) - series

    large = (x > 1.5) & (x < 710.0)
    if bool(large.any()):
        xl = x[large]
        tiny = 1e-300
        b = xl + 1.0
        c = torch.full_like(xl, 1.0 / tiny)
        d = 1.0 / b
        h = d.clone()
        for k in range(1, 50):
            an = -float(k * k)
            b = b + 2.0
            d = an * d + b
            d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
            c = b + an / c
            c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
            d = 1.0 / d
            delta = d * c
            h = h * delta
            if bool((delta - 1.0).abs().max().item() < 1e-15):
                break
        out[large] = torch.exp(-xl) * h

    return out


def _haar_heat_spectral_filter(lap_eig: Tensor, t1: float, t2: float) -> Tensor:
    """Evaluate the scale-invariant log-time (Haar) heat spectral filter in float64.

    Computes ``(1 / ln(t2 / t1)) * integral_{t1}^{t2} exp(-s * mu) ds / s``
    in closed form via ``(E_1(t1 * mu) - E_1(t2 * mu)) / ln(t2 / t1)``,
    reducing smoothly to ``exp(-t1 * mu)`` when ``t1 == t2`` and ``1`` at ``mu == 0``.
    """
    if t1 == t2 or (t2 - t1) / t1 <= 1e-8:
        return torch.exp(-0.5 * (t1 + t2) * lap_eig)

    log_ratio = math.log(t2 / t1)
    out = torch.ones_like(lap_eig)
    small = (lap_eig > 0.0) & (t2 * lap_eig < 1e-4)
    if bool(small.any()):
        mu_s = lap_eig[small]
        series = torch.zeros_like(mu_s)
        fact = 1.0
        for k in range(1, 7):
            fact *= k
            coeff = ((-1.0) ** k) * (t2 ** k - t1 ** k) / (k * fact)
            series = series + coeff * (mu_s ** k)
        out[small] = 1.0 + series / log_ratio

    regular = t2 * lap_eig >= 1e-4
    if bool(regular.any()):
        mu_r = lap_eig[regular]
        out[regular] = (_exp1_torch(t1 * mu_r) - _exp1_torch(t2 * mu_r)) / log_ratio
    return out.clamp(0.0, 1.0)


def diffusion_embedding(
    Phi: Tensor,
    lamb: Tensor,
    Psi: Tensor,
    t: float | tuple[float, float] | list[float] = (1.0, 50.0),
    gamma: float = 0.0,
    *,
    laplacian_eigs: bool = False,
) -> Tensor:
    """Combine graph heat kernels exp(-s * (I - P)) under the scale-invariant Haar measure ds/s.

    ``t`` is a positive real scalar (single-scale ``exp(-t * (I - P))``) or a
    2-tuple ``(t1, t2)`` with ``0 < t1 <= t2`` (continuous log-time Haar heat
    integral ``(E_1(t1 * mu) - E_1(t2 * mu)) / ln(t2 / t1)`` on ``mu = 1 - lamb``,
    reducing smoothly to ``exp(-t1 * (I - P))`` when ``t1 == t2``).
    Because continuous-time heat semigroups are strictly positive on connected
    components without negative eigenvalue oscillations, ``gamma`` defaults to
    ``0.0`` (an optional uniform mixture proportion in ``[0, 1)``).
    """
    _validate_diffusion_times(None, None, t)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError("gamma must be a finite number in [0, 1).")
    if not torch.isfinite(torch.as_tensor(gamma, dtype=torch.float64, device="cpu")) or not 0 <= gamma < 1:
        raise ValueError("gamma must be a finite number in [0, 1).")
    N = Phi.size(0)

    if laplacian_eigs:
        lap_eig = lamb.double().clamp_min(0.0)
    else:
        lap_eig = (1.0 - lamb.double().clamp(-1.0, 1.0)).clamp(0.0, 2.0)
    if isinstance(t, (tuple, list)):
        t_low, t_high = float(t[0]), float(t[1])
    else:
        t_low = t_high = float(t)
    spectral_weights = _haar_heat_spectral_filter(lap_eig, t_low, t_high).to(dtype=lamb.dtype)
    R = torch.matmul(Phi * spectral_weights, Psi)

    R.clamp_(min=0)
    R /= R.sum(dim=1, keepdim=True)
    if gamma > 0:
        R.mul_(1 - gamma)
        R.add_(gamma / N)
    if not torch.isfinite(R).all():
        raise FloatingPointError(
            'Diffusion probabilities contain NaN or Inf; check for zero-degree nodes '
            'or numerical overflow in the diffusion spectrum.'
        )

    return R


@torch.no_grad()
def _classical_mds_top_eigsh(
    distances: Tensor,
    count: int,
    *,
    weights: Tensor | None = None,
    block_size: int = 1024,
) -> Tensor:
    """Memory-efficient exact top-k classical MDS via matrix-free ARPACK Lanczos."""
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, eigsh

    n = int(distances.shape[0])
    device = distances.device

    def d2_matvec(vec: Tensor) -> Tensor:
        out = torch.empty(n, device=device, dtype=torch.float64)
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            chunk = distances[start:end].double()
            out[start:end] = (chunk * chunk) @ vec
        return out

    v0 = np.random.default_rng(0).standard_normal(n)

    if weights is None:
        def gram_mv_np(x_np: np.ndarray) -> np.ndarray:
            x = torch.as_tensor(x_np, device=device, dtype=torch.float64)
            h = x - x.mean()
            y = d2_matvec(h)
            z = -0.5 * (y - y.mean())
            return z.cpu().numpy()

        op = LinearOperator((n, n), matvec=gram_mv_np, dtype=np.float64)
        vals_np, vecs_np = eigsh(op, k=count, which="LA", tol=1e-8, v0=v0)
        order = np.argsort(vals_np)[::-1]
        top_vals = torch.as_tensor(vals_np[order].copy(), device=device, dtype=torch.float64).clamp_min(0.0)
        top_vecs = torch.as_tensor(vecs_np[:, order].copy(), device=device, dtype=torch.float64)
        return top_vecs * top_vals.sqrt()[None, :]

    w = weights / weights.sum()
    sw = w.sqrt()

    def gram_apply(u: Tensor) -> Tensor:
        h = u - u.sum() * w
        y = d2_matvec(h)
        return -0.5 * (y - torch.dot(w, y))

    def gram_sym_mv_np(x_np: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(x_np, device=device, dtype=torch.float64)
        z = sw * gram_apply(sw * x)
        return z.cpu().numpy()

    op = LinearOperator((n, n), matvec=gram_sym_mv_np, dtype=np.float64)
    vals_np, vecs_np = eigsh(op, k=count, which="LA", tol=1e-8, v0=v0)
    order = np.argsort(vals_np)[::-1]
    top_vals = torch.as_tensor(vals_np[order].copy(), device=device, dtype=torch.float64).clamp_min(0.0)
    top_vecs = torch.as_tensor(vecs_np[:, order].copy(), device=device, dtype=torch.float64)
    pos_mode = top_vals > 0.0
    safe_sqrt = torch.where(pos_mode, top_vals.sqrt(), torch.ones_like(top_vals))
    cols = [gram_apply(sw * top_vecs[:, j]) / safe_sqrt[j] for j in range(count)]
    coordinates = torch.stack(cols, dim=1)
    return coordinates * pos_mode.to(coordinates.dtype)[None, :]


def initialize_y_with_classical_mds(
    distances: Tensor,
    output_dim: int = 2,
    *,
    weights: Tensor | None = None,
) -> Tensor:
    """Double-center squared distances and retain the largest positive modes.

    When ``weights`` (nonnegative, positive sum) is provided, performs weighted
    classical MDS so landmark initialization matches sample-level classical MDS /
    PCA; zero-weight nodes are placed via exact Nystrom projection without NaN.
    Eigenvectors can differ by a rotation/reflection across backends; their
    Gram matrix is the relevant comparison. Missing dimensions are zero-padded.
    """
    if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim < 1:
        raise ValueError("output_dim must be a positive integer.")
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1] or not len(distances):
        raise ValueError("distances must be a nonempty square matrix.")
    n = len(distances)
    if n > 4096:
        for start in range(0, n, 1024):
            end = min(start + 1024, n)
            row_chunk = distances[start:end]
            if not torch.isfinite(row_chunk).all() or (row_chunk < 0).any():
                raise ValueError("distances must be finite and nonnegative.")
            if not torch.allclose(row_chunk, distances[:, start:end].T, atol=1e-6, rtol=1e-5):
                raise ValueError("distances must be symmetric.")
    else:
        if not torch.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("distances must be finite and nonnegative.")
        if not torch.allclose(distances, distances.T, atol=1e-6, rtol=1e-5):
            raise ValueError("distances must be symmetric.")
    count = min(output_dim, n)
    w_validated: Tensor | None = None
    if weights is not None:
        if not isinstance(weights, Tensor) or weights.ndim != 1 or weights.shape[0] != n:
            raise ValueError(f"weights must be a 1D tensor of length {n}.")
        w_validated = weights.to(device=distances.device, dtype=torch.float64)
        if not torch.isfinite(w_validated).all() or (w_validated < 0).any() or float(w_validated.sum()) <= 0.0:
            raise ValueError("weights must be finite, nonnegative, and have positive sum.")

    if n > 4096 and count < n - 1:
        coordinates = _classical_mds_top_eigsh(distances, count, weights=w_validated)
    else:
        # Double precision avoids losing small positive modes when centering.
        squared = distances.double().square()
        if w_validated is None:
            gram = -0.5 * (squared - squared.mean(0, keepdim=True)
                           - squared.mean(1, keepdim=True) + squared.mean())
            values, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
            coordinates = vectors[:, -count:].flip(1) * values[-count:].flip(0).clamp_min(0).sqrt()
        else:
            w = w_validated / w_validated.sum()
            row_mean = (squared @ w)[:, None]
            col_mean = (w @ squared)[None, :]
            grand_mean = w @ squared @ w
            gram = -0.5 * (squared - row_mean - col_mean + grand_mean)
            sw = w.sqrt()
            gram_sym = gram * sw[:, None] * sw[None, :]
            values, vectors = torch.linalg.eigh((gram_sym + gram_sym.T) * 0.5)
            top_vals = values[-count:].flip(0).clamp_min(0.0)
            top_vecs = vectors[:, -count:].flip(1)
            pos_mode = top_vals > 0.0
            safe_sqrt = torch.where(pos_mode, top_vals.sqrt(), torch.ones_like(top_vals))
            # Exact for w > 0 (equals W^{-1/2} V Lambda^{1/2}) and exact Nystrom projection for w == 0.
            coordinates = (gram @ (sw[:, None] * top_vecs)) / safe_sqrt[None, :]
            coordinates = coordinates * pos_mode.to(coordinates.dtype)[None, :]
    coordinates = torch.nn.functional.pad(coordinates, (0, output_dim - count))
    dtype = distances.dtype if distances.is_floating_point() else torch.float32
    return coordinates.to(dtype=dtype).contiguous()


@torch.no_grad()
def initialize_y_with_log_similarity(
    probabilities: Tensor,
    output_dim: int = 2,
    *,
    threshold: float = 1e-12,
    fallback_features: Tensor | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> Tensor:
    """Take the largest positive eigenpairs of log G without double centering.

    These low-dimensional coordinates initialize a layout, not an exact
    Euclidean realization of sqrt(-2 log G).
    """
    if output_dim < 1:
        raise ValueError("output_dim must be positive.")
    matrix = diffusion_similarity(probabilities, eps=threshold)
    matrix.clamp_min_(threshold).log_()
    matrix.fill_diagonal_(0)
    n = int(matrix.shape[0])
    count = min(output_dim, n)
    if n > 4096 and count < n - 1:
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, eigsh

        device = matrix.device

        def mv_np(x_np: np.ndarray) -> np.ndarray:
            x = torch.as_tensor(x_np, device=device, dtype=torch.float64)
            out = torch.empty(n, device=device, dtype=torch.float64)
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                out[start:end] = matrix[start:end].double() @ x
            return out.cpu().numpy()

        v0 = np.random.default_rng(0).standard_normal(n)
        vals_np, vecs_np = eigsh(LinearOperator((n, n), matvec=mv_np, dtype=np.float64), k=count, which="LA", tol=1e-8, v0=v0)
        order = np.argsort(vals_np)[::-1]
        values = torch.as_tensor(vals_np[order].copy(), device=device, dtype=matrix.dtype)
        vectors = torch.as_tensor(vecs_np[:, order].copy(), device=device, dtype=matrix.dtype)
        positive = torch.nonzero(values > threshold, as_tuple=True)[0]
    else:
        matrix = (matrix + matrix.T) * 0.5
        matrix.fill_diagonal_(0)
        values, vectors = torch.linalg.eigh(matrix)
        positive = torch.nonzero(values > threshold, as_tuple=True)[0].flip(0)[:output_dim]
    coordinates = matrix.new_zeros((n, output_dim))
    if positive.numel():
        coordinates[:, :len(positive)] = vectors[:, positive] * values[positive].sqrt()
    else:
        if log_fn is not None:
            log_fn("log G has no usable positive eigenvalues; using feature PCA initialization.")
        if fallback_features is not None and len(matrix) > 1:
            features = fallback_features.reshape(len(matrix), -1).to(matrix)
            coordinates = initialize_y_with_pca(features, output_dim=output_dim)
    return coordinates.detach()


def _standardize_layout_axes(embedding: Tensor) -> Tensor:
    """Isotropically scale layout coordinates in float64 so the leading axis has std=10.

    Uniform scaling preserves the natural principal-component aspect ratio
    (matching metric PCA and umap-learn ``init='pca'``) without overflow on large ranges.
    """
    if not torch.isfinite(embedding).all():
        raise ValueError("Layout embedding must contain finite values.")
    if len(embedding) <= 1:
        return torch.zeros_like(embedding)
    centered = embedding.double() - embedding.double().mean(0)
    max_extent = centered.abs().max()
    if max_extent <= 0:
        return torch.zeros_like(embedding)
    scaled = centered / max_extent
    max_std = scaled.std(0).max()
    if max_std <= 0:
        return torch.zeros_like(embedding)
    result = (scaled / max_std * 10.0).to(embedding)
    if not torch.isfinite(result).all():
        raise ValueError("Standardized layout coordinates must be finite.")
    return result


def initialize_y_with_pca(X: Tensor, output_dim: int = 2) -> Tensor:
    """Return standardized PCA coordinates, padding unavailable dimensions with zero."""
    if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim < 1:
        raise ValueError("output_dim must be a positive integer.")
    if X.dim() < 2 or X.shape[0] < 1 or X.numel() == 0:
        raise ValueError("PCA initialization requires nonempty samples and features.")
    X = X.reshape(X.shape[0], -1)
    if X.dtype not in (torch.float32, torch.float64):
        X = X.float()
    if not torch.isfinite(X).all():
        raise ValueError("PCA initialization requires finite features.")
    if X.shape[0] == 1:
        return X.new_zeros((1, output_dim))
    X_centered = X - X.mean(dim=0)
    rank = min(output_dim, X.shape[0] - 1, X.shape[1])
    q_search = min(rank + 6, X.shape[0] - 1, X.shape[1])
    _, singular_values, V = torch.pca_lowrank(X_centered, q=q_search, center=False)
    singular_values = singular_values[:rank]
    V = V[:, :rank]
    embedding = torch.matmul(X_centered, V)
    # Discard numerically null modes before standardization can amplify them.
    cutoff = singular_values.max() * (max(X_centered.shape) * torch.finfo(X.dtype).eps)
    embedding[:, singular_values <= cutoff] = 0
    y_init = _standardize_layout_axes(embedding)

    return torch.nn.functional.pad(y_init, (0, output_dim - rank))
