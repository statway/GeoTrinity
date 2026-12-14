"""Classical time-series and neural population generation baselines for Monkey individual_trials.

Provides fair, standardized implementations of:
  1. PCA-Gaussian (functional PCA linear latent Gaussian sampling per direction)
  2. Conditional Seq-VAE (1D-CNN variational autoencoder conditioned on direction)
  3. Conditional 1D-DDPM (1D-UNet denoising diffusion probabilistic model conditioned on direction)
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA


def generate_pca_gaussian(
    real: np.ndarray,
    labels: np.ndarray,
    n_per_direction: int,
    seed: int = 123,
    variance_keep: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit per-direction PCA and sample from the fitted diagonal Gaussian in PC space."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_time, n_ch = real.shape[1], real.shape[2]
    synth_list, label_list = [], []
    for d in range(8):
        x_d = real[labels == d].reshape(-1, n_time * n_ch).astype(np.float64)
        max_comp = max(1, min(len(x_d) - 1, 20))
        pca = PCA(n_components=max_comp, svd_solver='full', random_state=seed + d)
        scores = pca.fit_transform(x_d)
        cum = np.cumsum(pca.explained_variance_ratio_)
        k = int(np.searchsorted(cum, variance_keep) + 1)
        k = max(1, min(k, max_comp))
        std_k = np.sqrt(np.maximum(pca.explained_variance_[:k], 1e-12))
        z = rng.normal(0.0, 1.0, size=(n_per_direction, k)) * std_k[None, :]
        recon = pca.mean_[None, :] + z @ pca.components_[:k]
        synth_list.append(recon.reshape(n_per_direction, n_time, n_ch).astype(np.float32))
        label_list.extend([d] * n_per_direction)
    elapsed = time.perf_counter() - t0
    return np.concatenate(synth_list, axis=0), np.asarray(label_list, dtype=np.int64), elapsed


class _SeqVAE(nn.Module):
    """Direction-conditioned 1D-CNN variational autoencoder for (B, C=65, T=600) neural trials."""

    def __init__(self, n_channels: int = 65, n_classes: int = 8, latent_dim: int = 48):
        super().__init__()
        self.n_classes = n_classes
        self.cond_emb = nn.Embedding(n_classes, 16)
        self.enc = nn.Sequential(
            nn.Conv1d(n_channels + 16, 96, kernel_size=7, stride=2, padding=3),  # 600 -> 300
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv1d(96, 128, kernel_size=5, stride=2, padding=2),              # 300 -> 150
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2),             # 150 -> 75
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.enc_pool = nn.Conv1d(128, 32, kernel_size=3, stride=3, padding=0)   # 75 -> 25
        self.fc_mu = nn.Linear(32 * 25, latent_dim)
        self.fc_logvar = nn.Linear(32 * 25, latent_dim)

        self.fc_dec = nn.Linear(latent_dim + 16, 128 * 75)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(128, 128, kernel_size=4, stride=2, padding=1),    # 75 -> 150
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.ConvTranspose1d(128, 96, kernel_size=4, stride=2, padding=1),     # 150 -> 300
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.ConvTranspose1d(96, n_channels, kernel_size=4, stride=2, padding=1),  # 300 -> 600
        )

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cond_emb(y).unsqueeze(-1).expand(-1, -1, x.shape[-1])
        h = self.enc_pool(self.enc(torch.cat([x, c], dim=1)))
        flat = h.reshape(x.shape[0], -1)
        return self.fc_mu(flat), self.fc_logvar(flat).clamp(-8.0, 4.0)

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.cond_emb(y)
        h = self.fc_dec(torch.cat([z, c], dim=1)).reshape(z.shape[0], 128, 75)
        return self.dec(h)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encode(x, y)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return self.decode(z, y), mu, logvar


def train_and_generate_seq_vae(
    real: np.ndarray,
    labels: np.ndarray,
    n_per_direction: int,
    seed: int = 123,
    device: str = 'cuda',
    epochs: int = 300,
    batch_size: int = 32,
    beta_max: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train conditional Seq-VAE on standardized real trials and sample synthetic trials from prior."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    # Channel-wise standardization
    mean = real.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(real.std(axis=(0, 1), keepdims=True), 1e-4)
    x_norm = ((real - mean) / std).transpose(0, 2, 1).astype(np.float32)  # (N, C, T)

    x_t = torch.from_numpy(x_norm).to(dev)
    y_t = torch.from_numpy(labels.astype(np.int64)).to(dev)
    n_samples = len(x_t)

    model = _SeqVAE(n_channels=real.shape[2], n_classes=8, latent_dim=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_train0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples, device=dev)
        beta = beta_max * min(1.0, (ep + 1) / max(1, epochs // 3))
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_t[idx], y_t[idx]
            recon, mu, logvar = model(xb, yb)
            recon_loss = F.mse_loss(recon, xb)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t_train0

    t_gen0 = time.perf_counter()
    model.eval()
    synth_list, label_list = [], []
    with torch.no_grad():
        for d in range(8):
            z = torch.randn((n_per_direction, 48), device=dev)
            yd = torch.full((n_per_direction,), d, dtype=torch.long, device=dev)
            gen = model.decode(z, yd).cpu().numpy().transpose(0, 2, 1)  # (K, T, C)
            gen = gen * std + mean
            synth_list.append(gen.astype(np.float32))
            label_list.extend([d] * n_per_direction)
    gen_sec = time.perf_counter() - t_gen0
    return np.concatenate(synth_list, axis=0), np.asarray(label_list, dtype=np.int64), train_sec, gen_sec


class _SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class _ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class _UNet1D(nn.Module):
    """Lightweight conditional 1D-UNet for DDPM on (B, C=65, T=600) neural trials."""

    def __init__(self, n_channels: int = 65, n_classes: int = 8, base_ch: int = 64, emb_dim: int = 128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            _SinusoidalPosEmb(emb_dim),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.cond_emb = nn.Embedding(n_classes, emb_dim)

        self.in_conv = nn.Conv1d(n_channels, base_ch, kernel_size=5, padding=2)
        self.d1 = _ResBlock1D(base_ch, base_ch, emb_dim)
        self.down1 = nn.Conv1d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)       # 600 -> 300
        self.d2 = _ResBlock1D(base_ch * 2, base_ch * 2, emb_dim)
        self.down2 = nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)   # 300 -> 150
        self.d3 = _ResBlock1D(base_ch * 2, base_ch * 2, emb_dim)
        self.down3 = nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)   # 150 -> 75

        self.mid = _ResBlock1D(base_ch * 2, base_ch * 2, emb_dim)

        self.up3 = nn.ConvTranspose1d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)  # 75 -> 150
        self.u3 = _ResBlock1D(base_ch * 4, base_ch * 2, emb_dim)
        self.up2 = nn.ConvTranspose1d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)  # 150 -> 300
        self.u2 = _ResBlock1D(base_ch * 4, base_ch, emb_dim)
        self.up1 = nn.ConvTranspose1d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)          # 300 -> 600
        self.u1 = _ResBlock1D(base_ch * 2, base_ch, emb_dim)
        self.out_conv = nn.Conv1d(base_ch, n_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(t) + self.cond_emb(y)
        h0 = self.in_conv(x)
        h1 = self.d1(h0, emb)
        h2 = self.d2(self.down1(h1), emb)
        h3 = self.d3(self.down2(h2), emb)
        hm = self.mid(self.down3(h3), emb)
        u = self.u3(torch.cat([self.up3(hm), h3], dim=1), emb)
        u = self.u2(torch.cat([self.up2(u), h2], dim=1), emb)
        u = self.u1(torch.cat([self.up1(u), h1], dim=1), emb)
        return self.out_conv(u)


def train_and_generate_ddpm_1d(
    real: np.ndarray,
    labels: np.ndarray,
    n_per_direction: int,
    seed: int = 123,
    device: str = 'cuda',
    epochs: int = 600,
    batch_size: int = 32,
    n_steps: int = 200,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train conditional 1D-DDPM on standardized real trials and sample synthetic trials via reverse diffusion."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    mean = real.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(real.std(axis=(0, 1), keepdims=True), 1e-4)
    x_norm = ((real - mean) / std).transpose(0, 2, 1).astype(np.float32)  # (N, C, T)

    x_t = torch.from_numpy(x_norm).to(dev)
    y_t = torch.from_numpy(labels.astype(np.int64)).to(dev)
    n_samples = len(x_t)

    # Standard Nichol & Dhariwal (2021) cosine schedule so alpha_bar reaches ~0 cleanly at T=200
    steps = torch.arange(n_steps + 1, device=dev, dtype=torch.float64) / n_steps
    f_t = torch.cos((steps + 0.008) / 1.008 * (math.pi / 2.0)).pow(2)
    alpha_bar_full = f_t / f_t[0]
    betas = (1.0 - alpha_bar_full[1:] / alpha_bar_full[:-1]).clamp(1e-4, 0.999).float()
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
    posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar).clamp_min(1e-6)
    sqrt_ab = torch.sqrt(alpha_bar)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alpha_bar)

    model = _UNet1D(n_channels=real.shape[2], n_classes=8, base_ch=64, emb_dim=128).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_train0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=dev)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_t[idx], y_t[idx]
            tb = torch.randint(0, n_steps, (len(xb),), device=dev)
            eps = torch.randn_like(xb)
            noisy = sqrt_ab[tb].view(-1, 1, 1) * xb + sqrt_one_minus_ab[tb].view(-1, 1, 1) * eps
            pred_x0 = model(noisy, tb, yb)
            loss = F.mse_loss(pred_x0, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t_train0

    t_gen0 = time.perf_counter()
    model.eval()
    synth_list, label_list = [], []
    with torch.no_grad():
        for d in range(8):
            x_cur = torch.randn((n_per_direction, real.shape[2], real.shape[1]), device=dev)
            yd = torch.full((n_per_direction,), d, dtype=torch.long, device=dev)
            for step in reversed(range(n_steps)):
                t_vec = torch.full((n_per_direction,), step, dtype=torch.long, device=dev)
                x0_pred = model(x_cur, t_vec, yd).clamp(-6.0, 6.0)
                ab_t = alpha_bar[step]
                ab_prev = alpha_bar_prev[step]
                if step > 0:
                    coef1 = betas[step] * torch.sqrt(ab_prev) / (1.0 - ab_t).clamp_min(1e-6)
                    coef2 = (1.0 - ab_prev) * torch.sqrt(alphas[step]) / (1.0 - ab_t).clamp_min(1e-6)
                    mean_pred = coef1 * x0_pred + coef2 * x_cur
                    x_cur = mean_pred + torch.sqrt(posterior_var[step].clamp_min(1e-12)) * torch.randn_like(x_cur)
                else:
                    x_cur = x0_pred
            gen = x_cur.cpu().numpy().transpose(0, 2, 1) * std + mean
            synth_list.append(gen.astype(np.float32))
            label_list.extend([d] * n_per_direction)
    gen_sec = time.perf_counter() - t_gen0
    return np.concatenate(synth_list, axis=0), np.asarray(label_list, dtype=np.int64), train_sec, gen_sec
