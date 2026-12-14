# GeoTrinity

**GeoTrinity** (`geotrinity`) is a Python package and experiment suite for diffusion-geometry-regularized Transformer representation learning, parametric Local MDS (LMDS) visualization, zero-training closed-loop causal forecasting, and variance-preserving neural trajectory generation.

## Repository Structure

```text
GeoTrinity/
├── src/geotrinity/           # Core package (Trinity, TimeTrinity, configs, layouts, evaluation)
├── general_data_analysis/    # General data (MNIST, USPS) training, evaluation, and figures
├── monkey_analysis/          # Monkey M1 (Active/Passive) training, dynamics, generation, and figures
├── rat_analysis/             # Rat CA1 (Achilles, Buddy, Cicero, Gatsby) training, eval, and figures
├── baselines/                # Isolated baseline environments (baselines/pixi.toml) and runners
├── pyproject.toml            # Python package metadata and pip dependencies (Python >= 3.10)
└── pixi.toml                 # Pixi GPU/CPU workspace for GeoTrinity
```

## Core API (`src/geotrinity/`)

- `Trinity`: Representation learning, reconstruction, interpolation, and parametric LMDS layout for general data.
- `TimeTrinity`: Delay-embedding representation learning, zero-training closed-loop causal forecasting (`forecast(method="closed_loop")`), and variance-preserving trial interpolation (`interpolate_trials(mode="vp")`) for multivariate time-series data.
- `DefaultConfig` / `TimeSeriesConfig`: Dataclass configurations (`geotrinity.config`).

## Installation

### Option 1: `pip` (Python `>= 3.10`)

```bash
# Core package (torch, numpy, matplotlib, tqdm)
python -m pip install -e .

# Recommended: include evaluation, analysis, and optional UMAP extras
python -m pip install -e '.[umap,evaluation]'
```

### Option 2: `pixi` (Linux GPU / CPU)

```bash
pixi install -e gpu        # CUDA 13.2 environment (or: pixi install -e cpu)
pixi run -e gpu check-science
pixi run -e gpu check-gpu
```

### Option 3: Isolated Baseline Environments

All comparison baselines (`CEBRA`, `MARBLE`, `BCNE`, `T-PHATE`, `Diffusion Maps`, `PHATE`, `DTNE`, `UMAP`, `openTSNE`, `Transformer AE`, `Wasserstein Wormhole`) are isolated under `baselines/pixi.toml` with zero cross-dependency on `src/geotrinity/`. See [`baselines/README.md`](baselines/README.md).

## Quick Start

```python
from geotrinity import Trinity, TimeTrinity

# General data
model = Trinity(train_data=data, seed=123, neighbor_k=10)
model.prepare_diffusion_space()
model.train_transformer()
latent = model.encode(data)
layout = model.fit_latent_layout(latent)

# Multivariate time-series data
ts_model = TimeTrinity(train_data=trials, time_steps=10, tau=1, seed=123)
ts_model.prepare_delay_diffusion_space()
ts_model.train_transformer()

# Zero-training closed-loop causal forecasting
future_series, future_latent = ts_model.forecast(
    history, pred_len=100, method="closed_loop", return_latent=True
)

# Variance-preserving trial generation (default mode="vp")
generated = ts_model.interpolate_trials(trial_ids=pool_ids, n_samples=20, seed=123)
```

## Data Layout & Experiment Guides

Place datasets under `data/` (ignored by Git); all outputs are written under `results/`:
- `data/general_data/`: MNIST / USPS arrays (auto-downloaded via `torchvision` where applicable)
- `data/monkey/`: `spike_{active,passive}.npy`, `label_{active,passive}_{ang,pos}.npy`
- `data/rat/`: `achilles.jl`, `buddy.jl`, `cicero.jl`, `gatsby.jl`

Domain CLI guides:
- General data (MNIST & USPS): [`general_data_analysis/README.md`](general_data_analysis/README.md)
- Monkey motor cortex M1: [`monkey_analysis/README.md`](monkey_analysis/README.md)
- Rat hippocampal CA1: [`rat_analysis/README.md`](rat_analysis/README.md)
- Baseline algorithms & environments: [`baselines/README.md`](baselines/README.md)

## Third-Party Attribution

`geotrinity.parametric_umap` vendors a locally modified PyTorch implementation based on [fcarli/parametric_umap](https://github.com/fcarli/parametric_umap) under the BSD-3-Clause license (see `src/geotrinity/parametric_umap/LICENSE` and `UPSTREAM.md`).
