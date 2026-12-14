# Baselines: Isolated Comparison Algorithms & Environments

All algorithms compared against GeoTrinity are installed and executed strictly inside `baselines/`, completely isolated from the GeoTrinity core package (`src/geotrinity/`) and root Pixi environment (`pixi.toml`).

- **Zero `geotrinity` imports inside `baselines/`**: baseline runners only load input/shared data, fit/train each method, and export standardized artifacts (`.npy`, `.npz`, `.csv`, `.json`, and native checkpoints) under `results/`.
- **Zero baseline package dependencies in GeoTrinity's environment**: unified evaluation and paper plotting run in the GeoTrinity root environment (`general_data_analysis/`, `monkey_analysis/`, `rat_analysis/`) by reading the exported files from `results/`.

---

## 1. Environment Matrix (`baselines/pixi.toml`)

All commands below assume Pixi is installed and `--manifest-path baselines/pixi.toml` (or running inside `baselines/`).

| Environment | Python | Algorithms Covered | Main Frameworks | Check Task |
|---|---|---|---|---|
| `cebra` | 3.12.* | CEBRA (Monkey, Rat) | PyTorch 2.8.0 (cu129), `cebra` | `pixi run -e cebra cebra-check` |
| `marble` | 3.12.* | MARBLE (Monkey, Rat) | PyTorch 2.8.0 (cu129), PyG 2.3.1, GitHub `MARBLE` | `pixi run -e marble marble-check` |
| `bcne` | 3.9 | BCNE (Monkey, Rat) | TensorFlow 2.5.1, CUDA 11.8, `bcne-install` | `pixi run -e bcne bcne-check` |
| `tphate` | 3.12.* | T-PHATE (Monkey, Rat) | CPU PyPI `tphate` | `pixi run -e tphate tphate-check` |
| `dr` | 3.11.* | Diffusion Maps (pure SciPy), PHATE, DTNE, UMAP, t-SNE (`openTSNE`), Transformer AE | PyTorch 2.13 (cu132), `phate`, local `dtne-0.9.0` wheel, `opentsne`, `umap-learn` | `pixi run -e dr check-dr` |
| `ww` | 3.10.* | Wasserstein Wormhole (MNIST) | JAX 0.6.2 (CUDA 12), `wassersteinwormhole==0.3.7` | `pixi run -e ww check-ww` |

### Install & Verify Environments

```bash
cd baselines
pixi install -e cebra
pixi install -e marble
pixi install -e bcne && pixi run -e bcne bcne-install
pixi install -e tphate
pixi install -e dr
pixi install -e ww
```

Run checks:

```bash
cd baselines
pixi run -e cebra cebra-check
pixi run -e marble marble-check
pixi run -e bcne bcne-check
pixi run -e tphate tphate-check
pixi run -e dr check-dr
pixi run -e ww check-ww
```

---

## 2. Directory Layout

```text
baselines/
├── pixi.toml
├── pixi.lock
├── dtne-0.9.0-py3-none-any.whl
├── transformer_ae/
│   ├── __init__.py
│   └── transformer_ae.py
├── general_data/
│   ├── common.py                   # Shared helpers + pure-SciPy adaptive-Gaussian Diffusion Maps
│   ├── run_mnist_manifold.py       # 60k MNIST: diffusion_maps, phate, dtne, umap (dr)
│   ├── run_agnews_dr.py            # MNIST / AG News appendix 2D: diffusion_maps, phate, dtne, tsne, umap (dr)
│   ├── run_mnist_wormhole.py       # MNIST Wasserstein Wormhole train & export (ww)
│   ├── run_mnist_transformer_ae.py # MNIST Transformer AE train & export (dr)
│   └── run_all.sh
├── monkey/
│   ├── common.py                   # Full, held-out 80/20 eval (`heldout_cli`), and hidden-feature export contracts
│   ├── run_{cebra,marble,bcne,tphate}.py
│   ├── run_{cebra,marble,bcne}_eval.py
│   └── run_all.sh                  # Supports --mode full | eval | export-hidden
└── rat/
    ├── common.py                   # Full/eval CLI and multi-rat/seed hidden-feature export
    ├── run_{cebra,marble,bcne,tphate}.py
    └── run_all.sh                  # Supports --mode full | eval | export-hidden
```

---

## 3. Running General-Data Baselines (`results/general_data/<dataset>/<method>/<seed>/`)

### 3.1 Prepare Shared Data (GeoTrinity Environment)

```bash
# For 60k MNIST manifold distance comparison:
pixi run -e gpu python general_data_analysis/run_plot_calc.py manifold-prepare
pixi run -e gpu python general_data_analysis/run_train_mnist_eval.py --mode manifold --seeds 123

# For MNIST generation / interpolation / appendix comparison:
pixi run -e gpu python general_data_analysis/run_train_mnist_eval.py --mode both --seeds 123 456 789
pixi run -e gpu python general_data_analysis/run_plot_calc.py evaluate --seeds 123 456 789
```

### 3.2 Run All or Selected Baselines (Isolated `baselines` Environments)

```bash
# Run all general-data baselines:
bash baselines/general_data/run_all.sh --output results/general_data --seeds 123 456 789 --manifold-seeds 123

# Or run individual scripts directly:
pixi run --manifest-path baselines/pixi.toml -e dr \
  python baselines/general_data/run_mnist_manifold.py --output results/general_data --seeds 123

pixi run --manifest-path baselines/pixi.toml -e dr \
  python baselines/general_data/run_mnist_transformer_ae.py --output results/general_data --seeds 123 456 789

pixi run --manifest-path baselines/pixi.toml -e ww \
  python baselines/general_data/run_mnist_wormhole.py --output results/general_data --seeds 123 456 789

pixi run --manifest-path baselines/pixi.toml -e dr \
  python baselines/general_data/run_agnews_dr.py --output results/general_data --seeds 123 456 789
```

### 3.3 Unified Evaluation & Plotting (GeoTrinity Environment)

```bash
# Evaluate 60k MNIST manifold comparison and render figures:
pixi run -e gpu python general_data_analysis/run_plot_calc.py manifold-evaluate --methods all --output results/general_data --seeds 123
pixi run -e gpu python general_data_analysis/run_plot.py --manifold --output results/general_data --manifold-seeds 123

# Evaluate Wormhole, Transformer AE, and appendix 2D methods, then render Figure 2:
pixi run -e gpu python general_data_analysis/run_plot_calc.py evaluate-baselines --output results/general_data --seeds 123 456 789
pixi run -e gpu python general_data_analysis/run_plot.py --output results/general_data --include-baselines --seeds 123 456 789
```

---

## 4. Running Monkey Baselines (`results/monkey/<method>/`)

```bash
# Full descriptive runs (averaged_trials & individual_trials; 2D for all seeds, 3D for seed 123):
MONKEY_GPU_IDS=0,1 bash baselines/monkey/run_all.sh --mode full --skip-complete

# Chronological 80/20 held-out whole-trial eval (cebra, marble, bcne):
MONKEY_GPU_IDS=0,1 bash baselines/monkey/run_all.sh --mode eval --skip-complete

# Extract pre-output hidden activations from saved full-data individual_trials models:
MONKEY_GPU_IDS=0,1 bash baselines/monkey/run_all.sh --mode export-hidden --skip-complete
```

Then run unified Monkey calculation & plotting in the GeoTrinity environment:

```bash
python monkey_analysis/run_plot_calc.py individual --methods all
python monkey_analysis/run_plot_calc.py eval --methods all
python monkey_analysis/run_plot_main.py --seed 123
```

---

## 5. Running Rat Baselines (`results/rat/<method>/`)

```bash
# Full-recording fits (cebra, marble, bcne, tphate; T-PHATE skips Cicero):
RAT_GPU_IDS=0,1 bash baselines/rat/run_all.sh --mode full --skip-complete

# Chronological 80/20 held-out eval fits (cebra, marble, bcne):
RAT_GPU_IDS=0,1 bash baselines/rat/run_all.sh --mode eval --skip-complete

# Extract pre-output hidden activations for all saved animals/seeds/modes:
RAT_GPU_IDS=0,1 bash baselines/rat/run_all.sh --mode export-hidden
```

Then run unified Rat calculation & plotting in the GeoTrinity environment:

```bash
python rat_analysis/run_plot_calc.py all --methods all --device cuda
python rat_analysis/run_plot_main.py
```

---

## 6. Notes on Specific Methods

- **Diffusion Maps**: Both `run_mnist_manifold.py` and `run_agnews_dr.py` share the unified pure-SciPy adaptive-Gaussian sparse implementation in `baselines/general_data/common.py` (`pydiffmap` is not required).
- **BCNE**: Official source is fetched into `baselines/.pixi/sources/BCNE/` via `pixi run -e bcne bcne-install`, which automatically patches `spatial_pro.py`'s `range(0, numCell-1)` loop to `range(0, numCell)`.
- **T-PHATE**: Runs on CPU only; supports `full` mode on Rat (skipping Cicero due to 32-bit full-SVD limits) and `averaged_trials` on Monkey.
