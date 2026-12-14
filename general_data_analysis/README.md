# General-Data Analysis (MNIST & USPS)

All runnable entrypoints for non-temporal general data live in `general_data_analysis/` and write outputs under `results/general_data/<dataset>/<method>/`.

## Entrypoints

- **Training** (`run_train.py` + 3 standalone wrappers with editable `CONFIG = DefaultConfig(...)`):
  - `run_train.py <mnist|usps|mnist-eval|mnist-manifold> [args...]`
  - `run_train_mnist.py` — MNIST training, layouts, and 0-to-1 interpolation
  - `run_train_usps.py` — USPS training, layouts, and 0-to-1 interpolation
  - `run_train_mnist_eval.py` — MNIST evaluation (`full`, `no_structure`, `both`) and 60k manifold (`--mode manifold`)
- **Calculation / Evaluation**: `run_plot_calc.py <task> [args...]`
- **Plotting**:
  - `run_plot.py` — MNIST evaluation & 60k manifold comparison plots
  - `run_plot_main.py` — main figure (`--figure main`, default), GeoTrinity overview schematic (`--figure overview`), and Transformer capabilities schematic (`--figure transformer-capabilities`)
  - `run_plot_supp.py` — supplementary figure S1 (`--figure S1`, default) and 3D-to-2D tetrahedron projection schematic (`--figure tetrahedron`)

## Commands

```bash
# 1. Training
python general_data_analysis/run_train_mnist.py --seed 123
python general_data_analysis/run_train_usps.py --seed 123
python general_data_analysis/run_train_mnist_eval.py --mode both --seeds 123 456 789
python general_data_analysis/run_train_mnist_eval.py --mode manifold --seeds 123

# 2. Offline evaluation (run `run_plot_calc.py --help` for all tasks)
python general_data_analysis/run_plot_calc.py prepare --seeds 123 456 789
python general_data_analysis/run_plot_calc.py evaluate --seeds 123 456 789
python general_data_analysis/run_plot_calc.py evaluate-baselines --seeds 123 456 789
python general_data_analysis/run_plot_calc.py manifold-evaluate --methods all --seeds 123

# 3. Figures
python general_data_analysis/run_plot_main.py --seeds 123 456 789
python general_data_analysis/run_plot_main.py --figure overview
python general_data_analysis/run_plot_main.py --figure transformer-capabilities
python general_data_analysis/run_plot_supp.py --seeds 123 456 789
python general_data_analysis/run_plot_supp.py --figure tetrahedron
```

Run any script with `--help` to inspect all options.
