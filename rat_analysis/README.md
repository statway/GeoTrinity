# Rat CA1 Analysis (Achilles, Buddy, Cicero, Gatsby)

All runnable entrypoints live in `rat_analysis/` and write outputs under `results/rat/`.

## Entrypoints

- **Training** (`run_train.py` + 4 per-animal wrappers, defaulting to `--mode full`):
  - `run_train.py <achilles|buddy|cicero|gatsby|all> [args...]`
  - `run_train_achilles.py`, `run_train_buddy.py`, `run_train_cicero.py`, `run_train_gatsby.py`
  - Supported modes: `--mode full`, `--mode eval`, `--mode both`, `--mode 3d-full`, `--mode 3d-eval`
- **Calculation**: `run_plot_calc.py <task> [args...]` (defaults to `--methods geotrinity`; pass `--methods all` for cross-method comparisons; writes to `results/rat/figures/calc/`)
- **Plotting**:
  - `run_plot_main.py` — Rat main figure (`--dry-run`, `--behavior-only`)
  - `run_plot_supp.py` — Rat supplementary figures (`--figure S1..S9`, omit `--figure` to render all ready figures)

## Commands

```bash
# 1. Training
python rat_analysis/run_train.py all --mode full --seeds 123 456 789 --device cuda --skip-complete
python rat_analysis/run_train.py all --mode eval --seeds 123 456 789 --device cuda --skip-complete
python rat_analysis/run_train_achilles.py --mode 3d-full --device cuda

# 2. Offline calculations (run `run_plot_calc.py --help` for all tasks)
python rat_analysis/run_plot_calc.py all --methods all --device cuda
python rat_analysis/run_plot_calc.py representation-metrics --methods all --device cuda

# 3. Figures
python rat_analysis/run_plot_main.py --dry-run
python rat_analysis/run_plot_main.py
python rat_analysis/run_plot_supp.py
```

Run any script with `--help` to inspect all options.
