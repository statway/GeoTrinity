# Monkey M1 Analysis (Active & Passive)

All runnable entrypoints live in `monkey_analysis/` and write outputs under `results/monkey/`.

## Entrypoints

- **Training** (`run_train.py` + 5 per-branch scripts):
  - `run_train.py <individual|averaged|pooled|trial-embedding|eval>`
  - `run_train_individual.py`, `run_train_averaged.py`, `run_train_pooled.py`, `run_train_trial_embedding.py`, `run_train_eval.py`
- **Calculation**: `run_plot_calc.py <task> [args...]` (defaults to `--methods geotrinity`; pass `--methods all` for multi-method comparisons; writes to `results/monkey/figures/calc/`)
- **Generation Baselines**: `generation_baselines.py` (`PCA-Gaussian`, `Seq-VAE`, `1D-DDPM`)
- **Plotting**:
  - `run_plot_main.py` — Monkey main figure (`--figure monkey`, default) and combined Rat CA1 forecasting + Monkey M1 generation main figure (`--figure forecast-generation`)
  - `run_plot_supp.py` — Monkey formal supplementary figures (`S1–S4`), dynamics & subspace (`--figure s6-dynamics-subspace`), forecasting & generation companion (`--figure s7-generation`), and standalone diagnostics (`--figure active-passive-dynamics`, `--figure interpolation-analysis`, `--figure interpolation-visual`, etc.)

## Commands

```bash
# 1. Training
python monkey_analysis/run_train_individual.py --seeds 123 456 789 --device cuda --skip-complete
python monkey_analysis/run_train_averaged.py --seeds 123 456 789 --device cuda --skip-complete
python monkey_analysis/run_train_pooled.py --mode pooled --seeds 123 456 789 --device cuda --skip-complete
python monkey_analysis/run_train_trial_embedding.py --conditions active passive --device cuda
python monkey_analysis/run_train_eval.py --seeds 123 456 789 --device cuda

# 2. Offline calculations (run `run_plot_calc.py --help` for all tasks)
python monkey_analysis/run_plot_calc.py individual --methods all
python monkey_analysis/run_plot_calc.py averaged --methods all
python monkey_analysis/run_plot_calc.py eval --methods all
python monkey_analysis/run_plot_calc.py active-passive-dynamics
python monkey_analysis/run_plot_calc.py active-passive-subspace
python monkey_analysis/run_plot_calc.py interpolation-analysis --device cuda
python monkey_analysis/run_plot_calc.py interpolation-visuals --device cuda --seed 123
python monkey_analysis/run_plot_calc.py generation-benchmark --device cuda

# 3. Figures
python monkey_analysis/run_plot_main.py --seed 123
python monkey_analysis/run_plot_main.py --figure forecast-generation --device cuda
python monkey_analysis/run_plot_supp.py --figure S1
python monkey_analysis/run_plot_supp.py --figure s6-dynamics-subspace
python monkey_analysis/run_plot_supp.py --figure s7-generation
```

Run any script with `--help` to inspect all options.
