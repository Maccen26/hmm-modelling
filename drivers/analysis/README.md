# Analysis drivers

Tools that read the saved `random_search` fits in `results/{room}/{tag}/states_{K}/`. None of them refit. Tools taking `--tag` default to `calibrated_anchor`.

## Used in the thesis

```bash
R=results/room_015/calibrated_anchor
uv run python -m drivers.analysis.model_comparison_table $R --states 2 3 4 5 6 --horizons 1 2 4 6 8
uv run python -m drivers.analysis.test_metrics_table $R --rows ar1_hmm_beta_1:3 ar1_hmm_beta_1:4
uv run python -m drivers.analysis.standard_errors $R -K 3 && uv run python -m drivers.analysis.standard_errors $R -K 4
uv run python -m drivers.analysis.params_table $R -K 3   && uv run python -m drivers.analysis.params_table $R -K 4
uv run python -m drivers.analysis.replot --room 15 --states 3 4
uv run python -m drivers.analysis.comfort_curve --room 15
```

| File | Job | Thesis output (chapter) |
|---|---|---|
| `model_comparison_table.py` | **Tables.** In-sample comparison (p, LL, AIC, BIC, LRT) and validation forecast RMSE/MAPE per model and K | `Tables/model_comparison_room_015_calibrated_anchor.tex`, `Tables/forecast_comparison_room_015_calibrated_anchor_val.tex` (Results) |
| `test_metrics_table.py` | **Table.** Test RMSE/MAPE per horizon for the chosen `slug:K` fits | `Tables/test_metrics_room_015_calibrated_anchor.tex` (Results) |
| `standard_errors.py` | **Computation.** Sandwich standard errors of the working and natural parameters → `{model}_standard_errors.csv` next to the fit | None directly. `params_table` reads the CSV for the Wald intervals |
| `params_table.py` | **Tables.** Working and natural emission and transition parameters with 95 % Wald intervals | `Tables/params_{working_,}{emission,transition}_room_015_calibrated_anchor_ar1_hmm_beta_1_K{3,4}.tex`, 8 tables (Results) |
| `replot.py` | **Plotting.** Diagnostic plots of the saved fits: validation residuals, first validation week, and train/validation QQ and ACF of the pseudo-residuals | `plots/.../states_{3,4}/ar1_hmm_beta_1_residuals_{qq,acf}.png` via `Plots/results/room_015_ar1_hmm_beta_residuals_{qq,acf}.tex` (Results) |
| `comfort_curve.py` | **Model + tables.** Ordinal-logit comfort curve on the valid votes | `Tables/room_015_comfort_cutpoints.tex`, `Tables/room_015_comfort_coefficients.tex` (Simulation) |

Helper-only files. Their CLI output is not used, but other drivers import from them:

| File | What is imported, and by whom |
|---|---|
| `predictive_metrics_across_states_table.py` | `load_metrics`, `SPLIT_NAMES`, `default_name` → `model_comparison_table`, `test_metrics_table` |
| `show_params.py` | `natural` → `params_table` |
| `state_confusion.py` | `load_saved` → `analysis/feedback_states`, `analysis/transition_plots`, `simulation/sample_size` |

## Not used in the thesis

| File | What it does | Notes |
|---|---|---|
| `predictive_metrics_across_states_table.py` (CLI) | RMSE/MAPE-per-K table `predictive_metrics_*_h{H}.tex` | Superseded by `forecast_comparison_*` from `model_comparison_table`. Only its loaders are used |
| `show_params.py` (CLI) | Prints the natural and working parameters of a fit | Debug printer. Only `natural` is used |
| `state_confusion.py` (CLI) | Confusion matrix of the H-step predicted state against the smoothed state | Only `load_saved` is used |
| `decode_states.py` | Smoothed or filtered state probabilities over a window of the data | Not imported anywhere |
| `transition_plots.py` | Covariate-driven Γ_t out of one state over a normal week | Not imported anywhere |
| `feedback_states.py` | States of the feedback events, per split | **Broken on the current data.** It reads a `feedback` column from `y_{split}.csv`, which `clean_room_data_anchor` no longer writes. Superseded by `simulation/feedback_states` |
| `feedback_states_full.py` | The same over the whole series, plus per-state CO2/drift | Superseded by `simulation/sample_paths` + `state_analysis` + `feedback_states` |

Outputs of used files that the thesis does not include: `replot`'s `{slug}.png` (validation diagnostics) and `{slug}_first_week.png`, and every `replot` plot for the other three models and for K ∉ {3, 4}.

## Concerns that are mixed today

The merge plan is in `../README.md`.

- `replot` gets its plotting functions from `models/evaluate.py`, which is otherwise an evaluation library.
- `comfort_curve` matches each vote to the last temperature reading ≤ 30 min before it (`merge_asof`) and re-cleans the votes itself. `clean_room_data_anchor` already writes `feedback.csv` with a temperature per vote, matched differently (the mean of the readings before and after). This puts cleaning logic in an analysis script, and the two can disagree.
- Shared loaders live in CLI scripts (`load_saved` in `state_confusion`, `natural` in `show_params`, `load_metrics` in `predictive_metrics_across_states_table`). So a used driver depends on an unused one.

## Other (unused) tools, for reference

```bash
uv run python -m drivers.analysis.show_params ar1_hmm_beta_1 --room 15 -K 4
uv run python -m drivers.analysis.decode_states ar1_hmm_beta_1 --room 15 -K 4 [--split train] [--filtered]
uv run python -m drivers.analysis.transition_plots ar1_hmm_beta_1 --room 15 -K 4 --state 2 [--week 2023-11-27]
uv run python -m drivers.analysis.state_confusion ar1_hmm_beta_1 --room 15 -K 4 --horizon 4 [--split val|test]
uv run python -m drivers.analysis.feedback_states_full ar1_hmm_beta_1 --room 15 -K 4 --tag calibrated_anchor
```

Simulation-based tools live in `drivers/simulation/` (see its `README.md`).
