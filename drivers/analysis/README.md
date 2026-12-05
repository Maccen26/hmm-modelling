# Analysis drivers

Tools that read the saved `random_search` fits in `results/{room}/{tag}/states_{K}/`. None of them refit. Tools taking `--tag` default to `calibrated_anchor`. Every file here is used in the thesis.

`uv run python -m drivers.analysis.main [--room 15]` runs the commands below in order.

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
| `common.py` | **Library, no CLI.** Loading the per-K metrics CSVs (`load_metrics`, `states_dirs`, `SPLIT_NAMES`) and the results-folder part of table names (`folder_parts`) | Used by `model_comparison_table`, `test_metrics_table`, `params_table` |
| `main.py` | **Runs the folder.** Every command above, in order | All of the above |

Fits are loaded with `load_model` / `fit_path` / `load_saved` from `drivers/models/utils.py`.

Outputs of used files that the thesis does not include: `replot`'s `{slug}.png` (validation diagnostics) and `{slug}_first_week.png`, and every `replot` plot for the other three models and for K ∉ {3, 4}.

`test_metrics_table` writes `\begin{table}[ht]`. The committed `.tex` was changed to `[H]` by hand, so restore that line after rerunning it (`git checkout -- Thesis/Tables/test_metrics_*.tex`).

## Concerns that are mixed today

The merge plan is in `../README.md`.

- `comfort_curve` matches each vote to the last temperature reading ≤ 30 min before it (`merge_asof`) and re-cleans the votes itself, importing its loaders from the `data/create_summary_tables` CLI. `clean_room_data_anchor` already writes `feedback.csv` with a temperature per vote, matched differently (the mean of the readings before and after). This puts cleaning logic in an analysis script, and the two can disagree.

Simulation-based tools live in `drivers/simulation/` (see its `README.md`).
