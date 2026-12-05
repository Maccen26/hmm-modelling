# Drivers

Runnable entry points on top of `src/api/v5`. Run everything from the repo root with module syntax (`uv run python -m drivers.<folder>.<script>`).

| Folder | What it does | Writes to |
|---|---|---|
| `data/` | Cleans a room's raw CO2 with the causal anchor baseline (`clean_room_data_anchor`), and makes the Data-chapter plots and tables (`create_data_plots`, `create_summary_tables`). See `data/README.md` | `{DATA_PATH}/room_XXX/calibrated_anchor/`, `plots/room_XXX/summary/`, `Thesis/Tables/data/` |
| `models/` | `random_search` fits the four-model chain (seeded start + random starts, best admissible start kept). See `models/README.md` | `results/` |
| `analysis/` | Thesis tables, diagnostic plots and the comfort curve for saved fits. See `analysis/README.md` | `Thesis/Tables/`, `plots/`, `results/` |
| `simulation/` | Sampled state paths and the state analysis built on them, plus the feedback sample-size simulation. See `simulation/README.md` | `results/`, `plots/`, `Thesis/Tables/` |

`utils.py` holds the shared IO, covariate and LaTeX-table helpers (`load_y_df`, `build_covariates`, `save_model`/`load_model`, `save_thesis_table`).

`results/` and `plots/` live at the repo root, laid out as `{room}/{tag}/states_{K}/`. The tag defaults to `calibrated_anchor` (`TAG` in `models/utils.py`).

## Reproducing the thesis figures and tables

Every `\input` in `Thesis/Chapters/*.tex` traces back to the commands below. The per-folder READMEs map each thesis file to the script and option that writes it.

```bash
# 1. Data (Data + Implementation chapters)
uv run python -m drivers.data.clean_room_data_anchor "Room 015"
uv run python -m drivers.data.create_data_plots --room 15
uv run python -m drivers.data.create_summary_tables --gap-room 15

# 2. Fits
for K in 2 3 4 5 6; do uv run python -m drivers.models.random_search --room 15 --states $K; done

# 3. Results chapter
R=results/room_015/calibrated_anchor
uv run python -m drivers.analysis.model_comparison_table $R --states 2 3 4 5 6 --horizons 1 2 4 6 8
uv run python -m drivers.analysis.test_metrics_table $R --rows ar1_hmm_beta_1:3 ar1_hmm_beta_1:4
for K in 3 4; do
  uv run python -m drivers.analysis.standard_errors $R -K $K
  uv run python -m drivers.analysis.params_table $R -K $K
  uv run python -m drivers.simulation.sample_paths ar1_hmm_beta_1 --room 15 -K $K
  uv run python -m drivers.simulation.state_analysis ar1_hmm_beta_1 --room 15 -K $K
  uv run python -m drivers.simulation.daily_state_bands ar1_hmm_beta_1 --room 15 -K $K
done
uv run python -m drivers.analysis.replot --room 15 --states 3 4

# 4. Simulation chapter
uv run python -m drivers.analysis.comfort_curve --room 15
uv run python -m drivers.simulation.feedback_states ar1_hmm_beta_1 --room 15 -K 3
for S in 0.431034 3.125 0.5; do
  uv run python -m drivers.simulation.sample_size --room 15 -K 3 --scale $S
  uv run python -m drivers.simulation.plot_sample_size --room 15 -K 3 --scale $S
done
# Tables/room_015_cutpoints_quantiles.tex: no driver yet (see step 4 of the plan below)
```

## Not used in the thesis

| File | Status |
|---|---|
| `analysis/decode_states.py` | Unused, imported by nothing |
| `analysis/transition_plots.py` | Unused, imported by nothing |
| `analysis/feedback_states.py` | Unused and **broken**: it reads a `feedback` column the cleaned data no longer has |
| `analysis/feedback_states_full.py` | Unused, superseded by `simulation/` |
| `analysis/state_confusion.py` | CLI unused. `load_saved` is imported by 3 drivers |
| `analysis/show_params.py` | CLI unused. `natural` is imported by `params_table` |
| `analysis/predictive_metrics_across_states_table.py` | CLI unused. `load_metrics` is imported by the two metric tables |
| `simulation/feedback_rates.py` | No output in the thesis. Named in one sentence of `04_Implementation.tex` |
| `simulation/feedback_rubin.py` | Unused, imported by nothing |

Used files also produce outputs the thesis does not include. These are listed in each folder's README.

---

## Merge plan: one driver = one job

**Rule.** Each CLI script does exactly one job: *clean*, *fit*, *compute* (write a CSV/NPZ), *table* (write `.tex`) or *plot* (write `.png`). Code that more than one script needs lives in a library module with no `__main__`. A script never imports from another CLI script. Today several used drivers import from unused ones (`params_table` → `show_params`, `sample_size` → `analysis/state_confusion`), and a plot script imports its loaders from a table script (`create_data_plots` → `create_summary_tables`).

### Target layout

| Folder | File | Job | Comes from |
|---|---|---|---|
| `data/` | `io.py` (lib) | Read the raw CO2, temperature, feedback and holiday files; split / save / metadata; `load_split_series`, `gap_table`, `option_label` | `clean_room_data.py` + `raw_dir`, `room_names`, `load_raw` (`create_summary_tables`) + `load_feedback` (`clean_room_data_anchor`) + `load_split_series` (`create_data_plots`) |
|  | `clean_data.py` | clean | `clean_room_data_anchor.py` (unchanged logic, imports from `io`) |
|  | `plot_data.py` | plot | `create_data_plots.py` (imports only from `io`) |
|  | `data_tables.py` | table | `create_summary_tables.py` (imports only from `io`; the gap table reads the cleaned split instead of rerunning `causal_baseline`) |
| `models/` | `utils.py` (lib) | + `CHAIN`, `emission_summary` (**done**), `load_saved`, `model_label` | `CHAIN`/`emission_summary` from `random_search` (done), `load_saved` from `analysis/state_confusion`, `model_label` from `simulation/state_analysis` |
|  | `evaluate.py` (lib) | Forecasts, residuals, metrics only (**done**) | Plot helpers moved into `analysis/replot.py` |
|  | `random_search.py` | fit | **done**: imports `CHAIN` from `utils`; `run_dir` removed |
| `analysis/` | `common.py` (lib) | `load_metrics`, `states_dirs`, `SPLIT_NAMES`, table-name helpers, `natural` | `predictive_metrics_across_states_table.py`, `model_comparison_table.folder_parts`, `show_params.natural` |
|  | `model_comparison_table.py` | table | unchanged |
|  | `test_metrics_table.py` | table | unchanged; fix the hard-coded caption, which mentions nested K=4 models that are not in the table |
|  | `standard_errors.py` | compute | unchanged |
|  | `params_table.py` | table | unchanged |
|  | `plot_diagnostics.py` | plot | `replot.py`, which already holds the `plot_*` helpers formerly in `models/evaluate.py` |
|  | `comfort_curve.py` | compute + table | unchanged; see decision B |
| `simulation/` | `common.py` (lib) | `paths_file`, `whole_series`, `load_paths` (the `np.load` block repeated in 4 scripts), `CHUNK`, `summary_table`, `smoothed_probs`, `feedback_on` | `sample_paths`, `state_analysis`, `feedback_states` |
|  | `sample_paths.py` | compute | unchanged |
|  | `state_table.py` | table (+ CSV) | `state_analysis.py` without the daily-profile plot |
|  | `plot_daily_states.py` | plot | `daily_state_bands.py` |
|  | `feedback_states.py` | compute | unchanged, without the unused bar plot |
|  | `sample_size.py` | compute | without `ThesisTables` (unused tables) and `WeekPlot` |
|  | `plot_sample_size.py` | plot | unchanged (+ `WeekPlot` if `simulated_week.png` is kept) |
|  | `cutpoints_table.py` | table | **new**: writes `Tables/room_015_cutpoints_quantiles.tex` from the `summary.csv` of the scale 3.125 and 0.431034 runs (`parameter = c_k`, `estimator = logit`, columns `q_lo`, `mean`, `q_hi`; β = 1/scale) at N = 10, 40, 100, 200, 300 |

Off days are already defined once, in `drivers/utils.off_day_mask` (weekends + Danish public holidays from the `holidays` package), which both the model covariate and the Data-chapter plots use. The working hours (08–17) should be defined there too and imported everywhere.

### Delete

These go after their helpers have moved:

- `analysis/decode_states.py`, `analysis/transition_plots.py`, `analysis/feedback_states.py`, `analysis/feedback_states_full.py`
- `analysis/state_confusion.py` (after `load_saved` → `models/utils`), `analysis/show_params.py` (after `natural` → `analysis/common`), `analysis/predictive_metrics_across_states_table.py` (after `load_metrics` → `analysis/common`)
- `simulation/feedback_rubin.py`
- `simulation/feedback_rates.py`. Also remove "and, from the smoothed probabilities, by `drivers/simulation/feedback_rates.py`" from `04_Implementation.tex`, or keep the file if that estimate should stay in the thesis.

If you want to keep any of them as exploration tools, move them to `drivers/archive/` rather than deleting them, so they are clearly out of the thesis pipeline.

### Order of work

Each step should leave every thesis output byte-identical. Check by rerunning the commands above and running `git diff Thesis/Tables`, and by comparing the PNGs.

1. **Libraries first, no behaviour change.** Create `data/io.py`, `analysis/common.py`, `simulation/common.py` and move `CHAIN`/`load_saved`/`model_label` to `models/utils.py`. Re-point the imports, and re-export the old names from the old modules for now so nothing breaks.
2. **Split mixed scripts.** Drop the daily plot from `state_analysis` (→ `state_table`), move the plot helpers from `models/evaluate` into `analysis/plot_diagnostics` (from `replot`), and strip `ThesisTables`/`WeekPlot` from `sample_size`.
3. **Rename** to the target names (`clean_data`, `plot_data`, `data_tables`, `plot_daily_states`, `state_table`, `plot_diagnostics`). Update the commands in this README, the folder READMEs and `CLAUDE.md`. Of the driver paths named in `04_Implementation.tex`, only `simulation/state_analysis.py` (line ~301) is renamed (to `state_table.py`).
4. **Add `simulation/cutpoints_table.py`** and check that it reproduces the current hand-made `room_015_cutpoints_quantiles.tex`.
5. **Delete** the unused files listed above and remove the old-name re-exports from step 1.
6. Optionally trim the unused outputs of the remaining scripts (listed in each folder README), or put them behind a flag.

### Decisions that change thesis numbers

These are left out of the plan above on purpose. Each one changes a figure or table, so each is your call:

- **A. One off-day definition.** *Done.* Off days are weekends plus Danish public holidays from the `holidays` package (`drivers/utils.off_day_mask`), the definition the current fits use. The hand-made Christmas break (24/12 – 01/01) and the DTU holiday sheets were removed from `create_data_plots`, so 27–29 Dec 2023 are working days in the Data-chapter figures too. This changed `room_015_off_days`, `room_015_diurnal_off_days` and `room_015_weekly_working_hours` (thesis) and `room_015_weekly` (unused).
- **B. One set of cleaned votes.** `comfort_curve` re-cleans the votes and matches the last temperature ≤ 30 min before each vote. `simulation/feedback_states` bins the *raw* feedback file. The Data chapter uses `feedback.csv` from `clean_room_data_anchor`, which matches the temperature as the mean of the readings before and after. Reading `feedback.csv` everywhere would make cleaning live only in `clean_data`. Today the counts agree (38 votes for Room 015), but the comfort-curve temperatures, and so its cut-points, may shift.
