# Drivers

Runnable entry points on top of `src/api/v5`. Run everything from the repo root with module syntax (`uv run python -m drivers.<folder>.<script>`).

| Folder | What it does | Writes to |
|---|---|---|
| `data/` | Cleans a room's raw CO2 with the causal anchor baseline (`clean_room_data_anchor`), and makes the Data-chapter plots and tables (`create_data_plots`, `create_summary_tables`). See `data/README.md` | `{DATA_PATH}/room_XXX/calibrated_anchor/`, `plots/room_XXX/summary/`, `Thesis/Tables/data/` |
| `models/` | `random_search` fits the four-model chain (seeded start + random starts, best admissible start kept). See `models/README.md` | `results/` |
| `analysis/` | Thesis tables, diagnostic plots and the comfort curve for saved fits. See `analysis/README.md` | `Thesis/Tables/`, `plots/`, `results/` |
| `simulation/` | Sampled state paths and the state analysis built on them, plus the feedback sample-size simulation. See `simulation/README.md` | `results/`, `plots/`, `Thesis/Tables/` |

Each folder has a `main.py` that runs all of that folder's thesis commands below, in order, and stops at the first failure. Run them in this order, because each folder needs the outputs of the one before (`--room` defaults to 15):

```bash
uv run python -m drivers.data.main         # 1. clean the data, Data-chapter plots and tables
uv run python -m drivers.models.main       # 2. fit the chain for K = 2..6 (minutes per K)
uv run python -m drivers.analysis.main     # 3. Results-chapter tables and plots, comfort curve
uv run python -m drivers.simulation.main   # 4. state paths and analysis, sample-size runs (slow)
```

`utils.py` holds the shared IO, covariate and LaTeX-table helpers (`load_y_df`, `build_covariates`, `save_model`/`load_model`, `save_thesis_table`), and `run_driver`, which the `main.py` scripts use to run each driver as `python -m` from the repo root.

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
uv run python -m drivers.simulation.cutpoints_table --room 15 -K 3 --scales 3.125 0.431034
```

## Not used in the thesis

Every driver in `models/`, `analysis/` and `simulation/` is used. Some used files also produce outputs the thesis does not include; each folder's README lists them.

---

## Merge plan: one driver = one job

**Rule.** Each CLI script does exactly one job: *clean*, *fit*, *compute* (write a CSV/NPZ), *table* (write `.tex`) or *plot* (write `.png`). Code that more than one script needs lives in a library module with no `__main__`. A script never imports from another CLI script. `models/`, `analysis/` and `simulation/` follow this rule now. What is left is in `data/`: a plot script imports its loaders from a table script (`create_data_plots` → `create_summary_tables`), and `analysis/comfort_curve` imports from `create_summary_tables` too.

### Target layout

| Folder | File | Job | Comes from |
|---|---|---|---|
| `data/` | `io.py` (lib) | Read the raw CO2, temperature, feedback and holiday files; split / save / metadata; `load_split_series`, `gap_table`, `option_label` | `clean_room_data.py` + `raw_dir`, `room_names`, `load_raw` (`create_summary_tables`) + `load_feedback` (`clean_room_data_anchor`) + `load_split_series` (`create_data_plots`) |
|  | `clean_data.py` | clean | `clean_room_data_anchor.py` (unchanged logic, imports from `io`) |
|  | `plot_data.py` | plot | `create_data_plots.py` (imports only from `io`) |
|  | `data_tables.py` | table | `create_summary_tables.py` (imports only from `io`; the gap table reads the cleaned split instead of rerunning `causal_baseline`) |
| `models/` | `utils.py` (lib) | **done**: + `CHAIN`, `emission_summary`, `load_saved`, `model_label` | `CHAIN`/`emission_summary` from `random_search`, `load_saved` from `analysis/state_confusion`, `model_label` from `simulation/state_analysis` |
|  | `evaluate.py` (lib) | Forecasts, residuals, metrics only (**done**) | Plot helpers moved into `analysis/replot.py` |
|  | `random_search.py` | fit | **done**: imports `CHAIN` from `utils`; `run_dir` removed |
| `analysis/` | `common.py` (lib) | **done**: `load_metrics`, `states_dirs`, `SPLIT_NAMES`, `folder_parts` | `predictive_metrics_across_states_table.py`, `model_comparison_table.folder_parts` |
|  | `model_comparison_table.py` | table | **done**: imports from `common` |
|  | `test_metrics_table.py` | table | **done**: imports from `common`; still to do: fix the hard-coded caption, which mentions nested K=4 models that are not in the table |
|  | `standard_errors.py` | compute | unchanged |
|  | `params_table.py` | table | **done**: holds `natural` (from `show_params`), imports `folder_parts` from `common` |
|  | `plot_diagnostics.py` | plot | `replot.py`, which already holds the `plot_*` helpers formerly in `models/evaluate.py` |
|  | `comfort_curve.py` | compute + table | unchanged; see decision B |
| `simulation/` | `common.py` (lib) | **done**: `paths_file`, `whole_series`, `CHUNK`, `WORK_START`/`WORK_END`, `summary_table`, and the sample-size run naming (`add_run_args`, `run_dirs`, `WEEK`, `CUTPOINTS`, `CAT_LABELS`, `CUT_NAMES`) | `sample_paths`, `state_analysis`, `sample_size` |
|  | `sample_paths.py` | compute | **done**: imports from `common` |
|  | `state_table.py` | table (+ CSV) | `state_analysis.py`: the daily-profile plot is **done** (dropped); the rename is still to do |
|  | `plot_daily_states.py` | plot | `daily_state_bands.py`: imports **done**; the rename is still to do |
|  | `feedback_states.py` | compute | **done**: unused bar plot dropped |
|  | `sample_size.py` | compute | **done**: only the comfort-curve cut-points and t_N are estimated (the p̂_s re-estimation, power tests, `ThesisTables` and `WeekPlot` are gone). Feedback rates come only from `feedback_states` (FFBS) |
|  | `plot_sample_size.py` | plot | **done**: imports from `common` |
|  | `cutpoints_table.py` | table | **done** (reproduces the hand-made table byte for byte): writes `Tables/room_015_cutpoints_quantiles.tex` from the `summary.csv` of the scale 3.125 and 0.431034 runs (`parameter = c_k`, `estimator = logit`, columns `q_lo`, `mean`, `q_hi`; β = 1/scale) at N = 10, 40, 100, 200, 300 |

Off days are already defined once, in `drivers/utils.off_day_mask` (weekends + Danish public holidays from the `holidays` package), which both the model covariate and the Data-chapter plots use. The working hours (08–17) should be defined there too and imported everywhere.

### Delete

**Done.** For `analysis/`: `decode_states`, `transition_plots`, `feedback_states`, `feedback_states_full`, `state_confusion`, `show_params` and `predictive_metrics_across_states_table` were deleted after their helpers moved. For `simulation/`: `feedback_rates` and `feedback_rubin` were deleted, and `04_Implementation.tex` no longer names `feedback_rates`. All of them can be recovered from git history.

### Order of work

Each step should leave every thesis output byte-identical. Check by rerunning the commands above and running `git diff Thesis/Tables`, and by comparing the PNGs.

1. **Libraries first, no behaviour change.** Create `data/io.py`, `analysis/common.py`, `simulation/common.py` and move `CHAIN`/`load_saved`/`model_label` to `models/utils.py`. Re-point the imports, and re-export the old names from the old modules for now so nothing breaks.
2. **Split mixed scripts.** Drop the daily plot from `state_analysis` (→ `state_table`), move the plot helpers from `models/evaluate` into `analysis/plot_diagnostics` (from `replot`), and strip `ThesisTables`/`WeekPlot` from `sample_size`.
3. **Rename** to the target names (`clean_data`, `plot_data`, `data_tables`, `plot_daily_states`, `state_table`, `plot_diagnostics`). Update the commands in this README, the folder READMEs and `CLAUDE.md`. Of the driver paths named in `04_Implementation.tex`, only `simulation/state_analysis.py` (line ~301) is renamed (to `state_table.py`).
4. **Add `simulation/cutpoints_table.py`** and check that it reproduces the current hand-made `room_015_cutpoints_quantiles.tex`. *Done.*
5. **Delete** the unused files listed above and remove the old-name re-exports from step 1.
6. Optionally trim the unused outputs of the remaining scripts (listed in each folder README), or put them behind a flag.

### Decisions that change thesis numbers

These are left out of the plan above on purpose. Each one changes a figure or table, so each is your call:

- **A. One off-day definition.** *Done.* Off days are weekends plus Danish public holidays from the `holidays` package (`drivers/utils.off_day_mask`), the definition the current fits use. The hand-made Christmas break (24/12 – 01/01) and the DTU holiday sheets were removed from `create_data_plots`, so 27–29 Dec 2023 are working days in the Data-chapter figures too. This changed `room_015_off_days`, `room_015_diurnal_off_days` and `room_015_weekly_working_hours` (thesis) and `room_015_weekly` (unused).
- **B. One set of cleaned votes.** `comfort_curve` re-cleans the votes and matches the last temperature ≤ 30 min before each vote. `simulation/feedback_states` bins the *raw* feedback file. The Data chapter uses `feedback.csv` from `clean_room_data_anchor`, which matches the temperature as the mean of the readings before and after. Reading `feedback.csv` everywhere would make cleaning live only in `clean_data`. Today the counts agree (38 votes for Room 015), but the comfort-curve temperatures, and so its cut-points, may shift.
