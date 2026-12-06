# Simulation drivers

All of them read a saved `random_search` fit from `results/{room}/{tag}/states_{K}/`. The tag defaults to `calibrated_anchor`.

`uv run python -m drivers.simulation.main [--room 15]` runs the commands below in order. It is slow: 100,000 paths per K and 200 simulated datasets per scale.

## Used in the thesis

```bash
for K in 3 4; do
  uv run python -m drivers.simulation.sample_paths ar1_hmm_beta_1 --room 15 -K $K        # 100,000 paths
  uv run python -m drivers.simulation.state_analysis ar1_hmm_beta_1 --room 15 -K $K
  uv run python -m drivers.simulation.daily_state_bands ar1_hmm_beta_1 --room 15 -K $K
done
uv run python -m drivers.simulation.feedback_states ar1_hmm_beta_1 --room 15 -K 3     # true p for sample_size
for S in 0.431034 3.125 0.5; do                                                        # beta = 2.32, beta = 0.32, weeks plot
  uv run python -m drivers.simulation.sample_size --room 15 -K 3 --scale $S
  uv run python -m drivers.simulation.plot_sample_size --room 15 -K 3 --scale $S
done
uv run python -m drivers.simulation.cutpoints_table --room 15 -K 3 --scales 3.125 0.431034    # beta = 0.32 and 2.32
```

| File | Job | Thesis output (chapter) |
|---|---|---|
| `sample_paths.py` | **Simulation.** Forward filter over train + val + test, then draws state paths from P(z_1:T \| y_1:T) with `BackwardSampler` → `results/.../states_{K}/simulation/{model}_paths.npz` (about 37 MB for 100,000 paths) | None directly. The input of every script below except `sample_size` |
| `state_analysis.py` | **Table.** Per state: mean CO2, drift y_t − y_{t−1} and time share per path, plus pooled 25/75 % quantiles → `{model}_state_summary.csv`. The thesis table shows the CO2 and drift columns (the time share is only in the CSV) | `Tables/state_summary_room_015_calibrated_anchor_ar1_hmm_beta_1_K{3,4}.tex` (Results) |
| `daily_state_bands.py` | **Plotting.** Daily state profiles per path, with the mean and the 2.5–97.5 % band over the paths, for working days and off days | `plots/.../states_{3,4}/simulation/ar1_hmm_beta_1_daily_states_bands_{working,off}_days.png` via `Plots/results/room_015_ar1_hmm_beta_daily_states{_K3,}.tex` (Results) |
| `feedback_states.py` | **Estimation.** P(feedback \| state) and the feedback count per state from the paths → `{model}_feedback_given_state.csv` | None directly. `sample_size` reads its CSV as the true p. Named in `04_Implementation.tex` |
| `sample_size.py` | **Simulation.** Simulates R datasets from the AR(1) fit, with the FFBS feedback rates from `feedback_states` as the true p, and fits the ordered-logit cut-points at a growing number of votes N → `estimates.csv`, `summary.csv`, `run.json` and the datasets in `results/.../sample_size/<run>/` | None directly. `plot_sample_size` and `cutpoints_table` read its CSVs |
| `plot_sample_size.py` | **Plotting.** `cutpoints_vs_N.png` and `weeks_vs_N.png` from a saved run. Titles name the run by the vote slope β = 1/scale, not the scale; `weeks_vs_N` does not depend on it and shows no β | `cutpoints_vs_N.png` for scale 0.431034 and 3.125, i.e. β = 2.32 and 0.32 (`Plots/simulation/room_015_cutpoints_vs_N_K3_s{05,1}.tex`), `weeks_vs_N.png` for scale 0.5 (`room_015_weeks_vs_N_K3.tex`) (Simulation) |
| `cutpoints_table.py` | **Table.** 2.5 % quantile, mean and 97.5 % quantile of each ĉ_k at N = 10, 40, 100, 200, 300, one block per β, from the runs' `summary.csv` | `Tables/room_015_cutpoints_quantiles.tex` (Simulation) |
| `common.py` | **Library, no CLI.** The paths file and whole series (`paths_file`, `whole_series`), `CHUNK`, the working hours and `summary_table` for the path scripts. The naming of a sample-size run (`add_run_args`, `run_dirs`, `WEEK`, the cut-points and category labels) for `sample_size` and `plot_sample_size` | Used by every script above |
| `main.py` | **Runs the folder.** Every command above, in order | All of the above |

Plot titles get the model name from `model_label` in `drivers/models/utils.py`.

The weeks in `weeks_vs_N.png` do not depend on the scale, only on p. The scale 0.5 run is just the one the figure was taken from.

The feedback rates P(feedback | state) are estimated only once, by `feedback_states` from the room's FFBS paths. The sample-size study takes them as given and does not re-estimate them.

Outputs that the thesis does not include:

- Every K = 4 sample-size run, and the scale 0.55 / 1 runs. These were made by an older `sample_size` and still hold its p̂_s and power-test files.
- Old files from deleted drivers are still in `results/` and `plots/`: `{model}_feedback_{smoothed,rubin}.csv`, and the plain `{model}_daily_states_{working,off}_days.png`, `{model}_feedback_given_state.png`, `{model}_feedback_{smoothed,rubin,paths_hist}.png` and `simulated_week.png` plots. No driver writes them any more.

## Concerns that are mixed today

The merge plan is in `../README.md`.

- `feedback_states` bins the **raw** feedback file (`clean_room_data.add_feedback`) instead of the cleaned `feedback.csv` that the Data chapter counts. Today both give 38 votes for Room 015, but they come from two different sources.

## Comfort-curve sample size: details

### How a dataset is simulated

Each dataset is drawn step by step until it holds `--n-max` votes (default 300):

1. **State and CO2.** The state follows the fitted chain, z_0 ~ u_0 · Γ_0 and z_t ~ Γ_t[z_{t-1}], and CO2 follows the AR(1) emission of that state:

       y_t = μ_s + φ_s (y_{t-1} − μ_s) + σ_s ε_t,    ε_t ~ N(0, 1)

2. **Feedback or not.** f_t ~ Bernoulli(p[z_t]). p is the P(feedback | state) that `feedback_states` estimated from the room's FFBS paths (`p_feedback_mean`); `--p` overrides it. The temperature has no effect on whether feedback is given.
3. **Temperature.** T_t ~ U(15, 25) °C, independent of the state and the CO2.
4. **The vote.** When f_t = 1, the vote follows an ordered logit with slope β (`--scale` = 1/β) and cut-points c = (17, 19, 21, 23):

       opt0 (< 17) | opt1 (17-19) | opt2 (19-21, fine) | opt3 (21-23) | opt4 (> 23)

       P(vote ≤ k | T) = F(β (c_{k+1} − T)),    F(x) = 1 / (1 + e^{−x})

   The thesis runs use β = 2.32 (`--scale 0.431034`) and β = 0.32 (`--scale 3.125`), the bounds of the 95 % CI of |β| for Room 15.

### What is estimated

Each dataset is cut at its N-th vote (time t_N) for N = n_step, 2·n_step, ..., n_max (`--n-step`, default 5), and an ordered logit from `statsmodels` (`OrderedModel`, `distr="logit"`) is fitted to the (T, vote) pairs of its first N votes. Its parameters (β, τ_1, log gaps) give the cut-points c_k = 20 + τ_k / β [°C].

A fit is left out (NaN) at that N when one of the five categories has no vote yet, or when the optimiser does not converge (typically votes perfectly separated by temperature). Fits with β̂ ≤ 0 are kept: they are what the votes give, and their cut-points come out in reverse order. No standard errors are needed, so the Hessian is not checked. The summaries are over the usable fits only, and `R` in `summary.csv` counts them.

### Outputs

`sample_size` writes to `results/.../sample_size/<run>/`:

| file | content |
|---|---|
| `estimates.csv` | per dataset, N and cut-point: the estimate and t_N |
| `summary.csv` | per cut-point and N: R usable fits, mean, sd, SE and CI of the mean, 2.5 / 97.5 % quantiles over the datasets |
| `run.json` | the run's settings (p, scale, cut-points, R, ...) |
| `datasets/dataset_XXX.npz` | each simulated dataset |

`plot_sample_size` writes to `plots/.../sample_size/<run>/`:

| file | content |
|---|---|
| `cutpoints_vs_N.png` | each cut-point ĉ_k against N, one panel per cut-point: per-dataset lines, mean, 95 % CI of the mean (mean ± t·SE, SE = sd/√R), 2.5–97.5 % quantiles over the datasets, truth. N where under half the datasets have a usable logit fit get no mean or bands |
| `weeks_vs_N.png` | weeks of monitoring until the N-th vote: per-dataset lines, mean, 95 % CI of the mean and the 2.5–97.5 % quantiles |
