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
| `sample_size.py` | **Simulation.** Simulates R datasets from the AR(1) fit and estimates p̂_s and the ordered-logit cut-points at a growing number of votes N → CSVs, the datasets and `run.json` in `results/.../sample_size/<run>/` | None directly. `plot_sample_size` plots its CSVs |
| `plot_sample_size.py` | **Plotting.** `p_feedback_vs_N.png`, `cutpoints_vs_N.png`, `weeks_vs_N.png` from a saved run. Titles name the run by the vote slope β = 1/scale, not the scale; `weeks_vs_N` does not depend on it and shows no β | `cutpoints_vs_N.png` for scale 0.431034 and 3.125, i.e. β = 2.32 and 0.32 (`Plots/simulation/room_015_cutpoints_vs_N_K3_s{05,1}.tex`), `weeks_vs_N.png` for scale 0.5 (`room_015_weeks_vs_N_K3.tex`) (Simulation) |
| `cutpoints_table.py` | **Table.** 2.5 % quantile, mean and 97.5 % quantile of each ĉ_k at N = 10, 40, 100, 200, 300, one block per β, from the runs' `summary.csv` | `Tables/room_015_cutpoints_quantiles.tex` (Simulation) |
| `common.py` | **Library, no CLI.** The paths file and whole series (`paths_file`, `whole_series`), `CHUNK`, the working hours and `summary_table` for the path scripts. The naming of a sample-size run (`add_run_args`, `run_dirs`, `WEEK`, the cut-points and category labels) for `sample_size` and `plot_sample_size` | Used by every script above |
| `main.py` | **Runs the folder.** Every command above, in order | All of the above |

Plot titles get the model name from `model_label` in `drivers/models/utils.py`.

The weeks in `weeks_vs_N.png` do not depend on the scale, only on p. The scale 0.5 run is just the one the figure was taken from.

Outputs that the thesis does not include:

- `plot_sample_size`: `p_feedback_vs_N.png`.
- Every K = 4 sample-size run, and the scale 0.55 / 1 runs.
- Old files from deleted drivers are still in `results/` and `plots/`: `{model}_feedback_{smoothed,rubin}.csv`, and the plain `{model}_daily_states_{working,off}_days.png`, `{model}_feedback_given_state.png`, `{model}_feedback_{smoothed,rubin,paths_hist}.png` and `simulated_week.png` plots. No driver writes them any more.

## Concerns that are mixed today

The merge plan is in `../README.md`.

- `feedback_states` bins the **raw** feedback file (`clean_room_data.add_feedback`) instead of the cleaned `feedback.csv` that the Data chapter counts. Today both give 38 votes for Room 015, but they come from two different sources.

## Feedback sample size: details

### How a dataset is simulated

Each dataset is drawn step by step until it holds `--n-max` votes (default 300):

1. **State and CO2.** The state follows the fitted chain, z_0 ~ u_0 · Γ_0 and z_t ~ Γ_t[z_{t-1}], and CO2 follows the AR(1) emission of that state:

       y_t = μ_s + φ_s (y_{t-1} − μ_s) + σ_s ε_t,    ε_t ~ N(0, 1)

2. **Feedback or not.** f_t ~ Bernoulli(p[z_t]). By default p is the P(feedback | state) that `feedback_states` estimated for the room (`p_feedback_mean`); `--p` overrides it. The temperature has no effect on whether feedback is given.
3. **Temperature.** T_t ~ U(15, 25) °C, independent of the state and the CO2.
4. **The vote.** When f_t = 1, the occupant perceives T_t + s · Logistic(0, 1) (`--scale`, default s = 0.55 °C, so the std is ≈ 1 °C) and votes the bin it falls in:

       opt0 (< 17) | opt1 (17-19) | opt2 (19-21, fine) | opt3 (21-23) | opt4 (> 23)

   This is an ordered logit with cut-points c = (17, 19, 21, 23):

       P(vote ≤ k | T) = F((c_{k+1} − T) / s),    F(x) = 1 / (1 + e^{−x})

### What is estimated

Each dataset is cut at its N-th vote for N = n_step, 2·n_step, ..., n_max (`--n-step`, default 5).

- **p̂_s.** The state is not observed, so each step's feedback is weighted by the smoothed state probability γ_t(s) = P(z_t = s | y_1:t_N) under the true model. It uses only the CO2 seen up to the N-th vote, as an experiment stopped there would. With W_s = Σ_t γ_t(s):

      p̂_s = Σ_t f_t γ_t(s) / W_s

  The same formula with γ_t the one-hot true state gives the known-states best case.
- **Comfort curve.** An ordered logit from `statsmodels` (`OrderedModel`, `distr="logit"`) on the (T, vote) pairs of the first N votes. Its parameters (β, τ_1, log gaps) are turned into cut-points c_k = 20 + τ_k / β [°C] and a scale s = 1/β. The comfort band is opt2: its centre is (c_2 + c_3)/2 and its width is c_3 − c_2. The fit counts as unusable until all five categories have a vote.

### The tests

| test | statistic | rejects when |
|---|---|---|
| band opt_k has width > 0 (k = 1, 2, 3) | z_k = ŵ_k / se(ŵ_k), with w_k = c_{k+1} − c_k and se from the delta method | z_k > 1.645 |
| all bands distinguishable | all three z_k | all three reject |

In the band test, se(ŵ) = ŵ · se(log ŵ), so z_k = 1 / se(log ŵ_k). In practice the test asks whether each band's width is known to a relative standard error below about 0.6. A failed logit fit counts as not rejecting.

**Power** at N is the share of the datasets that reject. The **N needed** is the first N from which the power stays ≥ 80 %. It is converted to weeks of monitoring through the mean time to the N-th vote. The vote temperatures do not depend on the state, so the tests depend only on N; p only sets how many weeks that takes. The p̂_s are not tested; their precision is read off `p_feedback_vs_N.png`.

### Outputs

| file | content |
|---|---|
`sample_size` writes to `results/.../sample_size/<run>/`:

| file | content |
|---|---|
| `needed_n.csv` | per test: N for 80 % power, the weeks that takes, and the power at the room's observed number of feedbacks |
| `comfort_curve.csv` | per N: cut-points, s and comfort band as mean [2.5 %, 97.5 %] over the datasets |
| `p_feedback.csv` | per N: p̂_s as mean [2.5 %, 97.5 %] |
| `power.csv`, `tests.csv`, `estimates.csv`, `summary.csv`, `run.json` | power per test and N, the statistics and estimates per dataset and N, mean, sd, SE and CI of the mean and 2.5 / 97.5 % quantiles per parameter, the run's settings |
| `datasets/dataset_XXX.npz` | each simulated dataset |

`plot_sample_size` writes to `plots/.../sample_size/<run>/`:

| file | content |
|---|---|
| `p_feedback_vs_N.png` | p̂_s against N, one panel per state: per-dataset lines, mean, 95 % CI of the mean (mean ± t·SE, SE = sd/√R), 2.5–97.5 % quantiles over the datasets, truth |
| `cutpoints_vs_N.png` | the same for each cut-point ĉ_k, one panel per cut-point. N where under half the datasets have a usable logit fit get no mean or bands |
| `weeks_vs_N.png` | weeks of monitoring until the N-th vote: per-dataset lines, mean, 95 % CI of the mean and the 2.5–97.5 % quantiles |
