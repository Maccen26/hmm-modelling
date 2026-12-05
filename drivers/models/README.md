# Model drivers

`random_search` fits the model chain HMM(1) → HMM(β,1) → AR(1)-HMM(1) → AR(1)-HMM(β,1) on one room for one number of states.
Run from the repo root with module syntax:

```bash
uv run python -m drivers.models.random_search --room 15 --states 4                 # 10 random starts per model
uv run python -m drivers.models.random_search --room 15 --states 4 --inits 20      # more random starts
uv run python -m drivers.models.random_search --room 15 --states 4 --tag calibrated_anchor
```

For the thesis it is run for `--states 2 3 4 5 6` (one call per K), because the model-comparison tables cover K = 2, …, 6. `uv run python -m drivers.models.main [--room 15]` runs those five fits in order.

## What each file does

| File | Job | Used in the thesis? |
|---|---|---|
| `random_search.py` | **Fitting (CLI).** Fits and selects the four models and writes the `.pkl` fits, `candidates.csv`, `val_metrics.csv` and `test_metrics.csv` | Yes. Every Results and Simulation output reads its fits or metrics |
| `evaluate.py` | **Library, no CLI.** Rolling forecasts, pseudo-residuals and metrics (`rolling_predictions`, `pseudo_residuals`, `metrics_table`, `history`). No plotting: the diagnostic plot helpers live in `analysis/replot.py` | Yes |
| `utils.py` | **Library, no CLI.** `Config` / `Data` / `Loss`, the model `CHAIN` and its plot-title names (`model_label`), data loading and covariates, the likelihood, seeding, fitting, `emission_summary`, `fit_path` / `load_saved` (load a saved fit) and the path constants (`RESULTS_DIR`, `PLOTS_DIR`, `TAG`) | Yes |

Other drivers import only from `utils.py` and `evaluate.py`, never from the `random_search` CLI.

Keep `Config`, `Data` and `Loss` in `utils.py` under these names: the saved `.pkl` fits pickle them by the path `drivers.models.utils`, so moving or renaming them breaks loading every saved fit.

## Not used in the thesis

Nothing. All three files are needed.

`random_search.py` also scores the chosen models on the test split (`test_metrics.csv`), which `analysis/test_metrics_table` needs.

`covariates_fit.ipynb` and `notebooks/data_simulation.ipynb` also import from `models.utils` / `models.evaluate`, so keep the names they use in mind when moving functions.

## Search

Every model gets one seeded start plus `--inits` random starts:

- **Seeded:** `hmm_1` starts from quantiles of the data. Each later model starts from the models already chosen earlier in the chain: `hmm_beta_1` and `ar1_hmm_1` from `hmm_1`, and `ar1_hmm_beta_1` from the `ar1_hmm_1` emission plus the `hmm_beta_1` transition.
- **Random:** μ at random data quantiles, σ a random fraction of the data std, φ ∈ (0, 0.95), a diagonal-heavy random Γ and, for the β models, β ~ N(0, 0.5²).

Each start is fitted with L-BFGS. A start is rejected if it shows state collapse: σ < 1 ppm, σ > 10⁴ ppm, φ ≥ 0.999, two states that duplicate each other, or non-finite parameters or forecasts.
The admissible start with the lowest mean validation RMSE over `HORIZONS` is kept and seeds the next model.

## Losses

The objective is the NLL plus an optional ridge penalty `beta_lam · Σβ²` on the transition covariate effects (`Loss(beta_lam)`).
The β models use λ_β = 1e-2 (their betas diverge under plain NLL). `hmm_1` and `ar1_hmm_1` use plain NLL. The losses are fixed in `CHAIN` in `random_search.py`.

## Outputs

Both folders sit at the repo root, not inside `drivers/`.

- `results/{room}/{tag}/states_{K}/{slug}.pkl`: the chosen fit, its config, the training data and which start won (`init`)
- `results/{room}/{tag}/states_{K}/candidates.csv`: every start, with its loss, validation metrics, parameters and rejection reason
- `results/{room}/{tag}/states_{K}/val_metrics.csv` / `test_metrics.csv`: R², RMSE and MAPE per horizon for the chosen models. Test forecasts filter through train and validation first, so they start from the state the model would be in online.

Diagnostic plots of the fits are made by `drivers.analysis.replot` (see `../analysis/README.md`).
