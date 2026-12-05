"""Out-of-sample forecasts, pseudo-residuals and metrics of a fitted model."""
import jax.numpy as jnp
import numpy as np
import pandas as pd

from drivers.models.utils import HORIZONS, Config, Data
from drivers.utils import mape
from src.api.v5 import Params
from src.api.v5.analysis import Diagnostics, Predictor


def _covariates(params: Params, data: Data) -> jnp.ndarray | None:
    """Only covariate-driven transitions take xs (same check as Predictor)."""
    return data.xs if hasattr(params.transition, "beta") else None


def _columns(a: np.ndarray) -> np.ndarray:
    """(T,) -> (T, 1) so univariate and multivariate share one code path."""
    return a[:, None] if a.ndim == 1 else a


def rolling_predictions(params: Params, train: Data, val: Data, horizons=HORIZONS) -> dict[int, np.ndarray]:
    """k-step rolling forecasts of the validation set: filter up to t, predict t+k."""
    xs, xs_val = _covariates(params, train), _covariates(params, val)
    return {k: _columns(np.asarray(Predictor.rolling(params, train.ys, val.ys, xs=xs, xs_test=xs_val,
                                                     horizon=k, initial_dist=train.init_dist).y_pred))
            for k in horizons}


def history(train: Data, val: Data) -> Data:
    """Train followed by validation: everything the model has seen before the test split starts."""
    xs = None if train.xs is None or val.xs is None else jnp.concatenate([train.xs, val.xs])
    return Data(ys=jnp.concatenate([train.ys, val.ys]), xs=xs, init_dist=train.init_dist,
                datetime=train.datetime.append(val.datetime))


def pseudo_residuals(name: str, params: Params, train: Data, val: Data) -> tuple[np.ndarray, np.ndarray]:
    """One-step forecast pseudo-residuals of one filter pass over train then val, split into (train, val)."""
    ys = jnp.concatenate([train.ys, val.ys])
    xs = None if _covariates(params, train) is None else jnp.concatenate([train.xs, val.xs])
    diag = Diagnostics().add_model(name, params, train.init_dist, ys=ys, xs=xs)
    res = _columns(np.asarray(diag.residuals(name)))
    return res[:len(train.ys)], res[len(train.ys):]


def metrics_table(name: str, slug: str, cfg: Config, y_val: np.ndarray, preds: dict[int, np.ndarray]) -> pd.DataFrame:
    rows = []
    for k, y_pred in preds.items():
        for d, col in enumerate(cfg.obs_cols):
            y, p = y_val[:, d], y_pred[:, d]
            ss_res, ss_tot = np.sum((y - p) ** 2), np.sum((y - y.mean()) ** 2)
            rows.append({"model": name, "slug": slug, "horizon": k, "obs_col": col,
                         "R2": 1 - ss_res / ss_tot, "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
                         "MAPE": mape(y, p), "n_val": len(y)})
    return pd.DataFrame(rows)
