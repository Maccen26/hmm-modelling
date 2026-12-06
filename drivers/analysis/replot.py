"""Diagnostic plots (validation forecasts, first week, train/validation residual QQ and ACF) of the saved random_search fits.

Written to plots/{room}/{tag}/states_{K}/. Metrics are not re-saved (random_search already wrote
val_metrics.csv).

    uv run python -m drivers.analysis.replot --room 15 [--tag calibrated_anchor] [--states 3 4 5 6 7]
"""
import jax
jax.config.update("jax_enable_x64", True)

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf

from drivers.models.evaluate import _columns, metrics_table, pseudo_residuals, rolling_predictions
from drivers.models.utils import CHAIN, PLOTS_DIR, TAG, Config, fit_path, load_data, room_name
from drivers.utils import load_model

PLOT_HORIZONS = (6, 8)  # subset of HORIZONS drawn in the residual and first-week plots


# --- Plot helpers -------------------------------------------------------------------

def plot_diagnostics(name: str, y: np.ndarray, preds: dict[int, np.ndarray], res: np.ndarray, path: str,
                     split: str = "validation"):
    """Residuals vs predicted, residual histogram, and QQ/ACF of the pseudo-residuals for one obs column."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_res, ax_hist, ax_qq, ax_acf = axes.ravel()

    for k, p in preds.items():
        ax_res.scatter(p, y - p, s=6, alpha=0.5, label=f"k={k}")
        ax_hist.hist(y - p, bins=50, alpha=0.4, label=f"k={k}")
    ax_res.axhline(0, color="black", lw=1)
    ax_res.set(title="Residuals vs predicted", xlabel="Predicted", ylabel="Observed − predicted")
    ax_res.legend()
    ax_hist.set(title="Histogram of prediction residuals", xlabel="Observed − predicted", ylabel="Count")
    ax_hist.legend()

    _plot_qq_acf(res, ax_qq, ax_acf)
    _save(fig, f"{name}: {split} set", path)


def plot_residual_qq(name: str, res_train: np.ndarray, res_val: np.ndarray, path: str):
    """QQ plots of the forecast pseudo-residuals on the training (left) and validation (right) set."""
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    _plot_qq(res_train, ax_train, "Training set")
    _plot_qq(res_val, ax_val, "Validation set")
    _save(fig, f"{name}: QQ plot of forecast pseudo-residuals", path)


def plot_residual_acf(name: str, res_train: np.ndarray, res_val: np.ndarray, path: str):
    """ACF of the forecast pseudo-residuals on the training (left) and validation (right) set."""
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    _plot_acf(res_train, ax_train, "Training set")
    _plot_acf(res_val, ax_val, "Validation set")
    _save(fig, f"{name}: ACF of forecast pseudo-residuals", path)


def _plot_qq_acf(res: np.ndarray, ax_qq, ax_acf):
    _plot_qq(res, ax_qq, "QQ plot of forecast pseudo-residuals")
    _plot_acf(res, ax_acf, "ACF of forecast pseudo-residuals")


def _plot_qq(res: np.ndarray, ax, title: str):
    sm.qqplot(res[~np.isnan(res)], line="45", ax=ax)
    ax.set_title(title)


def _plot_acf(res: np.ndarray, ax, title: str):
    plot_acf(res[~np.isnan(res)], ax=ax, lags=48, zero=False, markersize=3)
    ax.set_ylim(-0.3, 0.3)
    ax.set_title(title)


def _save(fig, title: str, path: str):
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_first_week(name: str, col: str, dt: pd.DatetimeIndex, y: np.ndarray, preds: dict[int, np.ndarray],
                    table: pd.DataFrame, path: str, split: str = "validation"):
    """Observed vs k-step predicted emission over the first week of the split, one subplot per k."""
    week = np.asarray(dt < dt[0] + pd.Timedelta(days=7))
    fig, axes = plt.subplots(len(preds), 1, figsize=(14, 2.6 * len(preds)), sharex=True, squeeze=False)

    for ax, (k, p) in zip(axes[:, 0], preds.items()):
        m = table[(table["horizon"] == k) & (table["obs_col"] == col)].iloc[0]
        ax.plot(dt[week], y[week], color="black", lw=1.2, label="Observed")
        ax.plot(dt[week], p[week], color="tab:orange", lw=1.2, label=f"Predicted (k={k})")
        ax.set_title(f"k={k}   RMSE={m.RMSE:.1f}   R²={m.R2:.3f}   MAPE={m.MAPE:.1f}%", loc="left")
        ax.set_ylabel(col)
        ax.legend(loc="upper right")

    fig.suptitle(f"{name}: first week of the {split} set (metrics over the full {split} set)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_label(name: str, cfg: Config) -> str:
    """Plot-title prefix naming the model, room, number of states and loss."""
    return f"{name} — {cfg.room}, K={cfg.states}, loss={cfg.loss.slug}"


# --- Driver -------------------------------------------------------------------------

def replot(slug: str, name: str, room: str, states: int, tag: str):
    saved = load_model(fit_path(room, states, slug, tag))
    params, cfg, train = saved["result"].params, saved["config"], saved["data"]
    val = load_data(cfg, "val")
    name = f"{name} [{saved['init']}]"
    print(f"--- {name} ({cfg.room}, K={cfg.states})")

    y_val = _columns(np.asarray(val.ys))
    preds = rolling_predictions(params, train, val)
    res_train, res = pseudo_residuals(name, params, train, val)
    table = metrics_table(name, slug, cfg, y_val, preds)

    plot_dir = cfg.run_dir(PLOTS_DIR)
    label = run_label(name, cfg)
    shown = {k: p for k, p in preds.items() if k in PLOT_HORIZONS}
    for d, col in enumerate(cfg.obs_cols):
        file = os.path.join(plot_dir, f"{slug}.png")
        plot_diagnostics(f"{label} [{col}]", y_val[:, d], {k: p[:, d] for k, p in shown.items()}, res[:, d], file)
        plot_residual_qq(f"{label} [{col}]", res_train[:, d], res[:, d], file.replace(".png", "_residuals_qq.png"))
        plot_residual_acf(f"{label} [{col}]", res_train[:, d], res[:, d], file.replace(".png", "_residuals_acf.png"))
        plot_first_week(label, col, val.datetime, y_val[:, d], {k: p[:, d] for k, p in shown.items()},
                        table, file.replace(".png", "_first_week.png"))
    print(f"Saved plots to {plot_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", "-r", type=int, required=True)
    parser.add_argument("--tag", default=TAG, help=f"data tag (default {TAG})")
    parser.add_argument("--states", "-K", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    args = parser.parse_args()
    for states in args.states:
        for slug, name, *_ in CHAIN:
            replot(slug, name, room_name(args.room), states, args.tag)
