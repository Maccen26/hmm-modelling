"""Plots of a saved `sample_size` run, read from its CSVs and run.json, so nothing is refitted:

    p_feedback_vs_N.png     p_hat_s against N per state: per-dataset lines, mean, 95 % CI of the mean, the 2.5-97.5 %
                            quantiles over the datasets and the truth
    cutpoints_vs_N.png      the same for each cut-point c_k of the ordered-logit comfort curve
    weeks_vs_N.png          weeks of monitoring until the N-th vote: per-dataset lines, mean, 95 % CI of the mean and
                            the 2.5-97.5 % quantiles over the datasets

    uv run python -m drivers.simulation.plot_sample_size --room 15 -K 4
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import stats

from drivers.simulation.common import CAT_LABELS, CUT_NAMES, WEEK, add_run_args, run_dirs

BANDS = ["mean", "ci_lo", "ci_hi", "q_lo", "q_hi"]


def plot_bands(ax, estimates: pd.DataFrame, summary: pd.DataFrame, param: str, est: str, color: str, label: str):
    s = summary[(summary["parameter"] == param) & (summary["estimator"] == est)]
    wide = estimates[(estimates["parameter"] == param) & (estimates["estimator"] == est)] \
        .pivot(index="n_votes", columns="dataset", values="estimate")
    ax.plot(wide.index, wide.to_numpy(), color="0.85", lw=0.5, zorder=1)
    ax.fill_between(s["n_votes"], s["q_lo"], s["q_hi"], color=color, alpha=0.15, label=f"95% quantiles, {label}")
    ax.fill_between(s["n_votes"], s["ci_lo"], s["ci_hi"], color=color, alpha=0.4, label=f"95% CI of mean, {label}")
    ax.plot(s["n_votes"], s["mean"], color=color, lw=1.5, label=f"mean, {label}")


def panels(n: int):
    fig, axes = plt.subplots(-(-n // 2), 2, figsize=(10, 3.6 * -(-n // 2)), sharex=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes.flat[max(n - 2, 0):n]:  # the bottom panel of each column, also when n is odd
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.set_xlabel("N, number of votes")
    return fig, axes


def title(run: dict, slope: bool = True) -> str:
    """Plot title naming the run by the vote slope β = 1/s, not the logistic scale s it was simulated with.
    `slope=False` leaves β out, for plots that do not depend on it (the weeks to N votes)."""
    p = ", ".join(f"{x:.4f}" for x in run["p"])
    beta = f", $\\beta$={round(1 / run['scale'], 2):g}" if slope else ""
    return f"{run['model']}, {run['room']}, K={run['states']}, p=({p}){beta}"


def finish(fig, axes, run: dict, path: str):
    axes.flat[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(title(run), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_p(estimates: pd.DataFrame, summary: pd.DataFrame, run: dict, path: str):
    """One panel per state: the HMM-weighted p_hat_s per dataset, their CI/quantiles against N and the true p_s."""
    K = run["states"]
    fig, axes = panels(K)
    for s, ax in enumerate(axes.flat[:K]):
        name = f"p_{s}"
        rows = summary[(summary["parameter"] == name) & (summary["estimator"] == "hmm")]
        true = rows["true"].iloc[0]
        plot_bands(ax, estimates, summary, name, "hmm", "tab:blue", "HMM")
        ax.axhline(true, color="tab:red", lw=1, label="true")
        ax.set_ylim(0, max(2 * true, 1.5 * rows.loc[rows["n_votes"] >= 25, "q_hi"].max()))
        ax.set_title(f"$p_{s}$ = P(feedback | state {s})", loc="left", fontsize=10)
    finish(fig, axes, run, path)


def plot_cutpoints(estimates: pd.DataFrame, summary: pd.DataFrame, run: dict, path: str, half_width: float = 2.5):
    """One panel per cut-point: c_hat_k per dataset, their CI/quantiles against N and the true c_k.

    An N where fewer than half the datasets had a usable logit fit gets no mean or bands, as they rest on a few fits.
    """
    summary = summary.copy()
    summary.loc[summary["R"] < run["R"] / 2, BANDS] = np.nan
    fig, axes = panels(len(CUT_NAMES))
    for k, (name, ax) in enumerate(zip(CUT_NAMES, axes.flat)):
        true = run["cutpoints"][k]
        plot_bands(ax, estimates, summary, name, "logit", "tab:blue", "ordered logit")
        ax.axhline(true, color="tab:red", lw=1, label="true")
        ax.set_ylim(true - half_width, true + half_width)
        ax.set_title(f"$c_{k + 1}$ = {true:g} °C ({CAT_LABELS[k]} | {CAT_LABELS[k + 1]})", loc="left", fontsize=10)
        ax.set_ylabel("cut-point [°C]")
    finish(fig, axes, run, path)


def mark(ax, n: float, w: float, color: str):
    """Dashed lines from the y-axis at w weeks to the mean curve at N = n and down to the x-axis, both values written."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ax.plot([x0, n, n], [w, w, y0], color=color, lw=1, ls="--", label=f"N = {n:.0f}: {w:.1f} weeks")
    ax.annotate(f"N = {n:.0f}", (n, y0), xytext=(4, 4), textcoords="offset points", color=color, fontsize=8)
    ax.annotate(f"{w:.1f} weeks", (x0, w), xytext=(4, 4), textcoords="offset points", color=color, fontsize=8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def mark_weeks(ax, mean: pd.Series, w: float, color: str = "tab:red"):
    """Mark where the mean curve reaches w weeks."""
    mark(ax, np.interp(w, mean.to_numpy(), mean.index.to_numpy()), w, color)


def mark_votes(ax, mean: pd.Series, n: int, color: str = "tab:green"):
    """Mark the mean weeks to the n-th vote."""
    mark(ax, n, np.interp(n, mean.index.to_numpy(), mean.to_numpy()), color)


def plot_weeks(estimates: pd.DataFrame, run: dict, path: str):
    """Weeks of monitoring until the N-th vote, (t_N + 1) / WEEK, per dataset and over the datasets."""
    weeks = estimates.drop_duplicates(["dataset", "n_votes"]) \
        .pivot(index="n_votes", columns="dataset", values="t_N").add(1).div(WEEK)
    mean, se = weeks.mean(axis=1), weeks.std(axis=1, ddof=1) / np.sqrt(weeks.shape[1])
    t = stats.t.ppf(0.975, df=weeks.shape[1] - 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weeks.index, weeks.to_numpy(), color="0.85", lw=0.5, zorder=1)
    ax.fill_between(weeks.index, weeks.quantile(0.025, axis=1), weeks.quantile(0.975, axis=1), color="tab:blue",
                    alpha=0.15, label="95% quantiles")
    ax.fill_between(weeks.index, mean - t * se, mean + t * se, color="tab:blue", alpha=0.4, label="95% CI of mean")
    ax.plot(weeks.index, mean, color="tab:blue", lw=1.5, label="mean")
    mark_votes(ax, mean, 100)
    mark_votes(ax, mean, 300, color="tab:purple")
    mark_weeks(ax, mean, 46)
    ax.set_xlabel("N, number of votes")
    ax.set_ylabel("weeks")
    ax.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(0.98, 0.4))
    fig.suptitle(title(run, slope=False), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    args = parser.parse_args()
    out_dir, plot_dir = run_dirs(args)
    os.makedirs(plot_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run.json")) as f:
        run = json.load(f)
    read = lambda name: pd.read_csv(os.path.join(out_dir, f"{name}.csv"))
    estimates, summary = read("estimates"), read("summary")

    plot_p(estimates, summary, run, os.path.join(plot_dir, "p_feedback_vs_N.png"))
    plot_cutpoints(estimates, summary, run, os.path.join(plot_dir, "cutpoints_vs_N.png"))
    plot_weeks(estimates, run, os.path.join(plot_dir, "weeks_vs_N.png"))
    print(f"Saved plots to {plot_dir}")
