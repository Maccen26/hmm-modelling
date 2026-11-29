"""P(feedback | state) weighted by the smoothed state probabilities, as in `sample_size`.

The occupant feedback is binned onto the series' timestamps (drivers.data.clean_room_data.add_feedback), so
f_t = 1 if any feedback was given in bin t. With γ_t(s) = P(z_t = s | y_1:T) from ForwardBackwardAlgorithm on the
saved fit over the whole series (train + val + test):

    expected feedback events   F_s = sum_t f_t γ_t(s)
    expected steps in s        W_s = sum_t γ_t(s)
    P(feedback | s)            p_hat_s = F_s / W_s
    standard error             SE_s = sqrt(p_hat_s (1 - p_hat_s) / n_eff,s),   n_eff,s = W_s^2 / sum_t γ_t(s)^2
    95 % CI                    p_hat_s ± 1.96 SE_s, the lower bound clipped at 0

This is the point estimate `feedback_states` approximates by averaging over sampled paths. The dashed line in the
plot is the overall feedback rate sum_t f_t / T. A second plot histograms the per-path P(feedback | state) of the
paths saved by `sample_paths`, one subplot per state, with a line at the mean over paths.

CSV in results/{room}/{tag}/states_{K}/simulation/, plot in plots/{room}/{tag}/states_{K}/simulation/.

    uv run python -m drivers.simulation.feedback_rates ar1_hmm_beta_1 --room 15 -K 4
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

from drivers.models.utils import PLOTS_DIR, RESULTS_DIR, TAG, fit_path, room_name
from drivers.simulation.feedback_states import feedback_on, feedback_per_state
from drivers.simulation.sample_paths import paths_file, whole_series
from drivers.simulation.sample_size import StateRates
from drivers.simulation.state_analysis import model_label, smoothed_probs
from drivers.utils import load_model

Z_95 = 1.959964  # standard normal 97.5 % quantile


def rates_table(probs: np.ndarray, feedback: np.ndarray) -> pd.DataFrame:
    """F_s, W_s, p_hat_s, n_eff, SE and 95 % CI per state, with the (T, K) smoothed probabilities as the weights."""
    rates = StateRates.from_cuts(probs[None], feedback)
    p, W = rates.p_hat[0], rates.W[0]
    n_eff = W ** 2 / (probs ** 2).sum(axis=0)
    se = np.sqrt(p * (1 - p) / n_eff)
    return pd.DataFrame({"events": rates.F[0], "steps": W, "n_eff": n_eff, "p_feedback": p, "se": se,
                         "lo_2.5": np.maximum(p - Z_95 * se, 0), "hi_97.5": p + Z_95 * se},
                        index=pd.Index(np.arange(1, probs.shape[1] + 1), name="state"))


def plot_rates(table: pd.DataFrame, overall: float, title: str, path: str):
    states = table.index.to_numpy()
    p, lo, hi = (table[c].to_numpy() for c in ("p_feedback", "lo_2.5", "hi_97.5"))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # same state colours as the daily profiles

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(states, p, width=0.6, color=[colors[(s - 1) % len(colors)] for s in states],
           yerr=np.clip([p - lo, hi - p], 0, None), capsize=5)
    ax.axhline(overall, color="black", ls="--", lw=1, label=f"Overall feedback rate ({100 * overall:.2f} %)")
    for s, top, ps, n, l, h in zip(states, hi, p, table["events"].to_numpy(), lo, hi):
        ax.annotate(f"P = {100 * ps:.2f} %\n{n:.1f} feedbacks\n[{100 * l:.2f}, {100 * h:.2f}] %", (s, top),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))  # keeps the dashed line off the text
    ax.set_xticks(states, [f"State {s}" for s in states])
    ax.set(title=title, ylabel="P(feedback | state)", ylim=(0, 1.4 * hi.max()))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_path_rates(p_feedback: np.ndarray, title: str, path: str):
    """Histogram of the (P, K) per-path P(feedback | state), one subplot per state, with the mean over paths."""
    K = p_feedback.shape[1]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(-(-K // 2), 2, figsize=(10, 3.5 * -(-K // 2)))
    for s, ax in enumerate(axes.flat):
        if s >= K:
            ax.set_visible(False)
            continue
        p = p_feedback[:, s][~np.isnan(p_feedback[:, s])]
        ax.hist(p, bins=50, color=colors[s % len(colors)], alpha=0.8)
        ax.axvline(p.mean(), color="black", ls="--", lw=1, label=f"Mean {100 * p.mean():.2f} %")
        ax.set(title=f"State {s + 1}", xlabel="P(feedback | state)", ylabel="Paths")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=2))
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="ar1_hmm_beta_1", help="slug of the saved fit")
    parser.add_argument("--room", "-r", type=int, required=True, help="room number, e.g. 15 for room_015")
    parser.add_argument("--states", "-K", type=int, required=True)
    parser.add_argument("--tag", default=TAG, help=f"data tag (default {TAG})")
    args = parser.parse_args()

    room = room_name(args.room)
    probs = smoothed_probs(room, args.states, args.model, args.tag)
    data, _ = whole_series(load_model(fit_path(room, args.states, args.model, args.tag))["config"])
    feedback = feedback_on(data.datetime, room)
    n_feedback = int(feedback.sum())
    print(f"{args.model} — {room}, K={args.states}: {n_feedback} feedback events over {len(feedback)} bins")

    table = rates_table(probs, feedback)
    print(table.round(4).to_string())
    out = os.path.join(RESULTS_DIR, room, args.tag, f"states_{args.states}", "simulation",
                       f"{args.model}_feedback_smoothed.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    table.to_csv(out)
    print(f"Saved {out}")

    room_title = room.replace("_", " ").title()  # room_015 -> Room 015
    path = os.path.join(PLOTS_DIR, room, args.tag, f"states_{args.states}", "simulation",
                        f"{args.model}_feedback_smoothed.png")
    plot_rates(table, n_feedback / len(feedback),
               f"{room_title}, {model_label(args.model)}, $K={args.states}$: "
               f"smoothed P(feedback | state), {n_feedback} feedbacks", path)
    print(f"Saved {path}")

    paths = np.load(paths_file(room, args.states, args.model, args.tag))["paths"]
    _, p_paths = feedback_per_state(paths, feedback, args.states)
    path = os.path.join(os.path.dirname(path), f"{args.model}_feedback_paths_hist.png")
    plot_path_rates(p_paths, f"{room_title}, {model_label(args.model)}, $K={args.states}$: "
                             f"P(feedback | state) over {len(paths)} sampled paths", path)
    print(f"Saved {path}")
