"""State analysis from the paths saved by `sample_paths`.

For each state s, over the sampled paths:

    co2         mean observed CO2 y_t over the steps the path spends in s
    drift       mean of y_t - y_{t-1} over the steps t >= 2 the path spends in s, i.e. how CO2 moves in s
    time share  share of all time steps the path spends in s

Each is computed per path; the CSV gives the mean over paths and the 2.5-97.5 % range across paths. The
CO2 and drift quantiles are instead taken over all values pooled into one series: every step t of every path
that is in s contributes its y_t (and, for t >= 2, its y_t - y_{t-1}). The thesis table
(`Thesis/Tables/state_summary_<room>_<tag>_<model>_K<K>.tex`) gives the mean CO2 and mean drift (the mean over
paths of each path's mean), the 25 % and 75 % quantiles of the pooled CO2 and drifts and the time share.
The daily state profiles are plotted by `daily_state_bands`.

CSV in results/{room}/{tag}/states_{K}/simulation/.

    uv run python -m drivers.simulation.state_analysis ar1_hmm_beta_1 --room 15 -K 4
"""
import argparse
import os

import numpy as np
import pandas as pd

from drivers.models.utils import TAG, model_label, room_name
from drivers.simulation.common import CHUNK, paths_file, summary_table
from drivers.utils import save_thesis_table

QUANTILES = (0.25, 0.75)


def per_path_stats(paths: np.ndarray, ys: np.ndarray, num_states: int) -> tuple[np.ndarray, ...]:
    """(P, K) mean CO2, drift and time share per path, and the (T, K) share of paths in each state at each step."""
    y, dy = ys.astype(np.float32), np.diff(ys).astype(np.float32)
    co2 = np.empty((len(paths), num_states))
    drift = np.empty((len(paths), num_states))
    share = np.empty((len(paths), num_states))
    occupancy = np.zeros((paths.shape[1], num_states))
    for start in range(0, len(paths), CHUNK):
        chunk = paths[start:start + CHUNK]
        for s in range(num_states):
            in_s = chunk == s
            steps = in_s[:, 1:].sum(axis=1)
            with np.errstate(invalid="ignore"):  # NaN if the path never visits s
                co2[start:start + len(chunk), s] = (in_s @ y) / in_s.sum(axis=1)
                drift[start:start + len(chunk), s] = (in_s[:, 1:] @ dy) / steps
            share[start:start + len(chunk), s] = in_s.mean(axis=1)
            occupancy[:, s] += in_s.sum(axis=0)
    return co2, drift, share, occupancy / len(paths)


def pooled_quantiles(values: np.ndarray, occupancy: np.ndarray, n_paths: int, name: str) -> pd.DataFrame:
    """(K, Q) quantiles of `values` pooled over the paths, one row per state.

    `values[t]` is paired with `occupancy[t]`, the share of paths in each state at step t. The pooled series for
    s holds values[t] once for every path in s at t, so it is the values weighted by the path counts; the
    quantile is the smallest value whose cumulative count reaches q of the total (np.quantile's
    "inverted_cdf" on the expanded series).
    """
    order = np.argsort(values)
    counts = np.rint(occupancy * n_paths)[order]  # (T, K) paths in s at each step, in value order
    cum = np.cumsum(counts, axis=0)
    rows = [values[order][np.searchsorted(cum[:, s], np.asarray(QUANTILES) * cum[-1, s])]
            for s in range(occupancy.shape[1])]
    return pd.DataFrame(rows, columns=[f"{name}_q{round(100 * q)}" for q in QUANTILES],
                        index=pd.Index(np.arange(1, len(rows) + 1), name="state"))


def thesis_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Path means and pooled CO2 and drift quantiles, for the thesis; drifts as math strings to get a proper minus."""
    drift = lambda col: [f"${d:.2f}$" for d in summary[col]]
    return pd.DataFrame({"State": summary.index.astype(str),
                         "Mean CO$_2$ (ppm)": summary["co2_mean"].to_numpy(),
                         **{f"CO$_2$ $Q_{{{q:g}}}$ (ppm)": summary[f"co2_q{round(100 * q)}"].to_numpy()
                            for q in QUANTILES},
                         "Mean drift (ppm / 30 min)": drift("drift_mean"),
                         **{f"Drift $Q_{{{q:g}}}$ (ppm / 30 min)": drift(f"drift_q{round(100 * q)}")
                            for q in QUANTILES},
                         "Time in state (%)": 100 * summary["time_share_mean"].to_numpy()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="ar1_hmm_beta_1", help="slug of the saved fit")
    parser.add_argument("--room", "-r", type=int, required=True, help="room number, e.g. 15 for room_015")
    parser.add_argument("--states", "-K", type=int, required=True)
    parser.add_argument("--tag", default=TAG, help=f"data tag (default {TAG})")
    args = parser.parse_args()

    room = room_name(args.room)
    src = paths_file(room, args.states, args.model, args.tag)
    saved = np.load(src)
    paths, ys = saved["paths"], saved["ys"]
    print(f"{args.model} — {room}, K={args.states}: {len(paths)} paths over {paths.shape[1]} bins from {src}")

    co2, drift, share, occupancy = per_path_stats(paths, ys, args.states)
    summary = summary_table({"co2": co2, "drift": drift, "time_share": share}) \
        .join(pooled_quantiles(ys, occupancy, len(paths), "co2")) \
        .join(pooled_quantiles(np.diff(ys), occupancy[1:], len(paths), "drift"))
    print(summary.round(3).to_string())
    out = os.path.join(os.path.dirname(src), f"{args.model}_state_summary.csv")
    summary.to_csv(out)
    print(f"Saved {out}")

    room_title = room.replace("_", " ").title()  # room_015 -> Room 015
    name = f"state_summary_{room}_{args.tag}_{args.model}_K{args.states}"
    n_paths = f"{len(paths):,}".replace(",", "{,}")  # 100{,}000: a bare comma in math-free text gets odd spacing
    print("Saved", save_thesis_table(
        thesis_table(summary), name=name, label=f"tab:{name}",
        caption=f"{room_title}: mean observed CO$_2$, drift $y_t - y_{{t-1}}$ and share of time spent in each state "
                f"of the {model_label(args.model)} with $K={args.states}$ states, from {n_paths} state paths sampled "
                f"from $P(z_{{1:T}} \\mid y_{{1:T}})$ over the whole series. The mean CO$_2$, mean drift and time "
                f"share are the mean over paths of each path's value. The quantiles $Q_{{0.25}}$ and $Q_{{0.75}}$ "
                f"of CO$_2$ and drift are taken over the values of all paths pooled into one series.",
        max_width=True))
