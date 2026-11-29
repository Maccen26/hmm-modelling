"""Daily state profiles with 2.5-97.5 % bands, from the paths saved by `sample_paths`.

Each path p gets its own daily profile: at time of day h, the share of the selected days on which the path is in s,

    p^(p)_h(s) = (1/D_h) sum_{t at h} 1[z_t^(p) = s]

where D_h is the number of selected bins at h. The plot shows the mean of p^(p)_h(s) over the paths and the band
between its 2.5 % and 97.5 % quantiles over the paths, once for working days (working hours 08-17 shaded) and
once for off days (weekends and Danish holidays, the model's off_day covariate).

Plots in plots/{room}/{tag}/states_{K}/simulation/{model}_daily_states_bands_{working_days,off_days}.png.

    uv run python -m drivers.simulation.daily_state_bands ar1_hmm_beta_1 --room 15 -K 4
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drivers.models.utils import PLOTS_DIR, TAG, room_name
from drivers.simulation.sample_paths import paths_file
from drivers.simulation.state_analysis import CHUNK, WORK_END, WORK_START, model_label

QUANTILES = (0.025, 0.975)


def path_profiles(paths: np.ndarray, hour: np.ndarray, num_states: int) -> tuple[np.ndarray, np.ndarray]:
    """(P, H, K) share of the days each path is in each state at each time of day, and the (H,) hours."""
    hours, slot = np.unique(hour, return_inverse=True)
    per_slot = np.zeros((len(hour), len(hours)), dtype=np.float32)
    per_slot[np.arange(len(hour)), slot] = 1
    per_slot /= per_slot.sum(axis=0)  # column h averages over the D_h bins at time of day h
    profiles = np.empty((len(paths), len(hours), num_states), dtype=np.float32)
    for start in range(0, len(paths), CHUNK):
        chunk = paths[start:start + CHUNK]
        for s in range(num_states):
            profiles[start:start + len(chunk), :, s] = (chunk == s).astype(np.float32) @ per_slot
    return profiles, hours


def daily_bands(paths: np.ndarray, dt: pd.DatetimeIndex, days: np.ndarray, num_states: int) -> dict[str, pd.DataFrame]:
    """Mean and 2.5 / 97.5 % quantiles over the paths of each path's daily profile; index is hours since midnight."""
    hour = np.asarray(dt.hour + dt.minute / 60)[days]
    profiles, hours = path_profiles(paths[:, days], hour, num_states)
    frame = lambda v: pd.DataFrame(v, index=hours)
    return {"mean": frame(profiles.mean(axis=0)),
            **{q: frame(np.quantile(profiles, q, axis=0)) for q in QUANTILES}}


def plot_bands(bands: dict[str, pd.DataFrame], n_days: int, title: str, path: str, working_hours: bool):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    if working_hours:
        ax.axvspan(WORK_START, WORK_END, color="lightgrey", alpha=0.5, lw=0, label="Working hours")
    lo, hi = (bands[q] for q in QUANTILES)
    for s in bands["mean"].columns:
        line, = ax.plot(bands["mean"].index, bands["mean"][s], lw=1.8, label=f"State {s + 1}")
        ax.fill_between(lo.index, lo[s], hi[s], color=line.get_color(), alpha=0.2, lw=0)
    ax.fill_between([], [], [], color="grey", alpha=0.2, lw=0,
                    label=f"{100 * QUANTILES[0]:g}-{100 * QUANTILES[1]:g} % over paths")
    ax.set(title=f"{title} ({n_days} days)", xlabel="Time of day [h]", ylabel="P(state | y$_{1:T}$)",
           xlim=(0, 24), ylim=(0, 1), xticks=range(0, 25, 2))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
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
    src = paths_file(room, args.states, args.model, args.tag)
    saved = np.load(src)
    paths, off_day = saved["paths"], saved["off_day"].astype(bool)
    dt = pd.DatetimeIndex(saved["datetime"])
    print(f"{args.model} — {room}, K={args.states}: {len(paths)} paths over {paths.shape[1]} bins from {src}")

    room_title = room.replace("_", " ").title()  # room_015 -> Room 015
    plot_dir = os.path.join(PLOTS_DIR, room, args.tag, f"states_{args.states}", "simulation")
    title = f"{room_title}, {model_label(args.model)}, $K={args.states}$"
    for name, days, label in (("working_days", ~off_day, "working days"), ("off_days", off_day, "off days")):
        path = os.path.join(plot_dir, f"{args.model}_daily_states_bands_{name}.png")
        plot_bands(daily_bands(paths, dt, days, args.states), dt[days].normalize().nunique(),
                   f"{title}: mean state probability over the paths, {label}", path,
                   working_hours=name == "working_days")
        print(f"Saved {path}")
