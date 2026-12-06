"""Shared helpers of the simulation drivers: the saved state paths and the naming of a sample-size run."""
import argparse
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd

from drivers.models.utils import PLOTS_DIR, RESULTS_DIR, TAG, Data, load_data, room_name

# --- State paths (sample_paths, state_analysis, daily_state_bands, feedback_states) -----

SPLITS = ("train", "val", "test")
WORK_START, WORK_END = 8, 17
CHUNK = 5_000  # paths per chunk, so the (paths, T) boolean masks stay small


def paths_file(room: str, states: int, model: str, tag: str = TAG) -> str:
    return os.path.join(RESULTS_DIR, room, tag, f"states_{states}", "simulation", f"{model}_paths.npz")


def whole_series(cfg) -> tuple[Data, np.ndarray]:
    """Train, val and test joined into one Data, and the end index of each split."""
    parts = [load_data(cfg, split) for split in SPLITS]
    data = Data(ys=jnp.concatenate([p.ys for p in parts]), xs=jnp.concatenate([p.xs for p in parts]),
                init_dist=parts[0].init_dist, datetime=parts[0].datetime.append([p.datetime for p in parts[1:]]))
    return data, np.cumsum([len(p.ys) for p in parts])


def summary_table(stats: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mean and 2.5-97.5 % range across paths of each (P, K) statistic; one row per state."""
    cols = {}
    for name, v in stats.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5], axis=0)
        cols |= {f"{name}_mean": np.nanmean(v, axis=0), f"{name}_lo_2.5": lo, f"{name}_hi_97.5": hi}
    k = next(iter(stats.values())).shape[1]
    return pd.DataFrame(cols, index=pd.Index(np.arange(1, k + 1), name="state"))


# --- Sample-size runs (sample_size, plot_sample_size) ------------------------------------

WEEK = 7 * 48
CUTPOINTS = np.array([17.0, 19.0, 21.0, 23.0])
N_CATS = len(CUTPOINTS) + 1
CAT_LABELS = [f"opt{k}" for k in range(N_CATS)]
CUT_NAMES = [f"c_{k + 1}" for k in range(N_CATS - 1)]


def add_run_args(parser: argparse.ArgumentParser):
    """The arguments that name a run; shared with plot_sample_size."""
    parser.add_argument("--room", "-r", type=int, required=True, help="room number, e.g. 15 for room_015")
    parser.add_argument("--states", "-K", type=int, default=4)
    parser.add_argument("--model", default="ar1_hmm_beta_1", help="slug of the saved AR(1) fit to simulate from")
    parser.add_argument("--tag", default=TAG, help=f"data tag (default {TAG})")
    parser.add_argument("--p", type=float, nargs="+", default=None,
                        help="true P(feedback | state), one value per state; defaults to the feedback_states estimate")
    parser.add_argument("--scale", type=float, default=0.55,
                        help="scale s [°C] of the ordered logit the votes are drawn from (slope β = 1/s)")
    parser.add_argument("--R", type=int, default=200, help="number of simulated datasets")
    parser.add_argument("--seed", type=int, default=0, help="dataset k uses seed + k")


def run_dirs(args) -> tuple[str, str]:
    p = "pest" if args.p is None else "p" + "-".join(f"{x:g}" for x in args.p)
    run = os.path.join(room_name(args.room), args.tag, f"states_{args.states}", "sample_size",
                       f"{args.model}_{p}_scale{args.scale:g}_R{args.R}_seed{args.seed}")
    return os.path.join(RESULTS_DIR, run), os.path.join(PLOTS_DIR, run)
