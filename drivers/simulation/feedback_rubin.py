"""P(feedback | state) from the paths saved by `sample_paths`, pooled over the paths with Rubin's rules.

The occupant feedback is binned onto the series' timestamps (drivers.data.clean_room_data.add_feedback), so
f_t = 1 if any feedback was given in bin t. Each sampled path p is treated as one imputation of the states.
For each state s and path p, with n^p the feedback events and occ^p the steps the path spends in s:

    r~^p     = (n^p + 0.5) / (occ^p + 1)
    theta^p  = log(r~^p / (1 - r~^p))                       the log-odds of the feedback rate
    U^p      = 1 / (occ^p c^p r~^p (1 - r~^p))              its within-path variance
    c^p      = (1 - rho^p) / (1 + rho^p)

rho^p is the lag-1 autocorrelation of f_t over the path's steps in s, taken in time order (0 when f_t is
constant there). Over the P paths that visit s:

    theta_bar = mean_p theta^p,  U_bar = mean_p U^p,  B = var_p theta^p (ddof 1),  T = U_bar + (1 + 1/P) B

The bar is expit(theta_bar) and the interval expit(theta_bar ± 1.96 sqrt(T)). The CSV also gives sqrt(U_bar)
(from the data), sqrt(B) (from the state labelling), sqrt(T) and B/T, all on the log-odds scale. The dashed
line in the plot is the overall feedback rate sum_t f_t / T.

CSV in results/{room}/{tag}/states_{K}/simulation/, plot in plots/{room}/{tag}/states_{K}/simulation/.

    uv run python -m drivers.simulation.feedback_rubin ar1_hmm_beta_1 --room 15 -K 4
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.special import expit

from drivers.models.utils import PLOTS_DIR, TAG, room_name
from drivers.simulation.feedback_rates import Z_95, plot_rates
from drivers.simulation.feedback_states import feedback_on
from drivers.simulation.sample_paths import paths_file
from drivers.simulation.state_analysis import model_label

CHUNK = 1_000  # paths per chunk, so the (paths, T) float masks stay small


def lag1_autocorr(in_s: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(C,) lag-1 autocorrelation of x over the steps where each row of the (C, T) mask is True, in time order."""
    T = in_s.shape[1]
    idx = np.where(in_s, np.arange(T), T)
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]  # first step >= t in the state
    nxt = np.concatenate([nxt[:, 1:], np.full((len(in_s), 1), T)], axis=1)  # first step > t in the state
    has_next = in_s & (nxt < T)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = (in_s @ x) / in_s.sum(axis=1)
        dx = x[None] - xbar[:, None]
        dx_next = np.append(x, 0)[nxt] - xbar[:, None]
        rho = (has_next * dx * dx_next).sum(axis=1) / (in_s * dx ** 2).sum(axis=1)
    return np.nan_to_num(rho, nan=0.0)  # f_t constant over the state's steps (or never visited)


def per_path_logodds(paths: np.ndarray, feedback: np.ndarray, num_states: int) -> tuple[np.ndarray, ...]:
    """(P, K) feedback events, log-odds theta^p and within variance U^p per path (NaN if the path never visits s)."""
    events, theta, U = (np.full((len(paths), num_states), np.nan) for _ in range(3))
    for start in range(0, len(paths), CHUNK):
        chunk = paths[start:start + CHUNK]
        rows = slice(start, start + len(chunk))
        for s in range(num_states):
            in_s = chunk == s
            n, occ = in_s @ feedback, in_s.sum(axis=1)
            c = (1 - (rho := lag1_autocorr(in_s, feedback))) / (1 + rho)
            r = (n + 0.5) / (occ + 1)
            visited = occ > 0
            events[rows, s] = np.where(visited, n, np.nan)
            theta[rows, s] = np.where(visited, np.log(r / (1 - r)), np.nan)
            with np.errstate(divide="ignore"):
                U[rows, s] = np.where(visited, 1 / (occ * c * r * (1 - r)), np.nan)
        print(f"  processed {start + len(chunk)}/{len(paths)} paths")
    return events, theta, U


def rubin_table(events: np.ndarray, theta: np.ndarray, U: np.ndarray) -> pd.DataFrame:
    """Rubin-pooled log-odds per state, its variance parts and the back-transformed rate and 95 % interval."""
    P = (~np.isnan(theta)).sum(axis=0)
    theta_bar, U_bar, B = np.nanmean(theta, axis=0), np.nanmean(U, axis=0), np.nanvar(theta, axis=0, ddof=1)
    T = U_bar + (1 + 1 / P) * B
    return pd.DataFrame({"paths": P, "events": np.nanmean(events, axis=0), "theta_bar": theta_bar,
                         "sqrt_U": np.sqrt(U_bar), "sqrt_B": np.sqrt(B), "sqrt_T": np.sqrt(T), "B_over_T": B / T,
                         "p_feedback": expit(theta_bar), "lo_2.5": expit(theta_bar - Z_95 * np.sqrt(T)),
                         "hi_97.5": expit(theta_bar + Z_95 * np.sqrt(T))},
                        index=pd.Index(np.arange(1, theta.shape[1] + 1), name="state"))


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
    paths, dt = saved["paths"], pd.DatetimeIndex(saved["datetime"])
    feedback = feedback_on(dt, room).astype(np.float64)
    n_feedback = int(feedback.sum())
    print(f"{args.model} — {room}, K={args.states}: {n_feedback} feedback events, {len(paths)} paths from {src}")

    table = rubin_table(*per_path_logodds(paths, feedback, args.states))
    print(table.round(4).to_string())
    out = os.path.join(os.path.dirname(src), f"{args.model}_feedback_rubin.csv")
    table.to_csv(out)
    print(f"Saved {out}")

    room_title = room.replace("_", " ").title()  # room_015 -> Room 015
    path = os.path.join(PLOTS_DIR, room, args.tag, f"states_{args.states}", "simulation",
                        f"{args.model}_feedback_rubin.png")
    plot_rates(table, n_feedback / len(feedback),
               f"{room_title}, {model_label(args.model)}, $K={args.states}$: "
               f"Rubin-pooled P(feedback | state), {n_feedback} feedbacks", path)
    print(f"Saved {path}")
