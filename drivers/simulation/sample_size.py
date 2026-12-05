"""Simulation-based sample size for the thermal comfort curve: how many votes before its cut-points are estimated
precisely, and how many weeks of monitoring that takes.

R datasets are simulated from a saved AR(1)-HMM, each until N_MAX votes. Every step gets a temperature
T_t ~ U(15, 25), feedback f_t ~ Bernoulli(p[z_t]) and, if feedback is given, the vote is drawn from the ordered logit
P(vote <= k | T_t) = σ(β (c_{k+1} - T_t)), β = 1/scale, with the true cut-points 17 | 19 | 21 | 23:

    opt0 (< 17) | opt1 (17-19) | opt2 (19-21, fine) | opt3 (21-23) | opt4 (> 23)

The true p is the P(feedback | state) that drivers.simulation.feedback_states estimated from the room's FFBS state
paths (or --p). On the grid N = n_step, 2·n_step, ..., N_MAX each dataset is cut at its N-th vote (time t_N), and the
ordered logit (statsmodels OrderedModel) is fitted to its first N votes, giving the cut-points c_1..c_4. A fit is left
out (NaN) when one of the five categories has no vote yet or the optimiser does not converge; fits with a slope
β_hat <= 0 are kept.

Writes estimates.csv (the cut-points and t_N per dataset and N), summary.csv (mean, sd, CI of the mean and
2.5 / 97.5 % quantiles over the datasets per cut-point and N), run.json and the datasets to
results/.../sample_size/<run>/. `plot_sample_size` and `cutpoints_table` turn them into the thesis figures and table.

    uv run python -m drivers.simulation.sample_size --room 15 -K 3 --scale 0.431034
    uv run python -m drivers.simulation.sample_size --room 15 -K 3 --R 4 --n-max 30 --n-step 10   # smoke run
"""
import jax
jax.config.update("jax_enable_x64", True)

import argparse
import json
import os
import time
import warnings
from typing import Callable

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from statsmodels.miscmodels.ordinal_model import OrderedModel

from drivers.models.utils import RESULTS_DIR, covariates, load_saved, room_name
from drivers.simulation.common import CUT_NAMES, CUTPOINTS, N_CATS, WEEK, add_run_args, run_dirs
from src.api.v5 import Params

CHUNK = 4 * WEEK          # steps simulated between checks of the vote count
TEMP_RANGE = (15.0, 25.0)
T_CENTRE = 20.0           # temperatures are centred here for the logit fit
TRUE = dict(zip(CUT_NAMES, CUTPOINTS))


def week_covariates(N: int, cols, start: str = "2024-03-04") -> jax.Array:
    """(N, C) covariates for the β models: one ordinary Mon-Sun week (30 min steps, no holidays) stacked until N rows."""
    week = covariates(pd.date_range(start, periods=WEEK, freq="30min"), cols)
    return jnp.tile(week, (N // len(week) + 1, 1))[:N]


# --- True feedback rates (from the FFBS paths) --------------------------------------

def feedback_csv(room: str, states: int, model: str, tag: str) -> str:
    return os.path.join(RESULTS_DIR, room, tag, f"states_{states}", "simulation", f"{model}_feedback_given_state.csv")


def true_feedback(args) -> np.ndarray:
    """The true p: --p, else the P(feedback | state) estimated by feedback_states (its `state` column is 1-based)."""
    if args.p is not None:
        return np.asarray(args.p)
    csv = feedback_csv(room_name(args.room), args.states, args.model, args.tag)
    if not os.path.exists(csv):
        raise SystemExit(f"No {csv}; run drivers.simulation.feedback_states {args.model} --room {args.room} "
                         f"-K {args.states} first, or pass --p")
    df = pd.read_csv(csv).sort_values("state")
    if len(df) != args.states:
        raise SystemExit(f"{csv} has {len(df)} states, expected {args.states}")
    return df["p_feedback_mean"].to_numpy()


# --- Simulation ---------------------------------------------------------------------

class FeedbackSimulator:
    """States and CO2 from a saved AR(1)-HMM, a uniform temperature per step and ordered-logit categorical feedback.

    Follows the forward algorithm's convention: z_0 ~ u00 · Γ_0 and z_t ~ Γ_t[z_{t-1}]. The covariates repeat
    weekly, so one week of transition matrices is computed and reused.
    """
    def __init__(self, params: Params, init_dist, xs_fn: Callable[[int], jax.Array], scale: float):
        self.mu = np.asarray(params.emission.mu_vals(t=0, ys=0))
        self.std = np.asarray(params.emission.sigma(t=0, ys=0))
        self.phi = np.asarray(params.emission.phi())[0]
        self.scale = scale
        gammas = self._weekly_gammas(params, xs_fn)
        self.cum_gammas, self.cum_u0 = np.cumsum(gammas, axis=-1), np.cumsum(np.asarray(init_dist).ravel() @ gammas[0])

    @staticmethod
    def _weekly_gammas(params: Params, xs_fn) -> np.ndarray:
        """(WEEK, K, K) transition matrices of one week, checked to repeat in the next."""
        gammas = np.asarray(params.transition_matrices(N=2 * WEEK, xs=xs_fn(2 * WEEK)))
        if not np.allclose(gammas[:WEEK], gammas[WEEK:]):
            raise ValueError("The transition matrices do not repeat weekly")
        return gammas[:WEEK]

    def simulate(self, p: np.ndarray, seed: int, n_max: int, max_steps: int = 10_000_000) -> dict:
        """Simulate until n_max votes; every array ends at the n_max-th vote."""
        rng = np.random.default_rng(seed)
        path, emissions, feedback = self._until_votes(rng, p, n_max, max_steps)
        T = np.flatnonzero(feedback)[n_max - 1] + 1
        temps, votes = self._votes(rng, feedback[:T])
        return {"emissions": emissions[:T], "path": path[:T], "temps": temps, "feedback": feedback[:T].astype(int),
                "votes": votes, "seed": seed}

    def _until_votes(self, rng, p: np.ndarray, n_max: int, max_steps: int) -> tuple[np.ndarray, ...]:
        """(path, emissions, feedback), drawn CHUNK steps at a time until the feedback holds n_max votes."""
        chunks, last = [], (None, None)
        while (n_votes := sum(int(f.sum()) for *_, f in chunks)) < n_max:
            if len(chunks) * CHUNK >= max_steps:
                raise RuntimeError(f"Only {n_votes}/{n_max} votes after {max_steps} steps")
            path, ys = self._chunk(rng, len(chunks) * CHUNK, *last)
            chunks.append((path, ys, rng.random(CHUNK) < p[path]))
            last = (path[-1], ys[-1])
        return tuple(np.concatenate(a) for a in zip(*chunks))

    def _chunk(self, rng, t0: int, s, y) -> tuple[np.ndarray, np.ndarray]:
        """CHUNK states and emissions from step t0 on, continuing from state s and emission y (None at t = 0)."""
        z, u = rng.standard_normal(CHUNK), rng.random(CHUNK)
        path, ys = np.empty(CHUNK, dtype=int), np.empty(CHUNK)
        for i in range(CHUNK):
            s, y = self._step(t0 + i, s, y, u[i], z[i])
            path[i], ys[i] = s, y
        return path, ys

    def _step(self, t: int, s, y, u: float, z: float) -> tuple[int, float]:
        """z_t by inverse CDF from the uniform u, then its AR(1) emission from the standard normal z."""
        cum = self.cum_u0 if s is None else self.cum_gammas[t % WEEK, s]
        s = min(int(np.searchsorted(cum, u * cum[-1])), len(cum) - 1)
        mean = self.mu[s] if y is None else self.mu[s] + self.phi[s] * (y - self.mu[s])
        return s, mean + self.std[s] * z

    def _votes(self, rng, feedback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Temperatures T_t ~ U(15, 25) and, where f_t = 1, a vote drawn from the ordered logit with the true
        cut-points, P(vote <= k | T) = σ((c_{k+1} - T) / s); -1 elsewhere."""
        temps = rng.uniform(*TEMP_RANGE, size=len(feedback))
        cum = expit((CUTPOINTS[None, :] - temps[:, None]) / self.scale)  # (T, 4) P(vote <= k | T)
        probs = np.diff(cum, prepend=0.0, append=1.0, axis=1)            # (T, 5) P(vote = k | T)
        u = rng.random(len(feedback))
        votes = (u[:, None] > probs.cumsum(axis=1)[:, :-1]).sum(axis=1)  # categorical draw by inverse CDF
        return temps, np.where(feedback, votes, -1)


class DatasetDrawer:
    """One dataset per seed, each until n_max votes; every one is saved to datasets/ as soon as it is drawn."""
    def __init__(self, simulator: FeedbackSimulator, n_max: int, out_dir: str):
        self.simulator, self.n_max = simulator, n_max
        self.dir = os.path.join(out_dir, "datasets")
        os.makedirs(self.dir, exist_ok=True)

    def draw(self, p: np.ndarray, seeds: list[int]) -> list[dict]:
        return [self._draw_one(p, k, seed, len(seeds)) for k, seed in enumerate(seeds)]

    def _draw_one(self, p: np.ndarray, k: int, seed: int, R: int) -> dict:
        t0 = time.time()
        sim = self.simulator.simulate(p, seed, self.n_max)
        np.savez(os.path.join(self.dir, f"dataset_{k:03d}.npz"), **sim)
        print(f"Simulated dataset {k + 1}/{R}: {len(sim['path'])} steps ({time.time() - t0:.1f} s)")
        return sim


# --- Comfort curve ------------------------------------------------------------------

class ComfortCurve:
    """Ordered-logit fit of the cut-points c_1..c_4 [°C].

    statsmodels fits P(vote <= k | T) = F(τ_k - β (T - 20)) with params (β, τ_1, log(τ_2 - τ_1), ...), so
    c_k = 20 + τ_k / β. NaN until every category has a vote, and when the optimiser does not converge (typically votes
    perfectly separated by temperature). A slope β <= 0 is kept: it is what the data give, and the cut-points then
    come out in reverse order.
    """
    FAILED = dict.fromkeys(CUT_NAMES, np.nan)

    @classmethod
    def fit(cls, temps: np.ndarray, votes: np.ndarray) -> dict:
        if len(np.unique(votes)) < N_CATS:
            return dict(cls.FAILED)
        res = cls._mle(temps, votes)
        if not res.mle_retvals["converged"]:
            return dict(cls.FAILED)
        return cls._cutpoints(np.asarray(res.params))

    @staticmethod
    def _mle(temps: np.ndarray, votes: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return OrderedModel(votes, (temps - T_CENTRE)[:, None], distr="logit").fit(method="bfgs", disp=False)

    @staticmethod
    def _cutpoints(theta: np.ndarray) -> dict:
        with np.errstate(divide="ignore", invalid="ignore"):
            c = T_CENTRE + (theta[1] + np.concatenate([[0.0], np.cumsum(np.exp(theta[2:]))])) / theta[0]
        return dict(zip(CUT_NAMES, c))


# --- Estimation ---------------------------------------------------------------------

def dataset_rows(sim: dict, k: int, grid: np.ndarray) -> list[dict]:
    """One row per (N, cut-point): the cut-point fitted to the dataset's first N votes and t_N, its N-th vote."""
    vote_times = np.flatnonzero(sim["feedback"])
    rows = []
    for n, t_n in zip(grid, vote_times[grid - 1]):
        first = vote_times[:n]
        fit = ComfortCurve.fit(sim["temps"][first], sim["votes"][first])
        base = {"dataset": k, "seed": sim["seed"], "n_votes": int(n), "t_N": int(t_n)}
        rows += [{**base, "parameter": name, "estimator": "logit", "estimate": fit[name]} for name in CUT_NAMES]
    return rows


def estimate(sims: list[dict], grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for k, sim in enumerate(sims):
        t0 = time.time()
        rows += dataset_rows(sim, k, grid)
        print(f"Estimated dataset {k + 1}/{len(sims)} ({time.time() - t0:.1f} s)")
    estimates = pd.DataFrame(rows)
    estimates["true"] = estimates["parameter"].map(TRUE)
    return estimates


def summarise(estimates: pd.DataFrame) -> pd.DataFrame:
    """Per (parameter, estimator, N): the number R of usable fits, mean, sd, SE and CI of the mean and the
    2.5 / 97.5 % quantiles over the datasets."""
    groups = estimates.groupby(["parameter", "estimator", "n_votes"], sort=False)[["estimate", "true"]]
    return groups.apply(_summary_row).reset_index()


def _summary_row(group: pd.DataFrame) -> pd.Series:
    x = group["estimate"].dropna().to_numpy()
    nan = dict.fromkeys(["mean", "sd", "se", "ci_lo", "ci_hi", "q_lo", "q_hi"], np.nan)
    return pd.Series({"R": len(x), **(_intervals(x) if len(x) >= 2 else nan), "true": group["true"].iloc[0]})


def _intervals(x: np.ndarray) -> dict:
    mean, sd, t = x.mean(), x.std(ddof=1), stats.t.ppf(0.975, df=len(x) - 1)
    se = sd / np.sqrt(len(x))
    q_lo, q_hi = np.quantile(x, [0.025, 0.975])
    return {"mean": mean, "sd": sd, "se": se, "ci_lo": mean - t * se, "ci_hi": mean + t * se, "q_lo": q_lo,
            "q_hi": q_hi}


# --- Study --------------------------------------------------------------------------

class SampleSizeStudy:
    """One run: simulate the datasets, fit the comfort curve on the grid of N and save the results."""
    def __init__(self, args: argparse.Namespace):
        self.args, self.room, self.K = args, room_name(args.room), args.states
        self.p = true_feedback(args)
        self.params, self.cols, self.room_data = self._load_model(args)
        self.out_dir, _ = run_dirs(args)
        os.makedirs(self.out_dir, exist_ok=True)

    @staticmethod
    def _load_model(args) -> tuple:
        params, cfg, room_data = load_saved(args.model, args.room, args.states, args.tag)
        if not hasattr(params.emission, "phi"):
            raise SystemExit(f"{args.model} has no AR emission; the simulator needs an AR(1) model")
        return params, cfg.covariate_cols, room_data

    def xs(self, T: int) -> jax.Array:
        return week_covariates(T, self.cols)

    @property
    def title(self) -> str:
        p = ", ".join(f"{x:.4f}" for x in self.p)
        return f"{self.args.model}, {self.room}, K={self.K}, p=({p}), beta={round(1 / self.args.scale, 2):g}"

    @property
    def grid(self) -> np.ndarray:
        return np.unique(np.append(np.arange(self.args.n_step, self.args.n_max + 1, self.args.n_step), self.args.n_max))

    def run(self):
        print(f"True P(feedback | state) = {np.round(self.p, 5)}")
        simulator = FeedbackSimulator(self.params, self.room_data.init_dist, self.xs, self.args.scale)
        sims = DatasetDrawer(simulator, self.args.n_max, self.out_dir).draw(
            self.p, [self.args.seed + k for k in range(self.args.R)])
        estimates = estimate(sims, self.grid)
        summary = summarise(estimates)
        estimates.to_csv(os.path.join(self.out_dir, "estimates.csv"), index=False)
        summary.to_csv(os.path.join(self.out_dir, "summary.csv"), index=False)
        self._run_json()
        print("\nUsable fits per N:\n" + summary.pivot(index="n_votes", columns="parameter", values="R").to_string())
        print(f"\nSaved results to {self.out_dir}\nPlot with "
              f"drivers.simulation.plot_sample_size --room {self.args.room} -K {self.K} --scale {self.args.scale:g}")

    def _run_json(self):
        a = self.args
        run = {"room": self.room, "model": a.model, "states": self.K, "p": self.p.tolist(), "scale": a.scale,
               "cutpoints": CUTPOINTS.tolist(), "n_max": a.n_max, "R": a.R, "title": self.title}
        with open(os.path.join(self.out_dir, "run.json"), "w") as f:
            json.dump(run, f, indent=2)


# --- CLI ----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    parser.add_argument("--n-max", type=int, default=300, help="simulate every dataset until this many votes")
    parser.add_argument("--n-step", type=int, default=5, help="estimate at N = n_step, 2·n_step, ..., n_max")
    args = parser.parse_args()
    validate_args(parser, args)
    return args


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace):
    if args.R < 2:
        parser.error("--R must be at least 2 to estimate the spread")
    if args.p is not None and (len(args.p) != args.states or not all(0 <= x <= 1 for x in args.p) or not any(args.p)):
        parser.error(f"--p needs {args.states} values in [0, 1], at least one positive")
    if args.scale <= 0:
        parser.error("--scale must be positive")


if __name__ == "__main__":
    SampleSizeStudy(parse_args()).run()
