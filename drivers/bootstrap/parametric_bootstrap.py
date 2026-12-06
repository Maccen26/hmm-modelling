"""Parametric bootstrap of the working parameters of a saved (ridge-penalised) AR(1)-HMM(beta) fit.

    1. Simulate B series of the training length from the fitted model, with the training covariates x_t
       (z_0 ~ delta Gamma_0, z_t ~ Gamma_t[z_{t-1}], y_t = mu_s + phi_s (y_{t-1} - mu_s) + sigma_s eps_t;
       y_0 is the observed first value, which the conditional likelihood does not score).
    2. Refit every series with the same penalised loss and L-BFGS settings, started at the estimate
       (the ordered means mu_1 < ... < mu_K rule out label switching).
    3. Save the B refitted working-parameter vectors; `drivers.bootstrap.bootstrap_ci` turns them into the
       covariance matrices and percentile intervals of the working and natural parameters.

Writes `bootstrap/{model}_bootstrap_thetas.csv` under the fit's `states_{K}/` folder.

    uv run python -m drivers.bootstrap.parametric_bootstrap results/room_015/calibrated_anchor -K 3 --B 500
"""
import os

# One XLA thread per worker: the workers run in parallel instead.
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax
jax.config.update("jax_enable_x64", True)

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
import optax.tree_utils as otu
from jax.flatten_util import ravel_pytree

from drivers.analysis.standard_errors import leaf_names
from drivers.utils import load_model
from src.api.v5 import LBFGSSolver


def fit_path(results_dir: str, states: int, model: str) -> str:
    return os.path.join(results_dir, f"states_{states}", f"{model}.pkl")


def out_dir(results_dir: str, states: int) -> str:
    return os.path.join(results_dir, f"states_{states}", "bootstrap")


# --- Simulation ---------------------------------------------------------------------

def simulate(params, xs, init_dist, y0: float, key, B: int) -> np.ndarray:
    """(B, T) CO2 series simulated from the fitted model with the training covariates."""
    gammas = params.transition_matrices(N=len(xs), xs=xs)  # (T, K, K)
    em = params.emission
    mu, sigma, phi = em.mu_vals(0, 0), em.sigma(0, 0), em.phi()[0]
    log_u0 = jnp.log(jnp.ravel(init_dist) @ gammas[0])

    def one(key):
        k0, k1, k2 = jax.random.split(key, 3)
        s0 = jax.random.categorical(k0, log_u0)
        keys, eps = jax.random.split(k1, len(xs) - 1), jax.random.normal(k2, (len(xs) - 1,))

        def step(carry, inp):
            s, y = carry
            gamma, k, e = inp
            s = jax.random.categorical(k, jnp.log(gamma[s]))
            y = mu[s] + phi[s] * (y - mu[s]) + sigma[s] * e
            return (s, y), y

        _, ys = jax.lax.scan(step, (s0, jnp.asarray(y0, dtype=float)), (gammas[1:], keys, eps))
        return jnp.concatenate([jnp.array([y0]), ys])

    return np.asarray(jax.jit(jax.vmap(one))(jax.random.split(key, B)))


# --- Refitting (one process per worker) ---------------------------------------------

_W: dict = {}


def _init_worker(path: str):
    saved = load_model(path)
    cfg = saved["config"]
    _W.update(saved=saved, solver=LBFGSSolver(n_iter=cfg.n_iter, tol=cfg.tol), loss=cfg.loss.fn)


def _refit(job: tuple[int, np.ndarray]) -> dict:
    b, ys = job
    saved, solver, loss = _W["saved"], _W["solver"], _W["loss"]
    params, d = saved["result"].params, saved["data"]
    data = (jnp.asarray(ys), d.xs, d.init_dist)
    t0 = time.time()
    result = solver.fit(params=params, loss_fn=loss, data=data)
    trainable = eqx.partition(result.params, eqx.is_inexact_array)[0]
    grad = jax.grad(lambda p: loss(eqx.combine(p, eqx.partition(result.params, eqx.is_inexact_array)[1]), data))(trainable)
    theta = np.asarray(ravel_pytree(trainable)[0])
    return {"b": b, "loss": result.loss, "converged": result.converged,
            "grad_norm": float(otu.tree_norm(grad)), "seconds": time.time() - t0, "theta": theta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", help="folder holding the states_{K}/ subfolders")
    parser.add_argument("--states", "-K", type=int, required=True)
    parser.add_argument("--model", default="ar1_hmm_beta_1", help="slug of the saved fit")
    parser.add_argument("--B", type=int, default=500, help="number of bootstrap samples (default 500)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    path = fit_path(args.results_dir, args.states, args.model)
    saved = load_model(path)
    params, d, cfg = saved["result"].params, saved["data"], saved["config"]
    names = leaf_names(eqx.partition(params, eqx.is_inexact_array)[0])
    print(f"{args.model} ({cfg.room}, K={cfg.states}, loss={cfg.loss.slug}): T={len(d.ys)}, "
          f"{len(names)} working parameters, B={args.B}, {args.workers} workers")

    sims = simulate(params, d.xs, d.init_dist, float(d.ys[0]), jax.random.PRNGKey(args.seed), args.B)
    print(f"simulated {sims.shape}; mean {sims.mean():.0f} ppm vs observed {float(d.ys.mean()):.0f} ppm")

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(path,)) as pool:
        for i, r in enumerate(pool.map(_refit, enumerate(sims)), 1):
            rows.append(r)
            if i % 25 == 0 or i == args.B:
                print(f"  {i}/{args.B} refits, {time.time() - t0:.0f}s, "
                      f"{sum(x['converged'] for x in rows)} converged by the gradient tolerance")

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "theta"} for r in rows])
    table = pd.concat([table, pd.DataFrame(np.stack([r["theta"] for r in rows]), columns=names)], axis=1)
    os.makedirs(out_dir(args.results_dir, args.states), exist_ok=True)
    out = os.path.join(out_dir(args.results_dir, args.states), f"{args.model}_bootstrap_thetas.csv")
    table.to_csv(out, index=False)
    print(f"wrote {out}")
