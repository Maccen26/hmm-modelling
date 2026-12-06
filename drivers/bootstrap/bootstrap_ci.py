"""Bootstrap covariance matrices and 95% percentile intervals of the working and natural parameters of a saved fit.

Every kept refit theta*_b from `drivers.bootstrap.parametric_bootstrap` is transformed to its natural parameters
eta*_b = g(theta*_b) (mu, sigma, phi, marginal SD, Gamma per covariate setting, beta). Then, for both:

    Cov  = sample covariance of the B kept draws
    SE   = sqrt(diag(Cov))
    CI   = [2.5%, 97.5%] quantiles of the draws (percentile interval)

Only refits whose relative gradient norm |grad| / |objective| is below `--rel-tol` are kept. Working parameters that no refit moves (SD < 1e-6:
a logit at the boundary, whose transition never occurs in the simulated data, or the beta of such a transition) are
marked degenerate and get no interval.

Writes
  - `{model}_bootstrap_ci.csv` next to the fit (estimate, se, lo, hi per parameter; read by `params_table`),
  - `bootstrap/{model}_cov_working.csv` and `bootstrap/{model}_cov_natural.csv`,
  - `bootstrap/{model}_ci_comparison.csv`: the percentile intervals next to the sandwich Wald intervals of
    `drivers.analysis.standard_errors`, if those exist.

    uv run python -m drivers.bootstrap.bootstrap_ci results/room_015/calibrated_anchor -K 3
"""
import jax
jax.config.update("jax_enable_x64", True)

import argparse
import os

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.flatten_util import ravel_pytree

from drivers.analysis.params_table import Z, bounds
from drivers.analysis.standard_errors import flat_names, natural_vector
from drivers.bootstrap.parametric_bootstrap import fit_path, out_dir
from drivers.utils import load_model

META = ["b", "loss", "converged", "grad_norm", "seconds"]


def summary(kind: str, names: list[str], estimate: np.ndarray, draws: np.ndarray) -> pd.DataFrame:
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({"kind": kind, "parameter": names, "estimate": estimate,
                         "se": draws.std(axis=0, ddof=1), "lo": lo, "hi": hi})


def excludes_zero(lo, hi) -> np.ndarray:
    return (lo > 0) | (hi < 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", help="folder holding the states_{K}/ subfolders")
    parser.add_argument("--states", "-K", type=int, required=True)
    parser.add_argument("--model", default="ar1_hmm_beta_1", help="slug of the saved fit")
    parser.add_argument("--rel-tol", type=float, default=1e-6,
                        help="keep refits with |gradient| / |objective| below this (default 1e-6)")
    args = parser.parse_args()
    k, fit_dir, boot_dir = args.states, os.path.join(args.results_dir, f"states_{args.states}"), out_dir(
        args.results_dir, args.states)

    saved = load_model(fit_path(args.results_dir, k, args.model))
    params, d = saved["result"].params, saved["data"]
    trainable, static = eqx.partition(params, eqx.is_inexact_array)
    theta_hat, unravel = ravel_pytree(trainable)
    covariates = list(saved.get("covariate_cols", ()))
    settings = {c: x for c, x in zip(covariates, jnp.eye(len(covariates)))}
    nat_fn = lambda th: jnp.concatenate(
        [v.ravel() for v in natural_vector(eqx.combine(unravel(th), static), d.ys, settings).values()])
    nat_names = flat_names(natural_vector(params, d.ys, settings))

    boot = pd.read_csv(os.path.join(boot_dir, f"{args.model}_bootstrap_thetas.csv"))
    names = [c for c in boot.columns if c not in META]
    thetas = boot[names].to_numpy()
    rel_grad = boot["grad_norm"].to_numpy() / np.abs(boot["loss"].to_numpy())
    keep = np.isfinite(thetas).all(axis=1) & (rel_grad < args.rel_tol)
    thetas = thetas[keep]
    etas = np.asarray(jax.vmap(nat_fn)(jnp.asarray(thetas)))
    print(f"K={k}: {len(boot)} refits, B = {int(keep.sum())} kept (finite, |gradient| / |objective| < {args.rel_tol:g})")

    table = pd.concat([summary("working", names, np.asarray(theta_hat), thetas),
                       summary("natural", nat_names, np.asarray(nat_fn(theta_hat)), etas)], ignore_index=True)
    table["degenerate"] = (table["kind"] == "working") & (table["se"] < 1e-6)
    table.loc[table["degenerate"], ["lo", "hi"]] = np.nan
    out = os.path.join(fit_dir, f"{args.model}_bootstrap_ci.csv")
    table.to_csv(out, index=False)
    print(f"wrote {out}")

    for kind, draws, labels in (("working", thetas, names), ("natural", etas, nat_names)):
        out = os.path.join(boot_dir, f"{args.model}_cov_{kind}.csv")
        pd.DataFrame(np.cov(draws, rowvar=False), index=labels, columns=labels).to_csv(out)
        print(f"wrote {out}")

    sandwich_path = os.path.join(fit_dir, f"{args.model}_standard_errors.csv")
    if os.path.exists(sandwich_path):
        sw = pd.read_csv(sandwich_path)[["parameter", "se"]].rename(columns={"se": "se_sandwich"})
        cmp = table.merge(sw, on="parameter", how="left")
        b = np.array([bounds(n) for n in cmp["parameter"]])
        cmp["lo_sandwich"] = np.clip(cmp["estimate"] - Z * cmp["se_sandwich"], b[:, 0], b[:, 1])
        cmp["hi_sandwich"] = np.clip(cmp["estimate"] + Z * cmp["se_sandwich"], b[:, 0], b[:, 1])
        cmp["excl0_boot"] = excludes_zero(cmp["lo"], cmp["hi"])
        cmp["excl0_sandwich"] = excludes_zero(cmp["lo_sandwich"], cmp["hi_sandwich"])
        out = os.path.join(boot_dir, f"{args.model}_ci_comparison.csv")
        cmp.to_csv(out, index=False)
        print(f"wrote {out}")
        tr = cmp[cmp["parameter"].str.startswith("transition.") & ~cmp["degenerate"]]
        flips = tr[tr["excl0_boot"] != tr["excl0_sandwich"]]
        print("transition parameters whose 'excludes 0' changes vs the sandwich:")
        print(flips[["parameter", "estimate", "lo", "hi", "lo_sandwich", "hi_sandwich"]].to_string(index=False))
