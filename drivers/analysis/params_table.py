"""LaTeX tables of the estimated working and natural parameters of one saved fit.

Writes five tables to `Thesis/Tables/`:
  - `params_working_emission_<name>`: mu0 / log mean differences, log sigma and phi tilde per state.
  - `params_working_transition_<name>`: the base logits log(gamma_ij / gamma_ii) next to the covariate
    effects beta on them; the diagonal is the reference and has neither.
  - `params_beta_transition_<name>`: only the covariate effects beta (models with covariates only).
  - `params_emission_<name>`: state mean, standard deviation and AR coefficient per state.
  - `params_transition_<name>`: the transition matrix at the base (all covariates 0) and with each
    covariate switched on alone.

95% intervals are read next to the fit, by `--ci`:
  - `bootstrap` (default): percentile intervals from `{model}_bootstrap_ci.csv`, written by
    `drivers.bootstrap.bootstrap_ci` (2.5% and 97.5% quantiles of the parametric-bootstrap refits).
  - `sandwich`: Wald intervals estimate +- 1.96 SE from `{model}_standard_errors.csv`, written by
    `drivers.analysis.standard_errors` (Hessian based), clipped to the parameter's range (sigma > 0,
    -1 < phi < 1, 0 <= gamma <= 1).
Without the file the intervals are left out.

    uv run python -m drivers.analysis.params_table results/room_015/calibrated_anchor -K 4
"""
import jax
jax.config.update("jax_enable_x64", True)

import argparse
import os

import numpy as np
import pandas as pd

from drivers.analysis.common import folder_parts
from drivers.utils import THESIS_TABLES_DIR, load_model, save_thesis_table
from src.api.v5 import Params

Z = 1.959964  # two-sided 95% normal quantile


def natural(params: Params, ys) -> dict[str, np.ndarray]:
    em, tr = params.emission, params.transition
    mu = em.mu_vals(0, ys) if hasattr(em, "mu_vals") else em.mu(0, ys)  # AR: means before the AR correction
    out = {"mu": mu, "sigma": em.sigma(0, ys)}
    if hasattr(em, "phi"):
        out["phi"] = em.phi()
    if hasattr(tr, "base_transition_matrix"):
        out["Gamma (base, x = 0)"] = tr.base_transition_matrix()
        out["beta"] = tr.beta
    else:
        out["Gamma"] = tr.transition_matrix()
    return {k: np.asarray(v) for k, v in out.items()}


def bounds(name: str) -> tuple[float, float]:
    """Range of a natural parameter, by its name in the standard-errors CSV."""
    if name.startswith("sigma"):
        return 0.0, np.inf
    if name.startswith("phi"):
        return -1.0, 1.0
    if name.startswith("Gamma"):
        return 0.0, 1.0
    return -np.inf, np.inf


def load_intervals(path: str, kind: str) -> dict[str, tuple[float, float]]:
    """`{parameter: (lower, upper)}`, or `{}` when the file has not been computed. `kind` is `bootstrap`
    (percentile columns lo/hi) or `sandwich` (Wald estimate +- Z se, clipped to the parameter range)."""
    if not os.path.exists(path):
        print(f"no intervals at {path}; tables are written without them")
        return {}
    df = pd.read_csv(path)
    if kind == "sandwich":
        b = np.array([bounds(n) for n in df["parameter"]])
        df["lo"] = np.clip(df["estimate"] - Z * df["se"], b[:, 0], b[:, 1])
        df["hi"] = np.clip(df["estimate"] + Z * df["se"], b[:, 0], b[:, 1])
    return {p: (lo, hi) for p, lo, hi in zip(df["parameter"], df["lo"], df["hi"])}


def iv_array(iv: dict, prefix: str, shape: tuple, offset: int = 0) -> np.ndarray:
    """The intervals of `prefix[i,j,...]` (indices shifted by `offset`) as an array of shape `shape + (2,)`;
    NaN where missing."""
    if not shape:
        return np.array(iv.get(prefix, (np.nan, np.nan)), dtype=float)
    keys = (f"{prefix}[{','.join(str(j + offset) for j in i)}]" for i in np.ndindex(shape))
    return np.array([iv.get(k, (np.nan, np.nan)) for k in keys], dtype=float).reshape(*shape, 2)


def ci(interval, fmt: str) -> str:
    """`[lower, upper]`, or `""` when the interval is missing."""
    lower, upper = interval
    if np.isnan(lower) or np.isnan(upper):
        return ""
    return f"[{fmt.format(lower)}, {fmt.format(upper)}]"


def cell(value: float, interval, fmt: str) -> str:
    """`value [lower, upper]`, or just `value` when the interval is missing."""
    return f"{fmt.format(value)} {ci(interval, fmt)}".rstrip()


def emission_table(nat: dict[str, np.ndarray], iv: dict) -> pd.DataFrame:
    k = len(nat["mu"])
    col = lambda name, v, fmt: [cell(a, b, fmt) for a, b in zip(v, iv_array(iv, name, (k,), offset=1))]
    table = pd.DataFrame({"State": np.arange(1, k + 1),
                          "$\\mu$ (ppm)": col("mu", nat["mu"], "{:.2f}"),
                          "$\\sigma$ (ppm)": col("sigma", nat["sigma"], "{:.2f}")})
    if "phi" in nat:
        table["$\\phi$"] = col("phi", nat["phi"][0], "{:.4f}")
        table["$\\sigma / \\sqrt{1 - \\phi^2}$ (ppm)"] = col(
            "sigma_marginal", nat["sigma"] / np.sqrt(1 - nat["phi"][0] ** 2), "{:.2f}")
    return table


def working_emission_table(em, iv: dict) -> pd.DataFrame:
    """State 1 holds mu0, state k > 1 the log difference log(mu_k - mu_{k-1})."""
    k = len(np.asarray(em.log_sigma))
    col = lambda name, v, fmt, shape=(k,): [cell(a, b, fmt) for a, b in zip(v, iv_array(iv, name, shape).reshape(-1, 2))]
    mu = col("emission.mu0", [float(em.mu0)], "{:.2f}", ()) + col("emission.log_mu_diff", np.asarray(em.log_mu_diff),
                                                                  "{:.4f}", (k - 1,))
    return pd.DataFrame({"State": np.arange(1, k + 1),
                         "$\\mu_0$ / $\\log(\\mu_k - \\mu_{k-1})$": mu,
                         "$\\log \\sigma$": col("emission.log_sigma", np.asarray(em.log_sigma), "{:.4f}"),
                         "$\\tilde{\\phi}$": col("emission.phi_tilde", np.asarray(em.phi_tilde)[0], "{:.4f}",
                                                (1, k))})


def full_beta(beta: np.ndarray) -> np.ndarray:
    """(K, K-1, ...) off-diagonal block -> (K, K, ...) with NaN on the reference diagonal."""
    k = beta.shape[0]
    out = np.full((k, k, *beta.shape[2:]), np.nan)
    out[~np.eye(k, dtype=bool)] = beta.reshape(k * (k - 1), *beta.shape[2:])
    return out


def state_rows(i: int, blocks: list[tuple[np.ndarray, np.ndarray, str]]) -> list[str]:
    """Row `i` of each `(matrix, intervals, format)` block side by side, followed by a row of the 95%
    intervals (left out when all are missing); NaN cells print as --."""
    k = blocks[0][0].shape[0]
    cells = [("--" if np.isnan(m[i, j]) else fmt.format(m[i, j])) for m, _, fmt in blocks for j in range(k)]
    rows = [f"{i + 1} & " + " & ".join(cells) + " \\\\"]
    cis = [ci(s[i, j], fmt.replace("+", "")) for _, s, fmt in blocks for j in range(k)]
    if any(cis):
        rows.append(" & " + " & ".join(f"{{\\footnotesize {c}}}" if c else "" for c in cis) + " \\\\")
    return rows


def transition_latex_stacked(blocks: dict[str, tuple[np.ndarray, np.ndarray, str]], caption: str, label: str) -> str:
    """Like `transition_latex`, but the blocks are stacked top to bottom as titled row groups of one
    `From x To` table, so it keeps K + 1 columns and needs no shrinking."""
    k = next(iter(blocks.values()))[0].shape[0]
    groups = [[f"\\multicolumn{{{k + 1}}}{{l}}{{{title}}} \\\\",
               *(r for i in range(k) for r in state_rows(i, [block]))] for title, block in blocks.items()]
    body = [r for n, g in enumerate(groups) for r in (["\\midrule"] if n else []) + g]
    return "\n".join([
        "\\begin{table}[H]", "\\centering",
        f"\\begin{{tabular}}{{l{'c' * k}}}", "\\hline",
        "From $\\backslash$ To & " + " & ".join(f"{j}" for j in range(1, k + 1)) + " \\\\", "\\hline",
        *body, "\\hline", "\\end{tabular}",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}", ""])


def transition_latex(blocks: dict[str, tuple[np.ndarray, np.ndarray, str]], caption: str, label: str) -> str:
    """One `From x To` block of columns per entry of `{title: (matrix, intervals (K, K, 2), format)}`; NaN cells
    print as --.

    Each state row is followed by a row of the 95% intervals (left out when all are missing).
    """
    k = next(iter(blocks.values()))[0].shape[0]
    states = " & ".join(f"{j}" for j in range(1, k + 1))
    header = " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{title}}}" for title in blocks)
    rules = " ".join(f"\\cmidrule(lr){{{2 + n * k}-{1 + (n + 1) * k}}}" for n in range(len(blocks)))
    rows = [r for i in range(k) for r in state_rows(i, list(blocks.values()))]
    col_spec = "l" + "|".join(["c" * k] * len(blocks))
    return "\n".join([
        "\\begin{table}[H]", "\\centering", "\\begin{adjustbox}{max width=\\textwidth}",
        f"\\begin{{tabular}}{{{col_spec}}}", "\\hline",
        f" & {header} \\\\", rules,
        "From $\\backslash$ To & " + " & ".join([states] * len(blocks)) + " \\\\", "\\hline",
        *rows, "\\hline", "\\end{tabular}", "\\end{adjustbox}",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}", ""])


def default_name(results_dir: str, model: str, states: int) -> str:
    """e.g. `room_015_calibrated_anchor_ar1_hmm_beta_1_K4`."""
    return "_".join([*folder_parts(results_dir), model, f"K{states}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", help="folder holding the states_{K}/ subfolders")
    parser.add_argument("--states", "-K", type=int, required=True)
    parser.add_argument("--model", default="ar1_hmm_beta_1", help="slug of the saved fit")
    parser.add_argument("--label", default="AR(1)-HMM($\\beta$,1)", help="model name used in the captions")
    parser.add_argument("--ci", choices=("bootstrap", "sandwich"), default="bootstrap",
                        help="bootstrap percentile or sandwich Wald intervals (default bootstrap)")
    args = parser.parse_args()

    saved = load_model(os.path.join(args.results_dir, f"states_{args.states}", f"{args.model}.pkl"))
    nat = natural(saved["result"].params, saved["data"].ys)
    name = default_name(args.results_dir, args.model, args.states)
    room = saved["config"].room.replace("_", " ").capitalize()

    of = f"of the {args.label} with $K={args.states}$ states"
    rows_cols = "Rows are the current state $i$, columns the next state $j$"
    params = saved["result"].params
    ci_file = f"{args.model}_bootstrap_ci.csv" if args.ci == "bootstrap" else f"{args.model}_standard_errors.csv"
    iv = load_intervals(os.path.join(args.results_dir, f"states_{args.states}", ci_file), args.ci)
    k = args.states
    method = ("95\\% percentile confidence intervals from the parametric bootstrap" if args.ci == "bootstrap"
              else "95\\% Wald confidence intervals (estimate $\\pm 1.96$ SE, SE from the Hessian)")
    with_se = f" Brackets give {method}." if iv else ""

    def write_transition(kind: str, blocks: dict, caption: str, stacked: bool = False):
        path = str(THESIS_TABLES_DIR / f"params_{kind}_{name}.tex")
        latex = transition_latex_stacked if stacked else transition_latex
        with open(path, "w") as f:
            f.write(latex(blocks, caption=caption, label=f"tab:params_{kind}_{name}"))
        print("wrote", path)

    em_working = working_emission_table(params.emission, iv)
    print(em_working.to_string(index=False))
    print("wrote", save_thesis_table(
        em_working, name=f"params_working_emission_{name}", label=f"tab:params_working_emission_{name}",
        caption=f"{room}: estimated working emission parameters {of}. The state means are $\\mu_1 = \\mu_0$ and "
                f"$\\mu_k = \\mu_{{k-1}} + \\exp(\\log(\\mu_k - \\mu_{{k-1}}))$, "
                f"$\\sigma = \\exp(\\log \\sigma)$ and $\\phi = 2\\,\\mathrm{{sigmoid}}(\\tilde{{\\phi}}) - 1$.{with_se}",
        max_width=True, placement="H"))

    raw_covariates = list(saved.get("covariate_cols", ()))
    covariates = [c.replace("_", " ").capitalize() for c in raw_covariates]
    blocks = {"Base logits": (full_beta(np.asarray(params.transition.transition_logits)),
                              full_beta(iv_array(iv, "transition.transition_logits", (k, k - 1))), "{:+.2f}")}
    if "beta" in nat:
        beta_se = iv_array(iv, "transition.beta", nat["beta"].shape)
        beta_blocks = {f"$\\beta$: {c}": (full_beta(b), full_beta(s), "{:+.2f}")
                       for c, b, s in zip(covariates, nat["beta"], beta_se)}
        blocks |= beta_blocks
        write_transition(
            "beta_transition", beta_blocks,
            f"{room}: estimated covariate effects $\\beta$ on the transition logits "
            f"$\\log(\\gamma_{{ij}}/\\gamma_{{ii}})$ {of}. {rows_cols}; the diagonal is the reference "
            f"category.{with_se}")
    write_transition(
        "working_transition", blocks,
        f"{room}: estimated base logits $\\log(\\gamma_{{ij}}/\\gamma_{{ii}})$ and the covariate effects "
        f"$\\beta$ added to them {of}. {rows_cols}; the diagonal is the reference category.{with_se}")

    em = emission_table(nat, iv)
    print(em.to_string(index=False))
    print("wrote", save_thesis_table(
        em, name=f"params_emission_{name}", label=f"tab:params_emission_{name}",
        caption=f"{room}: estimated state means $\\mu$, standard deviations $\\sigma$, AR(1) coefficients "
                f"$\\phi$ and marginal standard deviations $\\sigma / \\sqrt{{1 - \\phi^2}}$ {of}.{with_se}",
        max_width=True, placement="H"))

    gamma = nat.get("Gamma (base, x = 0)", nat.get("Gamma"))
    if "beta" in nat:
        blocks = {"$\\Gamma$ ($x_t = 0$)": (gamma, iv_array(iv, "Gamma (base)", (k, k), offset=1), "{:.4f}")}
        # One block per covariate switched on alone, the others held at 0.
        for c, raw, x in zip(covariates, raw_covariates, np.eye(len(covariates))):
            blocks[f"$\\Gamma$: {c}"] = (np.asarray(params.transition.transition_matrix(x)),
                                          iv_array(iv, f"Gamma ({raw})", (k, k), offset=1), "{:.4f}")
    else:
        blocks = {"$\\Gamma$": (gamma, iv_array(iv, "Gamma", (k, k), offset=1), "{:.4f}")}
    write_transition(
        "transition", blocks,
        f"{room}: estimated transition matrix $\\Gamma$ {of}, shown from top to bottom at the base ($x_t = 0$) "
        f"and with each covariate set to 1 while the others are 0. {rows_cols}.{with_se}", stacked=True)
