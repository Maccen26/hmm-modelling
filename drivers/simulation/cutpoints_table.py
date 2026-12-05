"""LaTeX table of the estimated comfort-curve cut-points at selected numbers of votes N, one block per vote slope β.

Reads `summary.csv` of the `sample_size` runs (one per `--scales`, β = 1/scale) and writes, for each cut-point c_k
and each N, the 2.5 % quantile, the mean and the 97.5 % quantile over the simulated datasets (`q_lo`, `mean`,
`q_hi` of the ordered-logit estimator). The blocks are ordered by β. Written to
`Thesis/Tables/{room}_cutpoints_quantiles.tex`.

    uv run python -m drivers.simulation.cutpoints_table --room 15 -K 3 --scales 3.125 0.431034
"""
import argparse
import os
from types import SimpleNamespace

import pandas as pd

from drivers.models.utils import TAG, room_name
from drivers.simulation.common import CUT_NAMES, CUTPOINTS, run_dirs
from drivers.utils import THESIS_TABLES_DIR

N_VOTES = (10, 40, 100, 200, 300)
STATS = ("q_lo", "mean", "q_hi")


def run_summary(args, scale: float) -> pd.DataFrame:
    """The logit cut-point rows of one run's summary.csv, indexed by (parameter, n_votes)."""
    run = SimpleNamespace(room=args.room, tag=args.tag, states=args.states, model=args.model, p=None,
                          scale=scale, R=args.R, seed=args.seed)
    df = pd.read_csv(os.path.join(run_dirs(run)[0], "summary.csv"))
    df = df[(df["estimator"] == "logit") & df["parameter"].isin(CUT_NAMES) & df["n_votes"].isin(N_VOTES)]
    missing = set(N_VOTES) - set(df["n_votes"])
    if missing:
        raise SystemExit(f"scale {scale:g}: no rows for N = {sorted(missing)}")
    return df.set_index(["parameter", "n_votes"])


def block(beta: float, summary: pd.DataFrame) -> list[str]:
    """One row per cut-point; the β is written in the first row only."""
    rows = []
    for k, (name, true) in enumerate(zip(CUT_NAMES, CUTPOINTS)):
        cells = [f"{summary.loc[(name, n), s]:.2f}" for n in N_VOTES for s in STATS]
        rows.append(" & ".join([f"{beta:.2f}" if k == 0 else "", f"$c_{k + 1}$ ({true:g})", *cells]) + " \\\\")
    return rows


def latex(blocks: list[list[str]], caption: str, label: str) -> str:
    groups = " & ".join(f"\\multicolumn{{3}}{{c}}{{$N = {n}$}}" for n in N_VOTES)
    rules = " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(N_VOTES)))
    header = " & ".join(["$\\beta$", "Cut-point [°C]", *["2.5\\,\\%", "Mean", "97.5\\,\\%"] * len(N_VOTES)])
    body = "\n\\hline\n".join("\n".join(b) for b in blocks)
    return "\n".join([
        "\\begin{table}[H]", "\\centering", "\\begin{adjustbox}{max width=\\textwidth}",
        f"\\begin{{tabular}}{{cl{'c' * 3 * len(N_VOTES)}}}", "\\hline",
        f" & & {groups} \\\\", rules, f"{header} \\\\", "\\hline", body, "\\hline",
        "\\end{tabular}", "\\end{adjustbox}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, required=True, help="room number, e.g. 15 for room_015")
    parser.add_argument("--states", "-K", type=int, default=3)
    parser.add_argument("--model", default="ar1_hmm_beta_1", help="slug of the AR(1) fit the runs simulate from")
    parser.add_argument("--label", default="AR(1)-HMM($\\beta$)", help="model name used in the caption")
    parser.add_argument("--tag", default=TAG, help=f"data tag (default {TAG})")
    parser.add_argument("--scales", type=float, nargs="+", required=True,
                        help="the --scale of each sample_size run; the vote slope is beta = 1/scale")
    parser.add_argument("--R", type=int, default=200, help="number of simulated datasets of the runs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    betas = sorted((1 / s, s) for s in args.scales)
    room = room_name(args.room)
    name = f"{room}_cutpoints_quantiles"
    shown = " and ".join(f"$\\beta = {beta:.2f}$" for beta, _ in betas)
    caption = (f"{room.replace('_', ' ').title()}: 2.5\\,\\% quantile, mean and 97.5\\,\\% quantile over the {args.R} "
               f"simulated datasets of the estimated cut-points after $N$ votes, for the {args.label} with "
               f"$K={args.states}$ states and votes drawn from the ordinal logistic model with {shown}. "
               f"The true value is given in parentheses.")
    tex = latex([block(beta, run_summary(args, s)) for beta, s in betas], caption, f"tab:{name}")
    path = THESIS_TABLES_DIR / f"{name}.tex"
    path.write_text(tex)
    print(f"wrote {path}")
