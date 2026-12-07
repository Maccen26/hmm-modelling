"""Ordinal logistic thermal comfort curve fitted to a room's valid (de-duplicated) temperature votes.

Each valid vote is paired with the last raw temperature reading at most 30 min before it, and the votes are fitted
with statsmodels' OrderedModel (logit link) on the temperature:

    P(vote <= k | T) = σ(θ_k - β T)

The cut-points on the temperature scale are c_k = θ_k / β, with standard errors and 95 % Wald CIs from statsmodels' delta method.

Writes two thesis tables, Thesis/Tables/{room}_comfort_cutpoints.tex (the cut-points) and
Thesis/Tables/{room}_comfort_coefficients.tex (the statsmodels coefficient table, with significance at 5 %).

    uv run python -m drivers.analysis.comfort_curve --room 15
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

from drivers.data.create_summary_tables import filter_repeat_complaints, load_feedback, load_raw
from drivers.models.utils import room_name
from drivers.utils import save_thesis_table

TEMP_VALID = (10.0, 40.0)        # drops sensor glitches such as 421.8 °C
TOLERANCE = pd.Timedelta("30min")
ALPHA = 0.05


def votes_with_temperature(raw_room: str) -> pd.DataFrame:
    """Valid votes (`vote` 0-4) with the last temperature reading at most TOLERANCE before each."""
    fb = filter_repeat_complaints(load_feedback(raw_room))
    fb["vote"] = fb["value"].str.rsplit("_", n=1).str[-1].astype(int)
    ts = load_raw(raw_room).dropna(subset=["temperature"]).sort_values("datetime")
    ts = ts[ts["temperature"].between(*TEMP_VALID)]
    df = pd.merge_asof(fb.sort_values("datetime"), ts[["datetime", "temperature"]], on="datetime",
                       direction="backward", tolerance=TOLERANCE)
    print(f"{raw_room}: {len(fb)} valid votes, {df['temperature'].notna().sum()} with a temperature reading")
    return df.dropna(subset=["temperature"]).reset_index(drop=True)


def fit(df: pd.DataFrame):
    y = pd.Series(pd.Categorical(df["vote"], ordered=True))
    x = df["temperature"].to_frame("T")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OrderedModel(y, x, distr="logit").fit(method="bfgs", disp=False, maxiter=5000)


def cutpoints(res):
    """Cut-points c_k = θ_k / β with statsmodels' delta method (numerical Jacobian).

    statsmodels' params are (β, a_1, ..., a_K-1); transform_threshold_params maps them to (-inf, θ_1, ..., inf)."""
    return res._get_wald_nonlinear(lambda p: res.model.transform_threshold_params(p)[1:-1] / p[0])


def cutpoint_table(res) -> pd.DataFrame:
    nl = cutpoints(res)
    c, ci = nl.predicted(), nl.conf_int(alpha=ALPHA)
    return pd.DataFrame({"Cut-point": [f"opt{k}\\,$|$\\,opt{k + 1}" for k in range(len(c))],
                         "Estimate [°C]": c, "Std. error": nl.se_vectorized(), "2.5 %": ci[:, 0], "97.5 %": ci[:, 1]})


def coefficient_table(res) -> pd.DataFrame:
    """The coefficient table statsmodels prints, with a column for significance at the 5 % level."""
    ci = res.conf_int(ALPHA)
    return pd.DataFrame({"Parameter": [n.replace("T", "$\\beta$ ($T$)") for n in res.params.index],
                         "Coef.": res.params.to_numpy(), "Std. error": res.bse.to_numpy(),
                         "$z$": res.tvalues.to_numpy(), "P-val": res.pvalues.to_numpy(),
                         "2.5 %": ci[0].to_numpy(), "97.5 %": ci[1].to_numpy(),
                         "Significant": np.where(res.pvalues.to_numpy() < ALPHA, "Yes", "No")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, required=True, help="room number, e.g. 15 for room_015")
    args = parser.parse_args()

    room = room_name(args.room)
    raw_room = room.replace("_", " ").title()   # room_015 -> Room 015
    df = votes_with_temperature(raw_room)
    res = fit(df)
    print(res.summary())

    cuts, coefs = cutpoint_table(res), coefficient_table(res)
    print(cuts.round(3).to_string(index=False), "\n")
    print(coefs.round(4).to_string(index=False))

    n = len(df)
    print(save_thesis_table(
        cuts, name=f"{room}_comfort_cutpoints", label=f"tab:{room}_comfort_cutpoints", placement="H",
        caption=f"{raw_room}: cut-points of the thermal comfort curve on the temperature scale, "
                f"$c_k = \\theta_k / \\beta$, estimated by ordinal logistic regression on the {n} valid votes, "
                f"with delta-method standard errors and 95\\,\\% Wald confidence intervals."))
    print(save_thesis_table(
        coefs, name=f"{room}_comfort_coefficients", label=f"tab:{room}_comfort_coefficients", placement="H",
        float_cols_4dp=["P-val"],
        caption=f"{raw_room}: coefficients of the ordinal logistic regression on the {n} valid votes as reported "
                f"by statsmodels, with $T$ the temperature. The thresholds $k/(k+1)$ are "
                f"statsmodels' parametrisation: the first is $\\theta_1$, the others the log-increments "
                f"$\\log(\\theta_k - \\theta_{{k-1}})$. Significance is at the 5\\,\\% level."))
