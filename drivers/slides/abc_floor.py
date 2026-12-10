"""Slide figure: the causal anchor floor against the 8 day floor of ABC (Automatic Baseline Correction),
both on the raw CO2 readings of one room, saved to `plots/<room>/slides/`.

ABC takes the lowest reading in a trailing 8 day window as the outdoor level; the anchor floor is the
`causal_baseline` that `clean_room_data_anchor` subtracts.

    uv run python -m drivers.slides.abc_floor --room 15
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from drivers.data.clean_room_data import load_co2, room_slug
from drivers.data.clean_room_data_anchor import causal_baseline
from drivers.models.utils import PLOTS_DIR

ABC_WINDOW = "8D"


def plot_abc_floor(co2: pd.Series, room_name: str):
    anchor, _, _ = causal_baseline(co2)
    abc = co2.rolling(ABC_WINDOW).min()[co2.index[0] + pd.Timedelta(ABC_WINDOW):]  # first full window onwards
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(anchor, lw=1.5, color="tab:red", label="Our floor (causal anchor)")
    ax.plot(abc, lw=1.5, color="tab:blue", label="ABC floor (8 day trailing minimum)")
    ax.set(title=room_name, xlabel="Date", ylabel="CO$_2$ [ppm]", xlim=(co2.index[0], co2.index[-1]))
    ax.legend()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", type=int, default=15, help="room number, e.g. 15 -> 'Room 015'")
    args = parser.parse_args()

    room_name = f"Room {args.room:03d}"
    data_name = room_slug(room_name)
    save_dir = os.path.join(PLOTS_DIR, data_name, "slides")
    os.makedirs(save_dir, exist_ok=True)
    fig = plot_abc_floor(load_co2(room_name), room_name)
    fig.tight_layout()
    path = os.path.join(save_dir, f"{data_name}_abc_floor.png")
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")
