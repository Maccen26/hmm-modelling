"""Run every simulation driver for one room: sampled state paths and the state analysis on them, the feedback
rates, and the feedback sample-size runs with their plots and the cut-point quantile table.

Needs the fits from `drivers.models.main`. Slow: 100,000 paths per K and 200 simulated datasets per scale.

    uv run python -m drivers.simulation.main [--room 15]
"""
import argparse

from drivers.utils import run_driver

MODEL = "ar1_hmm_beta_1"
PATH_STATES = (3, 4)                # state paths, state tables and daily profiles
SAMPLE_SIZE_STATES = 3
SCALES = (0.431034, 3.125, 0.5)     # beta = 2.32 and beta = 0.32 (cut-point plots), and the weeks plot
TABLE_SCALES = (3.125, 0.431034)    # the runs in the cut-point quantile table (beta = 0.32 and 2.32)


def main(room: int):
    for k in PATH_STATES:
        run_driver("drivers.simulation.sample_paths", MODEL, "--room", room, "-K", k)
        run_driver("drivers.simulation.state_analysis", MODEL, "--room", room, "-K", k)
        run_driver("drivers.simulation.daily_state_bands", MODEL, "--room", room, "-K", k)
    run_driver("drivers.simulation.feedback_states", MODEL, "--room", room, "-K", SAMPLE_SIZE_STATES)
    for scale in SCALES:
        run_driver("drivers.simulation.sample_size", "--room", room, "-K", SAMPLE_SIZE_STATES, "--scale", scale)
        run_driver("drivers.simulation.plot_sample_size", "--room", room, "-K", SAMPLE_SIZE_STATES, "--scale", scale)
    run_driver("drivers.simulation.cutpoints_table", "--room", room, "-K", SAMPLE_SIZE_STATES, "--scales", *TABLE_SCALES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, default=15, help="room number, e.g. 15 for room_015 (default 15)")
    main(parser.parse_args().room)
