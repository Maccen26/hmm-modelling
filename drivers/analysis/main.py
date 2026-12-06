"""Run every analysis driver for one room's saved fits: the Results-chapter tables and plots and the comfort curve.

Needs the fits from `drivers.models.main` and, for the parameter intervals, the bootstrap from `drivers.bootstrap.main`.

    uv run python -m drivers.analysis.main [--room 15]
"""
import argparse

from drivers.utils import run_driver

STATES = (2, 3, 4, 5, 6)   # model-comparison tables
HORIZONS = (1, 2, 4, 6, 8)
MODEL = "ar1_hmm_beta_1"
DETAIL_STATES = (3, 4)     # fits shown in detail: test metrics, parameters, diagnostic plots


def main(room: int):
    results = f"results/room_{room:03d}/calibrated_anchor"
    run_driver("drivers.analysis.model_comparison_table", results, "--states", *STATES, "--horizons", *HORIZONS)
    run_driver("drivers.analysis.test_metrics_table", results, "--rows", *(f"{MODEL}:{k}" for k in DETAIL_STATES))
    for k in DETAIL_STATES:
        run_driver("drivers.analysis.standard_errors", results, "-K", k)
        run_driver("drivers.analysis.params_table", results, "-K", k)
    run_driver("drivers.analysis.replot", "--room", room, "--states", *DETAIL_STATES)
    run_driver("drivers.analysis.comfort_curve", "--room", room)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, default=15, help="room number, e.g. 15 for room_015 (default 15)")
    main(parser.parse_args().room)
