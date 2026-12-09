"""Run the parametric bootstrap, then its covariance matrices and percentile intervals, for the Results-chapter fits.

Needs the fits from `drivers.models.main`; `drivers.analysis.params_table` reads the bootstrap intervals this
writes, so run it before `drivers.analysis.main`. Takes about an hour (B = 500 refits per fit).

    uv run python -m drivers.bootstrap.main [--room 15]
"""
import argparse

from drivers.utils import run_driver

MODEL = "ar1_hmm_beta_1"
DETAIL_STATES = (3, 4)
B = 500


def main(room: int):
    results = f"results/room_{room:03d}/calibrated_anchor"
    for k in DETAIL_STATES:
        run_driver("drivers.bootstrap.parametric_bootstrap", results, "-K", k, "--model", MODEL, "--B", B)
        run_driver("drivers.bootstrap.bootstrap_ci", results, "-K", k, "--model", MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, default=15, help="room number, e.g. 15 for room_015 (default 15)")
    main(parser.parse_args().room)
