"""Fit the model chain for one room, once per number of states (the model-comparison tables cover K = 2, ..., 6).

    uv run python -m drivers.models.main [--room 15]
"""
import argparse

from drivers.utils import run_driver

STATES = (2, 3, 4, 5, 6)


def main(room: int):
    for k in STATES:
        run_driver("drivers.models.random_search", "--room", room, "--states", k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, default=15, help="room number, e.g. 15 for room_015 (default 15)")
    main(parser.parse_args().room)
