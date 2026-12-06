"""Run every data driver for one room: clean the raw CO2, then the Data-chapter plots and tables.

    uv run python -m drivers.data.main [--room 15]
"""
import argparse

from drivers.utils import run_driver


def main(room: int):
    run_driver("drivers.data.clean_room_data_anchor", f"Room {room:03d}")
    run_driver("drivers.data.create_data_plots", "--room", room)
    run_driver("drivers.data.create_summary_tables", "--gap-room", room)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", "-r", type=int, default=15, help="room number, e.g. 15 for room_015 (default 15)")
    main(parser.parse_args().room)
