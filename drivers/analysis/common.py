"""Shared helpers of the analysis tables: loading the per-K metrics CSVs and naming tables after a results folder."""
import os
import re

import pandas as pd

SPLIT_FILES = {"val": "val_metrics.csv", "test": "test_metrics.csv"}
SPLIT_NAMES = {"val": "validation", "test": "test"}


def states_dirs(results_dir: str) -> dict[int, str]:
    """`{K: path}` of every `states_{K}` folder, sorted by K."""
    found = {int(m.group(1)): os.path.join(results_dir, d)
             for d in os.listdir(results_dir) if (m := re.fullmatch(r"states_(\d+)", d))}
    return dict(sorted(found.items()))


def load_metrics(results_dir: str, split: str) -> pd.DataFrame:
    """All metrics rows of the split, with a `K` column."""
    frames = []
    for k, path in states_dirs(results_dir).items():
        csv = os.path.join(path, SPLIT_FILES[split])
        if os.path.exists(csv):
            frames.append(pd.read_csv(csv).assign(K=k))
    if not frames:
        raise SystemExit(f"No {split} metrics found under {results_dir}")
    return pd.concat(frames, ignore_index=True)


def folder_parts(results_dir: str) -> list[str]:
    """`results/room_015/calibrated_anchor` -> `["room_015", "calibrated_anchor"]`, used in table names."""
    parts = os.path.normpath(results_dir).split(os.sep)
    return parts[parts.index("results") + 1:] if "results" in parts else parts[-3:]
