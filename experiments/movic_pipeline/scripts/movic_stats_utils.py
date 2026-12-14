"""Numerical utilities for train-only residual normalization."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _write_json_exclusive(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing stats file: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _valid_starts(
    num_frames: int,
    history_frames: int,
    pred_frames: int,
    frameskip: int,
) -> range:
    clip_length = frameskip * (history_frames + pred_frames)
    return range(max(0, num_frames - clip_length + 1))


def _median_in_place(values: np.memmap, feature_index: int) -> float:
    column = values[feature_index]
    lower = (column.size - 1) // 2
    upper = column.size // 2
    column.partition((lower, upper))
    return float(
        (np.float64(column[lower]) + np.float64(column[upper])) / 2.0
    )


def _fit_exact_stats(
    values: np.memmap,
    slot_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    medians = np.empty(slot_dim, dtype=np.float32)
    mads = np.empty(slot_dim, dtype=np.float32)
    for feature_index in range(slot_dim):
        medians[feature_index] = _median_in_place(values, feature_index)
    for feature_index in range(slot_dim):
        column = values[feature_index]
        np.subtract(column, medians[feature_index], out=column)
        np.abs(column, out=column)
        mads[feature_index] = _median_in_place(values, feature_index)
    return medians, mads


__all__ = ["_fit_exact_stats", "_valid_starts", "_write_json_exclusive"]
