#!/usr/bin/env python3
"""Fit exact train-split median/MAD statistics for inertial residual tokens.

The script intentionally opens only ``payload['train']``.  It reproduces the
clean predictor window layout (history=6, prediction=10, frameskip=2), computes the
frame-6 OLS residual from frames 1--5 for every train window and every verified
eligible slot, then writes coordinate-wise exact medians and MADs.  A temporary
feature-major memmap keeps peak RAM bounded while preserving exact quantiles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

from clevrer_inertial_residual import (
    HISTORY_FRAMES,
    NORMALIZATION_SCHEMA_VERSION,
    OLS_FRAME6_WEIGHTS,
    OLS_SOURCE_INDICES,
    RESIDUAL_FRAME_INDEX,
    canonical_sample_uid,
    eligible_residual_slots,
    sha256_file,
)


def _write_json_exclusive(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing stats file: {path}")
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _valid_starts(num_frames: int, history_frames: int, pred_frames: int, frameskip: int) -> range:
    clip_len = frameskip * (history_frames + pred_frames)
    return range(max(0, num_frames - clip_len + 1))


def _median_in_place(values: np.memmap, feature_index: int) -> float:
    column = values[feature_index]
    lower = (column.size - 1) // 2
    upper = column.size // 2
    column.partition((lower, upper))
    return float((np.float64(column[lower]) + np.float64(column[upper])) / 2.0)


def _fit_exact_stats(values: np.memmap, slot_dim: int) -> tuple[np.ndarray, np.ndarray]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot-pkl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scratch-dir", required=True)
    args = parser.parse_args()
    pred_frames, frameskip, epsilon = 10, 2, 1e-6

    slot_path = Path(args.slot_pkl).resolve()
    output_path = Path(args.output).resolve()
    scratch_dir = Path(args.scratch_dir).resolve()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    # Deliberately do not touch payload['val'] or payload['test'].
    with slot_path.open("rb") as handle:
        payload = pickle.load(handle)
    train_split = payload["train"]
    if not train_split:
        raise RuntimeError("empty train split")

    first_slots = np.asarray(next(iter(train_split.values())), dtype=np.float32)
    if first_slots.ndim != 3:
        raise RuntimeError(f"expected slots shaped (T,S,D), got {first_slots.shape}")
    num_slots, slot_dim = int(first_slots.shape[1]), int(first_slots.shape[2])
    eligible_slot_ids = eligible_residual_slots(num_slots)

    records: list[tuple[str, int]] = []
    uid_digest = hashlib.sha256()
    seen_uids: set[str] = set()
    for video_key, slot_values in train_split.items():
        slots = np.asarray(slot_values, dtype=np.float32)
        if slots.ndim != 3 or tuple(slots.shape[1:]) != (num_slots, slot_dim):
            raise RuntimeError(
                f"inconsistent train slots for {video_key!r}: {slots.shape}; "
                f"expected (*,{num_slots},{slot_dim})"
            )
        for start_frame in _valid_starts(
            int(slots.shape[0]), HISTORY_FRAMES, pred_frames, frameskip
        ):
            sample_uid = canonical_sample_uid(
                str(video_key),
                start_frame,
                history_frames=HISTORY_FRAMES,
                pred_frames=pred_frames,
                frameskip=frameskip,
            )
            if sample_uid in seen_uids:
                raise RuntimeError(f"sample UID collision: {sample_uid}")
            seen_uids.add(sample_uid)
            uid_digest.update(sample_uid.encode("utf-8"))
            uid_digest.update(b"\n")
            records.append((str(video_key), int(start_frame)))
    if not records:
        raise RuntimeError("train split yielded zero valid predictor windows")

    residual_rows = len(records) * len(eligible_slot_ids)
    bytes_required = residual_rows * slot_dim * np.dtype(np.float32).itemsize
    free_bytes = shutil.disk_usage(scratch_dir).free
    if free_bytes < bytes_required * 2:
        raise RuntimeError(
            f"scratch disk needs at least {bytes_required * 2} bytes, has {free_bytes}"
        )
    values_path = scratch_dir / "residuals.f32.memmap"
    if values_path.exists():
        raise FileExistsError(f"refusing to reuse scratch memmap: {values_path}")
    values = np.memmap(
        values_path,
        dtype=np.float32,
        mode="w+",
        shape=(slot_dim, residual_rows),
    )

    cursor = 0
    offset_template = np.arange(HISTORY_FRAMES, dtype=np.int64) * frameskip
    weights = np.asarray(OLS_FRAME6_WEIGHTS, dtype=np.float32)
    try:
        for video_key, slot_values in train_split.items():
            slots = np.asarray(slot_values, dtype=np.float32)
            starts = np.fromiter(
                _valid_starts(
                    int(slots.shape[0]), HISTORY_FRAMES, pred_frames, frameskip
                ),
                dtype=np.int64,
            )
            if starts.size == 0:
                continue
            index_grid = starts[:, None] + offset_template[None, :]
            observed = slots[index_grid]  # (windows, 6, S, D), only observed history.
            predicted_frame6 = np.tensordot(
                observed[:, :RESIDUAL_FRAME_INDEX], weights, axes=([1], [0])
            )
            residual = observed[:, RESIDUAL_FRAME_INDEX] - predicted_frame6
            selected = residual[:, eligible_slot_ids, :].reshape(-1, slot_dim)
            next_cursor = cursor + selected.shape[0]
            values[:, cursor:next_cursor] = selected.T
            cursor = next_cursor
        if cursor != residual_rows:
            raise RuntimeError(f"residual row mismatch: wrote {cursor}, expected {residual_rows}")
        values.flush()
        medians, mads = _fit_exact_stats(values, slot_dim)
        values.flush()
    finally:
        del values
        values_path.unlink()

    stats_payload = {
        "eligible_slot_ids": list(eligible_slot_ids),
        "epsilon": float(epsilon),
        "fit_method": "exact_feature_major_memmap_median_then_mad",
        "frameskip": int(frameskip),
        "history_frames": int(HISTORY_FRAMES),
        "mad": [float(value) for value in mads.tolist()],
        "median": [float(value) for value in medians.tolist()],
        "num_slots": num_slots,
        "num_windows": len(records),
        "ols_source_indices": list(OLS_SOURCE_INDICES),
        "residual_frame_index": RESIDUAL_FRAME_INDEX,
        "residual_rows": residual_rows,
        "sample_uid_sha256": uid_digest.hexdigest(),
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "slot_dim": slot_dim,
        "source_slot_pkl": str(slot_path),
        "source_slot_pkl_sha256": sha256_file(slot_path),
        "source_split": "train",
    }
    _write_json_exclusive(output_path, stats_payload)
    print(json.dumps(stats_payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
