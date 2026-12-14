#!/usr/bin/env python3
"""Fit train-only residual normalization for the MOVi-C predictor."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

from clevrer_inertial_residual import (
    NORMALIZATION_SCHEMA_VERSION,
    canonical_sample_uid,
    ols_extrapolation_weights,
    eligible_residual_slots,
    sha256_file,
)
from experiments.movic_pipeline.scripts.movic_stats_utils import (
    _fit_exact_stats,
    _valid_starts,
    _write_json_exclusive,
)


HISTORY_FRAMES = 7
EXPECTED_TRAIN_VIDEOS = 9_737
EXPECTED_WINDOWS = 165_529
EXPECTED_WINDOWS_PER_VIDEO = 17
EPSILON = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot-pkl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    args = parser.parse_args()

    slot_path = args.slot_pkl.resolve()
    output_path = args.output.resolve()
    scratch_dir = args.scratch_dir.resolve()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    with slot_path.open("rb") as handle:
        payload = pickle.load(handle)
    train = payload["train"]
    if len(train) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError(f"train video count {len(train)} != {EXPECTED_TRAIN_VIDEOS}")
    first = np.asarray(next(iter(train.values())), dtype=np.float32)
    if first.shape != (24, 11, 128):
        raise RuntimeError(f"unexpected first slot tensor shape {first.shape}")
    num_slots, slot_dim = int(first.shape[1]), int(first.shape[2])
    eligible = eligible_residual_slots(num_slots)

    uid_digest = hashlib.sha256()
    records: list[tuple[str, int]] = []
    seen: set[str] = set()
    for video_key, values in train.items():
        slots = np.asarray(values, dtype=np.float32)
        if slots.shape != (24, num_slots, slot_dim) or not np.isfinite(slots).all():
            raise RuntimeError(f"invalid slots for {video_key}: {slots.shape}")
        starts = list(_valid_starts(24, HISTORY_FRAMES, 1, 1))
        if len(starts) != EXPECTED_WINDOWS_PER_VIDEO:
            raise RuntimeError("per-video one-step window arithmetic drifted")
        for start in starts:
            uid = canonical_sample_uid(
                str(video_key),
                start,
                history_frames=HISTORY_FRAMES,
                pred_frames=1,
                frameskip=1,
            )
            if uid in seen:
                raise RuntimeError(f"duplicate sample UID {uid}")
            seen.add(uid)
            uid_digest.update(uid.encode("utf-8"))
            uid_digest.update(b"\n")
            records.append((str(video_key), start))
    if len(records) != EXPECTED_WINDOWS:
        raise RuntimeError(f"train window count {len(records)} != {EXPECTED_WINDOWS}")

    residual_rows = len(records) * len(eligible)
    bytes_required = residual_rows * slot_dim * np.dtype(np.float32).itemsize
    free_bytes = shutil.disk_usage(scratch_dir).free
    if free_bytes <= 2 * bytes_required:
        raise RuntimeError(
            f"free scratch {free_bytes} must be greater than 2x peak {bytes_required}"
        )
    with tempfile.TemporaryDirectory(prefix="movic-residuals-", dir=scratch_dir) as work_dir:
        values_path = Path(work_dir) / "residuals.f32.memmap"
        values = np.memmap(
            values_path,
            dtype=np.float32,
            mode="w+",
            shape=(slot_dim, residual_rows),
        )

        weights = np.asarray(ols_extrapolation_weights(HISTORY_FRAMES), dtype=np.float32)
        history_offsets = np.arange(HISTORY_FRAMES, dtype=np.int64)
        cursor = 0
        try:
            for slot_values in train.values():
                slots = np.asarray(slot_values, dtype=np.float32)
                starts = np.arange(EXPECTED_WINDOWS_PER_VIDEO, dtype=np.int64)
                observed = slots[starts[:, None] + history_offsets[None, :]]
                extrapolated = np.tensordot(
                    observed[:, :-1],
                    weights,
                    axes=([1], [0]),
                )
                residual = observed[:, -1] - extrapolated
                selected = residual[:, eligible].reshape(-1, slot_dim)
                next_cursor = cursor + len(selected)
                values[:, cursor:next_cursor] = selected.T
                cursor = next_cursor
            if cursor != residual_rows:
                raise RuntimeError(f"wrote {cursor} residual rows, expected {residual_rows}")
            values.flush()
            median, mad = _fit_exact_stats(values, slot_dim)
            values.flush()
        finally:
            del values

    result = {
        "eligible_slot_ids": list(eligible),
        "epsilon": EPSILON,
        "fit_method": "exact_feature_major_memmap_median_then_mad",
        "frameskip": 1,
        "history_frames": HISTORY_FRAMES,
        "mad": [float(value) for value in mad],
        "median": [float(value) for value in median],
        "num_slots": num_slots,
        "num_windows": len(records),
        "ols_source_indices": list(range(HISTORY_FRAMES - 1)),
        "ols_weights": [float(value) for value in weights.tolist()],
        "pred_frames": 1,
        "residual_frame_index": HISTORY_FRAMES - 1,
        "residual_rows": residual_rows,
        "sample_uid_sha256": uid_digest.hexdigest(),
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "slot_dim": slot_dim,
        "source_slot_pkl": str(slot_path),
        "source_slot_pkl_sha256": sha256_file(slot_path),
        "source_split": "train",
    }
    _write_json_exclusive(output_path, result)
    print(
        json.dumps(
            {
                **result,
                "scratch_bytes": bytes_required,
                "stats_sha256": sha256_file(output_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
