#!/usr/bin/env python3
"""Build the slot-pickle format consumed by MOVi-C training.

Reads the frozen VideoSAUR slot WebDataset shards and writes
``{"train": {video_id: float32 (24, 11, 128)}, "val": {...}}`` so the exact
CLEVRER ``ClevrerWindowDataset`` / stats-fitter code paths can run unchanged.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np

from clevrer_inertial_residual import sha256_file


def load_split(shard_glob: str) -> dict[str, np.ndarray]:
    records: dict[str, np.ndarray] = {}
    paths = sorted(glob.glob(shard_glob))
    if not paths:
        raise FileNotFoundError(shard_glob)
    for path in paths:
        with tarfile.open(path, "r") as handle:
            for member in handle:
                if not member.isfile() or not member.name.endswith("slots.npy"):
                    continue
                key = member.name.split(".")[0]
                if key in records:
                    raise RuntimeError(f"duplicate video id {key}")
                payload = handle.extractfile(member).read()
                slots = np.load(io.BytesIO(payload)).astype(np.float32)
                if slots.shape != (24, 11, 128) or not np.isfinite(slots).all():
                    raise ValueError(f"invalid slots for {key}: {slots.shape}")
                records[key] = slots
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-glob", required=True)
    parser.add_argument("--val-glob", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-train", type=int, default=9737)
    parser.add_argument("--expected-val", type=int, default=250)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    train = load_split(args.train_glob)
    val = load_split(args.val_glob)
    if len(train) != args.expected_train:
        raise RuntimeError(f"expected {args.expected_train} train videos, got {len(train)}")
    if len(val) != args.expected_val:
        raise RuntimeError(f"expected {args.expected_val} val videos, got {len(val)}")
    if set(train) & set(val):
        raise RuntimeError("train/val video id overlap")
    payload = {"train": train, "val": val}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.rename(args.output)
    summary = {
        "output": str(args.output.resolve()),
        "sha256": sha256_file(args.output),
        "train_videos": len(train),
        "val_videos": len(val),
        "per_video_shape": [24, 11, 128],
        "dtype": "float32",
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
