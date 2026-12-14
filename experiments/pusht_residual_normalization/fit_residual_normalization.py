#!/usr/bin/env python3
"""Validate and package train-split Push-T visual residual statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_WINDOWS = 1_981_721
EXPECTED_RESIDUAL_VECTORS = 7_926_884
SLOT_DIM = 128


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--visual-stats", type=Path, required=True)
    parser.add_argument("--visual-stats-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _vector(payload: dict[str, Any], key: str) -> list[float]:
    values = np.asarray(payload.get(key), dtype=np.float32)
    if values.shape != (SLOT_DIM,) or not np.isfinite(values).all():
        raise RuntimeError(f"{key} must contain {SLOT_DIM} finite values")
    if key == "mad" and (values < 0).any():
        raise RuntimeError("mad must be non-negative")
    return values.tolist()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    visual_path = args.visual_stats.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    embedding = config["data"]["embedding"]
    embedding_path = Path(embedding["path"]).expanduser().resolve()
    if sha256_file(embedding_path) != embedding["sha256"]:
        raise RuntimeError("slot-data SHA-256 does not match the configuration")
    if sha256_file(visual_path) != args.visual_stats_sha256:
        raise RuntimeError("visual-statistics SHA-256 mismatch")

    source = json.loads(visual_path.read_text(encoding="utf-8"))
    if source.get("source_split") != "train":
        raise RuntimeError("visual statistics must be fitted on the train split")
    if source.get("num_windows") != EXPECTED_WINDOWS:
        raise RuntimeError(
            f"expected {EXPECTED_WINDOWS} train windows"
        )
    if source.get("num_residual_vectors") != EXPECTED_RESIDUAL_VECTORS:
        raise RuntimeError(
            f"expected {EXPECTED_RESIDUAL_VECTORS} visual residual vectors"
        )
    if source.get("source_slot_pkl_sha256") not in (
        None,
        embedding["sha256"],
    ):
        raise RuntimeError("visual statistics were fitted from different slots")

    ordered_ids_sha256 = source.get("ordered_train_window_ids_sha256")
    if not isinstance(ordered_ids_sha256, str) or len(ordered_ids_sha256) != 64:
        raise RuntimeError("ordered train-window identity hash is missing")

    payload = {
        "schema_version": "pusht-residual-normalization-v1",
        "source_split": "train",
        "source_sha256": {"embedding": embedding["sha256"]},
        "history_size": 3,
        "num_preds": 1,
        "frameskip": 5,
        "visual_slots": 4,
        "slot_dim": SLOT_DIM,
        "num_windows": EXPECTED_WINDOWS,
        "residual_history_indices": [0, 1, 2],
        "residual_formula": "z[2] - 2*z[1] + z[0]",
        "future_frame_access": False,
        "training_seed": 42,
        "ordered_train_window_ids_sha256": ordered_ids_sha256,
        "visual_stats_source": {
            "path": "/ABSOLUTE/PATH/TO/visual_residual_stats.json",
            "sha256": args.visual_stats_sha256,
            "num_residual_vectors": EXPECTED_RESIDUAL_VECTORS,
        },
        "epsilon": 1e-6,
        "contents": {
            "visual": {
                "median": _vector(source, "median"),
                "mad": _vector(source, "mad"),
                "count": EXPECTED_RESIDUAL_VECTORS,
            }
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "sha256": sha256_file(output_path),
                "num_windows": EXPECTED_WINDOWS,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
