#!/usr/bin/env python3
"""Stream official MOVi-C TFDS records into restartable WebDataset shards.

Training records contain RGB and sample IDs. Validation also retains
segmentations for the frozen encoder's validation pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import webdataset as wds


DATASET = "movi_c/128x128:1.0.0"
# Counts from the official v1.0.0 dataset_info.json.  The train shard count is
# still ceil(9737 / 32) == 305, despite some upstream configs assuming 9750.
EXPECTED_COUNTS = {"train": 9737, "validation": 250}
MODEL_ALLOWED_BY_SPLIT = {
    "train": {"__key__", "identity.json", "video.npy"},
    "validation": {
        "__key__",
        "identity.json",
        "segmentations.npy",
        "video.npy",
    },
}


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def npy_bytes(value: Any) -> bytes:
    array = np.asarray(value)
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_sample(record: Mapping[str, Any], split: str, index: int) -> dict[str, bytes | str]:
    sample_id = f"{split}-{index:06d}"
    video = np.asarray(record["video"])
    if video.shape != (24, 128, 128, 3) or video.dtype != np.uint8:
        raise ValueError(f"Unexpected MOVi-C RGB tensor: {video.shape} {video.dtype}")

    identity = {
        "dataset": DATASET,
        "index": index,
        "sample_id": sample_id,
        "split": split,
    }
    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping) and "video_name" in metadata:
        source_video_name = np.asarray(metadata["video_name"]).item()
        if isinstance(source_video_name, bytes):
            source_video_name = source_video_name.decode("utf-8")
        identity["source_video_name"] = str(source_video_name)
    model: dict[str, bytes | str] = {
        "__key__": sample_id,
        "identity.json": json_bytes(identity),
        "video.npy": npy_bytes(video),
    }
    if split == "validation":
        segmentation = np.asarray(record["segmentations"])
        if segmentation.shape != (24, 128, 128, 1):
            raise ValueError(f"Unexpected MOVi-C segmentation tensor: {segmentation.shape}")
        model["segmentations.npy"] = npy_bytes(segmentation)

    if set(model) != MODEL_ALLOWED_BY_SPLIT[split]:
        raise AssertionError(f"Model-input policy violation: {sorted(model)}")

    return model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def source_records(
    split: str, start: int, source_data_dir: str
) -> Iterator[Mapping[str, Any]]:
    dataset = tfds.load(
        DATASET,
        split=split,
        data_dir=source_data_dir,
        download=False,
        shuffle_files=False,
        read_config=tfds.ReadConfig(
            shuffle_seed=0,
            interleave_cycle_length=1,
            interleave_block_length=1,
        ),
    )
    return iter(tfds.as_numpy(dataset.skip(start)))


def _new_state(split: str, maxcount: int, source_data_dir: str) -> dict[str, Any]:
    return {
        "dataset": DATASET,
        "source_data_dir": source_data_dir,
        "split": split,
        "expected_count": EXPECTED_COUNTS[split],
        "maxcount": maxcount,
        "completed_count": 0,
        "shards": [],
        "complete": False,
    }


def _validate_resume(
    state: Mapping[str, Any], split: str, maxcount: int, source_data_dir: str
) -> None:
    if state["dataset"] != DATASET or state["split"] != split:
        raise ValueError("Conversion state belongs to another dataset or split")
    if int(state["maxcount"]) != maxcount:
        raise ValueError("Cannot resume with a different maxcount")
    if state.get("source_data_dir") != source_data_dir:
        raise ValueError("Cannot resume from a different source-data directory")
    if int(state["completed_count"]) % maxcount and not state.get("complete"):
        raise ValueError("Partial completed shard in state")


def _write_shard(
    records: Iterable[Mapping[str, Any]],
    split: str,
    start: int,
    count: int,
    shard_index: int,
    model_dir: Path,
) -> tuple[dict[str, Any], int]:
    model_final = model_dir / f"{split}-{shard_index:05d}.tar"
    model_temporary = model_final.with_suffix(".tar.inprogress")
    model_temporary.unlink(missing_ok=True)

    written = 0
    try:
        with wds.TarWriter(str(model_temporary)) as writer:
            for offset, record in enumerate(itertools.islice(records, count)):
                writer.write(make_sample(record, split, start + offset))
                written += 1
        if written != count:
            raise RuntimeError(f"Source ended early: wanted {count}, wrote {written}")
        os.replace(model_temporary, model_final)
    except BaseException:
        model_temporary.unlink(missing_ok=True)
        raise

    receipt = {
        "shard_index": shard_index,
        "count": written,
        "first_id": f"{split}-{start:06d}",
        "last_id": f"{split}-{start + written - 1:06d}",
        "model_input": {
            "path": str(model_final),
            "bytes": model_final.stat().st_size,
            "sha256": sha256_file(model_final),
        },
    }
    return receipt, written


def convert(split: str, output_root: Path, maxcount: int, source_data_dir: str) -> Path:
    model_dir = output_root / "train_data/wds/model_input" / split
    manifest_dir = output_root / "manifests"
    state_path = manifest_dir / f"conversion_state_{split}.json"
    final_path = manifest_dir / f"wds_{split}_manifest.json"
    model_dir.mkdir(parents=True, exist_ok=True)

    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = _new_state(split, maxcount, source_data_dir)
    _validate_resume(state, split, maxcount, source_data_dir)
    if state.get("complete"):
        return final_path

    expected = EXPECTED_COUNTS[split]
    start = int(state["completed_count"])
    records = source_records(split, start, source_data_dir)
    while start < expected:
        count = min(maxcount, expected - start)
        shard_index = start // maxcount
        receipt, written = _write_shard(
            records, split, start, count, shard_index, model_dir
        )
        state["shards"].append(receipt)
        start += written
        state["completed_count"] = start
        atomic_json(state_path, state)
        print(json.dumps({"split": split, "completed": start, "shard": shard_index}))

    state["complete"] = True
    state["first_id"] = f"{split}-000000"
    state["last_id"] = f"{split}-{expected - 1:06d}"
    state["model_input_total_bytes"] = sum(
        item["model_input"]["bytes"] for item in state["shards"]
    )
    atomic_json(state_path, state)
    atomic_json(final_path, state)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(EXPECTED_COUNTS), required=True)
    parser.add_argument("--maxcount", type=int, default=32)
    parser.add_argument("--source-data-dir", required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if args.maxcount <= 0:
        raise ValueError("maxcount must be positive")
    print(convert(args.split, args.output_root, args.maxcount, args.source_data_dir))


if __name__ == "__main__":
    main()
