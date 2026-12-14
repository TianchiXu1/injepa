#!/usr/bin/env python3
"""Extract frozen DINOv2-S/14 patch features into restartable WDS shards."""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import webdataset as wds
from transformers import AutoImageProcessor, AutoModel


MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
MODEL_CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
PROCESSOR_CONFIG_SHA256 = "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"
MODEL_WEIGHTS_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def npy_bytes(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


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


class FrozenDinov2:
    def __init__(self, model_dir: Path, device: str):
        self.processor = AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.float32
        ).eval().to(device)
        self.device = torch.device(device)
        self.layer12 = self.model.encoder.layer[11]

    @torch.inference_mode()
    def extract(self, frames: np.ndarray, frame_batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        if frames.ndim != 4 or frames.shape[1:] != (128, 128, 3):
            raise ValueError(f"Unexpected frame batch: {frames.shape}")
        blocks = []
        keys = []
        for start in range(0, len(frames), frame_batch_size):
            frame_batch = [frame for frame in frames[start : start + frame_batch_size]]
            pixels = self.processor(images=frame_batch, return_tensors="pt")[
                "pixel_values"
            ].to(self.device)
            output = self.model(
                pixels, output_hidden_states=True, return_dict=True
            )
            block = output.last_hidden_state[:, 1:, :]
            pre12 = output.hidden_states[-2]
            key = self.layer12.attention.attention.key(
                self.layer12.norm1(pre12)
            )[:, 1:, :]
            if block.shape[1:] != (256, 384) or key.shape[1:] != (256, 384):
                raise ValueError(f"Unexpected DINO tensors: {block.shape}, {key.shape}")
            if not torch.isfinite(block).all() or not torch.isfinite(key).all():
                raise FloatingPointError("Non-finite DINOv2 output")
            blocks.append(block.cpu().numpy())
            keys.append(key.cpu().numpy())
        return np.concatenate(blocks), np.concatenate(keys)


def read_input_shard(path: Path) -> list[dict[str, Any]]:
    return list(wds.WebDataset(str(path), shardshuffle=False).decode())


def extract_one_shard(
    extractor: FrozenDinov2,
    input_path: Path,
    output_path: Path,
    frame_batch_size: int,
    preprocessing_identity: dict[str, Any],
) -> dict[str, Any]:
    samples = read_input_shard(input_path)
    if not samples:
        raise RuntimeError(f"Empty input shard: {input_path}")
    videos = [np.asarray(sample["video.npy"]) for sample in samples]
    for video in videos:
        if video.shape != (24, 128, 128, 3) or video.dtype != np.uint8:
            raise ValueError(f"Invalid RGB tensor in {input_path}: {video.shape} {video.dtype}")
    frames = np.concatenate(videos, axis=0)
    blocks, keys = extractor.extract(frames, frame_batch_size)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tar.inprogress")
    temporary.unlink(missing_ok=True)
    offset = 0
    ids: list[str] = []
    try:
        with wds.TarWriter(str(temporary)) as writer:
            for sample, video in zip(samples, videos):
                sample_id = str(sample["__key__"])
                ids.append(sample_id)
                identity = sample.get("identity.json", {})
                if isinstance(identity, bytes):
                    identity = json.loads(identity)
                feature_identity = {
                    **identity,
                    "source_shard": str(input_path),
                    "model_revision": MODEL_REVISION,
                    "preprocessing": preprocessing_identity,
                    "frame_ids": [f"{sample_id}/frame-{index:02d}" for index in range(24)],
                }
                output: dict[str, Any] = {
                    "__key__": sample_id,
                    "identity.json": json_bytes(feature_identity),
                    "vit_block12.npy": npy_bytes(
                        blocks[offset : offset + 24].astype(np.float16)
                    ),
                    "vit_block_keys12.npy": npy_bytes(
                        keys[offset : offset + 24].astype(np.float16)
                    ),
                }
                # Validation-only RGB and masks are retained for metric and qualitative paths.
                if "segmentations.npy" in sample:
                    output["segmentations.npy"] = npy_bytes(
                        np.asarray(sample["segmentations.npy"])
                    )
                    output["video.npy"] = npy_bytes(video)
                writer.write(output)
                offset += 24
        os.replace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
        "count": len(ids),
        "first_id": ids[0],
        "last_id": ids[-1],
        "ids": ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frame-batch-size", type=int, default=32)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    input_paths = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not input_paths:
        raise FileNotFoundError(args.input_glob)
    preprocessing_identity = {
        "processor": "HuggingFace BitImageProcessor",
        "resize_shortest_edge": 256,
        "center_crop": [224, 224],
        "resample": "bicubic",
        "rescale": 1.0 / 255.0,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "processor_config_sha256": PROCESSOR_CONFIG_SHA256,
    }
    state_path = args.manifest.with_suffix(".state.json")
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {
            "model": "facebook/dinov2-small",
            "model_revision": MODEL_REVISION,
            "model_config_sha256": MODEL_CONFIG_SHA256,
            "model_weights_sha256": MODEL_WEIGHTS_SHA256,
            "preprocessing": preprocessing_identity,
            "dtype": "float16",
            "shape_per_video": [24, 256, 384],
            "completed_inputs": [],
            "shards": [],
            "complete": False,
        }
    completed = set(state["completed_inputs"])
    requested = {str(path) for path in input_paths}
    if not completed.issubset(requested):
        missing_completed = sorted(completed - requested)
        raise RuntimeError(
            "The requested input set dropped completed shards: "
            f"{missing_completed[:3]}"
        )
    if state.get("complete"):
        if completed == requested and (
            args.expected_count is None
            or int(state.get("sample_count", -1)) == args.expected_count
        ):
            print(args.manifest)
            return
        # A completed shard prefix may be extended to the full deterministic
        # input glob. Preserve completed receipts and resume only missing shards.
        state["complete"] = False
        atomic_json(state_path, state)

    extractor = FrozenDinov2(args.model_dir, args.device)
    for input_path in input_paths:
        if str(input_path) in completed:
            continue
        output_path = args.output_dir / input_path.name
        receipt = extract_one_shard(
            extractor,
            input_path,
            output_path,
            args.frame_batch_size,
            preprocessing_identity,
        )
        state["shards"].append(receipt)
        state["completed_inputs"].append(str(input_path))
        atomic_json(state_path, state)
        print(json.dumps({"completed": len(state["shards"]), "output": str(output_path)}))

    ids = [sample_id for shard in state["shards"] for sample_id in shard["ids"]]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate feature-cache video IDs")
    state["sample_count"] = len(ids)
    if args.expected_count is not None and len(ids) != args.expected_count:
        raise RuntimeError(
            f"Feature-cache coverage mismatch: {len(ids)} != {args.expected_count}"
        )
    state["first_id"] = ids[0]
    state["last_id"] = ids[-1]
    state["total_bytes"] = sum(shard["bytes"] for shard in state["shards"])
    state["complete"] = True
    atomic_json(state_path, state)
    atomic_json(args.manifest, state)
    print(args.manifest)


if __name__ == "__main__":
    main()
