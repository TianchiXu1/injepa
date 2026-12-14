#!/usr/bin/env python3
"""Deterministically extract MOVi-C slot trajectories from a VideoSAUR checkpoint."""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import webdataset as wds

from videosaur_precomputed import combine_cached_fields, install_videosaur_patch


SLOT_INITIALIZATION_SEED = 42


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


def stable_seed(sample_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(sample_id.encode()).digest()
    return (base_seed + int.from_bytes(digest[:4], "big")) % (2**31)


def load_model(config_path: Path, checkpoint: Path, device: torch.device):
    install_videosaur_patch()
    from src.third_party.videosaur.videosaur import configuration, models

    config = configuration.load_config(config_path)
    model = models.build(config.model, config.optimizer)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = payload.get("state_dict", payload)
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Strict VideoSAUR checkpoint load failed: {result}")
    return model.eval().to(device), config


@torch.inference_mode()
def extract_slots(model, cached: np.ndarray, sample_seed: int, device: torch.device) -> np.ndarray:
    if cached.shape != (24, 256, 768):
        raise ValueError(f"Unexpected cached feature input: {cached.shape}")
    torch.manual_seed(sample_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(sample_seed)
    features = torch.from_numpy(cached).unsqueeze(0).to(device=device, dtype=torch.float32)
    encoder_output = model.encoder(features)
    initial = model.initializer(batch_size=1)
    processor_output = model.processor(initial, encoder_output["features"])
    slots = processor_output["state"]
    if slots.shape != (1, 24, 11, 128) or not torch.isfinite(slots).all():
        raise ValueError(f"Invalid slot trajectory: {slots.shape}")
    return slots[0].cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    input_paths = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not input_paths:
        raise FileNotFoundError(args.input_glob)
    checkpoint_sha = sha256_file(args.checkpoint)
    device = torch.device(args.device)
    model, _ = load_model(args.config, args.checkpoint, device)
    state_path = args.manifest.with_suffix(".state.json")
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "config": str(args.config),
            "base_seed": SLOT_INITIALIZATION_SEED,
            "dtype": "float32",
            "shape_per_video": [24, 11, 128],
            "completed_inputs": [],
            "shards": [],
            "complete": False,
        }
    if state["checkpoint_sha256"] != checkpoint_sha:
        raise RuntimeError("Slot extraction state checkpoint hash mismatch")
    if state["base_seed"] != SLOT_INITIALIZATION_SEED:
        raise RuntimeError("slot extraction state uses a different initialization seed")
    completed = set(state["completed_inputs"])

    for input_path in input_paths:
        if str(input_path) in completed:
            continue
        samples = list(wds.WebDataset(str(input_path), shardshuffle=False).decode())
        output_path = args.output_dir / input_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tar.inprogress")
        temporary.unlink(missing_ok=True)
        ids = []
        temporal_variances = []
        slot_variances = []
        deterministic_max_abs_diff = None
        with wds.TarWriter(str(temporary)) as writer:
            for sample in samples:
                sample_id = str(sample["__key__"])
                combined = combine_cached_fields(dict(sample))["features"]
                sample_seed = stable_seed(sample_id, SLOT_INITIALIZATION_SEED)
                slots = extract_slots(model, combined, sample_seed, device)
                if deterministic_max_abs_diff is None:
                    repeated = extract_slots(model, combined, sample_seed, device)
                    deterministic_max_abs_diff = float(np.max(np.abs(slots - repeated)))
                    if deterministic_max_abs_diff != 0.0:
                        raise RuntimeError(
                            f"Slot extraction is not deterministic: {deterministic_max_abs_diff}"
                        )
                identity = sample.get("identity.json", {})
                if isinstance(identity, bytes):
                    identity = json.loads(identity)
                identity = {
                    **identity,
                    "slot_checkpoint_sha256": checkpoint_sha,
                    "slot_seed": sample_seed,
                }
                writer.write(
                    {
                        "__key__": sample_id,
                        "identity.json": json_bytes(identity),
                        "slots.npy": npy_bytes(slots),
                    }
                )
                ids.append(sample_id)
                temporal_variances.append(float(np.var(slots, axis=0).mean()))
                slot_variances.append(float(np.var(slots, axis=1).mean()))
        os.replace(temporary, output_path)
        receipt = {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
            "count": len(ids),
            "ids": ids,
            "first_id": ids[0],
            "last_id": ids[-1],
            "mean_temporal_variance": float(np.mean(temporal_variances)),
            "mean_across_slot_variance": float(np.mean(slot_variances)),
            "deterministic_max_abs_diff": deterministic_max_abs_diff,
        }
        if receipt["mean_temporal_variance"] <= 0 or receipt["mean_across_slot_variance"] <= 0:
            raise RuntimeError(f"Collapsed slots detected: {receipt}")
        state["shards"].append(receipt)
        state["completed_inputs"].append(str(input_path))
        atomic_json(state_path, state)
        print(json.dumps({"completed": len(state["shards"]), "output": str(output_path)}))

    ids = [sample_id for shard in state["shards"] for sample_id in shard["ids"]]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate slot-cache video IDs")
    state["sample_count"] = len(ids)
    if args.expected_count is not None and len(ids) != args.expected_count:
        raise RuntimeError(f"Slot-cache coverage mismatch: {len(ids)} != {args.expected_count}")
    state["first_id"] = ids[0]
    state["last_id"] = ids[-1]
    state["total_bytes"] = sum(shard["bytes"] for shard in state["shards"])
    state["mean_temporal_variance"] = float(
        np.mean([shard["mean_temporal_variance"] for shard in state["shards"]])
    )
    state["mean_across_slot_variance"] = float(
        np.mean([shard["mean_across_slot_variance"] for shard in state["shards"]])
    )
    state["complete"] = True
    atomic_json(state_path, state)
    atomic_json(args.manifest, state)
    print(args.manifest)


if __name__ == "__main__":
    main()
