#!/usr/bin/env python3
"""Extend CLEVRER observed slots with In-JEPA forecasts for question answering."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from src.slot_predictor import InJEPASlotPredictor


OBS_FRAMES = 128
TARGET_LEN = 160
FRAME_STRIDE = 2


def build_base_predictor(checkpoint_args: dict) -> InJEPASlotPredictor:
    if checkpoint_args.get("predictor_type", "clean") != "clean":
        raise ValueError("In-JEPA checkpoint must retain predictor_type='clean'")
    return InJEPASlotPredictor(
        num_slots=7,
        slot_dim=128,
        history_frames=int(checkpoint_args.get("context_frames", 6)),
        pred_frames=int(checkpoint_args.get("pred", 10)),
        num_masked_slots=0,
        seed=int(checkpoint_args.get("seed", 42)),
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        dropout=0.1,
    )


@torch.no_grad()
def rollout_video_slots(
    predictor: InJEPASlotPredictor,
    pre_slots: dict,
    *,
    device: torch.device,
    frameskip: int,
    batch_size: int,
) -> dict:
    predictor.eval()
    history_frames = int(predictor.history_frames)
    pred_frames = int(predictor.pred_frames)
    keys = list(pre_slots.keys())
    all_slots: dict = {}
    for offset_start in range(0, len(keys), batch_size):
        batch_keys = keys[offset_start : offset_start + batch_size]
        batch = torch.stack(
            [
                torch.from_numpy(pre_slots[key])
                if isinstance(pre_slots[key], np.ndarray)
                else pre_slots[key]
                for key in batch_keys
            ],
            dim=0,
        ).float().to(device)
        batch_size_actual, _, num_slots, slot_dim = batch.shape
        if (num_slots, slot_dim) != (7, 128):
            raise RuntimeError(f"expected (S,D)=(7,128), got {(num_slots, slot_dim)}")
        extended = torch.zeros(batch_size_actual, TARGET_LEN, num_slots, slot_dim, device=device)
        extended[:, :OBS_FRAMES] = batch
        frames_to_predict = TARGET_LEN - OBS_FRAMES
        steps_needed = (frames_to_predict + frameskip - 1) // frameskip
        offset_predictions = []
        for offset in range(frameskip):
            start = OBS_FRAMES - history_frames * frameskip + offset
            history = extended[:, list(range(start, OBS_FRAMES, frameskip))]
            predictions = []
            while len(predictions) < steps_needed:
                prediction = predictor.inference(history)
                predictions.append(prediction)
                if history.shape[1] > pred_frames:
                    history = torch.cat([history[:, pred_frames:], prediction], dim=1)
                else:
                    history = prediction[:, -history_frames:]
            offset_predictions.append(torch.cat(predictions, dim=1)[:, :steps_needed])
        for frame_offset in range(frames_to_predict):
            source_offset = frame_offset % frameskip
            source_index = frame_offset // frameskip
            extended[:, OBS_FRAMES + frame_offset] = offset_predictions[source_offset][:, source_index]
        for batch_index, key in enumerate(batch_keys):
            all_slots[key] = extended[batch_index].detach().cpu().numpy().astype(np.float32)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return all_slots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot-pkl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite rollout {output_path}")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_args = checkpoint.get("args", {})
    for field, expected in (
        ("context_frames", 6),
        ("pred", 10),
        ("frameskip", 2),
        ("num_slots", 7),
        ("slot_dim", 128),
        ("num_masked_slots", 0),
    ):
        if int(checkpoint_args.get(field, expected)) != expected:
            raise RuntimeError(f"checkpoint {field} is not frozen base predictor: {checkpoint_args.get(field)!r}")
    model = build_base_predictor(checkpoint_args)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    with Path(args.slot_pkl).open("rb") as handle:
        slot_data = pickle.load(handle)
    rollout_data = {
        split: rollout_video_slots(
            model,
            slot_data[split],
            device=device,
            frameskip=FRAME_STRIDE,
            batch_size=args.batch_size,
        )
        for split in ("train", "val", "test")
        if split in slot_data
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(rollout_data, handle)
    Path(str(output_path) + ".done").write_text(
        json.dumps(
            {
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "uses_residual_tokens": False,
                "num_masked_slots": 0,
                "observed_history": "observed_slots",
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "done": str(output_path),
                "uses_residual_tokens": False,
                "model": "base_predictor",
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
