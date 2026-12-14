#!/usr/bin/env python3
"""Evaluate In-JEPA recursive slot rollout on the official validation holdout."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch

from experiments.movic_pipeline.scripts.movic_metrics import per_frame_hungarian_mse
from src.train.train_movic import load_clean_predictor


HISTORY_FRAMES = 7
TOTAL_FRAMES = 24
NUM_SLOTS = 11
SLOT_DIM = 128
EVALUATION_SEED = 42
BOOTSTRAP_SEED = 0x1352777
BOOTSTRAP_DRAWS = 5000
HOLDOUT = Path(__file__).resolve().parents[3] / "manifests/movic/rollout_holdout.json"


@torch.inference_mode()
def rollout(model: torch.nn.Module, history: torch.Tensor, steps: int) -> torch.Tensor:
    predictions = []
    for _ in range(steps):
        prediction = model.inference(history)[:, 0]
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("non-finite rollout prediction")
        predictions.append(prediction)
        history = torch.cat((history[:, 1:], prediction[:, None]), dim=1)
    return torch.stack(predictions, dim=1)


def summarize_rollout(video_ids: list[str], errors: np.ndarray) -> list[dict]:
    """Reproduce the paper's 95% video-bootstrap intervals."""
    errors = errors[np.argsort(video_ids)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_ids = rng.integers(0, len(video_ids), size=(BOOTSTRAP_DRAWS, len(video_ids)))
    draw_means = errors[sampled_ids].mean(axis=1)
    lower, upper = np.quantile(draw_means, (0.025, 0.975), axis=0)
    return [
        {"step": step, "mean": float(mean), "ci95": [float(low), float(high)]}
        for step, (mean, low, high) in enumerate(zip(errors.mean(axis=0), lower, upper), start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-pkl", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")

    video_ids = json.loads(HOLDOUT.read_text(encoding="utf-8"))["video_ids"]
    if len(video_ids) != 125 or len(set(video_ids)) != 125:
        raise ValueError("the holdout must contain 125 unique video IDs")
    with args.slot_pkl.open("rb") as handle:
        validation = pickle.load(handle)["val"]
    slots = np.stack([np.asarray(validation[video_id], dtype=np.float32) for video_id in video_ids])
    if slots.shape != (len(video_ids), TOTAL_FRAMES, NUM_SLOTS, SLOT_DIM):
        raise ValueError(f"invalid validation slot tensor shape: {slots.shape}")
    if not np.isfinite(slots).all():
        raise ValueError("validation slots must be finite")

    random.seed(EVALUATION_SEED)
    np.random.seed(EVALUATION_SEED)
    torch.manual_seed(EVALUATION_SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    model = load_clean_predictor(args.checkpoint, device)
    if (model.history_frames, model.pred_frames, model.num_slots, model.slot_dim, model.num_masked_slots) != (
        HISTORY_FRAMES, 1, NUM_SLOTS, SLOT_DIM, 0,
    ):
        raise ValueError("expected the H=7 history-only In-JEPA predictor checkpoint")

    history = torch.from_numpy(slots[:, :HISTORY_FRAMES]).to(device)
    prediction = rollout(model, history, TOTAL_FRAMES - HISTORY_FRAMES).cpu().numpy()
    errors = per_frame_hungarian_mse(prediction, slots[:, HISTORY_FRAMES:])

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "rollout.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("video_id", "step", "target_frame", "per_frame_hungarian_mse"))
        for video_id, errors_by_step in zip(video_ids, errors):
            for step, error in enumerate(errors_by_step, start=1):
                writer.writerow((video_id, step, HISTORY_FRAMES + step - 1, error))
    summary = {
        "model": "In-JEPA",
        "videos": len(video_ids),
        "observed_frames": HISTORY_FRAMES,
        "metric": "per_frame_hungarian_mse",
        "bootstrap_seed": hex(BOOTSTRAP_SEED),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "rollout": summarize_rollout(video_ids, errors),
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(f"Evaluated {len(video_ids)} videos across {errors.shape[1]} rollout steps in {args.output_dir}")


if __name__ == "__main__":
    main()
