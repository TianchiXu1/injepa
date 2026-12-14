#!/usr/bin/env python3
"""Index the CLEVRER training videos and their valid predictor windows."""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

HISTORY_FRAMES = 6
PRED_FRAMES = 10
FRAME_STRIDE = 2
CLIP_LENGTH = FRAME_STRIDE * (HISTORY_FRAMES + PRED_FRAMES)


def parse_video_id(video_key):
    match = re.search(r"(\d+)", str(video_key))
    if not match:
        raise ValueError(f"Cannot parse a video ID from {video_key!r}")
    return int(match[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-pkl", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    with args.slot_pkl.open("rb") as stream:
        train_slots = pickle.load(stream)["train"]
    videos = []
    seen = set()
    for video_key, values in train_slots.items():
        slots = np.asarray(values)
        if slots.ndim != 3:
            raise ValueError(f"slots for {video_key!r} must be (T,S,D), got {slots.shape}")
        num_frames, num_slots, slot_dim = map(int, slots.shape)
        video_id = parse_video_id(video_key)
        if video_id in seen:
            raise ValueError(f"Duplicate training video ID: {video_id}")
        seen.add(video_id)
        videos.append({
            "video_key": str(video_key),
            "video_id": video_id,
            "num_frames": num_frames,
            "num_slots": num_slots,
            "slot_dim": slot_dim,
            "valid_windows": max(0, num_frames - CLIP_LENGTH + 1),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "training_videos.json"
    output_path.write_text(json.dumps(videos, separators=(",", ":")) + "\n")
    print(f"Wrote {output_path} ({len(videos):,} videos)")


if __name__ == "__main__":
    main()
