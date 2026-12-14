#!/usr/bin/env python3
"""Interaction-aware CLEVRER window selection from event metadata.

Selection rule:
1. Anchor every CLEVRER ``collision.frame_id`` that has a complete 5+1+10
   frameskip-2 window.
2. Reject the anchor if any object has ``inside_camera_view(o, t-1) = false``
   and ``inside_camera_view(o, t) = true`` for any raw frame ``t`` in
   ``[a+1, a+20]``.
3. A later collision inside the future is allowed.
4. One video may contribute multiple distinct collision windows.

Windows are additionally intersected with the exact CLEVRER loader universe
(start_frame 0..T-32, i.e. anchor <= T-22); complete-window anchors outside
that universe (anchor = T-21) are recorded separately, never trained on.
"""

import argparse
import json
from pathlib import Path

HISTORY_FRAMES = 6
PRED_FRAMES = 10
FRAMESKIP = 2
CLIP_LEN = FRAMESKIP * (HISTORY_FRAMES + PRED_FRAMES)
FUTURE_RAW_SPAN = PRED_FRAMES * FRAMESKIP  # 20


def canonical_sample_uid(video_key, start_frame):
    payload = {
        "frameskip": FRAMESKIP,
        "history_frames": HISTORY_FRAMES,
        "pred_frames": PRED_FRAMES,
        "start_frame": int(start_frame),
        "video_key": str(video_key),
    }
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def annotation_path(root, video_id):
    bucket_start = (int(video_id) // 1000) * 1000
    return (
        Path(root)
        / f"annotation_{bucket_start:05d}-{bucket_start + 1000:05d}"
        / f"annotation_{int(video_id):05d}.json"
    )


def visibility_entry_frames(annotation):
    """Return (frame, object_id) for every false->true inside_camera_view step."""

    trajectories = annotation.get("motion_trajectory", [])
    if not trajectories:
        return []
    previous = {
        int(item["object_id"]): bool(item.get("inside_camera_view", False))
        for item in trajectories[0].get("objects", [])
    }
    entries = []
    for row in trajectories[1:]:
        current = {
            int(item["object_id"]): bool(item.get("inside_camera_view", False))
            for item in row.get("objects", [])
        }
        frame = int(row["frame_id"])
        for object_id, visible in current.items():
            if visible and not previous.get(object_id, False):
                entries.append((frame, object_id))
        previous = current
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe-per-video", required=True)
    parser.add_argument("--annotation-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    per_video = json.loads(Path(args.universe_per_video).read_text())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    rejected_entries = 0
    outside_universe = 0
    complete_windows = 0
    videos_with_windows = 0
    for video in per_video:
        video_key = video["video_key"]
        video_id = int(video["video_id"])
        num_frames = int(video["num_frames"])
        max_universe_start = num_frames - CLIP_LEN  # inclusive
        annotation = json.loads(annotation_path(args.annotation_root, video_id).read_text())
        entries = visibility_entry_frames(annotation)

        seen_anchor_events = {}
        for collision in annotation.get("collision", []):
            anchor = int(collision["frame_id"])
            event = {
                "frame": anchor,
                "object_ids": [int(v) for v in collision.get("object_ids", [])],
            }
            if anchor - (HISTORY_FRAMES - 1) * FRAMESKIP < 0:
                continue
            if anchor + FUTURE_RAW_SPAN >= num_frames:
                continue
            seen_anchor_events.setdefault(anchor, []).append(event)

        n_selected = 0
        for anchor in sorted(seen_anchor_events):
            events = seen_anchor_events[anchor]
            future_entries = [
                {"frame": int(f), "object_id": int(o)}
                for f, o in entries
                if anchor + 1 <= int(f) <= anchor + FUTURE_RAW_SPAN
            ]
            start_frame = anchor - (HISTORY_FRAMES - 1) * FRAMESKIP
            record = {
                "split": "train",
                "video_key": video_key,
                "video_id": video_id,
                "anchor": anchor,
                "start_frame": start_frame,
                "observed_frames": [start_frame + i * FRAMESKIP for i in range(HISTORY_FRAMES)],
                "target_frames": [anchor + (i + 1) * FRAMESKIP for i in range(PRED_FRAMES)],
                "future_raw_interval": [anchor + 1, anchor + FUTURE_RAW_SPAN],
                "collision_events_at_anchor": events,
                "collision_source": "CLEVRER collision.frame_id",
                "entry_rule": "inside_camera_view false->true at any raw t in [a+1,a+20]",
                "future_entries": future_entries,
                "entry_rejected": bool(future_entries),
                "in_loader_universe": start_frame <= max_universe_start,
                "sample_uid": canonical_sample_uid(video_key, start_frame),
            }
            complete_windows += 1
            if record["entry_rejected"]:
                rejected_entries += 1
            elif not record["in_loader_universe"]:
                outside_universe += 1
            else:
                selected.append(record)
                n_selected += 1
        videos_with_windows += n_selected > 0

    uids = [record["sample_uid"] for record in selected]
    if len(uids) != len(set(uids)):
        raise RuntimeError("duplicate sample UIDs in the interaction-aware training manifest")

    path = output_dir / "training_windows.jsonl"
    with path.open("w") as stream:
        for record in selected:
            stream.write(json.dumps(record) + "\n")
    summary = {
        "input_videos": len(per_video),
        "complete_window_collision_anchors": complete_windows,
        "entry_rejected": rejected_entries,
        "outside_loader_universe": outside_universe,
        "selected_windows": len(selected),
        "videos_with_selected_windows": videos_with_windows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
