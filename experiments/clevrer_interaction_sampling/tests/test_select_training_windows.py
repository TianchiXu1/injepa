import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from select_training_windows import (  # noqa: E402
    canonical_sample_uid,
    visibility_entry_frames,
)


def make_annotation(num_frames, collisions, entry_steps):
    """entry_steps: list of (frame, object_id) where the object turns visible."""

    object_ids = [0, 1, 2]
    visible_from = {}
    for frame, object_id in entry_steps:
        visible_from[object_id] = frame
    rows = []
    for frame in range(num_frames):
        objects = []
        for object_id in object_ids:
            start = visible_from.get(object_id, 0)
            objects.append(
                {
                    "object_id": object_id,
                    "inside_camera_view": frame >= start,
                }
            )
        rows.append({"frame_id": frame, "objects": objects})
    return {
        "motion_trajectory": rows,
        "collision": [
            {"frame_id": frame, "object_ids": [0, 1]} for frame in collisions
        ],
    }


class VisibilityEntryTest(unittest.TestCase):
    def test_entry_frames(self):
        annotation = make_annotation(128, [], [(30, 2)])
        entries = visibility_entry_frames(annotation)
        self.assertEqual(entries, [(30, 2)])

    def test_no_entry_when_always_visible(self):
        annotation = make_annotation(128, [], [])
        self.assertEqual(visibility_entry_frames(annotation), [])


class MinerRuleTest(unittest.TestCase):
    def run_miner(self, annotation, video_id=7, num_frames=128):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bucket = tmp / "annotations" / "annotation_00000-01000"
            bucket.mkdir(parents=True)
            (bucket / f"annotation_{video_id:05d}.json").write_text(
                json.dumps(annotation)
            )
            per_video = [
                {
                    "video_key": f"{video_id}_pixels.mp4",
                    "video_id": video_id,
                    "num_frames": num_frames,
                    "valid_windows": max(0, num_frames - 32 + 1),
                }
            ]
            (tmp / "per_video.json").write_text(json.dumps(per_video))
            out = tmp / "out"
            subprocess.run(
                [
                    sys.executable,
                    str(SRC / "select_training_windows.py"),
                    "--universe-per-video",
                    str(tmp / "per_video.json"),
                    "--annotation-root",
                    str(tmp / "annotations"),
                    "--output-dir",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            summary = json.loads((out / "summary.json").read_text())
            selected = [
                json.loads(line)
                for line in (out / "training_windows.jsonl").read_text().splitlines()
            ]
            return summary, selected

    def test_complete_window_bounds(self):
        annotation = make_annotation(128, [9, 10, 106, 107, 108], [])
        summary, selected = self.run_miner(annotation)
        anchors = sorted(record["anchor"] for record in selected)
        self.assertEqual(anchors, [10, 106])
        self.assertEqual(summary["complete_window_collision_anchors"], 3)
        self.assertEqual(summary["outside_loader_universe"], 1)

    def test_entry_interval_is_inclusive(self):
        # entry exactly at a+1 rejects; at a+20 rejects; at a and a+21 accept.
        for entry_frame, expect_selected in (
            (40, True),
            (41, False),
            (60, False),
            (61, True),
        ):
            annotation = make_annotation(128, [40], [(entry_frame, 2)])
            _, selected = self.run_miner(annotation)
            self.assertEqual(
                bool(selected),
                expect_selected,
                f"entry at {entry_frame} should give selected={expect_selected}",
            )

    def test_later_collision_allowed_and_duplicates_merged(self):
        annotation = make_annotation(128, [40, 40, 50], [])
        _, selected = self.run_miner(annotation)
        anchors = [record["anchor"] for record in selected]
        self.assertEqual(anchors, [40, 50])
        merged = [r for r in selected if r["anchor"] == 40][0]
        self.assertEqual(len(merged["collision_events_at_anchor"]), 2)

    def test_sample_uid_matches_loader_contract(self):
        uid = canonical_sample_uid("video_00007.mp4", 30)
        self.assertEqual(
            uid,
            '{"frameskip":2,"history_frames":6,"pred_frames":10,'
            '"start_frame":30,"video_key":"video_00007.mp4"}',
        )


if __name__ == "__main__":
    unittest.main()
