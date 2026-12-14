from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import history as core
EVALUATION_ROOT = ROOT.parent / "pusht_evaluation"
sys.path.insert(0, str(EVALUATION_ROOT))
import evaluate as evaluation


class WarmHistoryCoreTests(unittest.TestCase):
    def test_history_steps(self):
        self.assertEqual(core.state_history_steps(30), (20, 25, 30))
        self.assertEqual(core.state_history_steps(8), (0, 3, 8))
        self.assertEqual(core.state_history_steps(0), (0, 0, 0))

    def test_action_padding_and_blocks(self):
        actions = np.arange(16, dtype=np.float32).reshape(8, 2)
        blocks = core.left_padded_past_actions(actions)
        self.assertEqual(blocks.shape, (2, 10))
        recovered = blocks.reshape(10, 2)
        np.testing.assert_array_equal(recovered[:2], 0.0)
        np.testing.assert_array_equal(recovered[2:], actions)

    def test_action_padding_handles_episode_start(self):
        blocks = core.left_padded_past_actions(np.empty((0, 2), dtype=np.float32))
        self.assertEqual(blocks.shape, (2, 10))
        np.testing.assert_array_equal(blocks, 0.0)

    def test_action_tail_is_causal(self):
        actions = np.arange(30, dtype=np.float32).reshape(15, 2)
        blocks = core.left_padded_past_actions(actions)
        np.testing.assert_array_equal(blocks.reshape(10, 2), actions[-10:])

    def test_online_history_spacing(self):
        samples = [np.full((2, 1), i, dtype=np.float32) for i in range(26)]
        selected = core.select_online_history(samples)
        np.testing.assert_array_equal(selected[:, :, 0], np.asarray([[15, 20, 25], [15, 20, 25]]))

    def test_candidate_action_alignment(self):
        past = np.arange(40, dtype=np.float32).reshape(2, 1, 2, 10)
        future = 100 + np.arange(100, dtype=np.float32).reshape(2, 1, 5, 10)
        augmented = core.augment_actions(past, future)
        self.assertEqual(augmented.shape, (2, 1, 7, 10))
        np.testing.assert_array_equal(augmented[:, :, :2], past)
        np.testing.assert_array_equal(augmented[:, :, 2:], future)

    def test_action_alignment_rejects_missing_candidate_axis(self):
        with self.assertRaises(ValueError):
            core.augment_actions(np.zeros((1, 2, 10)), np.zeros((1, 5, 10)))

    def test_evaluation_uses_the_released_trajectories(self):
        args = SimpleNamespace(
            cache_dir=Path("/cache"),
            checkpoint=Path("/checkpoint.ckpt"),
            checkpoint_sha256="checkpoint-sha",
            dataset_path=Path("/dataset"),
        )
        config = evaluation.evaluation_config(args)
        self.assertEqual(config["eval_seed"], 1)
        self.assertEqual(config["solver"]["seed"], 1)
        self.assertEqual(config["trials"], 50)


if __name__ == "__main__":
    unittest.main()
