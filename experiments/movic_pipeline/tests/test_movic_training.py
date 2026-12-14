from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from clevrer_inertial_residual import NormalizationStats
from experiments.movic_pipeline.scripts.movic_metrics import per_frame_hungarian_mse
from src.train.clevrer_training import ClevrerWindowDataset
from src.train.train_movic import (
    EXPECTED_STEPS_PER_EPOCH,
    EXPECTED_TOTAL_STEPS,
    EXPECTED_TRAIN_WINDOWS,
    EXPECTED_VAL_WINDOWS,
    MOVIC_TRAINING_DEFAULTS,
    build_base_predictor,
    build_injepa_adapter,
    load_injepa_adapter,
    save_injepa_adapter,
    validate_window_and_step_counts,
)


class _Args:
    def __init__(self, **overrides):
        values = {
            "history_frames": 7,
            "pred_frames": 1,
            "frameskip": 1,
            "num_slots": 11,
            "slot_dim": 128,
            "num_masked_slots": 0,
            "depth": 6,
            "heads": 16,
            "dim_head": 64,
            "mlp_dim": 2048,
            "dropout": 0.1,
            "seed": 42,
            "max_k": 4,
        }
        values.update(overrides)
        self.__dict__.update(values)


def _stats() -> NormalizationStats:
    return NormalizationStats(
        schema_version="clevrer-ir-normalization-v1",
        source_split="train",
        source_slot_pkl_sha256="0" * 64,
        sample_uid_sha256="1" * 64,
        num_windows=165_529,
        history_frames=7,
        frameskip=1,
        num_slots=11,
        slot_dim=128,
        eligible_slot_ids=tuple(range(11)),
        epsilon=1e-6,
        median=torch.zeros(128),
        mad=torch.ones(128),
    )


class MovicTrainingContractTests(unittest.TestCase):
    def test_real_window_and_step_arithmetic_is_frozen(self) -> None:
        rng = np.random.default_rng(7)
        train = {
            f"video_{index:05d}": rng.normal(size=(24, 11, 128)).astype(np.float32)
            for index in range(2)
        }
        dataset = ClevrerWindowDataset(
            train,
            history_frames=7,
            pred_frames=1,
            frameskip=1,
        )
        self.assertEqual(len(dataset), 34)
        self.assertEqual(MOVIC_TRAINING_DEFAULTS["pred_frames"], 1)
        self.assertEqual(EXPECTED_TRAIN_WINDOWS, 165_529)
        self.assertEqual(EXPECTED_VAL_WINDOWS, 4_250)
        self.assertEqual(EXPECTED_STEPS_PER_EPOCH, 646)
        self.assertEqual(EXPECTED_TOTAL_STEPS, 20_520)
        validate_window_and_step_counts(165_529, 4_250, 646)
        with self.assertRaises(RuntimeError):
            validate_window_and_step_counts(165_528, 4_250, 646)

    def test_retained_base_predictor_capacity(self) -> None:
        predictor = build_base_predictor(_Args())
        self.assertEqual(len(predictor.state_dict()), 68)
        self.assertEqual(sum(parameter.numel() for parameter in predictor.parameters()), 3_591_040)

    def test_residual_mixer_checkpoint_round_trip(self) -> None:
        args = _Args()
        adapter = build_injepa_adapter(args, _stats())
        with torch.no_grad():
            for parameter in adapter.parameters():
                parameter.add_(0.125)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixer.pt"
            save_injepa_adapter(
                path,
                adapter=adapter,
                stats_sha256="a" * 64,
                predictor_sha256="b" * 64,
                train_manifest_sha256="c" * 64,
                global_step=20_520,
            )
            loaded, payload = load_injepa_adapter(
                path,
                args=args,
                stats=_stats(),
                expected_stats_sha256="a" * 64,
                expected_predictor_sha256="b" * 64,
                device=torch.device("cpu"),
            )
            self.assertEqual(payload["global_step"], 20_520)
            self.assertEqual(set(adapter.state_dict()), set(loaded.state_dict()))
            for key, value in adapter.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)


class RolloutMetricTests(unittest.TestCase):
    def test_framewise_slot_permutation_preserves_the_error(self) -> None:
        target = np.array([[[[0.0], [2.0], [5.0]], [[0.3], [2.4], [5.8]]]])
        prediction = np.array([[[[5.0], [0.0], [2.0]], [[2.4], [5.8], [0.3]]]])
        errors = per_frame_hungarian_mse(prediction, target)
        np.testing.assert_array_equal(errors, [[0.0, 0.0]])

    def test_error_averages_over_slots_and_dimensions(self) -> None:
        target = np.array([[[[0.0, 1.0], [4.0, 0.0]]]])
        prediction = np.array([[[[4.0, 2.0], [1.0, 1.0]]]])
        errors = per_frame_hungarian_mse(prediction, target)
        np.testing.assert_array_equal(errors, [[1.25]])


if __name__ == "__main__":
    unittest.main()
