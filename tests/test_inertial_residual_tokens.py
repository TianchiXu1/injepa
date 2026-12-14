"""Verify In-JEPA residual-token training and predictor checkpoints."""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import numpy as np

from clevrer_inertial_residual import (
    HISTORY_FRAMES,
    NormalizationStats,
    ResidualTokenSelector,
    eligible_residual_slots,
    sample_uid_manifest_sha256,
    canonical_sample_uid,
    sha256_file,
)
from inertial_residual_tokens import (
    MIXER_LEARNED_QKV,
    PLACEMENT_TOKEN_CONCAT,
    InertialResidualTrainingAdapter,
    forward_predictor_with_aux_tokens,
)
from src.slot_predictor import InJEPASlotPredictor
from src.train.train_clevrer import (
    _build_parser,
    _load_residual_tokens_resume_checkpoint,
    _save_predictor_checkpoint,
    _save_residual_tokens_resume_checkpoint,
    train,
)


def make_stats(slot_dim: int = 128) -> NormalizationStats:
    return NormalizationStats(
        median=torch.zeros(slot_dim),
        mad=torch.ones(slot_dim),
        source_split="train",
        source_slot_pkl_sha256="a" * 64,
        sample_uid_sha256="b" * 64,
        num_windows=8,
        num_slots=7,
        slot_dim=slot_dim,
        history_frames=HISTORY_FRAMES,
        frameskip=2,
        eligible_slot_ids=eligible_residual_slots(7),
    )


def make_model(*, formal: bool = False) -> InJEPASlotPredictor:
    torch.manual_seed(42)
    return InJEPASlotPredictor(
        num_slots=7,
        slot_dim=128,
        history_frames=6,
        pred_frames=10 if formal else 2,
        num_masked_slots=0,
        seed=42,
        depth=6 if formal else 1,
        heads=16 if formal else 8,
        dim_head=64,
        mlp_dim=2048 if formal else 256,
        dropout=0.0,
    )


def make_residual_tokens() -> InertialResidualTrainingAdapter:
    stats = make_stats()
    selector = ResidualTokenSelector(
        seed=42,
        eligible_slot_ids=stats.eligible_slot_ids,
        max_k=4,
    )
    return InertialResidualTrainingAdapter(
        stats=stats,
        selector=selector,
        slot_dim=128,
    )


def uid_for_count(selector: ResidualTokenSelector, count: int, prefix: str) -> str:
    for index in range(10000):
        uid = f"{prefix}-{index}"
        actual = int(selector.select([uid], epoch=0, num_slots=7).counts.item())
        if actual == count:
            return uid
    raise AssertionError(f"could not find deterministic uid with K={count}")


class ResidualTokenTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.history = torch.randn(3, 6, 7, 128)

    def test_shared_transformer_matches_native_attention(self) -> None:
        transformer = make_model().transformer
        inputs = self.history.flatten(1, 2)
        expected = inputs
        for attention, feed_forward in transformer.layers:
            attended, _ = attention(expected, expected, expected)
            expected = expected + attended
            expected = expected + feed_forward(expected)
        self.assertTrue(torch.equal(transformer(inputs), transformer.norm(expected)))

    def test_learned_mixer_parameter_count(self) -> None:
        residual_tokens = make_residual_tokens()
        self.assertEqual(residual_tokens.trainable_parameter_count, 3 * 128 * 128)
        self.assertEqual(len(residual_tokens.state_dict()), 3)
        for projection in (residual_tokens.mixer.to_q, residual_tokens.mixer.to_k, residual_tokens.mixer.to_v):
            self.assertIsNone(projection.bias)
            self.assertEqual(tuple(projection.weight.shape), (128, 128))

    def test_unselected_batch_matches_predictor_without_residual_tokens(self) -> None:
        model = make_model().eval()
        residual_tokens = make_residual_tokens()
        uid = uid_for_count(residual_tokens.selector, 0, "no-residuals")
        history = self.history[:1]
        clean, clean_masks = model(history)
        output, masks, audit = residual_tokens.forward_training(model, history, [uid], epoch=0)
        self.assertTrue(torch.equal(output, clean))
        self.assertTrue(torch.equal(masks, clean_masks))
        self.assertEqual(audit.transformer_sequence_length, model.total_frames * model.num_slots)
        self.assertEqual(int(audit.counts.item()), 0)

    def test_concat_uses_seven_fixed_aux_positions_and_exact_key_masking(self) -> None:
        model = make_model().eval()
        residual_tokens = make_residual_tokens()
        uids = [
            uid_for_count(residual_tokens.selector, 0, "concat-k0"),
            uid_for_count(residual_tokens.selector, 2, "concat-k2"),
            uid_for_count(residual_tokens.selector, 4, "concat-k4"),
        ]
        output, masks, audit = residual_tokens.forward_training(model, self.history, uids, epoch=0)

        self.assertEqual(tuple(output.shape), (3, 8, 7, 128))
        self.assertEqual(masks.numel(), 0)
        self.assertEqual(audit.transformer_sequence_length, 8 * 7 + 7)
        self.assertEqual(tuple(audit.aux_tokens.shape), (3, 7, 128))
        self.assertEqual(tuple(audit.key_padding_mask.shape), (3, 8 * 7 + 7))
        self.assertFalse(bool(audit.key_padding_mask[:, : 8 * 7].any()))
        self.assertTrue(
            torch.equal(audit.key_padding_mask[:, 8 * 7 :], ~audit.selected_mask)
        )
        self.assertTrue(
            torch.equal(
                audit.aux_tokens[~audit.selected_mask],
                torch.zeros_like(audit.aux_tokens[~audit.selected_mask]),
            )
        )
        clean_k0, _ = model(self.history[:1])
        self.assertTrue(torch.equal(output[:1], clean_k0))

        clean_grid, _ = model.prepare_input(self.history)
        aux = audit.aux_tokens.clone()
        first = forward_predictor_with_aux_tokens(
            model, clean_grid, aux, audit.selected_mask
        )
        aux[~audit.selected_mask] = torch.randn_like(aux[~audit.selected_mask]) * 1e6
        second = forward_predictor_with_aux_tokens(
            model, clean_grid, aux, audit.selected_mask
        )
        self.assertTrue(torch.equal(first, second))

    def test_mixer_receives_finite_gradients(self) -> None:
        model = make_model().train()
        residual_tokens = make_residual_tokens().train()
        uids = [uid_for_count(residual_tokens.selector, count, f"grad-{count}") for count in (1, 2, 4)]
        output, _, _ = residual_tokens.forward_training(model, self.history, uids, epoch=0)
        loss = F.mse_loss(output[:, 6:], torch.randn_like(output[:, 6:]))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(all(
            parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
            for parameter in [*model.parameters(), *residual_tokens.parameters()]
        ))
        self.assertTrue(all(float(parameter.grad.norm()) > 0 for parameter in residual_tokens.parameters()))

    def test_standard_checkpoint_is_clean_but_resume_keeps_mixer_state(self) -> None:
        model = make_model(formal=True)
        residual_tokens = make_residual_tokens()
        optimizer = torch.optim.AdamW(
            [*model.parameters(), *residual_tokens.parameters()], lr=5e-4
        )
        args = argparse.Namespace(
            batch_size=256,
            history_frames=6,
            depth=6,
            dim_head=64,
            dropout=0.1,
            frameskip=2,
            heads=16,
            predictor_lr=5e-4,
            mlp_dim=2048,
            num_slots=7,
            pred_frames=10,
            seed=42,
            slot_dim=128,
        )
        self.assertEqual(len(model.state_dict()), 68)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            standard_path = root / "standard.ckpt"
            resume_path = root / "resume.pt"
            _save_predictor_checkpoint(path=standard_path, model=model, args=args)
            _save_residual_tokens_resume_checkpoint(
                path=resume_path,
                model=model,
                residual_tokens=residual_tokens,
                optimizer=optimizer,
                completed_epoch=0,
                global_step=1,
                config_sha256="c" * 64,
                stats_sha256="d" * 64,
                train_manifest_sha256="e" * 64,
                sampler_order_sha256="f" * 64,
            )
            standard = torch.load(standard_path, map_location="cpu", weights_only=False)
            resume = torch.load(resume_path, map_location="cpu", weights_only=False)
            self.assertEqual(len(standard["state_dict"]), 68)
            self.assertFalse(any("to_q" in key for key in standard["state_dict"]))
            self.assertEqual(set(resume["variant_state_dict"]), {
                "mixer.to_q.weight",
                "mixer.to_k.weight",
                "mixer.to_v.weight",
            })

            restored_model = make_model(formal=True)
            restored_residual_tokens = make_residual_tokens()
            restored_optimizer = torch.optim.AdamW(
                [*restored_model.parameters(), *restored_residual_tokens.parameters()], lr=5e-4
            )
            start_epoch, global_step = _load_residual_tokens_resume_checkpoint(
                path=resume_path,
                model=restored_model,
                residual_tokens=restored_residual_tokens,
                optimizer=restored_optimizer,
                config_sha256="c" * 64,
                stats_sha256="d" * 64,
                train_manifest_sha256="e" * 64,
            )
            self.assertEqual((start_epoch, global_step), (1, 1))
            for key, value in residual_tokens.state_dict().items():
                self.assertTrue(torch.equal(value, restored_residual_tokens.state_dict()[key]))

    def test_training_step_writes_resume_and_predictor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            slot_pkl = root / "slots.pkl"
            values = np.random.default_rng(42).standard_normal((33, 7, 128)).astype(np.float32)
            with slot_pkl.open("wb") as handle:
                pickle.dump({"train": {"train-video": values}, "val": {"val-video": values}}, handle)
            uids = [canonical_sample_uid("train-video", frame) for frame in range(2)]
            stats = NormalizationStats(
                median=torch.zeros(128),
                mad=torch.ones(128),
                source_split="train",
                source_slot_pkl_sha256=sha256_file(slot_pkl),
                sample_uid_sha256=sample_uid_manifest_sha256(uids),
                num_windows=2,
                num_slots=7,
                slot_dim=128,
                history_frames=6,
                frameskip=2,
                eligible_slot_ids=eligible_residual_slots(7),
            )
            stats_path = root / "stats.json"
            stats_path.write_text(json.dumps(stats.to_payload()))
            manifest = root / "training_windows.jsonl"
            manifest.write_text("".join(json.dumps({"sample_uid": uid}) + "\n" for uid in uids))
            output_dir = root / "run"
            args = _build_parser().parse_args([
                "--slot-pkl", str(slot_pkl), "--normalization-stats", str(stats_path),
                "--train-window-manifest", str(manifest), "--output-dir", str(output_dir),
                "--device", "cpu", "--num-workers", "0",
            ])
            self.assertEqual((args.seed, args.max_k, args.expected_train_windows), (42, 4, 19058))
            args.expected_train_windows = 2
            args.batch_size = 2
            args.max_epochs = args.expected_total_steps = 1
            with patch("src.train.train_clevrer.CLEVRER_TRAINING_WINDOWS", 2):
                train(args)
            run_record = json.loads((output_dir / "run_record.json").read_text())
            self.assertEqual(run_record["residual_tokens"]["placement"], PLACEMENT_TOKEN_CONCAT)
            self.assertEqual(run_record["residual_tokens"]["mixer"], MIXER_LEARNED_QKV)
            self.assertEqual(run_record["capacity"]["mixer_trainable_parameter_count"], 49152)
            predictor_path = output_dir / "checkpoints" / "injepa_predictor.ckpt"
            self.assertEqual(Path(run_record["final_checkpoint"]), predictor_path)
            predictor = torch.load(predictor_path, map_location="cpu", weights_only=False)
            resume = torch.load(output_dir / "resume" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(len(predictor["state_dict"]), 68)
            self.assertEqual(len(resume["variant_state_dict"]), 3)
            self.assertEqual(resume["global_step"], 1)


if __name__ == "__main__":
    unittest.main()
