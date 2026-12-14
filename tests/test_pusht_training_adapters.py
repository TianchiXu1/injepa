from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.data.pusht_dataset import PushTSlotDataset
from src.injepa.pusht_predictor_transfer import (
    PushTPredictorTransfer,
    compute_pusht_transfer_loss,
)
from src.train.train_pusht import (
    _load_residual_tokens_normalization,
    load_config,
    validate_config,
)
from src.world_models.pusht_world_model import PushTWorldModel


def test_training_template_loads_bundled_residual_statistics() -> None:
    root = Path(__file__).resolve().parents[1]
    config, _ = load_config(root / "configs" / "pusht_injepa.template.json")
    validate_config(config)
    stats = _load_residual_tokens_normalization(config)
    assert stats["median"].shape == stats["mad"].shape == (128,)
    assert torch.isfinite(stats["median"]).all()
    assert torch.all(stats["mad"] >= 0)
    assert stats["epsilon"] == 1e-6


def test_predictor_objective_uses_future_visual_slots_and_proprioception() -> None:
    model = PushTPredictorTransfer(
        slot_dim=8,
        depth=1,
        heads=2,
        mlp_dim=16,
        dropout=0,
        visual_median=torch.zeros(8),
        visual_mad=torch.ones(8),
    )
    history = torch.randn(2, 3, 6, 8)
    future = torch.randn(2, 1, 6, 8)
    loss, parts = compute_pusht_transfer_loss(model, history, future)
    prediction = parts["prediction"][:, 3:]
    assert torch.equal(prediction, model.inference(history))
    expected = (
        torch.nn.functional.mse_loss(prediction[:, :, :4], future[:, :, :4])
        + torch.nn.functional.mse_loss(prediction[:, :, 4:5], future[:, :, 4:5])
    )
    assert torch.equal(loss, expected)
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def _write_split(path: Path, train: dict, val: dict | None = None) -> None:
    with path.open("wb") as handle:
        pickle.dump({"train": train, "val": train if val is None else val}, handle)


def _fixture_arrays() -> tuple[dict, dict, dict, dict]:
    lengths = {"episode-a": 7, "episode-b": 6}
    slots = {}
    actions = {}
    proprio = {}
    states = {}
    for index, (episode_id, length) in enumerate(lengths.items()):
        offset = index * 1000.0
        slots[episode_id] = (
            np.arange(length * 4 * 8, dtype=np.float32).reshape(length, 4, 8)
            + offset
        )
        actions[episode_id] = (
            np.arange(length * 2, dtype=np.float32).reshape(length, 2) + offset
        )
        proprio[episode_id] = (
            np.arange(length * 4, dtype=np.float32).reshape(length, 4)
            + offset
            + 0.25
        )
        states[episode_id] = (
            np.arange(length * 5, dtype=np.float32).reshape(length, 5)
            + offset
            + 0.5
        )
    return slots, actions, proprio, states


def _build_dataset(tmp_path: Path) -> PushTSlotDataset:
    slots, actions, proprio, states = _fixture_arrays()
    action_path = tmp_path / "actions.pkl"
    proprio_path = tmp_path / "proprio.pkl"
    state_path = tmp_path / "states.pkl"
    _write_split(action_path, actions)
    _write_split(proprio_path, proprio)
    _write_split(state_path, states)
    return PushTSlotDataset(
        slot_data=slots,
        split="train",
        history_size=2,
        num_preds=1,
        frameskip=2,
        action_dir=str(action_path),
        proprio_dir=str(proprio_path),
        state_dir=str(state_path),
        seed=42,
    )


def test_dataset_window_index_shapes_dtypes_and_replay(tmp_path: Path) -> None:
    first = _build_dataset(tmp_path)
    second = _build_dataset(tmp_path)
    assert len(first) == 3
    assert list(first.samples) == [
        ("episode-a", 0),
        ("episode-a", 1),
        ("episode-b", 0),
    ]
    sample = first[0]
    assert sample["pixels_embed"].shape == (3, 4, 8)
    assert sample["action"].shape == (3, 4)
    assert sample["proprio"].shape == (3, 4)
    assert sample["state"].shape == (3, 5)
    assert all(value.dtype == torch.float32 for value in sample.values())
    assert all(torch.isfinite(value).all() for value in sample.values())
    assert torch.equal(
        sample["pixels_embed"],
        torch.as_tensor(first.slot_data["episode-a"][[0, 2, 4]]),
    )
    assert torch.equal(first.action_mean, second.action_mean)
    assert torch.equal(first.action_std, second.action_std)
    assert torch.equal(first.proprio_mean, second.proprio_mean)
    assert torch.equal(first.proprio_std, second.proprio_std)
    for index in range(len(first)):
        for key in first[index]:
            assert torch.equal(first[index][key], second[index][key])


def test_dataset_rejects_nonfinite_and_feature_shape_drift(tmp_path: Path) -> None:
    slots, actions, proprio, _ = _fixture_arrays()
    actions["episode-a"] = actions["episode-a"].copy()
    actions["episode-a"][0, 0] = np.nan
    action_path = tmp_path / "actions-nan.pkl"
    proprio_path = tmp_path / "proprio.pkl"
    _write_split(action_path, actions)
    _write_split(proprio_path, proprio)
    with pytest.raises(ValueError, match="NaN or infinity"):
        PushTSlotDataset(
            slot_data=slots,
            split="train",
            history_size=2,
            num_preds=1,
            frameskip=2,
            action_dir=str(action_path),
            proprio_dir=str(proprio_path),
        )

    _, actions, proprio, _ = _fixture_arrays()
    actions["episode-b"] = np.zeros((6, 3), dtype=np.float32)
    shape_path = tmp_path / "actions-shape.pkl"
    _write_split(shape_path, actions)
    with pytest.raises(ValueError, match="feature shape"):
        PushTSlotDataset(
            slot_data=slots,
            split="train",
            history_size=2,
            num_preds=1,
            frameskip=2,
            action_dir=str(shape_path),
            proprio_dir=str(proprio_path),
        )


def test_dataset_rejects_empty_window_surface(tmp_path: Path) -> None:
    slots = {"short": np.zeros((5, 4, 8), dtype=np.float32)}
    actions = {"short": np.arange(10, dtype=np.float32).reshape(5, 2)}
    proprio = {"short": np.arange(20, dtype=np.float32).reshape(5, 4)}
    action_path = tmp_path / "actions.pkl"
    proprio_path = tmp_path / "proprio.pkl"
    _write_split(action_path, actions)
    _write_split(proprio_path, proprio)
    with pytest.raises(ValueError, match="no valid windows"):
        PushTSlotDataset(
            slot_data=slots,
            split="train",
            history_size=2,
            num_preds=1,
            frameskip=2,
            action_dir=str(action_path),
            proprio_dir=str(proprio_path),
        )


class _Encoder(nn.Module):
    def forward(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"features": pixels.mean(dim=(-1, -2))}


class _Initializer(nn.Module):
    def forward(self, *, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, 4, 8)


class _SlotAttention(nn.Module):
    def forward(
        self,
        initial: torch.Tensor,
        features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del initial
        base = torch.nn.functional.pad(features, (0, 5))
        return {"state": base.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()}


class _Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.05))

    def inference(self, history: torch.Tensor) -> torch.Tensor:
        action_effect = history[:, -1:, 5:6].mean(dim=-1, keepdim=True)
        return history[:, -1:] + self.scale * action_effect


def test_world_model_registers_components_and_scores_candidates() -> None:
    encoder = _Encoder()
    slot_attention = _SlotAttention()
    initializer = _Initializer()
    predictor = _Predictor()
    action_encoder = nn.Linear(10, 8, bias=False)
    proprio_encoder = nn.Linear(4, 8, bias=False)
    model = PushTWorldModel(
        encoder=encoder,
        slot_attention=slot_attention,
        initializer=initializer,
        predictor=predictor,
        action_encoder=action_encoder,
        proprio_encoder=proprio_encoder,
        history_size=3,
        num_pred=1,
    )
    assert model.predictor is predictor
    assert model.action_encoder is action_encoder
    assert model.proprio_encoder is proprio_encoder
    assert model.history_size == 3
    assert model.num_pred == 1
    assert set(dict(model.named_children())) == {
        "encoder",
        "slot_attention",
        "initializer",
        "predictor",
        "action_encoder",
        "proprio_encoder",
    }
    batch, candidates = 1, 3
    pixels = torch.randn(batch, 1, 3, 3, 4, 4).expand(-1, candidates, -1, -1, -1, -1).clone()
    proprio = torch.randn(batch, 1, 3, 4).expand(-1, candidates, -1, -1).clone()
    goal = torch.randn(batch, 1, 1, 3, 4, 4).expand(-1, candidates, -1, -1, -1, -1).clone()
    goal_proprio = torch.randn(batch, 1, 1, 4).expand(-1, candidates, -1, -1).clone()
    actions = torch.zeros(batch, candidates, 7, 10)
    actions[:, 1] = 1.0
    actions[:, 2] = -1.0
    cost = model.get_cost(
        {
            "pixels": pixels,
            "proprio": proprio,
            "goal": goal,
            "goal_proprio": goal_proprio,
        },
        actions,
    )
    assert cost.shape == (batch, candidates)
    assert torch.isfinite(cost).all()
    assert torch.unique(cost).numel() > 1
