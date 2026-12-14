"""Push-T predictor and objective for the reported In-JEPA configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from src.injepa.pusht_numeric_backend import (
    LocalFP32Linear,
    LocalFP32Transformer,
    local_fp32_transformer_context,
)
from src.injepa.pusht_residual_tokens import PushTResidualTokenVariant
from src.slot_predictor import ActionConditionedSlotPredictor


@dataclass(frozen=True)
class AtomicAdamWFactory:
    """Construct AdamW from three explicit parameter groups."""

    group_indices: tuple[tuple[int, ...], ...]
    group_names: tuple[str, ...]
    learning_rate: float
    weight_decay: float

    def __call__(self, parameters: Any) -> torch.optim.AdamW:
        flat = list(parameters)
        if len(self.group_indices) != 3 or len(self.group_names) != 3:
            raise RuntimeError("Push-T optimizer requires three parameter groups")
        used = [index for group in self.group_indices for index in group]
        if len(used) != len(set(used)):
            raise RuntimeError("Push-T optimizer parameter groups overlap")
        if any(index < 0 or index >= len(flat) for index in used):
            raise RuntimeError("Push-T optimizer parameter index is invalid")
        groups = [
            {
                "params": [flat[index] for index in indices],
                "lr": self.learning_rate,
                "weight_decay": self.weight_decay,
                "group_name": name,
            }
            for name, indices in zip(
                self.group_names,
                self.group_indices,
                strict=True,
            )
        ]
        if any(not group["params"] for group in groups):
            raise RuntimeError("Push-T optimizer contains an empty group")
        return torch.optim.AdamW(
            groups,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )


@dataclass(frozen=True)
class PushTVariantSpec:
    method_name: str
    variant: str
    masked_slots: int
    residual_tokens: int
    description: str


_PUSHT_MODEL_SPEC = PushTVariantSpec(
    method_name="In-JEPA",
    variant="injepa",
    masked_slots=0,
    residual_tokens=4,
    description="Four visual residual tokens computed causally from the three observed history frames.",
)


class PushTPredictorTransfer(ActionConditionedSlotPredictor):
    """Four-slot Push-T predictor with observed-history residual tokens."""

    visual_slots = 4
    proprio_index = 4
    action_index = 5

    def __init__(
        self,
        *,
        num_slots: int = 6,
        slot_dim: int = 128,
        history_frames: int = 3,
        pred_frames: int = 1,
        num_masked_slots: int = 0,
        seed: int = 42,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        future_action_conditioning: bool = False,
        visual_median: torch.Tensor | None = None,
        visual_mad: torch.Tensor | None = None,
        residual_epsilon: float = 1e-6,
        **unused: Any,
    ) -> None:
        if unused:
            raise ValueError(
                f"unsupported Push-T arguments: {sorted(unused)}"
            )
        if num_slots != 6 or history_frames != 3 or pred_frames != 1:
            raise ValueError(
                "Push-T requires 4 visual + 2 action/proprio nodes, "
                "history_frames=3, and pred_frames=1"
            )
        if num_masked_slots != 0:
            raise ValueError("the reported Push-T model uses no masked history slots")
        if future_action_conditioning:
            raise ValueError("future_action_conditioning must be false")
        if visual_median is None or visual_mad is None:
            raise ValueError("train-split visual residual statistics are required")

        super().__init__(
            num_slots=num_slots,
            slot_dim=slot_dim,
            history_frames=history_frames,
            pred_frames=pred_frames,
            num_masked_slots=num_masked_slots,
            seed=seed,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            future_action_conditioning=future_action_conditioning,
        )
        self.transformer = LocalFP32Transformer(self.transformer)
        self.to_out = LocalFP32Linear(self.to_out)
        self.variant = _PUSHT_MODEL_SPEC.variant
        self.variant_spec = _PUSHT_MODEL_SPEC
        self.residual_variant = PushTResidualTokenVariant(
            slot_dim=slot_dim,
            visual_median=visual_median,
            visual_mad=visual_mad,
            epsilon=residual_epsilon,
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.residual_variant(self, history).prediction

    @torch.no_grad()
    def inference(self, history: torch.Tensor) -> torch.Tensor:
        if 0 < history.shape[1] < self.history_frames:
            return ActionConditionedSlotPredictor.inference(self, history)
        result = self.residual_variant(self, history)
        return result.prediction[:, self.history_frames :]


def compute_pusht_transfer_loss(
    model: PushTPredictorTransfer,
    history: torch.Tensor,
    future: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise future visual slots and proprioception using observed actions."""

    prediction = model(history)
    with local_fp32_transformer_context(prediction):
        prediction = prediction.float()
        predicted_future = prediction[:, model.history_frames :]
        future_target = future.detach().float()
        visual_loss = F.mse_loss(
            predicted_future[:, :, : model.visual_slots],
            future_target[:, :, : model.visual_slots],
        )
        proprio_loss = F.mse_loss(
            predicted_future[
                :,
                :,
                model.proprio_index : model.proprio_index + 1,
            ],
            future_target[
                :,
                :,
                model.proprio_index : model.proprio_index + 1,
            ],
        )
        total = visual_loss + proprio_loss
    return total, {
        "prediction": prediction,
        "loss_future_visual": visual_loss,
        "loss_future_proprio": proprio_loss,
    }


__all__ = [
    "AtomicAdamWFactory",
    "PushTPredictorTransfer",
    "PushTVariantSpec",
    "compute_pusht_transfer_loss",
]
