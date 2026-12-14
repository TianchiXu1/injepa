"""Causal visual residual tokens used by the reported Push-T model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.injepa.pusht_attention import (
    HISTORY_FRAMES,
    RESIDUAL_FRAME_INDEX,
    VISUAL_SLOTS,
    PushTResidualContractError,
    bitwise_equal,
    clean_prepared_grid,
    run_transformer,
)


BASE_NODES = 6
BASE_TOKENS = 24


def second_difference(history_nodes: torch.Tensor) -> torch.Tensor:
    """Compute z[2] - 2*z[1] + z[0] from the observed history."""

    if history_nodes.ndim != 4 or history_nodes.shape[1] != HISTORY_FRAMES:
        raise PushTResidualContractError(
            f"history nodes must have shape (B,3,N,D), got {tuple(history_nodes.shape)}"
        )
    return (
        history_nodes[:, 2].float()
        - 2.0 * history_nodes[:, 1].float()
        + history_nodes[:, 0].float()
    )


class SharedResidualMixer(nn.Module):
    """Bias-free Q/K/V mixer shared by all four visual residuals."""

    def __init__(self, slot_dim: int) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.to_q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_k = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_v = nn.Linear(self.slot_dim, self.slot_dim, bias=False)

    def forward(self, residuals: torch.Tensor) -> torch.Tensor:
        if residuals.ndim != 3 or residuals.shape[-1] != self.slot_dim:
            raise PushTResidualContractError(
                f"residuals must have shape (B,N,{self.slot_dim})"
            )
        unit = F.normalize(residuals, p=2, dim=-1, eps=1e-6)
        query = self.to_q(unit)
        key = self.to_k(unit)
        value = self.to_v(unit)
        logits = torch.matmul(query, key.transpose(1, 2))
        logits = logits / math.sqrt(self.slot_dim)
        return torch.matmul(torch.softmax(logits, dim=-1), value)


@dataclass(frozen=True)
class PushTResidualTokenForward:
    prediction: torch.Tensor
    prepared_input: torch.Tensor
    normalized_residuals: torch.Tensor
    mixed_residuals: torch.Tensor
    residual_tokens: torch.Tensor


class PushTResidualTokenVariant(nn.Module):
    """Append four history-derived residual tokens to the 24-token base grid."""

    def __init__(
        self,
        *,
        slot_dim: int,
        visual_median: torch.Tensor,
        visual_mad: torch.Tensor,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.epsilon = float(epsilon)
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise PushTResidualContractError(
                "normalization epsilon must be finite and positive"
            )

        median = torch.as_tensor(visual_median, dtype=torch.float32)
        mad = torch.as_tensor(visual_mad, dtype=torch.float32)
        if median.shape != (self.slot_dim,) or mad.shape != (self.slot_dim,):
            raise PushTResidualContractError(
                f"visual normalization must have shape ({self.slot_dim},)"
            )
        if (
            not torch.isfinite(median).all()
            or not torch.isfinite(mad).all()
            or (mad < 0).any()
        ):
            raise PushTResidualContractError(
                "visual normalization contains invalid values"
            )
        self.register_buffer("visual_median", median, persistent=False)
        self.register_buffer("visual_mad", mad, persistent=False)

        self.mixer = SharedResidualMixer(self.slot_dim)
        self.visual_type_embed = nn.Parameter(
            torch.randn(1, self.slot_dim) * 0.02
        )

    @property
    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def metadata(self) -> dict[str, object]:
        return {
            "history_residual_formula": "z[2] - 2*z[1] + z[0]",
            "history_indices": [0, 1, 2],
            "future_frame_access": False,
            "base_tokens": BASE_TOKENS,
            "residual_tokens": VISUAL_SLOTS,
            "attended_tokens": BASE_TOKENS + VISUAL_SLOTS,
            "mixer": "shared_bias_free_qkv",
            "trainable_parameter_count": self.trainable_parameter_count,
            "inference_recomputed_from_observed_history": True,
        }

    def _normalized_residuals(self, history: torch.Tensor) -> torch.Tensor:
        visual = second_difference(history[:, :, :VISUAL_SLOTS])
        median = self.visual_median.to(visual.device).view(1, 1, self.slot_dim)
        mad = self.visual_mad.to(visual.device).view(1, 1, self.slot_dim)
        normalized = ((visual - median) / (mad + self.epsilon)).to(history.dtype)
        if not torch.isfinite(normalized).all():
            raise FloatingPointError(
                "normalized visual residual contains a non-finite value"
            )
        return normalized

    def forward(
        self,
        model: nn.Module,
        history: torch.Tensor,
    ) -> PushTResidualTokenForward:
        expected = (HISTORY_FRAMES, BASE_NODES, self.slot_dim)
        if history.ndim != 4 or tuple(history.shape[1:]) != expected:
            raise PushTResidualContractError(
                f"history must have shape (B,{expected[0]},{expected[1]},{expected[2]})"
            )

        prepared = clean_prepared_grid(model, history)
        if not bitwise_equal(prepared, clean_prepared_grid(model, history)):
            raise AssertionError("base predictor grid is not deterministic")

        normalized = self._normalized_residuals(history)
        mixed = self.mixer(normalized)
        newest_time = model.time_pos_embed[
            :, RESIDUAL_FRAME_INDEX : RESIDUAL_FRAME_INDEX + 1, :1
        ].reshape(1, 1, self.slot_dim)
        residual_tokens = (
            mixed
            + self.visual_type_embed.unsqueeze(0)
            + newest_time
        )

        batch_size, total_frames, num_nodes, slot_dim = prepared.shape
        base = prepared.reshape(batch_size, total_frames * num_nodes, slot_dim)
        tokens = torch.cat([base, residual_tokens], dim=1)
        key_padding = torch.zeros(
            batch_size,
            tokens.shape[1],
            dtype=torch.bool,
            device=tokens.device,
        )
        encoded = run_transformer(model.transformer, tokens, key_padding)
        retained = encoded[:, :BASE_TOKENS].reshape(
            batch_size,
            total_frames,
            num_nodes,
            slot_dim,
        )
        prediction = model.to_out(retained)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Push-T prediction contains a non-finite value")
        return PushTResidualTokenForward(
            prediction=prediction,
            prepared_input=prepared,
            normalized_residuals=normalized.detach(),
            mixed_residuals=mixed.detach(),
            residual_tokens=residual_tokens.detach(),
        )


__all__ = [
    "BASE_TOKENS",
    "PushTResidualTokenForward",
    "PushTResidualTokenVariant",
    "SharedResidualMixer",
    "second_difference",
]
