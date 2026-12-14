"""Push-T world model used for training and CEM planning."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn


class PushTWorldModel(nn.Module):
    """Combine the frozen slot encoder with the trained latent predictor.

    The planner supplies normalized action blocks. Observed images are encoded
    into four VideoSAUR slots, proprioception and action are embedded as two
    additional nodes, and the predictor rolls the six-node state forward. CEM
    scores each candidate by terminal visual-slot and proprioceptive MSE to the
    encoded goal.
    """

    visual_slots = 4
    proprio_index = 4
    action_index = 5

    def __init__(
        self,
        *,
        encoder: nn.Module,
        slot_attention: nn.Module,
        initializer: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        proprio_encoder: nn.Module,
        decoder: nn.Module | None = None,
        history_size: int = 3,
        num_pred: int = 1,
        **_: Any,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.slot_attention = slot_attention
        self.initializer = initializer
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.proprio_encoder = proprio_encoder
        self.decoder = decoder
        self.history_size = int(history_size)
        self.num_pred = int(num_pred)
        if self.history_size != 3 or self.num_pred != 1:
            raise ValueError("the reported Push-T model uses history=3 and pred=1")

    @property
    def device(self) -> torch.device:
        return next(self.predictor.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.predictor.parameters()).dtype

    def _encode_visual(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode ``[B,T,C,H,W]`` images into ``[B,T,4,128]`` slots."""

        if pixels.ndim != 5:
            raise ValueError(f"pixels must be [B,T,C,H,W], got {tuple(pixels.shape)}")
        encoder_output = self.encoder(pixels)
        if not isinstance(encoder_output, Mapping) or "features" not in encoder_output:
            raise RuntimeError("VideoSAUR encoder did not return a features mapping")
        initial = self.initializer(batch_size=pixels.shape[0])
        processed = self.slot_attention(initial, encoder_output["features"])
        if not isinstance(processed, Mapping) or "state" not in processed:
            raise RuntimeError("VideoSAUR processor did not return slot states")
        slots = processed["state"]
        expected = (pixels.shape[0], pixels.shape[1], self.visual_slots)
        if slots.ndim != 4 or tuple(slots.shape[:3]) != expected:
            raise RuntimeError(
                f"unexpected VideoSAUR slot shape {tuple(slots.shape)}; "
                f"expected [B,T,{self.visual_slots},D]"
            )
        return slots

    @staticmethod
    def _candidate_invariant(
        value: torch.Tensor,
        *,
        batch: int,
        candidates: int,
        name: str,
    ) -> torch.Tensor:
        if value.shape[:2] != (batch, candidates):
            raise ValueError(
                f"{name} must start with [B,N]=[{batch},{candidates}], "
                f"got {tuple(value.shape)}"
            )
        reference = value[:, :1]
        if candidates > 1 and not torch.equal(
            value,
            reference.expand_as(value),
        ):
            raise ValueError(f"{name} must be identical across CEM candidates")
        return reference[:, 0]

    def _observed_nodes(
        self,
        info: Mapping[str, Any],
        *,
        batch: int,
        candidates: int,
        observed_actions: torch.Tensor,
    ) -> torch.Tensor:
        pixels = info.get("pixels")
        proprio = info.get("proprio")
        if not torch.is_tensor(pixels) or not torch.is_tensor(proprio):
            raise ValueError("planner input requires tensor pixels and proprio")
        pixels = self._candidate_invariant(
            pixels,
            batch=batch,
            candidates=candidates,
            name="pixels",
        ).to(device=self.device, dtype=self.dtype)
        proprio = self._candidate_invariant(
            proprio,
            batch=batch,
            candidates=candidates,
            name="proprio",
        ).to(device=self.device, dtype=self.dtype)
        if pixels.shape[1] != self.history_size:
            raise ValueError(
                f"planner must provide {self.history_size} observed frames"
            )
        if proprio.shape[:2] != pixels.shape[:2]:
            raise ValueError("pixels and proprio history lengths differ")

        slots = self._encode_visual(pixels)
        slots = (
            slots[:, None]
            .expand(batch, candidates, *slots.shape[1:])
            .reshape(batch * candidates, *slots.shape[1:])
        )
        proprio = (
            proprio[:, None]
            .expand(batch, candidates, *proprio.shape[1:])
            .reshape(batch * candidates, *proprio.shape[1:])
        )
        proprio_nodes = self.proprio_encoder(proprio).unsqueeze(2)
        action_nodes = self.action_encoder(observed_actions).unsqueeze(2)
        nodes = torch.cat([slots, proprio_nodes, action_nodes], dim=2)
        if nodes.shape[2] != self.visual_slots + 2:
            raise RuntimeError("Push-T node construction drifted")
        return nodes

    def _goal_nodes(
        self,
        info: Mapping[str, Any],
        *,
        batch: int,
        candidates: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        goal = info.get("goal")
        if not torch.is_tensor(goal):
            raise ValueError("planner input requires a tensor goal image")
        goal = self._candidate_invariant(
            goal,
            batch=batch,
            candidates=candidates,
            name="goal",
        ).to(device=self.device, dtype=self.dtype)
        goal_slots = self._encode_visual(goal)
        goal_slots = (
            goal_slots[:, None]
            .expand(batch, candidates, *goal_slots.shape[1:])
            .reshape(batch * candidates, *goal_slots.shape[1:])
        )

        goal_proprio = info.get("goal_proprio")
        if not torch.is_tensor(goal_proprio):
            return goal_slots, None
        goal_proprio = self._candidate_invariant(
            goal_proprio,
            batch=batch,
            candidates=candidates,
            name="goal_proprio",
        ).to(device=self.device, dtype=self.dtype)
        goal_proprio = (
            goal_proprio[:, None]
            .expand(batch, candidates, *goal_proprio.shape[1:])
            .reshape(batch * candidates, *goal_proprio.shape[1:])
        )
        return goal_slots, self.proprio_encoder(goal_proprio)

    @torch.inference_mode()
    def get_cost(
        self,
        info_dict: dict[str, Any],
        action_candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Return one terminal latent cost for each CEM action candidate."""

        if action_candidates.ndim != 4:
            raise ValueError(
                "action_candidates must be [batch,candidates,horizon,action_dim]"
            )
        if not torch.isfinite(action_candidates).all():
            raise ValueError("action_candidates contain a non-finite value")
        batch, candidates, action_steps, _ = action_candidates.shape
        if action_steps < self.history_size:
            raise ValueError("action sequence is shorter than the observed history")
        actions = action_candidates.to(device=self.device, dtype=self.dtype).reshape(
            batch * candidates,
            action_steps,
            action_candidates.shape[-1],
        )
        nodes = self._observed_nodes(
            info_dict,
            batch=batch,
            candidates=candidates,
            observed_actions=actions[:, : self.history_size],
        )

        for action_index in range(self.history_size, action_steps):
            predicted = self.predictor.inference(
                nodes[:, -self.history_size :]
            )[:, 0]
            predicted = predicted.clone()
            predicted[:, self.action_index] = self.action_encoder(
                actions[:, action_index : action_index + 1]
            )[:, 0]
            nodes = torch.cat([nodes, predicted[:, None]], dim=1)

        terminal = self.predictor.inference(
            nodes[:, -self.history_size :]
        )[:, -1]
        goal_slots, goal_proprio = self._goal_nodes(
            info_dict,
            batch=batch,
            candidates=candidates,
        )
        visual_cost = F.mse_loss(
            terminal[:, : self.visual_slots],
            goal_slots[:, -1],
            reduction="none",
        ).mean(dim=(1, 2))
        cost = visual_cost
        if goal_proprio is not None:
            proprio_cost = F.mse_loss(
                terminal[:, self.proprio_index],
                goal_proprio[:, -1],
                reduction="none",
            ).mean(dim=1)
            cost = cost + proprio_cost
        if not torch.isfinite(cost).all():
            raise FloatingPointError("Push-T planning cost is non-finite")
        return cost.reshape(batch, candidates)


__all__ = ["PushTWorldModel"]
