"""Slot-space predictors for In-JEPA training and rollout."""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange


class SlotTransformer(nn.Module):
    """Transformer encoder with full attention over the token sequence."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        del dim_head  # Retained in the public constructor for config compatibility.
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.MultiheadAttention(
                            dim,
                            heads,
                            dropout=dropout,
                            batch_first=True,
                        ),
                        nn.Sequential(
                            nn.LayerNorm(dim),
                            nn.Linear(dim, mlp_dim),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(mlp_dim, dim),
                            nn.Dropout(dropout),
                        ),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        attention_maps: list[torch.Tensor] = []
        for attention, feed_forward in self.layers:
            # Keep the native attention path used by the CLEVRER and MOVi-C runs.
            attended, weights = attention(
                tokens,
                tokens,
                tokens,
                need_weights=True,
                average_attn_weights=True,
            )
            tokens = tokens + attended
            tokens = tokens + feed_forward(tokens)
            if return_attention:
                attention_maps.append(weights)
        encoded = self.norm(tokens)
        if return_attention:
            return encoded, attention_maps
        return encoded


class InJEPASlotPredictor(nn.Module):
    """Predict future object slots from a visible slot-history window."""

    def __init__(
        self,
        num_slots: int,
        slot_dim: int = 64,
        history_frames: int = 3,
        pred_frames: int = 1,
        num_masked_slots: int = 0,
        seed: int = 42,
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_masked_slots != 0:
            raise ValueError("In-JEPA uses all observed slots")
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.history_frames = history_frames
        self.pred_frames = pred_frames
        self.total_frames = history_frames + pred_frames
        self.num_masked_slots = num_masked_slots
        self.seed = seed

        self.mask_token = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.time_pos_embed = nn.Parameter(
            torch.randn(1, self.total_frames, 1, slot_dim)
        )
        self.id_projector = nn.Linear(slot_dim, slot_dim)
        self.transformer = SlotTransformer(
            dim=slot_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )
        self.to_out = nn.Linear(slot_dim, slot_dim)

    def _query_grid(
        self,
        history: torch.Tensor,
        total_frames: int,
        position_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, num_slots, slot_dim = history.shape
        anchor_query = self.id_projector(history[:, 0]).unsqueeze(1)
        return (
            self.mask_token.expand(batch_size, total_frames, num_slots, slot_dim)
            + position_embedding.expand(
                batch_size,
                total_frames,
                num_slots,
                slot_dim,
            )
            + anchor_query.expand(
                batch_size,
                total_frames,
                num_slots,
                slot_dim,
            )
        )

    def prepare_input(
        self,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, history_frames, num_slots, slot_dim = history.shape
        if (history_frames, num_slots, slot_dim) != (self.history_frames, self.num_slots, self.slot_dim):
            raise ValueError(
                "history shape does not match the configured predictor: "
                f"received {tuple(history.shape)}, expected "
                f"(*, {self.history_frames}, {self.num_slots}, {self.slot_dim})"
            )

        prepared = self._query_grid(history, self.total_frames, self.time_pos_embed)
        # Preserve the anchor and subsequent history as separate assignments to
        # retain the recorded positional-embedding gradient accumulation order.
        prepared[:, 0] = history[:, 0] + self.time_pos_embed[:, 0]
        if history_frames > 1:
            history_positions = self.time_pos_embed[:, 1:history_frames].expand(
                batch_size, history_frames - 1, num_slots, slot_dim
            )
            prepared[:, 1:history_frames] = history[:, 1:] + history_positions
        empty_indices = torch.empty((batch_size, 0), dtype=torch.long, device=history.device)
        return prepared, empty_indices

    def _encode_grid(self, grid: torch.Tensor) -> torch.Tensor:
        batch_size, total_frames, num_slots, _ = grid.shape
        flat = rearrange(grid, "b t s d -> b (t s) d")
        encoded = self.transformer(flat)
        projected = self.to_out(encoded)
        return rearrange(
            projected,
            "b (t s) d -> b t s d",
            t=total_frames,
            s=num_slots,
        )

    def forward(
        self,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepared, masked_indices = self.prepare_input(history)
        return self._encode_grid(prepared), masked_indices

    @torch.no_grad()
    def inference(self, history: torch.Tensor) -> torch.Tensor:
        batch_size, history_frames, num_slots, slot_dim = history.shape
        total_frames = history_frames + self.pred_frames
        position_embedding = self.time_pos_embed[:, -total_frames:]
        prepared = self._query_grid(
            history,
            total_frames,
            position_embedding,
        )
        prepared[:, :history_frames] = (
            history + position_embedding[:, :history_frames]
        )
        prediction = self._encode_grid(prepared)
        return prediction[:, history_frames:]


class ActionConditionedSlotPredictor(InJEPASlotPredictor):
    """Slot predictor for sequences containing visual, proprioception, and action tokens."""

    def __init__(
        self,
        *args,
        future_action_conditioning: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.future_action_conditioning = future_action_conditioning
