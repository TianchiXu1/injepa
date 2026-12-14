"""Train In-JEPA with mixed inertial residual tokens and complete observed history."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from clevrer_inertial_residual import (
    InertialResidualError,
    NormalizationStats,
    ResidualTokenSelector,
    residual_from_history,
)
from src.slot_predictor import InJEPASlotPredictor


PLACEMENT_TOKEN_CONCAT = "token_concat"
MIXER_LEARNED_QKV = "learned_qkv"

LEARNED_QKV_SLOT_DIM = 128
LEARNED_QKV_PARAMETER_COUNT = 3 * LEARNED_QKV_SLOT_DIM * LEARNED_QKV_SLOT_DIM


class ResidualTokenMixer(nn.Module):
    """Mix normalized residual tokens across the object slots."""

    def __init__(self, *, slot_dim: int) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        if self.slot_dim != LEARNED_QKV_SLOT_DIM:
            raise InertialResidualError(
                f"Residual mixing requires {LEARNED_QKV_SLOT_DIM}-dimensional slots; "
                f"got {self.slot_dim}"
            )
        self.to_q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_k = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_v = nn.Linear(self.slot_dim, self.slot_dim, bias=False)

    def forward(self, normalized_residual: torch.Tensor) -> torch.Tensor:
        if normalized_residual.ndim != 3 or normalized_residual.shape[-1] != self.slot_dim:
            raise InertialResidualError(
                "normalized residual must be (B,S,D) with the configured D; got "
                f"{tuple(normalized_residual.shape)}"
            )
        residual_unit = F.normalize(normalized_residual, p=2, dim=-1, eps=1e-6)
        query = self.to_q(residual_unit)
        key = self.to_k(residual_unit)
        value = self.to_v(residual_unit)
        logits = torch.matmul(query, key.transpose(1, 2)) / math.sqrt(float(self.slot_dim))
        return torch.matmul(torch.softmax(logits, dim=-1), value)


def _transformer_with_key_padding_mask(
    transformer: nn.Module,
    tokens: torch.Tensor,
    key_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the existing base predictor transformer while excluding inactive aux K/Vs.

    ``nn.MultiheadAttention.key_padding_mask`` masks keys and values.  Masked
    aux query outputs are discarded, so inactive positions have no path into
    any retained base predictor output at any transformer layer.
    """

    if key_padding_mask.dtype != torch.bool:
        raise InertialResidualError("key_padding_mask must be boolean")
    if tuple(key_padding_mask.shape) != tuple(tokens.shape[:2]):
        raise InertialResidualError(
            "key_padding_mask must match (B,L); got "
            f"mask={tuple(key_padding_mask.shape)} tokens={tuple(tokens.shape)}"
        )
    output = tokens
    for attention, feed_forward in transformer.layers:
        attended, _ = attention(
            output,
            output,
            output,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        output = output + attended
        output = output + feed_forward(output)
    return transformer.norm(output)


def forward_predictor_with_aux_tokens(
    model: InJEPASlotPredictor,
    prepared_grid: torch.Tensor,
    aux_tokens: torch.Tensor,
    selected_mask: torch.Tensor,
) -> torch.Tensor:
    """Append one fixed position per object slot and return only the base predictor grid outputs."""

    if int(model.num_masked_slots) != 0:
        raise InertialResidualError("token_concat is defined only for clean base predictor mask=0")
    if prepared_grid.ndim != 4 or aux_tokens.ndim != 3 or selected_mask.ndim != 2:
        raise InertialResidualError("expected grid (B,T,S,D), aux (B,S,D), mask (B,S)")
    batch_size, total_frames, num_slots, slot_dim = prepared_grid.shape
    if tuple(aux_tokens.shape) != (batch_size, num_slots, slot_dim):
        raise InertialResidualError("aux tokens must provide one fixed position per object slot")
    if tuple(selected_mask.shape) != (batch_size, num_slots):
        raise InertialResidualError("selected mask must match the auxiliary token positions")

    base_length = total_frames * num_slots
    base_tokens = prepared_grid.reshape(batch_size, base_length, slot_dim)
    sequence = torch.cat([base_tokens, aux_tokens], dim=1)
    key_padding_mask = torch.cat(
        [
            torch.zeros(
                batch_size,
                base_length,
                dtype=torch.bool,
                device=prepared_grid.device,
            ),
            ~selected_mask,
        ],
        dim=1,
    )
    output = _transformer_with_key_padding_mask(
        model.transformer,
        sequence,
        key_padding_mask,
    )
    base_output = output[:, :base_length].reshape(
        batch_size, total_frames, num_slots, slot_dim
    )
    return model.to_out(base_output)


@dataclass(frozen=True)
class ResidualTrainingAudit:
    placement: str
    mixer: str
    counts: torch.Tensor
    selected_mask: torch.Tensor
    normalized_residual: torch.Tensor | None
    mixed_residual: torch.Tensor | None
    aux_tokens: torch.Tensor | None
    key_padding_mask: torch.Tensor | None
    transformer_sequence_length: int


class InertialResidualTrainingAdapter(nn.Module):
    """Mix and append selected residual tokens during predictor training."""

    def __init__(
        self,
        *,
        stats: NormalizationStats,
        selector: ResidualTokenSelector,
        slot_dim: int,
    ) -> None:
        super().__init__()
        if int(slot_dim) != int(stats.slot_dim):
            raise InertialResidualError(
                f"predictor slot_dim={slot_dim} disagrees with stats slot_dim={stats.slot_dim}"
            )
        if selector.eligible_slot_ids != stats.eligible_slot_ids:
            raise InertialResidualError("selector and normalization eligibility differ")
        self.stats = stats
        self.selector = selector
        self.placement = PLACEMENT_TOKEN_CONCAT
        self.mixer_name = MIXER_LEARNED_QKV
        self.slot_dim = int(slot_dim)
        self.mixer = ResidualTokenMixer(slot_dim=self.slot_dim)

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def metadata(self) -> dict[str, object]:
        return {
            "aux_positions": self.stats.num_slots,
            "aux_unselected_policy": "boolean_key_padding_mask_excluded_from_keys_and_values",
            "inference_corruption": False,
            "learned_qkv_bias": False,
            "max_k": self.selector.max_k,
            "mixer": self.mixer_name,
            "mixer_trainable_parameter_count": self.trainable_parameter_count,
            "placement": self.placement,
            "selected_count_distribution": f"Uniform{{0..{self.selector.max_k}}}",
            "type_embedding": False,
        }

    def _normalized_residual(self, history: torch.Tensor) -> torch.Tensor:
        residual, _ = residual_from_history(history.float())
        median = self.stats.median.to(history.device, torch.float32).view(1, 1, -1)
        mad = self.stats.mad.to(history.device, torch.float32).view(1, 1, -1)
        normalized = (residual - median) / (mad + float(self.stats.epsilon))
        return normalized.to(dtype=history.dtype)

    def _empty_audit(
        self,
        *,
        counts: torch.Tensor,
        selected_mask: torch.Tensor,
        sequence_length: int,
    ) -> ResidualTrainingAudit:
        return ResidualTrainingAudit(
            placement=self.placement,
            mixer=self.mixer_name,
            counts=counts.detach(),
            selected_mask=selected_mask.detach(),
            normalized_residual=None,
            mixed_residual=None,
            aux_tokens=None,
            key_padding_mask=None,
            transformer_sequence_length=int(sequence_length),
        )

    def forward_training(
        self,
        model: InJEPASlotPredictor,
        history: torch.Tensor,
        sample_uids: Sequence[str],
        *,
        epoch: int,
    ) -> tuple[torch.Tensor, torch.Tensor, ResidualTrainingAudit]:
        """Predict from the full history and the selected residual tokens."""

        if int(model.num_masked_slots) != 0:
            raise InertialResidualError(
                "residual-token training requires num_masked_slots=0"
            )
        if history.ndim != 4 or history.shape[1] != self.stats.history_frames:
            raise InertialResidualError(
                f"history must be (B,{self.stats.history_frames},S,D), got {tuple(history.shape)}"
            )
        batch_size, _, num_slots, slot_dim = history.shape
        if num_slots != self.stats.num_slots or slot_dim != self.slot_dim:
            raise InertialResidualError(
                "history shape disagrees with the residual-token configuration"
            )
        if len(sample_uids) != batch_size:
            raise InertialResidualError("sample UID count differs from batch size")
        base_length = int(model.total_frames) * int(num_slots)

        selection = self.selector.select(
            sample_uids,
            epoch=epoch,
            num_slots=num_slots,
            device=history.device,
        )
        # Exact clean shortcut.  This also keeps learned QKV completely out of
        # a global K=0 batch and makes the no-selection contract bitwise.
        if not bool(selection.selected_mask.any()):
            output, mask_indices = model(history)
            return output, mask_indices, self._empty_audit(
                counts=selection.counts,
                selected_mask=selection.selected_mask,
                sequence_length=base_length,
            )

        normalized_residual = self._normalized_residual(history)
        mixed_residual = self.mixer(normalized_residual)

        final_history_time_position = model.time_pos_embed[
            :, self.stats.history_frames - 1, :, :
        ].expand(batch_size, num_slots, slot_dim)
        active_aux = mixed_residual + final_history_time_position
        aux_tokens = torch.where(
            selection.selected_mask.unsqueeze(-1),
            active_aux,
            torch.zeros_like(active_aux),
        )
        active_rows = selection.selected_mask.any(dim=1)
        active_indices = torch.nonzero(active_rows, as_tuple=False).flatten()
        clean_indices = torch.nonzero(~active_rows, as_tuple=False).flatten()
        active_history = history.index_select(0, active_indices)
        prepared_active, active_mask_indices = model.prepare_input(active_history)
        active_output = forward_predictor_with_aux_tokens(
            model,
            prepared_active,
            aux_tokens.index_select(0, active_indices),
            selection.selected_mask.index_select(0, active_indices),
        )
        if active_mask_indices.numel() != 0:
            raise InertialResidualError("clean base predictor unexpectedly returned masked slots")
        if clean_indices.numel() > 0:
            # A K=0 sample takes the literal clean base predictor path even when another
            # sample in the same batch has active aux tokens.  Concatenate the
            # two differentiable outputs and restore original batch order.
            clean_output, clean_mask_indices = model(
                history.index_select(0, clean_indices)
            )
            if clean_mask_indices.numel() != 0:
                raise InertialResidualError("clean base predictor unexpectedly returned masked slots")
            grouped_indices = torch.cat([active_indices, clean_indices], dim=0)
            grouped_output = torch.cat([active_output, clean_output], dim=0)
            output = grouped_output.index_select(0, torch.argsort(grouped_indices))
        else:
            output = active_output
        mask_indices = torch.empty(
            batch_size,
            0,
            dtype=torch.long,
            device=history.device,
        )
        key_padding_mask = torch.cat(
            [
                torch.zeros(
                    batch_size,
                    base_length,
                    dtype=torch.bool,
                    device=history.device,
                ),
                ~selection.selected_mask,
            ],
            dim=1,
        )
        audit = ResidualTrainingAudit(
            placement=self.placement,
            mixer=self.mixer_name,
            counts=selection.counts.detach(),
            selected_mask=selection.selected_mask.detach(),
            normalized_residual=normalized_residual.detach(),
            mixed_residual=mixed_residual.detach(),
            aux_tokens=aux_tokens.detach(),
            key_padding_mask=key_padding_mask.detach(),
            transformer_sequence_length=base_length + num_slots,
        )
        return output, mask_indices, audit
