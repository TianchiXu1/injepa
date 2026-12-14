"""Token preparation and attention for the Push-T residual predictor."""

from __future__ import annotations

import torch
import torch.nn as nn


HISTORY_FRAMES = 3
VISUAL_SLOTS = 4
RESIDUAL_FRAME_INDEX = HISTORY_FRAMES - 1


class PushTResidualContractError(ValueError):
    """Raised when a Push-T tensor violates the released method contract."""


def clean_prepared_grid(
    model: nn.Module,
    history: torch.Tensor,
) -> torch.Tensor:
    """Build the ordinary predictor grid for a fully visible history."""

    prepared, masked_indices = model.prepare_input(history)
    if masked_indices.numel() != 0:
        raise PushTResidualContractError(
            "the In-JEPA Push-T path requires num_masked_slots=0"
        )
    return prepared


def bitwise_equal(first: torch.Tensor, second: torch.Tensor) -> bool:
    return first.shape == second.shape and torch.equal(first, second)


def run_transformer(
    transformer: nn.Module,
    tokens: torch.Tensor,
    key_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Run full attention while excluding padded auxiliary positions."""

    if key_padding_mask.shape != tokens.shape[:2]:
        raise PushTResidualContractError(
            "key_padding_mask must match the token batch and sequence dimensions"
        )

    # The transformer and any wrapper share the checkpoint layer layout.
    encoder = getattr(transformer, "base", transformer)
    encoded = tokens.float()
    for attention, feed_forward in encoder.layers:
        attended, _ = attention(
            encoded,
            encoded,
            encoded,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        encoded = encoded + attended
        encoded = encoded + feed_forward(encoded)
    return encoder.norm(encoded).to(tokens.dtype)


__all__ = [
    "HISTORY_FRAMES",
    "RESIDUAL_FRAME_INDEX",
    "VISUAL_SLOTS",
    "PushTResidualContractError",
    "bitwise_equal",
    "clean_prepared_grid",
    "run_transformer",
]
