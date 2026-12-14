"""FP32 attention and prediction layers for Push-T."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn


PUSHT_NUMERICAL_BACKEND = {
    "name": "pusht-fp32-math-sdpa",
    "trainer_precision": "32-true",
    "outer_precision": "32-true",
    "fp32_scope": (
        "complete predictor transformer, prediction head, and prediction MSE/loss"
    ),
    "feed_forward_autocast": False,
    "attention": {
        "need_weights": False,
        "sdpa_backend": "math",
        "flash": False,
        "memory_efficient": False,
        "cudnn": False,
    },
    "parameter_or_state_dict_change": False,
    "grad_scaler": None,
    "applies_to": "the reported Push-T train and inference paths",
}


def local_fp32_transformer_context(tensor: torch.Tensor):
    """Disable autocast for the complete transformer scope on ``tensor``'s device."""

    return (
        torch.autocast(device_type=tensor.device.type, enabled=False)
        if tensor.device.type in {"cpu", "cuda"}
        else nullcontext()
    )


def local_math_sdpa_context(tensor: torch.Tensor):
    """Use the math SDPA backend for CUDA attention."""

    if tensor.device.type != "cuda":
        return nullcontext()
    return torch.backends.cuda.sdp_kernel(
        enable_flash=False,
        enable_math=True,
        enable_mem_efficient=False,
        enable_cudnn=False,
    )


class LocalFP32Transformer(nn.Module):
    """State-dict-compatible replacement for ``SlotTransformer``."""

    def __init__(self, source: nn.Module) -> None:
        super().__init__()
        if not isinstance(getattr(source, "layers", None), nn.ModuleList):
            raise TypeError("source transformer must expose a ModuleList named layers")
        if not isinstance(getattr(source, "norm", None), nn.Module):
            raise TypeError("source transformer must expose a module named norm")
        # Keep the exact registered names and parameter objects.
        self.layers = source.layers
        self.norm = source.norm

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        attention_weights: list[torch.Tensor] = []
        with local_fp32_transformer_context(x), local_math_sdpa_context(x):
            x = x.float()
            for attention, feed_forward in self.layers:
                attended, weights = attention(x, x, x, need_weights=return_attention)
                x = x + attended
                x = x + feed_forward(x)
                if return_attention:
                    attention_weights.append(weights)
            normalized = self.norm(x)
        if return_attention:
            return normalized, attention_weights
        return normalized


class LocalFP32Linear(nn.Linear):
    """State-dict-compatible FP32 wrapper for an existing ``nn.Linear``.

    The source weight and bias are registered directly rather than copied, so
    optimizer identity, initialization, parameter count, and serialized keys
    remain unchanged.
    """

    def __init__(self, source: nn.Linear) -> None:
        if not isinstance(source, nn.Linear):
            raise TypeError("source output head must be nn.Linear")
        nn.Module.__init__(self)
        self.in_features = int(source.in_features)
        self.out_features = int(source.out_features)
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with local_fp32_transformer_context(input):
            return nn.functional.linear(
                input.float(),
                self.weight.float(),
                None if self.bias is None else self.bias.float(),
            )
