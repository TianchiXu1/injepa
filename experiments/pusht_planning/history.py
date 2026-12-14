"""Pure contracts for causal three-state Push-T planning history."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

import numpy as np


HISTORY = 3
SPACING = 5
ACTION_BLOCK = 5
PRIMITIVE_ACTION_DIM = 2


def state_history_steps(start_step: int) -> tuple[int, int, int]:
    start = int(start_step)
    if start < 0:
        raise ValueError("start_step must be non-negative")
    return (max(0, start - 2 * SPACING), max(0, start - SPACING), start)


def left_padded_past_actions(actions: np.ndarray) -> np.ndarray:
    """Return the last ten causal primitive actions as two flattened blocks."""

    value = np.asarray(actions, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != PRIMITIVE_ACTION_DIM:
        raise ValueError(f"actions must have shape [T,{PRIMITIVE_ACTION_DIM}], got {value.shape}")
    if value.shape[0] > 2 * ACTION_BLOCK:
        value = value[-2 * ACTION_BLOCK :]
    padded = np.zeros((2 * ACTION_BLOCK, PRIMITIVE_ACTION_DIM), dtype=np.float32)
    if value.shape[0]:
        padded[-value.shape[0] :] = value
    return padded.reshape(2, ACTION_BLOCK * PRIMITIVE_ACTION_DIM)


def select_online_history(samples: Sequence[np.ndarray]) -> np.ndarray:
    if len(samples) < 2 * SPACING + 1:
        raise ValueError("online history needs at least eleven consecutive observations")
    selected = [samples[-2 * SPACING - 1], samples[-SPACING - 1], samples[-1]]
    return np.stack(selected, axis=1)


def augment_actions(past_blocks: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    past = np.asarray(past_blocks)
    future = np.asarray(candidates)
    if past.ndim != 4 or future.ndim != 4:
        raise ValueError("past and candidates must be [B,N,T,D]")
    if past.shape[:2] != future.shape[:2] or past.shape[2:] != (2, 10) or future.shape[2:] != (5, 10):
        raise ValueError(f"unexpected action shapes: past={past.shape}, future={future.shape}")
    return np.concatenate((past, future), axis=2)


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()
