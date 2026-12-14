"""Push-T dataset adapter for pre-extracted slot trajectories."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset


def _read_split(path: str | Path, split: str) -> Mapping[Any, np.ndarray]:
    with Path(path).expanduser().open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping) or split not in payload:
        raise ValueError(f"{path} does not contain split {split!r}")
    split_payload = payload[split]
    if not isinstance(split_payload, Mapping):
        raise TypeError(f"{path}:{split} must map episode IDs to arrays")
    return split_payload


def _validate_trajectory_array(
    value: Any,
    *,
    name: str,
    episode_id: Any,
    ndim: int,
) -> np.ndarray:
    """Return a numeric, finite trajectory array with the expected rank."""

    array = np.asarray(value)
    if array.ndim != ndim:
        raise ValueError(
            f"episode {episode_id!r} {name} must have rank {ndim}, "
            f"not shape {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(
            f"episode {episode_id!r} {name} must be numeric, not {array.dtype}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"episode {episode_id!r} {name} contains NaN or infinity")
    return array


class _WindowIndex(Sequence[tuple[Any, int]]):
    """Lazy, deterministic episode/start index for all stride-one windows."""

    def __init__(self, episode_ids: list[Any], window_counts: list[int]) -> None:
        if len(episode_ids) != len(window_counts):
            raise ValueError("episode IDs and window counts differ in length")
        self._episode_ids = tuple(episode_ids)
        cumulative: list[int] = []
        total = 0
        for count in window_counts:
            if count < 0:
                raise ValueError("window counts must be non-negative")
            total += int(count)
            cumulative.append(total)
        self._cumulative = tuple(cumulative)
        self._length = total

    def __len__(self) -> int:
        return self._length

    def __getitem__(
        self, index: int | slice
    ) -> tuple[Any, int] | list[tuple[Any, int]]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(self._length))]
        index = int(index)
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        episode_position = bisect_right(self._cumulative, index)
        previous = 0 if episode_position == 0 else self._cumulative[episode_position - 1]
        return self._episode_ids[episode_position], index - previous


class PushTSlotDataset(Dataset):
    """Create all stride-one H+T windows from Push-T trajectory arrays.

    Actions are grouped into ``frameskip``-sized blocks.  Slots, proprioception,
    and optional state are sampled at the first frame of each block. Action and
    proprioception normalization is fitted separately for each requested split.
    """

    def __init__(
        self,
        *,
        slot_data: Mapping[Any, np.ndarray],
        split: str,
        history_size: int,
        num_preds: int,
        action_dir: str,
        proprio_dir: str,
        state_dir: str | None = None,
        frameskip: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if history_size <= 0 or num_preds <= 0 or frameskip <= 0:
            raise ValueError("history_size, num_preds, and frameskip must be positive")
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        self.slot_data = slot_data
        self.split = split
        self.history_size = int(history_size)
        self.num_preds = int(num_preds)
        self.frameskip = int(frameskip)
        self.n_steps = self.history_size + self.num_preds
        self.seed = int(seed)
        self.action_data = _read_split(action_dir, split)
        self.proprio_data = _read_split(proprio_dir, split)
        self.state_data = None if state_dir is None else _read_split(state_dir, split)

        slot_ids = list(self.slot_data)
        if not slot_ids:
            raise ValueError(f"split {split!r} contains no episodes")
        if set(slot_ids) != set(self.action_data) or set(slot_ids) != set(self.proprio_data):
            raise ValueError("slot/action/proprio episode ID sets differ")
        if self.state_data is not None and set(slot_ids) != set(self.state_data):
            raise ValueError("state episode ID set differs from slot episode IDs")

        raw_window = self.n_steps * self.frameskip
        window_counts: list[int] = []
        expected_features: dict[str, tuple[int, ...]] = {}
        for episode_id in slot_ids:
            arrays = {
                "slot": _validate_trajectory_array(
                    self.slot_data[episode_id],
                    name="slot",
                    episode_id=episode_id,
                    ndim=3,
                ),
                "action": _validate_trajectory_array(
                    self.action_data[episode_id],
                    name="action",
                    episode_id=episode_id,
                    ndim=2,
                ),
                "proprio": _validate_trajectory_array(
                    self.proprio_data[episode_id],
                    name="proprio",
                    episode_id=episode_id,
                    ndim=2,
                ),
            }
            if self.state_data is not None:
                arrays["state"] = _validate_trajectory_array(
                    self.state_data[episode_id],
                    name="state",
                    episode_id=episode_id,
                    ndim=2,
                )
            lengths = {
                name: int(array.shape[0]) for name, array in arrays.items()
            }
            if len(set(lengths.values())) != 1:
                raise ValueError(
                    f"episode {episode_id!r} has inconsistent trajectory lengths: {lengths}"
                )
            for name, array in arrays.items():
                feature_shape = tuple(int(size) for size in array.shape[1:])
                expected = expected_features.setdefault(name, feature_shape)
                if feature_shape != expected:
                    raise ValueError(
                        f"episode {episode_id!r} {name} feature shape "
                        f"{feature_shape} differs from expected {expected}"
                    )
            window_counts.append(max(0, lengths["slot"] - raw_window + 1))
        self.samples = _WindowIndex(slot_ids, window_counts)
        if not self.samples:
            raise ValueError(f"split {split!r} contains no valid windows")

        first_episode = slot_ids[0]
        action_example = np.asarray(self.action_data[first_episode])
        proprio_example = np.asarray(self.proprio_data[first_episode])
        if action_example.ndim < 2 or proprio_example.ndim < 2:
            raise ValueError("action and proprio arrays must include a feature dimension")
        action_feature_dim = int(np.prod(action_example.shape[1:])) * self.frameskip
        proprio_feature_dim = int(np.prod(proprio_example.shape[1:]))
        total_rows = len(self.samples) * self.n_steps
        action_rows = np.empty((total_rows, action_feature_dim), dtype=np.float32)
        proprio_rows = np.empty((total_rows, proprio_feature_dim), dtype=np.float32)

        offsets = np.arange(self.n_steps) * self.frameskip
        raw_offsets = np.arange(raw_window)
        row_cursor = 0
        for episode_id, window_count in zip(slot_ids, window_counts):
            if window_count == 0:
                continue
            starts = np.arange(window_count)
            actions = np.asarray(self.action_data[episode_id])
            proprio = np.asarray(self.proprio_data[episode_id])
            action_block = actions[starts[:, None] + raw_offsets].reshape(
                window_count * self.n_steps, action_feature_dim
            )
            proprio_block = proprio[starts[:, None] + offsets].reshape(
                window_count * self.n_steps, proprio_feature_dim
            )
            next_cursor = row_cursor + window_count * self.n_steps
            action_rows[row_cursor:next_cursor] = action_block
            proprio_rows[row_cursor:next_cursor] = proprio_block
            row_cursor = next_cursor
        if row_cursor != total_rows:
            raise RuntimeError("normalization row accounting drifted")

        # Preserve deterministic row order before computing split statistics.
        action_tensor = torch.from_numpy(action_rows)
        proprio_tensor = torch.from_numpy(proprio_rows)
        self.action_mean = action_tensor.mean(dim=0, keepdim=True)
        self.action_std = action_tensor.std(dim=0, keepdim=True)
        self.proprio_mean = proprio_tensor.mean(dim=0, keepdim=True)
        self.proprio_std = proprio_tensor.std(dim=0, keepdim=True)
        if not all(
            torch.isfinite(value).all()
            for value in (
                self.action_mean,
                self.action_std,
                self.proprio_mean,
                self.proprio_std,
            )
        ):
            raise ValueError("normalization statistics are not finite")
        if (self.action_std == 0).any() or (self.proprio_std == 0).any():
            raise ValueError("normalization encountered a zero-variance channel")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_id, start = self.samples[index]
        raw_window = self.n_steps * self.frameskip
        indices = start + np.arange(self.n_steps) * self.frameskip

        slots = torch.as_tensor(
            np.asarray(self.slot_data[episode_id])[indices], dtype=torch.float32
        )
        action = torch.as_tensor(
            np.asarray(self.action_data[episode_id])[
                start : start + raw_window
            ].reshape(self.n_steps, -1),
            dtype=torch.float32,
        )
        proprio = torch.as_tensor(
            np.asarray(self.proprio_data[episode_id])[indices], dtype=torch.float32
        )
        sample = {
            "pixels_embed": slots,
            "action": (action - self.action_mean) / self.action_std,
            "proprio": (proprio - self.proprio_mean) / self.proprio_std,
        }
        if self.state_data is not None:
            sample["state"] = torch.as_tensor(
                np.asarray(self.state_data[episode_id])[indices], dtype=torch.float32
            )
        return sample
