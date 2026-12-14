#!/usr/bin/env python3
"""Load the recorded prefix for the three-state Push-T planning history."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import history as core


CODE_ROOT = Path(os.environ["PUSHT_EVAL_CODE_ROOT"]).resolve()
BASE_WRAPPER = CODE_ROOT / "scripts/pusht/checkpoint_loading.py"


def _load(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _to_numpy(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def build_initial_prefix(dataset, episodes, starts):
    histories: dict[str, list[np.ndarray]] = {"pixels": [], "proprio": [], "step_idx": [], "episode_idx": []}
    past_actions: list[np.ndarray] = []
    rows = []
    for episode, start in zip(episodes, starts):
        episode, start = int(episode), int(start)
        first = max(0, start - 2 * core.SPACING)
        chunk = dataset.load_chunk(episode, first, start + 1)[0]
        steps = _to_numpy(chunk["step_idx"]).astype(np.int64)
        by_step = {int(step): index for index, step in enumerate(steps.tolist())}
        wanted = core.state_history_steps(start)
        indices = [by_step[step] for step in wanted]
        pixels = _to_numpy(chunk["pixels"])[indices]
        if pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError(f"unexpected pixel prefix shape {pixels.shape}")
        histories["pixels"].append(np.transpose(pixels, (0, 2, 3, 1)))
        histories["proprio"].append(_to_numpy(chunk["proprio"])[indices])
        histories["step_idx"].append(np.asarray(wanted, dtype=np.int64))
        histories["episode_idx"].append(np.full(3, episode, dtype=np.int64))
        raw_actions = _to_numpy(chunk["action"])[: start - first]
        blocks = core.left_padded_past_actions(raw_actions)
        past_actions.append(blocks.reshape(10, 2))
        rows.append({
            "episode_id": episode,
            "start_step": start,
            "history_steps": list(wanted),
            "raw_past_action_count": int(raw_actions.shape[0]),
            "pixels_sha256": core.array_sha256(histories["pixels"][-1]),
            "proprio_sha256": core.array_sha256(histories["proprio"][-1]),
            "past_actions_sha256": core.array_sha256(past_actions[-1]),
        })
    return {key: np.stack(value) for key, value in histories.items()}, np.stack(past_actions), rows


def install_prefix_loader(swm):
    original = swm.World.evaluate_from_dataset

    def evaluate_with_prefix(self, dataset, episodes_idx, start_steps, *args, **kwargs):
        prefix, actions, rows = build_initial_prefix(dataset, episodes_idx, start_steps)
        self.policy.set_initial_prefix(prefix, actions, rows)
        result = original(self, dataset, episodes_idx, start_steps, *args, **kwargs)
        audit_path = Path(os.environ["PUSHT_WARM_AUDIT_PATH"])
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "pusht-warm-history-audit-v1",
            "history_conditioned": True,
            "history_size": 3,
            "history_spacing": 5,
            "past_action_blocks": 2,
            **self.policy.warm_audit,
        }
        audit_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result

    swm.World.evaluate_from_dataset = evaluate_with_prefix


def install_torchcodec_dataset_compatibility():
    """Supply the type-only AudioDecoder symbol expected by datasets 4.x."""

    import torchcodec.decoders as decoders

    if not hasattr(decoders, "AudioDecoder"):
        class AudioDecoder:  # pragma: no cover - exercised only in affected compatibility environments
            pass

        decoders.AudioDecoder = AudioDecoder

