#!/usr/bin/env python3
"""Run Push-T evaluation with a causal three-state planning history."""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import MethodType

import numpy as np
import torch


CODE_ROOT = Path(os.environ["PUSHT_EVAL_CODE_ROOT"]).resolve()
WARM_ROOT = CODE_ROOT / "experiments" / "pusht_planning"
if str(WARM_ROOT) not in sys.path:
    sys.path.insert(0, str(WARM_ROOT))

import planning_history as warm  # noqa: E402


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def install_model_alignment(evaluator) -> None:
    original_load = evaluator._load_cost_model

    def load_model(path: str, device: str):
        model = original_load(path, device)
        original_context_window = getattr(model, "context_window", None)
        if original_context_window is not None:
            # Use the three-state rolling window defined by the evaluation protocol.
            model.context_window = 3
        original_cost = model.get_cost
        wrote_audit = False

        def warm_cost(self, info_dict, candidates):
            nonlocal wrote_audit
            past = info_dict.pop("__warm_past_action_blocks")
            pixels = info_dict.get("pixels")
            if not torch.is_tensor(pixels) or pixels.ndim < 4 or pixels.shape[2] != 3:
                raise ValueError(f"expected three-state expanded pixels, got {getattr(pixels, 'shape', None)}")
            if tuple(past.shape[2:]) != (2, 10) or tuple(candidates.shape[2:]) != (5, 10):
                raise ValueError(f"warm action alignment mismatch: {past.shape}/{candidates.shape}")
            augmented = torch.cat(
                (past.to(device=candidates.device, dtype=candidates.dtype), candidates),
                dim=2,
            )
            if tuple(augmented.shape[2:]) != (7, 10):
                raise AssertionError("expected two past plus five candidate action blocks")
            if not wrote_audit:
                direct_history_size = getattr(self, "history_size", None)
                predictor = getattr(self, "predictor", None)
                predictor_history = getattr(predictor, "history_frames", None)
                payload = {
                    "schema_version": "pusht-warm-model-audit-v1",
                    "model_class": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
                    "pixels_shape": list(pixels.shape),
                    "past_action_shape": list(past.shape),
                    "candidate_action_shape": list(candidates.shape),
                    "augmented_action_shape": list(augmented.shape),
                    "direct_history_size": direct_history_size,
                    "predictor_history_frames": predictor_history,
                    "original_context_window": original_context_window,
                    "effective_context_window": getattr(self, "context_window", None),
                }
                _write_json_atomic(Path(os.environ["PUSHT_WARM_MODEL_AUDIT_PATH"]), payload)
                wrote_audit = True
            return original_cost(info_dict, augmented)

        model.get_cost = MethodType(warm_cost, model)
        return model

    evaluator._load_cost_model = load_model


def install_warm_policy(swm) -> None:
    """Install causal warm history, including the first early online replan."""

    base_cls = swm.policy.WorldModelPolicy

    class WarmHistoryPolicy(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._prefix = None
            self._prefix_actions = None
            self._obs = {
                key: deque(maxlen=11)
                for key in ("pixels", "proprio", "step_idx", "episode_idx")
            }
            self._executed = deque(maxlen=10)
            self.warm_audit = {"replans": 0, "replan_sources": []}

        def set_initial_prefix(self, prefix, past_actions, rows):
            self._prefix = prefix
            self._prefix_actions = np.asarray(past_actions, dtype=np.float32)
            self.warm_audit["initial_rows"] = rows

        @staticmethod
        def _current(value):
            array = np.asarray(value)
            return array[:, -1].copy() if array.ndim >= 2 and array.shape[1] == 1 else array.copy()

        def _normalized_blocks(self, raw_actions):
            raw = np.asarray(raw_actions, dtype=np.float32)
            if raw.ndim != 3 or raw.shape[1:] != (10, 2):
                raise ValueError(f"raw past actions must be [E,10,2], got {raw.shape}")
            normalized = np.asarray(
                self.process["action"].transform(raw.reshape(-1, 2)), dtype=np.float32
            ).reshape(raw.shape)
            return normalized.reshape(raw.shape[0], 2, 10).astype(np.float32)

        def _online_history(self, prepared):
            observed = len(self._obs["pixels"])
            if observed >= 11:
                return {
                    key: warm.core.select_online_history(list(values))
                    for key, values in self._obs.items()
                    if key in prepared
                }, "actual_online_history"
            if observed < 2:
                raise RuntimeError("early online replan has no new observation")
            # With receding_horizon=5, the first online replan is at t+5.
            # Its exact causal window is [t-5,t,t+5]: the first two values are
            # already in the frozen dataset prefix and the last is observed.
            return {
                key: np.stack(
                    (self._prefix[key][:, 1], self._prefix[key][:, 2], list(values)[-1]),
                    axis=1,
                )
                for key, values in self._obs.items()
                if key in prepared
            }, "actual_online_history_with_causal_prefix"

        def _online_past_actions(self):
            executed = list(self._executed)
            if len(executed) >= 10:
                return np.stack(executed[-10:], axis=1)
            if not executed:
                raise RuntimeError("online replan has no executed action")
            needed = 10 - len(executed)
            prefix_tail = self._prefix_actions[:, -needed:]
            return np.concatenate((prefix_tail, np.stack(executed, axis=1)), axis=1)

        def get_action(self, info_dict, **kwargs):
            if self._prefix is None:
                raise RuntimeError("warm prefix was not initialized")
            current = {key: self._current(info_dict[key]) for key in self._obs if key in info_dict}
            for key, value in current.items():
                self._obs[key].append(value)
            replanning = len(self._action_buffer) == 0
            prepared = {key: deepcopy(value) for key, value in info_dict.items()}
            if replanning:
                if self.warm_audit["replans"] == 0:
                    history = self._prefix
                    raw_past = self._prefix_actions
                    source = "causal_dataset_prefix"
                else:
                    history, source = self._online_history(prepared)
                    raw_past = self._online_past_actions()
                for key, value in history.items():
                    if key in prepared:
                        prepared[key] = value.copy()
                prepared["__warm_past_action_blocks"] = self._normalized_blocks(raw_past)
                self.warm_audit["replans"] += 1
                self.warm_audit["replan_sources"].append(source)
            action = super().get_action(prepared, **kwargs)
            self._executed.append(np.asarray(action, dtype=np.float32).copy())
            return action

    swm.policy.WorldModelPolicy = WarmHistoryPolicy


def main() -> None:
    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    base = warm._load("pusht_checkpoint_loading", warm.BASE_WRAPPER)
    evaluator = base._load_module("pusht_rollout_evaluation", base.EVALUATOR_PATH)
    base._install_frame_encoder_fallback()
    base._install_dinov2_hidden_state_fix(evaluator)
    base._install_short_history_compatibility()
    warm.install_torchcodec_dataset_compatibility()
    import stable_worldmodel as swm

    install_warm_policy(swm)
    warm.install_prefix_loader(swm)
    install_model_alignment(evaluator)
    evaluator.main()


if __name__ == "__main__":
    main()
