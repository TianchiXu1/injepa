#!/usr/bin/env python3
"""Load the Push-T planning checkpoint with dependency-version compatibility.

The wrapper restores native DINOv2 hidden-state capture when loading a pickled
model under Transformers 5.x and supports predictor calls during an initial
history shorter than the trained three-frame window.

Set ``PUSHT_EVAL_CODE_ROOT`` to the local Push-T code root.  The
same root supplies the evaluator, model classes, and hook-fallback source.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


_CODE_ROOT_ENV = os.environ.get("PUSHT_EVAL_CODE_ROOT")
if not _CODE_ROOT_ENV:
    raise RuntimeError(
        "PUSHT_EVAL_CODE_ROOT must point to the Push-T evaluator code root"
    )
CODE_ROOT = Path(_CODE_ROOT_ENV).resolve()
EVALUATOR_PATH = CODE_ROOT / "scripts" / "pusht" / "rollout_evaluation.py"
ENCODER_PATH = Path(
    os.environ.get(
        "PUSHT_EVAL_ENCODER_FALLBACK",
        str(CODE_ROOT / "src" / "third_party" / "videosaur" / "videosaur" / "modules" / "encoders.py"),
    )
).resolve()


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _install_frame_encoder_fallback() -> None:
    import src.third_party.videosaur.videosaur.modules.encoders as bundled_encoders

    fallback = _load_module("pusht_eval_hook_fallback", ENCODER_PATH)
    bundled_encoders.FrameEncoder.forward = fallback.FrameEncoder.forward
    print("[eval-wrapper] FrameEncoder hook-fallback installed", flush=True)


def _restore_transformers_output_capture_registry(model) -> int:
    """Restore transformers 5.x native output capture for unpickled models.

    Transformers 5.x populates a class registry in ``PreTrainedModel.__init__``.
    ``torch.load`` reconstructs the checkpoint object without calling that
    initializer, so ``output_hidden_states=True`` is otherwise silently ignored.
    Re-registering the model class's own declarative recorder map restores the
    native hook path; it does not replace or recompute any model tensor.
    """

    targets = [
        submodule
        for submodule in model.modules()
        if submodule.__class__.__name__ in {"Dinov2Model", "Dinov2Encoder"}
    ]
    if not targets:
        return 0

    from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

    restored = 0
    for submodule in targets:
        declared = getattr(submodule, "_can_record_outputs", None)
        if not isinstance(declared, dict) or "hidden_states" not in declared:
            raise RuntimeError(
                f"{submodule.__class__.__name__} has no native hidden-state recorder declaration"
            )
        registry_key = str(submodule.__class__)
        registered = _CAN_RECORD_REGISTRY.get(registry_key)
        if registered is None:
            _CAN_RECORD_REGISTRY[registry_key] = declared
            restored += 1
        elif registered != declared:
            raise RuntimeError("Dinov2 native output-capture registry conflicts with model declaration")
    return restored


def _install_dinov2_hidden_state_fix(evaluator_module) -> None:
    original_load = evaluator_module._load_cost_model

    def patched_load(checkpoint_path: str, device: str):
        model = original_load(checkpoint_path, device)
        restored = _restore_transformers_output_capture_registry(model)
        patched = 0
        for submodule in model.modules():
            if submodule.__class__.__name__ == "Dinov2Model" and hasattr(submodule, "config"):
                submodule.config.output_hidden_states = True
                patched += 1
        print(
            "[eval-wrapper] native Dinov2 output capture restored "
            f"for {restored} class registries; output_hidden_states enabled on {patched} modules",
            flush=True,
        )
        return model

    evaluator_module._load_cost_model = patched_load


def _install_short_history_compatibility() -> None:
    from src.slot_predictor import InJEPASlotPredictor
    from src.injepa import pusht_predictor_transfer as transfer

    original_inference = transfer.PushTPredictorTransfer.inference

    def protocol_inference(self, history):
        if history.ndim == 4 and history.shape[1] < self.history_frames:
            return InJEPASlotPredictor.inference(self, history)
        return original_inference(self, history)

    transfer.PushTPredictorTransfer.inference = protocol_inference
    print("[eval-wrapper] short-history inference enabled", flush=True)

