#!/usr/bin/env python3
"""Train In-JEPA on frozen MOVi-C object slots.

The training uses seed 42, one-step prediction, a deterministic window order,
and 20,520 optimizer updates. The residual mixer processes sampled training inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import pickle
import shlex
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from clevrer_inertial_residual import (
    NormalizationStats,
    ResidualTokenSelector,
    eligible_residual_slots,
    sha256_file,
)
from inertial_residual_tokens import (
    LEARNED_QKV_PARAMETER_COUNT,
    InertialResidualTrainingAdapter,
)
from src.slot_predictor import InJEPASlotPredictor
from src.train.clevrer_training import (
    ClevrerWindowDataset,
    _append_jsonl,
    _assert_single_process,
    _canonical_json_sha256,
    _code_manifest,
    _git_commit,
    _make_train_loader,
    _make_val_loader,
    _write_json,
    build_base_predictor,
    normalize_requested_device,
    set_seed_everything,
    validate_clean_predictor,
)
from src.train.train_clevrer import (
    _configure_sdpa_backend,
    _save_predictor_checkpoint,
)
TRAINER_VERSION = "injepa-movic-training"
BASE_PARAMETER_COUNT = 3_591_040
BASE_STATE_KEY_COUNT = 68
EXPECTED_TRAIN_WINDOWS = 165_529
EXPECTED_VAL_WINDOWS = 4_250
EXPECTED_STEPS_PER_EPOCH = 646
EXPECTED_TOTAL_STEPS = 20_520
MOVIC_TRAINING_DEFAULTS = {
    "history_frames": 7,
    "pred_frames": 1,
    "frameskip": 1,
    "num_slots": 11,
    "slot_dim": 128,
    "num_masked_slots": 0,
    "depth": 6,
    "heads": 16,
    "dim_head": 64,
    "mlp_dim": 2048,
    "dropout": 0.1,
    "batch_size": 256,
    "predictor_lr": 5e-4,
    "precision": "fp32_manual_loop",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot-pkl", required=True)
    parser.add_argument("--normalization-stats", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(**MOVIC_TRAINING_DEFAULTS, seed=42, max_k=4)
    return parser


def build_injepa_adapter(
    args: argparse.Namespace,
    stats: NormalizationStats,
) -> InertialResidualTrainingAdapter:
    selector = ResidualTokenSelector(
        seed=int(args.seed),
        eligible_slot_ids=stats.eligible_slot_ids,
        max_k=int(args.max_k),
    )
    adapter = InertialResidualTrainingAdapter(
        stats=stats,
        selector=selector,
        slot_dim=int(args.slot_dim),
    )
    if adapter.trainable_parameter_count != LEARNED_QKV_PARAMETER_COUNT:
        raise RuntimeError(
            f"In-JEPA mixer has {adapter.trainable_parameter_count} parameters, "
            f"expected {LEARNED_QKV_PARAMETER_COUNT}"
        )
    return adapter


def validate_window_and_step_counts(
    train_windows: int,
    val_windows: int,
    steps_per_epoch: int,
) -> None:
    expected = EXPECTED_TRAIN_WINDOWS, EXPECTED_VAL_WINDOWS, EXPECTED_STEPS_PER_EPOCH
    actual = (int(train_windows), int(val_windows), int(steps_per_epoch))
    if actual != expected:
        raise RuntimeError(
            f"unexpected training window or batch counts: {actual} != {expected}"
        )


def _state_dict_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_injepa_adapter(
    path: Path,
    *,
    adapter: InertialResidualTrainingAdapter,
    stats_sha256: str,
    predictor_sha256: str,
    train_manifest_sha256: str,
    global_step: int,
) -> None:
    state = adapter.state_dict()
    if set(state) != {"mixer.to_q.weight", "mixer.to_k.weight", "mixer.to_v.weight"}:
        raise RuntimeError(f"unexpected In-JEPA adapter state keys: {sorted(state)}")
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise FloatingPointError("non-finite In-JEPA adapter state")
    _atomic_torch_save(
        path,
        {
            "global_step": int(global_step),
            "predictor_sha256": str(predictor_sha256),
            "stats_sha256": str(stats_sha256),
            "train_manifest_sha256": str(train_manifest_sha256),
            "trainer_version": TRAINER_VERSION,
            "variant_metadata": adapter.metadata(),
            "variant_state_dict": state,
        },
    )


def load_injepa_adapter(
    path: Path,
    *,
    args: argparse.Namespace,
    stats: NormalizationStats,
    expected_stats_sha256: str,
    expected_predictor_sha256: str,
    device: torch.device,
) -> tuple[InertialResidualTrainingAdapter, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("stats_sha256") != expected_stats_sha256:
        raise RuntimeError("In-JEPA adapter stats hash mismatch")
    if payload.get("predictor_sha256") != expected_predictor_sha256:
        raise RuntimeError("In-JEPA adapter predictor hash mismatch")
    adapter = build_injepa_adapter(args, stats)
    if payload.get("variant_metadata") != adapter.metadata():
        raise RuntimeError("In-JEPA adapter metadata mismatch")
    result = adapter.load_state_dict(payload["variant_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("strict In-JEPA adapter reload failed")
    if not all(torch.isfinite(value).all() for value in adapter.state_dict().values()):
        raise FloatingPointError("reloaded In-JEPA adapter is non-finite")
    return adapter.eval().to(device), payload


def load_clean_predictor(path: Path, device: torch.device) -> InJEPASlotPredictor:
    """Load a clean predictor checkpoint and validate all tensors."""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("predictor_type") != "clean":
        raise RuntimeError("final predictor is not a clean checkpoint envelope")
    saved = payload["args"]
    model = InJEPASlotPredictor(
        num_slots=int(saved["num_slots"]),
        slot_dim=int(saved["slot_dim"]),
        history_frames=int(saved["context_frames"]),
        pred_frames=int(saved["pred"]),
        num_masked_slots=int(saved["num_masked_slots"]),
        seed=int(saved["seed"]),
        depth=int(saved["depth"]),
        heads=int(saved["heads"]),
        dim_head=int(saved["dim_head"]),
        mlp_dim=int(saved["mlp_dim"]),
        dropout=float(saved["dropout"]),
    )
    result = model.load_state_dict(payload["state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("strict clean predictor reload failed")
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise FloatingPointError("reloaded predictor is non-finite")
    return model.eval().to(device)


@torch.inference_mode()
def _check_predictor_rollout(model: torch.nn.Module, history: torch.Tensor, steps: int = 2) -> float:
    current = history
    errors = []
    for _ in range(steps):
        prediction = model.inference(current)[:, 0]
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("non-finite rollout from the reloaded predictor")
        errors.append(float(prediction.square().mean()))
        current = torch.cat([current[:, 1:], prediction[:, None]], dim=1)
    return float(sum(errors) / len(errors))


def future_prediction_slice(prediction: torch.Tensor, history_frames: int) -> torch.Tensor:
    """Select the next-state prediction after the input history."""

    history_frames = int(history_frames)
    if prediction.ndim != 4 or prediction.shape[1] != history_frames + 1:
        raise RuntimeError(
            "predictor output must have exactly H+1 temporal positions; got "
            f"{tuple(prediction.shape)} for H={history_frames}"
        )
    return prediction[:, history_frames : history_frames + 1]


def main() -> None:
    args = _build_parser().parse_args()
    _assert_single_process()

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite run root: {output_dir}")
    (output_dir / "logs").mkdir(parents=True)
    (output_dir / "checkpoints").mkdir()

    determinism = set_seed_everything(int(args.seed))
    device = normalize_requested_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    sdpa_backend = _configure_sdpa_backend()

    slot_pkl = Path(args.slot_pkl).resolve()
    stats_path = Path(args.normalization_stats).resolve()
    stats = NormalizationStats.from_json(stats_path)
    slot_sha256 = sha256_file(slot_pkl)
    stats_sha256 = sha256_file(stats_path)
    if stats.source_slot_pkl_sha256 != slot_sha256:
        raise RuntimeError("normalization stats and slot pkl hashes differ")
    if (
        stats.history_frames != int(args.history_frames)
        or stats.frameskip != 1
        or stats.num_slots != 11
        or stats.slot_dim != 128
    ):
        raise RuntimeError("normalization stats violate the MOVi-C shape contract")
    if stats.eligible_slot_ids != eligible_residual_slots(11):
        raise RuntimeError("normalization eligibility differs from clean base predictor")

    with slot_pkl.open("rb") as handle:
        slots = pickle.load(handle)
    train_set = ClevrerWindowDataset(
        slots["train"],
        history_frames=int(args.history_frames),
        pred_frames=1,
        frameskip=1,
    )
    val_set = ClevrerWindowDataset(
        slots["val"],
        history_frames=int(args.history_frames),
        pred_frames=1,
        frameskip=1,
    )

    if train_set.sample_uid_sha256 != stats.sample_uid_sha256:
        raise RuntimeError("normalization stats were not fit on the exact one-step manifest")

    model = build_base_predictor(args).to(device)
    adapter = build_injepa_adapter(args, stats).to(device)
    base_initialization_sha256 = _state_dict_sha256(model)
    base_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if (
        base_parameter_count != BASE_PARAMETER_COUNT or len(model.state_dict()) != BASE_STATE_KEY_COUNT
    ):
        raise RuntimeError(
            f"base capacity mismatch: {base_parameter_count}/{len(model.state_dict())}"
        )
    trainable = [*model.parameters(), *adapter.parameters()]
    optimizer = torch.optim.AdamW(trainable, lr=float(args.predictor_lr))

    immutable = {
        "algorithm": "movic_injepa_training",
        "method": "injepa",
        "checkpoint_selection": "final_update_20520_only",
        "training": {field: getattr(args, field) for field in MOVIC_TRAINING_DEFAULTS},
        "max_k": int(args.max_k),
        "normalization_stats_sha256": stats_sha256,
        "optimizer": {"class": "AdamW", "lr": float(args.predictor_lr)},
        "schedule": "none",
        "seed": int(args.seed),
        "slot_pkl_sha256": slot_sha256,
        "train_manifest_sha256": train_set.sample_uid_sha256,
        "trainer_version": TRAINER_VERSION,
        "adapter": adapter.metadata(),
    }
    config_sha256 = _canonical_json_sha256(immutable)
    source_paths = [
        Path(__file__),
        Path(inspect.getfile(ClevrerWindowDataset)).resolve(),
        Path(inspect.getfile(InJEPASlotPredictor)).resolve(),
        Path(inspect.getfile(InertialResidualTrainingAdapter)).resolve(),
    ]
    code_sha256, code_sources = _code_manifest(tuple(source_paths))
    _write_json(
        output_dir / "config.json",
        {
            "config_sha256": config_sha256,
            "immutable": immutable,
            "invocation": {
                "argv": list(sys.argv),
                "command": shlex.join([sys.executable, *sys.argv]),
                "device_resolved": str(device),
            },
        },
    )
    run_record: dict[str, Any] = {
        "method": "injepa",
        "base_initialization_sha256": base_initialization_sha256,
        "capacity": {
            "base_parameters": base_parameter_count,
            "base_state_keys": len(model.state_dict()),
            "mixer_parameters": adapter.trainable_parameter_count,
        },
        "code": {
            "manifest_sha256": code_sha256,
            "sources": code_sources,
            "git_commit": _git_commit(),
            "trainer_sha256": sha256_file(__file__),
        },
        "config_sha256": config_sha256,
        "determinism": determinism,
        "numerical_backend": sdpa_backend,
        "normalization_stats": {"path": str(stats_path), "sha256": stats_sha256},
        "run_status": "running",
        "seed": int(args.seed),
        "slot_pkl": {"path": str(slot_pkl), "sha256": slot_sha256},
        "train_manifest_sha256": train_set.sample_uid_sha256,
        "train_windows": len(train_set),
        "val_windows": len(val_set),
        "trainer_version": TRAINER_VERSION,
    }
    _write_json(output_dir / "run_record.json", run_record)

    val_loader = _make_val_loader(
        val_set,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
    )
    target_steps = EXPECTED_TOTAL_STEPS
    global_step = 0
    sampler_hashes: list[str] = []
    epoch = 0
    while global_step < target_steps:
        train_loader, sampler = _make_train_loader(
            train_set,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            seed=int(args.seed),
            epoch=epoch,
        )
        if len(train_loader) == 0:
            raise ValueError("training requires at least one full batch")
        if epoch == 0:
            validate_window_and_step_counts(len(train_set), len(val_set), len(train_loader))
        sampler_hashes.append(sampler.order_sha256)
        model.train()
        adapter.train()
        loss_sum = 0.0
        batches = 0
        selection_histogram = {str(k): 0 for k in range(5)}
        for batch in train_loader:
            embed = batch["embed"].to(device, non_blocking=True)
            history = embed[:, : int(args.history_frames)]
            target = embed[:, int(args.history_frames) : int(args.history_frames) + 1]
            prediction, mask_indices, audit = adapter.forward_training(
                model, history, batch["sample_uid"], epoch=epoch
            )
            if mask_indices.numel() != 0:
                raise RuntimeError("In-JEPA unexpectedly removed observed slots")
            future = future_prediction_slice(prediction, int(args.history_frames))
            loss = F.mse_loss(future, target.detach())
            for value in audit.counts.detach().cpu().tolist():
                selection_histogram[str(int(value))] += 1
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch={epoch} step={global_step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            named = list(model.named_parameters())
            named.extend((f"mixer.{name}", value) for name, value in adapter.named_parameters())
            for name, parameter in named:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"non-finite gradient for {name}")
            optimizer.step()
            global_step += 1
            loss_value = loss.item()
            loss_sum += loss_value
            batches += 1
            if global_step == 1 or global_step % 100 == 0:
                _append_jsonl(
                    output_dir / "logs" / "metrics.jsonl",
                    {
                        "method": "injepa",
                        "epoch": epoch,
                        "global_step": global_step,
                        "loss": loss_value,
                        "selector_histogram_so_far": selection_histogram,
                    },
                )
            if global_step >= target_steps:
                break
        val_loss = validate_clean_predictor(
            model,
            val_loader,
            device=device,
            history_frames=int(args.history_frames),
            pred_frames=1,
        )
        if not torch.isfinite(torch.tensor(val_loss)):
            raise FloatingPointError("non-finite clean validation loss")
        _append_jsonl(
            output_dir / "logs" / "metrics.jsonl",
            {
                "method": "injepa",
                "epoch": epoch,
                "global_step": global_step,
                "sampler_order_sha256": sampler.order_sha256,
                "selector_histogram": selection_histogram,
                "train_loss_future": loss_sum / batches,
                "val_loss_clean_one_step": float(val_loss),
            },
        )
        epoch += 1

    if global_step != EXPECTED_TOTAL_STEPS:
        raise RuntimeError(f"training ended at {global_step} steps, expected {EXPECTED_TOTAL_STEPS}")
    predictor_path = output_dir / "checkpoints" / "predictor.ckpt"
    _save_predictor_checkpoint(path=predictor_path, model=model, args=args)
    predictor_sha256 = sha256_file(predictor_path)
    reloaded = load_clean_predictor(predictor_path, device)
    first_val = next(iter(val_loader))["embed"].to(device)[:, : int(args.history_frames)]
    checkpoint_rollout_mean_square = _check_predictor_rollout(reloaded, first_val[: min(2, len(first_val))])

    mixer_path = output_dir / "checkpoints" / "mixer.pt"
    save_injepa_adapter(
        mixer_path,
        adapter=adapter,
        stats_sha256=stats_sha256,
        predictor_sha256=predictor_sha256,
        train_manifest_sha256=train_set.sample_uid_sha256,
        global_step=global_step,
    )
    _, mixer_payload = load_injepa_adapter(
        mixer_path,
        args=args,
        stats=stats,
        expected_stats_sha256=stats_sha256,
        expected_predictor_sha256=predictor_sha256,
        device=device,
    )
    mixer_record = {
        "path": str(mixer_path),
        "sha256": sha256_file(mixer_path),
        "state_keys": len(mixer_payload["variant_state_dict"]),
    }

    run_record.update(
        {
            "final_predictor": {"path": str(predictor_path), "sha256": predictor_sha256},
            "mixer": mixer_record,
            "global_step": global_step,
            "effective_epoch_count": epoch,
            "run_status": "completed",
            "sampler_order_sha256_by_epoch": sampler_hashes,
            "checkpoint_rollout_mean_square": checkpoint_rollout_mean_square,
        }
    )
    _write_json(output_dir / "run_record.json", run_record)
    _write_json(
        output_dir / "training_complete.json",
        {
            "method": "injepa",
            "global_step": global_step,
            "predictor_sha256": predictor_sha256,
            "adapter": mixer_record,
        },
    )
    print(json.dumps(run_record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
