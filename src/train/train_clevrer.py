#!/usr/bin/env python3
"""Train the CLEVRER In-JEPA predictor.

The implementation shares deterministic data loading and clean-validation
helpers with the other benchmark trainers. Residual-mixer state is stored in
resume checkpoints, while the final rollout checkpoint contains the predictor
used at clean inference.
"""

from __future__ import annotations

import argparse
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
    SELECTOR_VERSION,
    ResidualTokenSelector,
    eligible_residual_slots,
    sample_uid_manifest_sha256,
    sha256_file,
)
from inertial_residual_tokens import (
    LEARNED_QKV_PARAMETER_COUNT,
    InertialResidualTrainingAdapter,
)
from src.slot_predictor import InJEPASlotPredictor
from src.train.clevrer_training import (
    CLEVRER_TRAINING_CONFIG,
    ClevrerWindowDataset,
    _append_jsonl,
    _assert_single_process,
    _canonical_json_sha256,
    _capture_rng_state,
    _make_train_loader,
    _make_val_loader,
    _model_args,
    _restore_rng_state,
    _save_verified_resume_checkpoint,
    _write_json,
    build_base_predictor,
    normalize_requested_device,
    set_seed_everything,
    validate_clean_predictor,
)


TRAINER_VERSION = "injepa-clevrer-training"
BASE_PARAMETER_COUNT = 3_592_064
BASE_STATE_KEY_COUNT = 68
CLEVRER_TRAINING_WINDOWS = 970_000


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-pkl", required=True)
    parser.add_argument("--normalization-stats", required=True)
    parser.add_argument("--train-window-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.set_defaults(**CLEVRER_TRAINING_CONFIG, seed=42, max_k=4, expected_train_windows=19058)
    return parser


def _configure_sdpa_backend() -> dict[str, object]:
    """Use the math attention backend for the published FP32 training recipe."""

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return {"requested": "math"}


def _immutable_config_payload(
    args: argparse.Namespace,
    *,
    stats_sha256: str,
    slot_pkl_sha256: str,
    train_manifest_sha256: str,
    selector: ResidualTokenSelector,
    residual_tokens: InertialResidualTrainingAdapter,
) -> dict[str, Any]:
    return {
        "algorithm": "inertial_residual_token_training",
        "checkpoint_selection": "final_epoch_30_only",
        "predictor_config": {
            key: getattr(args, key)
            for key in (
                "history_frames",
                "pred_frames",
                "frameskip",
                "num_slots",
                "slot_dim",
                "num_masked_slots",
                "depth",
                "heads",
                "dim_head",
                "mlp_dim",
                "dropout",
                "batch_size",
                "max_epochs",
                "predictor_lr",
                "expected_total_steps",
                "precision",
            )
        },
        "normalization_stats_sha256": stats_sha256,
        "numerical_backend": {
            "sdpa": "math",
            "scope": "implementation_only_same_fp32_attention_definition",
        },
        "optimizer": {
            "class": "AdamW",
            "lr": float(args.predictor_lr),
            "parameter_sets": ["base_predictor", "residual_mixer"],
        },
        "schedule": "none",
        "seed": int(args.seed),
        "selector": {
            "count_mapping": (
                f"BLAKE2b-64 rejection sampling to Uniform{{0,1,...,{selector.max_k}}}"
            ),
            "eligible_slot_ids": list(selector.eligible_slot_ids),
            "key_fields": ["seed", "epoch", "sample_uid"],
            "max_k": int(selector.max_k),
            "slot_mapping": "BLAKE2b-64 rank per eligible slot, ties resolved by slot id",
            "version": SELECTOR_VERSION,
        },
        "slot_pkl_sha256": slot_pkl_sha256,
        "standard_checkpoint": "base_predictor_only_68_keys",
        "train_manifest_sha256": train_manifest_sha256,
        "trainer_version": TRAINER_VERSION,
        "variant": residual_tokens.metadata(),
    }


def _save_predictor_checkpoint(
    *,
    path: Path,
    model: InJEPASlotPredictor,
    args: argparse.Namespace,
) -> None:
    """Save only the clean base predictor envelope accepted by the standard rollout."""

    if path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint {path}")
    state_dict = model.state_dict()
    if len(state_dict) != BASE_STATE_KEY_COUNT:
        raise RuntimeError(
            f"standard rollout checkpoint requires {BASE_STATE_KEY_COUNT} clean base predictor keys, "
            f"got {len(state_dict)}"
        )
    if any(key.startswith("mixer.") or "to_q" in key or "to_k" in key or "to_v" in key for key in state_dict):
        raise RuntimeError("residual mixer state appeared in the final predictor checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "args": _model_args(args),
            "predictor_type": "clean",
            "state_dict": state_dict,
        },
        path,
    )


def _save_residual_tokens_resume_checkpoint(
    *,
    path: Path,
    model: InJEPASlotPredictor,
    residual_tokens: InertialResidualTrainingAdapter,
    optimizer: torch.optim.Optimizer,
    completed_epoch: int,
    global_step: int,
    config_sha256: str,
    stats_sha256: str,
    train_manifest_sha256: str,
    sampler_order_sha256: str,
) -> None:
    payload = {
        "completed_epoch": int(completed_epoch),
        "config_sha256": config_sha256,
        "global_step": int(global_step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": _capture_rng_state(),
        "sampler": {
            "kind": "EpochPermutationSampler",
            "next_epoch": int(completed_epoch) + 1,
            "order_sha256": sampler_order_sha256,
        },
        "stats_sha256": stats_sha256,
        "train_manifest_sha256": train_manifest_sha256,
        "trainer_version": TRAINER_VERSION,
        "variant": residual_tokens.metadata(),
        "variant_state_dict": residual_tokens.state_dict(),
    }
    _save_verified_resume_checkpoint(path, payload)


def _load_residual_tokens_resume_checkpoint(
    *,
    path: Path,
    model: InJEPASlotPredictor,
    residual_tokens: InertialResidualTrainingAdapter,
    optimizer: torch.optim.Optimizer,
    config_sha256: str,
    stats_sha256: str,
    train_manifest_sha256: str,
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for field, expected in (
        ("config_sha256", config_sha256),
        ("stats_sha256", stats_sha256),
        ("train_manifest_sha256", train_manifest_sha256),
    ):
        if checkpoint.get(field) != expected:
            raise RuntimeError(f"resume checkpoint {field} does not match current run")
    if checkpoint.get("variant") != residual_tokens.metadata():
        raise RuntimeError("resume checkpoint residual-token settings do not match")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    residual_tokens.load_state_dict(checkpoint["variant_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    _restore_rng_state(checkpoint["rng_state"])
    return int(checkpoint["completed_epoch"]) + 1, int(checkpoint["global_step"])


def main() -> None:
    train(_build_parser().parse_args())


def train(args: argparse.Namespace) -> None:
    _assert_single_process()

    output_dir = Path(args.output_dir).resolve()
    resume_path = Path(args.resume_from).resolve() if args.resume_from else None
    if resume_path is None and output_dir.exists():
        raise FileExistsError(f"refusing to overwrite run root: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=resume_path is not None)
    (output_dir / "logs").mkdir(exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "resume").mkdir(exist_ok=True)

    determinism = set_seed_everything(args.seed)
    device = normalize_requested_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing CPU fallback")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    sdpa_backend = _configure_sdpa_backend()

    slot_pkl = Path(args.slot_pkl).resolve()
    stats_path = Path(args.normalization_stats).resolve()
    stats = NormalizationStats.from_json(stats_path)
    stats_sha256 = sha256_file(stats_path)
    slot_pkl_sha256 = sha256_file(slot_pkl)
    if stats.source_slot_pkl_sha256 != slot_pkl_sha256:
        raise RuntimeError("normalization stats slot-pkl hash does not match requested data")
    if stats.num_slots != args.num_slots or stats.slot_dim != args.slot_dim:
        raise RuntimeError("normalization stats shape does not match frozen base predictor dimensions")
    if stats.eligible_slot_ids != eligible_residual_slots(args.num_slots):
        raise RuntimeError("normalization eligibility differs from clean predictor")

    selector = ResidualTokenSelector(
        seed=args.seed,
        eligible_slot_ids=stats.eligible_slot_ids,
        max_k=args.max_k,
    )

    with slot_pkl.open("rb") as handle:
        slot_data = pickle.load(handle)
    train_set = ClevrerWindowDataset(
        slot_data["train"],
        history_frames=args.history_frames,
        pred_frames=args.pred_frames,
        frameskip=args.frameskip,
    )
    val_set = ClevrerWindowDataset(
        slot_data["val"],
        history_frames=args.history_frames,
        pred_frames=args.pred_frames,
        frameskip=args.frameskip,
    )
    manifest_path = Path(args.train_window_manifest).resolve()
    if len(train_set) != CLEVRER_TRAINING_WINDOWS:
        raise RuntimeError(
            f"expected {CLEVRER_TRAINING_WINDOWS:,} training windows before subsetting, "
            f"got {len(train_set):,}"
        )
    if train_set.sample_uid_sha256 != stats.sample_uid_sha256:
        raise RuntimeError("full universe manifest differs from normalization fit")
    manifest_file_sha256 = sha256_file(manifest_path)
    with manifest_path.open() as stream:
        manifest_uids = [json.loads(line)["sample_uid"] for line in stream if line.strip()]
    manifest_set = set(manifest_uids)
    if len(manifest_set) != len(manifest_uids):
        raise RuntimeError("mined manifest contains duplicate sample UIDs")
    if len(manifest_set) != args.expected_train_windows:
        raise RuntimeError(
            f"mined manifest has {len(manifest_set):,} windows, expected {args.expected_train_windows:,}"
        )
    train_set.records = [record for record in train_set.records if record[2] in manifest_set]
    if len(train_set.records) != len(manifest_set):
        missing = len(manifest_set) - len(train_set.records)
        raise RuntimeError(f"{missing} mined manifest windows are absent from the loader universe")
    train_set.sample_uid_sha256 = sample_uid_manifest_sha256(record[2] for record in train_set.records)

    model = build_base_predictor(args).to(device)
    residual_tokens = InertialResidualTrainingAdapter(
        stats=stats,
        selector=selector,
        slot_dim=args.slot_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [*model.parameters(), *residual_tokens.parameters()],
        lr=args.predictor_lr,
    )

    model_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mixer_parameter_count = residual_tokens.trainable_parameter_count
    model_state_keys = list(model.state_dict())
    expected_mixer_parameters = LEARNED_QKV_PARAMETER_COUNT
    if mixer_parameter_count != expected_mixer_parameters:
        raise RuntimeError(
            f"mixer capacity mismatch: expected {expected_mixer_parameters}, got {mixer_parameter_count}"
        )
    if (
        model_parameter_count != BASE_PARAMETER_COUNT
        or len(model_state_keys) != BASE_STATE_KEY_COUNT
    ):
        raise RuntimeError(
            "clean base predictor capacity audit failed: expected 3,592,064 parameters / 68 keys, "
            f"got {model_parameter_count} / {len(model_state_keys)}"
        )

    immutable_config = _immutable_config_payload(
        args,
        stats_sha256=stats_sha256,
        slot_pkl_sha256=slot_pkl_sha256,
        train_manifest_sha256=train_set.sample_uid_sha256,
        selector=selector,
        residual_tokens=residual_tokens,
    )
    immutable_config["mined_subset"] = {
        "train_window_manifest": str(manifest_path),
        "train_window_manifest_sha256": manifest_file_sha256,
        "train_window_count": len(train_set.records),
        "full_universe_manifest_sha256": stats.sample_uid_sha256,
        "epoch_semantics": (
            "each retained window at most once per epoch under the unchanged "
            "drop_last batch_size loader; no cycling, oversampling, or padding"
        ),
    }
    config_sha256 = _canonical_json_sha256(immutable_config)
    invocation = {
        "argv": list(sys.argv),
        "command": shlex.join([sys.executable, *sys.argv]),
        "device_requested": args.device,
        "device_resolved": str(device),
        "num_workers": int(args.num_workers),
        "output_dir": str(output_dir),
        "resume_from": str(resume_path) if resume_path is not None else "",
    }
    _write_json(
        output_dir / "config.json",
        {
            "config_sha256": config_sha256,
            "immutable": immutable_config,
            "invocation": invocation,
        },
    )

    run_record = {
        "method": "In-JEPA",
        "capacity": {
            "base_predictor_state_dict_key_count": len(model_state_keys),
            "base_predictor_trainable_parameter_count": model_parameter_count,
            "mixer_state_dict_key_count": len(residual_tokens.state_dict()),
            "mixer_trainable_parameter_count": mixer_parameter_count,
            "training_total_parameter_count": model_parameter_count + mixer_parameter_count,
        },
        "config_sha256": config_sha256,
        "determinism": determinism,
        "numerical_backend": sdpa_backend,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "logical_device": int(device.index or 0) if device.type == "cuda" else None,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "type": device.type,
        },
        "normalization_stats": {"path": str(stats_path), "sha256": stats_sha256},
        "output_paths": {
            "checkpoints": str(output_dir / "checkpoints"),
            "logs": str(output_dir / "logs"),
            "resume": str(output_dir / "resume"),
        },
        "run_status": "running",
        "seed": int(args.seed),
        "train_window_manifest": {
            "path": str(manifest_path),
            "sha256": manifest_file_sha256,
            "count": len(train_set.records),
        },
        "selector_rng_design": immutable_config["selector"],
        "slot_pkl": {"path": str(slot_pkl), "sha256": slot_pkl_sha256},
        "standard_checkpoint_contract": {
            "base_predictor_only": True,
            "mixer_state_included": False,
            "state_dict_key_count": BASE_STATE_KEY_COUNT,
        },
        "train_manifest_sha256": train_set.sample_uid_sha256,
        "trainer_version": TRAINER_VERSION,
        "residual_tokens": residual_tokens.metadata(),
    }
    _write_json(output_dir / "run_record.json", run_record)

    start_epoch = 0
    global_step = 0
    if resume_path is not None:
        start_epoch, global_step = _load_residual_tokens_resume_checkpoint(
            path=resume_path,
            model=model,
            residual_tokens=residual_tokens,
            optimizer=optimizer,
            config_sha256=config_sha256,
            stats_sha256=stats_sha256,
            train_manifest_sha256=train_set.sample_uid_sha256,
        )
        run_record["resumed_from"] = str(resume_path)
        _write_json(output_dir / "run_record.json", run_record)

    val_loader = _make_val_loader(
        val_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    steps_per_epoch: int | None = None
    for epoch in range(start_epoch, args.max_epochs):
        train_loader, sampler = _make_train_loader(
            train_set,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            epoch=epoch,
        )
        if steps_per_epoch is None:
            steps_per_epoch = len(train_loader)
            if steps_per_epoch * args.max_epochs != args.expected_total_steps:
                raise RuntimeError(
                    f"training step budget mismatch: {steps_per_epoch} x "
                    f"{args.max_epochs} != {args.expected_total_steps}"
                )

        model.train()
        residual_tokens.train()
        cumulative_loss = 0.0
        count_histogram = {str(k): 0 for k in range(args.max_k + 1)}
        batches = 0
        for batch in train_loader:
            embed = batch["embed"].to(device, non_blocking=True)
            history = embed[:, : args.history_frames]
            target = embed[:, args.history_frames : args.history_frames + args.pred_frames]
            prediction, mask_indices, audit = residual_tokens.forward_training(
                model,
                history,
                batch["sample_uid"],
                epoch=epoch,
            )
            for value in audit.counts.detach().cpu().tolist():
                count_histogram[str(int(value))] += 1
            if mask_indices.numel() != 0:
                raise RuntimeError("base predictor mask=0 unexpectedly returned masked slots")
            future_prediction = prediction[
                :, args.history_frames : args.history_frames + args.pred_frames
            ]
            loss = F.mse_loss(future_prediction, target.detach())
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at epoch={epoch}, step={global_step}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            named_parameters = [
                *((f"predictor.{name}", parameter) for name, parameter in model.named_parameters()),
                *((f"residual_tokens.{name}", parameter) for name, parameter in residual_tokens.named_parameters()),
            ]
            for name, parameter in named_parameters:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"non-finite gradient for {name}")
            optimizer.step()
            cumulative_loss += float(loss.item())
            batches += 1
            global_step += 1
            if global_step == 1 or global_step % 100 == 0:
                _append_jsonl(
                    output_dir / "logs" / "training_metrics.jsonl",
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "loss_future": float(loss.item()),
                        "selector_count_histogram_so_far": count_histogram,
                        "residual_tokens": residual_tokens.metadata(),
                    },
                )

        val_loss = validate_clean_predictor(
            model,
            val_loader,
            device=device,
            history_frames=args.history_frames,
            pred_frames=args.pred_frames,
        )
        epoch_record = {
            "epoch": epoch,
            "epoch_batches": batches,
            "epoch_samples": batches * args.batch_size,
            "global_step": global_step,
            "selector_count_histogram": count_histogram,
            "selector_sampler_order_sha256": sampler.order_sha256,
            "train_loss_future": cumulative_loss / max(batches, 1),
            "val_loss_future_clean_inference": val_loss,
            "residual_tokens": residual_tokens.metadata(),
        }
        _append_jsonl(output_dir / "logs" / "training_metrics.jsonl", epoch_record)
        _save_residual_tokens_resume_checkpoint(
            path=output_dir / "resume" / "latest.pt",
            model=model,
            residual_tokens=residual_tokens,
            optimizer=optimizer,
            completed_epoch=epoch,
            global_step=global_step,
            config_sha256=config_sha256,
            stats_sha256=stats_sha256,
            train_manifest_sha256=train_set.sample_uid_sha256,
            sampler_order_sha256=sampler.order_sha256,
        )
    if global_step != args.expected_total_steps:
        raise RuntimeError(
            f"training ended at {global_step} steps, expected {args.expected_total_steps}"
        )
    final_checkpoint = output_dir / "checkpoints" / "injepa_predictor.ckpt"
    _save_predictor_checkpoint(path=final_checkpoint, model=model, args=args)
    run_record.update(
        {
            "final_checkpoint": str(final_checkpoint),
            "final_checkpoint_sha256": sha256_file(final_checkpoint),
            "global_step": global_step,
            "run_status": "completed",
        }
    )
    _write_json(output_dir / "run_record.json", run_record)
    print(json.dumps(run_record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
