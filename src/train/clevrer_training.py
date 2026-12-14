"""Shared deterministic window datasets, loaders, and training utilities."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler, SequentialSampler

from src.slot_predictor import InJEPASlotPredictor
from clevrer_inertial_residual import (
    canonical_sample_uid,
    deterministic_epoch_seed,
    sample_uid_manifest_sha256,
    sha256_file,
)


CLEVRER_TRAINING_CONFIG = {
    "history_frames": 6,
    "pred_frames": 10,
    "frameskip": 2,
    "num_slots": 7,
    "slot_dim": 128,
    "num_masked_slots": 0,
    "depth": 6,
    "heads": 16,
    "dim_head": 64,
    "mlp_dim": 2048,
    "dropout": 0.1,
    "batch_size": 256,
    "max_epochs": 30,
    "predictor_lr": 5e-4,
    "expected_total_steps": 2220,
    "precision": "fp32_manual_loop",
}


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _code_manifest(paths: Iterable[Path]) -> tuple[str, dict[str, str]]:
    """Hash the method source surface without absorbing unrelated dirty files."""

    entries: dict[str, str] = {}
    for path in sorted({Path(path).resolve() for path in paths}, key=str):
        if path.is_file():
            entries[str(path)] = sha256_file(path)
    return _canonical_json_sha256(entries), entries


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _assert_single_process() -> None:
    for variable, allowed in (("WORLD_SIZE", {None, "", "1"}), ("RANK", {None, "", "0"})):
        if os.environ.get(variable) not in allowed:
            raise RuntimeError(f"{variable}={os.environ.get(variable)!r}; DDP is forbidden")


def normalize_requested_device(value: str) -> torch.device:
    """Resolve a visible single-GPU CUDA request before ``set_device``.

    The launch wrapper pins the selected physical card through
    ``CUDA_VISIBLE_DEVICES``.  On the target PyTorch release a bare ``cuda``
    works for tensor placement but is rejected by ``torch.cuda.set_device``;
    make the visible card explicit without changing the physical GPU choice.
    """

    requested = torch.device(value)
    if requested.type == "cuda" and requested.index is None:
        return torch.device("cuda:0")
    return requested


def set_seed_everything(seed: int) -> dict[str, Any]:
    """Initialize reproducible data loading and model training."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # The matched base predictor manual loop does not enable an AMP or deterministic-kernel
    # mode.  Preserve that execution surface; selector/sampler determinism comes
    # from explicit seeds and stateless keys instead of changing kernels.
    return {
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "precision": CLEVRER_TRAINING_CONFIG["precision"],
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "seed": int(seed),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)
        if torch.cuda.is_available()
        else None,
    }


def _seed_worker(worker_id: int, *, worker_base_seed: int) -> None:
    worker_seed = (int(worker_base_seed) + int(worker_id)) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


class ClevrerWindowDataset(Dataset[dict[str, Any]]):
    """Complete CLEVRER window dataset plus a canonical stable sample ID."""

    def __init__(
        self,
        split_data: dict[str, Any],
        *,
        history_frames: int,
        pred_frames: int,
        frameskip: int,
        limit_windows: int | None = None,
    ) -> None:
        self.slots_by_video = split_data
        self.history_frames = int(history_frames)
        self.pred_frames = int(pred_frames)
        self.frameskip = int(frameskip)
        self.clip_len = self.frameskip * (self.history_frames + self.pred_frames)
        self.records: list[tuple[Any, int, str]] = []
        seen_uids: set[str] = set()
        for video_key, values in self.slots_by_video.items():
            slots = np.asarray(values)
            if slots.ndim != 3:
                raise ValueError(f"slots for {video_key!r} must be (T,S,D), got {slots.shape}")
            valid_count = max(0, int(slots.shape[0]) - self.clip_len + 1)
            for start_frame in range(valid_count):
                sample_uid = canonical_sample_uid(
                    str(video_key),
                    start_frame,
                    history_frames=self.history_frames,
                    pred_frames=self.pred_frames,
                    frameskip=self.frameskip,
                )
                if sample_uid in seen_uids:
                    raise RuntimeError(f"sample UID collision: {sample_uid}")
                seen_uids.add(sample_uid)
                self.records.append((video_key, int(start_frame), sample_uid))
        if limit_windows is not None:
            self.records = self.records[: int(limit_windows)]
        if not self.records:
            raise RuntimeError("dataset has no valid windows")
        self.sample_uid_sha256 = sample_uid_manifest_sha256(record[2] for record in self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_key, start_frame, sample_uid = self.records[index]
        slots = self.slots_by_video[video_key]
        clip = slots[start_frame : start_frame + self.clip_len : self.frameskip]
        if not isinstance(clip, torch.Tensor):
            clip = torch.as_tensor(np.asarray(clip, dtype=np.float32))
        else:
            clip = clip.detach().to(dtype=torch.float32)
        if int(clip.shape[0]) != self.history_frames + self.pred_frames:
            raise RuntimeError(f"bad clip length at {sample_uid}: {tuple(clip.shape)}")
        return {"embed": clip, "sample_uid": sample_uid}


class EpochPermutationSampler(Sampler[int]):
    """A fixed deterministic permutation that does not depend on worker count."""

    def __init__(self, dataset_size: int, *, seed: int, epoch: int) -> None:
        self.dataset_size = int(dataset_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(deterministic_epoch_seed(seed, epoch, "sampler"))
        self.indices = torch.randperm(self.dataset_size, generator=generator, device="cpu")
        self.order_sha256 = hashlib.sha256(self.indices.numpy().tobytes()).hexdigest()

    def __iter__(self) -> Iterable[int]:
        return iter(self.indices.tolist())

    def __len__(self) -> int:
        return self.dataset_size


def _make_train_loader(
    dataset: ClevrerWindowDataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    epoch: int,
) -> tuple[DataLoader, EpochPermutationSampler]:
    sampler = EpochPermutationSampler(len(dataset), seed=seed, epoch=epoch)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(deterministic_epoch_seed(seed, epoch, "dataloader"))
    worker_base_seed = deterministic_epoch_seed(seed, epoch, "worker")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        generator=generator,
        worker_init_fn=functools.partial(_seed_worker, worker_base_seed=worker_base_seed),
        persistent_workers=False,
    )
    return loader, sampler


def _make_val_loader(
    dataset: ClevrerWindowDataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(deterministic_epoch_seed(seed, 0, "validation_dataloader"))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SequentialSampler(dataset),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        generator=generator,
        worker_init_fn=functools.partial(
            _seed_worker,
            worker_base_seed=deterministic_epoch_seed(seed, 0, "validation_worker"),
        ),
        persistent_workers=False,
    )


def _model_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "batch_size": int(args.batch_size),
        "context_frames": int(args.history_frames),
        "depth": int(args.depth),
        "dim_head": int(args.dim_head),
        "dropout": float(args.dropout),
        "frameskip": int(args.frameskip),
        "heads": int(args.heads),
        "lr": float(args.predictor_lr),
        "mlp_dim": int(args.mlp_dim),
        "model_type": "clean",
        "num_slots": int(args.num_slots),
        "num_masked_slots": 0,
        "pred": int(args.pred_frames),
        "predictor_type": "clean",
        "seed": int(args.seed),
        "slot_dim": int(args.slot_dim),
    }


def build_base_predictor(args: argparse.Namespace) -> InJEPASlotPredictor:
    if int(args.num_masked_slots) != 0:
        raise ValueError("method must use num_masked_slots=0")
    return InJEPASlotPredictor(
        num_slots=int(args.num_slots),
        slot_dim=int(args.slot_dim),
        history_frames=int(args.history_frames),
        pred_frames=int(args.pred_frames),
        num_masked_slots=0,
        seed=int(args.seed),
        depth=int(args.depth),
        heads=int(args.heads),
        dim_head=int(args.dim_head),
        mlp_dim=int(args.mlp_dim),
        dropout=float(args.dropout),
    )


def _capture_rng_state() -> dict[str, Any]:
    return {
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(payload: dict[str, Any]) -> None:
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch_cpu"])
    if torch.cuda.is_available() and payload.get("torch_cuda"):
        torch.cuda.set_rng_state_all(payload["torch_cuda"])


@torch.no_grad()
def validate_clean_predictor(
    model: InJEPASlotPredictor,
    loader: DataLoader,
    *,
    device: torch.device,
    history_frames: int,
    pred_frames: int,
) -> float:
    """Predict future slots from observed history and compute mean squared error."""

    model.eval()
    total_squared_error = 0.0
    total_elements = 0
    for batch in loader:
        embed = batch["embed"].to(device, non_blocking=True)
        history = embed[:, :history_frames]
        target = embed[:, history_frames : history_frames + pred_frames]
        prediction = model.inference(history)
        total_squared_error += float(F.mse_loss(prediction, target, reduction="sum").item())
        total_elements += int(target.numel())
    model.train()
    return total_squared_error / max(total_elements, 1)


def _resume_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _resume_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _resume_tensors(child)


def _save_verified_resume_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Replace the rolling checkpoint after it reloads with finite state."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        loaded = torch.load(temporary, map_location="cpu", weights_only=False)
        if loaded.keys() != payload.keys() or loaded["global_step"] != payload["global_step"]:
            raise RuntimeError("resume checkpoint failed its reload check")
        for tensor in _resume_tensors(loaded):
            if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
                raise FloatingPointError("resume checkpoint contains non-finite state")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
