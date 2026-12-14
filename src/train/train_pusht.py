"""Train the In-JEPA Push-T predictor and save its planning checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.injepa.pusht_predictor_transfer import (
    AtomicAdamWFactory,
    PushTPredictorTransfer,
    compute_pusht_transfer_loss,
)
from src.injepa.pusht_numeric_backend import PUSHT_NUMERICAL_BACKEND


SCHEMA_VERSION = "pusht_predictor_transfer_train.v1"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

FROZEN_EQUAL_SETTINGS: Mapping[str, Any] = {
    "history_size": 3,
    "num_preds": 1,
    "frameskip": 5,
    "visual_slots": 4,
    "slot_dim": 128,
    "action_dim": 2,
    "proprio_dim": 4,
    "num_masked_slots": 0,
    "batch_size": 256,
    "num_workers": 10,
    "drop_last": True,
    "shuffle": True,
    "pin_memory": True,
    "persistent_workers": True,
    "prefetch_factor": 2,
    "expected_train_samples": 1_981_721,
    "expected_val_samples": 2_115,
    "expected_train_batches_per_epoch": 7_741,
    "expected_val_batches": 9,
    "expected_seen_samples": 59_450_880,
}

FROZEN_PREDICTOR_SETTINGS: Mapping[str, Any] = {
    "depth": 6,
    "heads": 16,
    "dim_head": 64,
    "mlp_dim": 2048,
    "dropout": 0.1,
    "future_action_conditioning": False,
}

FROZEN_OPTIMIZER_SETTINGS: Mapping[str, Any] = {
    "type": "AdamW",
    "predictor_lr": 5e-4,
    "proprio_encoder_lr": 5e-4,
    "action_encoder_lr": 5e-4,
    "weight_decay": 0.01,
    "scheduler_type": "CosineAnnealingLR",
    "scheduler_t_max": 232_230,
    "scheduler_eta_min": 0.0,
    "scheduler_interval": "step",
    "frequency": 1,
}

FROZEN_TRAINER_SETTINGS: Mapping[str, Any] = {
    "max_epochs": 30,
    "accelerator": "gpu",
    "devices": 1,
    "precision": "32-true",
    "log_every_n_steps": 1,
    "num_sanity_val_steps": 1,
}


class ConfigurationError(ValueError):
    """Raised when the resolved training configuration drifts from the protocol."""


@dataclass(frozen=True)
class DataLoaderState:
    """RNG handles whose terminal states are persisted with the final model."""

    train_generator: torch.Generator
    val_generator: torch.Generator
    window_manifest: Mapping[str, Any]


class WindowIdDataset(Dataset):
    """Attach immutable sample IDs without changing the frozen sample tensors."""

    def __init__(self, dataset: Dataset, split: str, equal_setting: Mapping[str, Any]) -> None:
        if not hasattr(dataset, "samples"):
            raise TypeError("Push-T dataset must expose its deterministic samples index")
        self.dataset = dataset
        self.split = split
        self.equal_setting = dict(equal_setting)

    def __len__(self) -> int:
        return len(self.dataset)

    def sample_id(self, index: int) -> str:
        video_id, start_idx = self.dataset.samples[index]
        identity = {
            "split": self.split,
            "video_id": str(video_id),
            "start_idx": int(start_idx),
            "history_size": self.equal_setting["history_size"],
            "num_preds": self.equal_setting["num_preds"],
            "frameskip": self.equal_setting["frameskip"],
        }
        return _sha256_bytes(_canonical_json_bytes(identity))

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.dataset[index])
        sample["train_window_id"] = self.sample_id(index)
        return sample

    def digest_manifest(self) -> dict[str, Any]:
        id_digest = hashlib.sha256()
        coordinate_digest = hashlib.sha256()
        for index in range(len(self)):
            sample_id = self.sample_id(index)
            video_id, start_idx = self.dataset.samples[index]
            id_digest.update((sample_id + "\n").encode("utf-8"))
            coordinate_digest.update(
                _canonical_json_bytes(
                    {
                        "split": self.split,
                        "video_id": str(video_id),
                        "start_idx": int(start_idx),
                        "history_size": self.equal_setting["history_size"],
                        "num_preds": self.equal_setting["num_preds"],
                        "frameskip": self.equal_setting["frameskip"],
                        "train_window_id": sample_id,
                    }
                )
            )
        return {
            "split": self.split,
            "count": len(self),
            "ordered_ids_sha256": id_digest.hexdigest(),
            "ordered_windows_sha256": coordinate_digest.hexdigest(),
        }


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_dump_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _torch_save_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint artifact: {path}")
    with temporary.open("xb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_config(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"invalid JSON configuration {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigurationError("configuration root must be a JSON object")
    return config, raw


def _require_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{key} must be a JSON object")
    return value


def _normalization_spec(residual: Mapping[str, Any]) -> tuple[Path, str | None]:
    path = residual.get("normalization_path")
    if not isinstance(path, str) or not path.strip():
        raise ConfigurationError("residual_tokens.normalization_path is required")
    expected_hash = residual.get("normalization_sha256")
    if expected_hash is not None and (
        not isinstance(expected_hash, str) or not SHA256_PATTERN.fullmatch(expected_hash)
    ):
        raise ConfigurationError("residual_tokens.normalization_sha256 must be lowercase SHA-256")
    return PROJECT_ROOT / Path(path).expanduser(), expected_hash


def _validate_frozen_block(
    block_name: str,
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    for key, expected_value in expected.items():
        if key not in actual:
            raise ConfigurationError(f"{block_name}.{key} is required")
        if actual[key] != expected_value:
            raise ConfigurationError(
                f"{block_name}.{key} drifted: expected {expected_value!r}, got {actual[key]!r}"
            )
    unexpected = sorted(set(actual) - set(expected))
    if unexpected:
        raise ConfigurationError(f"{block_name} has unsupported fields: {unexpected}")


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ConfigurationError(
            f"schema_version must be {SCHEMA_VERSION!r}, got {config.get('schema_version')!r}"
        )
    experiment_id = config.get("experiment_id")
    if not isinstance(experiment_id, str) or not RUN_ID_PATTERN.fullmatch(experiment_id):
        raise ConfigurationError("experiment_id must be a filesystem-safe non-empty string")

    for forbidden in ("train_seed", "run_id", "output_dir"):
        if forbidden in config:
            raise ConfigurationError(f"{forbidden} belongs on the command line, not in the shared config")

    data = _require_mapping(config, "data")
    for name in ("embedding", "action", "proprio"):
        artifact = _require_mapping(data, name)
        if not isinstance(artifact.get("path"), str) or not artifact["path"]:
            raise ConfigurationError(f"data.{name}.path must be a non-empty absolute path")
        if not Path(artifact["path"]).expanduser().is_absolute():
            raise ConfigurationError(f"data.{name}.path must be absolute")
        if not isinstance(artifact.get("sha256"), str) or not SHA256_PATTERN.fullmatch(
            artifact["sha256"]
        ):
            raise ConfigurationError(f"data.{name}.sha256 must be lowercase SHA-256")
    state = data.get("state")
    if state is not None:
        if not isinstance(state, Mapping):
            raise ConfigurationError("data.state must be null or a JSON object")
        if not isinstance(state.get("path"), str) or not Path(state["path"]).expanduser().is_absolute():
            raise ConfigurationError("data.state.path must be absolute")
        if not isinstance(state.get("sha256"), str) or not SHA256_PATTERN.fullmatch(state["sha256"]):
            raise ConfigurationError("data.state.sha256 must be lowercase SHA-256")

    _validate_frozen_block("equal_setting", _require_mapping(config, "equal_setting"), FROZEN_EQUAL_SETTINGS)
    _validate_frozen_block(
        "predictor", _require_mapping(config, "predictor"), FROZEN_PREDICTOR_SETTINGS
    )
    _validate_frozen_block(
        "optimization", _require_mapping(config, "optimization"), FROZEN_OPTIMIZER_SETTINGS
    )
    _validate_frozen_block("trainer", _require_mapping(config, "trainer"), FROZEN_TRAINER_SETTINGS)
    equal_setting = config["equal_setting"]
    optimization = config["optimization"]
    trainer = config["trainer"]
    if (
        equal_setting["expected_train_batches_per_epoch"] * trainer["max_epochs"]
        != optimization["scheduler_t_max"]
    ):
        raise ConfigurationError("scheduler budget does not equal 7,741 batches x 30 epochs")
    if (
        equal_setting["expected_train_batches_per_epoch"]
        * equal_setting["batch_size"]
        * trainer["max_epochs"]
        != equal_setting["expected_seen_samples"]
    ):
        raise ConfigurationError("seen-sample budget is inconsistent")

    reproducibility = _require_mapping(config, "reproducibility")
    required_reproducibility = {
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "require_pythonhashseed": True,
    }
    for key, value in required_reproducibility.items():
        if reproducibility.get(key) != value:
            raise ConfigurationError(
                f"reproducibility.{key} drifted: expected {value!r}, "
                f"got {reproducibility.get(key)!r}"
            )
    if reproducibility.get("cublas_workspace_config") not in (":4096:8", ":16:8"):
        raise ConfigurationError(
            "reproducibility.cublas_workspace_config must be ':4096:8' or ':16:8'"
        )
    for key in ("cuda_matmul_allow_tf32", "cudnn_allow_tf32"):
        if not isinstance(reproducibility.get(key), bool):
            raise ConfigurationError(f"reproducibility.{key} must be boolean")
    if reproducibility.get("float32_matmul_precision") not in ("highest", "high", "medium"):
        raise ConfigurationError(
            "reproducibility.float32_matmul_precision must be highest, high, or medium"
        )

    videosaur = _require_mapping(config, "videosaur")
    model_config = videosaur.get("model")
    if not isinstance(model_config, Mapping):
        raise ConfigurationError("videosaur.model must be a resolved JSON object")
    if not isinstance(videosaur.get("dummy_optimizer"), Mapping):
        raise ConfigurationError("videosaur.dummy_optimizer must be a resolved JSON object")
    load_weights = model_config.get("load_weights")
    if not isinstance(load_weights, str) or not Path(load_weights).expanduser().is_absolute():
        raise ConfigurationError("videosaur.model.load_weights must be an absolute path")
    if not isinstance(videosaur.get("load_weights_sha256"), str) or not SHA256_PATTERN.fullmatch(
        videosaur["load_weights_sha256"]
    ):
        raise ConfigurationError("videosaur.load_weights_sha256 must be lowercase SHA-256")

    residual = _require_mapping(config, "residual_tokens")
    if residual.get("num_masked_slots") != 0:
        raise ConfigurationError("residual_tokens.num_masked_slots must be 0")
    if residual.get("residual_history_indices") != [0, 1, 2]:
        raise ConfigurationError(
            "residual_tokens.residual_history_indices must be [0, 1, 2]"
        )
    _normalization_spec(residual)

def prepare_run_directory(path: Path, run_id: str, label: str) -> Path:
    """Accept only the empty per-attempt directory materialized by the guard."""

    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ConfigurationError("run_id must be a filesystem-safe non-empty string")
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"guard-materialized {label} does not exist: {resolved}")
    contents = list(resolved.iterdir())
    if contents:
        raise FileExistsError(
            f"refusing non-empty guard-materialized {label}: {resolved}; "
            f"found {[item.name for item in contents[:5]]}"
        )
    _json_dump_exclusive(
        resolved / ".attempt-claimed.json",
        {"schema_version": "pusht_training_run.v1", "run_id": run_id, "label": label},
    )
    return resolved


def _seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def seed_everything(
    seed: int,
    reproducibility: Mapping[str, Any],
) -> dict[str, Any]:
    if seed < 0 or seed >= 2**32:
        raise ConfigurationError("train_seed must be in [0, 2**32)")
    hash_seed = os.environ.get("PYTHONHASHSEED")
    if reproducibility["require_pythonhashseed"] and hash_seed != str(seed):
        raise RuntimeError(
            f"PYTHONHASHSEED must be exported as {seed} before starting Python; got {hash_seed!r}"
        )

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = reproducibility["cublas_workspace_config"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        reproducibility["deterministic_algorithms"],
        warn_only=reproducibility["deterministic_warn_only"],
    )
    torch.backends.cudnn.deterministic = reproducibility["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = reproducibility["cudnn_benchmark"]
    torch.backends.cuda.matmul.allow_tf32 = reproducibility["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = reproducibility["cudnn_allow_tf32"]
    torch.set_float32_matmul_precision(reproducibility["float32_matmul_precision"])

    return {
        "seed": seed,
        "pythonhashseed": hash_seed,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "component_seed_offsets": {
            "predictor": 0,
            "action_encoder": 1_001,
            "proprio_encoder": 1_002,
            "train_dataloader": 0,
            "val_dataloader": 1,
        },
    }


def _construct_with_cpu_seed(seed: int, factory: Any) -> Any:
    """Initialize a component using its independent random number stream."""

    previous_state = torch.get_rng_state()
    component_generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.set_rng_state(component_generator.get_state())
    try:
        return factory()
    finally:
        torch.set_rng_state(previous_state)


def _verify_data_artifacts(data_config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    for name in ("embedding", "action", "proprio", "state"):
        artifact = data_config.get(name)
        if artifact is None:
            continue
        path = Path(artifact["path"]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"data artifact does not exist: {path}")
        actual_hash = _sha256_file(path)
        if actual_hash != artifact["sha256"]:
            raise RuntimeError(
                f"data.{name} SHA-256 mismatch: expected {artifact['sha256']}, got {actual_hash}"
            )
        verified[name] = {
            "path": str(path),
            "sha256": actual_hash,
            "size_bytes": path.stat().st_size,
        }
    return verified


def _verify_videosaur_checkpoint(videosaur: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(videosaur["model"]["load_weights"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"videosaur checkpoint does not exist: {path}")
    actual_hash = _sha256_file(path)
    if actual_hash != videosaur["load_weights_sha256"]:
        raise RuntimeError(
            "videosaur checkpoint SHA-256 mismatch: "
            f"expected {videosaur['load_weights_sha256']}, got {actual_hash}"
        )
    return {
        "path": str(path),
        "sha256": actual_hash,
        "size_bytes": path.stat().st_size,
    }


def _load_training_stack() -> dict[str, Any]:
    import lightning as pl
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from lightning.pytorch.callbacks import Callback
    from omegaconf import OmegaConf

    from src.data.pusht_dataset import PushTSlotDataset
    from src.third_party.videosaur.videosaur import models
    from src.world_models.pusht_world_model import PushTWorldModel

    return {
        "pl": pl,
        "spt": spt,
        "swm": swm,
        "Callback": Callback,
        "OmegaConf": OmegaConf,
        "PushTSlotDataset": PushTSlotDataset,
        "models": models,
        "PushTWorldModel": PushTWorldModel,
    }


def _load_slot_data(path: Path) -> Any:
    import pickle

    with path.open("rb") as handle:
        return pickle.load(handle)


def build_data_module(
    config: Mapping[str, Any],
    seed: int,
    stack: Mapping[str, Any],
) -> tuple[Any, DataLoaderState]:
    data_config = config["data"]
    equal = config["equal_setting"]
    slot_data = _load_slot_data(Path(data_config["embedding"]["path"]).expanduser())
    dataset_class = stack["PushTSlotDataset"]
    common = {
        "history_size": equal["history_size"],
        "num_preds": equal["num_preds"],
        "action_dir": data_config["action"]["path"],
        "proprio_dir": data_config["proprio"]["path"],
        "state_dir": None if data_config.get("state") is None else data_config["state"]["path"],
        "frameskip": equal["frameskip"],
        "seed": seed,
    }
    train_base = dataset_class(slot_data=slot_data["train"], split="train", **common)
    val_base = dataset_class(slot_data=slot_data["val"], split="val", **common)
    train_dataset = WindowIdDataset(train_base, "train", equal)
    val_dataset = WindowIdDataset(val_base, "val", equal)
    if len(train_dataset) != equal["expected_train_samples"]:
        raise RuntimeError(
            f"train sample count drifted: expected {equal['expected_train_samples']}, "
            f"got {len(train_dataset)}"
        )
    if len(val_dataset) != equal["expected_val_samples"]:
        raise RuntimeError(
            f"val sample count drifted: expected {equal['expected_val_samples']}, "
            f"got {len(val_dataset)}"
        )

    train_generator = torch.Generator(device="cpu").manual_seed(seed)
    val_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    loader_kwargs = {
        "batch_size": equal["batch_size"],
        "num_workers": equal["num_workers"],
        "pin_memory": equal["pin_memory"],
        "persistent_workers": equal["persistent_workers"],
        "prefetch_factor": equal["prefetch_factor"],
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        train_dataset,
        drop_last=equal["drop_last"],
        shuffle=equal["shuffle"],
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        drop_last=False,
        shuffle=False,
        generator=val_generator,
        **loader_kwargs,
    )
    if len(train_loader) != equal["expected_train_batches_per_epoch"]:
        raise RuntimeError(
            f"train batch count drifted: expected {equal['expected_train_batches_per_epoch']}, "
            f"got {len(train_loader)}"
        )
    if len(val_loader) != equal["expected_val_batches"]:
        raise RuntimeError(
            f"val batch count drifted: expected {equal['expected_val_batches']}, "
            f"got {len(val_loader)}"
        )
    train_manifest = train_dataset.digest_manifest()
    val_manifest = val_dataset.digest_manifest()
    window_manifest = {
        "schema_version": "pusht_window_manifest_digest.v1",
        "train": train_manifest,
        "val": val_manifest,
    }
    window_manifest["combined_sha256"] = _sha256_bytes(
        _canonical_json_bytes(window_manifest)
    )
    data_module = stack["spt"].data.DataModule(train=train_loader, val=val_loader)
    return data_module, DataLoaderState(
        train_generator,
        val_generator,
        window_manifest,
    )


def _load_residual_tokens_normalization(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    residual_config = _require_mapping(config, "residual_tokens")
    path, expected_hash = _normalization_spec(residual_config)
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"residual normalization was not found at {path}")
    if expected_hash is not None and _sha256_file(path) != expected_hash:
        raise RuntimeError(f"residual normalization hash does not match {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    equal = config["equal_setting"]
    expected = {
        "schema_version": "pusht-residual-normalization-v1",
        "source_split": "train",
        "history_size": equal["history_size"],
        "num_preds": equal["num_preds"],
        "frameskip": equal["frameskip"],
        "visual_slots": equal["visual_slots"],
        "slot_dim": equal["slot_dim"],
        "num_windows": equal["expected_train_samples"],
        "residual_history_indices": [0, 1, 2],
        "training_seed": 42,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(
                f"residual normalization {key} drifted: expected {value!r}, "
                f"got {payload.get(key)!r}"
            )
    source_hashes = payload.get("source_sha256")
    if not isinstance(source_hashes, Mapping):
        raise RuntimeError("residual normalization source hash is absent")
    if source_hashes.get("embedding") != config["data"]["embedding"]["sha256"]:
        raise RuntimeError(
            "residual normalization was fitted from different slot data"
        )

    contents = payload.get("contents")
    if not isinstance(contents, Mapping):
        raise RuntimeError("residual normalization contents are absent")
    stats = contents.get("visual")
    if not isinstance(stats, Mapping):
        raise RuntimeError("visual residual normalization is absent")
    median = torch.as_tensor(stats.get("median"), dtype=torch.float32)
    mad = torch.as_tensor(stats.get("mad"), dtype=torch.float32)
    if median.shape != (equal["slot_dim"],) or mad.shape != (equal["slot_dim"],):
        raise RuntimeError("visual residual normalization shape drifted")
    if not torch.isfinite(median).all() or not torch.isfinite(mad).all() or (mad < 0).any():
        raise RuntimeError("visual residual normalization requires finite medians and nonnegative finite MADs")
    epsilon = float(payload.get("epsilon", 1e-6))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise RuntimeError("residual normalization epsilon must be positive and finite")
    return {
        "epsilon": epsilon,
        "path": str(path),
        "sha256": expected_hash,
        "median": median,
        "mad": mad,
    }


def build_world_model(
    config: Mapping[str, Any],
    seed: int,
    stack: Mapping[str, Any],
) -> Any:
    equal = config["equal_setting"]
    predictor_config = config["predictor"]
    optimization = config["optimization"]
    omega = stack["OmegaConf"]
    videosaur = config["videosaur"]
    residual_normalization = _load_residual_tokens_normalization(config)
    slot_encoder = stack["models"].build(
        omega.create(videosaur["model"]),
        omega.create(videosaur["dummy_optimizer"]),
        None,
        None,
    )

    predictor = PushTPredictorTransfer(
        num_slots=equal["visual_slots"] + 2,
        slot_dim=equal["slot_dim"],
        history_frames=equal["history_size"],
        pred_frames=equal["num_preds"],
        num_masked_slots=config["residual_tokens"]["num_masked_slots"],
        seed=seed,
        depth=predictor_config["depth"],
        heads=predictor_config["heads"],
        dim_head=predictor_config["dim_head"],
        mlp_dim=predictor_config["mlp_dim"],
        dropout=predictor_config["dropout"],
        future_action_conditioning=predictor_config["future_action_conditioning"],
        visual_median=residual_normalization["median"],
        visual_mad=residual_normalization["mad"],
        residual_epsilon=residual_normalization["epsilon"],
    )
    action_encoder = _construct_with_cpu_seed(
        seed + 1_001,
        lambda: stack["swm"].wm.dinowm.Embedder(
            in_chans=equal["frameskip"] * equal["action_dim"],
            emb_dim=equal["slot_dim"],
        ),
    )
    proprio_encoder = _construct_with_cpu_seed(
        seed + 1_002,
        lambda: stack["swm"].wm.dinowm.Embedder(
            in_chans=equal["proprio_dim"],
            emb_dim=equal["slot_dim"],
        ),
    )
    raw_world_model = stack["PushTWorldModel"](
        encoder=stack["spt"].backbone.EvalOnly(slot_encoder.encoder),
        slot_attention=stack["spt"].backbone.EvalOnly(slot_encoder.processor),
        initializer=stack["spt"].backbone.EvalOnly(slot_encoder.initializer),
        predictor=predictor,
        action_encoder=action_encoder,
        proprio_encoder=proprio_encoder,
        history_size=equal["history_size"],
        num_pred=equal["num_preds"],
    )

    def forward(module: Any, batch: dict[str, torch.Tensor], stage: str) -> dict[str, torch.Tensor]:
        del stage
        batch["proprio"] = torch.nan_to_num(batch["proprio"], 0.0)
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)
        pixels = batch["pixels_embed"]
        if pixels.ndim != 4 or pixels.shape[2:] != (
            equal["visual_slots"],
            equal["slot_dim"],
        ):
            raise ValueError(
                "pixels_embed must have shape "
                f"[B,T,{equal['visual_slots']},{equal['slot_dim']}], got {tuple(pixels.shape)}"
            )
        proprio_embed = module.model.proprio_encoder(batch["proprio"].float()).unsqueeze(2)
        action_embed = module.model.action_encoder(batch["action"].float()).unsqueeze(2)
        embedding = torch.cat([pixels, proprio_embed, action_embed], dim=2)
        for tensor_name, tensor in (
            ("pixels_embed", pixels),
            ("proprio_embed", proprio_embed),
            ("action_embed", action_embed),
            ("joint_embedding", embedding),
        ):
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"{tensor_name} contains a non-finite value")
        batch["pixels_embed"] = pixels
        batch["proprio_embed"] = proprio_embed.squeeze(2)
        batch["action_embed"] = action_embed.squeeze(2)
        batch["embed"] = embedding

        history = embedding[:, : equal["history_size"]]
        future = embedding[:, equal["history_size"] : equal["history_size"] + equal["num_preds"]]
        total, parts = compute_pusht_transfer_loss(module.model.predictor, history, future)
        if not torch.isfinite(total):
            raise FloatingPointError("PushT transfer loss is non-finite")
        prediction_for_guard = parts.get("prediction")
        if not torch.is_tensor(prediction_for_guard) or not torch.isfinite(
            prediction_for_guard
        ).all():
            raise FloatingPointError("PushT predictor output is non-finite")
        batch["loss"] = total
        predicted_grid = parts["prediction"]
        pred_batch, pred_steps, pred_slots, pred_dim = predicted_grid.shape
        batch["predictor_embed"] = predicted_grid.reshape(
            pred_batch * pred_steps, pred_slots * pred_dim
        )
        for name, value in parts.items():
            if name != "prediction" and torch.is_tensor(value):
                batch[name] = value

        prefix = "train" if module.training else "val"
        logged = {
            f"{prefix}/{name}": value.detach()
            for name, value in batch.items()
            if "loss" in name and torch.is_tensor(value) and value.ndim == 0
        }
        module.log_dict(logged, on_step=True, on_epoch=True, sync_dist=True)
        return batch

    learning_rates = (
        float(optimization["predictor_lr"]),
        float(optimization["proprio_encoder_lr"]),
        float(optimization["action_encoder_lr"]),
    )
    if optimization["type"] != "AdamW" or len(set(learning_rates)) != 1:
        raise ConfigurationError(
            "the optimizer requires AdamW with the same learning rate in all parameter groups"
        )
    flat_parameters = list(raw_world_model.parameters())
    index_by_identity = {id(parameter): index for index, parameter in enumerate(flat_parameters)}

    def indices_for(child: nn.Module) -> tuple[int, ...]:
        return tuple(
            index_by_identity[id(parameter)]
            for parameter in child.parameters()
            if parameter.requires_grad
        )

    atomic_factory = AtomicAdamWFactory(
        group_indices=(
            indices_for(raw_world_model.predictor),
            indices_for(raw_world_model.proprio_encoder),
            indices_for(raw_world_model.action_encoder),
        ),
        group_names=("predictor", "proprio_encoder", "action_encoder"),
        learning_rate=learning_rates[0],
        weight_decay=float(optimization["weight_decay"]),
    )

    return stack["spt"].Module(
        model=raw_world_model,
        forward=forward,
        optim={
            "optimizer": atomic_factory,
            "scheduler": {
                "type": optimization["scheduler_type"],
                "T_max": optimization["scheduler_t_max"],
                "eta_min": optimization["scheduler_eta_min"],
            },
            "interval": optimization["scheduler_interval"],
            "frequency": optimization["frequency"],
        },
    )


def _metric_value(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu())
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _make_callbacks(
    stack: Mapping[str, Any],
    output_dir: Path,
    checkpoint_dir: Path,
    run_id: str,
    loader_state: DataLoaderState,
    optimization: Mapping[str, Any],
) -> list[Any]:
    callback_base = stack["Callback"]
    metrics_path = output_dir / "epoch_metrics.jsonl"
    metrics_path.touch(exist_ok=False)
    order_path = output_dir / "sample_order_epochs.jsonl"
    order_path.touch(exist_ok=False)
    amp_path = output_dir / "amp_update_epochs.jsonl"
    amp_path.touch(exist_ok=False)

    class ImmutableArtifactCallback(callback_base):
        def __init__(self) -> None:
            super().__init__()
            self.order_digest = hashlib.sha256()
            self.sample_count = 0
            self.batches_completed = 0
            self.optimizer_updates_applied = 0
            self.optimizer_updates_skipped = 0
            self.longest_consecutive_skip = 0
            self._consecutive_skips = 0
            self._last_applied_step = 0
            self.initial_grad_scale: float | None = None
            self.final_grad_scale: float | None = None
            self.nonfinite_gradient_events: list[dict[str, Any]] = []

        def on_train_epoch_start(self, trainer: Any, module: Any) -> None:
            del trainer, module
            self.order_digest = hashlib.sha256()
            self.sample_count = 0

        def on_before_optimizer_step(
            self, trainer: Any, module: Any, optimizer: Any
        ) -> None:
            del optimizer
            names = _nonfinite_gradient_names(module)
            if names:
                event = {
                    "batch_index": self.batches_completed,
                    "grad_scale": _scaler_scale(trainer),
                    "parameter_names": names[:8],
                }
                self.nonfinite_gradient_events.append(event)
                raise FloatingPointError(
                    "non-finite gradient before the optimizer update: "
                    + json.dumps(event, sort_keys=True)
                )

        def on_train_batch_end(
            self,
            trainer: Any,
            module: Any,
            outputs: Mapping[str, Any],
            batch: Mapping[str, Any],
            batch_idx: int,
        ) -> None:
            del outputs, batch_idx
            _update_amp_batch_audit(self, trainer, module)
            if self.optimizer_updates_skipped != 0:
                raise FloatingPointError(
                    "optimizer update was skipped"
                )
            sample_ids = batch.get("train_window_id")
            if not isinstance(sample_ids, (list, tuple)):
                raise RuntimeError("training batch omitted sample IDs")
            for sample_id in sample_ids:
                if not isinstance(sample_id, str):
                    raise TypeError("train_window_id must be a string")
                self.order_digest.update((sample_id + "\n").encode("utf-8"))
                self.sample_count += 1

        def _append_epoch_digests(self, trainer: Any) -> None:
            if not trainer.is_global_zero:
                return
            record = {
                "schema_version": "pusht_predictor_transfer_epoch_order.v1",
                "run_id": run_id,
                "epoch_index": int(trainer.current_epoch),
                "sample_count": self.sample_count,
                "sample_order_sha256": self.order_digest.hexdigest(),
            }
            with order_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            amp_record = {
                "schema_version": "pusht-atomic-amp-audit.v1",
                "run_id": run_id,
                "epoch_index": int(trainer.current_epoch),
                "batches_completed": self.batches_completed,
                "optimizer_updates_applied": self.optimizer_updates_applied,
                "optimizer_updates_skipped": self.optimizer_updates_skipped,
                "longest_consecutive_skip": self.longest_consecutive_skip,
                "initial_grad_scale": self.initial_grad_scale,
                "final_grad_scale": self.final_grad_scale,
                "nonfinite_gradient_events": self.nonfinite_gradient_events,
            }
            with amp_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(amp_record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

        def _append_metrics(self, trainer: Any, stage: str) -> None:
            if not trainer.is_global_zero:
                return
            metrics = {
                str(name): converted
                for name, value in trainer.callback_metrics.items()
                if (converted := _metric_value(value)) is not None
            }
            record = {
                "schema_version": "pusht_predictor_transfer_epoch_metrics.v1",
                "run_id": run_id,
                "stage": stage,
                "epoch_index": int(trainer.current_epoch),
                "global_step": int(trainer.global_step),
                "metrics": metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

        def on_train_epoch_end(self, trainer: Any, module: Any) -> None:
            self._append_metrics(trainer, "train")
            self._append_epoch_digests(trainer)
            if not trainer.is_global_zero or trainer.current_epoch + 1 != trainer.max_epochs:
                return
            scheduler_configs = list(trainer.lr_scheduler_configs)
            if len(trainer.optimizers) != 1 or len(scheduler_configs) != 1:
                raise RuntimeError("atomic AMP training requires one optimizer and one scheduler")
            if len(trainer.optimizers[0].param_groups) != 3:
                raise RuntimeError("atomic AMP optimizer must retain three parameter groups")
            if self.optimizer_updates_applied != self.batches_completed:
                raise RuntimeError("training did not apply exactly one optimizer update per batch")
            if self.optimizer_updates_skipped != 0 or self.nonfinite_gradient_events:
                raise RuntimeError("training observed a skipped update or a non-finite gradient")
            realized_schedulers = []
            for scheduler_config in scheduler_configs:
                scheduler = scheduler_config.scheduler
                state = scheduler.state_dict()
                if scheduler_config.interval != optimization["scheduler_interval"]:
                    raise RuntimeError("scheduler interval drifted")
                if scheduler_config.frequency != optimization["frequency"]:
                    raise RuntimeError("scheduler frequency drifted")
                if type(scheduler).__name__ != optimization["scheduler_type"]:
                    raise RuntimeError("scheduler type drifted")
                if state.get("T_max") != optimization["scheduler_t_max"]:
                    raise RuntimeError("scheduler T_max drifted")
                if float(state.get("eta_min")) != float(optimization["scheduler_eta_min"]):
                    raise RuntimeError("scheduler eta_min drifted")
                if state.get("last_epoch") != optimization["scheduler_t_max"]:
                    raise RuntimeError(
                        f"scheduler completed {state.get('last_epoch')} steps; "
                        f"expected {optimization['scheduler_t_max']}"
                    )
                realized_schedulers.append(
                    {
                        "type": type(scheduler).__name__,
                        "interval": scheduler_config.interval,
                        "frequency": scheduler_config.frequency,
                        "state": _jsonable(state),
                    }
                )
            realized_optimizers = [
                {
                    "type": type(optimizer).__name__,
                    "defaults": _jsonable(optimizer.defaults),
                    "parameter_groups": [
                        {
                            "group_name": group.get("group_name"),
                            "lr": group["lr"],
                            "weight_decay": group["weight_decay"],
                            "parameter_tensors": len(group["params"]),
                            "parameters": sum(parameter.numel() for parameter in group["params"]),
                        }
                        for group in optimizer.param_groups
                    ],
                }
                for optimizer in trainer.optimizers
            ]

            checkpoint_path = checkpoint_dir / f"{run_id}_object.ckpt"
            trainer_path = checkpoint_dir / f"{run_id}_trainer.ckpt"
            replay_path = checkpoint_dir / f"{run_id}_replay_state.pt"
            _torch_save_exclusive(checkpoint_path, module)
            trainer_temporary = trainer_path.with_name(trainer_path.name + ".partial")
            if trainer_path.exists() or trainer_temporary.exists():
                raise FileExistsError(f"refusing to overwrite trainer checkpoint: {trainer_path}")
            trainer.save_checkpoint(str(trainer_temporary), weights_only=False)
            trainer_temporary.replace(trainer_path)
            replay_state = {
                "python_random_state": random.getstate(),
                "numpy_random_state": np.random.get_state(),
                "torch_cpu_rng_state": torch.get_rng_state(),
                "torch_cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "train_loader_generator_state": loader_state.train_generator.get_state(),
                "val_loader_generator_state": loader_state.val_generator.get_state(),
            }
            _torch_save_exclusive(replay_path, replay_state)
            _json_dump_exclusive(
                output_dir / "artifact_manifest.json",
                {
                    "schema_version": "pusht_predictor_transfer_artifacts.v1",
                    "run_id": run_id,
                    "checkpoint": {
                        "path": str(checkpoint_path),
                        "sha256": _sha256_file(checkpoint_path),
                        "size_bytes": checkpoint_path.stat().st_size,
                    },
                    "trainer_checkpoint": {
                        "path": str(trainer_path),
                        "sha256": _sha256_file(trainer_path),
                        "size_bytes": trainer_path.stat().st_size,
                    },
                    "replay_state": {
                        "path": str(replay_path),
                        "sha256": _sha256_file(replay_path),
                        "size_bytes": replay_path.stat().st_size,
                    },
                    "epoch_metrics": {
                        "path": str(metrics_path),
                        "sha256": _sha256_file(metrics_path),
                        "size_bytes": metrics_path.stat().st_size,
                    },
                    "sample_order_epochs": {
                        "path": str(order_path),
                        "sha256": _sha256_file(order_path),
                        "size_bytes": order_path.stat().st_size,
                    },
                    "amp_update_epochs": {
                        "path": str(amp_path),
                        "sha256": _sha256_file(amp_path),
                        "size_bytes": amp_path.stat().st_size,
                    },
                    "realized_optimizers": realized_optimizers,
                    "realized_schedulers": realized_schedulers,
                    "trainer_precision": str(trainer.precision),
                    "numerical_backend": dict(PUSHT_NUMERICAL_BACKEND),
                    "optimizer_steps_per_group": optimization["scheduler_t_max"],
                    "atomic_amp": {
                        "optimizer_count": len(trainer.optimizers),
                        "parameter_group_count": len(trainer.optimizers[0].param_groups),
                        "batches_completed": self.batches_completed,
                        "optimizer_updates_applied": self.optimizer_updates_applied,
                        "optimizer_updates_skipped": self.optimizer_updates_skipped,
                        "longest_consecutive_skip": self.longest_consecutive_skip,
                        "initial_grad_scale": self.initial_grad_scale,
                        "final_grad_scale": self.final_grad_scale,
                        "nonfinite_gradient_events": self.nonfinite_gradient_events,
                    },
                },
            )

        def on_validation_epoch_end(self, trainer: Any, module: Any) -> None:
            del module
            self._append_metrics(trainer, "val")

    return [ImmutableArtifactCallback()]


def _git_head(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for distribution in ("lightning", "stable-pretraining", "stable-worldmodel"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _parameter_manifest(world_model: Any) -> dict[str, Any]:
    predictor = world_model.model.predictor
    return {
        "predictor_parameters": sum(parameter.numel() for parameter in predictor.parameters()),
        "total_trainable_parameters": sum(
            parameter.numel() for parameter in world_model.parameters() if parameter.requires_grad
        ),
        "predictor_state_dict": {
            name: list(value.shape) for name, value in predictor.state_dict().items()
        },
    }


def _nonfinite_gradient_names(module: Any) -> list[str]:
    return [
        name
        for name, parameter in module.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]


def _assert_finite_trainable_parameters(module: Any) -> None:
    nonfinite = [
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad and not torch.isfinite(parameter).all()
    ]
    if nonfinite:
        raise FloatingPointError(f"non-finite trainable parameters: {', '.join(nonfinite[:8])}")


def _scaler_scale(trainer: Any) -> float | None:
    scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None)
    return None if scaler is None else float(scaler.get_scale())


def _optimizer_step_value(optimizer: Any) -> int:
    values: list[int] = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is not None:
            values.append(int(step.item() if torch.is_tensor(step) else step))
    return max(values, default=0)


def _update_amp_batch_audit(audit: Any, trainer: Any, module: Any) -> None:
    _assert_finite_trainable_parameters(module)
    if len(trainer.optimizers) != 1 or len(trainer.optimizers[0].param_groups) != 3:
        raise RuntimeError("AMP audit requires one optimizer with three parameter groups")
    step = _optimizer_step_value(trainer.optimizers[0])
    delta = step - audit._last_applied_step
    if delta not in (0, 1):
        raise RuntimeError(f"unexpected AdamW applied-step delta {delta}")
    audit.batches_completed += 1
    if delta == 1:
        audit.optimizer_updates_applied += 1
        audit._consecutive_skips = 0
    else:
        audit.optimizer_updates_skipped += 1
        audit._consecutive_skips += 1
        audit.longest_consecutive_skip = max(
            audit.longest_consecutive_skip, audit._consecutive_skips
        )
    audit._last_applied_step = step
    scale = _scaler_scale(trainer)
    if audit.initial_grad_scale is None:
        audit.initial_grad_scale = scale
    audit.final_grad_scale = scale


def run_training(
    config: Mapping[str, Any],
    raw_config: bytes,
    config_path: Path,
    train_seed: int,
    run_id: str,
    output_dir: Path,
    checkpoint_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    if train_seed != 42:
        raise ConfigurationError("the reported Push-T training uses In-JEPA with seed 42")
    output_dir = prepare_run_directory(output_dir, run_id, "output_dir")
    checkpoint_dir = prepare_run_directory(checkpoint_dir, run_id, "checkpoint_dir")
    cache_dir = cache_dir.expanduser().resolve()
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"cache_dir does not exist: {cache_dir}")
    try:
        realized_seed_policy = seed_everything(
            train_seed,
            config["reproducibility"],
        )
        verified_data = _verify_data_artifacts(config["data"])
        verified_videosaur_checkpoint = _verify_videosaur_checkpoint(config["videosaur"])
        _json_dump_exclusive(output_dir / "config.resolved.json", config)
        stack = _load_training_stack()
        stack["pl"].seed_everything(train_seed, workers=True)
        data_module, loader_state = build_data_module(config, train_seed, stack)
        world_model = build_world_model(config, train_seed, stack)

        project_root = PROJECT_ROOT
        provenance_start = {
            "schema_version": "pusht_predictor_transfer_provenance.v1",
            "status": "started",
            "experiment_id": config["experiment_id"],
            "run_id": run_id,
            "variant": "injepa",
            "method": "In-JEPA",
            "train_seed": train_seed,
            "output_dir": str(output_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "cache_dir": str(cache_dir),
            "config_path": str(config_path.expanduser().resolve()),
            "config_raw_sha256": _sha256_bytes(raw_config),
            "config_canonical_sha256": _sha256_bytes(_canonical_json_bytes(config)),
            "git_head": _git_head(project_root),
            "entrypoint_sha256": _sha256_file(Path(__file__).resolve()),
            "predictor_adapter_sha256": _sha256_file(
                project_root / "src/injepa/pusht_predictor_transfer.py"
            ),
            "dependencies": _dependency_versions(),
            "verified_data": verified_data,
            "verified_videosaur_checkpoint": verified_videosaur_checkpoint,
            "window_manifest": loader_state.window_manifest,
            "equal_setting": dict(config["equal_setting"]),
            "predictor_setting": dict(config["predictor"]),
            "optimization": dict(config["optimization"]),
            "trainer": dict(config["trainer"]),
            "numerical_backend": dict(PUSHT_NUMERICAL_BACKEND),
            "realized_seed_policy": realized_seed_policy,
            "parameters": _parameter_manifest(world_model),
        }
        _json_dump_exclusive(output_dir / "provenance_start.json", provenance_start)

        callbacks = _make_callbacks(
            stack,
            output_dir,
            checkpoint_dir,
            run_id,
            loader_state,
            config["optimization"],
        )
        trainer_config = config["trainer"]
        trainer = stack["pl"].Trainer(
            max_epochs=trainer_config["max_epochs"],
            accelerator=trainer_config["accelerator"],
            devices=trainer_config["devices"],
            precision=trainer_config["precision"],
            log_every_n_steps=trainer_config["log_every_n_steps"],
            num_sanity_val_steps=trainer_config["num_sanity_val_steps"],
            deterministic=True,
            callbacks=callbacks,
            logger=False,
            enable_checkpointing=False,
            default_root_dir=str(cache_dir),
        )
        trainer.fit(world_model, datamodule=data_module)

        manifest_path = output_dir / "artifact_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("training completed without final artifact manifest")
        final = {
            "schema_version": "pusht_predictor_transfer_provenance.v1",
            "status": "completed",
            "run_id": run_id,
            "variant": "injepa",
            "train_seed": train_seed,
            "global_step": int(trainer.global_step),
            "epochs_completed": trainer_config["max_epochs"],
            "trainer_precision": trainer_config["precision"],
            "numerical_backend": dict(PUSHT_NUMERICAL_BACKEND),
            "artifact_manifest_sha256": _sha256_file(manifest_path),
        }
        _json_dump_exclusive(output_dir / "provenance_final.json", final)
        return final
    except Exception as exc:
        failure_path = output_dir / "failure.json"
        if not failure_path.exists():
            _json_dump_exclusive(
                failure_path,
                {
                    "schema_version": "pusht_predictor_transfer_failure.v1",
                    "run_id": run_id,
                    "variant": "injepa",
                    "train_seed": train_seed,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        raise


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config, raw_config = load_config(args.config)
    validate_config(config)
    result = run_training(
        config,
        raw_config,
        args.config,
        42,
        "injepa",
        args.output_dir,
        args.checkpoint_dir,
        args.cache_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
