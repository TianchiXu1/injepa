#!/usr/bin/env python3
"""ID-preserving Push-T evaluator for In-JEPA planning.

The heavy evaluation stack is imported lazily so manifest and coverage checks can
run in a lightweight test environment.  Every output row carries the explicit
pairing key required by the recorded evaluation protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import MethodType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


PAIRING_FIELDS = (
    "dataset_hash",
    "episode_id",
    "start_step",
    "goal_id",
    "initial_state_hash",
    "eval_seed",
    "trial_index",
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value: Any) -> str:
    array = np.asarray(value)
    if array.dtype.hasobject:
        payload = canonical_json(array.tolist())
    else:
        normalized = np.ascontiguousarray(array)
        payload = normalized.tobytes(order="C")
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(canonical_json(list(array.shape)))
    digest.update(payload)
    return digest.hexdigest()


def pair_id(row: Mapping[str, Any]) -> str:
    payload = {field: row[field] for field in PAIRING_FIELDS}
    return "pusht-" + hashlib.sha256(canonical_json(payload)).hexdigest()


def write_json_exclusive(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(output, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def write_jsonl_exclusive(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(output, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(dict(row), sort_keys=True, separators=(",", ":")) + "\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected one JSON object per line")
            rows.append(value)
    return rows


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _episode_step_index(episodes: Sequence[Any], steps: Sequence[Any]) -> dict[tuple[Any, int], int]:
    if len(episodes) != len(steps):
        raise ValueError("episodes and steps must have equal length")
    index: dict[tuple[Any, int], int] = {}
    for row_index, (episode, step) in enumerate(zip(episodes, steps)):
        key = (_scalar(episode), int(_scalar(step)))
        if key in index:
            raise ValueError(f"duplicate dataset episode/step row: {key}")
        index[key] = row_index
    return index


def validate_pair_rows(
    rows: Sequence[Mapping[str, Any]], *, expected_count: int | None = None, expected_seed: int | None = None
) -> None:
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"pair coverage mismatch: expected {expected_count}, got {len(rows)}")
    ids: set[str] = set()
    trials: set[int] = set()
    dataset_hashes: set[str] = set()
    for index, row in enumerate(rows):
        missing = [field for field in (*PAIRING_FIELDS, "eval_pair_id", "dataset_row", "goal_step") if field not in row]
        if missing:
            raise ValueError(f"row {index} missing fields: {missing}")
        expected_id = pair_id(row)
        if row["eval_pair_id"] != expected_id:
            raise ValueError(f"row {index} has stale eval_pair_id")
        if expected_id in ids:
            raise ValueError(f"duplicate eval_pair_id: {expected_id}")
        ids.add(expected_id)
        trial = int(row["trial_index"])
        if trial in trials:
            raise ValueError(f"duplicate trial_index: {trial}")
        trials.add(trial)
        dataset_hashes.add(str(row["dataset_hash"]))
        if expected_seed is not None and int(row["eval_seed"]) != expected_seed:
            raise ValueError(f"Unexpected evaluation seed in manifest row {index}")
    if len(dataset_hashes) != 1:
        raise ValueError(f"manifest mixes dataset hashes: {sorted(dataset_hashes)}")
    if expected_count is not None and trials != set(range(expected_count)):
        raise ValueError("trial_index coverage is not exactly 0..N-1")


def _load_dataset(dataset_path: str):
    import datasets

    dataset = datasets.load_from_disk(dataset_path)
    # Recent ``datasets`` versions route a *dataset-wide* NumPy formatter
    # through torchcodec, including the unused video feature.  Restrict the
    # formatter to the numeric columns evaluation actually consumes, retaining
    # the original NumPy serialization used to create the frozen manifests.
    numeric_columns = [
        column
        for column in ("episode_idx", "step_idx", "state", "goal_state", "action", "proprio")
        if column in dataset.column_names
    ]
    # ``columns=...`` alone leaves the video feature in the Arrow table under
    # some datasets builds, so the formatter can still import torchcodec.
    # Select the numeric table first; this preserves the original NumPy values
    # (and therefore the frozen state hashes) without any video decoder path.
    return dataset.select_columns(numeric_columns).with_format("numpy")


def _image_transform():
    import torch
    import stable_pretraining as spt
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=196),
            transforms.CenterCrop(size=196),
        ]
    )


def _scan_cost_model(module):
    import torch

    if hasattr(module, "get_cost"):
        return module.eval() if isinstance(module, torch.nn.Module) else module
    if hasattr(module, "children"):
        for child in module.children():
            result = _scan_cost_model(child)
            if result is not None:
                return result
    return None


def _load_cost_model(checkpoint_path: str, device: str):
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = _scan_cost_model(checkpoint)
    if model is None:
        raise RuntimeError("checkpoint contains no cost model")
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def _record_actions(policy, sink: list[np.ndarray]) -> None:
    original = policy.get_action

    def wrapped(self, info_dict, **kwargs):
        action = original(info_dict, **kwargs)
        sink.append(np.asarray(action).copy())
        return action

    policy.get_action = MethodType(wrapped, policy)


def _verify_manifest_against_dataset(rows: Sequence[Mapping[str, Any]], dataset) -> None:
    episodes = dataset["episode_idx"][:]
    steps = dataset["step_idx"][:]
    states = dataset["state"][:]
    index = _episode_step_index(episodes, steps)
    for row in rows:
        key = (row["episode_id"], int(row["start_step"]))
        dataset_row = index.get(key)
        if dataset_row is None:
            raise ValueError(f"manifest row absent from dataset: {key}")
        if dataset_row != int(row["dataset_row"]):
            raise ValueError(f"dataset row drift for {key}: manifest={row['dataset_row']} actual={dataset_row}")
        if array_sha256(states[dataset_row]) != row["initial_state_hash"]:
            raise ValueError(f"initial state hash drift for {key}")


def command_evaluate(args: argparse.Namespace) -> None:
    import hydra
    import stable_worldmodel as swm
    import torch
    from omegaconf import OmegaConf
    from sklearn import preprocessing

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows = read_jsonl(args.eval_manifest)
    validate_pair_rows(rows, expected_count=cfg["trials"], expected_seed=cfg["eval_seed"])
    dataset = _load_dataset(cfg["dataset_path"])
    _verify_manifest_against_dataset(rows, dataset)
    if {row["dataset_hash"] for row in rows} != {cfg["dataset_hash"]}:
        raise ValueError("manifest dataset hash does not match resolved config")
    checkpoint_hash = sha256_file(cfg["checkpoint_path"])
    if checkpoint_hash != cfg["checkpoint_sha256"]:
        raise ValueError(
            "checkpoint hash mismatch: "
            f"expected={cfg['checkpoint_sha256']} actual={checkpoint_hash}"
        )

    world_cfg = dict(cfg["world"])
    world_cfg["num_envs"] = len(rows)
    world_cfg["max_episode_steps"] = 2 * int(cfg["eval_budget"])
    world = swm.World(**world_cfg, image_shape=(224, 224), render_mode="rgb_array")

    action_process = preprocessing.StandardScaler().fit(dataset["action"][:])
    proprio_process = preprocessing.StandardScaler().fit(dataset["proprio"][:])
    process = {"action": action_process, "proprio": proprio_process, "goal_proprio": proprio_process}
    transform = {"pixels": _image_transform(), "goal": _image_transform()}

    model = _load_cost_model(cfg["checkpoint_path"], cfg.get("device", "cuda"))
    solver_cfg = OmegaConf.create(cfg["solver"])
    solver = hydra.utils.instantiate(solver_cfg, model=model)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**cfg["plan_config"]),
        process=process,
        transform=transform,
    )
    action_steps: list[np.ndarray] = []
    _record_actions(policy, action_steps)
    world.set_policy(policy)

    evaluation_dataset = swm.data.VideoDataset(cfg["dataset_name"], cache_dir=cfg["cache_dir"])

    torch.manual_seed(int(cfg["eval_seed"]))
    torch.cuda.manual_seed_all(int(cfg["eval_seed"]))
    result = world.evaluate_from_dataset(
        evaluation_dataset,
        start_steps=[int(row["start_step"]) for row in rows],
        goal_offset_steps=int(cfg["goal_offset_steps"]),
        eval_budget=int(cfg["eval_budget"]),
        episodes_idx=[row["episode_id"] for row in rows],
        callables={"_set_state": "state", "_set_goal_state": "goal_state"},
    )
    successes = np.asarray(result["episode_successes"], dtype=np.bool_)
    if successes.shape != (len(rows),):
        raise ValueError(f"episode success coverage mismatch: {successes.shape}")
    if not action_steps:
        raise ValueError("evaluation produced no actions")
    actions = np.stack(action_steps, axis=0)
    if actions.shape[1] != len(rows):
        raise ValueError(f"action trace coverage mismatch: {actions.shape}")

    manifest_hash = sha256_file(args.eval_manifest)
    output_rows: list[dict[str, Any]] = []
    for index, (row, success) in enumerate(zip(rows, successes.tolist())):
        action_hash = array_sha256(actions[:, index])
        output_rows.append(
            {
                **dict(row),
                "sample_id": row["eval_pair_id"],
                "cluster_id": row["initial_state_hash"],
                "method": cfg["method"],
                "checkpoint_sha256": checkpoint_hash,
                "eval_manifest_sha256": manifest_hash,
                "action_sequence_sha256": action_hash,
                "metrics": {cfg["primary_metric"]: float(bool(success))},
            }
        )
    write_jsonl_exclusive(args.output_jsonl, output_rows)
    summary = {
        "schema_version": "pusht-evaluation-v1",
        "method": cfg["method"],
        "eval_seed": int(cfg["eval_seed"]),
        "trials": len(rows),
        "successes": int(successes.sum()),
        "success_rate": float(successes.mean()),
        "checkpoint_sha256": checkpoint_hash,
        "eval_manifest_sha256": manifest_hash,
        "per_trial_sha256": sha256_file(args.output_jsonl),
    }
    write_json_exclusive(args.output_summary, summary)
    print(json.dumps(summary, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    command_evaluate(parser.parse_args())
