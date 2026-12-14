#!/usr/bin/env python3
"""Evaluate In-JEPA on the released Push-T trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests/pusht/evaluation.jsonl"
MANIFEST_IDENTITY = "301a80d5c71838804eb45efe43e45851550bd34b952886157084e3fe163103e6"
DATASET_IDENTITY = "313a6631dde3a20f6540aca2521f5c41e49a3c5fa5bba04e76f50999bc987e10"
EVALUATION_SEED = 1
TRAJECTORIES = 50


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def evaluation_config(args: argparse.Namespace) -> dict:
    return {
        "method": "In-JEPA",
        "cache_dir": str(args.cache_dir),
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": args.checkpoint_sha256,
        "dataset_hash": DATASET_IDENTITY,
        "dataset_name": "pusht_expert_train",
        "dataset_path": str(args.dataset_path),
        "device": "cuda",
        "eval_budget": 50,
        "eval_seed": EVALUATION_SEED,
        "goal_offset_steps": 25,
        "plan_config": {"action_block": 5, "horizon": 5, "receding_horizon": 5},
        "primary_metric": "pusht_success_rate",
        "solver": {
            "_target_": "stable_worldmodel.solver.CEMSolver",
            "batch_size": 1,
            "device": "cuda",
            "n_steps": 30,
            "num_samples": 300,
            "seed": EVALUATION_SEED,
            "topk": 30,
            "var_scale": 1.0,
        },
        "trials": TRAJECTORIES,
        "world": {"env_name": "swm/PushT-v1", "frame_skip": 1, "history_size": 1},
    }


def validate_rollouts(output: Path, manifest: list[dict]) -> None:
    rows = read_rows(output / "trials.jsonl")
    summary = json.loads((output / "metrics.json").read_text())
    history = json.loads((output / "history.json").read_text())
    planning = json.loads((output / "planning.json").read_text())
    expected = [row["eval_pair_id"] for row in manifest]
    observed = [row["eval_pair_id"] for row in rows]
    if len(set(observed)) != TRAJECTORIES or observed != expected:
        raise RuntimeError("Evaluation trajectory IDs differ from the released manifest")
    successes = [row["metrics"]["pusht_success_rate"] for row in rows]
    if any(value not in (0, 1) for value in successes):
        raise RuntimeError("Expected binary trajectory outcomes")
    if summary["trials"] != TRAJECTORIES or summary["successes"] != sum(successes):
        raise RuntimeError("Evaluation totals differ from the trajectory outcomes")
    if history["history_size"] != 3 or planning["pixels_shape"][2] != 3:
        raise RuntimeError("The planner must receive three observed states")
    if planning["candidate_action_shape"][2] != 5 or planning["augmented_action_shape"][2] != 7:
        raise RuntimeError("Expected two observed and five candidate action blocks")
    context_window = planning["original_context_window"]
    if context_window is not None and planning["effective_context_window"] != 3:
        raise RuntimeError("Expected a three-state rolling context window")
    sources = history["replan_sources"]
    if not sources or sources[0] != "causal_dataset_prefix" or any(
        source not in {"actual_online_history", "actual_online_history_with_causal_prefix"}
        for source in sources[1:]
    ):
        raise RuntimeError("Planning history did not follow the causal observation sequence")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name in ("checkpoint", "cache_dir", "dataset_path", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    manifest = read_rows(MANIFEST)
    if len(manifest) != TRAJECTORIES or hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_IDENTITY:
        raise ValueError("The released Push-T trajectory manifest changed")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    config = output / "evaluation.json"
    write_json(config, evaluation_config(args))
    command = [
        sys.executable, str(Path(__file__).with_name("planning.py")),
        "--config", str(config), "--eval-manifest", str(MANIFEST),
        "--output-jsonl", str(output / "trials.jsonl"),
        "--output-summary", str(output / "metrics.json"),
    ]
    env = dict(os.environ)
    env.update({
        "PUSHT_EVAL_CODE_ROOT": str(ROOT),
        "PUSHT_WARM_AUDIT_PATH": str(output / "history.json"),
        "PUSHT_WARM_MODEL_AUDIT_PATH": str(output / "planning.json"),
        "PYTHONHASHSEED": "42",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    log = output / "evaluation.log"
    with log.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        print(f"Evaluation exited with code {completed.returncode}. See {log}", file=sys.stderr)
        return completed.returncode
    validate_rollouts(output, manifest)
    print((output / "metrics.json").read_text(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
