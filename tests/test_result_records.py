from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_all_json_and_jsonl_parse() -> None:
    for directory in ("configs", "manifests", "results"):
        for path in sorted((ROOT / directory).rglob("*.json")):
            json.loads(path.read_text())
        for path in sorted((ROOT / directory).rglob("*.jsonl")):
            assert _jsonl(path), f"{path.relative_to(ROOT)} is empty"


def test_clevrer_direct_counts_and_seed_scope() -> None:
    claim = json.loads((ROOT / "results/clevrer_learned_mixer_counts.json").read_text())
    assert claim["scope"] == {
        "predictor_training_seed": 42,
        "aloe_training_seed": 42,
        "fixed_start_seed_hex": "0x13526b0",
        "evaluation_start_policy": "fixed_per_question_start",
        "training_windows": 19058,
        "optimizer_steps": 2220,
        "number_of_predictor_training_runs_in_reported_value": 1,
        "number_of_evaluation_starts_in_reported_value": 1,
    }
    expected = {
        "descriptive_accuracy": (51212, 54990, 93.13),
        "explanatory_accuracy_per_option": (29890, 30697, 97.37),
        "explanatory_accuracy_per_question": (7870, 8488, 92.72),
        "predictive_accuracy_per_option": (6647, 7114, 93.44),
        "predictive_accuracy_per_question": (3116, 3557, 87.60),
        "counterfactual_accuracy_per_option": (29593, 33051, 89.54),
        "counterfactual_accuracy_per_question": (6638, 9333, 71.12),
        "overall_accuracy": (68836, 76368, 90.14),
    }
    for name, (correct, total, percent) in expected.items():
        row = claim["metrics"][name]
        assert (row["correct"], row["total"], row["percent_reported"]) == (
            correct,
            total,
            percent,
        )
        assert round(100.0 * correct / total, 2) == percent


def test_movic_holdout_ids_and_rollout_aggregates() -> None:
    path = ROOT / "results/movic_rollout.csv"
    manifest = json.loads((ROOT / "manifests/movic/rollout_holdout.json").read_text())
    summary = json.loads((ROOT / "results/movic_rollout_summary.json").read_text())
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(manifest["video_ids"]) == len(set(manifest["video_ids"])) == 125
    expected = {(video_id, step) for video_id in manifest["video_ids"] for step in range(1, 18)}
    observed = {(row["video_id"], int(row["step"])) for row in rows}
    assert len(rows) == len(observed) == summary["source"]["data_rows"] == 2125
    assert observed == expected
    assert summary["protocol"]["training_seed"] == 42

    all_errors = [float(row["per_frame_hungarian_mse"]) for row in rows]
    final_errors = [
        float(row["per_frame_hungarian_mse"]) for row in rows if int(row["step"]) == 17
    ]
    assert len(final_errors) == len(manifest["video_ids"])
    per_frame = math.fsum(all_errors) / len(all_errors)
    final_step = math.fsum(final_errors) / len(final_errors)
    assert math.isclose(per_frame, 0.08997953556568555, rel_tol=0, abs_tol=2e-16)
    assert math.isclose(final_step, 0.11345960780579945, rel_tol=0, abs_tol=2e-16)
    assert math.isclose(
        summary["aggregates"]["per_frame_hungarian_mse_mean"], per_frame, rel_tol=0, abs_tol=2e-16
    )
    assert math.isclose(
        summary["aggregates"]["final_step_per_frame_hungarian_mse_mean"],
        final_step,
        rel_tol=0,
        abs_tol=2e-16,
    )


def test_pusht_recorded_evaluation() -> None:
    summary = json.loads((ROOT / "results/pusht_summary.json").read_text())
    checkpoint = "d36d06e5a1ee2090d53bae0aff5ad0d975d28f3fd4a7e50cecceb7ec517ad2a2"
    dataset_hash = "313a6631dde3a20f6540aca2521f5c41e49a3c5fa5bba04e76f50999bc987e10"
    recorded = summary["evaluation"]
    assert recorded["manifest_path"] == "manifests/pusht/evaluation.jsonl"
    assert recorded["result_path"] == "results/pusht_trials.jsonl"
    assert {path.name for path in (ROOT / "manifests/pusht").iterdir()} == {"evaluation.jsonl"}
    assert {path.name for path in (ROOT / "results").glob("pusht*")} == {
        "pusht_summary.json", "pusht_trials.jsonl",
    }
    manifest = _jsonl(ROOT / recorded["manifest_path"])
    results = _jsonl(ROOT / recorded["result_path"])
    assert len(manifest) == len(results) == 50
    manifest_ids = {row["eval_pair_id"] for row in manifest}
    result_ids = {row["eval_pair_id"] for row in results}
    assert len(manifest_ids) == len(result_ids) == 50
    assert manifest_ids == result_ids
    assert {row["eval_seed"] for row in manifest + results} == {recorded["seed"]} == {1}
    assert {row["checkpoint_sha256"] for row in results} == {checkpoint}
    assert {row["dataset_hash"] for row in manifest + results} == {dataset_hash}
    assert {row["eval_manifest_sha256"] for row in results} == {recorded["manifest_sha256"]}
    outcomes = [row["metrics"]["pusht_success_rate"] for row in results]
    assert set(outcomes) == {0, 1}
    assert sum(outcomes) == recorded["successes"] == 46
    assert recorded["trials"] == 50
    assert recorded["success_rate"] == 0.92


def test_result_index_paths_exist() -> None:
    claim_map = json.loads((ROOT / "results/index.json").read_text())
    path_fields = {"record", "raw_result"}
    list_fields = {"raw_results", "source_code"}
    for claim in claim_map["claims"]:
        for field in path_fields:
            if field in claim:
                assert (ROOT / claim[field]).is_file(), (field, claim[field])
        for field in list_fields:
            for relative in claim.get(field, []):
                assert (ROOT / relative).is_file(), (field, relative)


def test_configuration_source_paths_exist() -> None:
    for relative in ("configs/clevrer.json", "configs/movic.json"):
        config = json.loads((ROOT / relative).read_text())
        for name, binding in config["source_bindings"].items():
            path = ROOT / binding["path"]
            assert path.is_file(), (relative, name, binding["path"])


def test_result_filenames_use_benchmark_names() -> None:
    run_suffix = re.compile(r"(?:^|[-_])(?:h\d+|seed[-_]?\d+)(?=[-_.]|$)", re.IGNORECASE)
    for directory in ("configs", "experiments", "manifests", "results", "scripts", "src"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file():
                assert run_suffix.search(path.name) is None, path.relative_to(ROOT)
