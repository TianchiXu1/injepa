#!/usr/bin/env python3
"""Recompute the distributed single-training-seed In-JEPA results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MOVIC_STEPS = tuple(range(1, 18))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _count_clevrer_questions() -> dict[str, tuple[int, int]]:
    categories = ("descriptive", "explanatory", "predictive", "counterfactual")
    correct = dict.fromkeys(categories, 0)
    totals = dict.fromkeys(categories, 0)
    videos = set()
    with (RESULTS / "clevrer_validation_counts_by_video.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            video = int(row["video_id"])
            if video in videos or not 10000 <= video < 15000:
                raise ValueError(f"Unexpected or duplicate CLEVRER validation video: {video}")
            videos.add(video)
            for category in categories:
                solved = int(row[f"{category}_correct"])
                count = int(row[f"{category}_total"])
                if not 0 <= solved <= count:
                    raise ValueError(f"Invalid CLEVRER {category} counts for video {video}: {solved}/{count}")
                correct[category] += solved
                totals[category] += count
    if len(videos) != 5000:
        raise ValueError(f"Expected 5,000 CLEVRER validation videos, found {len(videos)}")

    metrics = {"descriptive_accuracy": (correct["descriptive"], totals["descriptive"])}
    for category in categories[1:]:
        metrics[f"{category}_accuracy_per_question"] = correct[category], totals[category]
    metrics["overall_accuracy"] = sum(correct.values()), sum(totals.values())
    return metrics


def recompute_clevrer_headline() -> dict[str, float]:
    """Calculate the accuracy row for one run with a learned mixer and K=4."""
    record = _load_json(RESULTS / "clevrer_learned_mixer_counts.json")
    question_counts = _count_clevrer_questions()
    accuracies = {}
    for metric, row in record["metrics"].items():
        recorded = row["correct"], row["total"]
        correct, total = question_counts.get(metric, recorded)
        if (correct, total) != recorded:
            raise ValueError(f"Per-video CLEVRER counts disagree with the recorded result for {metric}")
        if total <= 0 or not 0 <= correct <= total:
            raise ValueError(f"Invalid CLEVRER counts for {metric}: {correct}/{total}")
        accuracy = round(100.0 * correct / total, 2)
        if accuracy != row["percent_reported"]:
            raise ValueError(f"CLEVRER archived counts disagree for {metric}")
        accuracies[metric] = accuracy
    return accuracies


def load_movic_rollout(path: Path = RESULTS / "movic_rollout.csv") -> list[list[float]]:
    """Read the 125 holdout videos in lexical order with 17 errors per video."""
    split = _load_json(ROOT / "manifests/movic/rollout_holdout.json")
    videos = sorted(split["video_ids"])
    if len(videos) != 125 or len(set(videos)) != 125:
        raise ValueError("Expected 125 distinct IDs in the MOVi-C validation holdout")
    expected = {(video, step) for video in videos for step in MOVIC_STEPS}
    errors = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            step = int(row["step"])
            key = row["video_id"], step
            value = float(row["per_frame_hungarian_mse"])
            if key not in expected or key in errors or int(row["target_frame"]) != step + 6:
                raise ValueError(f"Invalid or duplicate MOVi-C video/step: {key}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid MOVi-C squared error for {key}")
            errors[key] = value
    if errors.keys() != expected:
        raise ValueError(f"MOVi-C rollout is missing {len(expected - errors.keys())} video/step records")
    return [[errors[video, step] for step in MOVIC_STEPS] for video in videos]


def recompute_movic_rollout() -> dict:
    """Calculate the In-JEPA point estimate over the held-out video records."""
    per_step = [mean(values) for values in zip(*load_movic_rollout())]
    summary = _load_json(RESULTS / "movic_rollout_summary.json")["aggregates"]
    all_steps, final_step = mean(per_step), per_step[-1]
    if not (
        math.isclose(all_steps, summary["per_frame_hungarian_mse_mean"], rel_tol=0, abs_tol=2e-16)
        and math.isclose(final_step, summary["final_step_per_frame_hungarian_mse_mean"], rel_tol=0, abs_tol=2e-16)
    ):
        raise ValueError("Recomputed MOVi-C MSE disagrees with the recorded result")
    return {"per_frame_mse": all_steps, "final_step_mse": final_step, "per_step_mse": per_step}


def _index_pusht_trials(rows: list[dict], seed: int) -> dict[str, dict]:
    trials = {row["eval_pair_id"]: row for row in rows}
    if len(rows) != 50 or len(trials) != 50 or {row["eval_seed"] for row in rows} != {seed}:
        raise ValueError(f"Expected 50 distinct Push-T trial IDs for evaluation seed {seed}")
    return trials


def recompute_pusht_planning() -> dict:
    """Join the recorded planning outcomes to the evaluation manifest."""
    summary = _load_json(RESULTS / "pusht_summary.json")
    training = summary["training"]
    evaluation = summary["evaluation"]
    seed = evaluation["seed"]
    manifest = _index_pusht_trials(_load_jsonl(ROOT / evaluation["manifest_path"]), seed)
    trials = _index_pusht_trials(_load_jsonl(ROOT / evaluation["result_path"]), seed)
    if trials.keys() != manifest.keys():
        missing, extra = manifest.keys() - trials.keys(), trials.keys() - manifest.keys()
        raise ValueError(f"Push-T evaluation has {len(missing)} missing and {len(extra)} extra trial IDs")

    fields = ("trial_index", "dataset_row", "episode_id", "start_step", "goal_step", "goal_id", "initial_state_hash")
    successes = 0
    for pair_id, trial in trials.items():
        if any(trial[field] != manifest[pair_id][field] for field in fields):
            raise ValueError(f"Inconsistent Push-T manifest metadata for trial {pair_id}")
        if (
            trial["method"] != "In-JEPA"
            or trial["checkpoint_sha256"] != training["checkpoint_sha256"]
            or trial["dataset_hash"] != evaluation["dataset_hash"]
            or trial["eval_manifest_sha256"] != evaluation["manifest_sha256"]
        ):
            raise ValueError(f"Inconsistent Push-T experiment inputs for trial {pair_id}")
        outcome = trial["metrics"]["pusht_success_rate"]
        if outcome not in (0, 1):
            raise ValueError(f"Push-T trial {pair_id} has a nonbinary outcome: {outcome}")
        successes += int(outcome)

    total = len(trials)
    if (successes, total) != (evaluation["successes"], evaluation["trials"]):
        raise ValueError("Recomputed Push-T success count disagrees with the recorded result")
    return {
        "training_seed": training["training_seed"],
        "evaluation_seed": seed,
        "successes": successes,
        "total": total,
        "success_rate_percent": round(100 * successes / total, 2),
    }


def render_markdown(clevrer: dict, movic: dict, pusht: dict) -> str:
    lines = [
        "# Inertial-JEPA results",
        "",
        "The released results use one training seed (42) for each benchmark.",
        "",
        "## CLEVRER",
        "",
        "Single-run accuracy with interaction-aware sampling, a learned mixer, and a maximum of four residual tokens.",
        "Question accuracy uses counts from 5,000 validation videos. Per-option accuracy uses the recorded option counts.",
        "",
        "| Metric | Accuracy (%) |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {metric.replace('_', ' ').capitalize()} | {value:.2f} |" for metric, value in clevrer.items())
    lines.extend([
        "",
        "## Push-T",
        "",
        "One trained checkpoint evaluated on 50 trajectories.",
        "",
        "| Evaluation seed | Successful trajectories | Evaluated trajectories | Success (%) |",
        "| --- | ---: | ---: | ---: |",
        f"| {pusht['evaluation_seed']} | {pusht['successes']} | {pusht['total']} | {pusht['success_rate_percent']:.2f} |",
        "",
        "## MOVi-C",
        "",
        "Per-frame Hungarian-matched latent MSE over 125 holdout videos and 17 recursive forecast steps.",
        "",
        "| All-step mean MSE | Step 17 mean MSE |",
        "| ---: | ---: |",
        f"| {movic['per_frame_mse']:.5f} | {movic['final_step_mse']:.5f} |",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/tables"), help="Directory for Markdown and JSON summaries.")
    args = parser.parse_args()

    clevrer = recompute_clevrer_headline()
    movic = recompute_movic_rollout()
    pusht = recompute_pusht_planning()
    args.output.mkdir(parents=True, exist_ok=True)
    markdown_path = args.output / "paper_tables.md"
    json_path = args.output / "paper_tables.json"
    markdown_path.write_text(render_markdown(clevrer, movic, pusht), encoding="utf-8")
    json_path.write_text(
        json.dumps({
            "clevrer_single_run_accuracy_percent": clevrer,
            "pusht_planning": pusht,
            "movic_holdout_rollout": movic,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {markdown_path} and {json_path}")


if __name__ == "__main__":
    main()
