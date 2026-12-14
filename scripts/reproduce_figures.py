#!/usr/bin/env python3
"""Reproduce the In-JEPA MOVi-C rollout curve from per-video error records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .reproduce_tables import MOVIC_STEPS, load_movic_rollout
else:
    from reproduce_tables import MOVIC_STEPS, load_movic_rollout

BOOTSTRAP_DRAWS = 5000
# Preserve the original draw sequence used for the published interval.
BOOTSTRAP_SEED = 0x1352777
CURVE_COLOR = "#D55E00"


def aggregate_curve_data() -> dict:
    """Compute the mean and percentile bootstrap interval at each forecast step."""
    values = np.asarray(load_movic_rollout())
    videos = values.shape[0]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_videos = rng.integers(0, videos, size=(BOOTSTRAP_DRAWS, videos))
    draws = values[sampled_videos].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "partition": "history_holdout",
        "training_seed": 42,
        "videos": videos,
        "rollout_steps": list(MOVIC_STEPS),
        "series": {
            "injepa": {
                "per_frame_hungarian_mse": values.mean(axis=0).tolist(),
                "bootstrap_95ci_lower": lower.tolist(),
                "bootstrap_95ci_upper": upper.tolist(),
            }
        },
    }


def render_rollout(series: dict, destination: Path) -> None:
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.linewidth": 0.72,
        "pdf.fonttype": 42,
    })
    fig, axis = plt.subplots(figsize=(3.31, 2.06), layout="constrained")
    axis.set_xlim(0.7, 17.3)
    axis.set_ylim(0.015, 0.13)
    axis.set_xticks([1, 5, 9, 13, 17])
    axis.set_yticks([0.02, 0.05, 0.08, 0.11])
    axis.set_xlabel("Rollout step")
    axis.set_ylabel("Per-frame Hungarian MSE")
    axis.grid(axis="y", color="#CFCFCF", linewidth=0.5, alpha=0.72)
    axis.fill_between(
        MOVIC_STEPS, series["bootstrap_95ci_lower"], series["bootstrap_95ci_upper"],
        color=CURVE_COLOR, alpha=0.13, linewidth=0, zorder=1,
    )
    axis.plot(
        MOVIC_STEPS, series["per_frame_hungarian_mse"], label="In-JEPA",
        color=CURVE_COLOR, linewidth=1.55, marker="o", markersize=3.3,
        markevery=[0, 4, 8, 12, 16], zorder=2,
    )
    axis.legend(loc="upper left", frameon=False)
    fig.savefig(destination, metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    data = aggregate_curve_data()
    args.output.mkdir(parents=True, exist_ok=True)
    render_rollout(data["series"]["injepa"], args.output / "movic_rollout.pdf")
    (args.output / "movic_rollout.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
