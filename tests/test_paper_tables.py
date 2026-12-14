from __future__ import annotations

from scripts.reproduce_tables import (
    recompute_clevrer_headline,
    recompute_movic_rollout,
    recompute_pusht_planning,
    render_markdown,
)


def test_injepa_paper_results_and_reproduction() -> None:
    clevrer = recompute_clevrer_headline()
    movic = recompute_movic_rollout()
    pusht = recompute_pusht_planning()
    assert clevrer["overall_accuracy"] == 90.14
    assert clevrer["counterfactual_accuracy_per_question"] == 71.12
    assert len(movic["per_step_mse"]) == 17
    assert round(movic["final_step_mse"], 5) == 0.11346
    assert pusht["training_seed"] == 42
    assert pusht["evaluation_seed"] == 1
    assert pusht["successes"] == 46 and pusht["total"] == 50
    md = render_markdown(clevrer, movic, pusht)
    assert "90.14" in md and "92.00" in md and "0.11346" in md
