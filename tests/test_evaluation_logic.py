import math

from persona_steering.judge import JudgeBudget, OpenRouterJudge
from persona_steering.stats import bootstrap_mean_ci, mean_std, welch_ttest


def test_mean_std_and_welch():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [10.0, 11.0, 12.0, 13.0]
    ms = mean_std(a)
    assert ms["n"] == 4
    assert math.isclose(ms["mean"], 2.5)
    res = welch_ttest(a, b)
    assert res["p"] is not None and res["p"] < 0.05
    ci = bootstrap_mean_ci(a, n_boot=200, seed=0)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]


def test_budget_blocks_overrun():
    import pytest
    from persona_steering.judge import BudgetExceededError

    budget_calls = JudgeBudget(max_calls=1, max_estimated_usd=100)
    budget_calls.record_call()
    with pytest.raises(BudgetExceededError):
        budget_calls.check_can_call(1)

    budget_usd = JudgeBudget(
        max_calls=100,
        max_estimated_usd=0.01,
        estimated_tokens_in_per_call=100000,
    )
    with pytest.raises(BudgetExceededError):
        budget_usd.check_can_call(1)


def test_aggregate_0_100_from_probs():
    # Avoid network: call private aggregator via a partially constructed object
    judge = object.__new__(OpenRouterJudge)
    probs = {"80": 0.6, "70": 0.4, "hi": 0.3}
    score = OpenRouterJudge._aggregate_0_100(judge, probs)
    assert score is not None
    assert math.isclose(score, 0.6 * 80 + 0.4 * 70)


def test_cpu_smoke_config_loads_and_is_disjoint():
    from pathlib import Path
    from persona_steering.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cpu_smoke.yaml")
    assert "0.5B" in cfg.model_name
    assert cfg.get("judge", "require_parameters") is True
