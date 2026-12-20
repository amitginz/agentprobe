"""Score-level comparison: the paired bootstrap interval and the token_f1 judge."""

import random

import pytest

import agentprobe
from agentprobe.agents import AgentResult
from agentprobe.ci import CIOutcome, render_markdown, write_github_outputs
from agentprobe.compare import compare_runs, compare_scores, paired_bootstrap_ci
from agentprobe.db import TaskResult
from agentprobe.judges import judge


def _res(task_id, passed, score):
    return TaskResult(task_id=task_id, passed=passed, score=score, latency_ms=1.0, cost_usd=0.0)


# --- the interval -----------------------------------------------------------------------


def test_interval_brackets_the_mean_and_is_reproducible():
    rng = random.Random(3)
    diffs = [rng.uniform(-0.5, 0.3) for _ in range(60)]
    lo, hi = paired_bootstrap_ci(diffs)
    mean = sum(diffs) / len(diffs)
    assert lo < mean < hi
    assert paired_bootstrap_ci(diffs) == (lo, hi)  # seeded
    assert paired_bootstrap_ci(diffs, confidence=0.99)[0] < lo  # wider at higher confidence


def test_no_spread_means_no_uncertainty_and_bad_input_is_refused():
    assert paired_bootstrap_ci([0.2] * 10) == (0.2, 0.2)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], confidence=1.0)


def test_interval_covers_the_true_mean_about_95_percent_of_the_time():
    """Simulate datasets with a known true score change and count how often the interval holds it."""
    rng, true_delta, n, sims, covered = random.Random(11), -0.05, 50, 200, 0
    for i in range(sims):
        diffs = [true_delta + rng.gauss(0, 0.2) for _ in range(n)]
        lo, hi = paired_bootstrap_ci(diffs, resamples=1000, seed=i)
        covered += lo <= true_delta <= hi
    assert 0.89 <= covered / sims <= 0.99  # percentile bootstrap runs slightly narrow at n = 50


# --- compare_runs ---------------------------------------------------------------------------


def test_binary_scores_are_flagged_as_adding_nothing():
    base = [_res(i, True, 1.0) for i in range(30)]
    cand = [_res(i, i >= 3, 1.0 if i >= 3 else 0.0) for i in range(30)]
    s = compare_runs(base, cand).scores
    assert s.partial_credit is False and s.delta == pytest.approx(-0.1)


def test_a_score_drop_that_pass_fail_cannot_see():
    """Every answer still clears the bar, so McNemar sees nothing; the scores show a real drop."""
    base = [_res(i, True, 0.9) for i in range(40)]
    cand = [_res(i, True, 0.6 + (i % 5) * 0.02) for i in range(40)]
    cmp = compare_runs(base, cand)
    assert cmp.verdict == "no_significant_change" and cmp.broken == cmp.fixed == 0
    s = cmp.scores
    assert s.partial_credit and s.significant and s.ci_high < 0
    assert s.delta == pytest.approx(-0.26)


def test_noise_around_zero_is_not_significant():
    rng = random.Random(5)
    base = [_res(i, True, 0.7) for i in range(30)]
    cand = [_res(i, True, min(1.0, max(0.0, 0.7 + rng.uniform(-0.1, 0.1)))) for i in range(30)]
    s = compare_scores(base, cand)
    assert s.ci_low < 0 < s.ci_high and not s.significant


def test_only_shared_tasks_are_paired():
    assert compare_scores([_res(1, True, 1.0)], [_res(2, True, 1.0)]) is None
    s = compare_scores([_res(1, True, 0.5), _res(2, True, 0.5)], [_res(2, True, 0.75)])
    assert s.delta == pytest.approx(0.25)


# --- reporting ------------------------------------------------------------------------------


def _outcome(base, cand):
    cmp = compare_runs(base, cand)
    return CIOutcome(cmp.verdict, cmp)


def test_report_shows_the_score_line_only_when_it_adds_something(tmp_path, monkeypatch):
    partial = _outcome([_res(i, True, 0.9) for i in range(40)], [_res(i, True, 0.6) for i in range(40)])
    md = render_markdown(partial)
    assert "| Mean score | 0.900 | 0.600 | -0.300 |" in md
    assert "paired bootstrap interval -0.300 to -0.300, excludes 0" in md
    binary = _outcome([_res(i, True, 1.0) for i in range(40)], [_res(i, i > 0, float(i > 0)) for i in range(40)])
    assert "Mean score" not in render_markdown(binary)

    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    write_github_outputs(partial, md)
    values = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert float(values["score-delta"]) == pytest.approx(-0.3) and values["score-ci-high"]


def test_python_api_exposes_scores():
    tasks = [{"input": f"q{i}", "expected": "the quick brown fox", "judge": "token_f1"} for i in range(30)]
    full = agentprobe.compare_agents(tasks, lambda q: "the quick brown fox", lambda q: "the quick fox")
    s = full.comparison.scores
    assert full.verdict == "no_significant_change"  # F1 0.86 still passes the 0.5 threshold
    assert s.partial_credit and s.significant and s.delta == pytest.approx(6 / 7 - 1)


# --- token_f1 -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "expected", "f1"),
    [
        ("Paris", "Paris", 1.0),
        ("The capital is Paris.", "Paris", 2 * (1 / 4) * 1 / (1 / 4 + 1)),
        ("Rome", "Paris", 0.0),
        ("", "", 1.0),
        ("", "Paris", 0.0),
        ("paris PARIS", "Paris", 2 * 0.5 * 1 / 1.5),
    ],
)
def test_token_f1(output, expected, f1):
    v = judge("token_f1", expected, {}, AgentResult(output=output))
    assert v.score == pytest.approx(f1) and v.passed == (f1 >= 0.5)


def test_token_f1_threshold_is_configurable():
    r = AgentResult(output="The capital is Paris.")
    assert not judge("token_f1", "Paris", {}, r).passed
    assert judge("token_f1", "Paris", {"threshold": 0.4}, r).passed
