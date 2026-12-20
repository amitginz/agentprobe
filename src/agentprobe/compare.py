"""Statistical comparison of two runs on the same dataset.

Pass/fail outcomes are paired per task, so we use the exact McNemar test on the discordant
pairs rather than comparing two independent proportions. That is both more powerful and
correct for this design, and it needs nothing beyond the standard library.

Judges also give a score in [0, 1] (partial credit for `tool_called` and `token_f1`, a graded
score from `llm`). Pass/fail throws that away: an answer that drops from 0.9 to 0.6 still passes.
So the mean score change gets its own interval, from a paired bootstrap over tasks. The verdict
stays with McNemar; the score interval is reported next to it, and only when scores carry more
than pass/fail does.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .db import TaskResult

BOOTSTRAP_RESAMPLES = 5000


@dataclass
class RunStats:
    n: int
    pass_rate: float
    mean_cost_usd: float
    total_cost_usd: float
    mean_latency_ms: float
    p95_latency_ms: float
    errors: int


@dataclass
class ScoreComparison:
    baseline_mean: float
    candidate_mean: float
    delta: float  # candidate - baseline, mean over shared tasks
    ci_low: float
    ci_high: float
    confidence: float
    resamples: int
    significant: bool  # the interval excludes 0
    partial_credit: bool  # some score is not just 1 for a pass and 0 for a fail


@dataclass
class Comparison:
    common_tasks: int
    baseline: RunStats
    candidate: RunStats
    pass_rate_delta: float
    fixed: int  # failed in baseline, passes in candidate
    broken: int  # passed in baseline, fails in candidate
    p_value: float
    significant: bool
    verdict: str  # regression | improvement | no_significant_change
    scores: ScoreComparison | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def mcnemar_exact(broken: int, fixed: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = broken + fixed
    if n == 0:
        return 1.0
    k = min(broken, fixed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    confidence: float = 0.95,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-task differences.

    Tasks are resampled with replacement and each draw keeps a task's baseline and candidate
    together (the difference), which is what makes it paired. Seeded, so a report is reproducible.
    """
    if not diffs:
        raise ValueError("no paired tasks to resample")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    n = len(diffs)
    if all(d == diffs[0] for d in diffs):  # no spread, nothing to resample
        return diffs[0], diffs[0]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    tail = (1.0 - confidence) / 2
    lo = means[math.floor(tail * resamples)]
    hi = means[min(resamples - 1, math.ceil((1.0 - tail) * resamples) - 1)]
    return lo, hi


def compare_scores(
    baseline: list[TaskResult], candidate: list[TaskResult], confidence: float = 0.95, seed: int = 0
) -> ScoreComparison | None:
    """Mean score change on shared tasks, with a paired bootstrap interval."""
    base = {r.task_id: r for r in baseline}
    cand = {r.task_id: r for r in candidate}
    common = sorted(base.keys() & cand.keys())
    if not common:
        return None
    b_scores = [_score(base[t]) for t in common]
    c_scores = [_score(cand[t]) for t in common]
    diffs = [c - b for b, c in zip(b_scores, c_scores, strict=True)]
    lo, hi = paired_bootstrap_ci(diffs, confidence, seed=seed)
    rows = [base[t] for t in common] + [cand[t] for t in common]
    partial = any(_score(r) != (1.0 if r.passed else 0.0) for r in rows)
    delta = sum(diffs) / len(diffs)
    return ScoreComparison(
        baseline_mean=sum(b_scores) / len(common),
        candidate_mean=sum(c_scores) / len(common),
        delta=delta,
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        resamples=BOOTSTRAP_RESAMPLES,
        significant=lo > 0 or hi < 0,
        partial_credit=partial,
    )


def _score(r: TaskResult) -> float:
    """A result's score; one built in memory and never stored may not have one yet."""
    return float(r.score) if r.score is not None else (1.0 if r.passed else 0.0)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[idx]


def run_stats(results: list[TaskResult]) -> RunStats:
    n = len(results)
    if n == 0:
        return RunStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    total_cost = sum(r.cost_usd for r in results)
    latencies = [r.latency_ms for r in results if not r.error]
    return RunStats(
        n=n,
        pass_rate=sum(r.passed for r in results) / n,
        mean_cost_usd=total_cost / n,
        total_cost_usd=total_cost,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        p95_latency_ms=percentile(latencies, 0.95),
        errors=sum(1 for r in results if r.error),
    )


def compare_runs(
    baseline: list[TaskResult], candidate: list[TaskResult], alpha: float = 0.05
) -> Comparison:
    base = {r.task_id: r for r in baseline}
    cand = {r.task_id: r for r in candidate}
    common = sorted(base.keys() & cand.keys())
    b_res, c_res = [base[t] for t in common], [cand[t] for t in common]

    broken = sum(1 for t in common if base[t].passed and not cand[t].passed)
    fixed = sum(1 for t in common if not base[t].passed and cand[t].passed)
    p = mcnemar_exact(broken, fixed)
    significant = p < alpha

    if significant and broken > fixed:
        verdict = "regression"
    elif significant and fixed > broken:
        verdict = "improvement"
    else:
        verdict = "no_significant_change"

    b_stats, c_stats = run_stats(b_res), run_stats(c_res)
    return Comparison(
        common_tasks=len(common),
        baseline=b_stats,
        candidate=c_stats,
        pass_rate_delta=c_stats.pass_rate - b_stats.pass_rate,
        fixed=fixed,
        broken=broken,
        p_value=p,
        significant=significant,
        verdict=verdict,
        scores=compare_scores(b_res, c_res),
    )
