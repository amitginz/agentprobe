"""Python API: evaluate and compare agents in-process, without a server or a database to manage.

    from agentprobe import evaluate, compare_agents, assert_no_regression

    def my_agent(question: str) -> str: ...

    result = evaluate("evals/support.json", my_agent)
    print(result.pass_rate, [t.input for t in result.failures])

    assert_no_regression("evals/support.json", baseline=old_agent, candidate=my_agent)

An agent can be a function (`str -> str | dict | AgentResult`), an object with a
`run(task_input, expected)` method, or a spec string (`mock:...`, `http:...`, `python:mod:func`).
Each call uses a throwaway SQLite database, so results are not kept; use the CLI or the service
for history and the dashboard.

The functions run with the same runner, judges and statistics as the CLI and the GitHub Action,
and keep the same three outcomes: a passing check, a failing one (`AssertionError`), and no
verdict at all (`InfrastructureError`) when an endpoint is down or too many tasks errored, so an
outage is never reported as "the agent got worse".
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from .agents import Agent, as_agent, describe_callable
from .ci import _health
from .compare import Comparison, RunStats, compare_runs, run_stats
from .db import Database, Run, Task

AgentLike = Agent | Callable[[str], Any] | str
DatasetLike = str | os.PathLike | dict | list


class InfrastructureError(RuntimeError):
    """No verdict could be reached: a run failed or too many tasks errored."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("agentprobe: no verdict, " + "; ".join(problems))


@dataclass
class TaskOutcome:
    task_id: int
    input: str
    expected: str
    output: str
    passed: bool
    error: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass
class Evaluation:
    agent: str
    status: str
    tasks: list[TaskOutcome]
    stats: RunStats
    problems: list[str] = field(default_factory=list)
    run_id: int = field(default=0, repr=False)

    @property
    def pass_rate(self) -> float:
        return self.stats.pass_rate

    @property
    def passed(self) -> int:
        return sum(t.passed for t in self.tasks)

    @property
    def failures(self) -> list[TaskOutcome]:
        return [t for t in self.tasks if not t.passed]


@dataclass
class ComparisonResult:
    baseline: Evaluation
    candidate: Evaluation
    comparison: Comparison | None
    broken: list[tuple[TaskOutcome, TaskOutcome]]  # (baseline, candidate) pairs
    fixed: list[tuple[TaskOutcome, TaskOutcome]]
    problems: list[str] = field(default_factory=list)
    alpha: float = 0.05

    @property
    def verdict(self) -> str:
        """regression | improvement | no_significant_change | infrastructure_error"""
        return "infrastructure_error" if self.comparison is None else self.comparison.verdict

    @property
    def p_value(self) -> float | None:
        return None if self.comparison is None else self.comparison.p_value


def evaluate(
    dataset: DatasetLike,
    agent: AgentLike,
    *,
    concurrency: int = 4,
    retries: int = 1,
    budget_usd: float | None = None,
) -> Evaluation:
    """Run one agent over a dataset and return every task's outcome.

    The agent is called from `concurrency` threads at once; pass `concurrency=1` if it is not
    thread-safe.
    """
    data = _dataset_dict(dataset)
    with _scratch_db() as db:
        return _evaluate(db, data, agent, "agent", concurrency, retries, budget_usd)


def compare_agents(
    dataset: DatasetLike,
    baseline: AgentLike,
    candidate: AgentLike,
    *,
    alpha: float = 0.05,
    concurrency: int = 4,
    retries: int = 1,
    budget_usd: float | None = None,
) -> ComparisonResult:
    """Run both agents on the same tasks (one after the other) and compare them with the paired
    exact McNemar test."""
    data = _dataset_dict(dataset)
    with _scratch_db() as db:
        base = _evaluate(db, data, baseline, "baseline", concurrency, retries, budget_usd)
        cand = _evaluate(db, data, candidate, "candidate", concurrency, retries, budget_usd)
        problems = base.problems + cand.problems
        if problems:
            return ComparisonResult(base, cand, None, [], [], problems, alpha)
        with db.session() as s:
            b_run, c_run = s.get(Run, base.run_id), s.get(Run, cand.run_id)
            cmp = compare_runs(list(b_run.results), list(c_run.results), alpha)
        cand_by_id = {t.task_id: t for t in cand.tasks}
        pairs = [(b, cand_by_id[b.task_id]) for b in base.tasks if b.task_id in cand_by_id]
        broken = [(b, c) for b, c in pairs if b.passed and not c.passed]
        fixed = [(b, c) for b, c in pairs if not b.passed and c.passed]
        return ComparisonResult(base, cand, cmp, broken, fixed, [], alpha)


def assert_pass_rate(dataset: DatasetLike, agent: AgentLike, min_pass_rate: float, **kwargs) -> Evaluation:
    """Fail unless the agent passes at least `min_pass_rate` of the tasks.

    This is a fixed threshold, not a statistical test; use `assert_no_regression` to compare
    two versions.
    """
    result = evaluate(dataset, agent, **kwargs)
    check_pass_rate(result, min_pass_rate)
    return result


def assert_no_regression(
    dataset: DatasetLike, baseline: AgentLike, candidate: AgentLike, **kwargs
) -> ComparisonResult:
    """Fail if the candidate is significantly worse than the baseline on the same tasks."""
    result = compare_agents(dataset, baseline, candidate, **kwargs)
    check_no_regression(result)
    return result


def check_pass_rate(result: Evaluation, min_pass_rate: float) -> None:
    if not 0.0 <= min_pass_rate <= 1.0:
        raise ValueError("min_pass_rate must be between 0 and 1")
    if result.problems:
        raise InfrastructureError(result.problems)
    if result.pass_rate < min_pass_rate:
        lines = [
            (
                f"agentprobe: pass rate {result.pass_rate:.1%} is below the required "
                f"{min_pass_rate:.1%} ({result.passed}/{len(result.tasks)} passed, "
                f"{result.stats.errors} errored)"
            ),
            "Failed tasks:",
            *(_describe(t) for t in result.failures[:10]),
        ]
        if len(result.failures) > 10:
            lines.append(f"  ...and {len(result.failures) - 10} more")
        raise AssertionError("\n".join(lines))


def check_no_regression(result: ComparisonResult) -> None:
    if result.comparison is None:
        raise InfrastructureError(result.problems)
    c = result.comparison
    if c.verdict == "regression":
        lines = [
            (
                f"agentprobe: significant regression, pass rate {c.baseline.pass_rate:.1%} -> "
                f"{c.candidate.pass_rate:.1%} ({c.broken} broke, {c.fixed} fixed, exact McNemar "
                f"p = {c.p_value:.4f} < alpha {result.alpha})"
            ),
            "Tasks the candidate broke:",
            *(_describe(cand, base.output) for base, cand in result.broken[:10]),
        ]
        if len(result.broken) > 10:
            lines.append(f"  ...and {len(result.broken) - 10} more")
        raise AssertionError("\n".join(lines))


# ---------- internals ----------


class _scratch_db:
    """A throwaway SQLite file (not :memory:, which would give each thread its own database)."""

    def __enter__(self) -> Database:
        self._dir = tempfile.TemporaryDirectory(prefix="agentprobe-")
        self._db = Database(f"sqlite:///{os.path.join(self._dir.name, 'eval.db')}")
        return self._db

    def __exit__(self, *exc) -> None:
        self._db.engine.dispose()
        self._dir.cleanup()


def _dataset_dict(dataset: DatasetLike) -> dict:
    if isinstance(dataset, (str, os.PathLike)):
        with open(dataset) as fh:
            data = json.load(fh)
    elif isinstance(dataset, list):
        data = {"name": "inline", "tasks": dataset}
    elif isinstance(dataset, dict):
        data = dataset
    else:
        raise TypeError(f"dataset must be a path, a dict or a list of tasks, got {type(dataset).__name__}")
    if not data.get("tasks"):
        raise ValueError("dataset has no tasks")
    return {"name": data.get("name") or "inline", "tasks": data["tasks"]}


def _evaluate(
    db: Database,
    data: dict,
    agent: AgentLike,
    role: str,
    concurrency: int,
    retries: int,
    budget: float | None,
) -> Evaluation:
    from .cli import store_dataset
    from .runner import execute_run

    agent_obj = as_agent(agent)
    label = agent if isinstance(agent, str) else getattr(agent_obj, "name", describe_callable(agent))
    dataset_id = store_dataset(db, data)
    with db.session() as s:
        run = Run(
            dataset_id=dataset_id,
            agent=label[:500],
            concurrency=concurrency,
            retries=retries,
            budget_usd=budget,
        )
        s.add(run)
        s.commit()
        run_id = run.id
    execute_run(db, run_id, agent=agent_obj)

    with db.session() as s:
        run = s.get(Run, run_id)
        results = {r.task_id: r for r in run.results}
        tasks = list(s.scalars(select(Task).where(Task.dataset_id == dataset_id).order_by(Task.id)))
        outcomes = [
            TaskOutcome(
                task_id=t.id,
                input=t.input,
                expected=t.expected,
                output=r.output,
                passed=r.passed,
                error=r.error,
                latency_ms=r.latency_ms,
                cost_usd=r.cost_usd + r.judge_cost_usd,
            )
            for t in tasks
            if (r := results.get(t.id)) is not None
        ]
        stored = list(results.values())
        return Evaluation(
            label, run.status, outcomes, run_stats(stored), _health(run, stored, role), run_id
        )


def _describe(t: TaskOutcome, baseline_output: str | None = None) -> str:
    def short(x: str) -> str:
        flat = " ".join(str(x).split())
        return flat if len(flat) <= 80 else flat[:79] + "…"

    got = f"error {short(t.error)!r}" if t.error else f"got {short(t.output)!r}"
    before = f", baseline said {short(baseline_output)!r}" if baseline_output is not None else ""
    return f"  - {short(t.input)!r}: expected {short(t.expected)!r}, {got}{before}"
