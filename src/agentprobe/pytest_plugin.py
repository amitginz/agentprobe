"""pytest plugin, registered automatically when agentprobe is installed.

    def test_support_bot(agentprobe):
        agentprobe.assert_pass_rate("evals/support.json", my_agent, min_pass_rate=0.9)

    def test_prompt_change_is_safe(agentprobe):
        agentprobe.assert_no_regression("evals/support.json", baseline=old_agent, candidate=new_agent)

A failed check raises `AssertionError` with the tasks that broke in the message. A run that could
not reach a verdict (endpoint down, too many errored tasks) raises `InfrastructureError` instead,
so the test still goes red (an outage never passes silently) but says it is not a statement about
the agent, the same distinction as the CLI's exit codes 1 and 2. Every evaluation a test makes is
listed in an "agentprobe" section at the end of the session.

Nothing heavy is imported until a test asks for the fixture, so installing agentprobe costs
other test suites nothing.
"""

from __future__ import annotations

import pytest

_RECORDS = pytest.StashKey[list]()


class AgentProbe:
    """The `agentprobe` fixture: the Python API, with each result recorded for the summary."""

    def __init__(self, records: list, nodeid: str) -> None:
        self._records = records
        self._nodeid = nodeid

    def evaluate(self, dataset, agent, **kwargs):
        from .python_api import evaluate

        result = evaluate(dataset, agent, **kwargs)
        self._records.append((self._nodeid, result))
        return result

    def compare_agents(self, dataset, baseline, candidate, **kwargs):
        from .python_api import compare_agents

        result = compare_agents(dataset, baseline, candidate, **kwargs)
        self._records.append((self._nodeid, result))
        return result

    def assert_pass_rate(self, dataset, agent, min_pass_rate: float, **kwargs):
        from .python_api import check_pass_rate

        result = self.evaluate(dataset, agent, **kwargs)
        check_pass_rate(result, min_pass_rate)
        return result

    def assert_no_regression(self, dataset, baseline, candidate, **kwargs):
        from .python_api import check_no_regression

        result = self.compare_agents(dataset, baseline, candidate, **kwargs)
        check_no_regression(result)
        return result


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_RECORDS] = []


@pytest.fixture
def agentprobe(request: pytest.FixtureRequest) -> AgentProbe:
    """Evaluate agents inside a test; see agentprobe.python_api for the arguments."""
    return AgentProbe(request.config.stash[_RECORDS], request.node.nodeid)


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    records = config.stash.get(_RECORDS, [])
    if not records:
        return
    from .python_api import Evaluation

    terminalreporter.section("agentprobe")
    for nodeid, r in records:
        if isinstance(r, Evaluation):
            line = f"{r.pass_rate:.1%} passed ({r.passed}/{len(r.tasks)}, {r.stats.errors} errored)"
            if r.problems:
                line = "no verdict: " + "; ".join(r.problems)
        elif r.comparison is None:
            line = "no verdict: " + "; ".join(r.problems)
        else:
            c = r.comparison
            line = (
                f"{c.verdict.replace('_', ' ')}: {c.baseline.pass_rate:.1%} -> "
                f"{c.candidate.pass_rate:.1%} ({c.broken} broke, {c.fixed} fixed, p = {c.p_value:.4f})"
            )
            if c.scores is not None and c.scores.partial_credit:
                s = c.scores
                line += f"; mean score {s.delta:+.3f} [{s.ci_low:+.3f}, {s.ci_high:+.3f}]"
        terminalreporter.write_line(f"{nodeid}: {line}")
