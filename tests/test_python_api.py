"""The Python API and `python:` agents: evaluate functions in-process, with the same statistics."""

import json
import textwrap

import pytest
from fastapi.testclient import TestClient

import agentprobe
from agentprobe import AgentResult, InfrastructureError, assert_no_regression, assert_pass_rate
from agentprobe.agents import PythonAgent, build_agent
from agentprobe.api import create_app
from agentprobe.cli import main, store_dataset
from agentprobe.db import Database, Run
from agentprobe.runner import execute_run

DATA = {
    "name": "arithmetic",
    "tasks": [{"input": f"What is {i} times 7?", "expected": str(i * 7), "judge": "exact"} for i in range(40)],
}
ANSWERS = {t["input"]: t["expected"] for t in DATA["tasks"]}
INPUTS = sorted(ANSWERS)


@pytest.fixture(scope="module")
def dataset_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "arithmetic.json"
    path.write_text(json.dumps(DATA))
    return str(path)


DATASET = DATA  # most tests pass the dict; the file form is covered below


def good(question: str) -> str:
    return ANSWERS[question]


def broken_on(n: int):
    """An agent that gets the first n questions (in sorted order) wrong and the rest right."""
    wrong = set(INPUTS[:n])

    def agent(question: str) -> str:
        return "I don't know" if question in wrong else ANSWERS[question]

    return agent


# --- evaluate ---------------------------------------------------------------------------


def test_evaluate_a_plain_function():
    result = agentprobe.evaluate(DATASET, good)
    assert result.pass_rate == 1.0 and len(result.tasks) == 40 and not result.failures
    assert result.agent.endswith(":good") and result.status == "completed" and not result.problems
    assert result.tasks[0].output == result.tasks[0].expected


def test_failures_name_the_tasks():
    result = agentprobe.evaluate(DATASET, broken_on(3))
    assert result.passed == 37
    assert {t.input for t in result.failures} == set(INPUTS[:3])
    assert all(t.output == "I don't know" and t.expected for t in result.failures)


def test_function_may_return_a_dict_or_an_agent_result():
    def as_dict(q):
        return {"output": ANSWERS[q], "tool_calls": ["lookup"], "cost_usd": 0.001}

    def as_result(q):
        return AgentResult(output=ANSWERS[q], input_tokens=3)

    d = agentprobe.evaluate(DATASET, as_dict)
    assert d.pass_rate == 1.0 and d.stats.total_cost_usd == pytest.approx(0.04)
    assert agentprobe.evaluate(DATASET, as_result).pass_rate == 1.0


def test_function_never_sees_the_expected_answer():
    seen = []
    agentprobe.evaluate(
        [{"input": "2+2?", "expected": "4"}], lambda q, *rest: seen.append(rest) or "4"
    )
    assert seen == [()]


def test_inline_datasets_and_spec_strings():
    tasks = [{"input": "capital of France?", "expected": "Paris"}]
    assert agentprobe.evaluate(tasks, lambda q: "Paris").pass_rate == 1.0
    assert agentprobe.evaluate({"name": "x", "tasks": tasks}, lambda q: "Rome").pass_rate == 0.0
    assert agentprobe.evaluate(DATASET, "mock:accuracy=1.0").pass_rate == 1.0


def test_dataset_from_a_json_file(dataset_file):
    assert agentprobe.evaluate(dataset_file, good).pass_rate == 1.0
    with pytest.raises(ValueError, match="no tasks"):
        agentprobe.evaluate([], good)


def test_agent_objects_with_a_run_method_are_used_as_is():
    class Agent:
        def run(self, task_input, expected=""):
            return AgentResult(output=ANSWERS[task_input])

    assert agentprobe.evaluate(DATASET, Agent()).pass_rate == 1.0


def test_threads_call_the_function_concurrently_unless_told_not_to():
    import threading

    names = set()

    def agent(q):
        names.add(threading.current_thread().name)
        return ANSWERS[q]

    agentprobe.evaluate(DATASET, agent, concurrency=1)
    assert len(names) == 1


# --- assertions ------------------------------------------------------------------------


def test_assert_pass_rate():
    assert assert_pass_rate(DATASET, broken_on(4), min_pass_rate=0.9).pass_rate == 0.9
    with pytest.raises(AssertionError) as err:
        assert_pass_rate(DATASET, broken_on(5), min_pass_rate=0.9)
    msg = str(err.value)
    assert "87.5% is below the required 90.0%" in msg and "35/40 passed" in msg
    assert INPUTS[0] in msg and "I don't know" in msg


def test_assert_no_regression_fails_on_a_significant_regression():
    with pytest.raises(AssertionError) as err:
        assert_no_regression(DATASET, baseline=good, candidate=broken_on(12))
    msg = str(err.value)
    assert "significant regression" in msg and "12 broke, 0 fixed" in msg
    assert f"baseline said '{ANSWERS[INPUTS[0]]}'" in msg


def test_small_or_positive_changes_pass():
    one_task_worse = assert_no_regression(DATASET, baseline=good, candidate=broken_on(1))
    assert one_task_worse.verdict == "no_significant_change" and len(one_task_worse.broken) == 1
    better = assert_no_regression(DATASET, baseline=broken_on(12), candidate=good)
    assert better.verdict == "improvement" and len(better.fixed) == 12
    assert better.p_value < 0.05


def test_an_outage_is_no_verdict_not_a_regression():
    def down(q):
        raise ConnectionError("agent endpoint unreachable")

    result = agentprobe.compare_agents(DATASET, good, down, retries=0)
    assert result.verdict == "infrastructure_error" and result.p_value is None
    assert "candidate: 40/40 tasks errored" in result.problems[0]
    with pytest.raises(InfrastructureError, match="no verdict"):
        assert_no_regression(DATASET, good, down, retries=0)
    with pytest.raises(InfrastructureError):
        assert_pass_rate(DATASET, down, min_pass_rate=0.0, retries=0)


def test_a_wrong_return_type_is_an_error_not_a_failure():
    result = agentprobe.evaluate(DATASET, lambda q: 42, retries=0)
    assert result.stats.errors == 40 and "must return str, dict or AgentResult" in result.tasks[0].error
    assert result.problems


def test_budget_limited_runs_still_compare_the_shared_tasks():
    def costly(q):
        return {"output": ANSWERS[q], "cost_usd": 1.0}

    result = agentprobe.compare_agents(DATASET, good, costly, budget_usd=5.0, concurrency=1)
    assert result.candidate.status == "budget_exceeded" and len(result.candidate.tasks) < 40
    assert result.comparison.common_tasks == len(result.candidate.tasks)


# --- python: specs, and why the server refuses them -------------------------------------


@pytest.fixture
def agent_module(tmp_path, monkeypatch):
    (tmp_path / "my_bot_for_tests.py").write_text(
        textwrap.dedent(
            f"""
            ANSWERS = {ANSWERS!r}

            def answer(question):
                return ANSWERS[question]

            class Bot:
                @staticmethod
                def reply(question):
                    return "no"
            """
        )
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return "my_bot_for_tests"


def test_python_spec_loads_module_function(agent_module):
    assert agentprobe.evaluate(DATASET, f"python:{agent_module}:answer").pass_rate == 1.0
    assert agentprobe.evaluate(DATASET, f"python:{agent_module}:Bot.reply").pass_rate == 0.0
    with pytest.raises(ValueError, match="module:function"):
        build_agent("python:no_colon_here", allow_python=True)
    with pytest.raises(TypeError, match="not callable"):
        build_agent(f"python:{agent_module}:ANSWERS", allow_python=True)


def test_cli_run_accepts_python_agents(agent_module, dataset_file, tmp_path, capsys):
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    args = ["--db", db, "run", "--dataset", dataset_file, "--agent", f"python:{agent_module}:answer"]
    assert main(args) == 0
    assert "40/40 passed" in capsys.readouterr().out


def test_python_specs_are_refused_by_default():
    with pytest.raises(ValueError, match="only available from the CLI and the Python API"):
        build_agent("python:os:getcwd")
    assert isinstance(build_agent("python:os:getcwd", allow_python=True), PythonAgent)


def test_api_refuses_python_agents(tmp_path):
    """Anyone who can create a run must not be able to name a function for the server to call."""
    client = TestClient(create_app(f"sqlite:///{tmp_path / 'api.db'}", run_inline=True))
    ds_id = client.post("/datasets", json=DATA).json()["id"]
    resp = client.post("/runs", json={"dataset_id": ds_id, "agent": "python:os:system"})
    assert resp.status_code == 422 and "only available from the CLI" in resp.json()["detail"]


def test_workers_refuse_python_agents_already_in_the_database(tmp_path):
    """A python: row written by some other path still never executes on a worker."""
    db = Database(f"sqlite:///{tmp_path / 'w.db'}")
    ds_id = store_dataset(db, DATA)
    with db.session() as s:
        run = Run(dataset_id=ds_id, agent="python:os:getcwd")
        s.add(run)
        s.commit()
        run_id = run.id
    execute_run(db, run_id)  # what agentprobe.worker calls
    with db.session() as s:
        run = s.get(Run, run_id)
        assert run.status == "failed" and "only available from the CLI" in run.error
        assert not run.results
