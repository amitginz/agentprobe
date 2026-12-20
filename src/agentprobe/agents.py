"""Agent adapters.

An agent is anything with `run(task_input) -> AgentResult`. Agents are selected by a
spec string so a run is fully described by plain text and can be reproduced later:

    mock:accuracy=0.9,seed=1,latency=25   deterministic simulated agent (demos, tests, CI)
    mock:accuracy=0.9,jitter=0.3          same, but 30% of calls are re-drawn: a flaky agent
    http:https://host/path        POSTs {"input": ...}, expects AgentResult-shaped JSON
    python:package.module:func    calls a function in this process (CLI and Python API only)

`python:` specs import and run code, so they are refused unless the caller opts in with
`allow_python=True`. The CLI and the Python API do; the HTTP API and queue workers never do,
because anyone who can create a run there could otherwise name any importable function
(`python:os:system`) and have the server call it with text they control.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import random
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from opentelemetry import propagate


@dataclass
class AgentResult:
    output: str
    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Agent(Protocol):
    def run(self, task_input: str, expected: str = "") -> AgentResult: ...


class MockAgent:
    """Simulated agent that answers correctly with a fixed probability.

    Correctness is a deterministic function of (seed, input), so reruns are identical and
    two mock agents with different accuracy form a realistic baseline/candidate pair.
    It needs `expected` to know what a correct answer looks like.
    """

    PRICE_IN = 3e-6
    PRICE_OUT = 15e-6

    def __init__(
        self,
        accuracy: float = 0.8,
        seed: int = 0,
        tools: str = "search",
        latency_ms: float = 0.0,
        jitter: float = 0.0,
        rng_seed: int | None = None,
    ) -> None:
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("accuracy must be between 0 and 1")
        self.accuracy = accuracy
        self.seed = seed
        self.tools = [t for t in tools.split("|") if t]
        self.latency_ms = latency_ms
        if not 0.0 <= jitter <= 1.0:
            raise ValueError("jitter must be between 0 and 1")
        # NOTE: rng_seed makes ONE agent instance reproducible; every run builds a fresh instance,
        # so repeated runs with the same rng_seed replay the same noise. Omit it to get real variation.
        # jitter = chance that a call ignores its input-determined outcome and re-draws at random,
        # which makes repeated runs differ the way a real LLM agent does.
        self.jitter = jitter
        self._rng = random.Random(rng_seed)
        self._rng_lock = threading.Lock()

    def _roll(self, task_input: str) -> float:
        digest = hashlib.sha256(f"{self.seed}:{task_input}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def run(self, task_input: str, expected: str = "") -> AgentResult:
        if self.latency_ms:  # simulated, deterministic jitter between 0.5x and 1.5x
            time.sleep(self.latency_ms * (0.5 + self._roll("latency:" + task_input)) / 1000)
        correct = self._roll(task_input) < self.accuracy
        if self.jitter:
            with self._rng_lock:
                if self._rng.random() < self.jitter:
                    correct = self._rng.random() < self.accuracy
        output = expected if correct else "???"
        in_tok = max(1, len(task_input) // 4)
        out_tok = max(1, len(output) // 4)
        return AgentResult(
            output=output,
            tool_calls=list(self.tools),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=in_tok * self.PRICE_IN + out_tok * self.PRICE_OUT,
        )


class HTTPAgent:
    """Calls a remote agent endpoint. Response JSON may contain any AgentResult field."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url = url
        self.timeout = timeout

    def run(self, task_input: str, expected: str = "") -> AgentResult:
        headers: dict[str, str] = {}
        propagate.inject(headers)  # lets an instrumented agent join this trace via `traceparent`
        resp = httpx.post(self.url, json={"input": task_input}, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return AgentResult(
            output=str(data.get("output", "")),
            tool_calls=list(data.get("tool_calls", [])),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


class PythonAgent:
    """Wraps a plain function so it can be evaluated without an HTTP server.

    The function receives the task input and returns either a string (the answer), a dict with
    any `AgentResult` fields, or an `AgentResult`. It is never shown the expected answer.
    """

    def __init__(self, fn: Callable[[str], Any], name: str = "") -> None:
        if not callable(fn):
            raise TypeError(f"a python agent must be callable, got {type(fn).__name__}")
        self.fn = fn
        self.name = name or describe_callable(fn)

    def run(self, task_input: str, expected: str = "") -> AgentResult:
        return to_agent_result(self.fn(task_input))


def to_agent_result(value: Any) -> AgentResult:
    if isinstance(value, AgentResult):
        return value
    if isinstance(value, str):
        return AgentResult(output=value)
    if isinstance(value, dict):
        return AgentResult(
            output=str(value.get("output", "")),
            tool_calls=list(value.get("tool_calls", [])),
            input_tokens=int(value.get("input_tokens", 0)),
            output_tokens=int(value.get("output_tokens", 0)),
            cost_usd=float(value.get("cost_usd", 0.0)),
        )
    raise TypeError(
        f"a python agent must return str, dict or AgentResult, got {type(value).__name__}"
    )


def describe_callable(fn: Callable) -> str:
    """A readable `module:qualname` label for a callable, used as the run's agent spec."""
    module = getattr(fn, "__module__", None) or "unknown"
    name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    return f"{module}:{name}"


def load_callable(target: str) -> Callable:
    """Resolve `package.module:attr` (attr may be dotted) the way uvicorn resolves an app."""
    module_name, sep, attr = target.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"python agent needs module:function, got {target!r}")
    if os.getcwd() not in sys.path:  # console scripts do not put the project directory on sys.path
        sys.path.insert(0, os.getcwd())
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{target!r} is not callable")
    return obj


def as_agent(agent: Agent | Callable[[str], Any] | str) -> Agent:
    """Accept what a Python caller naturally has: an agent object, a function, or a spec string."""
    if isinstance(agent, str):
        return build_agent(agent, allow_python=True)
    if hasattr(agent, "run") and callable(agent.run):
        return agent
    return PythonAgent(agent)


def build_agent(spec: str, allow_python: bool = False) -> Agent:
    kind, _, rest = spec.partition(":")
    if kind == "mock":
        params = dict(p.split("=", 1) for p in rest.split(",") if p)
        return MockAgent(
            accuracy=float(params.get("accuracy", 0.8)),
            seed=int(params.get("seed", 0)),
            tools=params.get("tools", "search"),
            latency_ms=float(params.get("latency", 0)),
            jitter=float(params.get("jitter", 0)),
            rng_seed=int(params["rng"]) if "rng" in params else None,
        )
    if kind == "http":
        if not rest:
            raise ValueError("http agent needs a URL: http:https://host/path")
        return HTTPAgent(rest)
    if kind == "python":
        if not allow_python:
            raise ValueError(
                "python: agents run code in this process, so they are only available from the "
                "CLI and the Python API, not from the HTTP API or queue workers"
            )
        return PythonAgent(load_callable(rest), name=rest)
    raise ValueError(f"unknown agent spec: {spec!r}")
