"""AgentProbe: evaluation and regression testing for LLM agents."""

__version__ = "0.2.0"

_PYTHON_API = {
    "evaluate",
    "compare_agents",
    "assert_pass_rate",
    "assert_no_regression",
    "InfrastructureError",
}
__all__ = [
    "AgentResult",
    "InfrastructureError",
    "__version__",
    "assert_no_regression",
    "assert_pass_rate",
    "compare_agents",
    "evaluate",
]


def __getattr__(name: str):
    # Imported lazily so `import agentprobe` (and the pytest plugin it registers) stays cheap
    # for test suites that never call it.
    if name in _PYTHON_API:
        from . import python_api

        return getattr(python_api, name)
    if name == "AgentResult":
        from .agents import AgentResult

        return AgentResult
    raise AttributeError(f"module 'agentprobe' has no attribute {name!r}")
