"""The pytest plugin, exercised the way a user's test suite would use it.

Each case runs pytest in a subprocess, where the plugin loads through its installed entry point
exactly as it does for users (in-process runs would also re-import SQLAlchemy's C extensions).
"""

import textwrap

PREAMBLE = textwrap.dedent(
    """
    import pytest
    from agentprobe import InfrastructureError

    TASKS = [{"input": f"What is {i} times 7?", "expected": str(i * 7), "judge": "exact"} for i in range(40)]
    ANSWERS = {t["input"]: t["expected"] for t in TASKS}

    def good(q):
        return ANSWERS[q]

    def broken(q):
        return "dunno" if int(q.split()[2]) < 12 else ANSWERS[q]

    def down(q):
        raise ConnectionError("endpoint unreachable")
    """
)


def test_fixture_reports_pass_fail_and_no_verdict(pytester):
    pytester.makepyfile(
        PREAMBLE
        + textwrap.dedent(
            """
            def test_good_enough(agentprobe):
                agentprobe.assert_pass_rate(TASKS, good, min_pass_rate=0.95)

            def test_prompt_change(agentprobe):
                agentprobe.assert_no_regression(TASKS, baseline=good, candidate=broken)

            def test_endpoint_down(agentprobe):
                with pytest.raises(InfrastructureError):
                    agentprobe.assert_no_regression(TASKS, baseline=good, candidate=down, retries=0)
                agentprobe.assert_no_regression(TASKS, baseline=good, candidate=down, retries=0)
            """
        )
    )
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, failed=2)
    out = result.stdout.str()
    assert "AssertionError: agentprobe: significant regression" in out
    assert "12 broke, 0 fixed" in out
    assert "InfrastructureError: agentprobe: no verdict" in out
    # end-of-session summary, one line per evaluation
    result.stdout.fnmatch_lines(["*= agentprobe =*"])
    result.stdout.fnmatch_lines(
        [
            "*test_good_enough: 100.0% passed (40/40, 0 errored)",
            "*test_prompt_change: regression: 100.0% -> 70.0% (12 broke, 0 fixed, p = 0.0005)",
            "*test_endpoint_down: no verdict: candidate: 40/40 tasks errored*",
        ]
    )


def test_evaluate_and_compare_return_results(pytester):
    pytester.makepyfile(
        PREAMBLE
        + textwrap.dedent(
            """
            def test_inspect(agentprobe):
                r = agentprobe.evaluate(TASKS, broken)
                assert r.passed == 28 and len(r.failures) == 12
                c = agentprobe.compare_agents(TASKS, broken, good)
                assert c.verdict == "improvement" and len(c.fixed) == 12
            """
        )
    )
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*test_inspect: 70.0% passed (28/40, 0 errored)", "*test_inspect: improvement*"])


def test_plugin_is_silent_when_unused(pytester):
    pytester.makepyfile("def test_nothing():\n    assert True\n")
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)
    result.stdout.no_fnmatch_line("*= agentprobe =*")
