# Changelog

## 0.3.0 (2026-12-22)

- Python API: `evaluate`, `compare_agents`, `assert_pass_rate` and `assert_no_regression` run an
  agent in-process, with no server or database to manage
- A plain function is an agent; `python:module:function` specs on the CLI. The HTTP API and queue
  workers refuse `python:` specs
- pytest plugin with an `agentprobe` fixture and an end-of-session summary, registered on install
- Mean score change with a 95% paired bootstrap interval in every comparison (CLI, Action summary
  and outputs, dashboard, pytest summary, API)
- `token_f1` judge: word-overlap F1 against the reference, for partial credit
- Changed: JSON printed by the CLI (`compare`, `ci`, `calibrate`, `stability`) rounds numbers to 4
  significant digits; stored values and API responses keep full precision
- README Action example pinned to `v0.3.0`, which has the new `score-*` outputs

## 0.2.0 (2026-11-20)

- Alembic schema migrations, applied automatically; `agentprobe db upgrade|current|check`
- Optional API-key authentication with full and read-only scopes
- Published to PyPI as `agentprobe-evals`, with a trusted-publishing release workflow
- Statistical power calculator (`agentprobe power`) and run-to-run stability analysis (`agentprobe stability`)
- Queue scaling benchmark, live LLM-judge calibration runbook and `agentprobe label`
- OpenTelemetry spans redact URLs and drop stack traces from errors

## 0.1.0 (2026-11-18)

- Agent eval runner with retries, bounded concurrency and a hard cost budget
- Paired exact McNemar comparison and `agentprobe compare --fail-on-regression`
- FastAPI service, CLI and web dashboard with a regression diff view
- Redis job queue with leases, heartbeats and crash-safe resume
- LLM-as-judge with injection-resistant prompting and human-label calibration
- OpenTelemetry tracing across API, queue and worker
- Reusable GitHub Action and `agentprobe ci` gate
