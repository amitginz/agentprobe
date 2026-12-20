"""Numbers a person reads are rounded; stored and API values keep full precision."""

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from agentprobe.api import create_app
from agentprobe.cli import main
from agentprobe.output import round_floats

DATASET = str(Path(__file__).parent.parent / "examples" / "dataset.json")


def floats(value):
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from floats(v)
    elif isinstance(value, list):
        for v in value:
            yield from floats(v)


def assert_readable(data):
    """No printed number carries more than 4 significant digits."""
    values = list(floats(data))
    assert values
    for x in values:
        assert float(f"{x:.4g}") == x, x


def test_round_floats_keeps_significant_digits():
    assert round_floats(-0.22499999999999998) == -0.225
    assert round_floats(3.6450000000000005e-05) == 3.645e-05  # not collapsed to 0.0
    assert round_floats(0.07960192500178209) == 0.0796
    assert round_floats(1234.5678) == 1235.0
    assert round_floats({"a": [0.1 + 0.2, 1, True, "x"], "b": None}) == {"a": [0.3, 1, True, "x"], "b": None}
    assert round_floats(0.0) == 0.0 and math.isinf(round_floats(math.inf))
    assert round_floats(0.00390625, digits=6) == 0.00390625


def _db(tmp_path):
    return f"sqlite:///{tmp_path / 'o.db'}"


def test_cli_compare_prints_rounded_json(tmp_path, capsys):
    db = _db(tmp_path)
    for agent in ("mock:accuracy=0.95", "mock:accuracy=0.6"):
        main(["--db", db, "run", "--dataset", DATASET, "--agent", agent])
    capsys.readouterr()
    main(["--db", db, "compare", "--baseline", "1", "--candidate", "2"])
    out = capsys.readouterr().out
    data = json.loads(out[: out.rindex("}") + 1])
    assert_readable(data)
    assert data["pass_rate_delta"] == -0.225 and data["verdict"] == "regression"


def test_cli_ci_prints_rounded_json(tmp_path, capsys):
    main(["--db", _db(tmp_path), "ci", "--dataset", DATASET, "--baseline-agent", "mock:accuracy=0.95",
          "--candidate-agent", "mock:accuracy=0.6", "--no-fail"])
    data = json.loads(capsys.readouterr().out)
    assert_readable(data)
    assert data["comparison"]["pass_rate_delta"] == -0.225


def test_api_keeps_full_precision(tmp_path):
    """Programs reading the API do their own arithmetic, so it gets the stored values unrounded."""
    client = TestClient(create_app(_db(tmp_path), run_inline=True))
    ds = client.post("/datasets", json=json.loads(Path(DATASET).read_text())).json()["id"]
    a = client.post("/runs", json={"dataset_id": ds, "agent": "mock:accuracy=0.95"}).json()["id"]
    b = client.post("/runs", json={"dataset_id": ds, "agent": "mock:accuracy=0.6"}).json()["id"]
    cmp = client.get("/compare", params={"baseline": a, "candidate": b}).json()
    assert cmp["pass_rate_delta"] == 0.725 - 0.95  # the raw float, -0.22499999999999998
