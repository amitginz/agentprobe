"""Readable numbers for JSON printed to a terminal.

Stored values and API responses keep full precision; only what a person reads is rounded.
Floating point turns 0.775 - 1.0 into -0.22499999999999998 and a cost into
3.6450000000000005e-05, which is noise to a reader and hides the digits that matter.
"""

from __future__ import annotations

import json
import math
from typing import Any

SIGNIFICANT_DIGITS = 4


def round_floats(value: Any, digits: int = SIGNIFICANT_DIGITS) -> Any:
    """Round every float in a JSON-like structure to `digits` significant digits.

    Significant digits rather than decimal places, so a cost of 0.0000364 keeps its value
    (3.645e-05) instead of collapsing to 0.0. Ints, bools, strings and non-finite floats are
    left alone.
    """
    if isinstance(value, float):
        if not math.isfinite(value) or value == 0.0:
            return value
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(v, digits) for v in value]
    return value


def dumps_readable(value: Any, digits: int = SIGNIFICANT_DIGITS) -> str:
    return json.dumps(round_floats(value, digits), indent=2)
