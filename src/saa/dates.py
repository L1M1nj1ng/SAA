from __future__ import annotations

import re

import pandas as pd

_QUARTER_PATTERN = re.compile(r"^\s*(?P<year>\d{4})\s*[Qq]\s*(?P<quarter>[1-4])\s*$")


def build_quarter_ends(start_quarter: str, horizon_quarters: int) -> list[pd.Timestamp]:
    """Return quarter-end timestamps from a label such as ``2026Q1``."""
    if horizon_quarters <= 0:
        raise ValueError("horizon_quarters must be positive")

    match = _QUARTER_PATTERN.match(start_quarter)
    if match is None:
        raise ValueError("start_quarter must use format YYYYQ1 through YYYYQ4")

    year = int(match.group("year"))
    quarter = int(match.group("quarter"))
    start_period = pd.Period(year=year, quarter=quarter, freq="Q")
    return [
        (start_period + offset).to_timestamp(how="end").normalize()
        for offset in range(horizon_quarters)
    ]

