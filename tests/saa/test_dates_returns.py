from __future__ import annotations

import math

import pandas as pd
import pytest

from src.saa.dates import build_quarter_ends
from src.saa.returns import aggregate_horizon_returns
from src.saa.schema import validate_quarterly_return_frame


def test_build_quarter_ends_from_quarter_label() -> None:
    quarters = build_quarter_ends("2026Q1", 5)

    assert quarters == [
        pd.Timestamp("2026-03-31"),
        pd.Timestamp("2026-06-30"),
        pd.Timestamp("2026-09-30"),
        pd.Timestamp("2026-12-31"),
        pd.Timestamp("2027-03-31"),
    ]


def test_validate_quarterly_return_frame_rejects_missing_columns() -> None:
    df = pd.DataFrame({"asset": ["A股"], "expected_return": [0.01]})

    with pytest.raises(ValueError, match="missing required columns"):
        validate_quarterly_return_frame(df)


def test_aggregate_horizon_returns_compounds_quarterly_returns() -> None:
    quarters = build_quarter_ends("2026Q1", 20)
    df = pd.DataFrame(
        {
            "asset": ["A股"] * 20,
            "scenario": ["中性"] * 20,
            "quarter": quarters,
            "expected_return": [0.01] * 20,
        }
    )

    result = aggregate_horizon_returns(df)

    one_year = result[result["horizon_quarters"] == 4].iloc[0]
    three_year = result[result["horizon_quarters"] == 12].iloc[0]
    five_year = result[result["horizon_quarters"] == 20].iloc[0]

    assert math.isclose(one_year["cumulative_return"], (1.01**4) - 1, rel_tol=1e-12)
    assert math.isclose(three_year["cumulative_return"], (1.01**12) - 1, rel_tol=1e-12)
    assert math.isclose(five_year["cumulative_return"], (1.01**20) - 1, rel_tol=1e-12)
    assert math.isclose(one_year["annualized_return"], (1.01**4) - 1, rel_tol=1e-12)
    assert math.isclose(three_year["annualized_return"], (1.01**4) - 1, rel_tol=1e-12)
    assert math.isclose(five_year["annualized_return"], (1.01**4) - 1, rel_tol=1e-12)


def test_aggregate_horizon_returns_rejects_non_contiguous_quarters() -> None:
    df = pd.DataFrame(
        {
            "asset": ["中债"] * 4,
            "scenario": ["中性"] * 4,
            "quarter": pd.to_datetime(
                ["2026-03-31", "2026-06-30", "2026-12-31", "2027-03-31"]
            ),
            "expected_return": [0.01] * 4,
        }
    )

    with pytest.raises(ValueError, match="contiguous quarterly"):
        aggregate_horizon_returns(df, horizons=(4,))


def test_aggregate_horizon_returns_rejects_missing_requested_horizon() -> None:
    quarters = build_quarter_ends("2026Q1", 4)
    df = pd.DataFrame(
        {
            "asset": ["中债"] * 4,
            "scenario": ["中性"] * 4,
            "quarter": quarters,
            "expected_return": [0.01] * 4,
        }
    )

    with pytest.raises(ValueError, match="requires at least 12 contiguous quarters"):
        aggregate_horizon_returns(df, horizons=(4, 12))
