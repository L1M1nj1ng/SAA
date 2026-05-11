from __future__ import annotations

import math

import pandas as pd
import pytest

from src.saa.models.base import PredictionContext
from src.saa.models.china_bond import (
    ChinaBondSAAModel,
    PartialAdjustmentYieldSpec,
    YieldRegressionSpec,
)


def test_china_bond_saa_model_forecasts_yield_and_total_return_from_macro_path() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "policy_rate": [0.020, 0.021],
            "inflation_expectation": [0.018, 0.019],
            "real_gdp": [0.045, 0.044],
        }
    )
    asset_input = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "previous_yield": [0.025, 0.026],
            "duration": [5.0, 5.0],
            "carry_return": [0.006, 0.006],
            "rolldown_return": [0.001, 0.001],
        }
    )
    model = ChinaBondSAAModel(
        yield_spec=YieldRegressionSpec(
            intercept=0.010,
            coefficients={
                "policy_rate": 0.50,
                "inflation_expectation": 0.20,
                "real_gdp": 0.10,
            },
        )
    )

    result = model.predict(
        PredictionContext(macro_path=macro_path, asset_inputs={"中债": asset_input})
    )

    expected_yield_q1 = 0.010 + 0.50 * 0.020 + 0.20 * 0.018 + 0.10 * 0.045
    expected_yield_change_q1 = expected_yield_q1 - 0.025
    expected_return_q1 = 0.006 + 0.001 - 5.0 * expected_yield_change_q1

    assert result.columns.tolist() == [
        "asset",
        "scenario",
        "quarter",
        "expected_return",
        "predicted_yield",
        "yield_change",
    ]
    assert result.iloc[0]["asset"] == "中债"
    assert math.isclose(result.iloc[0]["predicted_yield"], expected_yield_q1, rel_tol=1e-12)
    assert math.isclose(result.iloc[0]["yield_change"], expected_yield_change_q1, rel_tol=1e-12)
    assert math.isclose(result.iloc[0]["expected_return"], expected_return_q1, rel_tol=1e-12)


def test_china_bond_saa_model_supports_credit_spread_components() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "policy_rate": [0.020],
            "inflation_expectation": [0.018],
            "real_gdp": [0.045],
        }
    )
    asset_input = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "previous_yield": [0.025],
            "duration": [5.0],
            "carry_return": [0.006],
            "rolldown_return": [0.001],
            "spread_carry_return": [0.002],
            "spread_duration": [2.0],
            "previous_credit_spread": [0.010],
            "predicted_credit_spread": [0.011],
        }
    )
    model = ChinaBondSAAModel(
        yield_spec=YieldRegressionSpec(intercept=0.025, coefficients={})
    )

    result = model.predict(
        PredictionContext(macro_path=macro_path, asset_inputs={"中债": asset_input})
    )

    expected = 0.006 + 0.001 + 0.002 - 2.0 * (0.011 - 0.010)
    assert math.isclose(result.iloc[0]["expected_return"], expected, rel_tol=1e-12)


def test_china_bond_yield_change_uses_prior_predicted_yield_after_first_quarter() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性", "悲观", "悲观"],
            "quarter": [
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-06-30"),
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-06-30"),
            ],
            "policy_rate": [0.020, 0.022, 0.025, 0.028],
            "inflation_expectation": [0.0, 0.0, 0.0, 0.0],
            "real_gdp": [0.0, 0.0, 0.0, 0.0],
        }
    )
    asset_input = pd.DataFrame(
        {
            "scenario": ["中性", "中性", "悲观", "悲观"],
            "quarter": [
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-06-30"),
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-06-30"),
            ],
            "previous_yield": [0.019, 0.010, 0.024, 0.010],
            "duration": [5.0, 5.0, 5.0, 5.0],
            "carry_return": [0.0, 0.0, 0.0, 0.0],
            "rolldown_return": [0.0, 0.0, 0.0, 0.0],
        }
    )
    model = ChinaBondSAAModel(
        yield_spec=YieldRegressionSpec(intercept=0.0, coefficients={"policy_rate": 1.0})
    )

    result = model.predict(
        PredictionContext(macro_path=macro_path, asset_inputs={"中债": asset_input})
    )

    neutral = result[result["scenario"] == "中性"].sort_values("quarter")
    pessimistic = result[result["scenario"] == "悲观"].sort_values("quarter")

    assert neutral["yield_change"].tolist() == pytest.approx([0.001, 0.002])
    assert pessimistic["yield_change"].tolist() == pytest.approx([0.001, 0.003])


def test_partial_adjustment_model_recurses_on_prior_predicted_yield() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "policy_rate": [0.020, 0.021],
            "inflation_expectation": [0.010, 0.011],
            "real_gdp": [0.045, 0.046],
        }
    )
    asset_input = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "previous_yield": [0.025, 0.010],
            "duration": [5.0, 5.0],
            "carry_return": [0.006, 0.006],
            "rolldown_return": [0.001, 0.001],
        }
    )
    model = ChinaBondSAAModel(
        yield_spec=PartialAdjustmentYieldSpec(
            intercept=0.002,
            persistence=0.60,
            coefficients={
                "policy_rate": 0.30,
                "inflation_expectation": 0.10,
                "real_gdp": 0.05,
            },
        )
    )

    result = model.predict(
        PredictionContext(macro_path=macro_path, asset_inputs={"中债": asset_input})
    )

    expected_yield_q1 = 0.002 + 0.60 * 0.025 + 0.30 * 0.020 + 0.10 * 0.010 + 0.05 * 0.045
    expected_yield_q2 = (
        0.002
        + 0.60 * expected_yield_q1
        + 0.30 * 0.021
        + 0.10 * 0.011
        + 0.05 * 0.046
    )

    assert result["predicted_yield"].tolist() == pytest.approx(
        [expected_yield_q1, expected_yield_q2]
    )
    assert result["yield_change"].tolist() == pytest.approx(
        [expected_yield_q1 - 0.025, expected_yield_q2 - expected_yield_q1]
    )
    assert result["equilibrium_yield"].notna().all()
    assert result["persistence"].unique().tolist() == [0.60]
    assert result["adjustment_speed"].unique().tolist() == [0.40]


def test_china_bond_saa_model_rejects_non_contiguous_quarter_path() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-09-30")],
            "policy_rate": [0.020, 0.021],
            "inflation_expectation": [0.010, 0.011],
            "real_gdp": [0.045, 0.046],
        }
    )
    asset_input = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-09-30")],
            "previous_yield": [0.025, 0.010],
            "duration": [5.0, 5.0],
            "carry_return": [0.006, 0.006],
            "rolldown_return": [0.001, 0.001],
        }
    )
    model = ChinaBondSAAModel(
        yield_spec=PartialAdjustmentYieldSpec(
            intercept=0.002,
            persistence=0.60,
            coefficients={"policy_rate": 0.30},
        )
    )

    with pytest.raises(ValueError, match="contiguous quarterly"):
        model.predict(PredictionContext(macro_path=macro_path, asset_inputs={"中债": asset_input}))
