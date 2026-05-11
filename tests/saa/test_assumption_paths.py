from __future__ import annotations

import math

import pandas as pd
import pytest

from src.saa.assumptions.paths import (
    MeanReversionSpec,
    extend_path_to_anchor,
    mean_reverting_values,
    stabilize_assumption_path,
)
from src.saa.models.base import PredictionContext
from src.saa.pipeline import (
    aggregate_stabilized_asset_forecasts,
    predict_stabilized_assets,
    stabilize_prediction_context,
)


def test_mean_reverting_values_close_half_the_gap_after_half_life() -> None:
    spec = MeanReversionSpec(anchor=0.04, half_life_quarters=2)

    values = mean_reverting_values(start_value=0.08, spec=spec, horizon_quarters=2)

    assert math.isclose(values.iloc[-1], 0.06, rel_tol=1e-12)


def test_extend_path_to_anchor_keeps_short_term_and_replaces_long_tail() -> None:
    spec = MeanReversionSpec(anchor=0.03, half_life_quarters=2)

    values = extend_path_to_anchor(
        short_term_values=[0.08, 0.07],
        spec=spec,
        total_quarters=5,
    )

    assert values.iloc[:2].tolist() == [0.08, 0.07]
    assert values.iloc[-1] < values.iloc[2] < values.iloc[1]
    assert values.iloc[-1] > spec.anchor


def test_mean_reversion_spec_clips_unreasonable_paths() -> None:
    spec = MeanReversionSpec(anchor=0.10, half_life_quarters=4, floor=0.02, cap=0.15)

    values = mean_reverting_values(start_value=0.40, spec=spec, horizon_quarters=4)

    assert values.max() <= 0.15
    assert values.min() >= 0.02


def test_stabilize_assumption_path_operates_by_scenario_and_keeps_other_columns() -> None:
    quarters = pd.date_range("2026-03-31", periods=5, freq="QE")
    frame = pd.DataFrame(
        {
            "scenario": ["中性"] * 5 + ["乐观"] * 5,
            "quarter": list(quarters) * 2,
            "real_gdp": [0.05, 0.048, 0.060, 0.075, 0.090, 0.06, 0.058, 0.080, 0.100, 0.120],
            "note": ["keep"] * 10,
        }
    )

    result = stabilize_assumption_path(
        frame,
        specs={"real_gdp": MeanReversionSpec(anchor=0.04, half_life_quarters=2, cap=0.08)},
        scenario_col="scenario",
        quarter_col="quarter",
        short_term_quarters=2,
    )

    neutral = result[result["scenario"] == "中性"].sort_values("quarter")
    optimistic = result[result["scenario"] == "乐观"].sort_values("quarter")

    assert neutral["real_gdp"].iloc[:2].tolist() == [0.05, 0.048]
    assert optimistic["real_gdp"].iloc[:2].tolist() == [0.06, 0.058]
    assert neutral["real_gdp"].iloc[-1] < neutral["real_gdp"].iloc[2]
    assert optimistic["real_gdp"].max() <= 0.08
    assert result["note"].eq("keep").all()


def test_stabilize_prediction_context_applies_macro_and_asset_specs() -> None:
    quarters = pd.date_range("2026-03-31", periods=5, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame(
            {
                "scenario": ["中性"] * 5,
                "quarter": quarters,
                "real_gdp": [0.05, 0.048, 0.060, 0.075, 0.090],
            }
        ),
        asset_inputs={
            "A股": pd.DataFrame(
                {
                    "scenario": ["中性"] * 5,
                    "quarter": quarters,
                    "valuation_return": [0.010, 0.008, 0.030, 0.040, 0.050],
                }
            )
        },
    )

    stabilized = stabilize_prediction_context(
        context,
        macro_specs={"real_gdp": MeanReversionSpec(anchor=0.04, half_life_quarters=2)},
        asset_specs={
            "A股": {
                "valuation_return": MeanReversionSpec(
                    anchor=0.0,
                    half_life_quarters=1,
                    floor=-0.02,
                    cap=0.02,
                )
            }
        },
        short_term_quarters=2,
    )

    assert stabilized.macro_path["real_gdp"].iloc[:2].tolist() == [0.05, 0.048]
    assert stabilized.macro_path["real_gdp"].iloc[-1] < stabilized.macro_path["real_gdp"].iloc[2]
    assert stabilized.asset_inputs["A股"]["valuation_return"].max() <= 0.02


def test_predict_stabilized_assets_replaces_twenty_quarter_linear_tail() -> None:
    quarters = pd.date_range("2026-03-31", periods=20, freq="QE")
    linear_tail = [0.01 + 0.01 * idx for idx in range(20)]
    context = PredictionContext(
        macro_path=pd.DataFrame({"scenario": ["中性"] * 20, "quarter": quarters}),
        asset_inputs={
            "A股": pd.DataFrame(
                {
                    "scenario": ["中性"] * 20,
                    "quarter": quarters,
                    "risk_free_return": [0.0] * 20,
                    "dividend_return": [0.0] * 20,
                    "earnings_growth_return": [0.0] * 20,
                    "valuation_return": linear_tail,
                }
            )
        },
    )

    result = predict_stabilized_assets(
        context,
        assets=["A股"],
        asset_specs={
            "A股": {
                "valuation_return": MeanReversionSpec(
                    anchor=0.0,
                    half_life_quarters=4,
                    floor=-0.05,
                    cap=0.05,
                )
            }
        },
        short_term_quarters=4,
    )

    returns = result.sort_values("quarter")["expected_return"].tolist()
    assert returns[:4] == linear_tail[:4]
    assert returns[4] < returns[3]
    assert returns[-1] < returns[4]
    assert returns[-1] < linear_tail[-1]


def test_aggregate_stabilized_asset_forecasts_uses_stabilized_quarterly_path() -> None:
    quarters = pd.date_range("2026-03-31", periods=20, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame({"scenario": ["中性"] * 20, "quarter": quarters}),
        asset_inputs={
            "A股": pd.DataFrame(
                {
                    "scenario": ["中性"] * 20,
                    "quarter": quarters,
                    "risk_free_return": [0.0] * 20,
                    "dividend_return": [0.0] * 20,
                    "earnings_growth_return": [0.0] * 20,
                    "valuation_return": [0.01 + 0.01 * idx for idx in range(20)],
                }
            )
        },
    )

    raw = predict_stabilized_assets(context, assets=["A股"])
    stabilized = aggregate_stabilized_asset_forecasts(
        context,
        assets=["A股"],
        horizons=(20,),
        asset_specs={
            "A股": {
                "valuation_return": MeanReversionSpec(anchor=0.0, half_life_quarters=4)
            }
        },
        short_term_quarters=4,
    )

    raw_twenty_quarter_cumulative = float((1.0 + raw["expected_return"]).prod() - 1.0)
    assert stabilized.iloc[0]["horizon_quarters"] == 20
    assert stabilized.iloc[0]["cumulative_return"] < raw_twenty_quarter_cumulative


def test_mean_reversion_spec_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="half_life_quarters"):
        MeanReversionSpec(anchor=0.04, half_life_quarters=0).validate()

    with pytest.raises(ValueError, match="floor"):
        MeanReversionSpec(anchor=0.04, half_life_quarters=2, floor=0.05, cap=0.03).validate()
