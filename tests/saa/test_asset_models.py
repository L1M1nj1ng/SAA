from __future__ import annotations

import math

import pandas as pd

from src.saa.models.assets import (
    AShareSAAModel,
    FixedIncomeSAAModel,
    GoldSAAModel,
    HKEquitySAAModel,
    PrivateEquitySAAModel,
    REITsSAAModel,
    RealEstateSAAModel,
)
from src.saa.models.base import PredictionContext


def _context_for(asset: str, inputs: pd.DataFrame) -> PredictionContext:
    return PredictionContext(
        macro_path=inputs[["scenario", "quarter"]].copy(),
        asset_inputs={asset: inputs.copy()},
    )


def test_a_share_saa_model_decomposes_quarterly_total_return() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "risk_free_return": [0.004],
            "dividend_return": [0.006],
            "earnings_growth_return": [0.020],
            "valuation_return": [-0.005],
        }
    )

    result = AShareSAAModel().predict(_context_for("A股", df))

    assert result.iloc[0]["asset"] == "A股"
    assert math.isclose(result.iloc[0]["expected_return"], 0.025, rel_tol=1e-12)


def test_hk_equity_saa_model_includes_fx_return() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "risk_free_return": [0.003],
            "dividend_return": [0.008],
            "earnings_growth_return": [0.015],
            "valuation_return": [0.004],
            "fx_return": [-0.002],
        }
    )

    result = HKEquitySAAModel().predict(_context_for("港股", df))

    assert math.isclose(result.iloc[0]["expected_return"], 0.028, rel_tol=1e-12)


def test_fixed_income_saa_model_uses_duration_math() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "carry_return": [0.006],
            "rolldown_return": [0.002],
            "duration": [5.0],
            "yield_change": [0.001],
            "spread_carry_return": [0.001],
            "spread_duration": [2.0],
            "credit_spread_change": [0.0005],
        }
    )

    result = FixedIncomeSAAModel().predict(_context_for("中债", df))

    assert math.isclose(result.iloc[0]["expected_return"], 0.003, rel_tol=1e-12)


def test_gold_saa_model_combines_price_and_fx_components() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "london_gold_return": [0.030],
            "fx_return": [0.010],
            "qualitative_adjustment": [-0.005],
        }
    )

    result = GoldSAAModel().predict(_context_for("黄金", df))

    assert math.isclose(result.iloc[0]["expected_return"], 0.035, rel_tol=1e-12)


def test_private_equity_saa_model_blends_annual_irr_and_converts_to_quarterly() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "macro_irr_annual": [0.08],
            "micro_irr_annual": [0.12],
            "liquidity_adjustment_annual": [-0.02],
        }
    )

    result = PrivateEquitySAAModel().predict(_context_for("股权", df))

    expected = (1.0 + 0.08) ** 0.25 - 1.0
    assert math.isclose(result.iloc[0]["expected_return"], expected, rel_tol=1e-12)


def test_real_estate_saa_model_adds_income_and_appreciation_net_of_fees() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "income_return": [0.012],
            "capital_appreciation_return": [0.006],
            "fee_drag": [0.002],
        }
    )

    result = RealEstateSAAModel().predict(_context_for("地产", df))

    assert math.isclose(result.iloc[0]["expected_return"], 0.016, rel_tol=1e-12)


def test_reits_saa_model_combines_income_and_linear_factor_component() -> None:
    df = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "income_return": [0.010],
            "gdp": [0.05],
            "ppi": [0.01],
            "bond_yield_change": [0.001],
            "equity_return": [0.02],
            "turnover_change": [0.03],
            "lagged_reits_return": [0.004],
        }
    )
    model = REITsSAAModel(
        coefficients={
            "gdp": 0.2,
            "ppi": -0.1,
            "bond_yield_change": -1.5,
            "equity_return": 0.1,
            "turnover_change": 0.05,
            "lagged_reits_return": 0.25,
        }
    )

    result = model.predict(_context_for("REITs", df))

    expected = 0.010 + 0.010 - 0.001 - 0.0015 + 0.002 + 0.0015 + 0.001
    assert math.isclose(result.iloc[0]["expected_return"], expected, rel_tol=1e-12)

