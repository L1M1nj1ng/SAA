from __future__ import annotations

import pandas as pd

from src.saa.pipeline import aggregate_default_asset_forecasts, predict_default_assets
from src.saa.models.base import PredictionContext


def test_predict_default_assets_returns_all_registered_assets() -> None:
    quarter = pd.Timestamp("2026-03-31")
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [quarter],
            "policy_rate": [0.020],
            "inflation_expectation": [0.018],
            "real_gdp": [0.045],
        }
    )
    context = PredictionContext(
        macro_path=macro_path,
        asset_inputs={
            "A股": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "risk_free_return": [0.004],
                    "dividend_return": [0.006],
                    "earnings_growth_return": [0.020],
                    "valuation_return": [-0.005],
                }
            ),
            "港股": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "risk_free_return": [0.003],
                    "dividend_return": [0.008],
                    "earnings_growth_return": [0.015],
                    "valuation_return": [0.004],
                    "fx_return": [-0.002],
                }
            ),
            "中债": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "previous_yield": [0.025],
                    "carry_return": [0.006],
                    "rolldown_return": [0.002],
                    "duration": [5.0],
                }
            ),
            "黄金": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "london_gold_return": [0.030],
                    "fx_return": [0.010],
                }
            ),
            "股权": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "macro_irr_annual": [0.08],
                    "micro_irr_annual": [0.12],
                }
            ),
            "地产": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "income_return": [0.012],
                    "capital_appreciation_return": [0.006],
                }
            ),
            "REITs": pd.DataFrame(
                {
                    "scenario": ["中性"],
                    "quarter": [quarter],
                    "income_return": [0.010],
                    "gdp": [0.05],
                    "ppi": [0.01],
                    "bond_yield_change": [0.001],
                    "equity_return": [0.02],
                    "turnover_change": [0.03],
                    "lagged_reits_return": [0.004],
                }
            ),
        },
    )

    result = predict_default_assets(context)

    assert set(result["asset"]) == {"A股", "港股", "中债", "黄金", "股权", "地产", "REITs"}
    assert result.shape[0] == 7


def test_aggregate_default_asset_forecasts_returns_horizon_table() -> None:
    quarters = pd.date_range("2026-03-31", periods=4, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame({"scenario": ["中性"] * 4, "quarter": quarters}),
        asset_inputs={
            "A股": pd.DataFrame(
                {
                    "scenario": ["中性"] * 4,
                    "quarter": quarters,
                    "risk_free_return": [0.004] * 4,
                    "dividend_return": [0.006] * 4,
                    "earnings_growth_return": [0.020] * 4,
                    "valuation_return": [-0.005] * 4,
                }
            )
        },
    )

    result = aggregate_default_asset_forecasts(context, assets=["A股"], horizons=(4,))

    assert result.iloc[0]["asset"] == "A股"
    assert result.iloc[0]["horizon_quarters"] == 4
    assert result.iloc[0]["annualized_return"] > 0
