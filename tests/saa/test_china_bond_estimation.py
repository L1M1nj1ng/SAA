from __future__ import annotations

import math

import pandas as pd
import pytest

from src.saa.estimation.china_bond import (
    DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
    PARTIAL_ADJUSTMENT_MODEL,
    estimate_china_bond_yield_spec,
    estimate_china_bond_yield_spec_from_workbook,
    estimate_china_bond_partial_adjustment_yield_spec,
    run_estimated_china_bond_saa,
)
from src.saa.models.base import PredictionContext


def test_estimate_china_bond_yield_spec_fits_coefficients_from_input_frame() -> None:
    frame = pd.DataFrame(
        {
            "policy": [1.0, 2.0, 3.0, 4.0],
            "inflation": [0.0, 1.0, 0.0, 1.0],
            "growth": [2.0, 0.0, 1.0, 3.0],
        }
    )
    frame["yield"] = (
        0.50
        + 2.00 * frame["policy"]
        + 3.00 * frame["inflation"]
        - 1.00 * frame["growth"]
    )

    result = estimate_china_bond_yield_spec(
        frame,
        target_column="yield",
        factor_columns={
            "policy_rate": "policy",
            "inflation_expectation": "inflation",
            "real_gdp": "growth",
        },
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
    )

    assert math.isclose(result.yield_spec.intercept, 0.50, rel_tol=1e-12)
    assert result.yield_spec.coefficients == pytest.approx(
        {
            "policy_rate": 2.00,
            "inflation_expectation": 3.00,
            "real_gdp": -1.00,
        }
    )
    assert result.diagnostics.nobs == 4
    assert math.isclose(result.diagnostics.r_squared, 1.0, rel_tol=1e-12)


def test_percent_source_unit_converts_intercept_to_decimal_yield_unit() -> None:
    frame = pd.DataFrame(
        {
            "policy": [1.0, 2.0, 3.0, 4.0],
            "inflation": [0.0, 1.0, 0.0, 1.0],
            "growth": [2.0, 0.0, 1.0, 3.0],
        }
    )
    frame["yield"] = (
        0.50
        + 2.00 * frame["policy"]
        + 3.00 * frame["inflation"]
        - 1.00 * frame["growth"]
    )

    result = estimate_china_bond_yield_spec(
        frame,
        target_column="yield",
        factor_columns={
            "policy_rate": "policy",
            "inflation_expectation": "inflation",
            "real_gdp": "growth",
        },
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="percent",
    )

    assert math.isclose(result.yield_spec.intercept, 0.005, rel_tol=1e-12)
    assert result.yield_spec.coefficients == pytest.approx(
        {
            "policy_rate": 2.00,
            "inflation_expectation": 3.00,
            "real_gdp": -1.00,
        }
    )


def test_estimate_china_bond_yield_spec_from_workbook_uses_registered_source() -> None:
    result = estimate_china_bond_yield_spec_from_workbook(
        "data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
    )

    assert set(result.yield_spec.coefficients) == {
        "policy_rate",
        "inflation_expectation",
        "real_gdp",
    }
    assert result.source_path == "data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx"
    assert result.sheet_name == "Sheet1"
    assert result.diagnostics.nobs > 20
    assert 0.0 < result.yield_spec.intercept < 0.10


def test_estimate_china_bond_yield_spec_supports_date_window_and_ffill() -> None:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31", "2021-03-31"]
            ),
            "policy": [1.0, 2.0, 3.0, 4.0, 5.0],
            "inflation": [0.0, 0.0, None, 1.0, 1.0],
            "growth": [2.0, 0.0, 1.0, 3.0, 4.0],
            "yield": [0.5, 1.5, 2.5, 3.5, 4.5],
        }
    )

    window = estimate_china_bond_yield_spec(
        frame,
        target_column="yield",
        factor_columns={
            "policy_rate": "policy",
            "inflation_expectation": "inflation",
            "real_gdp": "growth",
        },
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        date_column="Date",
        start_date="2020-06-30",
        end_date="2021-03-31",
        fill_method="ffill",
    )

    assert window.diagnostics.nobs == 4
    assert str(window.diagnostics.sample_start.date()) == "2020-06-30"
    assert str(window.diagnostics.sample_end.date()) == "2021-03-31"
    assert window.diagnostics.fill_method == "ffill"


def test_estimate_china_bond_yield_spec_ffill_does_not_fill_target_column() -> None:
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2020-03-31", periods=6, freq="QE"),
            "policy": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "inflation": [0.0, 0.0, None, 1.0, 1.0, 1.0],
            "growth": [2.0, 0.0, 1.0, 3.0, 4.0, 5.0],
            "yield": [0.5, 1.5, 2.5, None, 4.5, 5.5],
        }
    )

    result = estimate_china_bond_yield_spec(
        frame,
        target_column="yield",
        factor_columns={
            "policy_rate": "policy",
            "inflation_expectation": "inflation",
            "real_gdp": "growth",
        },
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        date_column="Date",
        fill_method="ffill",
    )

    assert result.diagnostics.nobs == 5
    assert str(result.diagnostics.sample_end.date()) == "2021-06-30"


def test_estimate_china_bond_yield_spec_rejects_taa_output_dependency() -> None:
    with pytest.raises(ValueError, match="TAA output"):
        estimate_china_bond_yield_spec_from_workbook(
            "output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx",
            sheet_name="Sheet1",
            target_column="中债国债到期收益率:10年",
            factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        )


def test_run_estimated_china_bond_saa_connects_estimation_model_and_aggregation() -> None:
    quarters = pd.date_range("2026-03-31", periods=4, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame(
            {
                "scenario": ["中性"] * 4,
                "quarter": quarters,
                "policy_rate": [0.018, 0.018, 0.019, 0.019],
                "inflation_expectation": [0.010, 0.011, 0.012, 0.012],
                "real_gdp": [0.045, 0.044, 0.043, 0.042],
            }
        ),
        asset_inputs={
            "中债": pd.DataFrame(
                {
                    "scenario": ["中性"] * 4,
                    "quarter": quarters,
                    "previous_yield": [0.026, 0.026, 0.026, 0.026],
                    "duration": [5.0] * 4,
                    "carry_return": [0.006] * 4,
                    "rolldown_return": [0.001] * 4,
                }
            )
        },
    )

    result = run_estimated_china_bond_saa(
        context,
        estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        horizons=(4,),
    )

    assert result.estimation.diagnostics.nobs > 20
    assert result.quarterly_returns["asset"].unique().tolist() == ["中债"]
    assert {"predicted_yield", "yield_change"}.issubset(result.quarterly_details.columns)
    assert result.quarterly_returns.shape[0] == 4
    assert result.horizon_returns.iloc[0]["horizon_quarters"] == 4
    assert result.horizon_returns.iloc[0]["asset"] == "中债"


def test_run_estimated_china_bond_saa_rejects_percent_macro_context_values() -> None:
    quarters = pd.date_range("2026-03-31", periods=4, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame(
            {
                "scenario": ["中性"] * 4,
                "quarter": quarters,
                "policy_rate": [1.8, 1.8, 1.9, 1.9],
                "inflation_expectation": [1.0, 1.1, 1.2, 1.2],
                "real_gdp": [4.5, 4.4, 4.3, 4.2],
            }
        ),
        asset_inputs={
            "中债": pd.DataFrame(
                {
                    "scenario": ["中性"] * 4,
                    "quarter": quarters,
                    "previous_yield": [2.6] * 4,
                    "duration": [5.0] * 4,
                    "carry_return": [0.006] * 4,
                    "rolldown_return": [0.001] * 4,
                }
            )
        },
    )

    with pytest.raises(ValueError, match="decimal"):
        run_estimated_china_bond_saa(
            context,
            estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
            sheet_name="Sheet1",
            target_column="中债国债到期收益率:10年",
            factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
            horizons=(4,),
        )


def test_run_estimated_china_bond_saa_accepts_explicit_estimation_window() -> None:
    quarters = pd.date_range("2026-03-31", periods=4, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame(
            {
                "scenario": ["中性"] * 4,
                "quarter": quarters,
                "policy_rate": [0.0135, 0.0130, 0.0130, 0.0130],
                "inflation_expectation": [-0.0032, -0.0012, 0.0020, 0.0022],
                "real_gdp": [0.048, 0.049, 0.051, 0.052],
            }
        ),
        asset_inputs={
            "中债": pd.DataFrame(
                {
                    "scenario": ["中性"] * 4,
                    "quarter": quarters,
                    "previous_yield": [0.026] * 4,
                    "duration": [5.0] * 4,
                    "carry_return": [0.006] * 4,
                    "rolldown_return": [0.001] * 4,
                }
            )
        },
    )

    result = run_estimated_china_bond_saa(
        context,
        estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        start_date="2015-12-31",
        end_date="2025-09-30",
        fill_method="ffill",
        horizons=(4,),
    )

    assert str(result.estimation.diagnostics.sample_start.date()) == "2015-12-31"
    assert str(result.estimation.diagnostics.sample_end.date()) == "2025-09-30"
    assert result.estimation.diagnostics.fill_method == "ffill"


def test_estimate_partial_adjustment_yield_spec_fits_interpretable_parameters() -> None:
    frame = _toy_partial_adjustment_history(20)

    result = estimate_china_bond_partial_adjustment_yield_spec(
        frame,
        target_column="yield",
        factor_columns={
            "policy_rate": "policy",
            "inflation_expectation": "inflation",
            "real_gdp": "growth",
        },
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        date_column="Date",
    )

    assert result.yield_spec.persistence == pytest.approx(0.70)
    assert result.yield_spec.adjustment_speed == pytest.approx(0.30)
    assert result.yield_spec.coefficients == pytest.approx(
        {
            "policy_rate": 0.50,
            "inflation_expectation": 0.04,
            "real_gdp": 0.02,
        }
    )
    assert result.diagnostics.nobs == 19


def test_run_estimated_china_bond_saa_supports_partial_adjustment_model() -> None:
    quarters = pd.date_range("2026-03-31", periods=4, freq="QE")
    context = PredictionContext(
        macro_path=pd.DataFrame(
            {
                "scenario": ["中性"] * 4,
                "quarter": quarters,
                "policy_rate": [0.0135, 0.0130, 0.0130, 0.0130],
                "inflation_expectation": [-0.0032, -0.0012, 0.0020, 0.0022],
                "real_gdp": [0.048, 0.049, 0.051, 0.052],
            }
        ),
        asset_inputs={
            "中债": pd.DataFrame(
                {
                    "scenario": ["中性"] * 4,
                    "quarter": quarters,
                    "previous_yield": [0.026] * 4,
                    "duration": [5.0] * 4,
                    "carry_return": [0.006] * 4,
                    "rolldown_return": [0.001] * 4,
                }
            )
        },
    )

    result = run_estimated_china_bond_saa(
        context,
        estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        model_type=PARTIAL_ADJUSTMENT_MODEL,
        horizons=(4,),
    )

    assert result.estimation.yield_spec.persistence == pytest.approx(
        0.707030,
        abs=1e-3,
    )
    assert {"equilibrium_yield", "persistence", "adjustment_speed"}.issubset(
        result.quarterly_details.columns
    )
    assert result.quarterly_details["persistence"].nunique() == 1
    assert result.horizon_returns.iloc[0]["asset"] == "中债"


def _toy_partial_adjustment_history(rows: int) -> pd.DataFrame:
    data: list[dict[str, object]] = []
    previous_yield = 0.020
    for idx in range(rows):
        x_value = idx + 1
        policy_rate = 0.0100 + 0.0002 * x_value
        inflation_expectation = -0.0020 + 0.00003 * x_value**2
        real_gdp = 0.0400 + 0.00001 * x_value**3
        current_yield = (
            0.0040
            + 0.70 * previous_yield
            + 0.50 * policy_rate
            + 0.04 * inflation_expectation
            + 0.02 * real_gdp
        )
        data.append(
            {
                "Date": pd.Timestamp("2020-03-31") + pd.offsets.QuarterEnd(idx),
                "policy": policy_rate,
                "inflation": inflation_expectation,
                "growth": real_gdp,
                "yield": current_yield,
            }
        )
        previous_yield = current_yield
    return pd.DataFrame(data)
