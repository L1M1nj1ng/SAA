from __future__ import annotations

import pandas as pd
import pytest

from src.saa.validation.china_bond import (
    ChinaBondRealityBounds,
    build_china_bond_yield_bridge,
    build_china_bond_reality_bounds_from_history,
    compare_china_bond_yield_to_taa,
    load_china_bond_taa_yield_benchmark,
    validate_china_bond_saa_outputs,
)


def test_load_china_bond_taa_yield_benchmark_reads_reference_yields() -> None:
    benchmark = load_china_bond_taa_yield_benchmark(
        "output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx",
        target_name="中债国债到期收益率:10年",
    )

    assert benchmark.source_path == "output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx"
    assert set(benchmark.yield_path["scenario"]) == {"中性", "乐观", "悲观"}
    assert benchmark.yield_path.shape[0] == 12
    assert benchmark.yield_path["taa_yield"].max() < 0.10


def test_build_china_bond_reality_bounds_from_history_uses_registered_input() -> None:
    bounds = build_china_bond_reality_bounds_from_history(
        "data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
    )

    assert 0.0 < bounds.yield_lower < bounds.yield_upper < 0.10
    assert bounds.quarterly_return_lower < 0.0 < bounds.quarterly_return_upper


def test_compare_china_bond_yield_to_taa_marks_tolerance() -> None:
    quarter = pd.Timestamp("2026-03-31")
    saa_yields = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [quarter, pd.Timestamp("2026-06-30")],
            "predicted_yield": [0.020, 0.030],
        }
    )
    benchmark = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [quarter, pd.Timestamp("2026-06-30")],
            "taa_yield": [0.021, 0.022],
        }
    )

    comparison = compare_china_bond_yield_to_taa(
        saa_yields,
        benchmark,
        tolerance=0.005,
    )

    assert comparison["within_tolerance"].tolist() == [True, False]
    assert comparison["abs_difference"].round(3).tolist() == [0.001, 0.008]


def test_compare_china_bond_yield_to_taa_rejects_unmatched_rows() -> None:
    saa_yields = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "predicted_yield": [0.020, 0.030],
        }
    )
    benchmark = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "taa_yield": [0.021],
        }
    )

    with pytest.raises(ValueError, match="unmatched"):
        compare_china_bond_yield_to_taa(saa_yields, benchmark)


def test_build_china_bond_yield_bridge_returns_gap_by_estimation_variant() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "policy_rate": [0.0135, 0.0130],
            "inflation_expectation": [-0.0032, -0.0012],
            "real_gdp": [0.048, 0.049],
        }
    )
    benchmark = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "taa_yield": [0.0174, 0.0167],
        }
    )

    bridge = build_china_bond_yield_bridge(
        macro_path,
        benchmark,
        estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        target_column="中债国债到期收益率:10年",
        tolerance=0.005,
    )

    assert set(bridge["variant"]) == {
        "saa_full_sample",
        "saa_recent_window",
        "saa_recent_window_ffill",
    }
    assert {"nobs", "r_squared", "intercept", "abs_difference", "within_tolerance"}.issubset(
        bridge.columns
    )
    assert bridge.groupby("variant").size().eq(2).all()


def test_build_china_bond_yield_bridge_rejects_percent_macro_inputs() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "policy_rate": [1.35],
            "inflation_expectation": [-0.32],
            "real_gdp": [4.8],
        }
    )
    benchmark = pd.DataFrame(
        {
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "taa_yield": [0.0174],
        }
    )

    with pytest.raises(ValueError, match="decimal"):
        build_china_bond_yield_bridge(
            macro_path,
            benchmark,
            estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
            sheet_name="Sheet1",
            target_column="中债国债到期收益率:10年",
        )


def test_validate_china_bond_saa_outputs_flags_unrealistic_values() -> None:
    quarterly_details = pd.DataFrame(
        {
            "asset": ["中债"],
            "scenario": ["中性"],
            "quarter": [pd.Timestamp("2026-03-31")],
            "expected_return": [0.25],
            "predicted_yield": [0.20],
        }
    )
    horizon_returns = pd.DataFrame(
        {
            "asset": ["中债"],
            "scenario": ["中性"],
            "horizon_quarters": [4],
            "annualized_return": [0.30],
        }
    )

    report = validate_china_bond_saa_outputs(
        quarterly_details,
        horizon_returns,
        bounds=ChinaBondRealityBounds(
            yield_lower=0.0,
            yield_upper=0.08,
            quarterly_return_lower=-0.10,
            quarterly_return_upper=0.10,
            annualized_return_lower=-0.05,
            annualized_return_upper=0.12,
        ),
    )

    assert not report.all_passed
    assert {check.name for check in report.failed_checks} == {
        "predicted_yield_range",
        "quarterly_return_range",
        "annualized_return_range",
    }


def test_validate_china_bond_saa_outputs_accepts_realistic_values() -> None:
    quarterly_details = pd.DataFrame(
        {
            "asset": ["中债", "中债"],
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "expected_return": [0.010, -0.005],
            "predicted_yield": [0.022, 0.024],
        }
    )
    horizon_returns = pd.DataFrame(
        {
            "asset": ["中债"],
            "scenario": ["中性"],
            "horizon_quarters": [4],
            "annualized_return": [0.025],
        }
    )

    report = validate_china_bond_saa_outputs(
        quarterly_details,
        horizon_returns,
        bounds=ChinaBondRealityBounds(
            yield_lower=0.0,
            yield_upper=0.08,
            quarterly_return_lower=-0.10,
            quarterly_return_upper=0.10,
            annualized_return_lower=-0.05,
            annualized_return_upper=0.12,
        ),
    )

    assert report.all_passed
