from __future__ import annotations

import pytest

from src.saa.estimation.data_sources import (
    DataSourceRole,
    assert_saa_data_source_allowed,
    assert_saa_estimation_source_allowed,
    assert_saa_reference_source_allowed,
    get_registered_data_sources,
    get_registered_reference_sources,
    get_sources_for_asset,
)


def test_registered_saa_sources_do_not_use_taa_output_artifacts() -> None:
    sources = get_registered_data_sources()

    assert sources
    for source in sources:
        assert not source.path.startswith("output/")
        assert "/output/" not in source.path


def test_rejects_taa_output_coefficients_and_forecast_results() -> None:
    with pytest.raises(ValueError, match="TAA output"):
        assert_saa_data_source_allowed(
            "output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx"
        )

    with pytest.raises(ValueError, match="TAA output"):
        assert_saa_data_source_allowed("output/macro/GDP/GDP预测结果.xlsx")


def test_taa_output_can_be_registered_as_optional_reference_only() -> None:
    reference = assert_saa_reference_source_allowed(
        "output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx"
    )

    assert reference.role == DataSourceRole.REFERENCE
    assert reference.path.startswith("output/")
    assert reference in get_registered_reference_sources()
    with pytest.raises(ValueError, match="TAA output"):
        assert_saa_estimation_source_allowed(reference.path)

    yield_reference = assert_saa_reference_source_allowed(
        "output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx"
    )
    assert yield_reference.role == DataSourceRole.REFERENCE


def test_accepts_registered_input_history_data_source() -> None:
    source = assert_saa_data_source_allowed("data/processed/macro/GDP/GDP输入数据.xlsx")

    assert source.asset == "宏观"
    assert source.role == DataSourceRole.HISTORY


def test_china_bond_input_source_is_sheet_scoped() -> None:
    source = assert_saa_data_source_allowed(
        "data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
    )

    assert source.asset == "中债"
    with pytest.raises(ValueError, match="sheet"):
        assert_saa_data_source_allowed(
            "data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
            sheet_name="NotRegistered",
        )


def test_rejects_unregistered_processed_prediction_artifact() -> None:
    with pytest.raises(ValueError, match="not registered"):
        assert_saa_data_source_allowed(
            "data/processed/alts/股权/predicted_ERP_all_sheets_股权.xlsx"
        )


def test_asset_source_lookup_returns_only_requested_asset_and_shared_macro() -> None:
    sources = get_sources_for_asset("中债")

    assert sources
    assert {source.asset for source in sources}.issubset({"中债", "宏观"})
    assert any("China_bond" in source.path for source in sources)


def test_rejects_unregistered_sheet_in_mixed_workbook() -> None:
    source = assert_saa_data_source_allowed(
        "data/processed/alts/REITs/2-预测底稿.xlsx",
        sheet_name="4-宏观参数",
    )

    assert source.role == DataSourceRole.SCENARIO_INPUT
    with pytest.raises(ValueError, match="sheet"):
        assert_saa_data_source_allowed(
            "data/processed/alts/REITs/2-预测底稿.xlsx",
            sheet_name="2-线性模型",
        )


def test_scenario_input_sources_cannot_be_used_for_parameter_estimation() -> None:
    with pytest.raises(ValueError, match="parameter estimation"):
        assert_saa_estimation_source_allowed(
            "data/processed/alts/REITs/2-预测底稿.xlsx",
            sheet_name="4-宏观参数",
        )

    with pytest.raises(ValueError, match="parameter estimation"):
        assert_saa_estimation_source_allowed(
            "data/processed/alts/地产/外部输入.xlsx",
            sheet_name="假设参数",
        )


def test_history_sheet_in_mixed_workbook_can_be_used_for_estimation() -> None:
    source = assert_saa_estimation_source_allowed(
        "data/processed/alts/地产/外部输入.xlsx",
        sheet_name="宏观指标",
    )

    assert source.asset == "地产"
    assert source.role == DataSourceRole.HISTORY
