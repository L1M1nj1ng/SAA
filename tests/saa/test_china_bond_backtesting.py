from __future__ import annotations

import pandas as pd
import pytest

from src.saa.backtesting.china_bond import (
    ChinaBondBacktestVariant,
    ChinaBondTotalReturnAssumption,
    aggregate_china_bond_total_return_backtest_horizons,
    run_china_bond_total_return_backtest,
    run_china_bond_yield_backtest,
    summarize_china_bond_total_return_backtest,
    summarize_china_bond_yield_backtest,
)
from src.saa.estimation.china_bond import DEFAULT_CHINA_BOND_FACTOR_COLUMNS


def test_run_china_bond_yield_backtest_returns_out_of_sample_errors_by_variant() -> None:
    frame = _toy_china_bond_history(12)
    variants = (
        ChinaBondBacktestVariant("expanding", min_train_observations=5),
        ChinaBondBacktestVariant(
            "rolling_6q",
            lookback_observations=6,
            min_train_observations=5,
        ),
    )

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=variants,
    )

    assert set(backtest["variant"]) == {"expanding", "rolling_6q"}
    assert backtest.groupby("variant").size().to_dict() == {
        "expanding": 7,
        "rolling_6q": 7,
    }
    assert {
        "forecast_date",
        "predicted_yield",
        "actual_yield",
        "error",
        "abs_error",
        "train_nobs",
        "r_squared",
        "sample_start",
        "sample_end",
        "forecast_mode",
        "coefficient_policy_rate",
    }.issubset(backtest.columns)
    assert backtest["abs_error"].max() < 1e-10
    assert (backtest["sample_end"] < backtest["forecast_date"]).all()
    assert backtest["forecast_mode"].unique().tolist() == ["conditional_current_factors"]


def test_run_china_bond_yield_backtest_supports_partial_adjustment_model() -> None:
    frame = _toy_partial_adjustment_history(24)

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "partial_adjustment",
                min_train_observations=12,
                model_type="partial_adjustment",
            ),
        ),
    )

    assert backtest["model_type"].unique().tolist() == ["partial_adjustment"]
    assert backtest["forecast_mode"].unique().tolist() == [
        "conditional_current_factors_partial_adjustment"
    ]
    assert backtest["abs_error"].max() < 1e-10
    assert backtest["persistence"].between(0.0, 1.0).all()
    assert backtest["adjustment_speed"].between(0.0, 1.0).all()
    assert backtest["previous_actual_yield"].notna().all()


def test_partial_adjustment_rolling_window_allows_one_lag_observation_loss() -> None:
    frame = _toy_partial_adjustment_history(20)

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "partial_rolling_8q",
                lookback_observations=8,
                min_train_observations=8,
                model_type="partial_adjustment",
            ),
        ),
    )

    assert not backtest.empty
    assert backtest["train_nobs"].min() == 7
    assert backtest["abs_error"].max() < 1e-10


def test_partial_adjustment_uses_strict_previous_quarter_yield_after_missing_rows() -> None:
    frame = _toy_partial_adjustment_history(20)
    frame.loc[10, "通胀预期"] = None

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "partial_expanding",
                min_train_observations=8,
                model_type="partial_adjustment",
            ),
        ),
    )

    target_date = pd.Timestamp(frame.loc[11, "Date"])
    row_after_missing_factor = backtest.loc[backtest["forecast_date"] == target_date].iloc[0]
    assert row_after_missing_factor["previous_actual_yield"] == pytest.approx(
        frame.loc[10, "中债国债到期收益率:10年"]
    )
    assert backtest["abs_error"].max() < 1e-10


def test_partial_adjustment_backtest_skips_prediction_after_missing_quarter() -> None:
    frame = _toy_partial_adjustment_history(20)
    skipped_quarter = pd.Timestamp(frame.loc[10, "Date"])
    frame = frame.drop(index=10).reset_index(drop=True)
    quarter_after_gap = pd.Timestamp(frame.loc[10, "Date"])

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "partial_expanding",
                min_train_observations=8,
                model_type="partial_adjustment",
            ),
        ),
    )

    assert skipped_quarter not in set(backtest["forecast_date"])
    assert quarter_after_gap not in set(backtest["forecast_date"])


def test_partial_adjustment_boundary_reestimates_macro_coefficients_when_rho_hits_cap() -> None:
    frame = _toy_partial_adjustment_boundary_history(20)

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "partial_expanding",
                min_train_observations=8,
                model_type="partial_adjustment",
            ),
        ),
    )

    latest = backtest.iloc[-1]
    assert latest["persistence"] == pytest.approx(1.0)
    assert latest["coefficient_policy_rate"] > 0.1
    assert latest["abs_error"] < 0.01


def test_run_china_bond_yield_backtest_rejects_unknown_model_type() -> None:
    frame = _toy_china_bond_history(12)

    with pytest.raises(ValueError, match="model_type"):
        run_china_bond_yield_backtest(
            frame,
            target_column="中债国债到期收益率:10年",
            factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
            source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
            sheet_name="Sheet1",
            source_unit="raw",
            variants=(
                ChinaBondBacktestVariant(
                    "unknown",
                    min_train_observations=8,
                    model_type="unknown",
                ),
            ),
        )


def test_summarize_china_bond_yield_backtest_reports_error_metrics() -> None:
    backtest = pd.DataFrame(
        {
            "variant": ["expanding", "expanding", "rolling_6q", "rolling_6q"],
            "forecast_date": pd.to_datetime(
                ["2020-03-31", "2020-06-30", "2020-03-31", "2020-06-30"]
            ),
            "error": [0.001, -0.003, 0.002, 0.004],
            "abs_error": [0.001, 0.003, 0.002, 0.004],
            "predicted_yield": [0.022, 0.021, 0.020, 0.023],
            "actual_yield": [0.021, 0.024, 0.018, 0.019],
            "train_nobs": [8, 9, 6, 6],
            "r_squared": [0.80, 0.82, 0.75, 0.77],
        }
    )

    summary = summarize_china_bond_yield_backtest(backtest)

    assert summary["variant"].tolist() == ["expanding", "rolling_6q"]
    assert summary["forecast_count"].tolist() == [2, 2]
    assert summary["mean_abs_error"].round(4).tolist() == [0.0020, 0.0030]
    assert summary["bias"].round(4).tolist() == [-0.0010, 0.0030]
    assert summary["max_abs_error"].round(4).tolist() == [0.0030, 0.0040]
    assert summary["mean_train_nobs"].round(1).tolist() == [8.5, 6.0]


def test_summarize_china_bond_yield_backtest_can_use_common_forecast_dates() -> None:
    backtest = pd.DataFrame(
        {
            "variant": ["rolling", "rolling", "ffill", "ffill", "ffill"],
            "forecast_date": pd.to_datetime(
                ["2020-03-31", "2020-06-30", "2020-03-31", "2020-06-30", "2020-09-30"]
            ),
            "error": [0.001, -0.003, 0.002, 0.004, 0.020],
            "abs_error": [0.001, 0.003, 0.002, 0.004, 0.020],
            "predicted_yield": [0.022, 0.021, 0.020, 0.023, 0.050],
            "actual_yield": [0.021, 0.024, 0.018, 0.019, 0.030],
            "train_nobs": [8, 9, 6, 6, 6],
            "r_squared": [0.80, 0.82, 0.75, 0.77, 0.76],
        }
    )

    summary = summarize_china_bond_yield_backtest(
        backtest,
        require_common_forecast_dates=True,
    )

    assert summary["variant"].tolist() == ["rolling", "ffill"]
    assert summary["forecast_count"].tolist() == [2, 2]
    assert summary["total_forecast_count"].tolist() == [2, 3]
    assert summary["excluded_forecast_count"].tolist() == [0, 1]
    assert summary["mean_abs_error"].round(4).tolist() == [0.0020, 0.0030]


def test_run_china_bond_yield_backtest_raises_when_no_variant_has_enough_history() -> None:
    frame = _toy_china_bond_history(8)

    with pytest.raises(ValueError, match="No China bond backtest forecasts"):
        run_china_bond_yield_backtest(
            frame,
            target_column="中债国债到期收益率:10年",
            factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
            source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
            sheet_name="Sheet1",
            source_unit="raw",
            variants=(
                ChinaBondBacktestVariant("expanding", min_train_observations=20),
            ),
        )


def test_run_china_bond_yield_backtest_skips_dates_before_effective_history_is_available() -> None:
    frame = _toy_china_bond_history(12)
    frame.loc[:3, ["政策利率", "通胀预期", "实际GDP增速"]] = None

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(ChinaBondBacktestVariant("expanding", min_train_observations=5),),
    )

    assert backtest["forecast_date"].tolist() == [
        pd.Timestamp("2022-06-30"),
        pd.Timestamp("2022-09-30"),
        pd.Timestamp("2022-12-31"),
    ]


def test_run_china_bond_yield_backtest_ffill_factors_but_never_scores_filled_targets() -> None:
    frame = _toy_china_bond_history(12)
    missing_target_date = frame.loc[8, "Date"]
    factor_only_fill_date = frame.loc[9, "Date"]
    frame.loc[8, "中债国债到期收益率:10年"] = None
    frame.loc[9, "通胀预期"] = None

    backtest = run_china_bond_yield_backtest(
        frame,
        target_column="中债国债到期收益率:10年",
        factor_columns=DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        sheet_name="Sheet1",
        source_unit="raw",
        variants=(
            ChinaBondBacktestVariant(
                "expanding_ffill",
                min_train_observations=5,
                fill_method="ffill",
            ),
        ),
    )

    forecast_dates = set(backtest["forecast_date"])
    assert pd.Timestamp(missing_target_date) not in forecast_dates
    assert pd.Timestamp(factor_only_fill_date) in forecast_dates


def test_run_china_bond_total_return_backtest_translates_yield_error_to_return_error() -> None:
    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30"]),
            "中债国债到期收益率:10年": [0.020, 0.021, 0.019],
        }
    )
    yield_backtest = pd.DataFrame(
        {
            "variant": ["rolling", "rolling"],
            "forecast_date": pd.to_datetime(["2020-06-30", "2020-09-30"]),
            "predicted_yield": [0.022, 0.018],
            "actual_yield": [0.021, 0.019],
            "forecast_mode": ["conditional_current_factors", "conditional_current_factors"],
        }
    )

    total_return = run_china_bond_total_return_backtest(
        yield_backtest,
        history,
        target_column="中债国债到期收益率:10年",
        source_unit="raw",
        assumption=ChinaBondTotalReturnAssumption(
            duration=5.0,
            carry_quarter_fraction=0.25,
            static_rolldown_return=0.0,
        ),
    )

    assert total_return["previous_actual_yield"].round(3).tolist() == [0.020, 0.021]
    assert total_return["carry_return"].round(5).tolist() == [0.00500, 0.00525]
    assert total_return["predicted_return"].round(5).tolist() == [-0.00500, 0.02025]
    assert total_return["actual_return"].round(5).tolist() == [0.00000, 0.01525]
    assert total_return["return_error"].round(5).tolist() == [-0.00500, 0.00500]
    assert total_return["return_backtest_mode"].unique().tolist() == ["duration_proxy"]
    assert total_return["actual_return_proxy"].round(5).tolist() == [0.00000, 0.01525]


def test_run_china_bond_total_return_backtest_converts_explicit_percent_yield_backtest() -> None:
    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-03-31", "2020-06-30"]),
            "中债国债到期收益率:10年": [2.0, 2.1],
        }
    )
    yield_backtest = pd.DataFrame(
        {
            "variant": ["rolling"],
            "forecast_date": pd.to_datetime(["2020-06-30"]),
            "predicted_yield": [2.2],
            "actual_yield": [2.1],
        }
    )

    total_return = run_china_bond_total_return_backtest(
        yield_backtest,
        history,
        target_column="中债国债到期收益率:10年",
        source_unit="percent",
        yield_backtest_unit="percent",
    )

    assert total_return.iloc[0]["predicted_yield"] == pytest.approx(0.022)
    assert total_return.iloc[0]["actual_yield"] == pytest.approx(0.021)
    assert total_return.iloc[0]["predicted_return"] == pytest.approx(-0.005)


def test_run_china_bond_total_return_backtest_rejects_percent_yield_backtest_by_default() -> None:
    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-03-31", "2020-06-30"]),
            "中债国债到期收益率:10年": [2.0, 2.1],
        }
    )
    yield_backtest = pd.DataFrame(
        {
            "variant": ["rolling"],
            "forecast_date": pd.to_datetime(["2020-06-30"]),
            "predicted_yield": [2.2],
            "actual_yield": [2.1],
        }
    )

    with pytest.raises(ValueError, match="yield_backtest_unit"):
        run_china_bond_total_return_backtest(
            yield_backtest,
            history,
            target_column="中债国债到期收益率:10年",
            source_unit="percent",
        )


def test_run_china_bond_total_return_backtest_skips_rows_without_previous_actual_yield() -> None:
    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-06-30"]),
            "中债国债到期收益率:10年": [0.021],
        }
    )
    yield_backtest = pd.DataFrame(
        {
            "variant": ["rolling"],
            "forecast_date": pd.to_datetime(["2020-06-30"]),
            "predicted_yield": [0.022],
            "actual_yield": [0.021],
        }
    )

    with pytest.raises(ValueError, match="No China bond total return"):
        run_china_bond_total_return_backtest(
            yield_backtest,
            history,
            target_column="中债国债到期收益率:10年",
            source_unit="raw",
        )


def test_summarize_china_bond_total_return_backtest_reports_proxy_error_metrics() -> None:
    backtest = pd.DataFrame(
        {
            "variant": ["rolling", "rolling", "ffill"],
            "forecast_date": pd.to_datetime(["2020-06-30", "2020-09-30", "2020-06-30"]),
            "predicted_return": [-0.005, 0.020, -0.004],
            "actual_return": [0.000, 0.015, 0.000],
            "return_error": [-0.005, 0.005, -0.004],
            "abs_return_error": [0.005, 0.005, 0.004],
            "duration": [5.0, 5.0, 5.0],
        }
    )

    summary = summarize_china_bond_total_return_backtest(backtest)

    assert summary["variant"].tolist() == ["rolling", "ffill"]
    assert summary["forecast_count"].tolist() == [2, 1]
    assert summary["mean_abs_return_error"].round(3).tolist() == [0.005, 0.004]
    assert summary["predicted_return_min"].round(3).tolist() == [-0.005, -0.004]
    assert summary["actual_return_max"].round(3).tolist() == [0.015, 0.000]


def test_aggregate_china_bond_total_return_backtest_horizons_compounds_contiguous_returns() -> None:
    backtest = pd.DataFrame(
        {
            "variant": ["rolling"] * 5,
            "forecast_date": pd.date_range("2020-03-31", periods=5, freq="QE"),
            "predicted_return": [0.010, 0.020, 0.000, -0.010, 0.005],
            "actual_return": [0.010, 0.010, 0.000, 0.000, 0.005],
        }
    )

    horizons = aggregate_china_bond_total_return_backtest_horizons(backtest, horizons=(4,))

    assert horizons["variant"].tolist() == ["rolling", "rolling"]
    assert horizons["horizon_quarters"].tolist() == [4, 4]
    assert horizons["horizon_backtest_mode"].unique().tolist() == [
        "rolling_conditional_quarter_sequence"
    ]
    assert horizons["start_quarter"].tolist() == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-06-30"),
    ]
    first_predicted = (1.010 * 1.020 * 1.000 * 0.990) - 1.0
    first_actual = (1.010 * 1.010 * 1.000 * 1.000) - 1.0
    assert horizons.iloc[0]["predicted_cumulative_return"] == pytest.approx(first_predicted)
    assert horizons.iloc[0]["actual_cumulative_return"] == pytest.approx(first_actual)


def _toy_china_bond_history(rows: int) -> pd.DataFrame:
    data: list[dict[str, object]] = []
    for idx in range(rows):
        x_value = idx + 1
        policy_rate = 0.0100 + 0.0002 * x_value
        inflation_expectation = -0.0020 + 0.00003 * x_value**2
        real_gdp = 0.0400 + 0.00001 * x_value**3
        target = (
            0.0080
            + 0.55 * policy_rate
            + 0.08 * inflation_expectation
            + 0.03 * real_gdp
        )
        data.append(
            {
                "Date": pd.Timestamp("2020-03-31") + pd.offsets.QuarterEnd(idx),
                "政策利率": policy_rate,
                "通胀预期": inflation_expectation,
                "实际GDP增速": real_gdp,
                "中债国债到期收益率:10年": target,
            }
        )
    return pd.DataFrame(data)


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
                "政策利率": policy_rate,
                "通胀预期": inflation_expectation,
                "实际GDP增速": real_gdp,
                "中债国债到期收益率:10年": current_yield,
            }
        )
        previous_yield = current_yield
    return pd.DataFrame(data)


def _toy_partial_adjustment_boundary_history(rows: int) -> pd.DataFrame:
    data: list[dict[str, object]] = []
    noise = pd.Series(
        [
            0.0007832725686967,
            -0.0004546017416275,
            0.0010832920031722,
            -0.0005182605284880,
            0.0008934717205144,
            -0.0010919654150957,
            0.0003604382979038,
            0.0001109105407107,
            0.0000505022753811,
            0.0005706431940273,
            -0.0012642457837615,
            -0.0003436115803245,
            -0.0021315770607338,
            -0.0008625980526918,
            -0.0003936037918064,
            -0.0002160141401275,
            -0.0000991616261122,
            0.0014410761581649,
            0.0009764218053552,
            0.0003476092056831,
        ]
    )
    previous_yield = 0.0200
    for idx in range(rows):
        x_value = idx + 1
        policy_rate = 0.0100 + 0.0002 * x_value
        inflation_expectation = 0.0010
        real_gdp = 0.0400
        current_yield = previous_yield + 0.50 * policy_rate + float(noise.iloc[idx])
        data.append(
            {
                "Date": pd.Timestamp("2020-03-31") + pd.offsets.QuarterEnd(idx),
                "政策利率": policy_rate,
                "通胀预期": inflation_expectation,
                "实际GDP增速": real_gdp,
                "中债国债到期收益率:10年": current_yield,
            }
        )
        previous_yield = current_yield
    return pd.DataFrame(data)
