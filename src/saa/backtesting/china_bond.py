from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from src.saa.estimation.china_bond import DEFAULT_CHINA_BOND_FACTOR_COLUMNS
from src.saa.estimation.china_bond import LEVEL_REGRESSION_MODEL
from src.saa.estimation.china_bond import PARTIAL_ADJUSTMENT_MODEL
from src.saa.estimation.china_bond import RegressionDiagnostics
from src.saa.estimation.china_bond import estimate_china_bond_partial_adjustment_yield_spec
from src.saa.estimation.china_bond import estimate_china_bond_yield_spec
from src.saa.estimation.data_sources import assert_saa_estimation_source_allowed


@dataclass(frozen=True)
class ChinaBondBacktestVariant:
    """One interpretable China bond yield backtest policy."""

    name: str
    lookback_observations: int | None = None
    min_train_observations: int = 40
    fill_method: str | None = None
    model_type: str = LEVEL_REGRESSION_MODEL


@dataclass(frozen=True)
class ChinaBondTotalReturnAssumption:
    """Assumptions for duration-proxy China bond total return backtests."""

    duration: float = 5.0
    carry_quarter_fraction: float = 0.25
    static_rolldown_return: float = 0.0


DEFAULT_CHINA_BOND_BACKTEST_VARIANTS: tuple[ChinaBondBacktestVariant, ...] = (
    ChinaBondBacktestVariant("expanding_window", min_train_observations=40),
    ChinaBondBacktestVariant(
        "rolling_40q",
        lookback_observations=40,
        min_train_observations=40,
    ),
    ChinaBondBacktestVariant(
        "rolling_40q_ffill",
        lookback_observations=40,
        min_train_observations=40,
        fill_method="ffill",
    ),
)


def run_china_bond_yield_backtest(
    frame: pd.DataFrame,
    *,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_path: str,
    sheet_name: str,
    source_unit: str = "raw",
    date_column: str = "Date",
    variants: tuple[ChinaBondBacktestVariant, ...] = DEFAULT_CHINA_BOND_BACKTEST_VARIANTS,
) -> pd.DataFrame:
    """Run conditional out-of-sample yield backtests for China bond variants."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    model_factors = factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS
    _validate_backtest_inputs(
        frame,
        target_column=target_column,
        factor_columns=model_factors,
        source_unit=source_unit,
        date_column=date_column,
        variants=variants,
    )

    required_columns = [target_column, *model_factors.values()]
    working = frame[[date_column, *required_columns]].copy()
    working[date_column] = pd.to_datetime(working[date_column], errors="raise")
    working[required_columns] = working[required_columns].apply(pd.to_numeric, errors="coerce")
    working = working.sort_values(date_column).reset_index(drop=True)

    rows: list[dict[str, object]] = []
    factor_input_columns = list(model_factors.values())
    for variant in variants:
        forecast_frame = working.copy()
        if variant.fill_method == "ffill":
            forecast_frame[factor_input_columns] = forecast_frame[factor_input_columns].ffill()

        for row_position, current_row in forecast_frame.iterrows():
            if not _row_has_required_values(current_row, required_columns):
                continue

            train_frame = working.iloc[:row_position].copy()
            if variant.lookback_observations is not None:
                train_frame = train_frame.tail(variant.lookback_observations)
            if len(train_frame) < variant.min_train_observations:
                continue
            if (
                _effective_training_observations(
                    train_frame,
                    required_columns=required_columns,
                    factor_columns=factor_input_columns,
                    fill_method=variant.fill_method,
                )
                < variant.min_train_observations
            ):
                continue

            prediction_inputs = {
                factor_name: _convert_unit(current_row[column], source_unit=source_unit)
                for factor_name, column in model_factors.items()
            }
            actual_yield = _convert_unit(current_row[target_column], source_unit=source_unit)

            if variant.model_type == LEVEL_REGRESSION_MODEL:
                estimation = estimate_china_bond_yield_spec(
                    train_frame,
                    target_column=target_column,
                    factor_columns=model_factors,
                    source_path=source_path,
                    sheet_name=sheet_name,
                    source_unit=source_unit,
                    date_column=date_column,
                    fill_method=variant.fill_method,
                )
                if estimation.diagnostics.nobs < variant.min_train_observations:
                    continue
                prediction_frame = pd.DataFrame([prediction_inputs])
                predicted_yield = float(
                    estimation.yield_spec.predict_yield(prediction_frame).iloc[0]
                )
                result_row = _build_yield_backtest_row(
                    variant=variant,
                    current_row=current_row,
                    predicted_yield=predicted_yield,
                    actual_yield=actual_yield,
                    diagnostics=estimation.diagnostics,
                    source_path=source_path,
                    sheet_name=sheet_name,
                    forecast_date=pd.Timestamp(current_row[date_column]),
                    forecast_mode="conditional_current_factors",
                    extra_columns={
                        "equilibrium_yield": predicted_yield,
                        "previous_actual_yield": np.nan,
                        "persistence": np.nan,
                        "adjustment_speed": np.nan,
                    },
                )
                for factor_name, coefficient in estimation.yield_spec.coefficients.items():
                    result_row[f"coefficient_{factor_name}"] = coefficient
                rows.append(result_row)
                continue

            if variant.model_type == PARTIAL_ADJUSTMENT_MODEL:
                previous_actual_yield = _previous_actual_yield_for_position(
                    working,
                    row_position=row_position,
                    target_column=target_column,
                    date_column=date_column,
                    source_unit=source_unit,
                )
                if previous_actual_yield is None:
                    continue
                try:
                    estimation = estimate_china_bond_partial_adjustment_yield_spec(
                        train_frame,
                        target_column=target_column,
                        factor_columns=model_factors,
                        source_path=source_path,
                        sheet_name=sheet_name,
                        source_unit=source_unit,
                        date_column=date_column,
                        fill_method=variant.fill_method,
                    )
                except ValueError:
                    continue
                minimum_partial_nobs = max(
                    len(model_factors) + 2,
                    variant.min_train_observations - 1,
                )
                if estimation.diagnostics.nobs < minimum_partial_nobs:
                    continue
                prediction_frame = pd.DataFrame([prediction_inputs])
                yield_spec = estimation.yield_spec
                predicted_yield = float(
                    yield_spec.predict_yield(
                        prediction_frame,
                        previous_yield=previous_actual_yield,
                    ).iloc[0]
                )
                equilibrium_yield = float(yield_spec.equilibrium_yield(prediction_frame).iloc[0])
                result_row = _build_yield_backtest_row(
                    variant=variant,
                    current_row=current_row,
                    predicted_yield=predicted_yield,
                    actual_yield=actual_yield,
                    diagnostics=estimation.diagnostics,
                    source_path=source_path,
                    sheet_name=sheet_name,
                    forecast_date=pd.Timestamp(current_row[date_column]),
                    forecast_mode="conditional_current_factors_partial_adjustment",
                    extra_columns={
                        "equilibrium_yield": equilibrium_yield,
                        "previous_actual_yield": previous_actual_yield,
                        "persistence": yield_spec.persistence,
                        "adjustment_speed": yield_spec.adjustment_speed,
                        "coefficient_previous_yield": yield_spec.persistence,
                    },
                )
                for factor_name, coefficient in yield_spec.coefficients.items():
                    result_row[f"coefficient_{factor_name}"] = coefficient
                rows.append(result_row)
                continue

            raise ValueError(f"Unsupported China bond backtest model_type: {variant.model_type}")

    if not rows:
        raise ValueError("No China bond backtest forecasts could be produced")

    return pd.DataFrame(rows).sort_values(["variant", "forecast_date"]).reset_index(drop=True)


def run_china_bond_yield_backtest_from_workbook(
    source_path: str,
    *,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_unit: str = "percent",
    date_column: str = "Date",
    variants: tuple[ChinaBondBacktestVariant, ...] = DEFAULT_CHINA_BOND_BACKTEST_VARIANTS,
) -> pd.DataFrame:
    """Load registered China bond history and run yield backtests."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    frame = pd.read_excel(source_path, sheet_name=sheet_name)
    return run_china_bond_yield_backtest(
        frame,
        target_column=target_column,
        factor_columns=factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path=source_path,
        sheet_name=sheet_name,
        source_unit=source_unit,
        date_column=date_column,
        variants=variants,
    )


def summarize_china_bond_yield_backtest(
    backtest: pd.DataFrame,
    *,
    require_common_forecast_dates: bool = False,
) -> pd.DataFrame:
    """Summarize China bond backtest errors by variant."""
    required_columns = {
        "variant",
        "error",
        "abs_error",
        "predicted_yield",
        "actual_yield",
        "train_nobs",
        "r_squared",
    }
    if require_common_forecast_dates:
        required_columns.add("forecast_date")
    missing = required_columns - set(backtest.columns)
    if missing:
        raise ValueError(f"China bond backtest summary missing columns: {sorted(missing)}")

    working = backtest.copy()
    total_counts = working.groupby("variant", sort=False).size()
    if require_common_forecast_dates:
        working["forecast_date"] = pd.to_datetime(working["forecast_date"], errors="raise")
        date_sets = [
            set(group["forecast_date"])
            for _, group in working.groupby("variant", sort=False)
        ]
        common_dates = set.intersection(*date_sets) if date_sets else set()
        if not common_dates:
            raise ValueError("China bond backtest variants have no common forecast dates")
        working = working[working["forecast_date"].isin(common_dates)]

    summaries: list[dict[str, object]] = []
    for variant, group in working.groupby("variant", sort=False):
        errors = pd.to_numeric(group["error"], errors="raise")
        abs_errors = pd.to_numeric(group["abs_error"], errors="raise")
        total_count = int(total_counts.loc[variant])
        summaries.append(
            {
                "variant": variant,
                "forecast_count": int(len(group)),
                "total_forecast_count": total_count,
                "excluded_forecast_count": total_count - int(len(group)),
                "bias": float(errors.mean()),
                "mean_abs_error": float(abs_errors.mean()),
                "median_abs_error": float(abs_errors.median()),
                "rmse": float(np.sqrt((errors * errors).mean())),
                "max_abs_error": float(abs_errors.max()),
                "mean_train_nobs": float(pd.to_numeric(group["train_nobs"]).mean()),
                "mean_r_squared": float(pd.to_numeric(group["r_squared"]).mean()),
                "predicted_yield_min": float(pd.to_numeric(group["predicted_yield"]).min()),
                "predicted_yield_max": float(pd.to_numeric(group["predicted_yield"]).max()),
                "actual_yield_min": float(pd.to_numeric(group["actual_yield"]).min()),
                "actual_yield_max": float(pd.to_numeric(group["actual_yield"]).max()),
            }
        )

    return pd.DataFrame(summaries)


def run_china_bond_total_return_backtest(
    yield_backtest: pd.DataFrame,
    history_frame: pd.DataFrame,
    *,
    target_column: str,
    source_unit: str = "raw",
    yield_backtest_unit: str = "decimal",
    date_column: str = "Date",
    assumption: ChinaBondTotalReturnAssumption = ChinaBondTotalReturnAssumption(),
    asset: str = "中债",
) -> pd.DataFrame:
    """Translate yield backtest errors into quarterly duration-proxy total returns."""
    _validate_total_return_inputs(
        yield_backtest,
        history_frame,
        target_column=target_column,
        source_unit=source_unit,
        yield_backtest_unit=yield_backtest_unit,
        date_column=date_column,
        assumption=assumption,
    )
    previous_yields = _previous_quarter_yield_lookup(
        history_frame,
        target_column=target_column,
        source_unit=source_unit,
        date_column=date_column,
    )

    rows: list[dict[str, object]] = []
    for _, row in yield_backtest.sort_values(["variant", "forecast_date"]).iterrows():
        forecast_date = pd.Timestamp(row["forecast_date"])
        previous_period = forecast_date.to_period("Q") - 1
        if previous_period not in previous_yields:
            continue

        previous_actual_yield = previous_yields[previous_period]
        predicted_yield = _convert_yield_backtest_unit(
            row["predicted_yield"],
            yield_backtest_unit=yield_backtest_unit,
        )
        actual_yield = _convert_yield_backtest_unit(
            row["actual_yield"],
            yield_backtest_unit=yield_backtest_unit,
        )
        carry_return = previous_actual_yield * assumption.carry_quarter_fraction
        rolldown_return = assumption.static_rolldown_return
        predicted_return = (
            carry_return
            + rolldown_return
            - assumption.duration * (predicted_yield - previous_actual_yield)
        )
        actual_return = (
            carry_return
            + rolldown_return
            - assumption.duration * (actual_yield - previous_actual_yield)
        )
        return_error = predicted_return - actual_return

        result_row = row.to_dict()
        result_row.update(
            {
                "asset": asset,
                "forecast_date": forecast_date,
                "previous_actual_yield": previous_actual_yield,
                "predicted_yield": predicted_yield,
                "actual_yield": actual_yield,
                "yield_change_predicted": predicted_yield - previous_actual_yield,
                "yield_change_actual": actual_yield - previous_actual_yield,
                "yield_error": predicted_yield - actual_yield,
                "duration": assumption.duration,
                "carry_return": carry_return,
                "rolldown_return": rolldown_return,
                "predicted_return": predicted_return,
                "actual_return": actual_return,
                "predicted_return_proxy": predicted_return,
                "actual_return_proxy": actual_return,
                "return_error": return_error,
                "abs_return_error": abs(return_error),
                "squared_return_error": return_error * return_error,
                "return_backtest_mode": "duration_proxy",
            }
        )
        rows.append(result_row)

    if not rows:
        raise ValueError("No China bond total return backtest rows could be produced")

    return pd.DataFrame(rows).sort_values(["variant", "forecast_date"]).reset_index(drop=True)


def run_china_bond_total_return_backtest_from_workbook(
    source_path: str,
    *,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_unit: str = "percent",
    yield_backtest_unit: str = "decimal",
    date_column: str = "Date",
    variants: tuple[ChinaBondBacktestVariant, ...] = DEFAULT_CHINA_BOND_BACKTEST_VARIANTS,
    assumption: ChinaBondTotalReturnAssumption = ChinaBondTotalReturnAssumption(),
    asset: str = "中债",
) -> pd.DataFrame:
    """Run the registered-workbook yield backtest and translate it to total returns."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    history_frame = pd.read_excel(source_path, sheet_name=sheet_name)
    yield_backtest = run_china_bond_yield_backtest(
        history_frame,
        target_column=target_column,
        factor_columns=factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path=source_path,
        sheet_name=sheet_name,
        source_unit=source_unit,
        date_column=date_column,
        variants=variants,
    )
    return run_china_bond_total_return_backtest(
        yield_backtest,
        history_frame,
        target_column=target_column,
        source_unit=source_unit,
        yield_backtest_unit=yield_backtest_unit,
        date_column=date_column,
        assumption=assumption,
        asset=asset,
    )


def summarize_china_bond_total_return_backtest(
    backtest: pd.DataFrame,
    *,
    require_common_forecast_dates: bool = False,
) -> pd.DataFrame:
    """Summarize duration-proxy total return backtest errors by variant."""
    required_columns = {
        "variant",
        "predicted_return",
        "actual_return",
        "return_error",
        "abs_return_error",
        "duration",
    }
    if require_common_forecast_dates:
        required_columns.add("forecast_date")
    missing = required_columns - set(backtest.columns)
    if missing:
        raise ValueError(f"China bond total return summary missing columns: {sorted(missing)}")

    working = backtest.copy()
    total_counts = working.groupby("variant", sort=False).size()
    if require_common_forecast_dates:
        working["forecast_date"] = pd.to_datetime(working["forecast_date"], errors="raise")
        date_sets = [
            set(group["forecast_date"])
            for _, group in working.groupby("variant", sort=False)
        ]
        common_dates = set.intersection(*date_sets) if date_sets else set()
        if not common_dates:
            raise ValueError("China bond total return variants have no common forecast dates")
        working = working[working["forecast_date"].isin(common_dates)]

    summaries: list[dict[str, object]] = []
    for variant, group in working.groupby("variant", sort=False):
        errors = pd.to_numeric(group["return_error"], errors="raise")
        abs_errors = pd.to_numeric(group["abs_return_error"], errors="raise")
        total_count = int(total_counts.loc[variant])
        summaries.append(
            {
                "variant": variant,
                "forecast_count": int(len(group)),
                "total_forecast_count": total_count,
                "excluded_forecast_count": total_count - int(len(group)),
                "bias_return": float(errors.mean()),
                "mean_abs_return_error": float(abs_errors.mean()),
                "median_abs_return_error": float(abs_errors.median()),
                "rmse_return": float(np.sqrt((errors * errors).mean())),
                "max_abs_return_error": float(abs_errors.max()),
                "mean_duration": float(pd.to_numeric(group["duration"]).mean()),
                "predicted_return_min": float(pd.to_numeric(group["predicted_return"]).min()),
                "predicted_return_max": float(pd.to_numeric(group["predicted_return"]).max()),
                "actual_return_min": float(pd.to_numeric(group["actual_return"]).min()),
                "actual_return_max": float(pd.to_numeric(group["actual_return"]).max()),
            }
        )

    return pd.DataFrame(summaries)


def aggregate_china_bond_total_return_backtest_horizons(
    backtest: pd.DataFrame,
    *,
    horizons: Iterable[int] = (4, 12, 20),
) -> pd.DataFrame:
    """Compound contiguous proxy returns into rolling horizon backtest windows."""
    required_columns = {"variant", "forecast_date", "predicted_return", "actual_return"}
    missing = required_columns - set(backtest.columns)
    if missing:
        raise ValueError(f"China bond horizon backtest missing columns: {sorted(missing)}")

    horizon_values = tuple(horizons)
    if any(horizon <= 0 for horizon in horizon_values):
        raise ValueError("horizons must contain positive quarter counts")

    rows: list[dict[str, object]] = []
    working = backtest.copy()
    working["forecast_date"] = pd.to_datetime(working["forecast_date"], errors="raise")
    for variant, group in working.groupby("variant", sort=False):
        group = group.sort_values("forecast_date").reset_index(drop=True)
        periods = group["forecast_date"].dt.to_period("Q")
        for horizon in horizon_values:
            if len(group) < horizon:
                continue
            for start in range(0, len(group) - horizon + 1):
                selected = group.iloc[start : start + horizon]
                selected_periods = periods.iloc[start : start + horizon].reset_index(drop=True)
                if not _periods_are_contiguous(selected_periods):
                    continue
                predicted_cumulative = float(
                    (1.0 + pd.to_numeric(selected["predicted_return"])).prod() - 1.0
                )
                actual_cumulative = float(
                    (1.0 + pd.to_numeric(selected["actual_return"])).prod() - 1.0
                )
                predicted_annualized = float(
                    (1.0 + predicted_cumulative) ** (4.0 / horizon) - 1.0
                )
                actual_annualized = float(
                    (1.0 + actual_cumulative) ** (4.0 / horizon) - 1.0
                )
                rows.append(
                    {
                        "variant": variant,
                        "horizon_quarters": horizon,
                        "horizon_years": horizon / 4.0,
                        "start_quarter": selected["forecast_date"].iloc[0],
                        "end_quarter": selected["forecast_date"].iloc[-1],
                        "predicted_cumulative_return": predicted_cumulative,
                        "actual_cumulative_return": actual_cumulative,
                        "cumulative_return_error": predicted_cumulative - actual_cumulative,
                        "abs_cumulative_return_error": abs(
                            predicted_cumulative - actual_cumulative
                        ),
                        "predicted_annualized_return": predicted_annualized,
                        "actual_annualized_return": actual_annualized,
                        "annualized_return_error": predicted_annualized - actual_annualized,
                        "horizon_backtest_mode": "rolling_conditional_quarter_sequence",
                    }
                )

    return pd.DataFrame(rows)


def _build_yield_backtest_row(
    *,
    variant: ChinaBondBacktestVariant,
    current_row: pd.Series,
    predicted_yield: float,
    actual_yield: float,
    diagnostics: RegressionDiagnostics,
    source_path: str,
    sheet_name: str,
    forecast_date: pd.Timestamp,
    forecast_mode: str,
    extra_columns: dict[str, object],
) -> dict[str, object]:
    error = predicted_yield - actual_yield
    row: dict[str, object] = {
        "variant": variant.name,
        "model_type": variant.model_type,
        "forecast_date": forecast_date,
        "predicted_yield": predicted_yield,
        "actual_yield": actual_yield,
        "error": error,
        "abs_error": abs(error),
        "squared_error": error * error,
        "forecast_mode": forecast_mode,
        "train_nobs": diagnostics.nobs,
        "r_squared": diagnostics.r_squared,
        "sample_start": diagnostics.sample_start,
        "sample_end": diagnostics.sample_end,
        "fill_method": diagnostics.fill_method,
        "source_path": _normalize_repo_path(source_path),
        "sheet_name": sheet_name,
    }
    row.update(extra_columns)
    return row


def _previous_actual_yield_for_position(
    frame: pd.DataFrame,
    *,
    row_position: int,
    target_column: str,
    date_column: str,
    source_unit: str,
) -> float | None:
    if row_position <= 0:
        return None
    current_period = pd.Timestamp(frame.iloc[row_position][date_column]).to_period("Q")
    previous_period = pd.Timestamp(frame.iloc[row_position - 1][date_column]).to_period("Q")
    if previous_period != current_period - 1:
        return None
    previous_value = pd.to_numeric(
        pd.Series([frame.iloc[row_position - 1][target_column]]),
        errors="coerce",
    ).iloc[0]
    if pd.isna(previous_value):
        return None
    return _convert_unit(previous_value, source_unit=source_unit)


def _validate_backtest_inputs(
    frame: pd.DataFrame,
    *,
    target_column: str,
    factor_columns: dict[str, str],
    source_unit: str,
    date_column: str,
    variants: tuple[ChinaBondBacktestVariant, ...],
) -> None:
    if source_unit not in {"raw", "percent"}:
        raise ValueError("source_unit must be 'raw' or 'percent'")
    if date_column not in frame.columns:
        raise ValueError(f"China bond backtest input missing date column: {date_column}")

    required_columns = [target_column, *factor_columns.values()]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"China bond backtest input missing columns: {missing}")
    if not variants:
        raise ValueError("China bond backtest requires at least one variant")

    for variant in variants:
        if not variant.name:
            raise ValueError("China bond backtest variant name is required")
        if variant.lookback_observations is not None and variant.lookback_observations <= 0:
            raise ValueError("lookback_observations must be positive")
        if variant.min_train_observations <= len(factor_columns):
            raise ValueError("min_train_observations must exceed the number of factors")
        if variant.fill_method not in {None, "ffill"}:
            raise ValueError("fill_method must be None or 'ffill'")
        if variant.model_type not in {LEVEL_REGRESSION_MODEL, PARTIAL_ADJUSTMENT_MODEL}:
            raise ValueError(
                "model_type must be 'level_regression' or 'partial_adjustment'"
            )


def _validate_total_return_inputs(
    yield_backtest: pd.DataFrame,
    history_frame: pd.DataFrame,
    *,
    target_column: str,
    source_unit: str,
    yield_backtest_unit: str,
    date_column: str,
    assumption: ChinaBondTotalReturnAssumption,
) -> None:
    required_yield_columns = {
        "variant",
        "forecast_date",
        "predicted_yield",
        "actual_yield",
    }
    missing_yield = required_yield_columns - set(yield_backtest.columns)
    if missing_yield:
        raise ValueError(f"China bond yield backtest missing columns: {sorted(missing_yield)}")
    missing_history = [column for column in (date_column, target_column) if column not in history_frame]
    if missing_history:
        raise ValueError(f"China bond history missing columns: {missing_history}")
    if source_unit not in {"raw", "percent"}:
        raise ValueError("source_unit must be 'raw' or 'percent'")
    if yield_backtest_unit not in {"decimal", "percent"}:
        raise ValueError("yield_backtest_unit must be 'decimal' or 'percent'")
    if yield_backtest_unit == "decimal":
        yields = yield_backtest[["predicted_yield", "actual_yield"]].apply(
            pd.to_numeric,
            errors="raise",
        )
        if yields.abs().max().max() > 1.0:
            raise ValueError(
                "yield_backtest_unit='decimal' expects decimal predicted_yield and "
                "actual_yield; pass yield_backtest_unit='percent' for percent inputs"
            )
    if assumption.duration <= 0.0:
        raise ValueError("duration must be positive")
    if assumption.carry_quarter_fraction < 0.0:
        raise ValueError("carry_quarter_fraction must be non-negative")


def _row_has_required_values(row: pd.Series, columns: list[str]) -> bool:
    return not row[columns].isna().any()


def _effective_training_observations(
    frame: pd.DataFrame,
    *,
    required_columns: list[str],
    factor_columns: list[str],
    fill_method: str | None,
) -> int:
    sample = frame[required_columns].copy()
    if fill_method == "ffill":
        sample[factor_columns] = sample[factor_columns].ffill()
    sample = sample.apply(pd.to_numeric, errors="coerce").dropna(subset=required_columns)
    return int(len(sample))


def _convert_unit(value: object, *, source_unit: str) -> float:
    numeric_value = float(value)
    if source_unit == "percent":
        return numeric_value / 100.0
    return numeric_value


def _convert_yield_backtest_unit(value: object, *, yield_backtest_unit: str) -> float:
    numeric_value = float(value)
    if yield_backtest_unit == "percent":
        return numeric_value / 100.0
    return numeric_value


def _previous_quarter_yield_lookup(
    history_frame: pd.DataFrame,
    *,
    target_column: str,
    source_unit: str,
    date_column: str,
) -> dict[pd.Period, float]:
    history = history_frame[[date_column, target_column]].copy()
    history[date_column] = pd.to_datetime(history[date_column], errors="raise")
    history[target_column] = pd.to_numeric(history[target_column], errors="coerce")
    history = history.dropna(subset=[date_column, target_column])
    history["quarter_period"] = history[date_column].dt.to_period("Q")
    history["yield_decimal"] = history[target_column].map(
        lambda value: _convert_unit(value, source_unit=source_unit)
    )
    return {
        pd.Period(row["quarter_period"], freq="Q"): float(row["yield_decimal"])
        for _, row in history.drop_duplicates("quarter_period", keep="last").iterrows()
    }


def _periods_are_contiguous(periods: pd.Series) -> bool:
    if periods.empty:
        return False
    values = list(periods)
    return all(current == previous + 1 for previous, current in zip(values, values[1:]))


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    marker = "/taa_CPIC/"
    if marker in normalized:
        normalized = normalized.split(marker, maxsplit=1)[1]
    return PurePosixPath(normalized).as_posix()
