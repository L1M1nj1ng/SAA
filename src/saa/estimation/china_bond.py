from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from src.saa.assumptions.paths import MeanReversionSpec
from src.saa.estimation.data_sources import assert_saa_estimation_source_allowed
from src.saa.models.base import PredictionContext
from src.saa.models.china_bond import (
    ChinaBondSAAModel,
    PartialAdjustmentYieldSpec,
    YieldRegressionSpec,
)
from src.saa.pipeline import stabilize_prediction_context
from src.saa.returns import aggregate_horizon_returns
from src.saa.schema import validate_quarterly_return_frame


DEFAULT_CHINA_BOND_FACTOR_COLUMNS: dict[str, str] = {
    "policy_rate": "政策利率",
    "inflation_expectation": "通胀预期",
    "real_gdp": "实际GDP增速",
}

LEVEL_REGRESSION_MODEL = "level_regression"
PARTIAL_ADJUSTMENT_MODEL = "partial_adjustment"


@dataclass(frozen=True)
class RegressionDiagnostics:
    """Minimal diagnostics for an interpretable SAA linear estimation."""

    nobs: int
    r_squared: float
    target_column: str
    factor_columns: tuple[str, ...]
    sample_start: pd.Timestamp | None = None
    sample_end: pd.Timestamp | None = None
    fill_method: str | None = None


@dataclass(frozen=True)
class ChinaBondYieldEstimationResult:
    """Estimated China bond yield model with data lineage."""

    yield_spec: YieldRegressionSpec | PartialAdjustmentYieldSpec
    diagnostics: RegressionDiagnostics
    source_path: str
    sheet_name: str


@dataclass(frozen=True)
class EstimatedChinaBondSAAResult:
    """End-to-end China bond SAA result using independently estimated parameters."""

    estimation: ChinaBondYieldEstimationResult
    quarterly_details: pd.DataFrame
    quarterly_returns: pd.DataFrame
    horizon_returns: pd.DataFrame


def estimate_china_bond_yield_spec_from_workbook(
    source_path: str,
    *,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_unit: str = "percent",
    date_column: str | None = "Date",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    fill_method: str | None = None,
) -> ChinaBondYieldEstimationResult:
    """Estimate China bond yield regression from a registered workbook source."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    frame = pd.read_excel(source_path, sheet_name=sheet_name)
    return estimate_china_bond_yield_spec(
        frame,
        target_column=target_column,
        factor_columns=factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path=source_path,
        sheet_name=sheet_name,
        source_unit=source_unit,
        date_column=date_column,
        start_date=start_date,
        end_date=end_date,
        fill_method=fill_method,
    )


def estimate_china_bond_yield_spec(
    frame: pd.DataFrame,
    *,
    target_column: str,
    factor_columns: dict[str, str],
    source_path: str,
    sheet_name: str,
    source_unit: str = "raw",
    date_column: str | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    fill_method: str | None = None,
) -> ChinaBondYieldEstimationResult:
    """Estimate a YieldRegressionSpec from an in-memory input/history frame."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    required_columns = [target_column, *factor_columns.values()]
    if date_column is not None and date_column not in frame.columns:
        raise ValueError(f"China bond estimation input missing date column: {date_column}")
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"China bond estimation input missing columns: {missing}")

    working = frame.copy()
    if date_column is not None:
        working[date_column] = pd.to_datetime(working[date_column], errors="raise")
        working = working.sort_values(date_column)
        if start_date is not None:
            working = working[working[date_column] >= pd.Timestamp(start_date)]
        if end_date is not None:
            working = working[working[date_column] <= pd.Timestamp(end_date)]

    if fill_method is not None and fill_method != "ffill":
        raise ValueError("fill_method must be None or 'ffill'")

    factor_input_columns = list(factor_columns.values())
    sample_columns = [*( [date_column] if date_column is not None else [] ), *required_columns]
    sample = working[sample_columns].copy()
    sample[required_columns] = sample[required_columns].apply(pd.to_numeric, errors="coerce")
    if fill_method == "ffill":
        sample[factor_input_columns] = sample[factor_input_columns].ffill()
    sample = sample.dropna(subset=required_columns)
    if source_unit == "percent":
        sample[required_columns] = sample[required_columns] / 100.0
    elif source_unit != "raw":
        raise ValueError("source_unit must be 'raw' or 'percent'")

    if len(sample) <= len(factor_columns):
        raise ValueError("China bond estimation requires more observations than factors")

    y = sample[target_column].to_numpy(dtype="float64")
    x_columns = [factor_columns[name] for name in factor_columns]
    x = sample[x_columns].to_numpy(dtype="float64")
    design = np.column_stack([np.ones(len(sample)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)

    fitted = design @ beta
    residual = y - fitted
    total = y - y.mean()
    ss_resid = float(residual @ residual)
    ss_total = float(total @ total)
    r_squared = 1.0 if ss_total == 0.0 and ss_resid == 0.0 else 1.0 - ss_resid / ss_total

    coefficients = {
        model_name: float(beta[idx + 1])
        for idx, model_name in enumerate(factor_columns)
    }
    return ChinaBondYieldEstimationResult(
        yield_spec=YieldRegressionSpec(intercept=float(beta[0]), coefficients=coefficients),
        diagnostics=RegressionDiagnostics(
            nobs=len(sample),
            r_squared=float(r_squared),
            target_column=target_column,
            factor_columns=tuple(factor_columns),
            sample_start=(
                pd.Timestamp(sample[date_column].min()) if date_column is not None else None
            ),
            sample_end=(
                pd.Timestamp(sample[date_column].max()) if date_column is not None else None
            ),
            fill_method=fill_method,
        ),
        source_path=_normalize_repo_path(source_path),
        sheet_name=sheet_name,
    )


def estimate_china_bond_partial_adjustment_yield_spec_from_workbook(
    source_path: str,
    *,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_unit: str = "percent",
    date_column: str = "Date",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    fill_method: str | None = None,
) -> ChinaBondYieldEstimationResult:
    """Estimate a partial-adjustment China bond yield model from a registered workbook."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    frame = pd.read_excel(source_path, sheet_name=sheet_name)
    return estimate_china_bond_partial_adjustment_yield_spec(
        frame,
        target_column=target_column,
        factor_columns=factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS,
        source_path=source_path,
        sheet_name=sheet_name,
        source_unit=source_unit,
        date_column=date_column,
        start_date=start_date,
        end_date=end_date,
        fill_method=fill_method,
    )


def estimate_china_bond_partial_adjustment_yield_spec(
    frame: pd.DataFrame,
    *,
    target_column: str,
    factor_columns: dict[str, str],
    source_path: str,
    sheet_name: str,
    source_unit: str = "raw",
    date_column: str = "Date",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    fill_method: str | None = None,
) -> ChinaBondYieldEstimationResult:
    """Estimate a bounded partial-adjustment yield model from input/history data."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    sample = _prepare_partial_adjustment_sample(
        frame,
        target_column=target_column,
        factor_columns=factor_columns,
        source_unit=source_unit,
        date_column=date_column,
        start_date=start_date,
        end_date=end_date,
        fill_method=fill_method,
    )
    if len(sample) <= len(factor_columns) + 1:
        raise ValueError("China bond partial adjustment estimation requires more observations")

    y = sample[target_column].to_numpy(dtype="float64")
    x_columns = ["previous_yield", *[factor_columns[name] for name in factor_columns]]
    x = sample[x_columns].to_numpy(dtype="float64")
    design = np.column_stack([np.ones(len(sample)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    persistence_unconstrained = float(beta[1])
    persistence = float(np.clip(persistence_unconstrained, 0.0, 1.0))
    if persistence == persistence_unconstrained:
        constrained_beta = beta.copy()
    else:
        adjusted_y = y - persistence * sample["previous_yield"].to_numpy(dtype="float64")
        factor_design = np.column_stack([np.ones(len(sample)), x[:, 1:]])
        factor_beta, *_ = np.linalg.lstsq(factor_design, adjusted_y, rcond=None)
        constrained_beta = np.concatenate(
            [factor_beta[:1], np.array([persistence]), factor_beta[1:]]
        )

    fitted = design @ constrained_beta
    residual = y - fitted
    total = y - y.mean()
    ss_resid = float(residual @ residual)
    ss_total = float(total @ total)
    r_squared = 1.0 if ss_total == 0.0 and ss_resid == 0.0 else 1.0 - ss_resid / ss_total

    coefficients = {
        model_name: float(constrained_beta[idx + 2])
        for idx, model_name in enumerate(factor_columns)
    }
    return ChinaBondYieldEstimationResult(
        yield_spec=PartialAdjustmentYieldSpec(
            intercept=float(constrained_beta[0]),
            persistence=persistence,
            coefficients=coefficients,
        ),
        diagnostics=RegressionDiagnostics(
            nobs=len(sample),
            r_squared=float(r_squared),
            target_column=target_column,
            factor_columns=tuple(factor_columns),
            sample_start=pd.Timestamp(sample[date_column].min()),
            sample_end=pd.Timestamp(sample[date_column].max()),
            fill_method=fill_method,
        ),
        source_path=_normalize_repo_path(source_path),
        sheet_name=sheet_name,
    )


def run_estimated_china_bond_saa(
    context: PredictionContext,
    *,
    estimation_source_path: str,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    source_unit: str = "percent",
    date_column: str | None = "Date",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    fill_method: str | None = None,
    model_type: str = LEVEL_REGRESSION_MODEL,
    macro_specs: Mapping[str, MeanReversionSpec] | None = None,
    asset_specs: Mapping[str, Mapping[str, MeanReversionSpec]] | None = None,
    short_term_quarters: int = 4,
    horizons: Iterable[int] = (4, 12, 20),
) -> EstimatedChinaBondSAAResult:
    """Estimate China bond parameters, then run the stabilized SAA return chain."""
    model_factor_columns = factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS
    if model_type == LEVEL_REGRESSION_MODEL:
        estimation = estimate_china_bond_yield_spec_from_workbook(
            estimation_source_path,
            sheet_name=sheet_name,
            target_column=target_column,
            factor_columns=model_factor_columns,
            source_unit=source_unit,
            date_column=date_column,
            start_date=start_date,
            end_date=end_date,
            fill_method=fill_method,
        )
    elif model_type == PARTIAL_ADJUSTMENT_MODEL:
        estimation = estimate_china_bond_partial_adjustment_yield_spec_from_workbook(
            estimation_source_path,
            sheet_name=sheet_name,
            target_column=target_column,
            factor_columns=model_factor_columns,
            source_unit=source_unit,
            date_column=date_column or "Date",
            start_date=start_date,
            end_date=end_date,
            fill_method=fill_method,
        )
    else:
        raise ValueError("model_type must be 'level_regression' or 'partial_adjustment'")
    _validate_decimal_context_values(context, factor_names=tuple(model_factor_columns))
    model = ChinaBondSAAModel(yield_spec=estimation.yield_spec)
    stabilized_context = stabilize_prediction_context(
        context,
        macro_specs=macro_specs,
        asset_specs=asset_specs,
        short_term_quarters=short_term_quarters,
    )
    quarterly_details = model.predict(stabilized_context)
    quarterly_returns = validate_quarterly_return_frame(quarterly_details)
    horizon_returns = aggregate_horizon_returns(quarterly_returns, horizons=horizons)
    return EstimatedChinaBondSAAResult(
        estimation=estimation,
        quarterly_details=quarterly_details,
        quarterly_returns=quarterly_returns,
        horizon_returns=horizon_returns,
    )


def _validate_decimal_context_values(
    context: PredictionContext,
    *,
    factor_names: tuple[str, ...],
) -> None:
    """Guard the SAA runtime against percent-formatted scenario inputs."""
    check_columns = [column for column in factor_names if column in context.macro_path.columns]
    if "中债" in context.asset_inputs and "previous_yield" in context.asset_inputs["中债"].columns:
        previous_yield = pd.to_numeric(
            context.asset_inputs["中债"]["previous_yield"], errors="raise"
        )
        if previous_yield.abs().max() > 1.0:
            raise ValueError("中债 previous_yield must be in decimal units, not percent units")

    for column in check_columns:
        values = pd.to_numeric(context.macro_path[column], errors="raise")
        if values.abs().max() > 1.0:
            raise ValueError(
                f"China bond macro factor '{column}' must be in decimal units, "
                "not percent units"
            )


def _prepare_partial_adjustment_sample(
    frame: pd.DataFrame,
    *,
    target_column: str,
    factor_columns: dict[str, str],
    source_unit: str,
    date_column: str,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    fill_method: str | None,
) -> pd.DataFrame:
    required_columns = [target_column, *factor_columns.values()]
    if date_column not in frame.columns:
        raise ValueError(f"China bond estimation input missing date column: {date_column}")
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"China bond estimation input missing columns: {missing}")
    if fill_method is not None and fill_method != "ffill":
        raise ValueError("fill_method must be None or 'ffill'")

    sample = frame[[date_column, *required_columns]].copy()
    sample[date_column] = pd.to_datetime(sample[date_column], errors="raise")
    sample = sample.sort_values(date_column)
    if start_date is not None:
        sample = sample[sample[date_column] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sample = sample[sample[date_column] <= pd.Timestamp(end_date)]

    sample[required_columns] = sample[required_columns].apply(pd.to_numeric, errors="coerce")
    if fill_method == "ffill":
        sample[list(factor_columns.values())] = sample[list(factor_columns.values())].ffill()
    if source_unit == "percent":
        sample[required_columns] = sample[required_columns] / 100.0
    elif source_unit != "raw":
        raise ValueError("source_unit must be 'raw' or 'percent'")

    current_period = sample[date_column].dt.to_period("Q")
    previous_period = current_period.shift(1)
    sample["previous_yield"] = sample[target_column].shift(1)
    sample.loc[previous_period != current_period - 1, "previous_yield"] = np.nan
    return sample.dropna(subset=["previous_yield", *required_columns]).copy()


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    marker = "/taa_CPIC/"
    if marker in normalized:
        normalized = normalized.split(marker, maxsplit=1)[1]
    return PurePosixPath(normalized).as_posix()
