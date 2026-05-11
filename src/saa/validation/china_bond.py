from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Mapping

import pandas as pd

from src.saa.estimation.china_bond import DEFAULT_CHINA_BOND_FACTOR_COLUMNS
from src.saa.estimation.china_bond import estimate_china_bond_yield_spec_from_workbook
from src.saa.estimation.data_sources import assert_saa_estimation_source_allowed
from src.saa.estimation.data_sources import assert_saa_reference_source_allowed


DEFAULT_TAA_SCENARIO_MAP: dict[str, str] = {
    "中性情景": "中性",
    "较低情景": "悲观",
    "较高情景": "乐观",
}

DEFAULT_CHINA_BOND_BRIDGE_VARIANTS: tuple[dict[str, object], ...] = (
    {
        "variant": "saa_full_sample",
        "start_date": None,
        "end_date": None,
        "fill_method": None,
    },
    {
        "variant": "saa_recent_window",
        "start_date": "2015-12-31",
        "end_date": "2025-09-30",
        "fill_method": None,
    },
    {
        "variant": "saa_recent_window_ffill",
        "start_date": "2015-12-31",
        "end_date": "2025-09-30",
        "fill_method": "ffill",
    },
)


@dataclass(frozen=True)
class ChinaBondTAABenchmark:
    """Reference-only TAA yield path for comparing SAA China bond outputs."""

    source_path: str
    target_name: str
    yield_path: pd.DataFrame


@dataclass(frozen=True)
class ChinaBondRealityBounds:
    """Reality-check bounds for China bond SAA outputs."""

    yield_lower: float
    yield_upper: float
    quarterly_return_lower: float
    quarterly_return_upper: float
    annualized_return_lower: float
    annualized_return_upper: float


@dataclass(frozen=True)
class ValidationCheck:
    """One numeric validation check."""

    name: str
    passed: bool
    observed_min: float
    observed_max: float
    lower_bound: float
    upper_bound: float
    message: str


@dataclass(frozen=True)
class ChinaBondValidationReport:
    """Collection of China bond output validation checks."""

    checks: tuple[ValidationCheck, ...]

    @property
    def all_passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> tuple[ValidationCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)


def load_china_bond_taa_yield_benchmark(
    source_path: str,
    *,
    target_name: str,
    scenario_map: Mapping[str, str] | None = None,
    source_unit: str = "percent",
) -> ChinaBondTAABenchmark:
    """Load a reference-only TAA yield path for one China bond target."""
    assert_saa_reference_source_allowed(source_path)
    scenarios = dict(scenario_map or DEFAULT_TAA_SCENARIO_MAP)
    rows: list[dict[str, object]] = []

    for sheet_name, scenario in scenarios.items():
        frame = pd.read_excel(source_path, sheet_name=sheet_name)
        if "资产名称" not in frame.columns:
            raise ValueError(f"TAA benchmark sheet missing 资产名称 column: {sheet_name}")
        matched = frame.loc[frame["资产名称"] == target_name]
        if matched.empty:
            raise ValueError(f"TAA benchmark target not found: {target_name} [{sheet_name}]")
        row = matched.iloc[0]
        for column in frame.columns:
            if isinstance(column, str) and "Q" in column and column[:4].isdigit():
                value = float(row[column])
                if source_unit == "percent":
                    value = value / 100.0
                elif source_unit != "raw":
                    raise ValueError("source_unit must be 'raw' or 'percent'")
                rows.append(
                    {
                        "scenario": scenario,
                        "quarter": _quarter_label_to_timestamp(column),
                        "taa_yield": value,
                    }
                )

    return ChinaBondTAABenchmark(
        source_path=_normalize_repo_path(source_path),
        target_name=target_name,
        yield_path=pd.DataFrame(rows).sort_values(["scenario", "quarter"]).reset_index(drop=True),
    )


def build_china_bond_reality_bounds_from_history(
    source_path: str,
    *,
    sheet_name: str,
    target_column: str,
    source_unit: str = "percent",
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    yield_margin: float = 0.0025,
    quarterly_return_lower: float = -0.10,
    quarterly_return_upper: float = 0.10,
    annualized_return_lower: float = -0.05,
    annualized_return_upper: float = 0.12,
) -> ChinaBondRealityBounds:
    """Build yield reality bounds from registered China bond history."""
    assert_saa_estimation_source_allowed(source_path, sheet_name=sheet_name)
    frame = pd.read_excel(source_path, sheet_name=sheet_name)
    if target_column not in frame.columns:
        raise ValueError(f"China bond history missing target column: {target_column}")

    values = pd.to_numeric(frame[target_column], errors="coerce").dropna()
    if source_unit == "percent":
        values = values / 100.0
    elif source_unit != "raw":
        raise ValueError("source_unit must be 'raw' or 'percent'")

    lower = max(0.0, float(values.quantile(lower_quantile)) - yield_margin)
    upper = float(values.quantile(upper_quantile)) + yield_margin
    return ChinaBondRealityBounds(
        yield_lower=lower,
        yield_upper=upper,
        quarterly_return_lower=quarterly_return_lower,
        quarterly_return_upper=quarterly_return_upper,
        annualized_return_lower=annualized_return_lower,
        annualized_return_upper=annualized_return_upper,
    )


def compare_china_bond_yield_to_taa(
    saa_yields: pd.DataFrame,
    benchmark: ChinaBondTAABenchmark | pd.DataFrame,
    *,
    tolerance: float = 0.005,
    require_full_match: bool = True,
) -> pd.DataFrame:
    """Compare SAA predicted yields with a reference-only TAA yield path."""
    taa_path = benchmark.yield_path if isinstance(benchmark, ChinaBondTAABenchmark) else benchmark
    required_saa = {"scenario", "quarter", "predicted_yield"}
    required_taa = {"scenario", "quarter", "taa_yield"}
    missing_saa = required_saa - set(saa_yields.columns)
    missing_taa = required_taa - set(taa_path.columns)
    if missing_saa:
        raise ValueError(f"SAA yield frame missing columns: {sorted(missing_saa)}")
    if missing_taa:
        raise ValueError(f"TAA benchmark frame missing columns: {sorted(missing_taa)}")

    left = saa_yields[["scenario", "quarter", "predicted_yield"]].copy()
    left["quarter"] = pd.to_datetime(left["quarter"], errors="raise")
    right = taa_path[["scenario", "quarter", "taa_yield"]].copy()
    right["quarter"] = pd.to_datetime(right["quarter"], errors="raise")
    if require_full_match:
        key_cols = ["scenario", "quarter"]
        left_keys = set(map(tuple, left[key_cols].drop_duplicates().to_numpy()))
        right_keys = set(map(tuple, right[key_cols].drop_duplicates().to_numpy()))
        if left_keys != right_keys:
            missing_in_taa = sorted(left_keys - right_keys)
            missing_in_saa = sorted(right_keys - left_keys)
            raise ValueError(
                "SAA/TAA yield comparison has unmatched scenario-quarter rows. "
                f"Missing in TAA: {missing_in_taa}; missing in SAA: {missing_in_saa}"
            )
    comparison = left.merge(right, on=["scenario", "quarter"], how="inner")
    comparison["difference"] = comparison["predicted_yield"] - comparison["taa_yield"]
    comparison["abs_difference"] = comparison["difference"].abs()
    comparison["within_tolerance"] = comparison["abs_difference"] <= tolerance
    return comparison.sort_values(["scenario", "quarter"]).reset_index(drop=True)


def build_china_bond_yield_bridge(
    macro_path: pd.DataFrame,
    benchmark: ChinaBondTAABenchmark | pd.DataFrame,
    *,
    estimation_source_path: str,
    sheet_name: str,
    target_column: str,
    factor_columns: dict[str, str] | None = None,
    variants: tuple[dict[str, object], ...] = DEFAULT_CHINA_BOND_BRIDGE_VARIANTS,
    source_unit: str = "percent",
    date_column: str = "Date",
    tolerance: float = 0.005,
) -> pd.DataFrame:
    """Build a bridge table explaining SAA-vs-TAA yield benchmark gaps."""
    model_factors = factor_columns or DEFAULT_CHINA_BOND_FACTOR_COLUMNS
    required = {"scenario", "quarter", *model_factors.keys()}
    missing = required - set(macro_path.columns)
    if missing:
        raise ValueError(f"China bond bridge macro_path missing columns: {sorted(missing)}")
    _validate_decimal_macro_path(macro_path, factor_names=tuple(model_factors))

    frames: list[pd.DataFrame] = []
    for variant in variants:
        estimation = estimate_china_bond_yield_spec_from_workbook(
            estimation_source_path,
            sheet_name=sheet_name,
            target_column=target_column,
            factor_columns=model_factors,
            source_unit=source_unit,
            date_column=date_column,
            start_date=variant.get("start_date"),
            end_date=variant.get("end_date"),
            fill_method=variant.get("fill_method"),
        )
        predicted = macro_path[["scenario", "quarter", *model_factors.keys()]].copy()
        predicted["predicted_yield"] = estimation.yield_spec.predict_yield(predicted)
        comparison = compare_china_bond_yield_to_taa(
            predicted,
            benchmark,
            tolerance=tolerance,
        )
        comparison.insert(0, "variant", str(variant["variant"]))
        comparison["nobs"] = estimation.diagnostics.nobs
        comparison["r_squared"] = estimation.diagnostics.r_squared
        comparison["intercept"] = estimation.yield_spec.intercept
        comparison["sample_start"] = estimation.diagnostics.sample_start
        comparison["sample_end"] = estimation.diagnostics.sample_end
        comparison["fill_method"] = estimation.diagnostics.fill_method
        for factor, coefficient in estimation.yield_spec.coefficients.items():
            comparison[f"coefficient_{factor}"] = coefficient
        frames.append(comparison)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def validate_china_bond_saa_outputs(
    quarterly_details: pd.DataFrame,
    horizon_returns: pd.DataFrame,
    *,
    bounds: ChinaBondRealityBounds,
) -> ChinaBondValidationReport:
    """Check China bond SAA outputs against explicit reality bounds."""
    checks = (
        _range_check(
            "predicted_yield_range",
            quarterly_details["predicted_yield"],
            bounds.yield_lower,
            bounds.yield_upper,
        ),
        _range_check(
            "quarterly_return_range",
            quarterly_details["expected_return"],
            bounds.quarterly_return_lower,
            bounds.quarterly_return_upper,
        ),
        _range_check(
            "annualized_return_range",
            horizon_returns["annualized_return"],
            bounds.annualized_return_lower,
            bounds.annualized_return_upper,
        ),
    )
    return ChinaBondValidationReport(checks=checks)


def _validate_decimal_macro_path(
    macro_path: pd.DataFrame,
    *,
    factor_names: tuple[str, ...],
) -> None:
    for column in factor_names:
        values = pd.to_numeric(macro_path[column], errors="raise")
        if values.abs().max() > 1.0:
            raise ValueError(
                f"China bond bridge macro factor '{column}' must be in decimal units, "
                "not percent units"
            )


def _range_check(
    name: str,
    values: pd.Series,
    lower_bound: float,
    upper_bound: float,
) -> ValidationCheck:
    numeric = pd.to_numeric(values, errors="raise").dropna()
    observed_min = float(numeric.min())
    observed_max = float(numeric.max())
    passed = observed_min >= lower_bound and observed_max <= upper_bound
    return ValidationCheck(
        name=name,
        passed=passed,
        observed_min=observed_min,
        observed_max=observed_max,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        message=(
            f"{name}: observed [{observed_min:.6f}, {observed_max:.6f}], "
            f"allowed [{lower_bound:.6f}, {upper_bound:.6f}]"
        ),
    )


def _quarter_label_to_timestamp(label: str) -> pd.Timestamp:
    return pd.Period(label, freq="Q").to_timestamp(how="end").normalize()


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    marker = "/taa_CPIC/"
    if marker in normalized:
        normalized = normalized.split(marker, maxsplit=1)[1]
    return PurePosixPath(normalized).as_posix()
