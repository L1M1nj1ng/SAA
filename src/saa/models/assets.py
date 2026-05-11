from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from src.saa.models.base import PredictionContext
from src.saa.schema import validate_quarterly_return_frame


def _asset_frame(context: PredictionContext, asset: str) -> pd.DataFrame:
    base = context.macro_path[[context.scenario_col, context.quarter_col]].copy()
    if asset not in context.asset_inputs:
        return base.rename(
            columns={context.scenario_col: "scenario", context.quarter_col: "quarter"}
        )

    asset_input = context.asset_inputs[asset].copy()
    for col in (context.scenario_col, context.quarter_col):
        if col not in asset_input.columns:
            raise ValueError(f"{asset} input missing required column: {col}")

    merged = base.merge(
        asset_input,
        on=[context.scenario_col, context.quarter_col],
        how="left",
        validate="one_to_one",
    )
    return merged.rename(
        columns={context.scenario_col: "scenario", context.quarter_col: "quarter"}
    )


def _require_columns(df: pd.DataFrame, asset: str, columns: Iterable[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{asset} SAA input missing required columns: {missing}")


def _optional_numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="raise").fillna(default)


def _output(asset: str, df: pd.DataFrame, expected_return: pd.Series) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "asset": asset,
            "scenario": df["scenario"],
            "quarter": df["quarter"],
            "expected_return": expected_return,
        }
    )
    return validate_quarterly_return_frame(result)


@dataclass(frozen=True)
class ComponentReturnModel:
    """Transparent return decomposition: sum named quarterly return components."""

    asset: str
    required_components: tuple[str, ...]
    optional_components: tuple[str, ...] = ()

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        df = _asset_frame(context, self.asset)
        _require_columns(df, self.asset, self.required_components)
        expected_return = pd.Series(0.0, index=df.index, dtype="float64")
        for component in self.required_components:
            expected_return = expected_return + pd.to_numeric(df[component], errors="raise")
        for component in self.optional_components:
            expected_return = expected_return + _optional_numeric(df, component)
        return _output(self.asset, df, expected_return)


class AShareSAAModel(ComponentReturnModel):
    def __init__(self) -> None:
        super().__init__(
            asset="A股",
            required_components=(
                "risk_free_return",
                "dividend_return",
                "earnings_growth_return",
                "valuation_return",
            ),
        )


class HKEquitySAAModel(ComponentReturnModel):
    def __init__(self) -> None:
        super().__init__(
            asset="港股",
            required_components=(
                "risk_free_return",
                "dividend_return",
                "earnings_growth_return",
                "valuation_return",
                "fx_return",
            ),
        )


class GoldSAAModel(ComponentReturnModel):
    def __init__(self) -> None:
        super().__init__(
            asset="黄金",
            required_components=("london_gold_return", "fx_return"),
            optional_components=("qualitative_adjustment",),
        )


class RealEstateSAAModel(ComponentReturnModel):
    def __init__(self) -> None:
        super().__init__(
            asset="地产",
            required_components=("income_return", "capital_appreciation_return"),
            optional_components=("fee_drag",),
        )

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        df = _asset_frame(context, self.asset)
        _require_columns(df, self.asset, self.required_components)
        expected_return = (
            pd.to_numeric(df["income_return"], errors="raise")
            + pd.to_numeric(df["capital_appreciation_return"], errors="raise")
            - _optional_numeric(df, "fee_drag")
        )
        return _output(self.asset, df, expected_return)


@dataclass(frozen=True)
class FixedIncomeSAAModel:
    """Quarterly bond total return from carry, roll-down, duration, and spread."""

    asset: str = "中债"

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        df = _asset_frame(context, self.asset)
        _require_columns(
            df,
            self.asset,
            ("carry_return", "rolldown_return", "duration", "yield_change"),
        )
        expected_return = (
            pd.to_numeric(df["carry_return"], errors="raise")
            + pd.to_numeric(df["rolldown_return"], errors="raise")
            - pd.to_numeric(df["duration"], errors="raise")
            * pd.to_numeric(df["yield_change"], errors="raise")
            + _optional_numeric(df, "spread_carry_return")
            - _optional_numeric(df, "spread_duration")
            * _optional_numeric(df, "credit_spread_change")
        )
        return _output(self.asset, df, expected_return)


@dataclass(frozen=True)
class PrivateEquitySAAModel:
    """Blend annual macro and micro IRR, then convert to a quarterly return."""

    asset: str = "股权"
    macro_weight: float = 0.5

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        df = _asset_frame(context, self.asset)
        _require_columns(df, self.asset, ("macro_irr_annual", "micro_irr_annual"))
        micro_weight = 1.0 - self.macro_weight
        annual_irr = (
            self.macro_weight * pd.to_numeric(df["macro_irr_annual"], errors="raise")
            + micro_weight * pd.to_numeric(df["micro_irr_annual"], errors="raise")
            + _optional_numeric(df, "liquidity_adjustment_annual")
        )
        expected_return = (1.0 + annual_irr) ** 0.25 - 1.0
        return _output(self.asset, df, expected_return)


@dataclass(frozen=True)
class REITsSAAModel:
    """Quarterly REITs return as income plus linear macro/market factor contribution."""

    asset: str = "REITs"
    coefficients: dict[str, float] = field(
        default_factory=lambda: {
            "gdp": 0.0,
            "ppi": 0.0,
            "bond_yield_change": 0.0,
            "equity_return": 0.0,
            "turnover_change": 0.0,
            "lagged_reits_return": 0.0,
        }
    )

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        df = _asset_frame(context, self.asset)
        _require_columns(df, self.asset, ("income_return", *self.coefficients.keys()))
        expected_return = pd.to_numeric(df["income_return"], errors="raise")
        for factor, coefficient in self.coefficients.items():
            expected_return = expected_return + coefficient * pd.to_numeric(
                df[factor], errors="raise"
            )
        return _output(self.asset, df, expected_return)

