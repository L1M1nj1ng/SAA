from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.saa.models.base import PredictionContext


@dataclass(frozen=True)
class YieldRegressionSpec:
    """Explainable yield-level regression used by the China bond SAA model."""

    intercept: float
    coefficients: dict[str, float] = field(default_factory=dict)

    def predict_yield(self, df: pd.DataFrame) -> pd.Series:
        missing = [factor for factor in self.coefficients if factor not in df.columns]
        if missing:
            raise ValueError(f"macro_path missing yield regression factors: {missing}")

        predicted = pd.Series(self.intercept, index=df.index, dtype="float64")
        for factor, coefficient in self.coefficients.items():
            predicted = predicted + coefficient * pd.to_numeric(df[factor], errors="raise")
        return predicted


@dataclass(frozen=True)
class PartialAdjustmentYieldSpec:
    """Macro fair-value yield model with bounded persistence."""

    intercept: float
    persistence: float
    coefficients: dict[str, float] = field(default_factory=dict)

    @property
    def adjustment_speed(self) -> float:
        return 1.0 - self.persistence

    def predict_yield(self, df: pd.DataFrame, *, previous_yield: float) -> pd.Series:
        missing = [factor for factor in self.coefficients if factor not in df.columns]
        if missing:
            raise ValueError(f"macro_path missing partial-adjustment factors: {missing}")

        predicted = pd.Series(self.intercept, index=df.index, dtype="float64")
        predicted = predicted + self.persistence * previous_yield
        for factor, coefficient in self.coefficients.items():
            predicted = predicted + coefficient * pd.to_numeric(df[factor], errors="raise")
        return predicted

    def equilibrium_yield(self, df: pd.DataFrame) -> pd.Series:
        if self.adjustment_speed <= 1e-12:
            return pd.Series(float("nan"), index=df.index, dtype="float64")

        equilibrium = pd.Series(self.intercept, index=df.index, dtype="float64")
        for factor, coefficient in self.coefficients.items():
            equilibrium = equilibrium + coefficient * pd.to_numeric(df[factor], errors="raise")
        return equilibrium / self.adjustment_speed


@dataclass(frozen=True)
class ChinaBondSAAModel:
    """China bond SAA model: macro yield path to quarterly total return."""

    asset: str = "中债"
    yield_spec: YieldRegressionSpec | PartialAdjustmentYieldSpec = field(
        default_factory=lambda: YieldRegressionSpec(
            intercept=0.0,
            coefficients={
                "policy_rate": 0.0,
                "inflation_expectation": 0.0,
                "real_gdp": 0.0,
            },
        )
    )

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        if self.asset not in context.asset_inputs:
            raise ValueError("中债 SAA input is required in context.asset_inputs")

        macro = context.macro_path.copy()
        asset_input = context.asset_inputs[self.asset].copy()
        for col in (context.scenario_col, context.quarter_col):
            if col not in macro.columns:
                raise ValueError(f"macro_path missing required column: {col}")
            if col not in asset_input.columns:
                raise ValueError(f"中债 SAA input missing required column: {col}")

        df = macro.merge(
            asset_input,
            on=[context.scenario_col, context.quarter_col],
            how="left",
            validate="one_to_one",
        ).rename(
            columns={context.scenario_col: "scenario", context.quarter_col: "quarter"}
        )

        required = ("previous_yield", "duration", "carry_return", "rolldown_return")
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"中债 SAA input missing required columns: {missing}")
        _validate_contiguous_quarters(df)

        if isinstance(self.yield_spec, PartialAdjustmentYieldSpec):
            ordered = df.sort_values(["scenario", "quarter"]).copy()
            ordered["predicted_yield"] = float("nan")
            ordered["equilibrium_yield"] = float("nan")
            for _, group in ordered.groupby("scenario", sort=False):
                previous_yield = None
                for idx, row in group.iterrows():
                    if previous_yield is None:
                        previous_yield = float(row["previous_yield"])
                    row_frame = pd.DataFrame([row])
                    predicted = float(
                        self.yield_spec.predict_yield(
                            row_frame,
                            previous_yield=previous_yield,
                        ).iloc[0]
                    )
                    equilibrium = float(self.yield_spec.equilibrium_yield(row_frame).iloc[0])
                    ordered.loc[idx, "predicted_yield"] = predicted
                    ordered.loc[idx, "equilibrium_yield"] = equilibrium
                    previous_yield = predicted
            predicted_yield = ordered["predicted_yield"].reindex(df.index)
            equilibrium_yield = ordered["equilibrium_yield"].reindex(df.index)
        else:
            predicted_yield = self.yield_spec.predict_yield(df)
            equilibrium_yield = None

        ordered = df.assign(predicted_yield=predicted_yield).sort_values(
            ["scenario", "quarter"]
        )
        previous_predicted_yield = ordered.groupby("scenario")["predicted_yield"].shift(1)
        starting_yield = pd.to_numeric(ordered["previous_yield"], errors="raise")
        ordered["yield_change"] = ordered["predicted_yield"] - previous_predicted_yield.fillna(
            starting_yield
        )
        yield_change = ordered["yield_change"].reindex(df.index)

        expected_return = (
            pd.to_numeric(df["carry_return"], errors="raise")
            + pd.to_numeric(df["rolldown_return"], errors="raise")
            - pd.to_numeric(df["duration"], errors="raise") * yield_change
        )

        if "spread_carry_return" in df.columns:
            expected_return = expected_return + pd.to_numeric(
                df["spread_carry_return"], errors="raise"
            ).fillna(0.0)

        if {"spread_duration", "previous_credit_spread", "predicted_credit_spread"}.issubset(
            df.columns
        ):
            spread_change = (
                pd.to_numeric(df["predicted_credit_spread"], errors="raise")
                - pd.to_numeric(df["previous_credit_spread"], errors="raise")
            )
            expected_return = expected_return - pd.to_numeric(
                df["spread_duration"], errors="raise"
            ).fillna(0.0) * spread_change

        result = pd.DataFrame(
            {
                "asset": self.asset,
                "scenario": df["scenario"],
                "quarter": pd.to_datetime(df["quarter"], errors="raise"),
                "expected_return": expected_return,
                "predicted_yield": predicted_yield,
                "yield_change": yield_change,
            }
        )
        if equilibrium_yield is not None:
            result["equilibrium_yield"] = equilibrium_yield
            result["persistence"] = self.yield_spec.persistence
            result["adjustment_speed"] = self.yield_spec.adjustment_speed
        return result.sort_values(["asset", "scenario", "quarter"]).reset_index(drop=True)


def _validate_contiguous_quarters(df: pd.DataFrame) -> None:
    path = df[["scenario", "quarter"]].copy()
    path["quarter"] = pd.to_datetime(path["quarter"], errors="raise")
    for scenario, group in path.sort_values(["scenario", "quarter"]).groupby(
        "scenario",
        sort=False,
    ):
        periods = group["quarter"].dt.to_period("Q")
        expected = pd.period_range(periods.iloc[0], periods=len(periods), freq="Q")
        if list(periods) != list(expected):
            raise ValueError(
                f"中债 SAA path for scenario {scenario} must be contiguous quarterly"
            )
