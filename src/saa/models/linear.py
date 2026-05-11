from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.saa.models.base import PredictionContext
from src.saa.schema import validate_quarterly_return_frame


@dataclass(frozen=True)
class LinearFactorModel:
    """Explainable quarterly return model: intercept plus linear factor exposures."""

    asset: str
    intercept: float
    coefficients: dict[str, float]

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        macro_path = context.macro_path.copy()
        missing = [factor for factor in self.coefficients if factor not in macro_path.columns]
        if missing:
            raise ValueError(f"macro_path missing factor columns for {self.asset}: {missing}")
        for col in (context.scenario_col, context.quarter_col):
            if col not in macro_path.columns:
                raise ValueError(f"macro_path missing required column: {col}")

        expected_return = pd.Series(self.intercept, index=macro_path.index, dtype="float64")
        for factor, coefficient in self.coefficients.items():
            expected_return = expected_return + coefficient * pd.to_numeric(
                macro_path[factor], errors="raise"
            )

        result = pd.DataFrame(
            {
                "asset": self.asset,
                "scenario": macro_path[context.scenario_col],
                "quarter": macro_path[context.quarter_col],
                "expected_return": expected_return,
            }
        )
        return validate_quarterly_return_frame(result)

