from __future__ import annotations

import pandas as pd

from src.saa.models.base import PredictionContext
from src.saa.models.linear import LinearFactorModel


def test_linear_factor_model_outputs_quarterly_return_frame() -> None:
    macro_path = pd.DataFrame(
        {
            "scenario": ["中性", "中性"],
            "quarter": [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")],
            "gdp": [0.05, 0.04],
            "inflation": [0.02, 0.03],
        }
    )
    model = LinearFactorModel(
        asset="A股",
        intercept=0.01,
        coefficients={"gdp": 0.5, "inflation": -0.2},
    )

    result = model.predict(PredictionContext(macro_path=macro_path))

    assert list(result.columns) == ["asset", "scenario", "quarter", "expected_return"]
    assert result["asset"].tolist() == ["A股", "A股"]
    assert result["scenario"].tolist() == ["中性", "中性"]
    assert result["expected_return"].round(6).tolist() == [0.031, 0.024]

