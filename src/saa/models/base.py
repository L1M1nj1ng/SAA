from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class PredictionContext:
    """Inputs shared by SAA asset prediction models."""

    macro_path: pd.DataFrame
    asset_inputs: dict[str, pd.DataFrame] = field(default_factory=dict)
    scenario_col: str = "scenario"
    quarter_col: str = "quarter"


class BaseAssetModel(Protocol):
    """Common interface for interpretable SAA asset models."""

    asset: str

    def predict(self, context: PredictionContext) -> pd.DataFrame:
        """Return columns: asset, scenario, quarter, expected_return."""
        ...

