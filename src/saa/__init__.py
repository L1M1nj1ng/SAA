"""Strategic asset allocation forecasting framework."""

from src.saa.assumptions import MeanReversionSpec
from src.saa.dates import build_quarter_ends
from src.saa.pipeline import (
    aggregate_stabilized_asset_forecasts,
    predict_stabilized_assets,
    stabilize_prediction_context,
)
from src.saa.returns import aggregate_horizon_returns
from src.saa.schema import validate_quarterly_return_frame

__all__ = [
    "MeanReversionSpec",
    "aggregate_horizon_returns",
    "aggregate_stabilized_asset_forecasts",
    "build_quarter_ends",
    "predict_stabilized_assets",
    "stabilize_prediction_context",
    "validate_quarterly_return_frame",
]
