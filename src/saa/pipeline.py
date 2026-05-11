from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from src.saa.assumptions.paths import MeanReversionSpec, stabilize_assumption_path
from src.saa.models.assets import (
    AShareSAAModel,
    GoldSAAModel,
    HKEquitySAAModel,
    PrivateEquitySAAModel,
    REITsSAAModel,
    RealEstateSAAModel,
)
from src.saa.models.base import BaseAssetModel, PredictionContext
from src.saa.models.china_bond import ChinaBondSAAModel
from src.saa.returns import aggregate_horizon_returns
from src.saa.schema import validate_quarterly_return_frame


def get_default_asset_models() -> dict[str, BaseAssetModel]:
    """Return default interpretable SAA models for the current TAA asset scope."""
    return {
        "A股": AShareSAAModel(),
        "港股": HKEquitySAAModel(),
        "中债": ChinaBondSAAModel(),
        "黄金": GoldSAAModel(),
        "股权": PrivateEquitySAAModel(),
        "地产": RealEstateSAAModel(),
        "REITs": REITsSAAModel(),
    }


def predict_default_assets(
    context: PredictionContext,
    *,
    assets: Iterable[str] | None = None,
    models: Mapping[str, BaseAssetModel] | None = None,
) -> pd.DataFrame:
    """Run selected default asset models and return one quarterly SAA frame."""
    model_map = dict(models or get_default_asset_models())
    selected_assets = list(assets) if assets is not None else list(model_map.keys())
    frames: list[pd.DataFrame] = []

    for asset in selected_assets:
        if asset not in model_map:
            raise KeyError(f"SAA model not registered for asset: {asset}")
        frames.append(model_map[asset].predict(context))

    if not frames:
        return pd.DataFrame(columns=["asset", "scenario", "quarter", "expected_return"])
    return validate_quarterly_return_frame(pd.concat(frames, ignore_index=True))


def aggregate_default_asset_forecasts(
    context: PredictionContext,
    *,
    assets: Iterable[str] | None = None,
    horizons: Iterable[int] = (4, 12, 20),
    models: Mapping[str, BaseAssetModel] | None = None,
) -> pd.DataFrame:
    """Run default asset models and aggregate quarterly returns to SAA horizons."""
    quarterly_returns = predict_default_assets(context, assets=assets, models=models)
    return aggregate_horizon_returns(quarterly_returns, horizons=horizons)


def predict_stabilized_assets(
    context: PredictionContext,
    *,
    macro_specs: Mapping[str, MeanReversionSpec] | None = None,
    asset_specs: Mapping[str, Mapping[str, MeanReversionSpec]] | None = None,
    short_term_quarters: int = 4,
    assets: Iterable[str] | None = None,
    models: Mapping[str, BaseAssetModel] | None = None,
) -> pd.DataFrame:
    """Stabilize assumption tails, then run selected SAA asset models."""
    stabilized_context = stabilize_prediction_context(
        context,
        macro_specs=macro_specs,
        asset_specs=asset_specs,
        short_term_quarters=short_term_quarters,
    )
    return predict_default_assets(stabilized_context, assets=assets, models=models)


def aggregate_stabilized_asset_forecasts(
    context: PredictionContext,
    *,
    macro_specs: Mapping[str, MeanReversionSpec] | None = None,
    asset_specs: Mapping[str, Mapping[str, MeanReversionSpec]] | None = None,
    short_term_quarters: int = 4,
    assets: Iterable[str] | None = None,
    horizons: Iterable[int] = (4, 12, 20),
    models: Mapping[str, BaseAssetModel] | None = None,
) -> pd.DataFrame:
    """Run the SAA long-horizon path with explicit anchor stabilization."""
    quarterly_returns = predict_stabilized_assets(
        context,
        macro_specs=macro_specs,
        asset_specs=asset_specs,
        short_term_quarters=short_term_quarters,
        assets=assets,
        models=models,
    )
    return aggregate_horizon_returns(quarterly_returns, horizons=horizons)


def stabilize_prediction_context(
    context: PredictionContext,
    *,
    macro_specs: Mapping[str, MeanReversionSpec] | None = None,
    asset_specs: Mapping[str, Mapping[str, MeanReversionSpec]] | None = None,
    short_term_quarters: int = 4,
) -> PredictionContext:
    """Apply long-run anchors before running SAA asset models."""
    macro_path = context.macro_path.copy()
    if macro_specs:
        macro_path = stabilize_assumption_path(
            macro_path,
            specs=macro_specs,
            scenario_col=context.scenario_col,
            quarter_col=context.quarter_col,
            short_term_quarters=short_term_quarters,
        )

    asset_inputs = {asset: frame.copy() for asset, frame in context.asset_inputs.items()}
    for asset, specs in (asset_specs or {}).items():
        if asset not in asset_inputs:
            raise ValueError(f"SAA asset input missing for mean-reversion specs: {asset}")
        asset_inputs[asset] = stabilize_assumption_path(
            asset_inputs[asset],
            specs=specs,
            scenario_col=context.scenario_col,
            quarter_col=context.quarter_col,
            short_term_quarters=short_term_quarters,
        )

    return PredictionContext(
        macro_path=macro_path,
        asset_inputs=asset_inputs,
        scenario_col=context.scenario_col,
        quarter_col=context.quarter_col,
    )
