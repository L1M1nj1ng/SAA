"""SAA model interfaces and model registry."""

from src.saa.models.base import BaseAssetModel, PredictionContext
from src.saa.models.china_bond import (
    ChinaBondSAAModel,
    PartialAdjustmentYieldSpec,
    YieldRegressionSpec,
)
from src.saa.models.linear import LinearFactorModel
from src.saa.models.registry import AssetModelSpec, get_default_model_specs
from src.saa.models.assets import (
    AShareSAAModel,
    FixedIncomeSAAModel,
    GoldSAAModel,
    HKEquitySAAModel,
    PrivateEquitySAAModel,
    REITsSAAModel,
    RealEstateSAAModel,
)

__all__ = [
    "AssetModelSpec",
    "AShareSAAModel",
    "BaseAssetModel",
    "ChinaBondSAAModel",
    "FixedIncomeSAAModel",
    "GoldSAAModel",
    "HKEquitySAAModel",
    "LinearFactorModel",
    "PartialAdjustmentYieldSpec",
    "PredictionContext",
    "PrivateEquitySAAModel",
    "REITsSAAModel",
    "RealEstateSAAModel",
    "YieldRegressionSpec",
    "get_default_model_specs",
]
