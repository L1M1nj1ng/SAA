from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath


class DataSourceRole(StrEnum):
    """How an approved workbook can be used by the SAA estimation layer."""

    HISTORY = "history"
    SCENARIO_INPUT = "scenario_input"
    MODEL_INPUT = "model_input"
    REFERENCE = "reference"


@dataclass(frozen=True)
class SAADataSource:
    """Approved repository data source for SAA parameter estimation or inputs."""

    asset: str
    name: str
    path: str
    role: DataSourceRole
    frequency: str
    purpose: str
    allowed_sheets: tuple[str, ...] = ()

    def validate(self) -> None:
        normalized = _normalize_repo_path(self.path)
        if _is_taa_output_path(normalized):
            raise ValueError(f"SAA estimation cannot depend on TAA output artifact: {self.path}")
        if not (
            normalized.startswith("data/raw/") or normalized.startswith("data/processed/")
        ):
            raise ValueError(f"SAA data source must live under data/raw or data/processed: {self.path}")


_REGISTERED_SOURCES: tuple[SAADataSource, ...] = (
    SAADataSource(
        asset="宏观",
        name="GDP输入数据",
        path="data/processed/macro/GDP/GDP输入数据.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Estimate macro growth anchors and provide GDP history for asset models.",
    ),
    SAADataSource(
        asset="宏观",
        name="CPI输入数据",
        path="data/processed/macro/CPI_PPI/CPI输入数据.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="monthly/quarterly",
        purpose="Estimate inflation anchors and inflation factor history.",
    ),
    SAADataSource(
        asset="宏观",
        name="PPI输入数据",
        path="data/processed/macro/CPI_PPI/PPI输入数据.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="monthly/quarterly",
        purpose="Estimate producer-price anchors and cyclical inflation factors.",
    ),
    SAADataSource(
        asset="宏观",
        name="人民币汇率月度数据输入",
        path="data/processed/macro/人民币汇率/月度数据输入.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="monthly",
        purpose="Estimate FX history, anchors, and currency translation factors.",
    ),
    SAADataSource(
        asset="A股",
        name="A股ERP季度历史",
        path="data/raw/equity/A股/ERP/ERP_reg_A股_Quarterly.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Estimate A-share ERP and valuation anchors from history.",
    ),
    SAADataSource(
        asset="A股",
        name="A股利润季度历史",
        path="data/raw/equity/A股/profit/profit_reg_A股_Quarterly.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Estimate earnings-growth relationships from historical profit data.",
    ),
    SAADataSource(
        asset="A股",
        name="全A两非历史底稿",
        path="data/processed/equity/A股/earning_predict/nonfin_history_data/全A两非-数据汇总.xlsx",
        role=DataSourceRole.MODEL_INPUT,
        frequency="quarterly",
        purpose="Prepare A-share revenue/profit model inputs from existing history tables.",
    ),
    SAADataSource(
        asset="港股",
        name="港股ERP季度历史",
        path="data/raw/equity/港股/ERP/ERP_港股_Quarterly_history.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Estimate Hong Kong equity ERP and valuation anchors from history.",
    ),
    SAADataSource(
        asset="港股",
        name="港股盈利季度输入",
        path="data/raw/equity/港股/earning_predict/earning_predict_港股_Quarterly.xlsx",
        role=DataSourceRole.MODEL_INPUT,
        frequency="quarterly",
        purpose="Estimate Hong Kong equity earnings paths from input earnings data.",
    ),
    SAADataSource(
        asset="中债",
        name="中债预测输入清洗表",
        path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Re-estimate yield regressions and bond anchors from input data.",
        allowed_sheets=("Sheet1",),
    ),
    SAADataSource(
        asset="中债",
        name="中债宏观和政策利率情景输入",
        path="data/processed/fixed_income/China_bond/宏观和政策利率_所有场景输入.xlsx",
        role=DataSourceRole.SCENARIO_INPUT,
        frequency="quarterly",
        purpose="Provide scenario paths after SAA parameters are estimated from history.",
    ),
    SAADataSource(
        asset="黄金",
        name="黄金输入数据",
        path="data/processed/alts/黄金/黄金输入数据.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="monthly/quarterly",
        purpose="Estimate gold, rate, uncertainty, and supply-demand relationships.",
    ),
    SAADataSource(
        asset="黄金",
        name="黄金多情景预测输入数据",
        path="data/processed/alts/黄金/黄金多情景预测输入数据.xlsx",
        role=DataSourceRole.SCENARIO_INPUT,
        frequency="quarterly",
        purpose="Provide gold scenario factors after SAA parameter estimation.",
    ),
    SAADataSource(
        asset="股权",
        name="股权预测变量表",
        path="data/processed/alts/股权/预测变量表.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="annual/quarterly",
        purpose="Estimate private-equity macro and micro IRR relationships.",
    ),
    SAADataSource(
        asset="股权",
        name="股权ERP季度历史",
        path="data/processed/alts/股权/ERP/ERP_reg_股权_Quarterly.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly",
        purpose="Estimate private-equity valuation and ERP anchors.",
    ),
    SAADataSource(
        asset="地产",
        name="地产外部输入历史页",
        path="data/processed/alts/地产/外部输入.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="quarterly/annual",
        purpose="Estimate rent, income, cap-rate, and vacancy anchors.",
        allowed_sheets=("宏观指标", "待预测指标"),
    ),
    SAADataSource(
        asset="地产",
        name="地产外部输入假设页",
        path="data/processed/alts/地产/外部输入.xlsx",
        role=DataSourceRole.SCENARIO_INPUT,
        frequency="quarterly/annual",
        purpose="Provide scenario/control assumptions after estimation.",
        allowed_sheets=("假设参数",),
    ),
    SAADataSource(
        asset="REITs",
        name="REITs数据底稿",
        path="data/processed/alts/REITs/1-数据底稿.xlsx",
        role=DataSourceRole.HISTORY,
        frequency="daily/monthly/quarterly",
        purpose="Estimate REITs return and macro factor relationships.",
    ),
    SAADataSource(
        asset="REITs",
        name="REITs预测底稿",
        path="data/processed/alts/REITs/2-预测底稿.xlsx",
        role=DataSourceRole.SCENARIO_INPUT,
        frequency="quarterly",
        purpose="Provide REITs scenario factors after model estimation.",
        allowed_sheets=(
            "4-预测参数汇总-中性",
            "4-预测参数汇总-谨慎",
            "4-预测参数汇总-乐观",
            "4-宏观参数",
            "4-A股参数",
            "4-固收参数",
            "4-换手率参数",
            "5-分红率假设",
        ),
    ),
)


_REGISTERED_REFERENCE_SOURCES: tuple[SAADataSource, ...] = (
    SAADataSource(
        asset="中债",
        name="TAA中债回归系数参考",
        path="output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx",
        role=DataSourceRole.REFERENCE,
        frequency="quarterly",
        purpose=(
            "Optional benchmark for comparing SAA-estimated yield coefficients; "
            "not a core SAA input or estimation dependency."
        ),
    ),
    SAADataSource(
        asset="中债",
        name="TAA中债所有情景收益率参考",
        path="output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx",
        role=DataSourceRole.REFERENCE,
        frequency="quarterly",
        purpose=(
            "Optional benchmark for comparing SAA-estimated China bond yield paths; "
            "not a core SAA input or estimation dependency."
        ),
    ),
)


def get_registered_data_sources() -> tuple[SAADataSource, ...]:
    """Return all approved SAA input/history data sources."""
    for source in _REGISTERED_SOURCES:
        source.validate()
    return _REGISTERED_SOURCES


def get_registered_reference_sources() -> tuple[SAADataSource, ...]:
    """Return optional benchmark/reference sources that are not SAA dependencies."""
    return _REGISTERED_REFERENCE_SOURCES


def get_sources_for_asset(asset: str, *, include_macro: bool = True) -> tuple[SAADataSource, ...]:
    """Return approved sources for one asset, optionally including shared macro sources."""
    allowed_assets = {asset}
    if include_macro:
        allowed_assets.add("宏观")
    return tuple(source for source in get_registered_data_sources() if source.asset in allowed_assets)


def assert_saa_data_source_allowed(
    path: str,
    *,
    sheet_name: str | None = None,
) -> SAADataSource:
    """Return the registered source or raise if path is outside the SAA data contract."""
    return _find_registered_source(path, sheet_name=sheet_name)


def assert_saa_estimation_source_allowed(
    path: str,
    *,
    sheet_name: str | None = None,
) -> SAADataSource:
    """Return a source only if it can be used for SAA parameter estimation."""
    source = _find_registered_source(path, sheet_name=sheet_name)
    if source.role == DataSourceRole.SCENARIO_INPUT:
        raise ValueError(
            "SAA scenario input sources cannot be used for parameter estimation: "
            f"{path}"
        )
    return source


def assert_saa_reference_source_allowed(path: str) -> SAADataSource:
    """Return an optional benchmark/reference source, never a core estimation source."""
    normalized = _normalize_repo_path(path)
    registered = {
        source.path: source for source in get_registered_reference_sources()
    }
    if normalized not in registered:
        raise ValueError(f"SAA reference source is not registered: {path}")
    return registered[normalized]


def _find_registered_source(path: str, *, sheet_name: str | None) -> SAADataSource:
    normalized = _normalize_repo_path(path)
    if _is_taa_output_path(normalized):
        raise ValueError(f"SAA estimation cannot depend on TAA output artifact: {path}")

    candidates = [
        source for source in get_registered_data_sources() if source.path == normalized
    ]
    if not candidates:
        raise ValueError(f"SAA data source is not registered in the data contract: {path}")
    if sheet_name is None:
        return candidates[0]

    for source in candidates:
        if not source.allowed_sheets or sheet_name in source.allowed_sheets:
            return source

    allowed = sorted(sheet for source in candidates for sheet in source.allowed_sheets)
    raise ValueError(
        f"SAA data source sheet is not registered in the data contract: {path} "
        f"[{sheet_name}]. Allowed sheets: {allowed}"
    )


def _is_taa_output_path(path: str) -> bool:
    return path.startswith("output/") or "/output/" in path


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    marker = "/taa_CPIC/"
    if marker in normalized:
        normalized = normalized.split(marker, maxsplit=1)[1]
    return PurePosixPath(normalized).as_posix()
