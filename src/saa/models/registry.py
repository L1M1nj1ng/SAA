from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetModelSpec:
    """Metadata for one interpretable SAA asset model."""

    asset: str
    model_family: str
    factors: tuple[str, ...]
    output_target: str
    taa_logic: str


def get_default_model_specs() -> dict[str, AssetModelSpec]:
    """Return the current TAA asset scope mapped to SAA model contracts."""
    specs = [
        AssetModelSpec(
            asset="A股",
            model_family="linear_plus_accounting_recursion",
            factors=("nominal_gdp", "earnings_growth", "erp", "dividend_yield", "risk_free_rate"),
            output_target="quarterly_total_return",
            taa_logic="名义GDP驱动收入和利润，利润增速驱动ERP，叠加股息与无风险利率形成总收益。",
        ),
        AssetModelSpec(
            asset="港股",
            model_family="linear_valuation_model",
            factors=("earnings_growth", "implied_erp", "risk_free_rate", "dividend_yield", "rmb_fx"),
            output_target="quarterly_total_return",
            taa_logic="盈利增速解释隐含ERP，结合无风险利率、股息和汇率形成港股收益。",
        ),
        AssetModelSpec(
            asset="中债",
            model_family="linear_yield_curve_plus_duration",
            factors=("policy_rate", "inflation_expectation", "real_gdp", "duration", "carry"),
            output_target="quarterly_total_return",
            taa_logic="宏观和政策利率预测收益率曲线，再用票息、久期损益和roll-down转为总回报。",
        ),
        AssetModelSpec(
            asset="黄金",
            model_family="linear_price_model",
            factors=("real_rate", "fiscal_deficit", "economic_uncertainty", "supply_demand", "rmb_fx"),
            output_target="quarterly_total_return",
            taa_logic="实际利率、财政赤字、不确定性和供需解释伦敦金，汇率换算为人民币黄金收益。",
        ),
        AssetModelSpec(
            asset="股权",
            model_family="two_stage_linear_irr_model",
            factors=("gdp", "roe", "industry_eps_growth", "erp", "liquidity_premium"),
            output_target="quarterly_total_return",
            taa_logic="GDP驱动ROE和宏观IRR，行业EPS与ERP驱动微观IRR，二者合成股权收益。",
        ),
        AssetModelSpec(
            asset="地产",
            model_family="linear_real_estate_income_value_model",
            factors=("gdp", "retail_sales", "bond_yield", "vacancy_rate", "cap_rate"),
            output_target="quarterly_total_return",
            taa_logic="宏观变量驱动租金和空置率，利率与风险溢价驱动cap rate，总收益为分红加增值。",
        ),
        AssetModelSpec(
            asset="REITs",
            model_family="linear_return_model",
            factors=("gdp", "ppi", "bond_yield_10y", "equity_return", "turnover", "lagged_reits_return"),
            output_target="quarterly_total_return",
            taa_logic="宏观、利率、权益市场、换手率和滞后REITs收益解释REITs全收益。",
        ),
    ]
    return {spec.asset: spec for spec in specs}

