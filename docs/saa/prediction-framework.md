# SAA Prediction Framework

This document describes the first SAA model layer built on the existing TAA asset scope. The SAA layer keeps quarterly paths as the modeling frequency and converts all asset forecasts to the same output contract:

`asset, scenario, quarter, expected_return`

The first implementation is intentionally interpretable. It uses return decomposition, duration math, annual IRR conversion, and linear factor contributions. Machine learning is not used.

## Shared Design

- **Frequency:** quarterly.
- **Horizon:** 4, 12, and 20 quarters for 1Y, 3Y, and 5Y SAA outputs.
- **Scenario scope:** optimistic / neutral / pessimistic or the equivalent labels supplied by the assumption table.
- **Return unit:** decimal quarterly total return. For example, `0.01` means `1%` for the quarter.
- **Aggregation:** quarterly returns are compounded and annualized by horizon.

## Data-First Estimation Rule

SAA parameters must be estimated from approved input/history data, not copied
from TAA output workbooks. TAA is a reference for asset scope, variable lineage,
and data-cleaning conventions only.

Allowed data sources are documented in `docs/saa/data-contract.md` and mirrored
in `src/saa/estimation/data_sources.py`. In particular, SAA estimation must not
read `output/**` regression coefficient workbooks, final forecast workbooks, or
other TAA-estimated result files.

The SAA estimation layer should independently estimate:

- factor coefficients;
- long-term anchors;
- half-life parameters;
- floors and caps;
- sample windows and diagnostics.

## Quarterly Path Stabilization

The quarterly path is the reporting container, not a license to extrapolate a
short-term model for 20 independent quarters. A 5Y SAA forecast should be built
in three layers:

- **Short-term forecast:** keep the SAA quarterly model output estimated from
  approved input/history data for the near horizon where the signal is defensible.
- **Long-term anchor:** estimate a sustainable level from the existing data,
  such as long-run GDP growth, neutral yield, normalized ERP, cap rate, dividend
  yield, or income return.
- **Mean-reversion path:** replace the long tail with a transparent convergence
  rule from the latest short-term value toward the anchor.

Implementation entry point: `src/saa/assumptions/paths.py`.

The central configuration is `MeanReversionSpec(anchor, half_life_quarters,
floor, cap)`. The SAA pipeline exposes `stabilize_prediction_context(...)` so
macro assumptions and asset-level components can be stabilized before the asset
models run.

For long-horizon SAA production runs, use:

- `predict_stabilized_assets(...)` for stabilized quarterly return paths.
- `aggregate_stabilized_asset_forecasts(...)` for stabilized 1Y / 3Y / 5Y
  horizon outputs.

`predict_default_assets(...)` and `aggregate_default_asset_forecasts(...)` remain
raw model runners for already-stabilized input tables, diagnostics, and tests.
They should not be treated as the preferred 3Y/5Y SAA entry unless the input
tables have already passed through explicit anchor stabilization.

Recommended default operating rule:

- Keep the first 4 quarters as model-driven quarterly forecasts.
- For quarters 5-20, converge toward the long-term anchor.
- Use half-life rather than a fixed straight-line slope, so the path approaches
  the anchor quickly at first and then flattens.
- Use floors/caps for variables where economic bounds are clear from the data
  and model definition.

This keeps quarterly frequency for 1Y/3Y/5Y outputs while avoiding an
unrealistic linear 20-quarter extrapolation.

## A股

**TAA reference logic:** nominal GDP drives non-financial revenue and profit; profit growth drives index ERP; final equity return is reviewed in the A-share summary workbook with risk-free rate and dividend assumptions.

**SAA quarterly formula:**

`A股收益 = 无风险收益贡献 + 股息收益贡献 + 盈利增长贡献 + 估值变化贡献`

**Input columns:**

- `risk_free_return`
- `dividend_return`
- `earnings_growth_return`
- `valuation_return`

**Optimization path:**

The next version should derive `earnings_growth_return` from the existing GDP -> revenue -> profit chain, and derive `valuation_return` from ERP level changes with a long-horizon mean-reversion rule.

## 港股

**TAA reference logic:** external Hong Kong earnings forecasts are merged with historical implied ERP; rolling linear regression predicts implied ERP by index.

**SAA quarterly formula:**

`港股收益 = 无风险收益贡献 + 股息收益贡献 + 盈利增长贡献 + 估值变化贡献 + 汇率贡献`

**Input columns:**

- `risk_free_return`
- `dividend_return`
- `earnings_growth_return`
- `valuation_return`
- `fx_return`

**Optimization path:**

Replace one-year external earnings-only inputs with a quarterly earnings path driven by China/Hong Kong growth, USD rates, RMB FX, and dividend assumptions.

## 中债

**TAA reference logic:** policy rate, inflation expectation, and real GDP explain government bond and LPR/deposit yields; credit bond yields depend on government yields and policy rate.

**SAA quarterly formula:**

`中债收益 = 票息收益 + roll-down收益 - 久期 * 收益率变动 + 信用票息 - 信用久期 * 信用利差变动`

**Input columns:**

- `carry_return`
- `rolldown_return`
- `duration`
- `yield_change`
- optional `spread_carry_return`
- optional `spread_duration`
- optional `credit_spread_change`

**Optimization path:**

Derive yield paths from the approved macro factor specification and variable
lineage, then convert yield levels into total return using benchmark duration,
carry, roll-down, and spread assumptions.

**Implemented SAA module:** `src/saa/models/china_bond.py`.

The implemented model forecasts the quarterly yield path from macro factors using `YieldRegressionSpec`, then converts the yield change into quarterly total return. See `docs/saa/china-bond-saa-framework.md` for the detailed framework.

## 黄金

**TAA reference logic:** 3M US Treasury, PMI, liquidity, and issuance explain 10Y yields; real rate, fiscal deficit, uncertainty, and supply-demand explain London gold; RMB FX converts to Shanghai gold.

**SAA quarterly formula:**

`黄金收益 = 伦敦金收益 + 汇率收益 + 定性修正`

**Input columns:**

- `london_gold_return`
- `fx_return`
- optional `qualitative_adjustment`

**Optimization path:**

Generate `london_gold_return` from a quarterly price model using real rates, fiscal deficit, uncertainty, and supply-demand, then add RMB FX path effects.

## 股权

**TAA reference logic:** GDP explains ROE; ROE explains IRR; industry EPS growth and ERP drive micro IRR; macro and micro IRR are blended.

**SAA quarterly formula:**

`年度IRR = 50% * 宏观IRR + 50% * 微观IRR + 流动性调整`

`季度收益 = (1 + 年度IRR) ^ 0.25 - 1`

**Input columns:**

- `macro_irr_annual`
- `micro_irr_annual`
- optional `liquidity_adjustment_annual`

**Optimization path:**

Add industry weights, exit valuation, vintage-year smoothing, and private-market liquidity discount paths for 3Y and 5Y horizons.

## 地产

**TAA reference logic:** GDP and retail sales drive rents; vacancy and bond yields affect risk premium and cap rate; total return is dividend/income plus capital appreciation.

**SAA quarterly formula:**

`地产收益 = 租金/分红收益 + 资本增值收益 - 费用拖累`

**Input columns:**

- `income_return`
- `capital_appreciation_return`
- optional `fee_drag`

**Optimization path:**

Derive income return from rent, NOI margin, vacancy, and cap rate; derive capital appreciation from cap-rate and rent-growth paths with long-run mean reversion.

## REITs

**TAA reference logic:** GDP, PPI, 10Y government yield, equity market return, turnover, and lagged REITs explain the REITs total return index through an adaptive rolling linear model.

**SAA quarterly formula:**

`REITs收益 = 收入收益 + beta_GDP*GDP + beta_PPI*PPI + beta_利率*利率变化 + beta_权益*权益收益 + beta_换手*换手率变化 + beta_滞后*滞后REITs收益`

**Input columns:**

- `income_return`
- `gdp`
- `ppi`
- `bond_yield_change`
- `equity_return`
- `turnover_change`
- `lagged_reits_return`

**Optimization path:**

Use return-level modeling rather than index-level modeling, constrain factor signs where economically necessary, and stabilize coefficients through rolling backtests.

## Implementation Entry Points

- Model classes: `src/saa/models/assets.py`
- Data contract and approved estimation sources: `src/saa/estimation/data_sources.py`
- Assumption path stabilization: `src/saa/assumptions/paths.py`
- Default model factory: `src/saa/pipeline.py`
- Horizon aggregation: `src/saa/returns.py`
- Registered asset metadata: `src/saa/models/registry.py`
- Approved input/history data: `docs/saa/data-contract.md`
- Model framework review checklist: `docs/saa/model-framework-review.md`
