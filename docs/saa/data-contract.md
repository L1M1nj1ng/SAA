# SAA Data Contract

This document defines the data boundary for the SAA framework. SAA and TAA are
two independent frameworks. The SAA models may use the existing TAA project to
understand asset scope, variable lineage, and data preparation conventions, but
SAA's core estimation chain must not depend on TAA output workbooks.

## Core Rule

Allowed:

- `data/raw/**`
- `data/processed/**` files that are registered as input, history, or scenario
  input data.
- When a workbook mixes raw data, model output, diagnostics, and assumptions,
  only the registered sheets are allowed.

Not allowed as core SAA estimation dependencies:

- `output/**`
- TAA regression coefficient workbooks.
- TAA final forecast result workbooks.
- Processed files that are not explicitly registered in
  `src/saa/estimation/data_sources.py`.
- Scenario-input sheets used to estimate coefficients, anchors, half-lives,
  floors, or caps.

The code boundary is `assert_saa_data_source_allowed(...)` in
`src/saa/estimation/data_sources.py`.

TAA output workbooks may be registered separately as optional
reference/benchmark sources through `assert_saa_reference_source_allowed(...)`.
Reference sources can be used to compare or sanity-check SAA estimates, but they
must not be required to run SAA, and must not be used to estimate SAA
coefficients, anchors, half-lives, floors, or caps.

Current optional references:

| Source | Role | Use |
| --- | --- | --- |
| `output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx` | reference | Optional benchmark for comparing SAA-estimated China bond yield coefficients |
| `output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx` | reference | Optional benchmark for comparing SAA-estimated China bond yield paths |

## How SAA Should Use TAA

TAA can be used for:

- Asset universe and naming.
- Variable lineage and data-cleaning logic.
- Historical input table discovery.
- Scenario table format reference.

TAA must not be a required source for:

- Regression coefficients.
- Final forecast values.
- Long-term anchors.
- Half-life parameters.
- Floors or caps.

Those SAA parameters must be estimated again from the approved core data sources
below. TAA estimates can be shown later as optional benchmark columns only when
they are clearly labeled as references.

## Approved Sources

### Shared Macro

| Source | Role | Use |
| --- | --- | --- |
| `data/processed/macro/GDP/GDP输入数据.xlsx` | history | GDP and growth anchors |
| `data/processed/macro/CPI_PPI/CPI输入数据.xlsx` | history | CPI and inflation anchors |
| `data/processed/macro/CPI_PPI/PPI输入数据.xlsx` | history | PPI and cyclical inflation factors |
| `data/processed/macro/人民币汇率/月度数据输入.xlsx` | history | RMB FX history and currency anchors |

### A股

| Source | Role | Use |
| --- | --- | --- |
| `data/raw/equity/A股/ERP/ERP_reg_A股_Quarterly.xlsx` | history | ERP and valuation anchors |
| `data/raw/equity/A股/profit/profit_reg_A股_Quarterly.xlsx` | history | Profit-growth model estimation |
| `data/processed/equity/A股/earning_predict/nonfin_history_data/全A两非-数据汇总.xlsx` | model input | Revenue and profit model inputs |

### 港股

| Source | Role | Use |
| --- | --- | --- |
| `data/raw/equity/港股/ERP/ERP_港股_Quarterly_history.xlsx` | history | ERP and valuation anchors |
| `data/raw/equity/港股/earning_predict/earning_predict_港股_Quarterly.xlsx` | model input | Earnings path model input |

### 中债

| Source | Role | Use |
| --- | --- | --- |
| `data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx` (`Sheet1`) | history | Re-estimate yield regressions and yield anchors |
| `data/processed/fixed_income/China_bond/宏观和政策利率_所有场景输入.xlsx` | scenario input | Scenario paths after parameter estimation |

The file name still contains `TAA` because it comes from the existing project
chain. It is allowed only because it is an input/history table, not a TAA output
coefficient or forecast result.

### 黄金

| Source | Role | Use |
| --- | --- | --- |
| `data/processed/alts/黄金/黄金输入数据.xlsx` | history | Gold, rate, uncertainty, and supply-demand estimation |
| `data/processed/alts/黄金/黄金多情景预测输入数据.xlsx` | scenario input | Scenario factors after parameter estimation |

### 股权

| Source | Role | Use |
| --- | --- | --- |
| `data/processed/alts/股权/预测变量表.xlsx` | history | Macro and micro IRR relationship estimation |
| `data/processed/alts/股权/ERP/ERP_reg_股权_Quarterly.xlsx` | history | ERP and valuation anchors |

### 地产

| Source | Sheets | Role | Use |
| --- | --- | --- | --- |
| `data/processed/alts/地产/外部输入.xlsx` | `宏观指标`, `待预测指标` | history | Rent, income, cap-rate, and vacancy anchors |
| `data/processed/alts/地产/外部输入.xlsx` | `假设参数` | scenario input | Scenario/control assumptions after estimation |

The `假设参数` sheet is not an estimation-history source.

### REITs

| Source | Sheets | Role | Use |
| --- | --- | --- | --- |
| `data/processed/alts/REITs/1-数据底稿.xlsx` | all registered workbook data sheets | history | REITs return and macro factor model estimation |
| `data/processed/alts/REITs/2-预测底稿.xlsx` | `4-预测参数汇总-中性`, `4-预测参数汇总-谨慎`, `4-预测参数汇总-乐观`, `4-宏观参数`, `4-A股参数`, `4-固收参数`, `4-换手率参数`, `5-分红率假设` | scenario input | Scenario factors after model estimation |

The REITs `2-预测底稿.xlsx` workbook also contains model, evaluation, forecast,
and result sheets. Those sheets are not approved SAA estimation sources.

## Estimation Outputs

SAA estimation outputs should be written to a future SAA-specific location, for
example `output/saa/` or `data/processed/saa/`, and must be labeled separately
from TAA outputs. Those SAA outputs can be consumed by later SAA steps only after
their source files and estimation method are documented.
