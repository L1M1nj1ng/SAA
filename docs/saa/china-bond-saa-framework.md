# 中债 SAA 预测框架

## 定位

中债是第一个完成具体 SAA 化的资产模块。它不直接照抄 TAA 输出，而是参考 TAA 的变量链条，基于已注册的输入/历史数据重新估计收益率模型，并补上 SAA 需要的债券总回报转换。

## TAA 逻辑来源

现有 TAA 中债模块的核心逻辑是：

`政策利率 + 通胀预期 + 实际GDP增速 -> 国债收益率 / LPR / 存款利率`

信用债进一步使用：

`国债收益率 + 政策利率 -> 信用债收益率`

这说明现有 TAA 的中债预测对象主要是“收益率水平”。SAA 需要的是“季度总回报”，因此新增一层从收益率路径到总回报的转换。

## SAA 模型公式

### 1. 收益率路径

对每个季度、每个情景，先用解释型线性模型预测收益率：

`预测收益率 = alpha + beta_政策利率 * 政策利率 + beta_通胀预期 * 通胀预期 + beta_实际GDP * 实际GDP增速`

当前实现通过 `YieldRegressionSpec` 承载截距和系数。SAA 后续应从已注册输入数据重新估计这些参数，不能读取 TAA 输出目录下的回归系数表。

允许的数据源见 `docs/saa/data-contract.md`，中债当前注册的数据源包括：

- `data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx`
- `data/processed/fixed_income/China_bond/宏观和政策利率_所有场景输入.xlsx`

当前 SAA 收益率估计入口有两个：

- `estimate_china_bond_yield_spec_from_workbook(...)`：重新估计
  `level_regression`，作为线性水平回归基准；
- `estimate_china_bond_partial_adjustment_yield_spec_from_workbook(...)`：
  重新估计 `partial_adjustment`，作为当前中债 SAA 的主推荐模型。

两者都从注册的中债输入表重新估计参数，并输出 source path、sheet、样本量和
R² 诊断。TAA 回归系数文件可以作为可选 benchmark/reference 登记，但不能作为
估计器的输入。

端到端运行入口是 `run_estimated_china_bond_saa(...)`。生产配置建议显式使用
`model_type="partial_adjustment"`；`model_type="level_regression"` 保留为
可解释基准对照。

1. 从注册的中债输入/历史表重新估计收益率模型；
2. 构造 `ChinaBondSAAModel`；
3. 对传入的季度情景和资产输入先做长期锚/均值回归稳定化；
4. 生成中债季度总回报；
5. 在路径季度连续且长度足够时，聚合为 1Y / 3Y / 5Y 结果。

收益聚合不再静默跳过缺失 horizon：如果请求 3Y / 5Y，输入路径必须分别提供
至少 12 / 20 个连续季度；否则入口会报错，要求先生成完整 SAA 情景路径。

中债输入表中的收益率和宏观变量是百分数口径，估计入口默认转换为 SAA
模型使用的小数口径。运行时传入的 `macro_path` 和 `previous_yield` 必须
已经是小数口径，否则端到端入口会拒绝运行。

当估计入口使用 `fill_method="ffill"` 时，前值填充只作用于解释变量，不填充
目标收益率，避免用伪造的收益率观测进入回归或回测评分。

### 1.1 正式模型：均衡收益率 + 部分调整

总回报代理回测显示，单纯的收益率水平回归会把收益率误差通过久期放大成
较大的季度回报误差。为保持经济解释性并减少不现实的季度跳变，新增
`partial_adjustment` 模型。

经济直觉是：政策利率、通胀和增长决定收益率的均衡中枢，但市场收益率有
惯性，不会每个季度完全跳到均衡水平。实现上使用等价的线性部分调整式：

`预测收益率_t = c + rho * 实际收益率_{t-1} + gamma_政策利率 * 政策利率_t + gamma_通胀 * 通胀预期_t + gamma_GDP * 实际GDP增速_t`

其中：

- `rho` 是收益率惯性，约束在 `[0, 1]`；
- `adjustment_speed = 1 - rho`，表示每季度向宏观均衡修正的速度；
- 预测季度 `t` 时，只使用 `t` 之前的历史样本估计参数；
- `实际收益率_{t-1}` 必须严格来自日历上一季度，不允许跨过缺失季度使用
  “上一条有效观测”；
- 如果无约束估计的 `rho` 超出 `[0, 1]`，则固定在边界值后重新估计截距和
  宏观系数，而不是只裁剪 `rho`；
- 40 季滚动窗口下，因使用一阶滞后，实际回归样本为 39 个季度。

这不是机器学习模型，仍然是可解释、可维护的线性框架。

基于当前注册历史表 `TAA债券预测输入_clean.xlsx` 的全样本生产估计结果为：

- 样本：2002Q2 至 2025Q4，95 个有效滞后样本；
- 训练样本 R²：0.835；
- `rho = 0.707`，`adjustment_speed = 0.293`；
- 系数：政策利率 0.152、通胀预期 0.030、实际 GDP 0.0049。

解释上，长期宏观因子决定均衡收益率，但每个季度只有约 29% 的偏离会向均衡
收敛，因此 20 个季度路径不会像水平回归那样机械线性外推。

### 2. 利率债总回报

`季度总回报 = 票息收益 + roll-down收益 - 久期 * 收益率变动`

其中：

- 首个季度：`收益率变动 = 预测收益率 - 输入的上期收益率`
- 后续季度：`收益率变动 = 本期预测收益率 - 同一情景下上一季度预测收益率`
- `久期` 用组合或基准债券久期
- `票息收益` 和 `roll-down收益` 可以由持仓或基准收益率曲线给出

这种递归路径避免每个季度都重新引用外部 `previous_yield`，从而减少
5Y 路径中重复制造久期冲击的问题。

### 3. 信用债扩展

如果输入包含信用利差字段，则额外加入：

`信用债收益调整 = 信用票息 - 信用久期 * 信用利差变动`

完整公式为：

`季度总回报 = 票息收益 + roll-down收益 - 久期 * 收益率变动 + 信用票息 - 信用久期 * 信用利差变动`

## 输入字段

宏观路径 `macro_path`：

- `scenario`
- `quarter`
- `policy_rate`
- `inflation_expectation`
- `real_gdp`

中债资产输入 `asset_inputs["中债"]`：

- `scenario`
- `quarter`
- `previous_yield`
- `duration`
- `carry_return`
- `rolldown_return`

可选信用字段：

- `spread_carry_return`
- `spread_duration`
- `previous_credit_spread`
- `predicted_credit_spread`

## 输出字段

中债模型输出：

- `asset`
- `scenario`
- `quarter`
- `expected_return`
- `predicted_yield`
- `yield_change`

当使用 `partial_adjustment` 时，额外输出：

- `equilibrium_yield`
- `persistence`
- `adjustment_speed`

其中 `expected_return` 是 SAA 统一口径下的季度总回报，可继续由 `aggregate_horizon_returns` 聚合为 1Y / 3Y / 5Y。

## 代码入口

- 模型：`src/saa/models/china_bond.py`
- 参数估计：`src/saa/estimation/china_bond.py`
- 历史回测：`src/saa/backtesting/china_bond.py`
- 输出验证与 TAA reference 对照：`src/saa/validation/china_bond.py`
- 数据源边界：`src/saa/estimation/data_sources.py`
- 默认管线：`src/saa/pipeline.py`
- 测试：`tests/saa/test_china_bond_model.py`

## 输出验证

中债 SAA 结果需要经过两类检查：

1. **现实性检查：** 使用注册历史输入表生成收益率上下界，并检查预测收益率、
   季度收益和年化收益是否处于合理区间。
2. **TAA reference 对照：** 读取已登记为 reference 的 TAA 收益率路径，比较
   SAA `predicted_yield` 与 TAA 10Y 国债收益率路径的差异。TAA reference
   不进入 SAA 估计链，只用于 benchmark 和差异归因。

用当前注册的 2026 情景输入运行 `model_type="partial_adjustment"` 时，结果通过
历史现实性检查：

| Check | Observed Range | Allowed Range |
| --- | ---: | ---: |
| 预测 10Y 收益率 | 1.956%-2.172% | 1.458%-5.146% |
| 季度总回报 | -0.06%-0.33% | -10.00%-10.00% |
| 1Y 年化收益 | 0.34%-0.74% | -5.00%-12.00% |

与 TAA 2026 reference 的 10Y 收益率路径对照如下。50bp 容忍度下，11/12 个
情景季度通过；唯一略超的是悲观情景中的一季，最大差异 55.1bp，可以归因于
SAA 使用独立全样本部分调整估计，而 TAA reference 使用自己的预测链条和参数。

| Scenario | Rows | Mean Abs Gap vs TAA | Max Abs Gap vs TAA | 50bp Pass Share |
| --- | ---: | ---: | ---: | ---: |
| 中性 | 4 | 35.3bp | 43.4bp | 100% |
| 乐观 | 4 | 25.8bp | 34.2bp | 100% |
| 悲观 | 4 | 39.5bp | 55.1bp | 75% |

当前注册的 2026 情景输入只有 4 个季度。因此，3Y/5Y 生产输出需要先由 SAA
情景路径生成器把宏观和资产假设扩展到 12/20 个季度，再进入本模型；不能把
这 4 个季度简单线性外推。代码层面会拒绝用 4 个季度输入直接生成 3Y/5Y
结果。

## SAA-TAA 桥接诊断

当 SAA 与 TAA reference 差异较大时，使用
`build_china_bond_yield_bridge(...)` 生成桥接表。当前桥接维度包括：

- `saa_full_sample`：使用注册历史表的全量非空样本；
- `saa_recent_window`：使用 `2015-12-31` 至 `2025-09-30` 样本窗口；
- `saa_recent_window_ffill`：使用同一近窗口，并在估计前做前值填充。

一次真实 2026 情景对照显示：

| Variant | Mean Abs Gap vs TAA | Max Abs Gap vs TAA | 50bp Pass Share | Nobs | R² | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `saa_full_sample` | 63.59bp | 75.45bp | 0% | 96 | 0.647 | 1.688% |
| `saa_recent_window` | 0.24bp | 0.48bp | 100% | 40 | 0.851 | -0.264% |
| `saa_recent_window_ffill` | 0.24bp | 0.48bp | 100% | 40 | 0.851 | -0.264% |

这说明在本轮 2026 情景输入和 12 个情景季度上，桥接没有显示单位或情景
错配，且当前 SAA 与 TAA reference 的主要差异可由样本窗口解释。SAA 后续
需要明确采用全样本长期估计、近窗口估计，或二者的可解释加权方案。

桥接表要求 SAA 和 TAA reference 的 `scenario-quarter` 完全匹配，并要求
宏观情景输入为小数口径，避免因为漏行或百分数/小数混用而误判 gap。

## 历史滚动回测

为避免只用 2026 TAA reference 反推样本窗口，新增
`run_china_bond_yield_backtest_from_workbook(...)`。该回测只使用注册的中债
历史输入表，对每个可评估季度执行“参数样本外、因子当期已给定”的条件预测
回测。它检验的是收益率方程在给定宏观/政策因子路径时的稳健性，不等同于
真实交易时点的完整 one-quarter-ahead 预测；后者还需要回测宏观因子预测误差。

1. 预测季度 `t` 时，只用 `t` 之前的历史样本重新估计收益率模型；
2. `expanding_window` 使用截至 `t-1` 的全部有效历史；
3. `rolling_40q` 只使用截至 `t-1` 的最近 40 个季度；
4. `rolling_40q_ffill` 在同一滚动窗口上只对解释变量做前值填充，用来模拟
   当前 TAA 输入表的因子缺失值处理方式；目标收益率缺失时不填充、不打分。

真实输入表 `TAA债券预测输入_clean.xlsx`、目标 `中债国债到期收益率:10年`
的全可用日期回测摘要如下：

| Variant | Forecast Count | Bias | MAE | RMSE | Max AE | Mean Train R² | Predicted Yield Range | Actual Yield Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `expanding_window` | 56 | 14.29bp | 31.34bp | 39.69bp | 93.43bp | 0.501 | 2.3406%-3.8333% | 1.6665%-4.5195% |
| `rolling_40q` | 56 | 4.98bp | 29.02bp | 39.08bp | 142.51bp | 0.551 | 1.8054%-4.2651% | 1.6665%-4.5195% |
| `rolling_40q_ffill` | 57 | 4.79bp | 28.61bp | 38.75bp | 142.51bp | 0.557 | 1.8054%-4.2651% | 1.6665%-4.5195% |

在三种方案共同可评估的 56 个季度上，`rolling_40q_ffill` 与 `rolling_40q`
的误差指标相同；`ffill` 的全样本优势来自额外覆盖了 2026Q1 这一期。表中的
Train R² 是训练样本内诊断，只用于观察拟合稳定性，不作为样本外预测能力的
主要证据。

最新几期显示，滚动窗口能更快适应 2024-2025 年的利率下行：

- 2025Q4：`rolling_40q` / `rolling_40q_ffill` 预测 1.8054%，实际 1.8320%，
  误差 -2.66bp；
- 2026Q1：只有 `rolling_40q_ffill` 可评估，预测 1.8085%，实际 1.8664%，
  误差 -5.79bp。

在水平回归方案下，回测曾支持将 `rolling_40q_ffill` 列为优先候选窗口，但它
相对 `rolling_40q` 的优势主要是多覆盖一期有缺失宏观因子的样本，不能单独
作为最终选择依据。加入部分调整模型后，窗口选择仍保留为诊断问题，不再作为
生产主模型选择的唯一依据。

加入 `partial_adjustment` 后，同一条件样本外收益率回测显示：

| Variant | Forecast Count | Bias | MAE | RMSE | Max AE | Predicted Yield Range | Actual Yield Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `level_expanding` | 56 | 14.29bp | 31.34bp | 39.69bp | 93.43bp | 2.3406%-3.8333% | 1.6665%-4.5195% |
| `level_rolling_40q` | 56 | 4.98bp | 29.02bp | 39.08bp | 142.51bp | 1.8054%-4.2651% | 1.6665%-4.5195% |
| `partial_expanding` | 56 | 3.06bp | 17.42bp | 21.70bp | 62.54bp | 1.8062%-4.2562% | 1.6665%-4.5195% |
| `partial_rolling_40q` | 56 | 0.54bp | 19.82bp | 26.76bp | 108.88bp | 1.6383%-4.4047% | 1.6665%-4.5195% |

`partial_adjustment` 的平均参数也符合经济直觉：全样本扩展窗口的平均
`rho = 0.622`、`adjustment_speed = 0.378`；40 季滚动窗口的平均
`rho = 0.609`、`adjustment_speed = 0.391`。这表示约 60% 的收益率水平由
上期惯性解释，每季度约 38%-39% 的偏离向宏观中枢调整。

当前证据显示，`partial_expanding` 是更优的收益率预测模型：它保留宏观解释
变量，同时明显降低季度收益率预测 MAE 和 RMSE。`partial_rolling_40q` 的偏误
更小，但波动和最大误差更高。因此生产入口采用全样本
`partial_adjustment` 作为主推荐配置，并保留水平回归和 40 季滚动口径作为
诊断对照。

## 总回报代理回测

收益率回测之后，新增
`run_china_bond_total_return_backtest_from_workbook(...)`，把预测收益率和
实际收益率都转换成久期近似的季度总回报代理：

`预测季度收益 = carry + roll-down - duration * (预测收益率 - 上季实际收益率)`

`实际季度收益代理 = carry + roll-down - duration * (实际收益率 - 上季实际收益率)`

当前默认参数是：

- `duration = 5.0`
- `carry = 上季实际收益率 / 4`
- `roll-down = 0`

这里的“实际季度收益”仍是收益率曲线近似出来的 proxy，不是真实中债总回报
指数。代码中保留 `actual_return` 以便汇总计算，同时输出
`actual_return_proxy` 和 `return_backtest_mode="duration_proxy"` 来标记口径。
直接调用总回报回测 API 时，`yield_backtest` 的预测/实际收益率默认必须是
小数口径；如果传入百分数口径，必须显式设置 `yield_backtest_unit="percent"`。
它的作用是检验收益率预测误差在 SAA 回报链条中的放大效应。

真实输入表、10Y 国债收益率目标、默认久期 5.0 的季度总回报代理回测如下：

| Variant | Forecast Count | Bias | MAE | RMSE | Max AE | Predicted Return Range | Actual Proxy Return Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `expanding_window` | 56 | -0.71% | 1.57% | 1.98% | 4.67% | -3.01%-4.74% | -1.67%-3.57% |
| `rolling_40q` | 56 | -0.25% | 1.45% | 1.95% | 7.13% | -4.54%-6.14% | -1.67%-3.57% |
| `rolling_40q_ffill` | 57 | -0.24% | 1.43% | 1.94% | 7.13% | -4.54%-6.14% | -1.67%-3.57% |

共同 56 个季度上，`rolling_40q` 与 `rolling_40q_ffill` 的季度总回报指标相同。
这说明 `ffill` 仍然只是提高覆盖率，不改善共同样本上的回报预测误差。

加入 `partial_adjustment` 后，总回报 proxy 误差明显下降：

| Variant | Forecast Count | Bias | MAE | RMSE | Max AE | Predicted Return Range | Actual Proxy Return Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `level_expanding` | 56 | -0.71% | 1.57% | 1.98% | 4.67% | -3.01%-4.74% | -1.67%-3.57% |
| `level_rolling_40q` | 56 | -0.25% | 1.45% | 1.95% | 7.13% | -4.54%-6.14% | -1.67%-3.57% |
| `partial_expanding` | 56 | -0.15% | 0.87% | 1.09% | 3.13% | -0.42%-2.50% | -1.67%-3.57% |
| `partial_rolling_40q` | 56 | -0.03% | 0.99% | 1.34% | 5.44% | -2.86%-2.51% | -1.67%-3.57% |

因此，若只看当前注册历史数据和 duration proxy 回测，`partial_expanding`
优于原始水平回归，也优于 `partial_rolling_40q` 的综合误差表现。它是当前
中债 SAA 生产模型的主推荐配置；`partial_rolling_40q` 可以作为更强调近期
状态的备选诊断。

滚动 horizon 聚合显示，收益率误差会在多季度复利后继续累积：

| Variant | Horizon | Windows | Mean Abs Cumulative Error | Max Abs Cumulative Error | Mean Abs Annualized Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `expanding_window` | 1Y | 53 | 5.53% | 12.80% | 5.53% |
| `expanding_window` | 3Y | 45 | 12.94% | 22.78% | 4.12% |
| `expanding_window` | 5Y | 37 | 18.92% | 36.50% | 3.54% |
| `rolling_40q` | 1Y | 53 | 5.16% | 14.32% | 5.16% |
| `rolling_40q` | 3Y | 45 | 13.05% | 22.67% | 4.08% |
| `rolling_40q` | 5Y | 37 | 19.96% | 29.85% | 3.53% |
| `rolling_40q_ffill` | 1Y | 54 | 5.09% | 14.32% | 5.09% |
| `rolling_40q_ffill` | 3Y | 46 | 13.06% | 22.67% | 4.09% |
| `rolling_40q_ffill` | 5Y | 38 | 20.07% | 29.85% | 3.56% |
| `partial_expanding` | 1Y | 53 | 2.64% | 7.36% | 2.64% |
| `partial_expanding` | 3Y | 45 | 5.12% | 9.72% | 1.59% |
| `partial_expanding` | 5Y | 37 | 7.77% | 15.26% | 1.36% |
| `partial_rolling_40q` | 1Y | 53 | 3.00% | 7.68% | 3.00% |
| `partial_rolling_40q` | 3Y | 45 | 6.66% | 11.90% | 2.07% |
| `partial_rolling_40q` | 5Y | 37 | 9.74% | 17.22% | 1.69% |

解释上要保守：这些 horizon 结果是逐季条件预测序列的滚动复利，不是站在某个
历史时点一次性预测未来 1Y / 3Y / 5Y 的完整路径。代码输出
`horizon_backtest_mode="rolling_conditional_quarter_sequence"` 来标记这一点。

## 后续优化

1. 从已注册的中债输入/历史数据重新估计不同期限国债和信用债系数。
2. 增加期限结构配置，例如 2Y / 5Y / 10Y 国债和 AAA / AA+ 信用债。
3. 用收益率曲线生成 carry 和 roll-down，而不是当前的 carry proxy 和零 roll-down。
4. 输出分期限、分评级的中债收益预测，再汇总为配置资产“中债”的组合收益。
5. 若项目数据中补入真实中债总回报指数，替换当前的久期近似 proxy 回测。
