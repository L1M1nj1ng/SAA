# SAA 资产配置预测框架

本仓库是从现有 TAA 项目中独立出来的 SAA（Strategic Asset Allocation）
预测框架。目标是保留既有资产范围和变量线索，但把 SAA 做成一套可解释、
可维护、可追溯的独立框架。

## 当前状态

- 资产范围：A股、港股、中债、黄金、股权、地产、REITs。
- 预测频率：季度。
- 目标期限：1Y / 3Y / 5Y，对应 4 / 12 / 20 个连续季度。
- 当前重点资产：中债。
- 当前中债主模型：`partial_adjustment`，即“宏观均衡收益率 + 部分调整”。
- TAA 输出只可作为 reference/benchmark，不进入 SAA 核心估计链。

## 仓库结构

```text
SAA/
├── src/saa/                  # SAA 框架代码
│   ├── models/               # 资产模型与模型注册
│   ├── estimation/           # 参数估计与数据源边界
│   ├── backtesting/          # 历史回测
│   ├── validation/           # 现实性检查与 TAA reference 对照
│   ├── assumptions/          # 长期锚和均值回归路径
│   ├── pipeline.py           # 统一预测管线
│   └── returns.py            # 季度收益聚合
├── tests/saa/                # SAA 单元测试和回归测试
├── docs/saa/                 # 框架文档、数据边界和模型说明
├── data/                     # 已登记的 SAA 输入/历史数据快照
└── output/fixed_income/...   # 中债 TAA reference，小表，仅用于对照
```

详细目录说明见 `docs/saa/repository-structure.md`。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest tests/saa -q
```

列出当前登记的 SAA 模型：

```bash
python -m src.saa.run_saa --list-models
```

## 中债 SAA 主线

中债当前正式入口：

```python
from src.saa.estimation.china_bond import (
    PARTIAL_ADJUSTMENT_MODEL,
    run_estimated_china_bond_saa,
)

result = run_estimated_china_bond_saa(
    context,
    estimation_source_path="data/processed/fixed_income/China_bond/TAA债券预测输入_clean.xlsx",
    sheet_name="Sheet1",
    target_column="中债国债到期收益率:10年",
    model_type=PARTIAL_ADJUSTMENT_MODEL,
)
```

核心逻辑：

```text
政策利率、通胀预期、实际 GDP 增速
        ↓
宏观均衡收益率
        ↓
收益率部分调整递推
        ↓
久期、票息、roll-down 转换为季度总回报
        ↓
聚合为 1Y / 3Y / 5Y SAA 结果
```

如果请求 3Y / 5Y，输入情景必须分别提供至少 12 / 20 个连续季度；系统会拒绝用
4 个季度输入静默生成不完整结果。

## 数据边界

SAA 估计只允许使用 `docs/saa/data-contract.md` 和
`src/saa/estimation/data_sources.py` 中登记的数据源。

允许：

- `data/raw/**`
- `data/processed/**` 中已登记的 input/history/scenario input

不允许作为核心估计输入：

- `output/**`
- TAA 回归系数表
- TAA 最终预测结果表
- 未登记的 processed 预测产物

本仓库保留两个中债 TAA reference 小表，仅用于 benchmark 和差异归因：

- `output/fixed_income/China_bond/TAA债券预测结果_回归系数_2026.xlsx`
- `output/fixed_income/China_bond/TAA债券预测结果_所有情景_2026.xlsx`

## 验证

当前通过的主要验证命令：

```bash
python -m pytest tests/saa -q
python -m py_compile src/saa/models/china_bond.py src/saa/estimation/china_bond.py src/saa/backtesting/china_bond.py src/saa/returns.py
```

最近一次验证结果：`77 passed`。
