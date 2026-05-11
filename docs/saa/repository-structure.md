# Repository Structure

本仓库从完整 TAA 链条中拆出 SAA 框架，原则是“代码、文档、测试、数据边界”
清晰分层。

## What Belongs Here

- `src/saa/`：SAA 框架代码。
- `tests/saa/`：SAA 的单元测试、回归测试和数据边界测试。
- `docs/saa/`：SAA 设计说明、数据契约、资产模型说明和 reviewer 准则。
- `data/raw/`：登记为 SAA history/model input 的原始数据快照。
- `data/processed/`：登记为 SAA history/scenario input 的处理后数据快照。
- `output/fixed_income/China_bond/`：中债 TAA reference 小表，只用于对照。

## What Does Not Belong Here

- 完整 TAA App。
- 全量 TAA 输出目录。
- 临时检查脚本。
- Notebook 缓存、`__pycache__`、`.DS_Store`。
- 未登记的 processed 预测结果。

## Current Core Files

- `src/saa/estimation/data_sources.py`：SAA 数据边界和登记表。
- `src/saa/estimation/china_bond.py`：中债参数估计和端到端入口。
- `src/saa/models/china_bond.py`：中债收益率路径和总回报模型。
- `src/saa/backtesting/china_bond.py`：中债收益率/总回报 proxy 回测。
- `src/saa/validation/china_bond.py`：现实性检查和 TAA reference 对照。
- `src/saa/returns.py`：季度收益向 1Y / 3Y / 5Y 的聚合。

## Maintenance Rule

新增资产或新数据源时，需要同步更新：

1. `src/saa/estimation/data_sources.py`
2. `docs/saa/data-contract.md`
3. 对应资产的框架说明文档
4. `tests/saa/` 下的边界测试和模型测试
