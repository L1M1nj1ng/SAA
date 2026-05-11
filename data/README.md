# Data Boundary

本目录只保留 SAA 框架当前登记的数据源快照，用于估计、回测和可追溯验证。

数据是否可以进入 SAA 估计链，以 `src/saa/estimation/data_sources.py` 为准。
文件名中包含 `TAA` 不等于 TAA 输出；例如中债 `TAA债券预测输入_clean.xlsx`
是历史输入清洗表，允许作为 SAA history source。

生成型预测结果、回归系数和最终报表默认不应放入 `data/`。如果某个 TAA 输出
只作为 benchmark 使用，应放在 `output/` 并登记为 reference，而不是作为
核心估计输入。
