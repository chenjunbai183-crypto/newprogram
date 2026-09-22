# 冻结模型的跨事件评估

入口：`tools/run_cross_event_evaluation.py`。配置：`params/cross_event_frozen_20260915.json`。
已完成结果：`results/cross_event_frozen_20260915/实验报告.md`。

本脚本复用已经训练的 Nepal 原始 Transformer、参数辅助 Transformer、数值特征 PINN。
使用已有 `Dataset` 的 Noto / Kaikōura 索引波形，不展开重复大数组，不创建优化器，不重新训练或拟合预处理。
目标代理参数由冻结 Nepal PINN 现场生成，按 phi（rad）、c/t（kPa/m）的原顺序输入辅助版。

## 运行

在本项目目录用现有环境执行：

```powershell
D:\python\python.exe -u -X utf8 tools/run_cross_event_evaluation.py --prepare-only
D:\python\python.exe -u -X utf8 tools/run_cross_event_evaluation.py
D:\python\python.exe -u -X utf8 tools/summarize_cross_event_evaluation.py
D:\python\python.exe -u -X utf8 -m unittest discover -s tests -p test_cross_event.py -v
```

依赖已有项目环境的 PyTorch、NumPy、SciPy、scikit-learn，以及 pandas、pyproj、matplotlib。
PINN 从同一工作区的 `../../MLP-PINN` 加载。测试使用标准库 unittest，不需要 pytest。
正式配置使用 CUDA；若机器没有 CUDA，可在独立配置和输出目录使用 CPU。

## 固定协议

- 两个目标事件均按北侧完整 10 km 块保留至少 20% 样本，边界外增加 1 km 缓冲；只用位置和数量，不使用标签。
- 第一次运行写入 `spatial_split_lock.json` 与 `splits/*.csv`，后续拒绝篡改已有划分。
- 只评估 development；final_holdout 与 buffer 不预测、不计分。
- 沿用源域 `p > 0.5`，等于 0.5 时判为负类；无目标标签选阈值。
- Transformer 静态分支沿用实际 bundle 训练输入，不根据旧 `normalize` 字段新增变换。PINN 标准化及辅助参数标准化全部取自 source checkpoint。
- 所有模型 `eval()` 且 `requires_grad=False`，前后校验权重和 BatchNorm 缓冲哈希。
- 同一事件两个模型使用同一 ID、行序、标签；参数生成不接收标签。
- 共享台站波形每个模型各编码一次，并和原始完整 forward 校验数值等价。

## 输出和复用

结果目录包含逐样本 CSV/NPZ（含 logits、概率、标签、空间块、phi、c/t）、指标 CSV/JSON、
模型/代码/数据哈希、源域泄漏核查、输入差异诊断、空间划分与 ROC/PR 曲线。
仅重新汇总指标或画图时运行 `summarize_cross_event_evaluation.py`，无需再跑模型。

本轮结果是空间开发区诊断；源数据物理口径尚有未核实项，详情见报告。
若设计后续适配方法，应复用已经锁定的最终保留区。
