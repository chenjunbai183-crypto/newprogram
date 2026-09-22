# 实验工具入口

代码提供参数反演与波形专家、静态学生、计算收益估计以及共享波形成本下的调用规划。实验结果需由使用者在准备好本地输入后生成。

| 功能 | 入口 |
| --- | --- |
| 基础分类训练 | `python -m src train` |
| 成对反演与分类训练 | `python -m src.parameter_system` |
| 空间划分与目标适配 | `tools/setup_repartition_transfer.py`、`tools/train_repartition_transfer.py` |
| 收益路由与成本校准 | `tools/run_original_student_gain.py`、`tools/run_cost_calibrated_gain.py` |
| 一次查询集选择 | `tools/run_one_shot_gain.py` |
| 对照与消融 | `tools/run_paper_baselines.py`、`tools/run_paper_ablations.py` |
| 路由与无参数对照 | `tools/run_paper_routing.py`、`tools/run_paper_no_proxy.py` |

历史配置保留算法超参数和相对输入/输出位置。先准备对应源模型、学生模型、空间划分、开发集预测与成本记录，再运行依赖这些产物的工具；本仓库不包含这些文件。

划分、阈值、预算、随机种子和超参数选择规则应在评价前确定。最终测试标签仅用于评分。成本分析应区分训练、数据准备、收益查询、路由拟合与部署推理，避免将调用比例直接视为运行时间。
