# 预测追加计算后的实际改善

这是独立加入的收益路由流程，学生、专家、收益估计和调用后输出规则都有明确边界。当前实现可运行 Nepal → 能登/凯库拉少标签开发实验，并单独运行不读取标签的推理。

## 已实现的定义

默认学生为仅用 Nepal 31,329 个优化样本训练的静态逻辑回归（12 个协变量）；专家为现有 Nepal 参数辅助 Transformer 第 13 轮最佳快照，追加计算包括冻结 PINN、波形编码和融合分类。这是轻量学生基线，没有把它称作蒸馏学生。专家选择依据是已有源域快照，不随目标成绩选择。

调用后默认以专家概率替换选中位置的学生概率。`after_call` 也支持预先固定的凸组合，训练损失差与部署必须使用相同权重。更改专家、学生或权重后必须重新生成收益监督并训练估计器。

`observed_gain = loss(y, student) - loss(y, after_call)`。支持 Brier 和截断概率的逐点对数损失，保留负值；AUC 只在整体评价中使用。默认配置使用 Brier。

`GainRouter.plan` 不接受标签、专家概率或 PINN 输出。它只使用学生概率/熵、静态变量、相对 Nepal 优化分布的偏移、台站距离及其缺失指示、共享波形比例、邻域学生均值/离散程度及距离。邻域使用同一未标记开发地图的学生预测，是明确声明的无标签跨位置上下文。

## 稀疏观测与事件偏移

- 冻结基模型完全在 Nepal 训练，目标事件本身就是基模型的留出事件，因此目标损失差不来自基模型的训练样本。
- 每个事件在既定适配池均匀无放回取 200/500 个标签，固定种子 42/43/44，预算嵌套，不按类别或结果重抽。
- 收益估计器采用小型 ExtraTrees 回归。4 组空间交叉拟合按完整 10 km 块隔离，并排除验证块矩形外 1 km 内的训练点。最终收益模型在全部指定预算上拟合；交叉拟合残差用于校正。
- 保守分数减去空间块平均过预测误差的 80% 分位数，并在廉价特征远离标记样本支持范围时衰减正收益。该启发式不提供新事件上的覆盖率或正收益保证。
- `other_event_gain` 用另一事件的收益模型直接预测当前事件；`transfer_guarded` 在其预测上学习本地残差，再按有效空间块数收缩。本地及另一事件的标签费用分别记载。前者也不能叫做纯 Nepal 零目标标签方法。

## 共享成本与跨位置影响

每组对应一个真实波形 bank 记录，成本为：

```
选中行的逐行成本之和 + 每个新开启波形组的一次编码成本
```

先扣除每行 `lambda * row_cost`，再判断该组总收益是否足以覆盖一次共享编码成本。因此单点不值得调用，也可能整组值得调用。没有绑定预算时，规划器求解该可分组目标；存在预算上限时，按组的净收益/成本贪心是启发式，不保证背包最优。已缓存组可用 `warm_groups` 指定，执行缓存必须与该声明一致。

`LazyWaveformExpert` 在计划完成后只运行选中位置的 PINN/融合预测，只编码被选中且尚未缓存的波形。共享计算改变其他位置后续调用的边际成本；本版本不把一次专家输出传播到其他位置。若今后增加空间残差传播，必须为整个受影响位置集合重新构造动作级损失差，并处理重叠效应，不能继续直接相加现有单点收益。

成本由离线 CPU/GPU 标定估计，单位为毫秒。开发标定、监督生成、部署学生/路由开销和专家实测时间分别记录；预算约束适用于专家成本代理，不承诺实际墙钟不超时。路由本身有开销，尤其邻域构造和支持距离查询，不能把少量调用比例直接当作端到端加速。

## 运行

在 `D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main` 中：

```powershell
& 'D:\code\new-real\.venv\Scripts\python.exe' -u -X utf8 tools/run_computation_gain.py --config params/computation_gain_20260921.json
& 'D:\code\new-real\.venv\Scripts\python.exe' -X utf8 tools/verify_computation_gain.py --output results/computation_gain_20260921
```

结果已存在时训练入口拒绝覆盖；复制配置并更换 `output_dir` 才能重跑。配置和模型/数据/划分哈希保存在 `protocol.json`，可重新加载的学生在 `student.npz`，收益模型在 `fits/<event>/n<budget>_s<seed>/local.joblib`。仅加载本地受信任的 joblib 模型。

部署入口从同一锁定开发地图重新构造廉价特征，先保存 `plan_before_expert.npz`，再按需加载专家；不读取任何标签文件、离线专家概率或全域物理参数：

```powershell
& 'D:\code\new-real\.venv\Scripts\python.exe' -X utf8 tools/predict_computation_gain.py --event noto --output results/computation_gain_20260921/deployment/noto
& 'D:\code\new-real\.venv\Scripts\python.exe' -X utf8 tools/predict_computation_gain.py --event 'Kaikōura' --output results/computation_gain_20260921/deployment/Kaikōura
```

任意新地图可直接使用 `src.gain_router.GainRouter`：提供静态变量、米制投影坐标、波形组和台站距离，得到学生输出与调用计划，再通过 `execute_plan` 接入真实的专家回调。新地图的模型、特征顺序、损失定义、调用后规则和成本单位须与训练契约一致；成本应在部署硬件上重新标定。

## 当前证据

完整判断见 [实施结果](results/computation_gain_20260921/实施结果.md)，原始主实验见 [报告](results/computation_gain_20260921/报告.md)。同标签预算下，还补充了学生误差回归（逐行排名与相同共享成本规划器）以及静态学生适配，避免把新增标签的价值误判成收益估计独有的价值。复现补充对照使用 `python tools/check_gain_controls.py`，汇总及绘图使用 `python tools/summarize_computation_gain.py`。

内部空间验证曾在此前研究中被使用，本次是探索性开发证据；最终保留区没有预测或评分。三次抽样的 SD 使用 ddof=1，不能当作事件泛化置信区间。

Brier用于构造逐点收益监督，并不是唯一的滑坡预测评价指标。完整的AUC、F1、ACC、Precision、Recall、FPR、Balanced ACC和AP见[分类指标与结论修正](results/computation_gain_20260921/classification_metrics_500.md)，可用 `python tools/report_gain_prediction_quality.py` 从保存预测重新生成。能登静态适配的Brier/AUC/ACC较好，但固定0.5阈值下F1/Recall较差，因此不能笼统称其全面更优。

测试覆盖损失差、实际使用规则、空间缓冲、共享成本、预算和部署前后因果顺序。独立验证重新计算每个已保存政策的 Brier、log loss、AUC、AP、F1、调用成本和空间边界。

调用收益/代价的形式属于已有代价敏感调用研究背景，参见 [Mozannar & Sontag, 2020](https://proceedings.mlr.press/v119/mozannar20b.html)。稀疏观测、偏移校正与共享计算是这里可验证的研究方向；当前代码与开发成绩不构成新颖性证明。
