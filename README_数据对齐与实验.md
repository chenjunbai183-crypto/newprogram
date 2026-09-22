# 新数据已同步，可以开始实验

数据版本：`qgis-static-aligned-20260915`。当前使用 `D:/code/newprogram/Dataset`，按用户确认的现有 Nepal 数值和可获得的 QGIS 补齐结果进行实验。

**最新评价状态（2026-09-21）：最终保留区已经按用户明确要求启用。** 已用本轮重新训练的目标域模型完成能登 12,445 行、凯库拉 16,247 行的冻结预测与计分，排除损害、结构化和迭代主动路由。见[最终保留区实验报告](TransformerLandslide-main/TransformerLandslide-main/results/final_holdout_gain_20260921/run01/最终保留区实验报告.md)及[内部验证与最终保留区对比表](TransformerLandslide-main/TransformerLandslide-main/results/final_holdout_gain_20260921/run01/internal_vs_final.csv)。凯库拉 30%/40% one-shot 保留 98.76%/97.55% 的 Brier 改善；能登完整监督均值路由也差于静态学生，跨两地维持原结果的主张不成立。本文下方“最终保留区未访问”的内容是相应历史实验完成时的状态，不代表当前状态。保留区标签只参与最终评分，没有用于重训、选样或调参。

## 当前数据

| 地区 | 样本数 | 静态特征 | 波形实际存储 | 本次处理 |
|---|---:|---|---|---|
| Nepal | 49,730 | `[49730, 12]` float32 | 原始 `[49730, 3, 6513]` | 四个数据文件及地区元数据保持原样 |
| 能登 noto | 53,655 | `[53655, 12]` float32 | 7 条波形＋53,655 个索引 | 已导入 QGIS 补齐结果 |
| 新西兰 Kaikōura | 81,006 | `[81006, 12]` float32 | 6 条波形＋81,006 个索引 | 已导入 QGIS 补齐结果 |

两地实际导入的数组，与 `D:/code/new-real/Dataset/qgis_nepal_alignment/output/20260915T101710710098Z_compute` 中对应的 `covars_nepal_candidate.npy` 文件 SHA-256 完全相同。导入前逐行用 `unit_id` 匹配，并核对全部样本身份字段、标签和波形来源；实际无需重排行序。

更新了 `Est_m`、`Nrt_m`、`Slp_m`、`Prc_m`、`Sand_m`、`Silt_m`、`Clay_m` 七列：

- 东向性、北向性、坡度：原导数定义下的相交面积均值。
- 降水：CHIRPS v2.0 Final，UTC 主震日前回溯三个日历月；能登 2023-10-01 至 2023-12-31，新西兰 2016-08-13 至 2016-11-12，各 92 个完整日。
- 砂、粉、黏粒：SoilGrids 0–200 cm，六层厚度加权，g/kg。

`HC_m`、`VC_m`、`NDVI_m`、`PGA_Usgs`、`Bdod_m` 五列逐字节保留。`Bdod_m` 仍为 0–30 cm、cg/cm³。共享波形库、`waveform_index.npy`、标签、样本索引及样本数量均保持原样。

当前 Transformer 工程 `data_interfaces/noto/pinn_features.csv` 和 `data_interfaces/Kaikōura/pinn_features.csv` 已同步更新。三个地区的 `sample_ids.npy` 保持不变，`dataset_binding.json` 和文件校验记录已刷新。

## 验证结果

- 三地全部 **184,391 行 × 12 列**均为有限值；模型特征表与 NPY 全量逐值、逐位匹配。
- 更新前后完整读取并核对数据包 SHA-256，包括 Nepal 大波形文件；波形、索引、标签及样本表全部保持一致。
- 逐样本核对两地的波形索引与 `waveform_record_id`，全部通过。
- 在新目录的实际代码上，三地各抽取 80 个样本，完成 **1 轮参数反演＋1 轮基线 Transformer＋1 轮参数辅助 Transformer**。三地的预测均有限，同一地区两模型的测试 ID 和标签相同。
- 实际输入为每批 `[B,6513,3]` 波形及 `[B,12]` 静态特征；波形按索引逐批读取。

这些小规模运行只验证数据和代码能接通，不能作为正式实验成绩。测试文件放在 `data_alignment/20260915T104627957458Z/smoke/`。

## 使用新配置运行

实际 Transformer 工程有两层同名目录：

`D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main`

新增配置位于该工程 `params/datasets_aligned_20260915/`，分别提供三个地区的 `baseline`、`assisted` 和 `system` 配置。学习率、模型结构和原训练设置沿用现有配置；输出位置改为 `checkpoints/dataset_system_aligned_20260915/<地区>/`。

当前三地均提供 12 个数值字段，没有 GLG 岩性列。新增 `system` 配置明确启用代码已有的 `include_lithology=false` 数值模式，反演网络输入为 12 维。它会从当前输入重新拟合标准化和反演参数。

### PowerShell 环境

下面的 Python 环境已经通过本次 GPU 运行验证。`PYTHONPATH` 让反演模块使用 **newprogram 内的新代码**。

```powershell
Set-Location -LiteralPath 'D:\code\newprogram\TransformerLandslide-main\TransformerLandslide-main'
$experimentPython = 'D:\code\new-real\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'D:\code\newprogram\MLP-PINN'
```

### 单独训练基线 Transformer

例如能登：

```powershell
& $experimentPython -X utf8 -m src train --params 'params/datasets_aligned_20260915/noto_baseline.json' --device auto
```

将配置名换成 `Nepal_baseline.json` 或 `Kaikōura_baseline.json` 即可选择另外两地。

### 参数反演＋基线/辅助 Transformer 成对实验

例如能登：

```powershell
& $experimentPython -X utf8 -m src.parameter_system --config 'params/datasets_aligned_20260915/noto_system.json' --device auto
```

将配置名换成 `Nepal_system.json` 或 `Kaikōura_system.json` 即可选择另外两地。此入口先生成本版本的 `physical_parameters.npz`，再训练两种 Transformer。`assisted` 配置用于已有本版本反演参数后的单独辅助模型训练。

上述按地区重新训练配置的正式实验尚未启动。更新数据后的冻结 Nepal 跨事件评估已完成，见下文。旧数据上的结果仍对应旧数据版本。

## 更新数据后的泛化迁移结果（2026-09-15）

已复用 `checkpoints/nepal_comparison_20260914` 的 Nepal 原始 Transformer、参数辅助 Transformer 和 PINN，在更新后的能登、新西兰数据上完成四组冻结推理。沿用上轮锁定空间开发区及 `p > 0.5` 阈值；按要求跳过独立数据检查，训练更新次数为 0。

| 目标事件 | 模型 | 开发区样本数 | ROC-AUC | AP | F1 | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 能登 | 原始 Transformer | 40,132 | 0.450562 | 0.316525 | 0.025806 | 0.016912 |
| 能登 | 参数辅助 Transformer | 40,132 | 0.400292 | 0.375839 | 0.000000 | 0.000000 |
| 新西兰 | 原始 Transformer | 64,132 | 0.290216 | 0.256370 | 0.016272 | 0.008856 |
| 新西兰 | 参数辅助 Transformer | 64,132 | 0.730238 | 0.577616 | 0.000000 | 0.000000 |

新西兰辅助模型 AUC 较更新前的 0.414869 提升至 0.730238；两地辅助模型在固定阈值下仍全部预测为负类。四组实验输出独立重算通过，最终保留区和缓冲区继续保留。

完整报告、逐样本预测、曲线及更新前后对比位于 [跨事件实验报告](TransformerLandslide-main/TransformerLandslide-main/results/cross_event_aligned_20260915/实验报告.md)。复现入口为该工程 `tools/run_aligned_cross_event_evaluation.py`，配置为 `params/cross_event_aligned_20260915.json`。

## 小规模目标域适配结果（2026-09-15）

已在 `qgis-static-aligned-20260915` 版本完成下一轮小规模适配：新西兰偏置/阈值，两地冻结融合特征线性头及12静态变量逻辑回归。训练预算200/500，随机种子42、43、44。源Transformer、静态编码器、PINN及源标准化状态均未更新。

内部验证在原开发区中按完整10 km空间块划出，另设1 km缓冲。能登内部验证11,890行，新西兰17,374行；所有方法共用同一验证区和相同训练样本。200/500是每个适配器训练标签数，评价标签另记，额外选择标签为0。原最终保留区继续保留。

500标签的主要结果如下，数值为3次标签抽样均值±样本标准差（ddof=1），不是三折交叉验证。

|事件|方法|ROC-AUC|F1|
|---|---|---:|---:|
|新西兰|辅助模型＋训练样本F1阈值|0.7295±0.0000|0.7738±0.0085|
|新西兰|辅助融合特征线性头|0.7574±0.0261|0.7479±0.0205|
|新西兰|12静态变量逻辑回归|0.8836±0.0043|0.8472±0.0082|
|能登|原始融合特征线性头|0.7180±0.0135|0.6555±0.0189|
|能登|辅助融合特征线性头|0.7063±0.0178|0.6133±0.0381|
|能登|12静态变量逻辑回归|0.7697±0.0030|0.4189±0.0320|

同验证区的全预测正类F1为新西兰0.7447、能登0.5980；需同时查看Precision、Recall、FPR及Balanced accuracy。当前版本能登辅助模型组内加权AUC为0.7470，组间AUC为0.3095，提示不能仅凭整体AUC 0.4003判断特征不可用。

结果已独立核对。详见[结果解读](TransformerLandslide-main/TransformerLandslide-main/results/target_adaptation_aligned_20260915/结果解读.md)、[完整实验报告](TransformerLandslide-main/TransformerLandslide-main/results/target_adaptation_aligned_20260915/实验报告.md)和[核对记录](TransformerLandslide-main/TransformerLandslide-main/results/target_adaptation_aligned_20260915/verification.json)。

轻量适配复现入口（在上述实际Transformer工程目录执行）：

```powershell
& 'D:\code\new-real\.venv\Scripts\python.exe' -u -X utf8 tools/run_target_adaptation.py --config params/target_adaptation_aligned_20260915.json
& 'D:\code\new-real\.venv\Scripts\python.exe' -u -X utf8 tools/verify_target_adaptation.py
```

## 文件和追溯

当前新增主线（2026-09-21）：[一次性共享成本代表性收益获取](TransformerLandslide-main/TransformerLandslide-main/ONE_SHOT_GAIN_PROFILING.md)。原均值路由的25维特征、收益森林规格和部署规划器保持不变；在任何专家答案读取之前，根据廉价表示、学生概率/OOD、空间块和共享费用一次确定查询集。入口为 `tools/run_one_shot_gain.py`；完整4折、3查询种子及消融结果位于 `results/one_shot_gain_20260921/full_run01/`。

本轮质量、消融与真实计时均已完成并核验，见[一次性获取本轮结论](TransformerLandslide-main/TransformerLandslide-main/results/one_shot_gain_20260921/full_run01/本轮结论.md)。30%成本预算下，能登/凯库拉分别保留103.48%/97.49%的完整均值路由Brier改善，选择器四折合计62.40/89.32 ms；种子42真实构建组件时间分别下降53.63%/55.63%。但完整覆盖组合尚未优于仅表示覆盖等全部消融，能登多次部署仍可能抵消构建节省。完整监督端点逐点复现，最终保留区未访问。

随后已按用户确认完成[两目标地区完整重训与对比](TransformerLandslide-main/TransformerLandslide-main/results/full_transfer_oneshot_20260921/run01/完整重跑对比报告.md)：两地各100轮反演、20轮专家适配、20轮静态学生训练，并重建全部收益获取对照。固定原种子、空间划分和成本策略后，872份查询集及收益预测/调用/输出均逐点复现；72个真实计时条件通过核验。30%预算下本轮路由构建减少53.02%/56.45%，但共同的基模型训练分别约774/1255秒，不能将局部构建节省称为整个训练流程同等加速。方法和命令见[完整重跑说明](TransformerLandslide-main/TransformerLandslide-main/FULL_TRANSFER_REPLICATION.md)。该结果验证固定设置可重复，不增加独立训练种子或最终留出区证据。

上一轮[迭代式主动收益获取](TransformerLandslide-main/TransformerLandslide-main/ACTIVE_GAIN_ACQUISITION.md)停止作为新增主方法，只保留冻结对照与原代码计时复测；不再调整bootstrap或决策不稳定性算法。

损害路由、调用后仲裁及[结构化路由](TransformerLandslide-main/TransformerLandslide-main/STRUCTURED_ROUTING.md)均已退出新增主线，历史代码、配置和结果仅保留追溯。

主动获取完整实验和真实组件基准均已核验，见[首轮结论](TransformerLandslide-main/TransformerLandslide-main/results/active_gain_20260921/full_run01/首轮结论.md)与[全部预算对照](TransformerLandslide-main/TransformerLandslide-main/results/active_gain_20260921/full_run01/实验报告.md)。40%专家profiling成本下，能登/凯库拉平均保留104.63%/99.59%的完整路由Brier改善；但随机/普通AL在部分操作点更强，且凯库拉主动控制器显著增加构建时间，尚未形成两地一致的总效率优势。

新模块首轮两地4折真实执行及独立核验已完成，见[首轮结论](TransformerLandslide-main/TransformerLandslide-main/results/structured_routing_20260921/full_execute_run01/首轮结论.md)和[全部对照](TransformerLandslide-main/TransformerLandslide-main/results/structured_routing_20260921/full_execute_run01/实验报告.md)。当前固定配置尚未支持替代原均值路由：能登排序略升但成本增加，凯库拉排序与成本均未改善；消融未显示完整结构稳定占优。

新增按需专家调用流程（2026-09-21）见 [追加计算收益路由说明](TransformerLandslide-main/TransformerLandslide-main/COMPUTATION_GAIN.md) 和 [实施结果与公平对照](TransformerLandslide-main/TransformerLandslide-main/results/computation_gain_20260921/实施结果.md)。已实现真实损失差监督、空间隔离校正、共享波形成本和无标签部署入口；静态适配的Brier较低，但能登的F1/Recall较差，须按[完整分类指标](TransformerLandslide-main/TransformerLandslide-main/results/computation_gain_20260921/classification_metrics_500.md)判断取舍，不能仅按Brier判定方法总体优劣。

- 数据定义与校验：`Dataset/README.md`、`Dataset/metadata.json`、`Dataset/SHA256SUMS.txt`。
- 同步脚本：`data_alignment/sync_qgis_static.py`；默认只读校验，`--apply` 执行带备份的同步；当前版本已安装，无需再次执行 `--apply`。
- 独立验证：`data_alignment/verify_aligned_inputs.py`；加 `--data-only` 只检查数据，不运行测试训练。
- 全部对齐记录：`data_alignment/20260915T104627957458Z/alignment_report.json`。
- 代码接通检查：`data_alignment/20260915T104627957458Z/integration_verification.json`。
- 原文件备份：`data_alignment/20260915T104627957458Z/backup/`，约 39.8 MiB，只备份被修改的小文件。
- QGIS 来源记录：同一目录下的 `source_provenance/`。

如需回退静态数据，应同时恢复备份中的 Dataset 文件和两地 `pinn_features.csv`、绑定及校验记录，以保持两种输入接口一致。
