# 双分支融合确认与新 Dataset 接入

模型采用“波形 Transformer 编码 + 静态参数 MLP 编码 → 特征拼接 → 最终 MLP → Sigmoid”的结构。两个反演参数加入静态分支。Transformer 的注意力编码器只处理波形。

```mermaid
flowchart LR
    W["三分量波形数值序列"] --> T["Transformer 编码器"]
    T --> P["池化后的波形特征"]
    X["原有 12 项数值参数"] --> S["静态参数 MLP"]
    I["冻结的 MLP-PINN"] --> G["φ、c/t"]
    G --> S
    S --> H["静态参数特征"]
    P --> C["特征拼接"]
    H --> C
    C --> M["最终融合 MLP"]
    M --> A["Sigmoid"]
    A --> O["滑坡概率"]
```

“Transformer 训好的结果”在此指波形特征向量。主预测系统的 Transformer、静态 MLP 和融合 MLP 使用同一个最终分类损失联合训练；PINN 单独完成反演后冻结。前向输出 logits，推理时转成概率。无需把波形绘成图片。

这个融合位置与论文方法节一致：[Full seismic waveform analysis combined with transformer neural networks improves coseismic landslide prediction](https://www.nature.com/articles/s43247-024-01243-8)。原有代码本来就按这个顺序计算，本次没有重排模型层或把参数加入注意力。此前说明中“Transformer 输出概率”指整个组合模型，现将各分支和最终 MLP 明确区分。

代码对应关系：

| 环节 | 代码 |
| --- | --- |
| 波形编码 | `src/transformermodel.py` 中 `self.encoders`，输入仅 `waveform` |
| 静态分支 | `src/parameter_features.py` 拼接原参数与冻结 φ、c/t；父类的 `const_tower`、`const_output` 编码 |
| 特征融合 | `src/transformermodel.py` 中 `torch.cat((x, y), dim=1)` |
| 最终概率 | `self.mlp`、`self.classifier` 和推理时的 sigmoid |

融合回归测试通过 hooks 直接记录了编码器、静态分支和最终 MLP 的实际输入。固定波形而改变静态参数或反演参数时，编码器特征逐元素不变；最终 MLP 的输入等于两分支特征的拼接。

## 数据接入结果

源目录：`D:\code\newprogram\Dataset`。原文件保持不变，所有派生接口写入本项目的 `data_interfaces/`。

| 地区 | 样本数 | 波形存储 | 新基线静态输入 | 辅助版静态输入 |
| --- | ---: | --- | ---: | ---: |
| Nepal | 49,730 | 逐样本波形，内存映射读取 | 12 | 12 + 2 |
| noto | 53,655 | 7 条波形库 + 样本索引 | 12 | 12 + 2 |
| Kaikōura | 81,006 | 6 条波形库 + 样本索引 | 12 | 12 + 2 |

合计 184,391 行。已核对 12 项数值特征全部有限、标签为 0/1、CSV 样本数量与数组一致、`array_row_index` 连续、`unit_id` 地区内唯一。统一 ID 使用 `地区:unit_id`，保留原样本行序。

按清单完整读取并校验了 17 个数据和说明文件的 SHA256，全部匹配，见 [dataset_hash_validation.json](data_interfaces/dataset_hash_validation.json)。这验证当前文件与交付清单相同，不替代数据科学来源审核。

新数据基线明确使用数据包已有的 12 个数值特征。历史 5 参数配置、原始模型核心源码和 6 个 Notebook 均保留，不将新数据的 12 列强行当作原来的 5 列。两个版本只在是否追加 φ、c/t 上区别，默认训练设置和样本划分一致。12 参数基线和辅助版分别有 942,317、942,381 个可训练参数。

新接口在 Dataset 的 `__getitem__` 中按样本查波形库，再仅对当前批次转换为 float32/NTC。没有展开 noto、Kaikōura 的全量重复波形，也没有把 Nepal 的 7.77 GB 波形文件全部复制入训练内存。训练复用原有 `_run_epoch`、损失、优化器与学习率调度；测试确认小型同数据下与原数组训练器的全部权重及历史记录逐元素一致。

## 运行

准备接口的命令已执行：

```powershell
cd D:\code\newprogram\TransformerLandslide-main\TransformerLandslide-main
python tools/prepare_dataset_bundle.py --verify-hashes
```

生成每个地区的 `sample_ids.npy`、`pinn_features.csv` 以及独立配置：

- `params/datasets/Nepal_baseline.json`、`Nepal_assisted.json`、`Nepal_system.json`
- `params/datasets/noto_baseline.json`、`noto_assisted.json`、`noto_system.json`
- `params/datasets/Kaikōura_baseline.json`、`Kaikōura_assisted.json`、`Kaikōura_system.json`

原始无反演参数基线可直接训练：

```powershell
python -m src train --params params/datasets/Nepal_baseline.json --device auto
python -m src evaluate --params params/datasets/Nepal_baseline.json --checkpoint checkpoints/dataset_system/Nepal/baseline/best.pt --output results/nepal_baseline_test.json
```

其他地区替换对应配置。训练、预测、评估与解释均支持按批读取。预测的 `--split all` 读取该地区全部样本；测试评估使用 checkpoint 保存的测试行。解释结果按批写入磁盘，仍可能形成较大的逐时间步归因文件。

`dataprepinargs.sample_rows` 可显式指定试运行样本行，记录进配置及 checkpoint；它不修改源数据或正式配置。完整运行默认使用该地区全部样本。

## PINN 岩性输入与本次 Nepal 实验

当前包包含 12 项数值参数，三地 CSV 和数组均未提供原始 MLP-PINN 的岩性 `GLG`。已生成的 PINN 表保留这项缺失，没有伪造全零或统一“未知”岩性。

原 `D:\code\new-PINN\PINN\Data\NepalEqUSGSGallen.gpkg` 有 16,533 行，既无本包的 `unit_id/stcode`，也不是当前 Nepal 的 49,730 行样本集，因此不能直接按行号或 ID 复制其岩性。

默认反演接口仍使用 12 项数值特征加原始 GLG。另提供显式的数值专用配置 `inverse.preprocessing.include_lithology=false`，使用 12 项数值特征重新反演。这种配置需要重新训练反演权重，不能直接复用含岩性编码的旧权重。

2026-09-14 启动的 Nepal 完整对照采用数值专用配置，配置与输出独立保存在 [本次实验目录](checkpoints/nepal_comparison_20260914/README.md)。原始 Nepal `stations.shp` 也未提供 GLG，因此本次没有从旧 GPKG 按行复制岩性。反演仅使用优化训练集，完成后冻结；两版使用相同划分和主网络训练设置。本次没有启动 noto 或 Kaikōura 完整训练。

若提供岩性补充表，列为 `sample_id,GLG`，sample_id 必须与 [dataset_binding.json](data_interfaces/dataset_binding.json) 对应，例如 `Nepal:LS_4177`。使用：

```powershell
python tools/prepare_dataset_bundle.py --glg-table path/to/lithology.csv
python -m src.parameter_system --config params/datasets/Nepal_system.json --device auto
```

上述岩性补充接口仍可用于后续实验。原始基线不需要 GLG；两种反演输入方案都保持波形与静态参数在最终 MLP 处融合的结构。

## 验证边界

[单元测试](migration/dataset_integration/unit_tests.json)覆盖流式与原训练的等价性、压缩波形索引、真实融合位置、冻结梯度以及旧基线保护。

[真实数据小样本运行](migration/dataset_integration/real_data_pilot.json)每地只抽取 80 行、运行 1 轮，用于检查命令和数据接口。它不是三地完整实验，也不提供辅助版优于基线的结论。不同样本共享台站波形这一事实仍保留；没有把 184,391 个格网视作独立波形记录。

原 19 个受保护文件的哈希检查继续通过。接入前后版本和验证结果分别记录，旧测试报告属于对应历史版本。
