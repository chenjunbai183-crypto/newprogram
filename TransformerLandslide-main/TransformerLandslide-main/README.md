# Transformer Landslide - PyTorch

新增 **MLP-PINN 参数辅助系统**：PINN 仅反演内摩擦角和单位厚度黏聚力，最终概率由融合 MLP 输出，Transformer 编码器只处理波形。原始无参数版保留用于对照，两版使用独立配置与权重。安装、数据接口和成对训练见 [PARAMETER_SYSTEM.md](PARAMETER_SYSTEM.md)，验证见 [系统验证报告](migration/parameter_system/REPORT.md)。新投放的三地 Dataset 已按批次读取接入，结构图、配置和当前输入状态见 [DATASET_INTEGRATION.md](DATASET_INTEGRATION.md)。以下内容继续适用于原始 PyTorch 基线。

论文 “Transformers, more than meets the eye: employing full waveforms for coseismic landslide prediction” 配套项目的 PyTorch 重构版。原项目链接：[Zenodo](https://zenodo.org/doi/10.5281/zenodo.10514292)。

模型、训练、权重保存与加载、推理、指标评估、梯度解释，以及 6 个 Notebook 已迁移。生产代码不依赖 TensorFlow/Keras。原文件保存在 [migration/original_sources.zip](migration/original_sources.zip)，验证记录见 [MIGRATION_REPORT.md](MIGRATION_REPORT.md)。

## 安装与快速运行

Python 3.10 或更高版本。在实际项目根目录操作（压缩包展开后有两层同名目录）：

```powershell
cd D:\code\newprogram\TransformerLandslide-main\TransformerLandslide-main
python -m pip install -r requirements.txt
```

如需运行 Notebook 和地理分析：

```powershell
python -m pip install -r requirements-notebooks.txt
```

已有可用 PyTorch 环境时无需重新安装。GPU 安装方式参见 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)。`--device auto` 优先使用 CUDA，也支持 `cpu` 或 `cuda`。

准备好下文的数据后，训练波形与地形组合模型：

```powershell
python -m src train --params params/paramsCombined.json --device auto
python -m src evaluate --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --output results/test_metrics.json
python -m src predict --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --split all --output results/predictions.npz
python -m src explain --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --method integrated_gradients --output results/explanations
```

训练可用 `--epochs 2` 临时覆盖轮数。`--root` 指定数据、检查点和输出的相对路径基准；`--params` 相对于当前工作目录。完整参数见 `python -m src --help` 和各子命令的 `--help`。也可 `python -m pip install -e .` 后使用同参数的 `landslide` 命令。

## 数据接口

本项目不包含原论文数据或训练好的权重。请提供原接口的文件，或在 JSON 中填写它们的实际路径。不要直接把其他项目的数据集当作本项目的等价数据。

| 文件 | 数组形状 | 说明 |
| --- | --- | --- |
| `Data/v_TP_flt.npy` | `[N,3,T]`，默认 `T=6513` | 原波形布局 NCT，读取后转换为 `[N,T,3]` |
| `Data/covars.npy` | `[N,5]` | 原有的五个静态特征；顺序和单位由数据提供者保证 |
| `Data/Ls.npy` | `[N]` 或 `[N,K]` | 二分类标签 0/1，二维数组使用第一列 |
| `Data/PGV2020.npy` 等 | `[N]` 或 `[N,1]` | PGV/PGA 2015、2020 指标，USGS 实验使用 |
| `Data/ariasintensity.npy` | `[N]` 或 `[N,1]` | Arias 指标，Arias 实验使用 |
| `Data/stations.shp` | N 行 | 可选空间分析；必须与原始数组逐行对应 |

各数组必须保持相同样本顺序。波形和地震动指标需为有限数值；静态特征默认将 NaN、正负无穷置零，可设 `covariate_nonfinite: "error"` 改为拒绝。内部数据均转换为 float32。输入已是 NTC 时设 `time_layout: "NTC"`；其他波形长度需同步修改 `modelparam.timewindow`，不自动截断、补零或重采样。

无标签推理可将 `dataprepinargs.response` 设为 `null` 并使用 `predict --split all`。训练及有监督评估需要标签。仅地形实验无需波形或地震动文件。

## 配置与实验

| 配置 | 实验 | 输入 |
| --- | --- | --- |
| `params/params.json` | onlytimeseries | 完整波形 |
| `params/paramsCombined.json` | timeseriesandconstant | 波形 + 地形 |
| `params/paramsFilter.json` | FilteredSignal | 低通滤波波形 + 地形 |
| `params/paramsPGV.json` | onlypgv | 从波形计算的 PGV |
| `params/paramsTerrain.json` | onlyTerrain | 地形 |
| `params/paramsANN.json` | terrianandpgv | 地形 + PGV |
| `params/paramsUSGS.json` | USGSPGV2020 等四组 | 地形 + USGS 指标 |
| `params/paramsArias.json` | AriasIntensity | 地形 + Arias 指标 |

`terrianandpgv` 目录名保留原拼写。USGS Notebook 会分别配置 PGV2020、PGA2020、PGV2015、PGA2015；命令行运行其他 USGS 组合时修改对应 JSON 的数据文件及检查点路径。

Notebook 按下列顺序运行：

1. `TransformerModels.ipynb`：三组 Transformer 模型。
2. `StatiModels.ipynb`：八组静态模型。
3. `EvalBenchmark.ipynb`：11 组测试集指标、ROC、全量概率、可选 GeoPackage。
4. `ExplainModels.ipynb`：梯度解释与三个分量及聚合结果。
5. `PlotExplanations.ipynb`：解释密度图和单样本图。
6. `SizeEvaluation.ipynb`：可选滑坡面积分析。

每个训练 Notebook 的 `EXPERIMENT_NAMES` 可缩小到需要的组合。空间面积分析还需要站点字段 `LsArea`、`Landslide`、`stcode`；无空间文件时相关步骤明确跳过。

## 模型与原实现的对应关系

- 自定义 Q/K/V 投影保留 `num_heads × headsize` 结构，支持原配置的 3 个输入特征、2 个注意力头和每头维度 1。没有擅自把输入维度改为能够被头数整除的值。
- 保留前置 LayerNorm、残差、宽度为 1 的卷积等价线性层及原静态分支激活顺序；不添加位置编码。参见 [Keras 注意力层定义](https://keras.io/api/layers/attention_layers/multi_head_attention/)。
- 原模型把 `[N,T,C]` 传给 `GlobalAveragePooling1D(channels_first)`，实际沿 C 求均值。默认 `pooling: "legacy_features"` 保留此结构及参数维度。显式选择 `pooling: "time"` 才沿时间求均值；这属于不同架构，需要重新训练。参见 [原池化层轴定义](https://keras.io/api/layers/pooling_layers/global_average_pooling1d/)。
- 自定义 PyTorch BatchNorm 保留原始 `epsilon=1e-3`、移动动量 0.99 和总体方差更新，也可处理最后一个单样本批次。
- 模型的 `forward()` 返回 logits，训练使用数值稳定的 BCEWithLogits；`predict()` 和 `predict_proba()` 返回 sigmoid 概率。
- Adam 学习率为 `lr × decay_rate ** floor(step / decay_steps)`，每次优化器更新后推进。由于初始化随机数和优化器内部实现不同，不承诺跨框架训练轨迹逐位一致。

长序列采用全局注意力。`attention_chunk_size: 256` 仅对查询分块，仍访问所有键值；`checkpoint_attention: true` 在训练时重新计算注意力中间量以控制显存。`attention_chunk_size: 0` 可关闭分块。数据长度和注意力范围不因此改变，计算复杂度仍为平方级。

## 数据和评估语义

以下默认值保留原始有效行为：

- `normalize`、`middleactivation`、`lastactivation` 原本未控制实际计算，现在保留为兼容配置，不自动引入标准化或修改激活。
- 原配置的类别权重未用于损失。默认 `trainparam.apply_class_weights: false` 保持未加权 BCE；设为 true 才按 `weight_landslide` / `weight_nolandslide` 对每个样本的损失加权并求平均。
- PGV 默认使用三个分量的有符号最大值的几何均值，`pgv_mode: "legacy"`。原公式遇到负乘积产生的 NaN 按静态特征规则处理。显式 `"absolute"` 使用绝对峰值，属于输入特征变化。
- 低通滤波默认保留原公式 `Wn = 20 × fltfreq × dt`，`filter_mode: "legacy"`。`"hz"` 使用 `Wn = 2 × fltfreq × dt`，仅在 dt 确为当前波形采样间隔时使用。
- `removezeros` 的含义仍是只保留正类标签样本；已修复原代码忘记同步筛选标签的问题。

训练/测试划分默认 `random_state=420`、`testsize=0.1`、不分层；验证集为训练分区最后的 `valsplit=0.3`，在训练洗牌之前切出。最佳模型按验证损失保存并默认重载；验证比例为 0 时按训练损失保存。测试索引写入检查点，后续 `evaluate --split test` 使用这些索引，不因当前配置随机种子变化而重新划分。数据行顺序仍须保持；当前检查能发现样本数变化，不能发现同样本数下的文件内容被替换。

指标为 AUC、普通准确率、平衡准确率、正类 IoU、F1、precision、recall，分类阈值统一 `p > 0.5`。AUC 使用精确排名计算，可能与原 Keras 默认的阈值离散近似略有差异。单类样本的 AUC/平衡准确率记为 null；零分母的正类指标记为 0。

地图与解释使用全部样本，包含训练行，不能据此报告测试性能。`changed_preds` 修正为“仅波形+地形模型正确检出的正类”；`both_preds` 是两个模型共同正确检出的正类。

加载含训练元信息的检查点时，会核对模型类型和数据预处理设置，防止误用不同的 PGV、滤波或布局配置。外部推理可以更换输入文件路径；保留训练时的特征处理方式。

## 检查点、解释与代码接口

每组实验输出：

- `best.pt`：版本、模型类型、完整模型配置、state_dict、优化器/调度器状态、最佳 epoch、数据划分元信息。
- `best.history.json`：全部轮次的训练/验证指标；内部 epoch 从 0 开始。
- `test_metrics.json` 与 `test_predictions.npz`：最佳模型在保留测试行上的结果。

保存采用临时文件替换，读取采用 `torch.load(weights_only=True)`。当前训练入口每次重新初始化优化器，不提供断点续训承诺。旧 SavedModel / HDF5 权重不能直接传给新加载器；此次输入项目未包含这些权重。

```python
import torch
from src.transformermodel import lsmodel
from src.traintransformer import trainmodel
from src.checkpoint import load_checkpoint

builder = lsmodel(params["modelparam"])
builder.preparemodel()
model = builder.model                 # torch.nn.Module
logits = model(wave_tensor, static_tensor)
probabilities = torch.sigmoid(logits)
history = trainmodel(model, [Xt_train, Xc_train], Y_train, params["trainparam"])
restored = load_checkpoint(params["trainparam"]["ckpt"], device="cpu")
predictions = restored.predict([Xt_test, Xc_test], batch_size=4)
```

`gradient_ratio` 忠实保留旧 Notebook 的自定义梯度比值公式，不能称为 SHAP。另提供以零波形为基线、固定静态变量的梯形积分 `integrated_gradients`。解释处理所有样本，保存真实行索引；峰前峰后分箱保留边界余数、使用 NaN 填充缺失箱。旧 `*shap*.npy` 名称仅为文件兼容，实际方法记录在 metadata.json 中。绘图时需核对 DT；默认值来自原 Notebook。

## 验证

```powershell
python -m unittest discover -s tests -v
python tools/smoke_test.py --notebooks --full-length
```

测试仅在临时目录生成合成数据，不改写用户的 Data 或真实训练权重。完整检查会运行四个 CLI 子命令、全部 Notebook、11 个实验、地图导出，以及 6513 点波形的 CPU/GPU 前向与反向传播。

可选的迁移数值核验：

```powershell
python tools/validate_keras_parity.py
```

仅此核验脚本需要 TensorFlow，用于读取备份中的原模型并比较同权重的概率、输入梯度、BatchNorm 更新及参数量。TensorFlow 不在项目必需依赖中；本次核验记录存放于 migration。合成测试用于验证程序正确性，不代表论文数据上的模型精度。

## 源码

新增的 Nepal → 能登/凯库拉按需专家计算见 [追加计算收益路由](COMPUTATION_GAIN.md)：学习真实 Brier 损失改善，提供空间隔离训练、共享波形成本、无标签部署入口和独立结果验证。

`src/transformermodel.py` 和 `src/annmodel.py` 定义模型；`common.py` 提供共享层；`preparedata.py` 提供数据读取与 Dataset；`traintransformer.py` 实现训练；`checkpoint.py` 和 `inference.py` 负责保存加载与预测；`experiments.py` 统一 Notebook/CLI 配置；`evaluation.py`、`explanations.py`、`plotting.py` 负责评估、解释和可视化。

原 MIT 许可证保留于 LICENSE。
