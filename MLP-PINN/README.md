# MLP-PINN：仅用于参数反演

本目录从 `D:\code\new-PINN\PINN\GallenModel.py` 的原始 `mlp` 模型提取最小参数反演模块，服务于相邻的 Transformer 项目。保留 5 个 Python 源文件，不复制原项目的 KAN、对照分类器、绘图、数据或实验权重。源项目的 CC0 1.0 许可证保留在 [LICENSE](LICENSE)。

`ParameterInverter.forward()` 只返回 `[N,2]`：

| 列 | 名称 | 单位 |
| --- | --- | --- |
| 0 | `friction_angle_rad`：内摩擦角 φ | rad |
| 1 | `cohesion_per_thickness_kpa_per_m`：单位厚度黏聚力 c/t | kPa/m |

最终滑坡概率由主预测系统的融合 MLP 输出；Transformer 编码器只处理波形，两项反演参数与原有静态参数进入静态 MLP，再将两分支特征拼接。参数导出文件不含 PINN 概率或 Newmark 位移；Transformer 不持有 PINN 子网络，最终预测损失不会回传到 PINN。

## 安装与使用

```powershell
cd D:\code\newprogram\MLP-PINN
python -m pip install -e .
python -m mlp_pinn --help
```

运行新的配对系统：

```powershell
cd D:\code\newprogram\TransformerLandslide-main\TransformerLandslide-main
python -m src.parameter_system --config params/paramsParameterSystem.json --device auto
```

需要事先准备同一批样本的波形、静态特征、标签、ID 和 PINN 特征表。完整的数据格式、两阶段训练与对照流程见 [Transformer 系统说明](../TransformerLandslide-main/TransformerLandslide-main/PARAMETER_SYSTEM.md)。

导入已有的原始 MLP-PINN 权重，仅保留参数生成器：

```powershell
python -m mlp_pinn import-checkpoint --source D:/code/new-PINN/PINN/results/nepal_six_models_100ep_es30/mlp/best_model.pt --output checkpoints/imported_inverse.pt
python -m mlp_pinn export --checkpoint checkpoints/imported_inverse.pt --table path/to/pinn_features.csv --id-column sample_id --output outputs/physical_parameters.npz --device auto
```

`path/to/pinn_features.csv` 是待替换路径。已有原始 checkpoint 不记录可核实的逐样本训练 ID，导入后标为 `legacy_unknown`，可单独导出参数；新的留出集对照训练会拒绝这类来源不明的参数，默认在 Transformer 训练分区内重新反演。

## 输入与原始实现的对应关系

数值列按以下顺序处理：

```text
Est_m,Nrt_m,HC_m,VC_m,Slp_m,Prc_m,NDVI_m,PGA_Usgs,Sand_m,Silt_m,Clay_m,Bdod_m
```

另需分类列 `GLG` 和唯一 ID 列 `sample_id`。反演训练还需二值 `Landslide`；冻结导出不需要标签。数值必须有限；校准时要求 `0 < Slp_m < 90`、`PGA_Usgs > 0`。不隐式补缺、不自动筛选坡度、不按行号拼接其他数据集。CSV 默认直接可用，地理格式可安装 `.[geo]`，Parquet 需相应 pandas 引擎。

保留原 MLP 的 12 层、每层 64 单元默认结构、正态初始化、人口方差 BatchNorm、原始岩性词表和数值标准化。预处理只在反演拟合样本上拟合。已有 raw 岩性 checkpoint 可严格加载；KAN、pure MLP、canonical 岩性方案不作为原始 MLP 的替代。

原参数头先 ReLU，再对摩擦角执行 sigmoid。因此 φ 理论范围是 `[0.5,1)` rad；float32 饱和时可能取到 1。黏聚力头为非负值。保持该范围以兼容原始反演，并未改成覆盖所有角度的全新参数化。c/t 与 c 不可混用；只有明确取 t=1 m 时，二者数值才相同。

原 Newmark 物理链只存在于私有的反演校准损失函数中，包括原来的 PGA ×10、FS 截断、位移关系和概率似然。保留原 Adam epsilon、连续逐步指数衰减、正类权重 5、概率截断 BCE。新配对流程用反演内部选择集的最小损失选权重，原完整实验的验证 AUC 选模和独立 70/30 划分不移入本系统。

## 最小代码

| 文件 | 用途 |
| --- | --- |
| `mlp_pinn/model.py` | 两参数 MLP、BatchNorm、冻结 |
| `mlp_pinn/data.py` | 原始预处理、特征表读取、ID 对齐 |
| `mlp_pinn/inversion.py` | 反演拟合、权重转换、保存与冻结导出 |
| `mlp_pinn/__main__.py` | 导入、导出命令 |
| `mlp_pinn/__init__.py` | Python API |

`fit_inverse(table, fit_ids, selection_ids, ...)` 显式接受互不相交的拟合与选模 ID；返回已冻结的模型、预处理器和来源记录。检查点只保存最佳参数及来源，不提供独立训练恢复框架。

导出的 NPZ 可用 `np.load(..., allow_pickle=False)` 读取，包括 `sample_ids`、`parameters`、`feature_names`、`feature_units` 和 `metadata_json`。元数据包含生成器指纹、冻结状态与反演使用的样本 ID，供 Transformer 校验。

真实原权重提取与系统验证记录见 [验证报告](../TransformerLandslide-main/TransformerLandslide-main/migration/parameter_system/REPORT.md)。
