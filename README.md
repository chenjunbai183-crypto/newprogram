# 地震滑坡预测与收益路由实验代码

这是 `newprogram` 项目的代码快照，整理于 2026-09-22。保留原有目录层级，便于继续使用已有相对导入与配置。

## 包含内容

- `TransformerLandslide-main/TransformerLandslide-main/`：PyTorch 波形专家、静态学生、目标域适配、均值收益路由、One-shot gain profiling、成本校准、空间划分与实验验证代码。
- `MLP-PINN/`：物理参数反演模块。
- `data_alignment/`：数据对齐与检查脚本。
- `outputs/`：只保留实验脚本；部分训练与加载代码依赖这些相对路径。
- 原有配置、测试、说明文档与 6 个 Notebook。Notebook 不包含运行输出或附件。

当前实验入口包括 `tools/train_repartition_transfer.py`、`tools/complete_repartition_transfer.py`、`tools/run_cost_calibrated_gain.py` 和 `tools/search_noto_oneshot_seeds.py`，均位于主项目目录中。历史模块作为代码快照的一部分保留，具体实验以相应脚本和配置为准。

## 本地准备

Python 3.10 或更高版本，在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ./MLP-PINN
python -m pip install -e ./TransformerLandslide-main/TransformerLandslide-main
cd TransformerLandslide-main/TransformerLandslide-main
python -m src --help
```

Notebook、绘图和地理分析的可选依赖见主项目的 `requirements-notebooks.txt`。详细数据接口与原始训练入口见[主项目说明](TransformerLandslide-main/TransformerLandslide-main/README.md)、[参数系统](TransformerLandslide-main/TransformerLandslide-main/PARAMETER_SYSTEM.md)和[数据集接入说明](TransformerLandslide-main/TransformerLandslide-main/DATASET_INTEGRATION.md)。

## 数据与实验产物

本仓库不包含数据集、波形数组、空间矢量/栅格、标签表、模型权重、缓存、实验预测与结果目录。运行训练前，需要在本地准备对应数据；重放已有实验或执行种子搜索，还需要恢复相应基础模型与实验产物。

部分历史脚本和配置使用原机器的绝对路径或既有结果路径，使用时需按本地环境调整。历史文档中指向 `results/`、`migration/` 等实验产物的链接，在此代码仓库中可能不存在。

`CODE_SNAPSHOT.json` 记录复制文件及 SHA-256，便于核对来源；除 Notebook 清理运行输出外，原代码与配置保持不变。各子项目的原许可证保留在对应 `LICENSE` 中。
