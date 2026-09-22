# 地震滑坡预测与计算收益路由

这是当前项目的脱敏源码发布版。包含 PyTorch 波形与静态特征模型、MLP-PINN 参数反演、目标域适配、空间划分、收益路由和测试。

## 安装

Python 3.10 或更高版本，在仓库根目录执行：

```sh
python -m venv .venv
# 激活虚拟环境后：
python -m pip install -e ./MLP-PINN
python -m pip install -e ./TransformerLandslide-main/TransformerLandslide-main
cd TransformerLandslide-main/TransformerLandslide-main
python -m src --help
```

绘图、地理分析和 Notebook 的可选依赖见主工程的 `requirements-notebooks.txt`。

## 目录

- `MLP-PINN/`：物理参数反演模块。
- `TransformerLandslide-main/TransformerLandslide-main/src/`：模型、训练、推理和路由。
- 主工程的 `tools/`、`params/`、`tests/`：运行工具、配置模板和合成输入测试。
- `data_alignment/`：数据接口对齐与验证脚本。
- `outputs/`：历史训练流程引用的少量 Python 源码；不包含运行产物。
- 六个 Notebook：只保留说明和代码，运行输出、附件与机器元数据均已清理。

## 数据准备与运行

数据、标签、波形、地理文件、模型权重和实验结果需在本地自行准备。详见[数据接口](TransformerLandslide-main/TransformerLandslide-main/DATASET_INTEGRATION.md)、[参数反演系统](TransformerLandslide-main/TransformerLandslide-main/PARAMETER_SYSTEM.md)和[主工程入口](TransformerLandslide-main/TransformerLandslide-main/README.md)。

配置内的相对路径以主工程目录为基准。历史运行目录名是输入/输出位置模板，不表示本仓库提供了相应数据或已经完成了实验。依赖已有模型的历史流程必须先准备匹配的检查点、划分与本地运行记录。

含源模型完整性校验的历史训练脚本要求设置 `NEWPROGRAM_SOURCE_SHA256`，值应来自独立核验的本地源模型；发布版不携带原实验模型指纹。

## 发布范围

排除数据集、逐样本记录、训练权重、预测、指标文件、实验图表、报告、备份、缓存、环境文件和凭据。删除含固定实验成绩的专用制图脚本；其余报告工具仅从本地运行产物计算表格，固定历史解读段落已清理。保留模型结构、训练超参数、接口名称、合成测试输入与原许可证。

`CODE_SNAPSHOT.json` 只记录发布文件的相对路径和 SHA-256。`.gitignore` 限制常见产物和敏感文件再次进入仓库。此更新清理当前源码版本；既有 Git 提交历史不会随普通更新自动删除。
