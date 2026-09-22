# TransformerLandslide PyTorch 重构

实际项目位于内层 [TransformerLandslide-main](TransformerLandslide-main/README.md)。

已迁移模型、训练、推理、评估、解释和全部 Notebook。查看 [迁移验证报告](TransformerLandslide-main/MIGRATION_REPORT.md)。

新增 MLP-PINN 两参数辅助系统，同时保留原始 Transformer 用于对照。查看 [系统使用说明](TransformerLandslide-main/PARAMETER_SYSTEM.md) 和 [最小反演模块](../MLP-PINN/README.md)。

```powershell
cd TransformerLandslide-main
python -m src --help
```
