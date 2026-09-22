# MLP-PINN 参数辅助系统

反演器输出两列：内摩擦角 `friction_angle_rad`（rad）和单位厚度黏聚力 `cohesion_per_thickness_kpa_per_m`（kPa/m）。它们与静态特征一起进入分类模型，波形由 Transformer 分支编码，最终概率由融合分类器产生。

反演器在分类训练前拟合并冻结。参数来源与训练样本 ID 必须可核验；反演拟合、模型选择、分类验证与最终测试分区不得混用。预处理只在训练分区拟合。

先在仓库根目录安装 `MLP-PINN` 和主工程，再进入主工程目录：

```sh
python -m src.parameter_system --config params/paramsParameterSystem.json --device auto
```

请在配置中填入本地 `baseline_params`、`pinn_features`、`sample_ids` 和 `output_dir`。数值特征字段见 [数据接口](DATASET_INTEGRATION.md)。分类岩性字段由 `include_lithology` 控制，数值模式应显式关闭该选项。

可用 `python -m mlp_pinn --help` 查询导入与导出命令。导出的参数 NPZ 包含样本 ID、两参数、字段名、单位和来源元数据。权重、参数数组及包含样本信息的来源记录均只在本地生成。
