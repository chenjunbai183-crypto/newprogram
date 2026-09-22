# Transformer Landslide — PyTorch

波形编码器、静态特征分支与融合分类器的 PyTorch 实现，配合可选物理参数反演、目标域适配和按计算成本选择专家的路由模块。

原项目的作者与许可见 [LICENSE](LICENSE)。当前发布不包含真实数据、训练权重和实验成绩。

## 运行入口

在本目录执行，配置中的相对路径以本目录为基准：

```sh
python -m src --help
python -m src train --params params/paramsCombined.json --device auto
python -m src evaluate --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --output results/test_metrics.json
python -m src predict --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --split all --output results/predictions.npz
python -m src explain --params params/paramsCombined.json --checkpoint checkpoints/timeseriesandconstant/best.pt --method integrated_gradients --output results/explanations
```

训练、评价和解释需先准备对应输入及检查点。`--device auto` 自动选择可用设备，亦可显式指定 `cpu` 或 `cuda`。`--root` 可设置相对路径基准。

## 配置与接口

`params/paramsCombined.json` 用于波形与静态特征融合；`paramsTerrain.json` 用于静态特征；其他 `params*.json` 提供波形、PGV 和参数辅助配置。`params/datasets*/` 为数据包接口的运行模板。

输入格式见 [DATASET_INTEGRATION.md](DATASET_INTEGRATION.md)，成对反演与分类训练见 [PARAMETER_SYSTEM.md](PARAMETER_SYSTEM.md)，路由与对照入口见 [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md)。各工具通过 `--help` 查询参数；部分历史工具需要先生成基础模型、空间划分与运行记录。

## 测试

在仓库根目录安装两个包后，从本目录运行：

```sh
python -m pip install pytest pandas pyproj matplotlib
python -m pytest tests -q
```

测试主要使用合成输入与临时目录；依赖历史制品的校验在缺少归档文件时跳过。Notebook 需另装 `requirements-notebooks.txt`，运行输出只保存在本地。
