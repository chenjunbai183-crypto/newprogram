# PyTorch 重构与验证报告

验证日期：2026-09-14。实际项目目录：`D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main/`。

## 完成范围

已将原四个 Python 源文件的功能迁移到原生 PyTorch，并整理为 13 个运行模块。覆盖 Transformer、静态 ANN、原始数据接口、训练、最佳检查点保存与加载、推理、指标评估、梯度解释和可选空间导出。全部 6 个 Notebook 已重构，8 份配置支持原流程的 11 个实验变体。生产代码和必需依赖均不要求 TensorFlow/Keras。

原始源码、配置、Notebook、README 和许可证共 18 个文件备份于 [original_sources.zip](migration/original_sources.zip)，归档 CRC 已验证，MIT 许可证与原件一致。原项目中的 Data 和训练权重未提供；合成数据和测试权重仅写入临时目录。

## 验证结果

| 验证项 | 结果 | 记录 |
| --- | --- | --- |
| 单元/回归测试 | 35 项通过，0 失败，0 跳过 | [unit_test_results.json](migration/unit_test_results.json)、[详细日志](migration/unit_tests.log) |
| CLI 流程 | train / predict / evaluate / explain 均返回 0；最终配置一致性检查加入后再次通过 | [cli_final_results.json](migration/cli_final_results.json) |
| Notebook | 6 个按依赖顺序从头执行，45 个单元，0 执行错误 | [smoke_results.json](migration/smoke_results.json) |
| 实验与导出 | 11 个模型训练/测试流程、40 行 GeoPackage、40×48×3 梯度数组 | [smoke_results.json](migration/smoke_results.json) |
| 独立于旧框架 | 拦截 TensorFlow/Keras 导入后，13 个运行模块全部可导入 | [final_audit.json](migration/final_audit.json) |
| 静态检查 | 13 个模块可解析；6 个 Notebook 格式有效，源文件输出已清空 | [final_audit.json](migration/final_audit.json) |
| Wheel | 可构建、包内源码逐文件匹配、外部临时目录可调用 CLI | [package_results.json](migration/package_results.json) |

Notebook 使用 40 个合成样本、48 点波形、小网络和 1 个训练 epoch；CLI 组合模型训练 2 个 epoch。这些是功能验证，不是论文精度复现。非空解释图和地理选择子集另有自动测试覆盖。Windows Jupyter 执行时出现一次 ZMQ 事件循环兼容提示，Notebook 未发生执行错误。

## 原框架数值对照

在 TensorFlow 2.20.0 与 PyTorch 2.13.0+cu130 环境中，以相同复制权重对比原备份源码构建的模型。为让旧源码在当前 Keras 上构建，只修正输入 shape 的元组写法和移除波形单分支模型未连接的静态输入；不修改网络计算。使用较小维度覆盖 ANN/Transformer、静态分支、BN/Dropout 配置，比较推理概率、输入梯度、可训练参数量；含 BN 的变体额外比较训练态输出及移动均值/总体方差。

| 变体 | 可训练参数 | 最大概率绝对误差 | 最大输入梯度绝对误差 |
| --- | ---: | ---: | ---: |
| ann_bn | 151 | 5.960e-08 | 7.451e-09 |
| ann_dropout | 127 | 1.192e-07 | 1.341e-07 |
| waveform_only | 277 | 8.941e-08 | 1.788e-07 |
| combined_bn | 526 | 5.960e-08 | 3.353e-08 |
| combined_dropout | 502 | 2.980e-08 | 2.235e-08 |

全部通过。最大概率误差 `1.192e-07`，最大输入梯度误差 `1.788e-07`。原始数值见 [parity_results.json](migration/parity_results.json)。这验证同权重计算的一致性，不承诺不同框架初始化后训练轨迹或最终论文指标一致。

## 6513 点完整波形检查

使用原 `paramsFilter.json` 架构及默认 Dropout，包含地形分支，可训练参数 942,093。每种设备执行一次完整前向、BCE 反向和 Adam 更新，所有参数梯度均存在且有限。

| 设备 | 批量输入 | 单步耗时 | PyTorch 峰值已分配显存 |
| --- | --- | ---: | ---: |
| cpu | [1, 6513, 3] | 3.06 s | 不适用 |
| cuda | [16, 6513, 3] | 1.05 s | 896.8 MiB |

GPU：NVIDIA GeForce RTX 5070 Ti Laptop GPU。上述单次测量包含首次调用开销，不是吞吐基准；显存为 `torch.cuda.max_memory_allocated`，不包含 CUDA 驱动等进程开销。分块仅作用于查询，未缩短波形或注意力范围。

## 兼容与修正

- 默认保留原特征轴池化、每头维度、原静态分支激活、BatchNorm 总体方差更新及按优化步数衰减的学习率。
- 原本无效的 normalize、激活配置和默认未生效的类别权重不会悄悄改变行为；替代设置须显式启用，详见 README。
- 修复 removezeros 未同步标签、缺少 inference 默认值、只取整批导致解释尾部样本丢失、梯度分箱边界/余数和未定义评估变量等问题。
- 固定测试行索引随检查点保存；加载时验证预处理配置。全量地图概率与测试集指标分离，阈值统一为 p > 0.5，AUC 使用精确排名算法。
- forward 返回 logits，predict 返回概率；保存 state_dict 与重建配置，不再调用 Keras 模型加载器。
- 解释中的原 gradient_ratio 保留为自定义分数，同时提供 integrated_gradients；不把这些结果称为 SHAP。

## 运行与限制

执行方式、数据形状、实验配置和输出说明见 [README.md](README.md)。完整运行需要补齐原始 Data 文件。本轮没有训练论文数据，不能把合成测试的指标当作实际滑坡预测结果。旧 SavedModel/HDF5 不可直接加载；此次没有提供旧权重供迁移。当前训练入口每次创建新的优化器，未提供断点续训接口。

重跑检查：

```powershell
python -m unittest discover -s tests -v
python tools/smoke_test.py --notebooks --full-length
python tools/validate_keras_parity.py  # 仅此可选核验需要 TensorFlow
```

可安装包：[dist/transformer_landslide_pytorch-1.0.0-py3-none-any.whl](dist/transformer_landslide_pytorch-1.0.0-py3-none-any.whl)。SHA256：`976e30a5a11ac26f5098a12098190990c438b5e5914ba82effc4587d3df9585b`。文件级修改和校验值见 [source_manifest.json](migration/source_manifest.json)。
