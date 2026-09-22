# MLP-PINN 参数反演

供相邻 Transformer 项目使用的参数反演模块。输出内摩擦角（rad）与单位厚度黏聚力（kPa/m），不直接输出主系统的最终分类概率。原许可保留于 [LICENSE](LICENSE)。

在仓库根目录执行：

```sh
python -m pip install -e ./MLP-PINN
python -m mlp_pinn --help
```

`fit_inverse` 显式接受互不相交的拟合与选择样本 ID；预处理仅在拟合分区训练。参数导出携带身份、单位和来源信息以支持下游校验。模型结构、归一化方式及参数边界通过配置选择。

输入规范和成对分类训练见[参数系统说明](../TransformerLandslide-main/TransformerLandslide-main/PARAMETER_SYSTEM.md)。真实特征表、训练权重和导出参数均不包含在发布版中。
