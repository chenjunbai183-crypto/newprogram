# 本地数据接口

仓库提供读取与校验代码，数据需另行准备。所有输入必须保持一致的样本身份、顺序、特征单位和坐标参考系。

## 数组接口

| 输入 | 形状 | 约定 |
| --- | --- | --- |
| 波形 | `[N,3,T]` 或配置声明的 `[N,T,3]` | `time_layout` 明确布局；默认窗口长度由 `modelparam.timewindow` 指定 |
| 静态特征 | `[N,F]` | `modelparam.infeatures` 与配置中的特征分支一致 |
| 标签 | `[N]` | 二分类 0/1；训练与有监督评价需要 |
| 样本 ID | `[N]` | 唯一且与其他输入逐行对应 |

原始数组入口使用 `Data/`，数据包入口默认使用仓库根目录的 `Dataset/`。这些目录均被忽略。无标签推理将 `dataprepinargs.response` 设为 `null` 并使用 `predict --split all`。

## 数据包接口

`src/dataset_bundle.py` 支持逐样本波形或共享波形库加索引。共享模式在本地提供 `waveform_bank.npy` 与 `waveform_index.npy`，索引必须有效；静态数组为 `covars_extended.npy`，标签为 `labels.npy`，身份与空间字段通过 `sample_index.csv` 和 `metadata.json` 声明。

静态数值字段顺序：

```text
Est_m,Nrt_m,HC_m,VC_m,Slp_m,Prc_m,NDVI_m,PGA_Usgs,Sand_m,Silt_m,Clay_m,Bdod_m
```

请依据数据提供方定义填入单位与 CRS。不得用路径相似或数组长度相同代替逐样本身份核对。缺失值策略、标准化、波形布局和空间划分须通过配置明确，禁止在模型外隐式更换输入定义。

`tools/prepare_dataset_bundle.py` 提供接入入口；`data_alignment/sync_qgis_static.py` 在仓库根目录运行，必须通过 `--source` 指定本地 QGIS 发布目录，默认只做校验，`--apply` 执行带备份的同步。对齐历史记录、文件指纹及真实坐标不随源码发布。
