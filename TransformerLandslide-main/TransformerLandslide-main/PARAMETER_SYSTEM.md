# 原始 Transformer 与 PINN 参数辅助 Transformer

系统保留两条独立预测路径。PINN 只提供内摩擦角 φ 和单位厚度黏聚力 c/t；波形由 Transformer 编码器处理，两分支特征在最终融合 MLP 前拼接，经过 sigmoid 输出滑坡概率。类名 TransformerLandslide 指整套组合预测网络。

新投放的三地数据读取、12+2 参数接口和融合位置验证见 [DATASET_INTEGRATION.md](DATASET_INTEGRATION.md)。

```mermaid
flowchart LR
    W["三分量波形"] --> T["Transformer 编码器"]
    T --> P["池化后的波形特征"]
    X["原有静态参数"] --> S["静态参数 MLP"]
    I["冻结 PINN 的 φ、c/t"] --> S
    S --> F["特征拼接"]
    P --> F
    F --> M["最终融合 MLP"]
    M --> O["Sigmoid → 滑坡概率"]
```

## 原始版本的保留方式

- 原始 `src/transformermodel.py`、`annmodel.py`、`common.py`、`preparedata.py`、`traintransformer.py`、8 个原配置和 6 个 Notebook，共 19 个文件逐字节保持不变。
- 原 11 组实验和 Notebook 继续独立运行，不需要安装 MLP-PINN，也不需要两项参数文件。
- 辅助版是新的 `ParameterAugmentedTransformer`，类型为 `parameter_transformer`；基线仍为 `TransformerLandslide`、`transformer`。
- 原来的 checkpoint 路径保持不变。新配对实验使用自己的 `baseline/` 和 `assisted/` 目录。
- 接入前的 PyTorch 源码快照在 [pytorch_baseline_before_integration.zip](migration/parameter_system/pytorch_baseline_before_integration.zip)，受保护文件哈希见 [protected_baseline_hashes.json](migration/parameter_system/protected_baseline_hashes.json)。

默认对照对象为 `paramsCombined.json`：波形与原有 5 项静态特征。辅助版只在静态分支输入末尾追加两项参数，共 7 维。波形编码、融合结构、训练器与概率输出方式沿用基线；新增的两列只增加静态分支第一层的 64 个权重。两项参数的均值、标准差仅在 Transformer 的实际优化样本上计算，并保存进辅助版 checkpoint。

## 安装和数据准备

在真正的内层项目目录操作：

```powershell
cd D:\code\newprogram\TransformerLandslide-main\TransformerLandslide-main
python -m pip install -r requirements.txt
python -m pip install -e ../../MLP-PINN
```

已有依赖可跳过第一条安装命令。下面为历史裸数组接口；新 Dataset 已使用独立的流式配置接入，不需要转换回此存储布局。若使用裸数组接口，则需按同一批样本准备：

| 文件 | 内容 |
| --- | --- |
| `Data/v_TP_flt.npy` | 原波形 `[N,3,6513]`；其他布局或长度在基线配置中明确声明 |
| `Data/covars.npy` | 原 5 项静态特征 `[N,5]`，顺序与单位沿用已有 Transformer |
| `Data/Ls.npy` | 二值标签 `[N]` 或 `[N,K]` 的第一列 |
| `Data/sample_ids.npy` | 与上述数组逐行对应的唯一 ID，形状 `[N]`，字符串或整数 dtype；不使用 object/pickle |
| `Data/pinn_features.csv` | 同一批 ID 的 PINN 特征；行顺序可以不同 |

PINN 特征表必需列：

```text
sample_id,Est_m,Nrt_m,HC_m,VC_m,Slp_m,Prc_m,NDVI_m,PGA_Usgs,Sand_m,Silt_m,Clay_m,Bdod_m,GLG,Landslide
```

`sample_id` 必须来自可验证的样本对应关系，不能给两个无关数据集分别生成行号后当作匹配。需要使用已有样本主键，或先建立经过核实的映射。ID 列名、表格路径可在系统配置中修改。重复 ID、缺失样本、非有限 PINN 数值、对齐后标签不一致都会报错。

`Slp_m` 使用度，`PGA_Usgs` 保持原 PINN 数据约定，内部保留原物理链的 ×10 换算。原 PINN GeoPackage 的存在不代表它与 Transformer 波形可以直接逐行合并；本次未做未经核实的数据拼接。

导出参数顺序固定为：

| 顺序 | 字段 | 单位 |
| --- | --- | --- |
| 0 | `friction_angle_rad` | rad |
| 1 | `cohesion_per_thickness_kpa_per_m` | kPa/m |

原 MLP 激活函数保留，φ 理论为 `[0.5,1)` rad，float32 可饱和到 1，c/t 非负。单位厚度黏聚力不是厚度，也不自动等同于黏聚力。参数文件保存原物理单位，辅助 Transformer 内部才做标准化。

## 一次运行两个版本

```powershell
python -m src.parameter_system --config params/paramsParameterSystem.json --device auto
```

系统先按原 Transformer 的划分创建训练与测试样本，再只用 Transformer 的优化分区校准 PINN。默认流程如下，比例因取整略有差异：

1. 沿用基线的 `testsize=0.1`、`random_state=420`、`stratify=false`。
2. 剩余训练数组的末尾 30% 用作 Transformer 验证集，保持原训练器语义。
3. 从其余优化样本内分出 20% 作为 PINN 内部选模集；只用剩余样本拟合 PINN 和预处理。
4. 恢复内部选择集损失最低的 PINN 权重，设为 eval 并关闭梯度，为全部样本导出两项参数。
5. 使用同一训练、验证、测试划分，依次训练基线与辅助版；二者训练参数保持一致。
6. 核对两版测试 ID、标签一致，保存各自概率和配对结果；再次确认 PINN 权重没有变化。

PINN 的物理位移与似然仅用于第 3 步的反演校准。位移和 PINN 校准概率不会传入主预测系统。仅两项反演参数进入静态 MLP，最终融合 MLP 产生唯一的滑坡概率。Transformer 的优化器不包含 PINN；辅助输入还显式执行 stop-gradient。训练数据的反演标签只在训练内部使用，外层验证和测试标签不会用于 PINN 拟合、预处理或选模。

这是当前系统的独立留出集对照流程，未宣称复现原 PINN 的独立 70/30 划分、验证 AUC 选模或已发表指标。

只准备冻结反演器、参数和两个配置：

```powershell
python -m src.parameter_system --config params/paramsParameterSystem.json --prepare-only --device auto
```

可用 `--inverse-epochs 2 --transformer-epochs 1` 做临时短跑；不会修改原配置。调整反演网络和优化参数请编辑系统配置的 `inverse` 部分。所有数据相对路径以 `--root` 为基准，配置文件路径相对于当前工作目录。不同实验请指定不同的 `output_dir`，同一输出目录重跑会更新其结果。

## 输出文件和独立运行

默认输出目录 `checkpoints/parameter_system/`：

| 文件 | 内容 |
| --- | --- |
| `inverse_parameters.pt` | 冻结反演器、预处理与训练 ID 来源 |
| `physical_parameters.npz` | ID、两列参数、单位和生成器指纹 |
| `split_ids.json` | Transformer 优化/验证/测试及 PINN 拟合/选模 ID |
| `baseline_config.json`、`assisted_config.json` | 本次实验的两个配置 |
| `baseline/best.pt`、`assisted/best.pt` | 两版独立最佳权重 |
| 各目录下 `best.history.json`、`test_metrics.json`、`test_predictions.npz` | 训练历史和各自测试结果 |
| `paired_test_predictions.npz` | 同一测试 ID 的两版概率与标签 |
| `comparison.json` | 两版指标、参数量、冻结与配对状态 |

两版都使用原项目的默认指标与固定阈值 0.5；没有针对测试集调阈值。单次划分不能替代多次或交叉验证的统计比较。

使用生成的配置运行辅助版：

```powershell
python -m src evaluate --params checkpoints/parameter_system/assisted_config.json --checkpoint checkpoints/parameter_system/assisted/best.pt --output results/assisted_test_metrics.json
python -m src predict --params checkpoints/parameter_system/assisted_config.json --checkpoint checkpoints/parameter_system/assisted/best.pt --split all --output results/assisted_predictions.npz
python -m src explain --params checkpoints/parameter_system/assisted_config.json --checkpoint checkpoints/parameter_system/assisted/best.pt --method integrated_gradients --output results/assisted_explanations
```

基线改用 `baseline_config.json` 和 `baseline/best.pt`。也可以继续原始命令：

```powershell
python -m src train --params params/paramsCombined.json --device auto
```

`paramsWithPINN.json` 是辅助版模板，`infeatures=7` 表示“原有 5 维 + 2 参数”；`covars.npy` 仍保存原来的 5 维，不要提前拼成 7 维再输入。完整系统的入口为 `paramsParameterSystem.json`；它是流程配置，不能交给 `python -m src train --params`。

## 新区域推理与已有权重

新区域使用训练时冻结的同一个反演器生成参数：

```powershell
python -m mlp_pinn export --checkpoint checkpoints/parameter_system/inverse_parameters.pt --table external/pinn_features.csv --output external/physical_parameters.npz --device auto
```

复制 `assisted_config.json`，把波形、静态特征、ID 和参数路径改为新区域；无标签时将 `response` 设为 `null`，再运行 `predict --split all`。外部表不需要 `Landslide` 列。模型仍使用训练时保存的两参数标准化，不能在外部区域重新拟合。

推理要求相同的反演器和预处理指纹。`--split test` 还要求训练时的参数文件及样本 ID 顺序未变化；外部数据使用 `all`。波形、静态特征、ID 仍须遵守逐行对应契约。

旧 MLP-PINN checkpoint 的转换命令见 [最小反演模块](../../MLP-PINN/README.md)。没有逐样本训练来源的旧权重可独立提取参数，但不能通过新的留出集训练检查。默认配对流程重新反演，以免将原 PINN 已见过的测试标签带入对照。

## 验证

验证结果见 [系统验证报告](migration/parameter_system/REPORT.md)，包括原始 MLP 真实权重提取一致性、两条命令行训练路径、冻结和防泄漏检查、原有 Notebook 回归以及完整 6513 点 CPU/CUDA 训练步。

```powershell
python -m unittest discover -s tests -v
python tools/verify_parameter_system.py --source-root D:/code/new-PINN/PINN --full-length
```

真实源权重对照脚本需要原 PINN 仓库和 geopandas，仅用于核验；新系统的日常训练、推理不导入原仓库。
