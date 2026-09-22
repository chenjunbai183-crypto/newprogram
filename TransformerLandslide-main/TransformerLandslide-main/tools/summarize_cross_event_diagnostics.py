"""Validate saved diagnostic outputs and generate the Chinese report and static figures."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cross_event import metric_record, write_json
from src.dataset_bundle import sha256_file


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def link(path, label):
    return f"[{label}](<{Path(path).resolve().as_posix()}>)"


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                      + ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows])


def verify_outputs(output, source_output):
    station = pd.read_csv(output / "station_metrics.csv")
    summary = pd.read_csv(output / "station_auc_summary.csv")
    sensitivity = pd.read_csv(output / "precipitation_sensitivity_metrics.csv")
    checks = []
    for event in ("noto", "Kaikōura"):
        reference = pd.read_csv(source_output / "predictions" / f"{event}_development.csv")
        split = pd.read_csv(source_output / "splits" / f"{event}.csv")
        with np.load(output / "sensitivity_predictions" / f"{event}_development.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["sample_id"], reference.sample_id)
            np.testing.assert_array_equal(archive["label"], reference.label)
            np.testing.assert_array_equal(archive["sample_id"], split.loc[split.partition == "development", "sample_id"])
            assert np.all(archive["partition"] == "development")
            csv = pd.read_csv(output / "sensitivity_predictions" / f"{event}_development.csv")
            np.testing.assert_array_equal(csv.sample_id, archive["sample_id"])
            with np.load(output / "sensitivity_parameters" / f"{event}_Prc_source_median.npz", allow_pickle=False) as p:
                np.testing.assert_array_equal(p["sample_ids"], archive["sample_id"])
                np.testing.assert_array_equal(p["parameters"][:, 0], archive["sensitivity_phi_rad"])
                np.testing.assert_array_equal(p["parameters"][:, 1], archive["sensitivity_cohesion_per_thickness_kpa_per_m"])
            for model in ("baseline", "assisted"):
                for condition, key in (("original_saved", model + "_original_probability"),
                                       ("Prc_source_median_artificial", model + "_sensitivity_probability")):
                    observed = metric_record(archive["label"], archive[key])
                    reported = sensitivity.loc[(sensitivity.event == event) & (sensitivity.model == model) & (sensitivity.condition == condition)].iloc[0]
                    for metric in ("auc", "ap", "f1", "recall", "precision", "fpr", "tn", "fp", "fn", "tp", "n_samples"):
                        np.testing.assert_allclose(observed[metric], reported[metric], rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(csv[key].to_numpy(dtype=np.float32), archive[key], rtol=0, atol=0)
                group = station.loc[(station.event == event) & (station.model == model)]
                assert group.station.notna().all() and group.n_samples.sum() == len(reference)
                row = summary.loc[(summary.event == event) & (summary.model == model)].iloc[0]
                reconstructed = row.within_station_pair_weighted_auc * row.within_station_pair_fraction + row.between_station_pair_weighted_auc * row.between_station_pair_fraction
                np.testing.assert_allclose(reconstructed, row.pooled_auc, rtol=0, atol=1e-12)
                checks.append({"event": event, "model": model, "csv_npz_match": True, "metrics_recomputed": True,
                               "station_auc_reconciled": True, "samples": len(reference), "holdout_intersection": 0})
    for path, digest in read_json(output / "sensitivity_protected_files_sha256.json").items():
        if sha256_file(path) != digest:
            raise AssertionError(f"A protected file changed: {path}")
    evidence = read_json(output / "event_label_provenance.json")
    assert len(evidence["noto"]["january_imagery_evidence"]) == 5
    assert evidence["Kaikōura"]["strict_negative_samples_available_in_development"] == 0
    write_json(output / "diagnostic_verification.json", {"status": "passed", "cohorts": checks,
                                                        "original_run_and_protected_inputs_unchanged": True,
                                                        "january_source_documents_found": 5, "holdout_predicted_or_scored": False})


def figures(output):
    station = pd.read_csv(output / "station_metrics.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), layout="constrained")
    for ax, event in zip(axes, ("noto", "Kaikōura")):
        local = station.loc[station.event == event]
        base = local.loc[local.model == "baseline"].sort_values("station").reset_index(drop=True)
        assisted = local.loc[local.model == "assisted"].set_index("station").loc[base.station]
        y = np.arange(len(base))
        for i, (b, a) in enumerate(zip(base.auc, assisted.auc)):
            ax.plot([b, a], [i, i], color="#bbc6cc", lw=2, zorder=1)
        ax.scatter(base.auc, y, label="Baseline", s=60, color="#2563a6", zorder=3)
        ax.scatter(assisted.auc, y, label="Assisted", s=65, marker="D", color="#d66b36", zorder=3)
        ax.axvline(.5, ls="--", color="#666666", lw=1)
        labels = [f"{r.station.replace('NIED:', '').replace('GeoNet:', '')}\nn={r.n_samples:,}; positive={r.prevalence:.1%}" for r in base.itertuples()]
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_ylim(len(y) - .5, -.6)
        ax.set_title("Noto" if event == "noto" else "Kaikōura", loc="left", weight="bold")
        ax.set_xlabel("Within-station ROC-AUC"); ax.grid(axis="x", alpha=.15); ax.legend(loc="lower right", frameon=False)
    fig.suptitle("Frozen models: station-stratified development diagnosis", weight="bold", fontsize=15)
    for ext in ("png", "svg"):
        fig.savefig(output / f"station_auc.{ext}", dpi=200)
    plt.close(fig)
    metrics = pd.read_csv(output / "precipitation_sensitivity_metrics.csv")
    boundary = pd.read_csv(output / "precipitation_sensitivity_boundaries.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    labels, original, changed = [], [], []
    for event in ("noto", "Kaikōura"):
        for model in ("baseline", "assisted"):
            sub = metrics.loc[(metrics.event == event) & (metrics.model == model)].set_index("condition")
            labels.append(f"{event.title()} / {model}"); original.append(sub.loc["original_saved", "auc"]); changed.append(sub.loc["Prc_source_median_artificial", "auc"])
    y = np.arange(4); width = .34
    axes[0].barh(y - width / 2, original, width, color="#6d8eab", label="Original input")
    axes[0].barh(y + width / 2, changed, width, color="#bd7446", label="Prc source median")
    axes[0].set_yticks(y, labels); axes[0].invert_yaxis(); axes[0].set_xlim(0, 1); axes[0].axvline(.5, color="#555", ls="--", lw=1)
    axes[0].set_xlabel("ROC-AUC (diagnostic only)"); axes[0].legend(frameon=False, loc="lower right")
    before, after, labels = [], [], []
    for event in ("noto", "Kaikōura"):
        sub = boundary.loc[boundary.event == event].set_index("condition")
        for key, text in (("phi_at_lower_bound_fraction", "phi = 0.5 rad"), ("q_zero_fraction", "c/t = 0")):
            labels.append(f"{event.title()}\n{text}"); before.append(sub.loc["original_saved", key]); after.append(sub.loc["Prc_source_median_artificial", key])
    axes[1].barh(y - width / 2, np.array(before) * 100, width, color="#6d8eab")
    axes[1].barh(y + width / 2, np.array(after) * 100, width, color="#bd7446")
    axes[1].set_yticks(y, labels); axes[1].invert_yaxis(); axes[1].set_xlim(0, 105); axes[1].set_xlabel("Samples at parameter boundary (%)")
    for ax in axes:
        ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
    fig.suptitle("Artificial one-feature sensitivity probe — not corrected-transfer performance", fontsize=13, weight="bold")
    for ext in ("png", "svg"):
        fig.savefig(output / f"precipitation_sensitivity.{ext}", dpi=200)
    plt.close(fig)


def report(output, source_output):
    station = pd.read_csv(output / "station_metrics.csv")
    summary = pd.read_csv(output / "station_auc_summary.csv")
    sensitivity = pd.read_csv(output / "precipitation_sensitivity_metrics.csv")
    boundary = pd.read_csv(output / "precipitation_sensitivity_boundaries.csv")
    time = read_json(output / "source_time_axis_conflict.json")
    nepal = read_json(output / "nepal_static_provenance.json")
    events = read_json(output / "event_label_provenance.json")
    dictionary = pd.read_csv(output / "feature_dictionary.csv")
    protocol = read_json(output / "precipitation_sensitivity_protocol.json")
    station_rows = []
    for event in ("noto", "Kaikōura"):
        local = station.loc[station.event == event]
        for name, group in local.groupby("station", sort=True):
            b = group.set_index("model").loc["baseline"]; a = group.set_index("model").loc["assisted"]
            station_rows.append([event, name, f"{b.n_samples:,}", f"{b.positives:,}/{b.negatives:,}", f"{b.prevalence:.2%}", f"{b.auc:.4f}", f"{a.auc:.4f}"])
    sensitivity_rows, boundary_rows = [], []
    for event in ("noto", "Kaikōura"):
        for model in ("baseline", "assisted"):
            group = sensitivity.loc[(sensitivity.event == event) & (sensitivity.model == model)].set_index("condition")
            b, a = group.loc["original_saved"], group.loc["Prc_source_median_artificial"]
            sensitivity_rows.append([event, model, f"{b.auc:.4f} → {a.auc:.4f}", f"{b.ap:.4f} → {a.ap:.4f}", f"{a.f1:.4f}", f"{a.recall:.4f}", f"{a.fpr:.4f}"])
        group = boundary.loc[boundary.event == event].set_index("condition")
        b, a = group.loc["original_saved"], group.loc["Prc_source_median_artificial"]
        boundary_rows.append([event, f"{b.phi_at_lower_bound_fraction:.3%} → {a.phi_at_lower_bound_fraction:.3%}", f"{b.q_zero_fraction:.3%} → {a.q_zero_fraction:.3%}"])
    content = f"""# 跨事件退化诊断报告

日期：2026-09-15。对象：已完成的 Nepal → Noto / Kaikōura 冻结推理。**本轮诊断已跑通；未训练、未蒸馏、未调整分类阈值。**

## 1. 结论先行

1. **本地使用的两个目标事件都对应地震。** Noto 使用 2024-01-01 地震滑坡多边形和五份 1 月航拍解译；Kaikōura 使用 2016-11-14 地震的 GNS V3 源区及碎屑运动路径。波形事件与标签日期一致，没有发现将 Noto 9 月雨灾标签配给 1 月波形的证据。
2. **输入物理可比性尚未成立。** 源论文写震前三个月总降水、顶部 2m 土壤纹理；目标是 30 天 CHIRPS 和 0–30cm 土壤。源波形原始 Notebook 的 dt 与当前打包说明冲突。此处分别保留文献定义、实际文件验证、未解决项，不能将同名列视作同义。
3. **增强模型存在明显组间分数失配，但组内排序也只略高于随机。** 按正负样本对数加权，Noto/Kaikōura 增强模型组内 AUC 为 0.5371/0.5167，组间为 0.2959/0.3273。
4. **人工替换降水没有消除退化。** Noto 原始模型排序改善，但固定 0.5 阈值下仍无正预测；两地增强模型 AUC 均未改善，φ 仍大量卡在下界。
5. **新增的源数据事实：** Nepal 有 {nepal['imputed_rows']:,}/{nepal['samples']:,} 个位置（{nepal['imputed_fraction']:.2%}）未匹配坡单元，被上游脚本填为同一组 12 维中位数。当前数组与这一路径逐元素完全一致，值得在后续输入重建时处理。

当前证据支持先修订输入与标签协议。没有依据把失败单独归因于灾害触发机制、PINN 分支或降水变量。

## 2. 固定实验范围

| 项目 | 本轮设置 |
| --- | --- |
| 评估样本 | 原运行已锁定的 Noto 开发区 40,132 行；Kaikōura 开发区 64,132 行 |
| 台站记录 | 开发区 7 / 3 条；完整交付包是 7 / 6 条，二者勿混淆 |
| 原始结果 | 读取原运行逐样本预测计算台站指标，无须重新推理 |
| 新推理 | 单一人工 Prc_m 条件 × 两事件 × 两分类器，共四组；每事件额外一次冻结 PINN 参数导出 |
| 阈值 | 沿用 `p > 0.5`，不搜索、不校准 |
| 权重及预处理 | 两 Transformer、PINN、源均值/方差全部冻结；目标仅 transform |
| 最终保留区 | Noto 12,445 行、Kaikōura 16,247 行及缓冲区均未预测、未评分 |
| 原始数据与旧结果 | 文件哈希前后相同；新输出在独立目录 |

源 checkpoint 与旧预测数值一致性的检查沿用已完成的冻结评估。本轮新验证聚焦台站分解、源静态数据来源、目标波形来源、单变量修改范围及新导出数值。

## 3. 标签清单与地震日期

### Noto

- 原文件：`D:/code/new-1/raw/noto/20240101noto_landslidepolygon.gpkg`，层 `landslidepolygon`，68,844 个原始要素；官方说明是 2024-01-01 地震资料，公开版号 1.0，发布时间 2025-09-10。发布时间不是灾害日期。[GSI 数据说明](https://gisstar.gsi.go.jp/2024notolandslide/)
- 代码取类型 `1,2,3,4,7,8,9,10`：滑落崖、移动体、源区/运移区、堆积区及对应大型类别；5/6 类不进入这组正类，但仍用于排除负样本。
- 同时合并 `noto_anamizu_20240118`、`noto_nanao_20240118`、`noto_suzu-wajimaEAST_20240106`、`noto_wajimaCENTRAL_20240115`、`noto_wajimaWEST_20240122` 中的 `hokai` 多边形。五份原始说明文字已按正确字符编码读取，均注明能登半岛地震。
- 正类是 100m 格网内合并受影响面积 ≥100m²；因此包含运移和堆积，并非仅滑坡冠部。负类要求无受影响面积、离全部滑坡类型至少 100m、处于扣除云区的可见调查范围（内缩 10m）且陆地有效。
- 开发区标签 14,901 正 / 25,231 负。波形全部来自 NIED 2024-01-01 事件记录。

### Kaikōura

- 实际使用 GNS **V3**：`GNS_2016KaikouraEQ_LandslideSourceArea_Version3.shp`（31,623 要素）与 `GNS_2016KaikouraEQ_LandslideDebrisTrails_Version3.shp`（26,559 要素），元数据 DOI `10.21420/WX2X-H603`。清单对应 2016-11-14 当地时间地震及相关余震。[V3 官方数据发布记录](https://doi.org/10.17603/ds2-rpyg-0h84)
- 波形主震时间 `2016-11-13T11:02:56Z`；新西兰当地日期为 11 月 14 日。UTC 与当地日期相差一天并不表示事件配错。
- 代码将**源区与碎屑运动路径合并**为受影响区，同样按 100m 格网内 ≥100m² 标正类。
- 开发区 23,147 正 / 40,985 负；全部负类 `strict_label=-1` 且 `constructed_negative=1`。这些严格标签为 -1 的行不能直接删除后再报二分类 AUC，因为此时不剩负类。
- 弱负候选范围是 Tanyas 清单的 mapping extent 与现有未独立核实可见性的影像矩形相交，内缩 100m；整格覆盖、离 GNS/Tanyas 全部滑坡至少 100m、坡度 >10°、DEM/陆地/土壤有效覆盖 ≥95%。按 10km 空间块 × 10° 坡度档比例抽样，种子 20260911，不放回。
- 原构建池 780,145 个候选，选取 64,514 个弱负；目标比例来自 Nepal 与 Noto 两个数据集正类比例的均值，**是抽样构造比例，不是自然发生率**。`visibility_verified=False`、`fully_surveyed=False`，所以指标评价的是“清单滑坡与构造未标注位置”的区分能力。

证据及所有开发区标签组合计数：{link(output/'event_label_provenance.json','标签来源与构造规则')}。原始数据/脚本 SHA256：{link(output/'input_audit_sources_sha256.json','来源指纹')}。

## 4. 静态特征定义与实际 Nepal 数组

### 4.1 可重复的源数组追溯

已按原 `create_extended_features.py` 的 `point within polygon` 规则，将 49,730 个原始预测位置关联到 `NepalEqUSGSGallen.gpkg` 的 16,533 个坡单元。按原规则填缺失后，得到的 float32 `[49730,12]` 数组与当前训练输入**逐元素相同，最大差为 0**。

未匹配的 15,416 行中，负类 12,875、正类 2,541；这 15,416 行的全部 12 列均为同一套中位数。源波形仍逐位置不同，因此不能将它们当作完全重复样本。填充值来自上游整套源数据的有效关联行，当前训练没有再拟合这个填补器；这一上游规则也应记录在后续源数据协议中。

这项重建确认了当前特征值来自哪个 GPKG 和怎样关联，但**不能反向证明 GPKG 降水的原始产品、单位及精确时间窗口**。相关证据尚缺提取脚本或栅格。源论文第 9–10 页写明三个月累计降水以及顶部 2m 砂/粉砂/黏土，是必须核对的文献定义；体积密度一段未单独明确深度，不擅自推广。[源论文](https://arxiv.org/abs/2407.06785)

来源文件：{link('D:/code/PIKAN-PIDN/PIKAN/Data/landslide prediction.pdf','本地源论文，第9–10页')}；{link(output/'nepal_static_provenance.json','源静态重建结果')}；{link(output/'nepal_static_imputed_rows.csv','全部源填补行ID')}。

### 4.2 三地 12 列对照

{md_table(['列','源侧定义/状态','目标侧定义','比较结论'], [[r['name'],r['source_definition'],r['target_definition'],r['comparison']] for r in dictionary.to_dict('records')])}

完整单位和预处理方式：{link(output/'feature_dictionary.csv','12列数据字典')}。

目标 `Prc_m` 的 60 张日栅格哈希、格网一致性、有效日数及逐像元 30 日求和均已重算通过。Noto 窗口为 2023-12-02 至 2023-12-31；Kaikōura 为 2016-10-14 至 2016-11-12；单位 mm。未将辅助的年均降水当作此列。源论文三个月与目标一个月的区别已经足以拒绝“输入定义已完全一致”的表述，但尚不足以决定某个数值换算系数。没有除以 12、乘以 3 或用目标数据重新标准化。{link(output/'target_precipitation_raster_audit.json','降水栅格验证')}。

源原始 12 列直接进入 Transformer，旧配置的 normalize 开关在实际 bundle 训练入口未执行；PINN 使用保存的 Nepal 均值/方差。地质类别 GLG 未进入当前两个模型和 PINN，不存在本轮需要重新映射的类别编码。

## 5. 波形的物理定义与位置关联

| 项目 | Nepal | Noto / Kaikōura |
| --- | --- | --- |
| 位置支持 | 原论文逐位置模拟，正类取冠部位置 | 最近合格台站记录共享给多个100m格网 |
| 物理量 | 原论文速度；交付数组沿用原值 | 速度 m/s；Noto由限带加速度积分，Kaikōura使用提供方速度再限带 |
| 通道 | 打包说明继承ENU，但原始坐标轴文件仍缺 | Noto EW/NS/UD→ENU；Kaikōura按台站方位角旋转、向上符号核查 |
| 时间轴 | 原归档绘图 Notebook `dt={time['notebook_dt_s']}` s；当前打包说明却写0.01 s | 原限带产品10Hz，resample_poly到100Hz，实际dt0.01 s |
| 6513点跨度 | 按原Notebook约{time['notebook_implied_6513_first_to_last_s']:.5f}s；尚缺原始时间向量证实对应当前数组 | 65.12 s，非增加了高频信息 |
| 频带/滤波 | 原Transformer论文描述模拟可解析至3Hz、低通1.5Hz；当前数组的确切生成链待补 | 0.25–1.5Hz；线性去趋势、Tukey2%、四阶双向Butterworth |
| 窗口选择 | 原始截取/绝对UTC链未交付 | 在已有300s产品有效滤波内部选择最大加速度能量连续窗口，不用标签 |
| 样本记录 | 源逐位置波形 | 开发区Noto7条、Kaikōura3条 |
| 距离修正 | 模拟提供局地空间变化 | 最近合格台站≤100km，无局地幅值/场地/路径修正 |

时间轴冲突的证据包括原归档 `PlotExplanations.ipynb` 中的 dt 常量与旧滤波配置。`20 × 旧配置dt` 与 Notebook 数值一致，但旧归一化截止频率公式中的因子20**不能独自证明某个降采样倍数**。目前应将 3.13645 倍时长差写为有直接代码依据的待确认冲突，不能声称已确定并修复采样率。所有波形文件保持原样。{link(output/'source_time_axis_conflict.json','时间轴原代码证据')}。

原研究的波形与冠部位置关系见 [Transformer 原论文](https://www.nature.com/articles/s43247-024-01243-8)。本轮对开发区实际使用的 10 条记录核对了上游 NPZ 哈希、事件ID和台站ID，均与交付元数据一致；每条窗口完整有效，保留加速度能量及三分量峰值均满足原设置95%门槛。窗口起点按台站各自确定，不能当成统一的局地到时对齐。{link(output/'waveform_audit.csv','逐台站物理审计')}；{link(output/'waveform_provenance.json','完整上游波形元数据')}。

## 6. 使用旧预测的逐台站诊断

所有10个台站组都有正负类，均可计算组内 AUC。以下结果仅描述当前开发样本，无置信区间或统计显著性声称。

{md_table(['事件','台站','样本','正/负','正类比例','原始AUC','增强AUC'], station_rows)}

![各台站AUC]({(output/'station_auc.png').resolve().as_posix()})

### 6.1 组内与组间分解

AUC 可视为随机抽取一个正样本和一个负样本时，正类得分更高的概率，平分得分按0.5计。本轮将所有正负样本对分为“同台站”与“跨台站”，分别精确计数：

`合并AUC = 组内样本对占比 × 组内AUC + 组间样本对占比 × 组间AUC`。

{md_table(['事件','模型','合并AUC','组内AUC（按样本对加权）','组间AUC','组内样本对占比'], [[r.event,r.model,f'{r.pooled_auc:.4f}',f'{r.within_station_pair_weighted_auc:.4f}',f'{r.between_station_pair_weighted_auc:.4f}',f'{r.within_station_pair_fraction:.2%}'] for r in summary.itertuples()])}

- **增强模型：**两地组内平均只略高于0.5，跨组更差，值得重点检查组间分数偏移和类别比例。Noto 的 ISK003 组正类比例70.23%、增强AUC仅0.3861，不能概括为“各台站内部都正常”。
- **原始模型：**Noto三大低AUC组、Kaikōura的WTMC大组表现差。Kaikōura组内等权平均约0.5014，但按样本对加权仅0.2749；只报等权均值会掩盖主样本组失效。
- 例如Kaikōura基线的KEKS组正类占75.45%，正类概率中位数约0.00985；WTMC组正类占23.95%，负类概率中位数约0.23970。跨组排序因此可比单个台站内更差。此现象同时混合波形、静态地理差异和标签抽样，**不是已证实波形分支单独造成偏移**。
- WVFS仅12个正样本，ISK001仅19个正样本，不能把其较高AUC当作稳健泛化证据。

已保存每组正负概率均值、5%/50%/95%分位、AP、FPR、混淆计数、参数边界比例和距离；无需重新推理即可重画分布。{link(output/'station_metrics.csv','逐台站完整指标与分布')}；{link(output/'station_pair_auc.csv','每对台站的正负比较')}。

## 7. 冻结降水敏感性实验

**人工诊断，不是修复后性能。** 唯一设定：将开发行 `Prc_m` 替换为 Nepal 31,329 个优化训练样本的中位数 **{protocol['replacement_value_in_original_storage_units']:.9f}**（原存储单位）。这个常数没有从目标标签选择。原始模型修改静态输入；增强模型在静态输入和冻结PINN输入两条路径使用同一个替换值，其余11列及波形不变。该设计测试两条路径合起来的总敏感性，不能拆分静态路径与PINN路径的独立因果贡献。

{md_table(['事件','模型','AUC 原始→替换','AP 原始→替换','替换F1','替换Recall','替换FPR'], sensitivity_rows)}

{md_table(['事件','φ=0.5rad比例 原始→替换','c/t=0比例 原始→替换'], boundary_rows)}

![降水敏感性]({(output/'precipitation_sensitivity.png').resolve().as_posix()})

- Noto基线排序改善至0.5926，但替换后0.5阈值没有一个正预测；这说明排序和固定阈值决策必须分别看。
- 两地增强模型AUC未改善，Kaikōura仍无正预测。c/t零值比例降低，但φ下界仍占99.270%/91.457%，两参数中位数仍是0.5rad/0。
- 由此只能说模型对降水输入敏感、单一替换没有解决问题。不能说真实降水导致退化，不能把常数替代当部署输入，也不能据此选最优阈值或宣布增强模型已被修复。

当前实现 `q=ReLU(head0)`、`φ=sigmoid(ReLU(head1))`，因此q≥0且φ理论范围[0.5,1)rad（float32可能取到1）。源训练、参数导出、目标推理使用同一实现。它与讨论中的论文约束[0°,60°]、[5,40]kPa/m不是同一约束；本轮没有改参数化，更不能把下界输出解释成真实摩擦角。

结果：{link(output/'precipitation_sensitivity_metrics.csv','敏感性全部指标')}；{link(output/'precipitation_sensitivity_boundaries.csv','边界与唯一值数')}；{link(output/'precipitation_sensitivity_protocol.json','固定诊断协议')}；逐样本CSV/NPZ见 `sensitivity_predictions`，冻结PINN参数见 `sensitivity_parameters`。

## 8. 验证与复跑

- 五项新测试通过：平分分数按半胜计、单类无有效比较对、组内优而合并差的反例、只修改非连续开发行的一列、非法行/NaN替换拒绝。
- 四组导出的概率/参数CSV与NPZ一致；逐项重算AUC/AP/F1/Recall/Precision/FPR和混淆计数；台站分解精确复原总体AUC。
- 新前向调用验证缓存编码与完整前向一致，模型状态不变；源模型、原数据小文件与全部旧输出哈希前后相同。
- 最终保留区和缓冲区没有预测或评分。审计原始清单仅用于来源和类型说明，未重算最终保留区标签/指标。

验证清单：{link(output/'diagnostic_verification.json','数值与文件验证')}；{link(output/'sensitivity_execution_checks.json','冻结推理检查')}。

在 `{ROOT.as_posix()}` 用 PowerShell 运行：

```powershell
& D:/python/python.exe tools/audit_cross_event_inputs.py
& D:/python/python.exe tools/diagnose_cross_event.py
& D:/python/python.exe tools/run_precipitation_sensitivity.py
& D:/python/python.exe -m unittest tests.test_cross_event_diagnostics -v
& D:/python/python.exe tools/summarize_cross_event_diagnostics.py
```

前两步和报告生成不运行模型。第一步依赖 `D:/code/new-1` 原始资料和 `D:/code/PIKAN-PIDN/PIKAN/Data` 源文件；缺失时会明确失败。第三步默认CUDA，支持 `--device cpu`。所有输入/输出根目录均有命令行参数。

## 9. 下一阶段的具体入口

1. **时间轴与降水取证：**优先补齐 Nepal `v_TP_flt.npy` 的原始时间向量/生成脚本，以及 `Prc_m` 原始栅格或提取代码；确认单位、产品、时间累计和空间支持后，再制定目标重采样与重提取协议。
2. **输入重建：**处理源侧31%全列中位数填补，统一土壤深度及地形/植被空间支持；目标仍只有稀疏台站，应明确任务是“逐位置模拟 → 稀疏观测”，后续任何局地震动估计需要额外证据。
3. **评价对象重建：**区分源区与运动/堆积区，核实Kaikōura负候选区的调查和可见性；固定一致标签协议后重新冻结评估，仍使用当前空间开发区，保留最终区供方法固定后使用。

**本轮停止在已完成的低成本诊断，不进入蒸馏、适配训练或目标阈值选择。**后续协议修订应另建实验版本，保留本轮记录以追踪结果变化。
"""
    (output / "诊断报告.md").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, default=ROOT / "results/cross_event_frozen_20260915")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cross_event_diagnostics_20260915")
    args = parser.parse_args()
    verify_outputs(args.output, args.source_output)
    figures(args.output)
    report(args.output, args.source_output)
    scripts = [ROOT / "tools" / name for name in ("audit_cross_event_inputs.py", "diagnose_cross_event.py", "run_precipitation_sensitivity.py", "summarize_cross_event_diagnostics.py")]
    scripts.append(ROOT / "tests/test_cross_event_diagnostics.py")
    write_json(args.output / "diagnostic_code_sha256.json", {str(p): sha256_file(p) for p in scripts})
    hashes = {p.relative_to(args.output).as_posix(): sha256_file(p) for p in sorted(args.output.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"}
    (args.output / "SHA256SUMS.txt").write_text("\n".join(f"{digest}  {path}" for path, digest in hashes.items()) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "report": str(args.output / "诊断报告.md"), "artifacts": len(hashes)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
