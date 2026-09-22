"""Independently verify saved predictions and rebuild the report without inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cross_event import write_csv, write_json
from src.dataset_bundle import sha256_file

NAMES = {"baseline": "原始 Transformer", "assisted": "参数辅助 Transformer"}
COLORS = {"baseline": "#2869a6", "assisted": "#cb503c"}


def inspect_artifacts(output, data_root):
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    identity = json.loads((output / "run_identity.json").read_text(encoding="utf-8"))
    stored = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if len(stored) != 4 or manifest["final_holdout_predicted"] or manifest["final_holdout_scored"]:
        raise AssertionError("Expected four development-only evaluations.")
    for path, digest in identity["protected_source_files_sha256"].items():
        if sha256_file(path) != digest:
            raise AssertionError(f"Source artifact changed: {path}")
    for path, digest in identity["implementation_sha256"].items():
        if sha256_file(path) != digest:
            raise AssertionError(f"Evaluation implementation changed: {path}")
    split_lock = json.loads((output / "spatial_split_lock.json").read_text(encoding="utf-8"))
    events, checks, delta_rows, parameter_rows = {}, {}, [], []
    for event in manifest["split_summary"]:
        if sha256_file(output / "splits" / f"{event}.csv") != split_lock["manifest_sha256"][event]:
            raise AssertionError("Spatial manifest changed after locking.")
        split = pd.read_csv(output / "splits" / f"{event}.csv", keep_default_na=False)
        table = pd.read_csv(output / "predictions" / f"{event}_development.csv", keep_default_na=False)
        with np.load(output / "predictions" / f"{event}_development.npz", allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        rows = data["row_indices"]
        expected = np.flatnonzero(split["partition"].to_numpy() == "development")
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(data["sample_ids"], split["sample_id"].to_numpy()[rows])
        np.testing.assert_array_equal(table["sample_id"], data["sample_ids"])
        np.testing.assert_array_equal(table["array_row_index"], rows)
        np.testing.assert_array_equal(table["spatial_block_id"], data["spatial_block_id"])
        # Only select development labels; final labels are not summarized or scored.
        truth = np.load(data_root / event / "labels.npy", mmap_mode="r", allow_pickle=False)[rows]
        np.testing.assert_array_equal(data["labels"], truth)
        np.testing.assert_array_equal(table["label"], truth)
        if table["partition"].unique().tolist() != ["development"] or not (table["threshold"] == .5).all():
            raise AssertionError("Prediction partition/threshold mismatch.")
        if not np.isfinite(data["phi_rad"]).all() or not np.isfinite(data["cohesion_per_thickness_kpa_per_m"]).all():
            raise AssertionError("Nonfinite physical parameters.")
        with np.load(output / "parameters" / f"{event}_development.npz", allow_pickle=False) as parameters:
            np.testing.assert_array_equal(parameters["sample_ids"], data["sample_ids"])
            np.testing.assert_array_equal(parameters["parameters"][:, 0], data["phi_rad"])
            np.testing.assert_array_equal(parameters["parameters"][:, 1], data["cohesion_per_thickness_kpa_per_m"])
        source_index = pd.read_csv(data_root / event / "sample_index.csv", keep_default_na=False)
        for column in ("strict_label", "constructed_negative", "waveform_record_id"):
            np.testing.assert_array_equal(table[column].astype(str), source_index[column].iloc[rows].astype(str))
        event_checks = {}
        for name in NAMES:
            p, logit = data[name + "_probabilities"], data[name + "_logits"]
            if not np.isfinite(logit).all():
                raise AssertionError("Nonfinite logits.")
            np.testing.assert_allclose(p, expit(logit.astype(np.float64)), rtol=2e-6, atol=2e-7)
            np.testing.assert_array_equal(table[name + "_probabilities"].to_numpy(dtype=np.float32), p)
            np.testing.assert_array_equal(table[name + "_logits"].to_numpy(dtype=np.float32), logit)
            np.testing.assert_array_equal(table[name + "_prediction"], p > .5)
            tn, fp, fn, tp = (int(v) for v in metrics.confusion_matrix(truth, p > .5, labels=[0, 1]).ravel())
            # Independent formulas and library calls, not the evaluation helper.
            recomputed = {"auc": metrics.roc_auc_score(truth, p), "ap": metrics.average_precision_score(truth, p),
                          "binary_accuracy": (tp + tn) / len(truth), "f1": 2 * tp / (2 * tp + fp + fn),
                          "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.,
                          "binary_io_u": tp / (tp + fn + fp), "fpr": fp / (fp + tn),
                          "tn": tn, "fp": fp, "fn": fn, "tp": tp}
            recorded = next(r for r in stored if r["event"] == event and r["model"] == name)
            for key, value in recomputed.items():
                if not np.isclose(value, recorded[key], rtol=0, atol=1e-12):
                    raise AssertionError(f"Metric mismatch: {event} {name} {key}")
            event_checks[name] = {"rows": len(truth), "all_metrics_recomputed": True,
                                 "confusion_matrix_tn_fp_fn_tp": [tn, fp, fn, tp],
                                 "auc_from_logits_for_numerical_diagnostic": float(metrics.roc_auc_score(truth, logit))}
        a, b = (next(r for r in stored if r["event"] == event and r["model"] == name) for name in NAMES)
        delta_rows.append({"event": event, **{key: b[key] - a[key] for key in
                                             ("auc", "ap", "f1", "recall", "precision", "binary_accuracy", "binary_io_u", "fpr")}})
        parameter_rows.append({"event": event, "samples": len(rows),
                               "phi_at_network_lower_bound_fraction": float((data["phi_rad"] == .5).mean()),
                               "cohesion_per_thickness_zero_fraction": float((data["cohesion_per_thickness_kpa_per_m"] == 0).mean()),
                               "phi_median_rad": float(np.median(data["phi_rad"])),
                               "q_median_kpa_per_m": float(np.median(data["cohesion_per_thickness_kpa_per_m"]))})
        checks[event] = event_checks
        events[event] = data
    write_csv(output / "assisted_minus_baseline.csv", delta_rows)
    write_csv(output / "diagnostics/proxy_boundary_fractions.csv", parameter_rows)
    verification = {"status": "passed", "main_groups_verified": 4, "source_artifacts_unchanged": True,
                    "inference_implementation_hashes_unchanged": True, "locked_splits_unchanged": True,
                    "csv_npz_ids_labels_logits_probabilities_predictions_agree": True,
                    "no_final_holdout_or_buffer_predictions": True, "events": checks}
    write_json(output / "verification.json", verification)
    return manifest, stored, events, delta_rows, parameter_rows


def plots(output, events):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), constrained_layout=True)
    for i, (event, data) in enumerate(events.items()):
        y = data["labels"]
        for name, label in (("baseline", "Original"), ("assisted", "Parameter-assisted")):
            p = data[name + "_probabilities"]
            fpr, tpr, _ = metrics.roc_curve(y, p)
            precision, recall, _ = metrics.precision_recall_curve(y, p)
            axes[i, 0].plot(fpr, tpr, color=COLORS[name], lw=1.8, label=f"{label}: AUC {metrics.roc_auc_score(y, p):.4f}")
            axes[i, 1].plot(recall, precision, color=COLORS[name], lw=1.8, label=f"{label}: AP {metrics.average_precision_score(y, p):.4f}")
        axes[i, 0].plot([0, 1], [0, 1], ls="--", color=".65", lw=1)
        axes[i, 1].axhline(y.mean(), ls="--", color=".65", lw=1, label=f"Prevalence {y.mean():.3f}")
        for j in (0, 1):
            axes[i, j].set(xlim=(0, 1), ylim=(0, 1.02), title=f"{event} | development n={len(y):,}")
            axes[i, j].legend(loc="best", fontsize=8)
            axes[i, j].grid(alpha=.12)
        axes[i, 0].set(xlabel="False positive rate", ylabel="True positive rate (recall)")
        axes[i, 1].set(xlabel="Recall", ylabel="Precision")
    fig.suptitle("Frozen Nepal checkpoints: cross-event development evaluation", fontsize=14)
    fig.savefig(output / "roc_pr_curves.png", dpi=240)
    fig.savefig(output / "roc_pr_curves.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.2), constrained_layout=True)
    for ax, event in zip(axes, events):
        table = pd.read_csv(output / "splits" / f"{event}.csv")
        for part, color, label in (("development", "#277eaa", "Development"), ("buffer", "#e0a127", "1 km buffer"), ("final_holdout", "#675c93", "Final holdout (unscored)")):
            subset = table.loc[table["partition"] == part]
            ax.scatter(subset["longitude"], subset["latitude"], s=.7, c=color, label=f"{label}: {len(subset):,}", rasterized=True)
        ax.set(xlabel="Longitude (WGS84)", ylabel="Latitude (WGS84)", title=event)
        ax.set_aspect(1 / np.cos(np.deg2rad(table["latitude"].mean())))
        ax.legend(markerscale=6, fontsize=8)
    fig.suptitle("Geographic partitions fixed before target inference", fontsize=14)
    fig.savefig(output / "spatial_partitions.png", dpi=240)
    plt.close(fig)


def report(output, manifest, records, deltas, proxies):
    checks = json.loads((output / "execution_checks.json").read_text(encoding="utf-8"))
    source = json.loads((output / "source_audit.json").read_text(encoding="utf-8"))
    max_error = max(v["max_absolute_probability_difference"] for e in checks.values() for v in e["models"].values())
    lines = ["# 冻结 Nepal 模型的 Noto / Kaikōura 跨事件实验", "",
             "四组推理已完成，模型训练更新次数为 0。所有主结果来自锁定的目标开发区，阈值沿用 Nepal 的 **p > 0.5**。", "",
             "## 1. 主要结果", "",
             "| 事件 | 模型 | N | AUC | AP | F1 | Precision | Recall | Accuracy | IoU | FPR |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    keys = ("auc", "ap", "f1", "precision", "recall", "binary_accuracy", "binary_io_u", "fpr")
    for row in records:
        lines.append(f"| {row['event']} | {NAMES[row['model']]} | {row['n_samples']:,} | " + " | ".join(f"{row[k]:.6f}" for k in keys) + " |")
    lines += ["", "| 事件 | 模型 | TN | FP | FN | TP |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in records:
        lines.append(f"| {row['event']} | {NAMES[row['model']]} | {row['tn']:,} | {row['fp']:,} | {row['fn']:,} | {row['tp']:,} |")
    lines += ["", "| 事件 | ΔAUC | ΔAP | ΔF1 | ΔRecall | ΔFPR |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in deltas:
        lines.append(f"| {row['event']} | " + " | ".join(f"{row[k]:+.6f}" for k in ("auc", "ap", "f1", "recall", "fpr")) + " |")
    lines += ["", "差值为辅助版减原始版。Precision 在没有正类预测时按现有 sklearn 规则记为 0。AP 使用 average_precision_score，并非梯形积分 PR-AUC。", "",
              "**本轮结论：两个模型在目标开发区都出现明显退化，尚不支持把辅助版当作已具备跨事件优势的教师。** Noto 的辅助版 AUC 和 F1 下降，AP 略升；Kaikōura 的辅助版 AUC/AP 上升，但最高概率仍低于 0.5，所有样本都预测为负类，召回率为 0。FPR 低在这里伴随着大量漏报，不能单独视作改善。", "",
              "四组 AUC 均低于 0.5，AP 均低于各自开发区正类比例；现象并非只涉及阈值。没有根据目标标签反转概率、重新定阈值、校准或训练。", "",
              "## 2. 固定空间划分", "",
              "只用经纬度、既有 10 km 块编号及块内样本数：按原始投影坐标北向、再东向降序排列完整块，累计保留至少 20% 样本。开发区与保留块边界之间排除 1 km 缓冲样本。划分不使用标签或模型输出，首次运行前写入带哈希的锁文件。", "",
              "| 事件 | 开发区 | 缓冲区 | 最终保留区 | 最终块数 | 开发/保留样本最小距离 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for event, info in manifest["split_summary"].items():
        c = info["counts"]
        lines.append(f"| {event} | {c['development']:,} | {c['buffer']:,} | {c['final_holdout']:,} | {info['final_blocks']} | {info['minimum_development_final_sample_distance_m']:.1f} m |")
    lines += ["", "Noto 使用 EPSG:6675，Kaikōura 使用 EPSG:2193；索引文件坐标均为 EPSG:4326，经度在前。最终保留区和缓冲区没有预测或计分。本次结果已用于诊断，因此明确属于开发评价。空间隔离不代表台站波形独立：Noto 开发区使用 7 条共享记录，Kaikōura 开发区使用 3 条，数据包后者全域共有 6 条。", "",
              "## 3. 模型、预处理与有效性核查", "",
              "- 从同一 Nepal 实验目录加载 baseline/best.pt、assisted/best.pt 和 inverse_parameters.pt，均为 float32 冻结推理；BatchNorm 使用保存的统计量，Dropout 关闭。", 
              "- PINN 只接收目标开发区的 12 项静态数值特征，使用 checkpoint 中的 Nepal 均值/方差转换；目标表不包含 Landslide 标签。输出按 phi（rad）、c/t（kPa/m）顺序传入辅助模型。",
              "- 静态 Transformer 输入沿用实际 bundle 训练路径的原始 12 列；波形仅从 [N,3,6513] 转为 [N,6513,3] 并转 float32。保存配置中的旧 normalize=true 字段在该 bundle 路径中没有实际变换，不能据此新增标准化。",
              "- 辅助参数使用 checkpoint 中的 Nepal 优化训练区均值/标准差，已逐项核对；没有在目标数据 fit 标准化器或缺失值处理器。数据包内必要输入均有限值。",
              "- 当前 PINN 为不含岩性的 12 数值特征版本；两地缺少 GLG，不补造地质类别，也不使用旧的含岩性估计器。",
              f"- 两个 Transformer 的 Nepal 测试 ID 和顺序完全一致（{source['source_test_samples']:,} 行）；PINN 拟合 {source['inverse_fit_samples']:,}、内部选择 {source['inverse_selection_samples']:,} 行，均属于 Transformer 优化训练区，与外层验证/测试集交集为 0。",
              "- 两个 checkpoint 各抽取 64 个 Nepal 测试样本重新前向，均与原保存概率一致（允许 float32 数值误差）。全部 4,973 行源域保存预测的 ID/标签也已核对。",
              f"- 每个模型单独缓存共享波形的编码，使用完整 6513 点及全部注意力键。Noto 每版验证 38 行、Kaikōura 每版验证 34 行，覆盖每条开发区台站记录；与原始完整 forward 的最大概率差为 {max_error:.3g}。",
              "- 重新从导出的 CSV/NPZ 核对所有样本 ID、行号、标签、logits、概率、预测和混淆矩阵；四组全部指标重算通过。模型权重、运行统计及源域文件哈希均未变化。", "",
              "## 4. 已观察到的输入与参数分布差异", "",
              "以下是观察到的分布差异，不能单凭它们确定因果，也不能据此擅自换算单位。Nepal 原始降水统计窗口、曲率算法、NDVI 产品日期、土壤深度及部分单位仍缺少源资料确认。", "",
              "| 项目 | Nepal 优化训练区 | Noto 开发区 | Kaikōura 开发区 |", "| --- | ---: | ---: | ---: |"]
    profiles = {event: pd.read_csv(output / "diagnostics" / f"{event}_feature_shift.csv").set_index("feature") for event in checks}
    for feature, label in (("Prc_m", "Prc_m 中位数（原存储值）"), ("Bdod_m", "Bdod_m 中位数（原存储值）")):
        lines.append(f"| {label} | {profiles['noto'].loc[feature, 'source_optimization_median']:.4f} | {profiles['noto'].loc[feature, 'target_development_median']:.4f} | {profiles['Kaikōura'].loc[feature, 'target_development_median']:.4f} |")
    lines += [f"| Prc_m 超出 Nepal 训练值域的比例 | — | {profiles['noto'].loc['Prc_m', 'target_outside_source_range_fraction']:.1%} | {profiles['Kaikōura'].loc['Prc_m', 'target_outside_source_range_fraction']:.1%} |", "",
              "| 事件 | phi 等于网络下界 0.5 rad 的比例 | c/t 等于 0 的比例 |", "| --- | ---: | ---: |"]
    for row in proxies:
        lines.append(f"| {row['event']} | {row['phi_at_network_lower_bound_fraction']:.3%} | {row['cohesion_per_thickness_zero_fraction']:.3%} |")
    lines += ["", "代理参数大量落在网络输出下界，说明需要优先检查估计器在当前目标输入上的可靠性。0.5 rad 是当前网络实现的下界（约 28.65°），不是独立测得的目标土体摩擦角。", "",
              "波形层面，目标数据为速度 m/s、E/N/U、100 Hz、6513 点，但有效频带只有 0.25–1.5 Hz；Nepal 的原始采集方向/单位和有效频带只有既有解释，缺少原始采集资料独立核实。因此本轮属于现有交付输入下的直接迁移诊断，不能宣称输入物理定义已全部一致。", "",
              "Kaikōura 的开发区负类为 40,985 个构造弱负标签；其严格标签为 -1。指标使用交付的普通 0/1 标签，并保留 strict_label 与 constructed_negative 字段供后续审计。", "",
              "**建议下一步先核查输入定义与代理参数的跨域可靠性，再决定适配路线。当前结果不足以支持立即开展教师蒸馏。** 本次没有新增训练、蒸馏、消融或置信区间实验。", "",
              "## 5. 文件与复现", "",
              "- metrics.csv / metrics.json：四组主指标。",
              "- assisted_minus_baseline.csv：同事件、同样本的成对指标差值。",
              "- predictions/*_development.csv 与 NPZ：事件、ID、空间块、标签、两版概率与 logits、phi、c/t；CSV 额外包含位置、弱标签和台站字段。",
              "- parameters/*_development.npz：本次用冻结 Nepal PINN 在目标开发区实际生成的参数。",
              "- splits/*.csv、spatial_split_lock.json：全样本的空间分区，仅包含位置和身份，不导出保留区标签。",
              "- source_audit.json、preprocessing.json、input_compatibility.json、execution_checks.json、verification.json：有效性、预处理、输入语义与推理验证。",
              "- diagnostics/：12 特征分布差异、参数与分数分布、10 km 块指标。",
              "- run_identity.json、run_manifest.json：代码、模型、数据哈希与运行版本。",
              "- roc_pr_curves.png / SVG、spatial_partitions.png：曲线与空间划分图。", "",
              "在 TransformerLandslide-main/TransformerLandslide-main 目录执行：", "", "```powershell",
              "D:\\python\\python.exe -u -X utf8 tools/run_cross_event_evaluation.py",
              "D:\\python\\python.exe -u -X utf8 tools/summarize_cross_event_evaluation.py",
              "D:\\python\\python.exe -u -X utf8 -m unittest discover -s tests -p test_cross_event.py -v", "```", "",
              "第一次仅固定划分可加 --prepare-only。重跑会验证原有划分和运行配置；参数或输入变化会拒绝覆盖，需保留已锁定空间划分并使用独立输出目录。汇总脚本只读取已保存预测，不重新推理。", "",
              "## 6. 指标与协议参考", "",
              "沿用训练预处理、只 transform 目标输入以及把开发数据与最终测试数据分开的依据见 [scikit-learn 数据泄漏与一致预处理说明](https://scikit-learn.org/stable/common_pitfalls.html)。固定判定规则见 [分类阈值说明](https://scikit-learn.org/stable/modules/classification_threshold.html)。AP 定义见 [average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)。"]
    (output / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "params/cross_event_frozen_20260915.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output, data_root = ROOT / config["output_dir"], ROOT / config["dataset_root"]
    manifest, rows, events, deltas, proxies = inspect_artifacts(output, data_root)
    plots(output, events)
    report(output, manifest, rows, deltas, proxies)
    write_json(output / "report_source.json", {"script": str(Path(__file__).resolve()), "sha256": sha256_file(__file__)})
    # Complete output checksums, excluding only this checksum list and transient lock.
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name not in ("SHA256SUMS.txt", "worker.lock"))
    (output / "SHA256SUMS.txt").write_text("\n".join(f"{sha256_file(path)}  {path.relative_to(output).as_posix()}" for path in files) + "\n", encoding="utf-8")
    print(json.dumps({"verification": "passed", "groups": 4, "report": str(output / "实验报告.md"), "proxy_diagnostics": proxies}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
