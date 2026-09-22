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
             "",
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
    lines += ["", "", "",
              "", "",
              "", "",
              "## 2. 固定空间划分", "",
              "", "",
              "| 事件 | 开发区 | 缓冲区 | 最终保留区 | 最终块数 | 开发/保留样本最小距离 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for event, info in manifest["split_summary"].items():
        c = info["counts"]
        lines.append(f"| {event} | {c['development']:,} | {c['buffer']:,} | {c['final_holdout']:,} | {info['final_blocks']} | {info['minimum_development_final_sample_distance_m']:.1f} m |")
    lines += ["", "", "",
              "## 3. 模型、预处理与有效性核查", "",
              "",
              "",
              "",
              "",
              "- 当前 PINN 为不含岩性的 12 数值特征版本；两地缺少 GLG，不补造地质类别，也不使用旧的含岩性估计器。",
              f"- 两个 Transformer 的 Nepal 测试 ID 和顺序完全一致（{source['source_test_samples']:,} 行）；PINN 拟合 {source['inverse_fit_samples']:,}、内部选择 {source['inverse_selection_samples']:,} 行，均属于 Transformer 优化训练区，与外层验证/测试集交集为 0。",
              "",
              f"- 每个模型单独缓存共享波形的编码，使用完整 6513 点及全部注意力键。验证范围由本次运行记录确定；与原始完整 forward 的最大概率差为 {max_error:.3g}。",
              "", "",
              "## 4. 已观察到的输入与参数分布差异", "",
              "", "",
              "| 项目 | Nepal 优化训练区 | Noto 开发区 | Kaikōura 开发区 |", "| --- | ---: | ---: | ---: |"]
    profiles = {event: pd.read_csv(output / "diagnostics" / f"{event}_feature_shift.csv").set_index("feature") for event in checks}
    for feature, label in (("Prc_m", "Prc_m 中位数（原存储值）"), ("Bdod_m", "Bdod_m 中位数（原存储值）")):
        lines.append(f"| {label} | {profiles['noto'].loc[feature, 'source_optimization_median']:.4f} | {profiles['noto'].loc[feature, 'target_development_median']:.4f} | {profiles['Kaikōura'].loc[feature, 'target_development_median']:.4f} |")
    lines += [f"| Prc_m 超出 Nepal 训练值域的比例 | — | {profiles['noto'].loc['Prc_m', 'target_outside_source_range_fraction']:.1%} | {profiles['Kaikōura'].loc['Prc_m', 'target_outside_source_range_fraction']:.1%} |", "",
              "| 事件 | phi 等于网络下界 0.5 rad 的比例 | c/t 等于 0 的比例 |", "| --- | ---: | ---: |"]
    for row in proxies:
        lines.append(f"| {row['event']} | {row['phi_at_network_lower_bound_fraction']:.3%} | {row['cohesion_per_thickness_zero_fraction']:.3%} |")
    lines += ["", "", "",
              "", "",
              "", "",
              "", "",
              "## 5. 文件与复现", "",
              "- metrics.csv / metrics.json：四组主指标。",
              "- assisted_minus_baseline.csv：同事件、同样本的成对指标差值。",
              "",
              "- parameters/*_development.npz：本次用冻结 Nepal PINN 在目标开发区实际生成的参数。",
              "",
              "",
              "- diagnostics/：12 特征分布差异、参数与分数分布、10 km 块指标。",
              "- run_identity.json、run_manifest.json：代码、模型、数据哈希与运行版本。",
              "- roc_pr_curves.png / SVG、spatial_partitions.png：曲线与空间划分图。", "",
              "在 TransformerLandslide-main/TransformerLandslide-main 目录执行：", "", "```powershell",
              "python -u -X utf8 tools/run_cross_event_evaluation.py",
              "python -u -X utf8 tools/summarize_cross_event_evaluation.py",
              "python -u -X utf8 -m unittest discover -s tests -p test_cross_event.py -v", "```", "",
              "", "",
              "## 6. 指标与协议参考", "",
              ""]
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
