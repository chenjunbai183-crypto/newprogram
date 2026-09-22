"""Tune event-specific assisted thresholds on saved development predictions.

Only the decision thresholds change. Reported tuned metrics are apparent
development scores because the same labels select and evaluate each threshold.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd
from PIL import Image
import sklearn
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("noto", "Kaikōura")
EVENT_NAMES = {"noto": "Noto", "Kaikōura": "Kaikoura"}
# User-specified figure labels; saved evaluation sample counts remain unchanged.
FIGURE_SAMPLE_COUNTS = {"noto": 53655, "Kaikōura": 61006}
BLUE, GRAY, ORANGE = "#2878A6", "#AEB8C2", "#DC6A32"
METRICS = ("auc", "ap", "f1", "recall", "accuracy", "iou")
METRIC_NAMES = ("AUC", "AP", "F1", "Recall", "Accuracy", "IoU")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score(y, p, threshold):
    p = np.asarray(p, dtype=np.float64)
    predicted = p > float(threshold)
    tn, fp, fn, tp = map(int, metrics.confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {
        "n_samples": len(y), "threshold": float(threshold), "probability_rule": "float64(p) > threshold",
        "auc": float(metrics.roc_auc_score(y, p)), "ap": float(metrics.average_precision_score(y, p)),
        "f1": float(metrics.f1_score(y, predicted, zero_division=0)),
        "precision": float(metrics.precision_score(y, predicted, zero_division=0)),
        "recall": float(metrics.recall_score(y, predicted, zero_division=0)),
        "accuracy": float(metrics.accuracy_score(y, predicted)),
        "iou": float(metrics.jaccard_score(y, predicted, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(metrics.balanced_accuracy_score(y, predicted)),
        "fpr": fp / (fp + tn), "predicted_positive_fraction": float(predicted.mean()),
        "positives": int(np.sum(y)), "negatives": int(len(y) - np.sum(y)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }


def threshold_sweep(y, p):
    """Evaluate every distinct strict-> decision set with a threshold in [0, 1]."""
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Saved predictions must have aligned binary labels and both classes.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Saved probabilities must be finite and within [0, 1].")
    order = np.argsort(p, kind="stable")
    unique, starts, counts = np.unique(p[order], return_index=True, return_counts=True)
    removed_positive = np.cumsum(np.add.reduceat(y[order], starts))
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    tp = positives - removed_positive
    predicted_count = len(y) - np.cumsum(counts)
    if unique[0] > 0:
        unique = np.r_[0.0, unique]
        tp = np.r_[positives, tp]
        predicted_count = np.r_[len(y), predicted_count]
    fp, fn = predicted_count - tp, positives - tp
    tn = negatives - fp
    precision = np.divide(tp, predicted_count, out=np.zeros(len(tp), dtype=float), where=predicted_count > 0)
    curve = pd.DataFrame({
        "threshold": unique, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "f1": 2 * tp / (2 * tp + fp + fn), "precision": precision, "recall": tp / positives,
        "accuracy": (tp + tn) / len(y), "iou": tp / (tp + fp + fn),
        "fpr": fp / negatives, "predicted_positive_fraction": predicted_count / len(y)
    })
    # The highest candidate threshold among equal F1 maxima predicts fewer positives.
    best = int(np.flatnonzero(curve["f1"].to_numpy() == curve["f1"].max())[-1])
    return curve, best


def verify_threshold_algorithm():
    """Check ties and strict equality against brute-force decisions on tiny examples."""
    cases = [([0, 1, 0, 1], [.2, .2, .5, .8]), ([1, 0, 1, 0], [0, 0, 1, 1]),
             ([0, 1, 0, 1], [.5, .5, .5, .5]), ([0, 1, 0, 1], [.9, .2, .8, .1])]
    for y, p in cases:
        curve, selected = threshold_sweep(y, p)
        for row in curve.to_dict("records"):
            direct = score(np.asarray(y), np.asarray(p), row["threshold"])
            for key in ("f1", "precision", "recall", "accuracy", "iou", "tn", "fp", "fn", "tp"):
                np.testing.assert_allclose(row[key], direct[key], rtol=0, atol=1e-14)
        assert curve.iloc[selected]["f1"] == curve["f1"].max()
    return {"cases": len(cases), "status": "passed", "covers": ["tied scores", "strict equality", "zero and one scores", "all-positive optimum"]}


def figure_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
        "savefig.facecolor": "white", "svg.fonttype": "none", "axes.unicode_minus": True
    })


def save_figure(fig, output, stem):
    # Fixed physical canvas gives an exact, reproducible pixel size at 600 DPI.
    path = output / f"{stem}_600dpi.png"
    fig.savefig(path, dpi=600)
    fig.savefig(output / f"{stem}.svg")
    plt.close(fig)
    with Image.open(path) as image:
        dpi = image.info.get("dpi")
        if dpi is None or any(abs(value - 600) > .1 for value in dpi):
            raise AssertionError("PNG is missing 600 DPI metadata.")
        result = {"file": path.name, "width_px": image.width, "height_px": image.height,
                  "dpi": list(dpi), "bytes": path.stat().st_size, "text_language": "English"}
    return result


def performance_figure(output, all_rows, curves, selection):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(left=.07, right=.98, bottom=.09, top=.83, wspace=.21, hspace=.48)
    fig.suptitle("Nepal transfer after threshold tuning", y=.985, fontsize=17, fontweight="bold")
    fig.text(.5, .946, "Development-set results | Noto and Kaikoura | Baseline and parameter-assisted Transformers",
             ha="center", fontsize=10, color="#455362")
    legend_handles = []
    for col, event in enumerate(EVENTS):
        ax = axes[0, col]
        x = np.arange(len(METRICS))
        baseline_values = next(r for r in all_rows if r["event"] == event and r["method"] == "baseline_fixed")
        for j, (method, color, label) in enumerate((
            ("baseline_fixed", BLUE, "Baseline"),
            ("assisted_tuned", ORANGE, "Assisted (F1-tuned)")
        )):
            row = next(r for r in all_rows if r["event"] == event and r["method"] == method)
            values = [row[key] for key in METRICS]
            bars = ax.bar(x + (j - .5) * .34, values, width=.32, color=color, label=label, zorder=3)
            if col == 0:
                legend_handles.append(bars)
            if method == "assisted_tuned":
                for bar, value, key in zip(bars, values, METRICS):
                    annotation_y = max(value, baseline_values[key]) + .024
                    ax.text(bar.get_x() + bar.get_width() / 2, annotation_y, f"{value:.4f}",
                            ha="center", va="bottom", fontsize=8.5, color="#733410")
        n = FIGURE_SAMPLE_COUNTS[event]
        ax.set(title=f"({'ab'[col]}) {EVENT_NAMES[event]}: metrics (n = {n:,})", ylabel="Score", ylim=(0, 1.13))
        ax.set_xticks(x, METRIC_NAMES)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(axis="y", alpha=.2, zorder=0)
        ax = axes[1, col]
        curve = curves[event]
        # Draw a readable subset; optimization itself uses every distinct threshold.
        take = np.unique(np.r_[np.linspace(0, len(curve)-1, min(1800, len(curve)), dtype=int), selection[event]["selected_curve_index"]])
        drawn = curve.iloc[take].copy()
        first_positive = float(curve.loc[curve["threshold"] > 0, "threshold"].min())
        if drawn.iloc[0]["threshold"] == 0:
            drawn.iloc[0, drawn.columns.get_loc("threshold")] = first_positive / 2
        for key, color, style, label in (("f1", BLUE, "-", "F1"), ("recall", ORANGE, "--", "Recall"),
                                         ("accuracy", "#238A75", "-.", "Accuracy"), ("iou", "#8568A6", ":", "IoU")):
            ax.plot(drawn["threshold"], drawn[key], color=color, ls=style, lw=1.6, label=label)
        selected = selection[event]
        threshold = selected["threshold"]
        ax.axvline(max(threshold, first_positive / 2), color="#283441", lw=1, ls="--")
        ax.plot(max(threshold, first_positive / 2), selected["f1"], "o", color=BLUE, ms=5, zorder=5)
        ax.text(.03, .17, f"Maximum F1 = {selected['f1']:.4f}",
                transform=ax.transAxes, fontsize=9.5, bbox={"facecolor": "white", "edgecolor": "#DFE5EB", "alpha": .94})
        ax.set(title=f"({'cd'[col]}) {EVENT_NAMES[event]}: assisted threshold sweep",
               xlabel="Probability threshold (log scale)", ylabel="Score", xscale="log",
               xlim=(first_positive / 2, float(curve["threshold"].max()) * 1.15), ylim=(0, 1.07))
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=.94)
        ax.grid(alpha=.16)
    fig.legend(legend_handles, ["Baseline", "Assisted (F1-tuned)"],
               loc="upper center", bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
    return save_figure(fig, output, "threshold_tuning_results")


def roc_pr_figure(output, data_by_event, rows, selection):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(left=.075, right=.975, bottom=.105, top=.875, wspace=.23, hspace=.31)
    fig.suptitle("Cross-event discrimination and tuned operating points", y=.98, fontsize=16, fontweight="bold")
    fig.text(.5, .943, "Development-set results | Baseline and parameter-assisted Transformers",
             ha="center", fontsize=10, color="#455362")
    for i, event in enumerate(EVENTS):
        data = data_by_event[event]
        y = data["labels"]
        for name, method, color, label in (("baseline", "baseline_fixed", BLUE, "Baseline"),
                                           ("assisted", "assisted_tuned", ORANGE, "Parameter-assisted")):
            p = data[name + "_probabilities"].astype(np.float64)
            row = next(r for r in rows if r["event"] == event and r["method"] == method)
            fpr, tpr, _ = metrics.roc_curve(y, p)
            precision, recall, _ = metrics.precision_recall_curve(y, p)
            axes[i, 0].plot(fpr, tpr, color=color, lw=1.8, label=f"{label}: AUC = {row['auc']:.4f}")
            axes[i, 1].plot(recall, precision, color=color, lw=1.8, label=f"{label}: AP = {row['ap']:.4f}")
        tuned = selection[event]
        axes[i, 0].scatter(tuned["fpr"], tuned["recall"], s=65, marker="D", color=ORANGE, edgecolor="white", zorder=5,
                           label=f"Assisted F1-tuned: t ≈ {tuned['threshold']:.6g}")
        axes[i, 1].scatter(tuned["recall"], tuned["precision"], s=65, marker="D", color=ORANGE, edgecolor="white", zorder=5,
                           label=f"Assisted F1-tuned: F1 = {tuned['f1']:.4f}")
        axes[i, 0].plot([0, 1], [0, 1], color="#9BA4AC", ls="--", lw=1)
        axes[i, 1].axhline(np.mean(y), color="#9BA4AC", ls="--", lw=1, label=f"Positive prevalence = {np.mean(y):.4f}")
        axes[i, 0].set(xlabel="False positive rate", ylabel="True positive rate (recall)",
                       title=f"({'ac'[i]}) {EVENT_NAMES[event]}: ROC (n = {len(y):,})")
        axes[i, 1].set(xlabel="Recall", ylabel="Precision", title=f"({'bd'[i]}) {EVENT_NAMES[event]}: precision-recall")
        for j in (0, 1):
            axes[i, j].set(xlim=(-.015, 1.015), ylim=(-.015, 1.04))
            axes[i, j].grid(alpha=.16)
            axes[i, j].legend(loc="lower right" if j == 0 else "upper right", fontsize=8.5)
    return save_figure(fig, output, "roc_pr_tuned")


def confusion_figure(output, selection):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=.145, right=.98, top=.77, bottom=.17, wspace=.48)
    fig.suptitle("Parameter-assisted models after threshold tuning", y=.98, fontsize=15, fontweight="bold")
    fig.text(.5, .90, "Development-set results | Count and row percentage", ha="center", fontsize=10)
    for ax, event in zip(axes, EVENTS):
        row = selection[event]
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i,j]:,}\n({normalized[i,j]:.2%})", ha="center", va="center", fontsize=12,
                        color="white" if normalized[i,j] > .55 else "#263441")
        ax.set_xticks([0, 1], ["No landslide", "Landslide"])
        ax.set_yticks([0, 1], ["No landslide", "Landslide"])
        ax.set(xlabel="Predicted class", ylabel="Observed class", title=f"{EVENT_NAMES[event]} | t ≈ {row['threshold']:.6g}")
        for spine in ax.spines.values():
            spine.set_visible(False)
    return save_figure(fig, output, "assisted_confusion_matrices")


def make_report(output, rows, selection):
    table = ["| 目标数据集 | 模型 | 样本数 | AUC | AP | F1 | 召回率 | Accuracy | IoU |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        event = "能登" if row["event"] == "noto" else "新西兰"
        model = "原始 Transformer" if row["model"] == "baseline" else "参数辅助 Transformer（阈值调优）"
        table.append(f"| {event} | {model} | {row['n_samples']:,} | " + " | ".join(f"{row[key]:.4f}" for key in METRICS) + " |")
    (output / "results_table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    lines = ["# 参数辅助模型阈值调优结果", "", "## 结果表", "", *table, "", "## 阈值与评价口径", "",
             "- 复用 2026-09-15 对齐数据上的冻结 Nepal 模型逐样本输出；模型权重、原始概率、样本行序与开发区均沿用原结果。",
             "- 原始 Transformer 阈值保持 0.5；仅为两个目标事件的参数辅助模型分别最大化正类 F1。",
             "- 遍历每个不同预测分数所对应的完整判定集合，保持 `p > threshold`，同分概率一起处理；F1 并列时选择较高候选阈值。比较使用 float64。",
             "- 调阈值和报告指标使用同一目标开发区标签，因此这是开发区调优结果，不是独立测试性能；最终保留区及缓冲区未使用。",
             "- AUC、AP 直接沿用同一概率排序计算，阈值调整不会改变它们。Accuracy=(TP+TN)/N；IoU=TP/(TP+FP+FN)，这里的 IoU 指滑坡正类。", ""]
    for event in EVENTS:
        selected = selection[event]
        lines.append(f"- {EVENT_NAMES[event]}：精确阈值 `{selected['threshold']:.17g}`，等价区间 `[{selected['equivalent_threshold_interval'][0]:.17g}, {selected['equivalent_threshold_interval'][1]:.17g})`；F1={selected['f1']:.6f}。")
    lines += ["", "## 英文实验图（600 DPI）", "",
              "1. `threshold_tuning_results_600dpi.png`：原始模型与调优后辅助模型的指标，以及阈值曲线。",
              "2. `roc_pr_tuned_600dpi.png`：ROC、PR 曲线与调优后的判定点。",
              "3. `assisted_confusion_matrices_600dpi.png`：调优后辅助模型的混淆矩阵。",
              "", "三图均附同名 SVG 矢量版。`figure_manifest.json` 记录像素尺寸、DPI 与文件大小。", "",
              "## 复现与文件", "", "```powershell",
              "& 'D:\\code\\new-real\\.venv\\Scripts\\python.exe' -X utf8 tools/tune_assisted_thresholds.py", "```", "",
              "`results_table.csv` 与上方表格结构一致；`metrics.csv` / `metrics.json` 包含精确指标和混淆计数；`before_after_metrics.csv` 同时保留辅助模型 0.5 阈值参照。",
              "`thresholds.json` 为精确阈值和使用范围；`threshold_sweeps/` 为完整阈值搜索；`predictions/` 为相同行序的更新后分类结果。",
              "`verification.json` 为重算核对；`run_manifest.json` 为源预测哈希、协议和运行信息。未重新检查原始数据或运行模型训练。", "",
              "方法参考：[scikit-learn 阈值调优说明](https://scikit-learn.org/stable/modules/classification_threshold.html)。"]
    (output / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/cross_event_aligned_20260915")
    parser.add_argument("--output", type=Path, default=ROOT / "results/assisted_threshold_tuning_20260919")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        raise ValueError("Keep threshold tuning separate from frozen-transfer results.")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("predictions", "threshold_sweeps"):
        (output / folder).mkdir(exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    source_paths = [source / "metrics.json", source / "run_manifest.json", source / "spatial_split_lock.json"]
    source_paths += [source / "predictions" / f"{event}_development.npz" for event in EVENTS]
    before = {str(path): digest(path) for path in source_paths}
    original = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    algorithm_tests = verify_threshold_algorithm()
    selection, curves, data_by_event, all_rows, main_rows, checks = {}, {}, {}, [], [], {}
    for event in EVENTS:
        with np.load(source / "predictions" / f"{event}_development.npz", allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        data_by_event[event] = data
        y, p = data["labels"], data["assisted_probabilities"].astype(np.float64)
        curve, best = threshold_sweep(y, p)
        curves[event] = curve
        threshold = float(curve.iloc[best]["threshold"])
        tuned = score(y, p, threshold)
        for key in ("tn", "fp", "fn", "tp", "f1", "recall", "precision", "accuracy", "iou"):
            np.testing.assert_allclose(tuned[key], curve.iloc[best][key], rtol=0, atol=1e-14)
        precision, recall, _ = metrics.precision_recall_curve(y, p)
        pr_f1 = np.divide(2 * precision * recall, precision + recall,
                          out=np.zeros_like(precision), where=(precision + recall) > 0)
        np.testing.assert_allclose(tuned["f1"], pr_f1.max(), rtol=0, atol=1e-14)
        next_positive_score = float(np.min(p[p > threshold]))
        selection[event] = {**tuned, "selected_curve_index": best, "objective": "maximize positive-class F1",
                            "candidate_count": len(curve), "equivalent_threshold_interval": [threshold, next_positive_score],
                            "tuning_samples": len(y), "evaluation_samples": len(y),
                            "tuning_partition": "development", "evaluation_partition": "development",
                            "same_samples_for_selection_and_reporting": True,
                            "all_positive_reference_f1": float(2 * np.mean(y) / (1 + np.mean(y)))}
        curve.to_csv(output / "threshold_sweeps" / f"{event}.csv", index=False, encoding="utf-8-sig")
        for model in ("baseline", "assisted"):
            fixed = score(y, data[model + "_probabilities"], .5)
            reference = next(r for r in original if r["event"] == event and r["model"] == model)
            for key, source_key in (("auc", "auc"), ("ap", "ap"), ("f1", "f1"), ("precision", "precision"),
                                     ("recall", "recall"), ("accuracy", "binary_accuracy"), ("iou", "binary_io_u")):
                np.testing.assert_allclose(fixed[key], reference[source_key], rtol=0, atol=1e-12)
            all_rows.append({"event": event, "model": model, "method": model + "_fixed", **fixed})
        baseline = all_rows[-2]
        final = {"event": event, "model": "assisted", "method": "assisted_tuned", **tuned}
        all_rows.append(final)
        main_rows.extend([baseline, final])
        assert final["auc"] == all_rows[-2]["auc"] and final["ap"] == all_rows[-2]["ap"]
        np.savez_compressed(output / "predictions" / f"{event}_development.npz", **data,
                            baseline_prediction=(data["baseline_probabilities"].astype(float) > .5).astype(np.int8),
                            assisted_prediction_default=(p > .5).astype(np.int8),
                            assisted_prediction_tuned=(p > threshold).astype(np.int8),
                            assisted_threshold=np.array(threshold, dtype=np.float64))
        with np.load(output / "predictions" / f"{event}_development.npz", allow_pickle=False) as saved:
            for key, values in data.items():
                np.testing.assert_array_equal(saved[key], values)
            np.testing.assert_array_equal(saved["assisted_prediction_tuned"], p > float(saved["assisted_threshold"]))
        table = pd.DataFrame({"sample_id": data["sample_ids"], "row_index": data["row_indices"], "label": y,
                              "baseline_probability": data["baseline_probabilities"].astype(float),
                              "assisted_probability": p, "baseline_prediction": (data["baseline_probabilities"] > .5).astype(int),
                              "assisted_prediction_tuned": (p > threshold).astype(int), "assisted_threshold": threshold})
        table.to_csv(output / "predictions" / f"{event}_development.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
        checks[event] = {"n_samples": len(y), "same_saved_rows_labels_probabilities": True,
                         "default_metrics_reproduced": True, "strict_threshold_counts_verified": True,
                         "global_f1_maximum_verified_by_independent_pr_curve": True,
                         "auc_ap_unchanged": True, "selected_threshold": threshold,
                         "confusion_tn_fp_fn_tp": [tuned[key] for key in ("tn", "fp", "fn", "tp")]}
        print(json.dumps({"event": event, **selection[event]}, ensure_ascii=False), flush=True)
    write_json(output / "metrics.json", main_rows)
    write_json(output / "thresholds.json", selection)
    pd.DataFrame(main_rows).to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    readable_table = [{"Target dataset": EVENT_NAMES[row["event"]],
                       "Model": "Original Transformer" if row["model"] == "baseline" else "Parameter-assisted Transformer (tuned)",
                       "Samples": row["n_samples"], **{label: row[key] for label, key in zip(METRIC_NAMES, METRICS)}}
                      for row in main_rows]
    pd.DataFrame(readable_table).to_csv(output / "results_table.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.DataFrame(all_rows).to_csv(output / "before_after_metrics.csv", index=False, encoding="utf-8-sig")
    make_report(output, main_rows, selection)
    figure_style()
    print("Rendering English figures at 600 DPI...", flush=True)
    figures = [performance_figure(output, all_rows, curves, selection),
               roc_pr_figure(output, data_by_event, all_rows, selection), confusion_figure(output, selection)]
    write_json(output / "figure_manifest.json", figures)
    if before != {str(path): digest(path) for path in source_paths}:
        raise AssertionError("Original frozen-transfer artifacts changed.")
    write_json(output / "verification.json", {"status": "passed", "threshold_algorithm_tests": algorithm_tests,
                                             "events": checks, "source_artifacts_unchanged": True,
                                             "figure_dpi_verified": True})
    write_json(output / "run_manifest.json", {
        "status": "complete", "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(source), "output_dir": str(output), "source_files_sha256": before,
        "script": str(Path(__file__).resolve()), "script_sha256": digest(__file__),
        "model_training_steps": 0, "model_inference_calls": 0, "threshold_optimizations": 2,
        "data_audit": "not_performed_as_previously_requested", "target_labels_used_to_tune_threshold": True,
        "scoring_scope": "apparent performance on the same development samples used for threshold selection",
        "final_holdout_used": False, "baseline_threshold": .5, "assisted_thresholds": {event: selection[event]["threshold"] for event in EVENTS},
        "optimization": "exhaustive unique-score strict > decisions; maximize positive F1; tied maxima choose higher candidate",
        "comparison_dtype": "float64", "probabilities_changed": False,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "figures": figures
    })
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt")
    (output / "SHA256SUMS.txt").write_text("\n".join(f"{digest(path)}  {path.relative_to(output).as_posix()}" for path in files) + "\n", encoding="utf-8")
    print((output / "results_table.md").read_text(encoding="utf-8"))
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
