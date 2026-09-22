"""Verify paired saved predictions and publish the waveform ablation tables."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

WORK = Path(r"D:\code\newprogram")
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
BASE = ENGINE / "results/target_local_ln_20260920"
OUT = ENGINE / "results/target_parameter_only_ln_20260920"
sys.path.insert(0, str(ENGINE))
from src.checkpoint import read_checkpoint
from src.cross_event import metric_record, write_json
from src.dataset_bundle import sha256_file
from src.normalization import robust_statistics


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    names = {"noto": "能登", "Kaikōura": "新西兰（Kaikōura）"}
    records, differences, audits, summary = [], [], {}, {}
    for event in names:
        folder, paired = OUT / "runs" / event, BASE / "runs" / event
        state, protocol = read(folder / "progress.json"), read(folder / "protocol.json")
        assert state["state"] == "complete" and state["epochs_completed"] == 20
        assert all(sha256_file(path) == sha for path, sha in read(folder / "input_identity.json").items())
        current, reference = read_checkpoint(folder / "best.pt"), read_checkpoint(paired / "assisted/best.pt")
        assert current["model_type"] == "parameter_only_ln"
        assert not any(k.startswith("encoders.") for k in current["model_state_dict"])
        assert current["model_state_dict"]["mlp.0.weight"].shape == (128, 512)
        assert current["metadata"]["geotechnical"] == reference["metadata"]["geotechnical"]
        for field in ("static_preprocessing", "geotechnical_mean", "geotechnical_scale"):
            assert current["modelparam"][field] == reference["modelparam"][field]
        with np.load(folder / "split_rows.npz", allow_pickle=False) as a, np.load(paired / "split_rows.npz", allow_pickle=False) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
            opt = a["classifier_optimization"].copy()
        covars = np.load(WORK / "Dataset" / event / "covars_extended.npy", mmap_mode="r")
        center, scale, _, _ = robust_statistics(covars[opt])
        np.testing.assert_array_equal(np.asarray(current["modelparam"]["static_preprocessing"]["center"], np.float32), center)
        np.testing.assert_array_equal(np.asarray(current["modelparam"]["static_preprocessing"]["scale"], np.float32), scale)
        history = read(folder / "history.json")
        assert len(history["val_loss"]) == 20 and int(np.argmin(history["val_loss"])) == current["epoch"]
        event_records = []
        for model, path, checkpoint in (("parameters_only", folder, current), ("parameters_plus_nepal_waveform", paired, reference)):
            with np.load(path / "spatial_evaluation_predictions.npz", allow_pickle=False) as a:
                values = {k: a[k].copy() for k in ("sample_ids", "row_indices", "labels", "probabilities", "parameters")}
            if model == "parameters_only":
                first = values
            else:
                for k in ("sample_ids", "row_indices", "labels", "parameters"):
                    np.testing.assert_array_equal(first[k], values[k])
            y, probability = values["labels"].reshape(-1), values["probabilities"].reshape(-1)
            metric = {"event": event, "model": model, "best_epoch": checkpoint["epoch"]+1,
                      **metric_record(y, probability, .5)}
            assert abs(metric["auc"]-roc_auc_score(y, probability)) < 1e-12
            assert abs(metric["ap"]-average_precision_score(y, probability)) < 1e-12
            tn, fp, fn, tp = map(int, confusion_matrix(y, probability > .5, labels=[0, 1]).ravel())
            assert abs(metric["f1"]-2*tp/(2*tp+fp+fn)) < 1e-12
            event_records.append(metric)
            records.append(metric)
        delta = {"event": event, "definition": "with_waveform minus parameters_only"}
        delta.update({key: event_records[1][key]-event_records[0][key]
                      for key in ("auc", "ap", "f1", "precision", "recall", "fpr")})
        differences.append(delta)
        audits[event] = {"paired_rows_labels_parameters_exact": True, "paired_scalers_exact": True,
            "target_scaler_recomputed_exact": True, "selection_best_checkpoint_verified": True,
            "no_waveform_encoder_or_input_columns": True, "saved_metrics_recomputed": True,
            "protected_files_unchanged": True, "training_verification": read(folder / "verification.json")}
        summary[event] = {"protocol": protocol, "state": state, "metrics": event_records, "waveform_gain": delta}
    assert read(ENGINE / "checkpoints/nepal_ln_repair_20260920/job_state.json")["state"] == "paused"
    write_json(OUT / "audit.json", audits)
    write_json(OUT / "comparison.json", records)
    write_json(OUT / "waveform_gain.json", differences)
    write_json(OUT / "summary.json", summary)
    pd.DataFrame(records).to_csv(OUT / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(differences).to_csv(OUT / "waveform_gain.csv", index=False, encoding="utf-8-sig")
    lines = ["**两地仅参数消融实验已完成；Nepal 保持暂停。**", "",
        "仅参数模型输入各目标域自己的 12 个变量与 2 个反演参数（φ、c/t），共 14 项。与使用 Nepal 波形编码器的方案相比，仅参数模型删除波形编码器及后续第一层的波形输入连接，保留相同的静态塔、512 维静态输出、128→128 分类隐藏层和 dropout。", "",
        "复用上一组本地反演结果，不重新训练反演器。两组采用完全相同的训练/选模/空间验证样本、归一化统计量、共有权重初始值、种子 420、Adam 设置、批量 16 和 20 轮训练预算；均以模型选择集 BCE 最小轮评价空间验证区，固定严格 p > 0.5。", "",
        "仅参数模型从头训练，没有加载训练后的静态或分类权重。第一分类层只保留种子 420 的原始静态权重列，共有层的权重逐元素一致；前向和梯度均已核对其与零波形特征网络一致。", "",
        "|地区|训练样本|模型选择样本|空间验证样本|仅参数最佳轮|含波形最佳轮|",
        "|---|---:|---:|---:|---:|---:|"]
    for event, s in summary.items():
        c = s["protocol"]["counts"]
        lines.append(f"|{names[event]}|{c['classifier_optimization']:,}|{c['classifier_selection']:,}|{c['spatial_evaluation']:,}|{s['metrics'][0]['best_epoch']}|{s['metrics'][1]['best_epoch']}|")
    lines += ["", "以下全部为同一批空间验证样本的指标：", "",
        "|地区|方案|AUC|AP|F1|Precision|Recall|FPR|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for event, s in summary.items():
        for label, r in zip(("仅参数（12+2）", "参数＋Nepal 冻结波形编码器"), s["metrics"]):
            lines.append(f"|{names[event]}|{label}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|{r['precision']:.6f}|{r['recall']:.6f}|{r['fpr']:.6f}|")
    lines += ["", "差值定义为 **含波形 − 仅参数**，下表均为百分点（指标原值之差 × 100）。FPR 越低越好，其正差表示误报增加。", "",
        "|地区|ΔAUC|ΔAP|ΔF1|ΔPrecision|ΔRecall|ΔFPR|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for d in differences:
        values = "|".join(f"{d[k]*100:+.3f}" for k in ("auc", "ap", "f1", "precision", "recall", "fpr"))
        lines.append(f"|{names[d['event']]}|{values}|")
    lines += ["", "|地区|方案|TN|FP|FN|TP|", "|---|---|---:|---:|---:|---:|"]
    for event, s in summary.items():
        for label, r in zip(("仅参数", "含波形"), s["metrics"]):
            lines.append(f"|{names[event]}|{label}|{r['tn']}|{r['fp']}|{r['fn']}|{r['tp']}|")
    lines += ["", "仅参数模型有 108,641 个训练参数；含波形模型有 942,305 个训练参数及 76 个冻结编码器参数。差异主要是移除 6,513 个波形特征到 128 维隐藏层的连接；共有静态层及其初始权重保持不变。", "",
        "这是单个固定种子、同预算、同空间验证区的模型消融结果，没有进行跨种子显著性检验。此空间验证区此前已用于实验评价；最终保留区和缓冲区仍未使用。未创建监控或恢复 Nepal 训练。", "",
        "文件：comparison.csv 为两组指标；waveform_gain.csv 为差值；runs/<地区>/ 为检查点、逐轮记录和预测；audit.json 为审计结果。", "",
        "仅参数检查点使用本实验的 ParameterOnlyLN 类。可从 D:/code/newprogram/outputs/target_parameter_only_ln_20260920/run_parameter_only.py 导入 load_parameter_only(path, device) 加载。"]
    (OUT / "波形消融对比报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("AUDIT_PASS")
    print((OUT / "波形消融对比报告.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
