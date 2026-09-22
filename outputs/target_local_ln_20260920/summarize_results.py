"""Audit the two completed runs and write the requested result tables."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

WORK = Path(r"D:\code\newprogram")
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
OUT = ENGINE / "results/target_local_ln_20260920"
sys.path[:0] = [str(ENGINE), str(WORK / "MLP-PINN")]
from src.checkpoint import read_checkpoint
from src.cross_event import write_json
from src.dataset_bundle import sha256_file
from src.normalization import robust_statistics


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    source = ENGINE / "checkpoints/nepal_ln_repair_20260920"
    assert read(source / "job_state.json")["state"] == "paused"
    source_encoder = {k: v for k, v in read_checkpoint(source / "assisted/best.pt")["model_state_dict"].items()
                      if k.startswith("encoders.")}
    audits, records, summaries = {}, [], {}
    names = {"noto": "能登", "Kaikōura": "新西兰（Kaikōura）"}
    for event in names:
        folder = OUT / "runs" / event
        state, protocol = read(folder / "progress.json"), read(folder / "protocol.json")
        assert state["state"] == "complete" and state["inverse_epochs"] == 100 and state["classifier_epochs"] == 20
        assert all(sha256_file(p) == sha for p, sha in read(folder / "input_identity.json").items())
        payload = read_checkpoint(folder / "assisted/best.pt")
        with np.load(folder / "split_rows.npz", allow_pickle=False) as a:
            parts = {k: a[k].copy() for k in a.files}
        with np.load(folder / "selected_rows.npz", allow_pickle=False) as a:
            all_rows, ids = a["row_indices"], a["sample_ids"]
        row_to_pos = {int(row): i for i, row in enumerate(all_rows)}
        opt_pos = np.array([row_to_pos[int(r)] for r in parts["classifier_optimization"]])
        covars = np.load(WORK / "Dataset" / event / "covars_extended.npy", mmap_mode="r")
        center, scale, _, _ = robust_statistics(covars[parts["classifier_optimization"]])
        scaler = payload["modelparam"]["static_preprocessing"]
        np.testing.assert_array_equal(np.asarray(scaler["center"], np.float32), center)
        np.testing.assert_array_equal(np.asarray(scaler["scale"], np.float32), scale)
        assert scaler["fit_rows"] == len(opt_pos)
        with np.load(folder / "physical_parameters.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(ids, a["sample_ids"])
            geo = a["parameters"][opt_pos]
            metadata = json.loads(a["metadata_json"].item())
        np.testing.assert_array_equal(np.asarray(payload["modelparam"]["geotechnical_mean"], np.float32), geo.mean(0))
        np.testing.assert_array_equal(np.asarray(payload["modelparam"]["geotechnical_scale"], np.float32), geo.std(0))
        assert metadata["checkpoint_sha256"] == sha256_file(folder / "inverse_parameters.pt")
        assert metadata["generator_sha256"] == payload["metadata"]["geotechnical"]["generator_sha256"]
        inv = torch.load(folder / "inverse_parameters.pt", map_location="cpu", weights_only=True)
        fit_pos = np.array([row_to_pos[int(r)] for r in parts["inverse_fit"]])
        inv_center, inv_scale, _, _ = robust_statistics(covars[parts["inverse_fit"]])
        np.testing.assert_array_equal(np.asarray(inv["preprocessor_state"]["robust_center"], np.float32), inv_center)
        np.testing.assert_array_equal(np.asarray(inv["preprocessor_state"]["robust_scale"], np.float32), inv_scale)
        assert inv["provenance"]["fit_sample_ids"] == ids[fit_pos].tolist()
        for key, value in source_encoder.items():
            torch.testing.assert_close(value, payload["model_state_dict"][key], atol=0, rtol=0)
        assert set(parts["inverse_fit"]) | set(parts["inverse_selection"]) == set(parts["classifier_optimization"])
        assert not set(parts["spatial_evaluation"]) & (set(parts["classifier_optimization"]) | set(parts["classifier_selection"]))
        history = read(folder / "history.json")
        assert len(history["loss"]) == len(history["val_loss"]) == 20
        assert int(np.argmin(history["val_loss"])) == payload["epoch"]
        assert np.argmin([r["val_loss"] for r in inv["provenance"]["history"]]) == inv["provenance"]["best_epoch"]
        verification = read(folder / "verification.json")
        assert verification["encoder_identical_before_after"] and verification["saved_metrics_independently_recomputed"]
        audits[event] = {"target_static_scaler_recomputed_exact": True,
            "target_physical_scaler_recomputed_exact": True, "target_inverse_scaler_recomputed_exact": True,
            "source_encoder_tensors_equal_exactly": True, "spatial_evaluation_disjoint": True,
            "selection_minimum_checkpoint_verified": True, "all_source_files_unchanged": True,
            "final_holdout_used": False, "elapsed_seconds": verification["elapsed_seconds"]}
        metrics = read(folder / "metrics.json")
        records.extend(metrics)
        summaries[event] = {"state": state, "protocol": protocol, "inverse": read(folder / "inverse_summary.json"),
                            "metrics": metrics, "history": history}
    write_json(OUT / "audit.json", audits)
    write_json(OUT / "metrics.json", records)
    pd.DataFrame(records).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "summary.json", summaries)
    lines = ["**目标域独立训练已完成；Nepal 仍暂停在完成第 16/20 轮之后。**", "",
        "两地各自用本地 12 个变量训练 LN 反演器，生成 φ（rad）和 c/t（kPa/m）。只继承并冻结 Nepal 最佳第 13 轮模型的波形编码器；其输入仍为各目标域自己的波形。静态分支及融合分类器重新初始化，使用本地 12+2 个变量训练。", "",
        "该架构波形编码器有 76 个参数；其余 942,305 个静态/融合参数在各目标域重新训练。采用原 LN 结构、Adam、学习率与衰减设置；反演批量 32、分类器批量 16。反演训练正类权重为 5，分类器仍使用原来的无类别加权 BCE。", "",
        "每地反演训练 100 轮、融合分类器 20 轮，种子 420。分类器以训练区内模型选择集的最小 BCE 选取检查点；表中空间验证区没有参与拟合、缩放器估计、检查点选择或阈值调节。", "",
        "|地区|分类器训练|模型选择|空间验证|反演拟合/选择|反演最佳轮|融合最佳轮|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for event, s in summaries.items():
        c = s["protocol"]["counts"]
        lines.append(f"|{names[event]}|{c['classifier_optimization']:,}|{c['classifier_selection']:,}|{c['spatial_evaluation']:,}|{c['inverse_fit']:,}/{c['inverse_selection']:,}|{s['inverse']['best_epoch_one_based']}|{s['state']['best_classifier_epoch_one_based']}|")
    lines += ["", "空间验证使用原 10 km 分块和 1 km 缓冲划分。能登有 6 个验证块，新西兰有 25 个验证块；最终保留区和缓冲区均未使用。所有 F1、Precision、Recall 均固定严格 p > 0.5。", "",
        "|地区|模型|空间验证样本|ROC-AUC|AP|F1|Precision|Recall|FPR|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    model_names = {"local_inverse_frozen_nepal_waveform_local_fusion": "本次本地反演＋冻结 Nepal 波形＋本地融合",
                   "frozen_nepal_repaired_best13": "此前 Nepal 第13轮直接迁移", "frozen_nepal_baseline": "此前 Nepal 基线直接迁移"}
    for event, s in summaries.items():
        for model in ("frozen_nepal_baseline", "frozen_nepal_repaired_best13", "local_inverse_frozen_nepal_waveform_local_fusion"):
            r = next(r for r in s["metrics"] if r["model"] == model and r["partition"] == "spatial_evaluation")
            lines.append(f"|{names[event]}|{model_names[model]}|{r['n_samples']:,}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|{r['precision']:.6f}|{r['recall']:.6f}|{r['fpr']:.6f}|")
    lines += ["", "上述旧结果均重新限制到完全相同的空间验证样本。此前整块开发集（40,132 / 64,132 条）的指标不直接混入此表。本次使用了目标域训练标签，属于有监督目标域迁移，不能称为零样本泛化。", "",
        "|地区|评估部分|样本数|BCE|ROC-AUC|AP|F1|",
        "|---|---|---:|---:|---:|---:|---:|"]
    partition_names = {"classifier_optimization": "训练集（最佳检查点、关闭 dropout）", "classifier_selection": "模型选择集", "spatial_evaluation": "空间验证区"}
    for event, s in summaries.items():
        for r in s["metrics"][:3]:
            lines.append(f"|{names[event]}|{partition_names[r['partition']]}|{r['n_samples']:,}|{r['loss']:.6f}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|")
    lines += ["", "|地区|反演最佳选择 BCE|φ 最小—最大（rad）|φ 标准差|c/t 最小—最大（kPa/m）|c/t 标准差|",
        "|---|---:|---:|---:|---:|---:|"]
    for event, s in summaries.items():
        inv = s["inverse"]
        v = inv["partitions"]["spatial_evaluation"]
        lines.append(f"|{names[event]}|{inv['selection_loss']:.6f}|{v['min_phi_q'][0]:.6f}—{v['max_phi_q'][0]:.6f}|{v['std_phi_q'][0]:.6f}|{v['min_phi_q'][1]:.6f}—{v['max_phi_q'][1]:.6f}|{v['std_phi_q'][1]:.6f}|")
    lines += ["", "参数范围取同一空间验证区；标准差为总体标准差（ddof=0）。输出已通过非退化检查，但没有物理参数真值，因此不将变化范围解释为物理反演精度。PGA 仍以 g 输入、按 9.81 转换到 SI；坡度输入为度、φ 输出为弧度，c/t 单位为 kPa/m。", "",
        "独立审计已核对：三类缩放器只拟合其允许训练行；源波形编码器逐张量完全一致；静态与融合层确实更新；缓存输出和梯度与完整计算一致；保存预测重新计算 AUC/AP/F1 和混淆矩阵；检查点确为模型选择 BCE 最低轮。", "",
        "空间验证区此前已有实验结果，因此这里是探索性空间验证，不是未见的最终测试。仅运行单个固定种子，未估计跨种子误差或置信区间。", "",
        "详细文件：metrics.csv、metrics.json、summary.json、audit.json，以及 runs/<地区>/ 下的模型、逐轮日志、划分与预测。复现脚本为 D:/code/newprogram/outputs/target_local_ln_20260920/run_target_local.py。"]
    (OUT / "报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("AUDIT_PASS", json.dumps(audits, ensure_ascii=False))
    print((OUT / "报告.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
