"""One-shot CPU target evaluation of an immutable best-checkpoint snapshot."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
ROOT = WORKSPACE / "TransformerLandslide-main/TransformerLandslide-main"
sys.path[:0] = [str(ROOT), str(WORKSPACE / "MLP-PINN")]
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from src.checkpoint import load_checkpoint
from src.cross_event import frozen, metric_record, predict_rows, state_digest
from src.dataset_bundle import EarthquakeBundle, sha256_file
from mlp_pinn.inversion import _write_json as write_json


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run = ROOT / "checkpoints/nepal_ln_repair_20260920"
    old = ROOT / "checkpoints/nepal_normalization_20260919/robust_ln"
    reference = ROOT / "results/cross_event_aligned_20260915"
    stamp = datetime.now().astimezone()
    out = ROOT / "results" / ("ln_repair_interim_" + stamp.strftime("%Y%m%dT%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    # save_checkpoint publishes best.pt atomically. Read one complete published
    # file and never reread the live path during target evaluation.
    blob = (run / "assisted/best.pt").read_bytes()
    snapshot = out / "assisted_best_snapshot.pt"
    snapshot.write_bytes(blob)
    snapshot_hash = hashlib.sha256(blob).hexdigest()
    del blob
    model, payload = load_checkpoint(snapshot, "cpu", return_payload=True)
    frozen(model)
    before_state = state_digest(model)
    epoch = int(payload["epoch"]) + 1
    generator = payload["metadata"]["geotechnical"]["generator_sha256"]
    manifest = {"snapshot_local_time": stamp.isoformat(), "snapshot_checkpoint": str(snapshot),
        "snapshot_sha256": snapshot_hash, "checkpoint_epoch_one_based": epoch,
        "source_validation_loss": payload["best_loss"], "checkpoint_selection": "best source validation loss at snapshot time",
        "device": "cpu", "cpu_threads": 2, "target_threshold": .5,
        "target_fit_calls": 0, "target_threshold_searches": 0, "final_holdout_used": False,
        "nepal_training_interrupted": False, "monitor_created": False,
        "training_progress_at_snapshot": json.loads((run / "assisted/progress.json").read_text()),
        "generator_sha256": generator, "output_dir": str(out)}
    write_json(out / "manifest.json", manifest)
    print(f"SNAPSHOT epoch={epoch} val_loss={payload['best_loss']:.9f} output={out}", flush=True)
    files = [snapshot, run / "inverse_parameters.pt", WORKSPACE / "Dataset/metadata.json"]
    for event in ("noto", "Kaikōura"):
        files += [run / "cross_event" / f"{event}_{suffix}.npz" for suffix in ("parameters", "rows")]
        files += [old / "cross_event" / f"{event}_development.npz", reference / "splits" / f"{event}.csv"]
        files += [WORKSPACE / "Dataset" / event / name for name in
                  ("covars_extended.npy", "labels.npy", "waveform_bank.npy", "waveform_index.npy", "sample_index.csv")]
    input_hashes = {str(p): sha256_file(p) for p in files}
    records, verification = [], {}
    for event in ("noto", "Kaikōura"):
        bundle = EarthquakeBundle(WORKSPACE / "Dataset", event)
        with np.load(run / "cross_event" / f"{event}_rows.npz", allow_pickle=False) as a:
            rows, ids, labels = a["row_indices"].copy(), a["sample_ids"].copy(), a["labels"].copy()
        with np.load(run / "cross_event" / f"{event}_parameters.npz", allow_pickle=False) as a:
            physical = a["parameters"].copy()
            np.testing.assert_array_equal(a["sample_ids"], ids)
            metadata = json.loads(a["metadata_json"].item())
            assert metadata["generator_sha256"] == generator
            assert metadata["checkpoint_sha256"] == input_hashes[str(run / "inverse_parameters.pt")]
        np.testing.assert_array_equal(bundle.sample_ids[rows], ids)
        np.testing.assert_array_equal(bundle.labels[rows], labels)
        split = pd.read_csv(reference / "splits" / f"{event}.csv")
        allowed = set(split.loc[split.partition == "development", "array_row_index"].tolist())
        assert set(rows.tolist()) == allowed
        with np.load(old / "cross_event" / f"{event}_development.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(rows, a["row_indices"])
            np.testing.assert_array_equal(ids, a["sample_ids"])
            np.testing.assert_array_equal(labels, a["labels"])
            baseline = a["baseline_probabilities"].copy()
            old_assisted = a["assisted_probabilities"].copy()
        print(f"EVALUATE {event}: {len(rows)} locked development rows", flush=True)
        logits, probabilities, check = predict_rows(
            model, bundle, rows, physical, batch_size=256, cache_bank=True,
            progress=lambda done, total: print(f"{event}: {done}/{total}", flush=True))
        for name, p in (("baseline_reused", baseline), ("old_degenerate_assisted_reused", old_assisted),
                        ("repaired_assisted_snapshot", probabilities)):
            record = {"event": event, "model": name, **metric_record(labels, p, .5)}
            records.append(record)
        destination = out / f"{event}_development.npz"
        np.savez_compressed(destination, row_indices=rows, sample_ids=ids, labels=labels,
            phi_rad=physical[:, 0], cohesion_per_thickness_kpa_per_m=physical[:, 1],
            repaired_logits=logits, repaired_probabilities=probabilities,
            baseline_probabilities=baseline, old_assisted_probabilities=old_assisted)
        with np.load(destination, allow_pickle=False) as a:
            y, p = a["labels"].reshape(-1), a["repaired_probabilities"].reshape(-1)
            r = records[-1]
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            assert abs(roc_auc_score(y, p) - r["auc"]) < 1e-12
            assert abs(average_precision_score(y, p) - r["ap"]) < 1e-12
            tn, fp, fn, tp = map(int, confusion_matrix(y, p > .5, labels=[0, 1]).ravel())
            assert [tn, fp, fn, tp] == [r[k] for k in ("tn", "fp", "fn", "tp")]
            assert abs(2 * tp / (2 * tp + fp + fn) - r["f1"]) < 1e-12
        verification[event] = {"inference": check, "saved_predictions_metrics_recomputed": True,
            "generator_verified": True, "source_parameter_file_sha256": sha256_file(run / "cross_event" / f"{event}_parameters.npz")}
        write_json(out / "metrics.json", records)
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    assert state_digest(model) == before_state
    assert {str(p): sha256_file(p) for p in files} == input_hashes
    write_json(out / "verification.json", {"events": verification, "input_sha256": input_hashes,
        "all_audited_inputs_unchanged": True, "model_state_unchanged": True,
        "target_fit_calls": 0, "threshold_searches": 0, "final_holdout_used": False})
    lines = [f"**LN 修复中期泛化评估：固定第 {epoch} 轮最佳检查点。**", "",
        f"快照时间：{stamp.isoformat()}；源验证损失 {payload['best_loss']:.9f}。CPU 冻结推理，Nepal GPU 训练持续进行。",
        "", "沿用原锁定开发区，阈值严格 p > 0.5。目标标签仅用于评价，没有拟合或选择阈值。",
        "", "|事件|模型|样本数|AUC|AP|F1|Precision|Recall|FPR|", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"|{r['event']}|{r['model']}|{r['n_samples']}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|{r['precision']:.6f}|{r['recall']:.6f}|{r['fpr']:.6f}|")
    lines += ["", "baseline 与旧参数退化辅助模型使用已保存的同样本预测，本次只新推理修复后的辅助模型。",
        "参数非退化不等同于物理参数已准确，也不保证跨事件分类改善。这是当前检查点的中期评价，不是20轮训练的最终结果。",
        "两地缓存路径均与完整前向推理核对；NPZ保存后重新计算AUC/AP/F1及混淆矩阵。",
        "", f"检查点 SHA-256：{snapshot_hash}"]
    (out / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest.update(status="complete", completed_local_time=datetime.now().astimezone().isoformat())
    write_json(out / "manifest.json", manifest)
    print("COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
