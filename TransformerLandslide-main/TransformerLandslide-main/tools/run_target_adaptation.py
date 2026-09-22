"""Run the locked, small-label target adaptation experiment without full-network training."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from src.checkpoint import load_checkpoint
from src.cross_event import frozen, spatial_partition, utc_now, write_csv, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from src.target_adaptation import (extract_fusion, fit_bias, fit_f1_threshold, fit_linear,
                                   fusion_rows, fusion_scores, linear_scores, score_metrics)

METRICS = ("auc", "ap", "f1", "precision", "recall", "fpr", "balanced_accuracy", "bce", "brier")
NAMES = {"frozen_baseline": "冻结原始模型", "frozen_assisted": "冻结辅助模型",
         "bias_baseline": "原始模型＋偏置", "bias_assisted": "辅助模型＋偏置",
         "threshold_baseline": "原始模型＋训练集F1阈值", "threshold_assisted": "辅助模型＋训练集F1阈值",
         "probe_baseline": "原始融合特征线性头", "probe_assisted": "辅助融合特征线性头",
         "static_logistic": "12静态变量逻辑回归", "always_positive": "全预测正类参照"}


def resolve(path):
    return (ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lock_protocol(config):
    """Persist geography using only the old label-free split manifests."""
    out, previous = resolve(config["output_dir"]), resolve(config["previous_run"])
    out.mkdir(parents=True, exist_ok=True)
    parent_lock = read_json(previous / "spatial_split_lock.json")
    protocol = out / "protocol_lock.json"
    if protocol.exists():
        lock = read_json(protocol)
        if lock["config"] != config:
            raise ValueError("Protocol changed after locking; use a separate output directory.")
        for event, info in lock["events"].items():
            if sha256_file(out / "splits" / f"{event}.csv") != info["manifest_sha256"]:
                raise ValueError("Internal spatial partition has changed.")
        return lock
    if (out / "metrics.csv").exists():
        raise ValueError("Refusing to select geography after results exist.")
    events = {}
    for event in config["regions"]:
        parent_path = previous / "splits" / f"{event}.csv"
        if sha256_file(parent_path) != parent_lock["manifest_sha256"][event]:
            raise ValueError("Parent spatial split changed.")
        table = pd.read_csv(parent_path, keep_default_na=False)
        table["original_partition"] = table["partition"]
        dev = table.loc[table.partition.eq("development")].copy()
        index = dev.to_dict("records")
        for row in index:
            row["unit_id"] = row["sample_id"][len(event)+1:]
        internal, summary = spatial_partition(index, event, parent_lock["regions"][event]["native_crs"],
                                              **config["internal_split"])
        translation = {"development": "adaptation_pool", "buffer": "internal_buffer",
                       "final_holdout": "internal_validation"}
        table.loc[dev.index, "partition"] = [translation[r["partition"]] for r in internal]
        path = out / "splits" / f"{event}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, encoding="utf-8-sig")
        events[event] = {"counts": {str(k): int(v) for k, v in table.partition.value_counts().items()},
                         "internal_spatial_summary": summary, "manifest_sha256": sha256_file(path),
                         "parent_manifest_sha256": sha256_file(parent_path)}
    lock = {"created_utc": utc_now(), "config": config, "events": events,
            "target_labels_used_for_partition": False, "target_predictions_used_for_partition": False,
            "selection_labels_in_addition_to_budget": 0,
            "note": "Existing development labels were reported previously; this is exploratory internal validation, not a pristine final test."}
    write_json(protocol, lock)
    return lock


def source_identity(config):
    source, previous, dataset = (resolve(config[k]) for k in ("source_run", "previous_run", "dataset_root"))
    protected = [source / name / "best.pt" for name in ("baseline", "assisted")]
    protected += [source / "inverse_parameters.pt", source / "physical_parameters.npz"]
    inputs = [dataset / "metadata.json", previous / "spatial_split_lock.json"]
    for event in config["regions"]:
        inputs += [previous / "predictions" / f"{event}_development.npz",
                   previous / "predictions" / f"{event}_development.csv",
                   previous / "splits" / f"{event}.csv"]
        inputs += [dataset / event / name for name in
                   ("covars_extended.npy", "sample_index.csv", "waveform_index.npy", "waveform_bank.npy")]
    expected = read_json(previous / "run_identity.json")["protected_source_files_sha256"]
    hashes = {str(p): sha256_file(p) for p in protected}
    for path, digest in hashes.items():
        if expected[path] != digest:
            raise ValueError(f"Source artifact changed: {path}")
    return {"config": config, "source_sha256": hashes,
            "input_sha256": {str(p): sha256_file(p) for p in inputs}}


def read_development(config, event, split):
    """Open only saved development labels; do not open any dataset labels.npy."""
    previous, folder = resolve(config["previous_run"]), resolve(config["dataset_root"]) / event
    with np.load(previous / "predictions" / f"{event}_development.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    dev = split.loc[split.original_partition.eq("development")].reset_index(drop=True)
    np.testing.assert_array_equal(data["row_indices"], dev.array_row_index)
    np.testing.assert_array_equal(data["sample_ids"], dev.sample_id)
    # Row identity is the current array_row_index; provenance indices are not array addresses.
    index = pd.read_csv(folder / "sample_index.csv", usecols=["array_row_index", "unit_id"], keep_default_na=False)
    np.testing.assert_array_equal(index.array_row_index, np.arange(len(index)))
    current_ids = event + ":" + index.iloc[data["row_indices"]].unit_id.astype(str)
    np.testing.assert_array_equal(data["sample_ids"], current_ids)
    data["covariates"] = np.array(np.load(folder / "covars_extended.npy", mmap_mode="r", allow_pickle=False)[data["row_indices"]])
    data["waveform_indices"] = np.array(np.load(folder / "waveform_index.npy", mmap_mode="r", allow_pickle=False)[data["row_indices"]])
    data["waveforms"] = np.load(folder / "waveform_bank.npy", mmap_mode="r", allow_pickle=False)
    data["physical"] = np.column_stack((data["phi_rad"], data["cohesion_per_thickness_kpa_per_m"]))
    identity = pd.read_csv(previous / "predictions" / f"{event}_development.csv", keep_default_na=False,
                           usecols=["sample_id", "waveform_record_id", "constructed_negative", "strict_label"])
    np.testing.assert_array_equal(data["sample_ids"], identity.sample_id)
    data["station"] = identity.waveform_record_id.to_numpy(dtype=str)
    data["constructed_negative"] = identity.constructed_negative.to_numpy()
    data["split"] = dev
    return data


def station_diagnostics(event, data):
    records, aggregate = [], []
    y = data["labels"]
    for name in ("baseline", "assisted"):
        total = score_metrics(y, data[name+"_logits"])
        within_pairs, within_wins, aucs = 0, 0.0, []
        for station in np.unique(data["station"]):
            mask = data["station"] == station
            metric = score_metrics(y[mask], data[name+"_logits"][mask])
            pairs = metric["positives"] * metric["negatives"]
            if pairs:
                within_pairs += pairs
                within_wins += pairs * metric["auc"]
                aucs.append(metric["auc"])
            records.append({"event": event, "model": name, "waveform_record_id": station,
                            "positive_negative_pairs": pairs, **metric})
        total_pairs = total["positives"] * total["negatives"]
        cross_pairs = total_pairs-within_pairs
        aggregate.append({"event": event, "model": name, "overall_auc": total["auc"],
                          "within_station_pair_weighted_auc": within_wins/within_pairs if within_pairs else None,
                          "within_station_macro_auc": float(np.mean(aucs)) if aucs else None,
                          "between_station_pair_auc": (total["auc"]*total_pairs-within_wins)/cross_pairs if cross_pairs else None,
                          "within_station_pair_fraction": within_pairs/total_pairs,
                          "stations_with_two_classes": len(aucs), "scope": "all_original_development_rows_current_logits"})
    return records, aggregate


def save_adapter(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **state)


def run(config):
    start = time.monotonic()
    out, previous, source = (resolve(config[k]) for k in ("output_dir", "previous_run", "source_run"))
    protocol = lock_protocol(config)  # Must precede reading any prediction/label arrays.
    if read_json(previous / "run_manifest.json")["dataset_version"] != config["dataset_version"]:
        raise ValueError("Wrong frozen prediction version.")
    identity = source_identity(config)
    identity_path = out / "run_identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("Inputs or checkpoints changed; use a new result directory.")
    write_json(identity_path, identity)
    write_json(out / "status.json", {"state": "running", "stage": "frozen_feature_extraction", "utc": utc_now()})
    metrics, samples, cache_checks, station_rows, station_summary = [], [], {}, [], []
    adapter_records = []
    for event in config["regions"]:
        print(f"START {event}: locked spatial partition, frozen features, small heads.", flush=True)
        split = pd.read_csv(out / "splits" / f"{event}.csv", keep_default_na=False)
        data = read_development(config, event, split)
        dev, y = data["split"], data["labels"]
        pool = np.flatnonzero(dev.partition.eq("adaptation_pool").to_numpy())
        validation = np.flatnonzero(dev.partition.eq("internal_validation").to_numpy())
        if set(dev.spatial_block_id.iloc[pool]) & set(dev.spatial_block_id.iloc[validation]):
            raise AssertionError("Adaptation and evaluation blocks overlap.")
        # One locked validation geography for every budget, method, and sample draw.
        eval_table = dev.iloc[validation].copy()
        eval_table["label"] = y[validation]
        eval_table["waveform_record_id"] = data["station"][validation]
        eval_table["constructed_negative"] = data["constructed_negative"][validation]
        eval_table.to_csv(out / f"{event}_validation_samples.csv", index=False, encoding="utf-8-sig")
        if np.unique(y[validation]).size != 2:
            raise ValueError("Locked validation geography contains only one class; do not reselect after inspecting scores.")
        diag, total = station_diagnostics(event, data)
        station_rows.extend(diag)
        station_summary.extend(total)
        caches = {}
        cache_checks[event] = {}
        for name in ("baseline", "assisted"):
            cache_path = out / "feature_cache" / f"{event}_{name}.npz"
            check_path = cache_path.with_suffix(".json")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if cache_path.exists() and check_path.exists():
                check = read_json(check_path)
                if check["cache_sha256"] != sha256_file(cache_path):
                    raise ValueError("Frozen feature cache changed.")
                with np.load(cache_path, allow_pickle=False) as archive:
                    caches[name] = {k: archive[k] for k in archive.files}
                np.testing.assert_array_equal(caches[name]["sample_ids"], data["sample_ids"])
            else:
                model = frozen(load_checkpoint(source / name / "best.pt", config["device"]))
                caches[name], check = extract_fusion(model, data["waveforms"], data["waveform_indices"],
                    data["covariates"], data["physical"] if name == "assisted" else None,
                    data[name+"_logits"], config["cached_batch_size"])
                caches[name]["sample_ids"] = data["sample_ids"]
                np.savez_compressed(cache_path, **caches[name])
                check["cache_sha256"] = sha256_file(cache_path)
                write_json(check_path, check)
                del model
                torch.cuda.empty_cache()
            cache_checks[event][name] = check
            print(f"{event} {name}: {check['fusion_width']} frozen features; saved-logit parity passed.", flush=True)
        write_json(out / "feature_extraction_checks.json", cache_checks)
        # Draw row IDs without using labels; never retry a draw based on its labels or scores.
        selections = {seed: np.random.default_rng(seed).permutation(pool)[:max(config["budgets"])]
                      for seed in config["seeds"]}

        def evaluate(method, budget, seed, scores, threshold=0.0, train=None, extra=None):
            scores = np.asarray(scores, dtype=np.float64)
            path = out / "predictions" / f"{event}_{method}_n{budget}_s{seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, sample_ids=data["sample_ids"][validation], row_indices=data["row_indices"][validation],
                                labels=y[validation], scores=scores, threshold_logit=np.array(threshold),
                                predictions=(scores > threshold).astype(np.int8))
            row = {"event": event, "method": method, "label_budget": budget, "seed": seed,
                   "selection_labels": 0, "validation_labels": len(validation),
                   "train_positives": int(y[train].sum()) if train is not None else 0,
                   "train_blocks": int(dev.spatial_block_id.iloc[train].nunique()) if train is not None else 0,
                   "prediction_file": str(path.relative_to(out)), **score_metrics(y[validation], scores, threshold)}
            if method == "always_positive":
                row["bce"] = row["brier"] = None  # Decision-only reference, no probability calibration claim.
            metrics.append(row)
            if extra is not None:
                adapter_records.append({"event": event, "method": method, "label_budget": budget,
                                        "seed": seed, **extra})

        for name in ("baseline", "assisted"):
            evaluate("frozen_"+name, 0, -1, data[name+"_logits"][validation])
        evaluate("always_positive", 0, -1, np.full(len(validation), 40.0))
        for seed, selected in selections.items():
            for budget in config["budgets"]:
                train = selected[:budget]
                if len(train) != budget or np.unique(y[train]).size != 2 or dev.spatial_block_id.iloc[train].nunique() < 2:
                    raise ValueError("Prespecified draw lacks sufficient rows, classes, or spatial coverage; do not retry silently.")
                if np.intersect1d(train, validation).size:
                    raise AssertionError("Adaptation labels overlap scoring labels.")
                for position in train:
                    samples.append({"event": event, "seed": seed, "label_budget": budget,
                                    "sample_id": str(data["sample_ids"][position]),
                                    "array_row_index": int(data["row_indices"][position]),
                                    "spatial_block_id": str(dev.spatial_block_id.iloc[position]),
                                    "label": int(y[position]), "waveform_record_id": str(data["station"][position])})
                for name in ("baseline", "assisted"):
                    scores = data[name+"_logits"].astype(np.float64)
                    if event in config["output_adaptation_regions"]:
                        bias = fit_bias(scores[train], y[train])
                        bias_state = {"bias": bias, "slope": 1.0, "original_logit_threshold": -bias,
                                      "fit_rows": budget, "bce_train_gradient": float((1/(1+np.exp(-(scores[train]+bias)))-y[train]).mean())}
                        write_json(out / "adapters" / f"{event}_bias_{name}_n{budget}_s{seed}.json", bias_state)
                        evaluate("bias_"+name, budget, seed, scores[validation]+bias, train=train, extra=bias_state)
                        threshold = fit_f1_threshold(scores[train], y[train])
                        threshold_state = {"threshold_logit": threshold, "fit_rows": budget,
                                           "train_f1": score_metrics(y[train], scores[train], threshold)["f1"]}
                        write_json(out / "adapters" / f"{event}_threshold_{name}_n{budget}_s{seed}.json", threshold_state)
                        evaluate("threshold_"+name, budget, seed, scores[validation], threshold, train, threshold_state)
                        original_auc = score_metrics(y[validation], scores[validation])["auc"]
                        shifted_auc = score_metrics(y[validation], scores[validation]+bias)["auc"]
                        if abs(original_auc-shifted_auc) > 1e-12:
                            raise AssertionError("Bias transformation changed ranking.")
                    state = fit_linear(fusion_rows(caches[name], train), y[train],
                                       c=config["linear"]["C"], max_iter=config["linear"]["max_iter"], tol=config["linear"]["tol"])
                    save_adapter(out / "adapters" / f"{event}_probe_{name}_n{budget}_s{seed}.npz", state)
                    predictions = fusion_scores(caches[name], state, validation)
                    np.testing.assert_allclose(predictions[:32], linear_scores(fusion_rows(caches[name], validation[:32]), state),
                                               atol=1e-8, rtol=1e-8)
                    evaluate("probe_"+name, budget, seed, predictions, train=train,
                             extra={k: state[k] for k in ("iterations", "features", "train_samples", "C")})
                state = fit_linear(data["covariates"][train], y[train], c=config["linear"]["C"],
                                   max_iter=config["linear"]["max_iter"], tol=config["linear"]["tol"])
                save_adapter(out / "adapters" / f"{event}_static_logistic_n{budget}_s{seed}.npz", state)
                evaluate("static_logistic", budget, seed, linear_scores(data["covariates"][validation], state), train=train,
                         extra={k: state[k] for k in ("iterations", "features", "train_samples", "C")})
                print(f"DONE {event} seed={seed} labels={budget}: heads fitted and independent spatial rows scored.", flush=True)
                write_json(out / "status.json", {"state": "running", "event": event, "seed": seed, "budget": budget, "utc": utc_now()})
                write_csv(out / "metrics.csv", metrics)
                write_json(out / "metrics.json", metrics)
        del caches, data
    write_csv(out / "adaptation_samples.csv", samples)
    write_csv(out / "station_metrics.csv", station_rows)
    write_csv(out / "station_auc_summary.csv", station_summary)
    write_json(out / "adapter_fit_details.json", adapter_records)
    if identity != source_identity(config):
        raise AssertionError("Protected source or experiment input changed during this run.")
    manifest = {"completed_utc": utc_now(), "config": config, "dataset_version": config["dataset_version"],
                "status": "training_complete", "source_network_training_steps": 0, "source_state_unchanged": True,
                "pinn_training_or_reinference_steps": 0, "features_from_original_development_only": True,
                "final_holdout_predicted": False, "final_holdout_scored": False,
                "dataset_labels_npy_opened": False, "target_fit_labels_per_adapter": config["budgets"],
                "selection_labels_in_addition_to_budget": 0, "evaluation_labels_are_separate_cost": True,
                "repetitions": "3 label-subset draws on one locked geography; not folds or spatial uncertainty",
                "source_models": identity["source_sha256"], "elapsed_seconds": time.monotonic()-start,
                "runtime": {"python": sys.version, "numpy": np.__version__, "torch": str(torch.__version__),
                            "sklearn": sklearn.__version__, "device": config["device"]},
                "code_sha256": {str(p): sha256_file(p) for p in [Path(__file__), ROOT / "src/target_adaptation.py"]},
                "metrics_records": len(metrics), "protocol": protocol}
    write_json(out / "run_manifest.json", manifest)
    summarize(config)


def summarize(config):
    out = resolve(config["output_dir"])
    frame = pd.read_csv(out / "metrics.csv")
    summaries = []
    for (event, method, budget), group in frame.groupby(["event", "method", "label_budget"], sort=False):
        row = {"event": event, "method": method, "label_budget": int(budget), "repeats": len(group),
               "n_validation": int(group.n_samples.iloc[0]), "validation_positives": int(group.positives.iloc[0]),
               "validation_prevalence": float(group.prevalence.iloc[0])}
        for metric in METRICS:
            values = group[metric].dropna()
            row[metric+"_mean"] = float(values.mean()) if len(values) else None
            row[metric+"_sd"] = float(values.std(ddof=1)) if len(values)>1 else (0.0 if len(values) else None)
        summaries.append(row)
    write_csv(out / "summary.csv", summaries)
    paired = []
    for event in config["regions"]:
        for budget in config["budgets"]:
            for left, right in (("probe_assisted", "probe_baseline"), ("probe_assisted", "static_logistic"),
                                ("probe_baseline", "static_logistic")):
                a = frame[(frame.event==event)&(frame.method==left)&(frame.label_budget==budget)].set_index("seed")
                b = frame[(frame.event==event)&(frame.method==right)&(frame.label_budget==budget)].set_index("seed")
                delta = a[list(METRICS)] - b[list(METRICS)]
                row = {"event": event, "label_budget": budget, "comparison": left+" minus "+right}
                for metric in METRICS:
                    row[metric+"_delta_mean"] = float(delta[metric].mean())
                    row[metric+"_delta_sd"] = float(delta[metric].std(ddof=1))
                paired.append(row)
    write_csv(out / "paired_differences.csv", paired)
    protocol = read_json(out / "protocol_lock.json")
    lines = ["# 少样本目标域适配：冻结 Nepal 特征与轻量分类头", "",
             "数据版本：`qgis-static-aligned-20260915`。本轮使用目标标签，属于少样本目标域适配。", "",
             "## 实验口径", "",
             "- 原最终保留区、原缓冲区保持原划分；仅在既有开发区内进行实验。内部验证按北向优先选择完整10 km空间块，直到覆盖至少25%开发样本，训练侧设置1 km缓冲。",
             "- 200/500为每个适配器实际使用的目标训练标签数。随机种子42、43、44；从训练区均匀无放回抽样，不按标签筛选；200样本是同种子500样本的子集。两种源模型和静态参照使用完全相同的样本。",
             "- 偏置用训练样本BCE拟合；阈值用相同训练样本最大化F1（并列选更高阈值）。内部验证标签从未用于拟合、阈值选择、超参数选择或早停。",
             "- 所有逻辑回归预先固定L2、C=1、无类别权重、lbfgs、tol=1e-7、max_iter=2000；StandardScaler只拟合本次训练样本，无搜索、无早停，额外选择标签=0。",
             "- 线性头读取model.mlp之前的6513维波形池化特征＋512维静态编码特征，共7025维、7026个线性参数；替换源融合MLP及最终分类器。辅助模型将12个静态变量与2个源PINN参数共同编码，没有独立的z_phy分支。",
             "- 波形Transformer、静态编码器、BatchNorm统计量和PINN均未更新。代理参数复用当前版本的开发区输出；新增标准化属于适配头，未修改源模型。",
             "- 下表为同一个内部空间验证区上3次标签抽样的均值±样本标准差(ddof=1)，并非三折交叉验证、空间置信区间或最终区成绩。零标签行是单次固定模型结果。",
             "- 先前已汇报整个开发区的结果，因此内部验证仅用于本轮探索；最终保留区仍是后续独立确认的区域。", "",
             "## 空间划分与标签成本", "",
             "|事件|训练候选区|内部缓冲|内部验证|原最终保留|原缓冲|内部验证正类率|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for event in config["regions"]:
        counts = protocol["events"][event]["counts"]
        r = next(row for row in summaries if row["event"]==event)
        lines.append(f"|{event}|{counts.get('adaptation_pool',0):,}|{counts.get('internal_buffer',0):,}|{counts.get('internal_validation',0):,}|{counts.get('final_holdout',0):,}|{counts.get('buffer',0):,}|{r['validation_prevalence']:.4f}|")
    lines += ["", "验证标签是另行使用的评价成本，未隐含计入200/500训练预算；3次抽样的标签合并成本见下面的记录。", "",
              "|事件|预算|每次训练正类数|每次覆盖空间块数|3次训练标签并集|额外选择标签|评价标签数|", "|---|---:|---|---|---:|---:|---:|"]
    samples = pd.read_csv(out / "adaptation_samples.csv")
    for event in config["regions"]:
        for budget in config["budgets"]:
            g = samples[(samples.event==event)&(samples.label_budget==budget)]
            detail = g.groupby("seed")
            lines.append(f"|{event}|{budget}|{' / '.join(map(str,detail.label.sum()))}|{' / '.join(map(str,detail.spatial_block_id.nunique()))}|{g.sample_id.nunique():,}|0|{protocol['events'][event]['counts']['internal_validation']:,}|")
    for event in config["regions"]:
        lines += ["", f"## {event}：内部空间验证结果", "",
                  "所有行使用同一验证区，因此这里的冻结AUC与上一轮整个开发区AUC可能不同。", "",
                  "|方法|训练标签|ROC-AUC|AP|F1|Precision|Recall|FPR|Balanced accuracy|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in summaries:
            if r["event"] != event:
                continue
            values = []
            for k in METRICS[:7]:
                values.append(f"{r[k+'_mean']:.4f}"+(f"±{r[k+'_sd']:.4f}" if r["repeats"]>1 else ""))
            lines.append(f"|{NAMES[r['method']]}|{r['label_budget']}|"+"|".join(values)+"|")
    lines += ["", "## 输出尺度与概率评分", "",
              "偏置和阈值保留原logit排序；AUC/AP用未压缩的决策分数计算，避免sigmoid饱和制造数值并列。只选择阈值的概率评分仍取原输出。BCE和Brier越小越好。", "",
              "|事件|方法|标签|BCE|Brier|", "|---|---|---:|---:|---:|"]
    for r in summaries:
        if r["event"] not in config["output_adaptation_regions"] or not (r["method"].startswith("frozen_") or r["method"].startswith("bias_")):
            continue
        lines.append(f"|{r['event']}|{NAMES[r['method']]}|{r['label_budget']}|{r['bce_mean']:.6f}±{r['bce_sd']:.6f}|{r['brier_mean']:.6f}±{r['brier_sd']:.6f}|")
    lines += ["", "## 当前版本台站组内排序", "",
              "范围为原整个开发区，使用本轮已保存的logit。组内汇总按各台站正负样本对数加权；组间AUC由总体成对比较分解得到。单类台站不产生组内正负样本对。", "",
              "|事件|模型|整体AUC|组内成对加权AUC|组内宏平均AUC|组间AUC|组内样本对占比|", "|---|---|---:|---:|---:|---:|---:|"]
    for r in pd.read_csv(out / "station_auc_summary.csv").to_dict("records"):
        lines.append(f"|{r['event']}|{r['model']}|"+"|".join(f"{r[k]:.4f}" for k in ("overall_auc", "within_station_pair_weighted_auc", "within_station_macro_auc", "between_station_pair_auc", "within_station_pair_fraction"))+"|")
    lines += ["", "## 解释范围", "",
              "- F1需同时与全预测正类参照、Precision、Recall、FPR和Balanced accuracy比较；不能只因F1脱离零就认定有效。",
              "- Kaikōura的构造负类和抽样比例仍限定结果解释；偏置拟合是当前评价样本分布下的调整，不是自然区域绝对滑坡概率校准。",
              "- 三次标签抽样共用一块验证地理区域，不能据此声称跨空间划分稳定、统计显著或全区域泛化。",
              "- 当前代理参数没有重新开展全面分布诊断，旧版本参数边界比例不用于解释本轮结果。Nepal无法追溯的采集/预处理细节沿用已记录限制。",
              "- 线性头在融合前拼接特征上拟合；不能把它的成败推广为所有可能提取层或全部网络微调的成败。", "",
              "## 文件与复现", "",
              "- summary.csv：本报告汇总；metrics.csv/json：每次抽样所有指标和混淆矩阵；paired_differences.csv：同样本成对差值。",
              "- adaptation_samples.csv、splits/、*_validation_samples.csv：标签账本和固定空间身份。",
              "- adapters/：偏置、阈值、线性权重和训练标准化状态；feature_cache/：每个checkpoint分别缓存的冻结特征。",
              "- predictions/：每种方法内部验证逐样本输出；station_metrics.csv和station_auc_summary.csv：当前台站组内诊断。",
              "- protocol_lock.json、run_identity.json、feature_extraction_checks.json、run_manifest.json、verification.json：协议与核对证据。", "",
              "```powershell", f"Set-Location -LiteralPath '{ROOT}'",
              "& 'D:\\code\\new-real\\.venv\\Scripts\\python.exe' -u -X utf8 tools/run_target_adaptation.py --config params/target_adaptation_aligned_20260915.json",
              "```", "", "方法依据：[scikit-learn阈值选择](https://scikit-learn.org/stable/modules/classification_threshold.html)；[逻辑回归](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)。实际运行版本记录在run_manifest.json。"]
    (out / "实验报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"REPORT {out / '实验报告.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "params/target_adaptation_aligned_20260915.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    out = resolve(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (out / "worker.lock").open("a+b") as handle, threadpool_limits(limits=2):
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            if args.report_only:
                summarize(config)
            else:
                run(config)
        except BaseException as error:
            write_json(out / "status.json", {"state": "failed", "utc": utc_now(), "error": str(error)})
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
