"""Reuse original target-local 12+2 LN models; buffered OOF mean-gain routing.

Every evaluated row is held out from the gain regressor that routes it. Base
models were already held out from this entire spatial evaluation partition.
Shared-cost decisions and cold waveform caches are separate for each OOF fold:
combining cross-fold gains into a single group decision would leak labels.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1]/"MLP-PINN")]

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import torch

from mlp_pinn.inversion import load_inverse
from src.checkpoint import load_checkpoint, read_checkpoint
from src.computation_gain import buffered_folds, execute_plan, observed_gain, point_loss
from src.cross_event import frozen, metric_record, state_digest, utc_now, write_csv, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from src.gain_expert import LazyWaveformExpert
from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES, parameter_gain_features, mean_gain_plan


def resolve(path):
    return (ROOT/path).resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def score(y, p):
    result = metric_record(y, p, .5)
    result.update(brier=float(point_loss(y, p).mean()),
                  log_loss=float(point_loss(y, p, "log").mean()))
    return result


def lock(config, out, config_path):
    if out.exists():
        raise FileExistsError(f"Preserve completed or partial output: {out}; choose a new output_dir.")
    dataset, spatial = resolve(config["dataset_root"]), resolve(config["spatial_reference"])
    if read(dataset/"metadata.json")["static_release"] != config["dataset_version"]:
        raise ValueError("Dataset version changed.")
    geography = read(spatial/"protocol_lock.json")
    paths = [Path(__file__), config_path, resolve(config["student_loader"]),
             ROOT/"src/parameter_gain.py", ROOT/"src/computation_gain.py", ROOT/"src/gain_expert.py",
             dataset/"metadata.json", spatial/"protocol_lock.json"]
    for event in config["regions"]:
        student, expert = [resolve(config[k])/event for k in ("student_runs", "expert_runs")]
        split = spatial/"splits"/f"{event}.csv"
        if sha256_file(split) != geography["events"][event]["manifest_sha256"]:
            raise ValueError("Locked spatial split changed.")
        current = [dataset/event/name for name in
                   ("covars_extended.npy", "waveform_bank.npy", "waveform_index.npy", "sample_index.csv")]
        current += [split, student/"best.pt", expert/"assisted/best.pt", expert/"inverse_parameters.pt",
                    expert/"physical_parameters.npz", expert/"selected_rows.npz"]
        for folder in (student, expert):
            current += [folder/name for name in ("spatial_evaluation_predictions.npz", "split_rows.npz",
                                                "protocol.json", "input_identity.json")]
        # Validate reused arrays against provenance from their original training.
        for folder in (student, expert):
            identity = read(folder/"input_identity.json")
            for path in current:
                expected = identity.get(str(path))
                if expected is not None and sha256_file(path) != expected:
                    raise ValueError(f"Reused input changed since original experiment: {path}")
        paths += current
    identity = {str(path): sha256_file(path) for path in paths}
    out.mkdir(parents=True)
    write_json(out/"protocol.json", {
        "created_utc": utc_now(), "config": config, "input_sha256": identity,
        "feature_names": list(PARAMETER_GAIN_FEATURE_NAMES),
        "base_models": "original fully trained target-local 12+2 static LN and paired frozen-Nepal-encoder waveform LN",
        "not_the_500_label_logistic_baseline": True,
        "evaluation": "four-fold buffered spatial cross-fitting on all original spatial evaluation rows",
        "scope": "supervised target adaptation; previously inspected internal validation, not zero-shot or pristine final test",
        "gain_supervision": "signed Brier(student)-Brier(expert) on other spatial folds only",
        "physical_features": "two original inverse parameters, available to the student before any expert call",
        "scalers": "reuse original student's target optimization scalers; no gain-test fitting",
        "decision": "predicted row gain > 0.01; group surplus must also pay cold waveform setup; unbounded quota",
        "cross_fold_cost_decisions": "independent per held-out fold, fresh waveform cache; never pool OOF gains across folds",
        "common_cost": "original inverse parameters and student inference; inverse never charged again to expert",
        "feature_context": "unlabeled full internal-validation map; static/student neighborhood context only",
        "cross_position_effect": "shared waveform encoding only; selected expert outputs are not propagated to other positions",
        "threshold_tuning": False, "uncertainty_guard": False,
        "final_holdout_access": False, "target_labels_npy_opened": False})
    return geography, identity


def load_event(config, event, geography):
    student, expert = [resolve(config[k])/event for k in ("student_runs", "expert_runs")]
    a, b = [archive(folder/"spatial_evaluation_predictions.npz") for folder in (student, expert)]
    for key in ("row_indices", "sample_ids", "labels", "parameters"):
        np.testing.assert_array_equal(a[key], b[key])
    rows, ids, y = a["row_indices"], a["sample_ids"], a["labels"].reshape(-1)
    partitions = archive(expert/"split_rows.npz")
    static_partitions = archive(student/"split_rows.npz")
    for key, values in static_partitions.items():
        np.testing.assert_array_equal(values, partitions[key])
    np.testing.assert_array_equal(rows, partitions["spatial_evaluation"])
    for name, values in partitions.items():
        if name != "spatial_evaluation":
            assert not set(rows) & set(values), f"Base training/selection overlaps evaluation: {name}"
    assert len(np.unique(rows)) == len(rows) and len(np.unique(ids)) == len(ids)
    split = pd.read_csv(resolve(config["spatial_reference"])/"splits"/f"{event}.csv", keep_default_na=False)
    selected = split.set_index("array_row_index").loc[rows]
    np.testing.assert_array_equal(ids, selected.sample_id.to_numpy())
    assert selected.partition.eq("internal_validation").all()
    folder = resolve(config["dataset_root"])/event
    index = pd.read_csv(folder/"sample_index.csv", usecols=["array_row_index", "unit_id", "station_distance_km"])
    np.testing.assert_array_equal(index.array_row_index, np.arange(len(index)))
    np.testing.assert_array_equal(ids, event+":"+index.unit_id.iloc[rows].astype(str))
    raw = np.array(np.load(folder/"covars_extended.npy", mmap_mode="r")[rows], dtype=np.float32)
    waves = np.load(folder/"waveform_bank.npy", mmap_mode="r")
    mapping = np.array(np.load(folder/"waveform_index.npy", mmap_mode="r")[rows])
    crs = geography["events"][event]["internal_spatial_summary"]["native_crs"]
    xy = np.column_stack(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        selected.longitude, selected.latitude))
    payload = read_checkpoint(student/"best.pt")
    epayload = read_checkpoint(expert/"assisted/best.pt")
    assert payload["metadata"]["geotechnical"] == epayload["metadata"]["geotechnical"]
    with np.load(expert/"physical_parameters.npz", allow_pickle=False) as data:
        physical_metadata = json.loads(data["metadata_json"].item())
    assert payload["metadata"]["geotechnical"]["generator_sha256"] == physical_metadata["generator_sha256"]
    assert physical_metadata["checkpoint_sha256"] == sha256_file(expert/"inverse_parameters.pt")
    assert payload["metadata"]["geotechnical"]["archive_sha256"] == sha256_file(expert/"physical_parameters.npz")
    return dict(student_folder=student, expert_folder=expert, student_payload=payload, rows=rows, ids=ids,
                y=y, student=a["probabilities"].reshape(-1), expert=b["probabilities"].reshape(-1),
                physical=a["parameters"], static=raw, waveforms=waves, groups=mapping, xy=xy,
                distance=index.station_distance_km.iloc[rows].to_numpy(),
                blocks=selected.spatial_block_id.to_numpy(dtype=str),
                base_counts=read(expert/"protocol.json")["counts"])


@torch.inference_mode()
def common_inference(student, inverse, prep, raw, batch_size, physical_parameters=None):
    start = time.perf_counter()
    physical = []
    for i in range(0, len(raw), batch_size):
        encoded = prep.transform(pd.DataFrame(raw[i:i+batch_size], columns=STATIC_FEATURES))["encoded_features"]
        physical.append(inverse(torch.as_tensor(encoded, dtype=torch.float32)).cpu().numpy())
    physical = np.concatenate(physical)
    inverse_ms = (time.perf_counter()-start)*1000
    # Reuse original inputs for exact checkpoint-to-archive head comparison;
    # separately verify fresh CPU inversion against the original GPU export.
    head_physical = physical if physical_parameters is None else physical_parameters
    start = time.perf_counter()
    p = []
    for i in range(0, len(raw), batch_size):
        p.append(student(torch.as_tensor(raw[i:i+batch_size]), torch.as_tensor(head_physical[i:i+batch_size]))
                 .sigmoid().flatten().cpu().numpy())
    return physical, np.concatenate(p), inverse_ms, (time.perf_counter()-start)*1000


def run_event(config, out, event, geography, load_student):
    print(f"[{event}] loading original frozen models and aligned spatial predictions", flush=True)
    d = load_event(config, event, geography)
    dest = out/event
    dest.mkdir()
    student = frozen(load_student(d["student_folder"]/"best.pt", device="cpu"))
    expert = frozen(load_checkpoint(d["expert_folder"]/"assisted/best.pt", device="cpu"))
    inverse, prep, _ = load_inverse(d["expert_folder"]/"inverse_parameters.pt", device="cpu")
    digests = {name: state_digest(model) for name, model in (("student", student), ("expert", expert), ("inverse", inverse))}
    common_inference(student, inverse, prep, d["static"][:256], config["batch_size"])
    physical, live_student, inverse_ms, student_ms = common_inference(
        student, inverse, prep, d["static"], config["batch_size"], d["physical"])
    np.testing.assert_allclose(physical, d["physical"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(live_student, d["student"], atol=3e-6, rtol=2e-5)
    np.testing.assert_array_equal(live_student > .5, d["student"] > .5)
    scaling = d["student_payload"]["modelparam"]["static_preprocessing"]
    start = time.perf_counter()
    features = parameter_gain_features(d["static"], d["physical"], d["student"], d["xy"], d["groups"],
        d["distance"], scaling["center"], scaling["scale"], student.geotechnical_mean.cpu().numpy(),
        student.geotechnical_scale.cpu().numpy(), config["neighbors"])
    feature_ms = (time.perf_counter()-start)*1000
    assert features.shape == (len(d["rows"]), 25)
    np.savez_compressed(dest/"cheap_features.npz", row_indices=d["rows"], sample_ids=d["ids"],
        features=features, feature_names=np.array(PARAMETER_GAIN_FEATURE_NAMES), physical_parameters=d["physical"],
        xy=d["xy"], groups=d["groups"], blocks=d["blocks"])
    def adapter():
        return LazyWaveformExpert(expert, d["waveforms"], d["groups"], d["static"],
            batch_size=config["batch_size"], physical_parameters=d["physical"])
    print(f"[{event}] profiling incremental expert cost, excluding common inversion", flush=True)
    profiler = adapter()
    cost = profiler.profile(np.arange(min(config["profile_rows"], len(features))), config["profile_repeats"])
    cost["cost_weight_brier_per_ms"] = config["minimum_brier_gain"]/cost["row_ms"]
    cost["minimum_brier_gain"] = config["minimum_brier_gain"]
    cost["inverse_cost_included"] = False
    write_json(dest/"cost_profile.json", cost)
    n = len(features)
    fold_ids = np.full(n, -1, dtype=int)
    predicted_gain = np.full(n, np.nan)
    routed = d["student"].astype(float).copy()
    full_live = np.full(n, np.nan)
    called = np.zeros(n, dtype=bool)
    fold_records = []
    for fold, (train, test) in enumerate(buffered_folds(d["blocks"], d["xy"], config["spatial_folds"],
                                                      config["buffer_m"], config["block_size_m"])):
        folder = dest/f"fold_{fold}"
        folder.mkdir()
        np.savez_compressed(folder/"split.npz", train_positions=train, test_positions=test,
                            train_row_indices=d["rows"][train], test_row_indices=d["rows"][test])
        assert (fold_ids[test] == -1).all()
        fold_ids[test] = fold
        # Only this fold's training labels and offline expert predictions enter fitting.
        target = observed_gain(d["y"][train], d["student"][train], d["expert"][train])
        start = time.perf_counter()
        model = ExtraTreesRegressor(**config["gain_model"]).fit(features[train], target)
        fit_ms = (time.perf_counter()-start)*1000
        joblib.dump(model, folder/"gain_mean.joblib")
        start = time.perf_counter()
        gain, plan = mean_gain_plan(model, features[test], d["groups"][test], cost, config["minimum_brier_gain"])
        route_ms = (time.perf_counter()-start)*1000
        predicted_gain[test] = gain
        selected = test[plan.rows]
        full_proxy = len(test)*cost["row_ms"] + sum(cost["setup_ms"][str(g)] for g in np.unique(d["groups"][test]))
        # Persist the entire decision BEFORE live selected expert execution.
        np.savez_compressed(folder/"pre_call_plan.npz", test_positions=test, gains=gain,
                            selected_local_positions=plan.rows, selected_positions=selected,
                            selected_row_indices=d["rows"][selected])
        write_json(folder/"pre_call_plan.json", {"created_utc": utc_now(), "minimum_brier_gain": config["minimum_brier_gain"],
            "budget": "unbounded", "groups_to_encode": list(plan.newly_opened_groups),
            "predicted_gain_sum": plan.predicted_gain, "modeled_cost_ms": plan.modeled_cost,
            "full_expert_modeled_cost_ms": full_proxy, "test_labels_used": False,
            "test_expert_outputs_used": False, "decision_scope": "this held-out fold only"})
        live = adapter()
        start = time.perf_counter()
        actual = execute_plan(d["student"][test], plan, lambda rows: live(test[rows]))
        selected_expert_ms = (time.perf_counter()-start)*1000
        routed[test] = actual
        called[selected] = True
        np.testing.assert_array_equal(live.predicted_rows, selected)
        assert set(map(str, live.encoded_groups)) == set(plan.newly_opened_groups)
        np.testing.assert_allclose(routed[selected], d["expert"][selected], atol=3e-6, rtol=2e-5)
        assert (gain[plan.rows] > config["minimum_brier_gain"]).all()
        # Independent, separately charged all-expert reference, also cold per fold.
        baseline = adapter()
        start = time.perf_counter()
        full_live[test] = baseline(test)
        full_expert_ms = (time.perf_counter()-start)*1000
        np.testing.assert_allclose(full_live[test], d["expert"][test], atol=3e-6, rtol=2e-5)
        actual_gain = observed_gain(d["y"][test], d["student"][test], full_live[test])
        record = {"fold": fold, "gain_training_rows": len(train), "test_rows": len(test),
            "train_blocks": sorted(np.unique(d["blocks"][train]).tolist()),
            "test_blocks": sorted(np.unique(d["blocks"][test]).tolist()),
            "called_rows": len(selected), "call_fraction": len(selected)/len(test),
            "encoded_groups": live.encoded_groups, "all_expert_groups": baseline.encoded_groups,
            "routed_expert_proxy_ms": plan.modeled_cost, "all_expert_proxy_ms": full_proxy,
            "gain_fit_ms_offline": fit_ms, "gain_prediction_and_planning_ms": route_ms,
            "selected_expert_wall_ms": selected_expert_ms, "selected_encoding_ms": live.encoding_ms,
            "selected_row_ms": live.row_ms, "all_expert_wall_ms": full_expert_ms,
            "all_expert_encoding_ms": baseline.encoding_ms, "all_expert_row_ms": baseline.row_ms,
            "predicted_selected_gain_mean": float(gain[plan.rows].mean()) if len(selected) else None,
            "observed_selected_gain_mean": float(actual_gain[plan.rows].mean()) if len(selected) else None,
            "gain_prediction_rmse": float(np.sqrt(np.mean((gain-actual_gain)**2))),
            "student_metrics": score(d["y"][test], d["student"][test]),
            "routed_metrics": score(d["y"][test], routed[test]),
            "all_expert_metrics": score(d["y"][test], full_live[test])}
        write_json(folder/"execution_and_metrics.json", record)
        fold_records.append(record)
        print(f"[{event}] fold {fold+1}/{config['spatial_folds']}: train={len(train)}, evaluate={len(test)}, "
              f"expert={len(selected)} ({len(selected)/len(test):.1%}), "
              f"AUC={record['routed_metrics']['auc']}, F1={record['routed_metrics']['f1']:.6f}", flush=True)
    assert (fold_ids >= 0).all() and np.isfinite(predicted_gain).all() and np.isfinite(full_live).all()
    np.testing.assert_array_equal(routed[~called], d["student"][~called])
    np.testing.assert_allclose(routed[called], full_live[called], atol=3e-6, rtol=2e-5)
    np.testing.assert_array_equal(full_live > .5, d["expert"] > .5)
    for name, model in (("student", student), ("expert", expert), ("inverse", inverse)):
        assert digests[name] == state_digest(model)
    np.savez_compressed(dest/"oof_predictions.npz", row_indices=d["rows"], sample_ids=d["ids"],
        labels=d["y"], student=d["student"], routed=routed, expert_reference=d["expert"],
        expert_live=full_live, gain_mean=predicted_gain, called=called, fold_id=fold_ids)
    total = lambda key: sum(record[key] for record in fold_records)
    common_ms = inverse_ms + student_ms
    overhead_ms = feature_ms + total("gain_prediction_and_planning_ms")
    timing = {"device": "cpu", "threads": config["torch_threads"], "batch_size": config["batch_size"],
        "common_inverse_ms": inverse_ms, "student_head_ms": student_ms, "common_student_total_ms": common_ms,
        "cheap_feature_ms": feature_ms, "routing_overhead_ms": overhead_ms,
        "selected_expert_wall_ms": total("selected_expert_wall_ms"), "all_expert_wall_ms": total("all_expert_wall_ms"),
        "routed_total_wall_components_ms": common_ms+overhead_ms+total("selected_expert_wall_ms"),
        "all_expert_direct_wall_components_ms": inverse_ms+total("all_expert_wall_ms"),
        "all_expert_after_student_wall_components_ms": common_ms+total("all_expert_wall_ms"),
        "routed_expert_cost_fraction": total("routed_expert_proxy_ms")/total("all_expert_proxy_ms"),
        "routed_expert_proxy_ms": total("routed_expert_proxy_ms"), "all_expert_proxy_ms": total("all_expert_proxy_ms"),
        "selected_encoding_calls": sum(len(r["encoded_groups"]) for r in fold_records),
        "all_expert_encoding_calls": sum(len(r["all_expert_groups"]) for r in fold_records),
        "timing_scope": "CPU warm-model component timings; no file/model loading or offline profiling/training; fresh bank caches per fold",
        "wall_measurement_repetitions": 1, "proxy_profile_repetitions": config["profile_repeats"]}
    records = []
    for method, probs, fraction, relative_cost in (
        ("original_static_12_plus_2", d["student"], 0., 0.),
        ("gain_mean_routing_12_plus_2", routed, float(called.mean()), timing["routed_expert_cost_fraction"]),
        ("all_expert", full_live, 1., 1.)):
        records.append({"event": event, "method": method, **score(d["y"], probs),
                        "expert_call_fraction": fraction, "relative_incremental_expert_cost": relative_cost})
    observed = observed_gain(d["y"], d["student"], full_live)
    audit = {"rows": n, "spatial_blocks": len(np.unique(d["blocks"])), "folds": len(fold_records),
        "base_training_counts": d["base_counts"], "all_spatial_evaluation_rows_covered_once": True,
        "gain_supervision_union_rows": n, "gain_fold_training_counts": [r["gain_training_rows"] for r in fold_records],
        "gain_has_two_inverse_parameters": True, "gain_input_columns": features.shape[1],
        "student_saved_prediction_reused_exactly": True, "same_physical_parameters_for_both_arms": True,
        "unchanged_model_state_sha256": digests,
        "max_student_live_probability_difference": float(np.max(np.abs(live_student-d["student"]))),
        "max_fresh_inverse_parameter_difference": np.max(np.abs(physical-d["physical"]), axis=0).tolist(),
        "max_expert_live_probability_difference": float(np.max(np.abs(full_live-d["expert"]))),
        "called_rows": int(called.sum()), "row_gain_candidates": int((predicted_gain>config["minimum_brier_gain"]).sum()),
        "observed_selected_gain_mean": float(observed[called].mean()) if called.any() else None,
        "predicted_selected_gain_mean": float(predicted_gain[called].mean()) if called.any() else None,
        "selected_gain_positive_fraction": float((observed[called]>0).mean()) if called.any() else None,
        "gain_prediction_rmse": float(np.sqrt(np.mean((predicted_gain-observed)**2))),
        "unselected_student_outputs_unchanged": True, "per_fold_plans_saved_before_live_expert": True,
        "final_holdout_access": False, "target_labels_npy_opened": False}
    write_json(dest/"audit.json", audit)
    write_json(dest/"timing.json", timing)
    write_json(dest/"metrics.json", records)
    write_json(dest/"folds.json", fold_records)
    # A separately marked final fit for future unlabeled maps, never scored here.
    final = ExtraTreesRegressor(**config["gain_model"]).fit(features,
        observed_gain(d["y"], d["student"], d["expert"]))
    joblib.dump(final, dest/"gain_mean_final_for_future_inference.joblib")
    write_json(dest/"final_model.json", {"fit_rows": n, "evaluation_results_for_this_fit": None,
        "note": "All reported scores use spatial OOF models, never this all-row fitted model.",
        "feature_names": list(PARAMETER_GAIN_FEATURE_NAMES)})
    return records, audit, timing


def report(out, records, audits, timings, config):
    names = {"original_static_12_plus_2": "原静态学生（12+2）", "gain_mean_routing_12_plus_2": "收益均值路由（含2个反演参数）", "all_expert": "全部调用专家"}
    lines = ["# 原静态学生＋收益均值路由：完整空间验证", "",
        f"调用门槛预先固定为预测 Brier 改善 > {config['minimum_brier_gain']}。同一折内，候选位置的总收益还须覆盖共享波形编码成本；无调用比例上限。调用后直接用专家概率替换，分类一律采用严格 p > 0.5。", "",
        "学生复用 2026-09-20 原有完整训练的 12+2 LN 模型及逐点预测，专家复用与其配对的含波形模型。收益回归为64棵 ExtraTrees、最大深度6、最小叶12、种子420；输入25项：12静态变量、2反演参数、学生概率/熵/边界、2个训练分布偏移量、台站距离/缺失标记、共享组比例、3个学生邻域统计。", "",
        "原模型已使用目标域训练标签，因此这是有监督迁移后的空间验证。收益模块在原空间验证区进行4折空间交叉拟合，10 km整块留出且排除1 km缓冲；每点由未见其标签的收益模型路由。此区域此前已用于评价，本轮还在其他折使用其标签训练收益模型，因此不能称为全新独立测试或零样本泛化。最终保留区未访问。", "",
        "|地区|方法|AUC|AP|F1|ACC|Precision|Recall|FPR|Brier↓|专家调用比例|追加专家成本比例|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        values = "|".join(f"{r[k]:.6f}" for k in ("auc", "ap", "f1", "binary_accuracy", "precision", "recall", "fpr", "brier"))
        lines.append(f"|{r['event']}|{names[r['method']]}|{values}|{r['expert_call_fraction']:.2%}|{r['relative_incremental_expert_cost']:.2%}|")
    lines += ["", "全部指标按每地区全部空间验证点合并计算；4折是空间收益交叉拟合，非4次独立重复，不报告虚构的重复实验标准差。没有根据本轮指标调整调用门槛或分类阈值。", "",
        "|地区|验证点数|空间块数|各折收益训练点数|调用点数|实际/预测已调用均值收益|波形编码次数（路由/全部）|",
        "|---|---:|---:|---|---:|---|---|"]
    for event, a in audits.items():
        t = timings[event]
        lines.append(f"|{event}|{a['rows']}|{a['spatial_blocks']}|{a['gain_fold_training_counts']}|{a['called_rows']}|{a['observed_selected_gain_mean']:.6f} / {a['predicted_selected_gain_mean']:.6f}|{t['selected_encoding_calls']} / {t['all_expert_encoding_calls']}|")
    lines += ["", "各折独立分配共享成本，波形缓存每折清空，避免其他折标签通过跨折组决策间接影响当前点。故上表编码次数跨折相加。每折计划在实际专家执行前落盘；未调用位置保持原学生概率。2个反演参数只在公共学生路径计算一次，不重复计入追加专家费用。", "",
        "|地区|原学生含反演(ms)|路由总计(ms)|直接全专家含反演(ms)|先学生再全专家(ms)|收益特征/预测/分配开销(ms)|",
        "|---|---:|---:|---:|---:|---:|"]
    for event,t in timings.items():
        values = "|".join(f"{t[k]:.2f}" for k in ("common_student_total_ms", "routed_total_wall_components_ms", "all_expert_direct_wall_components_ms", "all_expert_after_student_wall_components_ms", "routing_overhead_ms"))
        lines.append(f"|{event}|{values}|")
    lines += ["", "成本比例是3次离线剖析得到的线性代理；毫秒表为CPU双线程、batch256的单次组件计时，不含文件/模型加载、离线剖析和收益训练，不能等同于稳定部署端到端加速。直接全专家路径无需先运行学生头，故单独列出。", "",
        "可复现命令：`D:/code/new-real/.venv/Scripts/python.exe tools/run_original_student_gain.py --config params/original_student_gain_20260921.json`。再次运行应先复制配置并改 output_dir；调整 minimum_brier_gain 后另建输出，保留本轮记录。", "",
        "comparison.csv 为完整指标；每地区 oof_predictions.npz 保存逐点结果，cheap_features.npz 保存含2参数的25列输入，fold_*/ 保存空间划分、收益模型、预调用计划和执行日志。最终全行拟合模型只供未来新区域推理，本报告不使用其训练内预测。"]
    (out/"报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params/original_student_gain_20260921.json")
    args = parser.parse_args()
    config_path = resolve(args.config)
    config = read(config_path)
    if config["device"] != "cpu" or config["classification_threshold"] != .5 or config["expert_weight"] != 1.:
        raise ValueError("This locked runner uses CPU, strict p > .5, and direct expert replacement.")
    torch.set_num_threads(config["torch_threads"])
    out = resolve(config["output_dir"])
    geography, identity = lock(config, out, config_path)
    spec = importlib.util.spec_from_file_location("original_static_ln_loader", resolve(config["student_loader"]))
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    records, audits, timings = [], {}, {}
    start = time.perf_counter()
    with threadpool_limits(limits=config["torch_threads"]):
        for event in config["regions"]:
            current, audits[event], timings[event] = run_event(config, out, event, geography, loader.load_parameter_only)
            records.extend(current)
    for path, digest in identity.items():
        assert sha256_file(path) == digest, f"Input mutated during experiment: {path}"
    write_csv(out/"comparison.csv", records)
    write_json(out/"comparison.json", records)
    report(out, records, audits, timings, config)
    write_json(out/"verification.json", {"completed_utc": utc_now(), "elapsed_seconds": time.perf_counter()-start,
        "inputs_unchanged": True, "events": audits, "config_sha256": sha256_file(config_path),
        "status": "complete", "final_holdout_access": False})
    print(f"COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
