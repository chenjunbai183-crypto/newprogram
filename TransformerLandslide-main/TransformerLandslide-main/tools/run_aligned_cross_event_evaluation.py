"""Rerun frozen Nepal inference on the accepted aligned targets, without a data audit."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))

import numpy as np
import pandas as pd
import torch

from mlp_pinn.inversion import export_parameters, load_inverse
from src.checkpoint import load_checkpoint
from src.cross_event import frozen, metric_record, predict_rows, state_digest, utc_now, write_csv, write_json
from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file
from summarize_cross_event_evaluation import inspect_artifacts, plots, NAMES


def resolve(value):
    return (ROOT / value).resolve()


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def copy_fixed(source, destination):
    """Preserve previously locked experiment artifacts; never select new target rows."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise ValueError(f"Existing artifact differs: {destination}")
    else:
        shutil.copyfile(source, destination)


def run(config):
    output, source_run, data_root, previous = (
        resolve(config[key]) for key in ("output_dir", "source_run", "dataset_root", "previous_run")
    )
    if config["regions"] != ["noto", "Kaikōura"] or config["threshold"] != 0.5:
        raise ValueError("Keep both original target events and the source p > 0.5 rule.")
    if config["data_audit"] != "skipped_as_requested":
        raise ValueError("This entry point accepts the updated data without a separate audit.")
    started = time.monotonic()
    lock = json.loads(read_json(previous / "spatial_split_lock.json"))
    copy_fixed(previous / "spatial_split_lock.json", output / "spatial_split_lock.json")
    for event in config["regions"]:
        path = previous / "splits" / f"{event}.csv"
        if sha256_file(path) != lock["manifest_sha256"][event]:
            raise ValueError("Previous experiment split artifact has changed.")
        copy_fixed(path, output / "splits" / path.name)
    write_json(output / "split_reuse.json", {
        "previous_run": str(previous), "partitions_reselected": False,
        "split_lock_copied_byte_for_byte": True,
        "note": "The copied lock records its original data metadata. Current data version is in run_manifest.json."
    })
    checkpoints = {name: source_run / name / "best.pt" for name in NAMES}
    inverse_path = source_run / "inverse_parameters.pt"
    protected = [*checkpoints.values(), inverse_path, source_run / "physical_parameters.npz",
                 source_run / "comparison.json", source_run / "split_ids.json"]
    before = {str(path): sha256_file(path) for path in protected}
    previous_identity = json.loads(read_json(previous / "run_identity.json"))
    for path, digest in before.items():
        if previous_identity["protected_source_files_sha256"].get(path) != digest:
            raise ValueError(f"Nepal source artifact changed since the prior transfer run: {path}")
    code = [*sorted((ROOT / "src").glob("*.py")),
            *sorted((ROOT.parents[1] / "MLP-PINN/mlp_pinn").glob("*.py")),
            Path(__file__).resolve(), ROOT / "tools/summarize_cross_event_evaluation.py"]
    identity = {"config": config, "protected_source_files_sha256": before,
                "implementation_sha256": {str(path): sha256_file(path) for path in code},
                "split_lock_sha256": sha256_file(output / "spatial_split_lock.json")}
    identity_path = output / "run_identity.json"
    if identity_path.exists() and json.loads(read_json(identity_path)) != identity:
        raise ValueError("Run identity changed. Use another output directory.")
    write_json(identity_path, identity)
    for name, destination in (("metadata.json", "dataset_metadata_as_supplied.json"),
                              ("SHA256SUMS.txt", "dataset_SHA256SUMS_as_supplied.txt")):
        copy_fixed(data_root / name, output / destination)
    write_json(output / "status.json", {"state": "running", "stage": "load_frozen_models", "started_utc": utc_now()})
    print("Accepted aligned data; skipping dataset hash audit, feature diagnostics, and Nepal reinference.", flush=True)
    models, payloads = {}, {}
    for name, path in checkpoints.items():
        models[name], payloads[name] = load_checkpoint(path, config["device"], return_payload=True)
        frozen(models[name])
        if payloads[name]["metadata"]["config"]["dataprepinargs"]["bundle_region"] != "Nepal":
            raise ValueError("Expected a Nepal-trained checkpoint.")
    inverter, preprocessor, provenance = load_inverse(inverse_path, config["device"])
    inverter_before, prep_before = state_digest(inverter), deepcopy(preprocessor.state_dict())
    if tuple(preprocessor.numerical_columns) != STATIC_FEATURES or preprocessor.categorical_columns:
        raise ValueError("Expected the source 12-numeric-feature inverter.")
    expected_generator = payloads["assisted"]["metadata"]["geotechnical"]["generator_sha256"]
    write_json(output / "preprocessing.json", {
        "pinn_preprocessor": prep_before,
        "waveform_transform": "NCT float64 -> NTC float32; unchanged source inference",
        "static_transform": "identity then float32, as in the source bundle training path",
        "parameter_order": ["phi_rad", "cohesion_per_thickness_kpa_per_m"],
        "assisted_parameter_mean": models["assisted"].geotechnical_mean.cpu().tolist(),
        "assisted_parameter_scale": models["assisted"].geotechnical_scale.cpu().tolist(),
        "fitted_on_target": False
    })
    all_metrics, execution = [], {}
    for event in config["regions"]:
        print(f"START {event}: frozen Nepal PINN, then both frozen Transformers.", flush=True)
        write_json(output / "status.json", {"state": "running", "stage": event, "updated_utc": utc_now()})
        bundle = EarthquakeBundle(data_root, event)
        split = pd.read_csv(output / "splits" / f"{event}.csv", keep_default_na=False)
        # Required row binding during inference, not a new data-alignment investigation.
        np.testing.assert_array_equal(split["sample_id"], bundle.sample_ids)
        np.testing.assert_array_equal(split["array_row_index"], np.arange(len(bundle)))
        rows = np.flatnonzero(split["partition"].to_numpy() == "development")
        ids = bundle.sample_ids[rows]
        table = pd.DataFrame(np.asarray(bundle.covariates[rows]), columns=STATIC_FEATURES)
        table.insert(0, "sample_id", ids)
        parameter_path = output / "parameters" / f"{event}_development.npz"
        export_parameters(inverter, preprocessor, provenance, table, parameter_path,
                          checkpoint_sha256=before[str(inverse_path)])
        with np.load(parameter_path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["sample_ids"], ids)
            physical = archive["parameters"].copy()
            metadata = json.loads(str(archive["metadata_json"].item()))
        if metadata["generator_sha256"] != expected_generator:
            raise ValueError("Parameter generator differs from the assisted source checkpoint.")
        execution[event] = {"rows": len(rows), "generator_sha256": expected_generator, "models": {}}
        predictions = {}
        for name, model in models.items():
            step_started = time.monotonic()
            print(f"{event} {name}: predicting {len(rows):,} development samples.", flush=True)
            logits, probabilities, check = predict_rows(
                model, bundle, rows, physical if name == "assisted" else None,
                batch_size=config["cached_batch_size"], cache_bank=True,
                progress=lambda done, total: print(f"{event} {name}: {done:,}/{total:,}", flush=True)
            )
            check["elapsed_seconds"] = time.monotonic() - step_started
            execution[event]["models"][name] = check
            predictions[name + "_logits"] = logits
            predictions[name + "_probabilities"] = probabilities
        y = bundle.labels[rows].astype(np.int8)
        for name in NAMES:
            all_metrics.append({"event": event, "partition": "development", "model": name,
                                **metric_record(y, predictions[name + "_probabilities"], config["threshold"])})
        pred_dir = output / "predictions"
        pred_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            pred_dir / f"{event}_development.npz", event=np.full(len(rows), event), sample_ids=ids,
            row_indices=rows, spatial_block_id=split["spatial_block_id"].to_numpy(dtype=str)[rows],
            labels=y, phi_rad=physical[:, 0], cohesion_per_thickness_kpa_per_m=physical[:, 1], **predictions
        )
        columns = ("original_row_index", "spatial_block_id", "longitude", "latitude", "strict_label",
                   "constructed_negative", "waveform_record_id", "station_distance_km")
        exported = pd.DataFrame(bundle.index).iloc[rows][list(columns)].reset_index(drop=True)
        exported.insert(0, "array_row_index", rows)
        exported.insert(0, "sample_id", ids)
        exported.insert(0, "event", event)
        exported["partition"], exported["label"] = "development", y
        exported["phi_rad"] = physical[:, 0].astype(float)
        exported["phi_deg"] = np.rad2deg(physical[:, 0]).astype(float)
        exported["cohesion_per_thickness_kpa_per_m"] = physical[:, 1].astype(float)
        for key, values in predictions.items():
            exported[key] = values.astype(float)
        for name in NAMES:
            exported[name + "_prediction"] = (predictions[name + "_probabilities"] > config["threshold"]).astype(int)
        exported["threshold"] = config["threshold"]
        exported.to_csv(pred_dir / f"{event}_development.csv", index=False, encoding="utf-8-sig")
        write_json(output / "execution_checks.json", execution)
        write_json(output / "metrics.json", all_metrics)
        print(f"DONE {event}: predictions and metrics saved.", flush=True)
    if before != {str(path): sha256_file(path) for path in protected}:
        raise AssertionError("Source artifacts changed during inference.")
    if inverter_before != state_digest(inverter) or prep_before != preprocessor.state_dict():
        raise AssertionError("Source PINN or preprocessing changed during inference.")
    write_csv(output / "metrics.csv", all_metrics)
    manifest = {
        "completed_utc": utc_now(), "status": "inference_complete", "config": config,
        "model_training_steps": 0, "target_preprocessing_fit_calls": 0, "threshold_searches": 0,
        "main_inference_groups": len(all_metrics), "source_files_unchanged": True,
        "pinn_and_preprocessor_unchanged": True, "final_holdout_predicted": False, "final_holdout_scored": False,
        "split_summary": lock["regions"], "dataset_version": config["dataset_version"],
        "dataset_files_sha256_verified": False, "data_audit": config["data_audit"],
        "input_handling": "Existing loader and necessary row binding only; no standalone dataset validation.",
        "model_checkpoints": {name: {"path": str(path), "sha256": before[str(path)],
                                    "epoch_zero_based": payloads[name]["epoch"]} for name, path in checkpoints.items()},
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                    "device": str(next(models["baseline"].parameters()).device),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "model_compute_dtype": "float32", "elapsed_seconds": time.monotonic() - started},
        "metrics": all_metrics
    }
    write_json(output / "run_manifest.json", manifest)


def summarize(config, config_path):
    output, previous = resolve(config["output_dir"]), resolve(config["previous_run"])
    manifest, records, events, deltas, proxies = inspect_artifacts(output, resolve(config["dataset_root"]))
    plots(output, events)
    old = json.loads(read_json(previous / "metrics.json"))
    changes = []
    for row in records:
        reference = next(r for r in old if (r["event"], r["model"]) == (row["event"], row["model"]))
        with np.load(previous / "predictions" / f"{row['event']}_development.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(events[row["event"]]["sample_ids"], archive["sample_ids"])
            np.testing.assert_array_equal(events[row["event"]]["labels"], archive["labels"])
        changes.append({"event": row["event"], "model": row["model"],
                        **{f"{prefix}_{key}": value for key in ("auc", "ap", "f1", "precision", "recall")
                           for prefix, value in (("previous", reference[key]), ("current", row[key]),
                                                 ("delta", row[key] - reference[key]))}})
    write_csv(output / "aligned_minus_previous.csv", changes)
    lines = ["# Nepal → 能登 / 新西兰：更新数据后的冻结迁移实验", "",
             f"数据版本：`{config['dataset_version']}`。四组推理均已完成。", "",
             "## 本轮结果", "",
             "| 目标事件 | 模型 | 样本数 | ROC-AUC | AP | F1 | Precision | Recall | Accuracy |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in records:
        lines.append(f"| {row['event']} | {NAMES[row['model']]} | {row['n_samples']:,} | " +
                     " | ".join(f"{row[key]:.6f}" for key in
                                ("auc", "ap", "f1", "precision", "recall", "binary_accuracy")) + " |")
    lines += ["", "## 与更新前同样本结果比较", "",
              "差值为本轮减上轮，空间划分、评估样本、标签、模型与阈值相同。", "",
              "| 目标事件 | 模型 | 原 AUC | 本轮 AUC | ΔAUC | 原 F1 | 本轮 F1 | ΔF1 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in changes:
        lines.append(f"| {row['event']} | {NAMES[row['model']]} | " +
                     " | ".join(f"{row[key]:+.6f}" if key.startswith("delta") else f"{row[key]:.6f}"
                                for key in ("previous_auc", "current_auc", "delta_auc", "previous_f1", "current_f1", "delta_f1")) + " |")
    lines += ["", "## 实验口径", "",
              "- 复用 `checkpoints/nepal_comparison_20260914` 中两种 Transformer 的 `best.pt` 与 `inverse_parameters.pt`。",
              "- 冻结 Nepal 权重、BatchNorm 统计量及预处理；训练更新、目标标准化拟合、阈值搜索均为 0。",
              "- 参数辅助版的目标 phi、c/t 由冻结 Nepal PINN 基于更新后的静态输入重新生成。",
              "- 判定规则为 `p > 0.5`。AP 为 average precision。所有指标从本轮实际逐样本预测计算。",
              "- 沿用上轮锁定空间开发区：能登 40,132，新西兰 64,132 个样本。最终保留区和缓冲区继续保留。",
              "- 按用户要求跳过独立数据检查、全文件哈希扫描及输入分布诊断。附带的数据清单为原样留存，未重新校验。",
              "- 实验输出核对通过：CSV/NPZ 一致、四组指标独立重算一致、源模型及预处理未改变。共享波形缓存与原始完整 forward 一致。",
              "- 本轮是单次冻结模型的空间开发区评估，不是交叉验证均值或最终保留区测试。", "",
              "## 结果文件", "",
              "- `metrics.csv` / `metrics.json`：四组指标及混淆矩阵。",
              "- `predictions/`：逐样本概率、logit、标签、参数及空间身份；`parameters/`：本轮重新推理的参数。",
              "- `aligned_minus_previous.csv`：更新前后同样本结果变化；`assisted_minus_baseline.csv`：辅助版减基线。",
              "- `roc_pr_curves.png` / `.svg`：ROC 与 PR 曲线；`verification.json`：实验输出核对。",
              "- `run_manifest.json` / `run_identity.json`：配置、模型来源、运行记录；`splits/`：沿用的划分。", "",
              "## 复现", "", "在当前 Transformer 工程目录执行：", "", "```powershell",
              f"& 'D:\\code\\new-real\\.venv\\Scripts\\python.exe' -u -X utf8 tools/run_aligned_cross_event_evaluation.py --config '{config_path.as_posix()}'",
              "```", "", "仅重新汇总和绘图可追加 `--report-only`。"]
    (output / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["status"] = "complete"
    manifest["prediction_artifact_verification"] = "passed"
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "status.json", {"state": "complete", "completed_utc": utc_now(), "groups": 4})
    print(json.dumps({"status": "complete", "report": str(output / "实验报告.md"), "metrics": records}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "params/cross_event_aligned_20260915.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(read_json(args.config))
    output = resolve(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (output / "worker.lock").open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not args.report_only:
                run(config)
            summarize(config, args.config.resolve())
        except BaseException as error:
            write_json(output / "status.json", {"state": "failed", "updated_utc": utc_now(),
                                                "error_type": type(error).__name__, "error": str(error)})
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
