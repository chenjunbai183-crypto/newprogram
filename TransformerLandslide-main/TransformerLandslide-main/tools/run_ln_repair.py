"""Guarded LN inversion + assisted retraining; reuse the existing baseline."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "MLP-PINN")]
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from mlp_pinn import export_parameters, load_inverse
from mlp_pinn.inversion import _write_json as write_json
from mlp_pinn.health import parameter_health, require_healthy
from src.checkpoint import load_checkpoint
from src.cross_event import frozen, metric_record, predict_rows, utc_now, state_digest
from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file
from src.experiments import train_experiment
from src.parameter_system import comparison_split, run_comparison


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_json(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Existing experiment identity differs: {path}")
    write_json(path, value)


def reference_files(suite):
    old = ROOT / suite["reference_run"]
    return [old / p for p in ("baseline/best.pt", "baseline/test_predictions.npz", "baseline/test_metrics.json",
        "assisted/best.pt", "inverse_parameters.pt", "physical_parameters.npz", "split_ids.json",
        "cross_event/noto_development.npz", "cross_event/Kaikōura_development.npz")]


def identity(suite, config_path):
    old = ROOT / suite["reference_run"]
    paths = [*sorted((ROOT / "src").glob("*.py")),
             *sorted((ROOT.parents[1] / "MLP-PINN/mlp_pinn").glob("*.py")),
             Path(__file__), config_path, old / "baseline_source.json", old / "system_config.json",
             ROOT / "data_interfaces/Nepal/pinn_features.csv", ROOT / "data_interfaces/Nepal/sample_ids.npy",
             *reference_files(suite)]
    for region in ("Nepal", "noto", "Kaikōura"):
        paths += [ROOT.parents[1] / "Dataset" / region / f for f in
                  ("covars_extended.npy", "labels.npy", "sample_index.csv")]
    return {str(p.resolve()): sha256_file(p) for p in paths}


def prepare(suite):
    old, folder = ROOT / suite["reference_run"], ROOT / suite["output_dir"]
    base, settings = read(old / "baseline_source.json"), read(old / "system_config.json")
    ids = np.load(settings["sample_ids"], allow_pickle=False)
    _, _, _, test, optimization, validation = comparison_split(base, ids, ROOT)
    fit, selection = train_test_split(ids[optimization], test_size=settings["inverse"]["selection_fraction"],
                                      random_state=settings["inverse"]["training"]["seed"])
    partitions = {"transformer_optimization_ids": ids[optimization].tolist(),
                  "transformer_validation_ids": ids[validation].tolist(), "test_ids": ids[test].tolist(),
                  "inverse_fit_ids": fit.tolist(), "inverse_selection_ids": selection.tolist()}
    if partitions != read(old / "split_ids.json"):
        raise AssertionError("Source sample partitions changed.")
    if base["modelparam"]["static_normalization"] != "layernorm":
        raise ValueError("This repair must use the existing LN Transformer configuration.")
    base["trainparam"].update(ckpt=str(folder / "baseline_unused/best.pt"), resume=True, record_gpu_memory=False)
    settings.update(baseline_params=str(folder / "baseline_source.json"), output_dir=str(folder))
    settings["inverse"]["model"].update(suite["inverse_model"])
    settings["inverse"]["training"].update(suite["inverse_training"])
    fixed_json(folder / "baseline_source.json", base)
    fixed_json(folder / "system_config.json", settings)
    fixed_json(folder / "expected_split_ids.json", partitions)
    fixed_json(folder / "reference_artifacts.json", {str(p): sha256_file(p) for p in reference_files(suite)})
    protocol = {"dataset_version": "qgis-static-aligned-20260915", "training_region": "Nepal",
        "inverse_fit_rows": len(fit), "inverse_selection_rows": len(selection),
        "transformer_optimization_rows": len(optimization), "transformer_validation_rows": len(validation),
        "source_test_rows": len(test), "inverse_epochs": settings["inverse"]["training"]["epochs"],
        "assisted_epochs": base["trainparam"]["nepoch"], "seed": base["trainparam"]["seed"],
        "inverse_model": settings["inverse"]["model"], "inverse_training": settings["inverse"]["training"],
        "baseline_retrained": False, "baseline_reference": str(old / "baseline/best.pt"),
        "old_assisted_checkpoint_reused_for_training": False, "new_assisted_scaler_fit_scope": "source optimization only",
        "target_fit_calls": 0, "target_threshold": .5, "final_target_holdout_used": False,
        "waveform_shape": [6513, 3], "monitor_enabled": False, "gpu_telemetry_enabled": False,
        "protocol_note": suite["protocol_note"]}
    fixed_json(folder / "protocol.json", protocol)
    return folder, settings, base, optimization


def export_targets(folder, suite, smoke=False):
    inverter, prep, provenance = load_inverse(folder / "inverse_parameters.pt", "cuda")
    before = state_digest(inverter)
    result = {}
    for event in ("noto", "Kaikōura"):
        bundle = EarthquakeBundle(ROOT.parents[1] / "Dataset", event)
        reference_path = ROOT / suite["reference_run"] / "cross_event" / f"{event}_development.npz"
        with np.load(reference_path, allow_pickle=False) as a:
            rows, ids, labels = a["row_indices"].copy(), a["sample_ids"].copy(), a["labels"].copy()
        with np.load(ROOT / suite["target_reference"] / "predictions" / f"{event}_development.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(rows, a["row_indices"])
            np.testing.assert_array_equal(ids, a["sample_ids"])
        if smoke:
            mapping = np.asarray(bundle.waveform_index[rows])
            positions = sorted(set(np.linspace(0, len(rows) - 1, 64, dtype=int).tolist()
                                   + [int(np.flatnonzero(mapping == g)[0]) for g in np.unique(mapping)]))
            rows, ids, labels = rows[positions], ids[positions], labels[positions]
        np.testing.assert_array_equal(bundle.sample_ids[rows], ids)
        np.testing.assert_array_equal(bundle.labels[rows], labels)
        manifest = pd.read_csv(ROOT / suite["target_reference"] / "splits" / f"{event}.csv")
        allowed = set(manifest.loc[manifest.partition == "development", "array_row_index"].tolist())
        if not set(rows.tolist()).issubset(allowed):
            raise AssertionError("Target export attempted to use held-out or buffer rows.")
        table = pd.DataFrame(np.asarray(bundle.covariates[rows]), columns=STATIC_FEATURES)
        table["sample_id"] = ids
        path = folder / "cross_event" / f"{event}_parameters.npz"
        export_parameters(inverter, prep, provenance, table, path, require_nondegenerate=True,
                          checkpoint_sha256=sha256_file(folder / "inverse_parameters.pt"))
        with np.load(path, allow_pickle=False) as a:
            meta = json.loads(a["metadata_json"].item())
        np.savez_compressed(folder / "cross_event" / f"{event}_rows.npz", row_indices=rows, sample_ids=ids, labels=labels)
        result[event] = {"rows": len(rows), "parameter_file": str(path), "sha256": sha256_file(path),
                         "generator_sha256": meta["generator_sha256"], "health": meta["parameter_health"]}
    assert before == state_digest(inverter)
    write_json(folder / "target_exports.json", result)
    del inverter
    torch.cuda.empty_cache()
    return result


def evaluate_targets(folder, suite, smoke=False):
    model = frozen(load_checkpoint(folder / "assisted/best.pt", "cuda"))
    original_state = state_digest(model)
    expected = torch.load(folder / "assisted/best.pt", map_location="cpu", weights_only=True)["metadata"]["geotechnical"]["generator_sha256"]
    records, checks = [], {}
    for event in ("noto", "Kaikōura"):
        bundle = EarthquakeBundle(ROOT.parents[1] / "Dataset", event)
        with np.load(folder / "cross_event" / f"{event}_rows.npz", allow_pickle=False) as a:
            rows, ids, labels = a["row_indices"], a["sample_ids"], a["labels"]
        with np.load(folder / "cross_event" / f"{event}_parameters.npz", allow_pickle=False) as a:
            physical = a["parameters"]
            np.testing.assert_array_equal(a["sample_ids"], ids)
            if json.loads(a["metadata_json"].item())["generator_sha256"] != expected:
                raise AssertionError("New assisted model and parameters came from different inverters.")
        logits, probabilities, check = predict_rows(model, bundle, rows, physical, batch_size=256, cache_bank=True)
        arrays = dict(row_indices=rows, sample_ids=ids, labels=labels, phi_rad=physical[:, 0],
                      cohesion_per_thickness_kpa_per_m=physical[:, 1], assisted_logits=logits,
                      assisted_probabilities=probabilities)
        if not smoke:
            old_path = ROOT / suite["reference_run"] / "cross_event" / f"{event}_development.npz"
            with np.load(old_path, allow_pickle=False) as old:
                np.testing.assert_array_equal(ids, old["sample_ids"])
                np.testing.assert_array_equal(labels, old["labels"])
                arrays["baseline_probabilities"] = old["baseline_probabilities"].copy()
                arrays["baseline_logits"] = old["baseline_logits"].copy()
            records.append({"event": event, "model": "baseline_reused", **metric_record(labels, arrays["baseline_probabilities"], .5)})
            records.append({"event": event, "model": "assisted_retrained", **metric_record(labels, probabilities, .5)})
        np.savez_compressed(folder / "cross_event" / f"{event}_development.npz", **arrays)
        checks[event] = check
    assert state_digest(model) == original_state
    write_json(folder / "cross_event/verification.json", {"events": checks, "integration_smoke_only": smoke,
        "model_unchanged": True, "target_fit_calls": 0, "final_holdout_used": False,
        "baseline_predictions_reused": not smoke})
    write_json(folder / "cross_event/metrics.json", records)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return records


def verify_assisted(folder, optimization_ids, settings):
    payload = torch.load(folder / "assisted/best.pt", map_location="cpu", weights_only=True)
    ids = np.load(settings["sample_ids"], allow_pickle=False)
    positions = {v: i for i, v in enumerate(ids)}
    optimization = np.array([positions[v] for v in optimization_ids], dtype=int)
    with np.load(folder / "physical_parameters.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(ids, a["sample_ids"])
        parameters = a["parameters"][optimization]
        generator = json.loads(a["metadata_json"].item())["generator_sha256"]
    mean, scale = parameters.mean(0), parameters.std(0)
    if not (scale > 1e-6).all():
        raise AssertionError("New assisted training parameters are degenerate.")
    np.testing.assert_array_equal(np.array(payload["modelparam"]["geotechnical_mean"], dtype=np.float32), mean)
    np.testing.assert_array_equal(np.array(payload["modelparam"]["geotechnical_scale"], dtype=np.float32), scale)
    assert payload["metadata"]["geotechnical"]["generator_sha256"] == generator
    return {"mean": mean.tolist(), "scale": scale.tolist(), "fit_rows": len(optimization),
            "source_optimization_scaler_exact": True, "generator_sha256": generator}


def preflight(suite, config_path):
    output, settings, base, optimization = prepare(suite)
    folder = output / "preflight"
    settings, base = deepcopy(settings), deepcopy(base)
    base["dataprepinargs"]["sample_rows"] = optimization[:80].tolist()
    base["trainparam"].update(nepoch=1, resume=False, verbose=False)
    settings["inverse"]["training"].update(epochs=3, verbose=True)
    settings.update(output_dir=str(folder), baseline_params=str(folder / "baseline_source.json"))
    write_json(folder / "baseline_source.json", base)
    write_json(folder / "system_config.json", settings)
    run_comparison(settings, ROOT, "cuda", prepare_only=True)
    export_targets(folder, suite, smoke=True)
    model, history, scores = train_experiment(read(folder / "assisted_config.json"), ROOT, "cuda")
    del model, history
    gc.collect()
    torch.cuda.empty_cache()
    scaler = verify_assisted(folder, read(folder / "split_ids.json")["transformer_optimization_ids"], settings)
    evaluate_targets(folder, suite, smoke=True)
    progress = read(folder / "inverse_parameters.progress.json")
    report = {"status": "passed", "completed_utc": utc_now(), "kind": "80 source candidate rows, integration only",
        "full_waveform_shape": [6513, 3], "inverse_epochs": 3, "assisted_epochs": 1,
        "first_inverse_update": progress["first_update"], "inverse_selected_health": progress["selected_health"],
        "assisted_scaler": scaler, "both_targets_cached_direct_checked": True,
        "checkpoint_reload_verified": True, "baseline_not_retrained": True}
    write_json(output / "preflight.json", report)
    fixed_json(output / "input_identity.json", identity(suite, config_path))
    print(json.dumps(report, indent=2), flush=True)


def write_results(folder, suite, source, records):
    inverter, _, _ = load_inverse(folder / "inverse_parameters.pt", "cpu")
    parameter_summary = {}
    for event in ("Nepal", "noto", "Kaikōura"):
        path = folder / "physical_parameters.npz" if event == "Nepal" else folder / "cross_event" / f"{event}_parameters.npz"
        with np.load(path, allow_pickle=False) as a:
            values = a["parameters"]
        health = parameter_health(values, inverter)
        require_healthy(health, f"Final {event} parameters")
        parameter_summary[event] = health
    write_json(folder / "parameter_statistics.json", parameter_summary)
    lines = ["**修复后的 LN 训练已完成。**", "", suite["protocol_note"], "",
             "|范围|样本数|φ范围（rad）|c/t范围（kPa/m）|", "|---|---:|---:|---:|"]
    for event, h in parameter_summary.items():
        p, q = h["columns"]
        lines.append(f"|{event}|{h['rows']}|{p['min']:.6f}～{p['max']:.6f}|{q['min']:.6f}～{q['max']:.6f}|")
    lines += ["", "|事件|模型|样本数|ROC-AUC|AP|F1|Recall|FPR|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"|{r['event']}|{r['model']}|{r['n_samples']}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|{r['recall']:.6f}|{r['fpr']:.6f}|")
    lines += ["", "Nepal 源测试结果保存在 source_comparison.json。原始 baseline 及目标 baseline 预测复用既有 LN 实验；"
              "修复后的反演器和辅助模型均从头训练。目标开发区沿用严格 p > 0.5；最终保留区未使用。",
              "", "参数不再退化只证明训练与导出正常，不代表已通过实测岩土参数精度验证。"]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(suite, config_path):
    folder, settings, _, _ = prepare(suite)
    if read(folder / "preflight.json").get("status") != "passed":
        raise RuntimeError("Run the full-waveform preflight before formal training.")
    fixed_json(folder / "input_identity.json", identity(suite, config_path))
    state = {"pid": os.getpid(), "state": "running", "started_utc": utc_now(),
             "monitor_enabled": False, "baseline_retrained": False}
    def stage(name):
        state.update(stage=name)
        write_json(folder / "job_state.json", state)
    try:
        marker = folder / "prepared.json"
        if marker.exists():
            for name, digest in read(marker).items():
                if sha256_file(folder / name) != digest:
                    raise ValueError(f"Prepared artifact changed: {name}")
        else:
            stage("inverse_training")
            run_comparison(settings, ROOT, "cuda", prepare_only=True)
            if read(folder / "split_ids.json") != read(folder / "expected_split_ids.json"):
                raise AssertionError("Source training partitions changed.")
            export_targets(folder, suite)
            names = ["inverse_parameters.pt", "physical_parameters.npz", "assisted_config.json", "split_ids.json",
                     "cross_event/noto_parameters.npz", "cross_event/Kaikōura_parameters.npz"]
            write_json(marker, {name: sha256_file(folder / name) for name in names})
        completed = folder / "assisted_training_complete.json"
        if not completed.exists():
            stage("assisted_training")
            model, history, metrics = train_experiment(read(folder / "assisted_config.json"), ROOT, "cuda")
            scores = {"best_epoch_zero_based": history.best_epoch, **metrics}
            del model, history
            gc.collect()
            torch.cuda.empty_cache()
            write_json(completed, {"metrics": scores, "checkpoint_sha256": sha256_file(folder / "assisted/best.pt")})
        else:
            result = read(completed)
            assert result["checkpoint_sha256"] == sha256_file(folder / "assisted/best.pt")
            scores = result["metrics"]
        stage("verification_and_frozen_target_evaluation")
        old = ROOT / suite["reference_run"]
        scaler = verify_assisted(folder, read(folder / "expected_split_ids.json")["transformer_optimization_ids"], settings)
        with np.load(old / "baseline/test_predictions.npz", allow_pickle=False) as a, np.load(folder / "assisted/test_predictions.npz", allow_pickle=False) as b:
            np.testing.assert_array_equal(a["row_indices"], b["row_indices"])
            np.testing.assert_array_equal(a["labels"], b["labels"])
        source = {"baseline_reused": read(old / "baseline/test_metrics.json"), "assisted_retrained": scores,
                  "assisted_scaler": scaler, "same_source_test_rows": True}
        write_json(folder / "source_comparison.json", source)
        records = evaluate_targets(folder, suite)
        write_results(folder, suite, source, records)
        for path, digest in read(folder / "reference_artifacts.json").items():
            assert sha256_file(path) == digest, f"Reference artifact changed: {path}"
        fixed_json(folder / "input_identity.json", identity(suite, config_path))
        state.update(state="complete", stage="complete", completed_utc=utc_now(), reference_artifacts_unchanged=True)
        write_json(folder / "job_state.json", state)
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), failed_utc=utc_now())
        write_json(folder / "job_state.json", state)
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "params/ln_repair_20260920.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.prepare and not torch.cuda.is_available():
        raise RuntimeError("This full-waveform LN experiment requires CUDA.")
    suite = read(args.config)
    if args.prepare:
        prepare(suite)
    elif args.preflight:
        preflight(suite, args.config.resolve())
    else:
        run(suite, args.config.resolve())


if __name__ == "__main__":
    main()
