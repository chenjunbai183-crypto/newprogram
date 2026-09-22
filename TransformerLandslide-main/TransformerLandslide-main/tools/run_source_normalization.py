"""Source-only BN/LayerNorm comparison; sequential training, no monitor thread."""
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
from src.checkpoint import load_checkpoint
from src.cross_event import frozen, metric_record, predict_rows, utc_now, write_json, state_digest
from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file
from src.experiments import train_experiment
from src.parameter_system import comparison_split, run_comparison


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_json(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Existing experiment configuration differs: {path}")
    write_json(path, value)


def prepare(suite):
    old = ROOT / suite["reference_run"]
    output = ROOT / suite["output_dir"]
    original = read(old / "baseline_source.json")
    system = read(old / "system_config.json")
    ids = np.load(system["sample_ids"], allow_pickle=False)
    _, _, _, test, optimization, validation = comparison_split(original, ids, ROOT)
    fit, selection = train_test_split(ids[optimization], test_size=system["inverse"]["selection_fraction"],
                                      random_state=system["inverse"]["training"]["seed"])
    partitions = {"transformer_optimization_ids": ids[optimization].tolist(),
                  "transformer_validation_ids": ids[validation].tolist(), "test_ids": ids[test].tolist(),
                  "inverse_fit_ids": fit.tolist(), "inverse_selection_ids": selection.tolist()}
    if partitions != read(old / "split_ids.json"):
        raise AssertionError("Source partitions changed relative to the reference experiment.")
    for variant in suite["variants"]:
        folder = output / variant["name"]
        base = deepcopy(original)
        base["modelparam"].update(static_preprocessing={"mode": "robust_asinh", "feature_names": list(STATIC_FEATURES)},
                                  static_normalization=variant["normalization"], static_normalization_eps=1e-3)
        base["trainparam"].update(ckpt=str(folder / "baseline/best.pt"), resume=True, record_gpu_memory=False)
        settings = deepcopy(system)
        settings.update(baseline_params=str(folder / "baseline_source.json"), output_dir=str(folder))
        settings["inverse"]["model"].update(normalization=variant["normalization"], normalization_eps=1e-3)
        settings["inverse"]["preprocessing"].update(include_lithology=False, numeric_transform="robust_asinh")
        fixed_json(folder / "baseline_source.json", base)
        fixed_json(folder / "system_config.json", settings)
    protocol = {"dataset_version": "qgis-static-aligned-20260915", "training_region": "Nepal",
                "source_partition_counts": {k: len(v) for k, v in partitions.items()},
                "source_partition_reference_sha256": sha256_file(old / "split_ids.json"),
                "variants": suite["variants"], "seed": original["trainparam"]["seed"],
                "transformer_epochs_each": original["trainparam"]["nepoch"],
                "inverse_epochs_each": system["inverse"]["training"]["epochs"],
                "waveform_shape": [6513, 3], "pooling": original["modelparam"]["pooling"],
                "waveform_architecture_changed": False, "parameter_output_head_changed": False,
                "transform": "asinh((x - source_median) / source_normal_consistent_IQR); std then 1 fallback",
                "static_scaler_fit": "31329 source Transformer optimization rows only",
                "inverse_scaler_fit": "25063 source inverse fit rows only",
                "physics_inputs": "original Slp_m degrees and PGA_Usgs; never normalized for Newmark",
                "geotechnical_scaler": "existing independent source optimization mean/std for phi_rad and c/t",
                "target_development_reference": suite["target_reference"], "target_threshold": .5,
                "target_final_holdout_used": False, "target_fit_calls": 0,
                "training_monitor_enabled": False, "gpu_telemetry_enabled": False}
    fixed_json(output / "protocol.json", protocol)
    return output, optimization


def evaluate_targets(folder, suite, smoke=False):
    """Evaluate exactly the old development rows, with checkpoint-owned transforms."""
    reference = ROOT / suite["target_reference"]
    output = folder / "cross_event"
    output.mkdir(parents=True, exist_ok=True)
    models = {name: frozen(load_checkpoint(folder / name / "best.pt", "cuda")) for name in ("baseline", "assisted")}
    inverter, prep, provenance = load_inverse(folder / "inverse_parameters.pt", "cuda")
    prep_before, inverse_before = deepcopy(prep.state_dict()), state_digest(inverter)
    if tuple(prep.numerical_columns) != STATIC_FEATURES or prep.categorical_columns:
        raise ValueError("Expected the fixed 12 numeric features, with no invented lithology.")
    expected_generator = torch.load(folder / "assisted/best.pt", map_location="cpu", weights_only=True)["metadata"]["geotechnical"]["generator_sha256"]
    records, checks = [], {}
    for event in ("noto", "Kaikōura"):
        bundle = EarthquakeBundle(ROOT.parents[1] / "Dataset", event)
        with np.load(reference / f"predictions/{event}_development.npz", allow_pickle=False) as a:
            rows, ids, labels = a["row_indices"], a["sample_ids"], a["labels"]
        if smoke:
            mapping = np.asarray(bundle.waveform_index[rows])
            positions = sorted(set(np.linspace(0, len(rows) - 1, 64, dtype=int).tolist()
                                   + [int(np.flatnonzero(mapping == g)[0]) for g in np.unique(mapping)]))
            rows, ids, labels = rows[positions], ids[positions], labels[positions]
        np.testing.assert_array_equal(bundle.sample_ids[rows], ids)
        np.testing.assert_array_equal(bundle.labels[rows], labels)
        manifest = pd.read_csv(reference / "splits" / f"{event}.csv")
        if not set(rows.tolist()).issubset(set(manifest.loc[manifest.partition == "development", "array_row_index"].tolist())):
            raise AssertionError("Requested target rows are not all in the locked development partition.")
        table = pd.DataFrame(np.asarray(bundle.covariates[rows]), columns=STATIC_FEATURES)
        table["sample_id"] = ids
        parameter_file = output / f"{event}_parameters.npz"
        export_parameters(inverter, prep, provenance, table, parameter_file,
                          checkpoint_sha256=sha256_file(folder / "inverse_parameters.pt"))
        with np.load(parameter_file, allow_pickle=False) as a:
            physical = a["parameters"]
            if json.loads(a["metadata_json"].item())["generator_sha256"] != expected_generator:
                raise AssertionError("The target parameter generator differs from the trained assisted model.")
        predictions, event_checks = {}, {}
        for name, model in models.items():
            logits, probabilities, check = predict_rows(model, bundle, rows, physical if name == "assisted" else None,
                                                         batch_size=256, cache_bank=True)
            predictions[name + "_logits"], predictions[name + "_probabilities"] = logits, probabilities
            records.append({"event": event, "model": name, **metric_record(labels, probabilities, .5)})
            event_checks[name] = check
        np.savez_compressed(output / f"{event}_development.npz", sample_ids=ids, row_indices=rows, labels=labels,
                            phi_rad=physical[:, 0], cohesion_per_thickness_kpa_per_m=physical[:, 1], **predictions)
        checks[event] = {"execution": event_checks, "reference_predictions_sha256": sha256_file(reference / f"predictions/{event}_development.npz"),
                         "parameter_phi_at_floor_fraction": float(np.mean(physical[:, 0] == .5)),
                         "parameter_cohesion_zero_fraction": float(np.mean(physical[:, 1] == 0))}
    assert prep_before == prep.state_dict() and inverse_before == state_digest(inverter)
    write_json(output / "metrics.json", records)
    write_json(output / "verification.json", {"events": checks, "integration_smoke_only": bool(smoke), "target_preprocessing_fits": 0,
        "target_threshold_searches": 0, "final_holdout_predicted_or_scored": False,
        "static_preprocessing": {k: v.modelparam["static_preprocessing"] for k, v in models.items()},
        "inverse_preprocessing": prep_before, "source_inverter_unchanged": True})
    del models, inverter
    gc.collect()
    torch.cuda.empty_cache()
    return records


def preflight(suite):
    output, optimization = prepare(suite)
    report = {"started_utc": utc_now(), "kind": "80-row source-only integration smoke, not formal performance", "variants": {}}
    for variant in suite["variants"]:
        name = variant["name"]
        folder = output / "preflight" / name
        settings = deepcopy(read(output / name / "system_config.json"))
        base = deepcopy(read(output / name / "baseline_source.json"))
        base["dataprepinargs"]["sample_rows"] = optimization[:80].tolist()
        base["trainparam"].update(nepoch=1, resume=False, record_gpu_memory=False)
        write_json(folder / "baseline_source.json", base)
        settings.update(baseline_params=str(folder / "baseline_source.json"), output_dir=str(folder))
        settings["inverse"]["training"].update(epochs=1, verbose=False)
        run_comparison(settings, ROOT, "cuda", prepare_only=False)
        loaded = load_checkpoint(folder / "assisted/best.pt", "cuda")
        report["variants"][name] = {"completed": True, "source_only": True,
                                   "input_shape": [16, 6513, 3], "physical_head_changed": False,
                                   "static_scaler_fit_rows": loaded.modelparam["static_preprocessing"]["fit_rows"],
                                   "inverse_and_both_transformers_trained_and_checkpoint_reloaded": True}
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
        evaluate_targets(folder, suite, smoke=True)
        report["variants"][name]["both_target_cached_and_direct_inference_checked"] = True
    report.update(status="passed", completed_utc=utc_now())
    write_json(output / "preflight.json", report)


def run(suite):
    output, _ = prepare(suite)
    if read(output / "preflight.json").get("status") != "passed":
        raise RuntimeError("Complete the real full-waveform integration smoke before formal training.")
    state = {"pid": os.getpid(), "state": "running", "started_utc": utc_now(), "monitor_enabled": False}
    write_json(output / "job_state.json", state)
    collected = []
    try:
        for variant in suite["variants"]:
            folder = output / variant["name"]
            settings = read(folder / "system_config.json")
            # Freeze the executable/config identity and small data inputs for manual resume.
            paths = [*sorted((ROOT / "src").glob("*.py")), *sorted((ROOT.parents[1] / "MLP-PINN/mlp_pinn").glob("*.py")),
                     Path(__file__), folder / "system_config.json", folder / "baseline_source.json",
                     Path(settings["pinn_features"]), Path(settings["sample_ids"]),
                     *[ROOT.parents[1] / "Dataset/Nepal" / name for name in
                       ("covars_extended.npy", "labels.npy", "sample_index.csv")]]
            identity = {str(p): sha256_file(p) for p in paths}
            fixed_json(folder / "input_identity.json", identity)
            prepared = folder / "prepared.json"
            if prepared.exists():
                for name, value in read(prepared).items():
                    if sha256_file(folder / name) != value:
                        raise ValueError("Prepared source parameter artifacts changed.")
            else:
                state.update(variant=variant["name"], stage="inverse_training")
                write_json(output / "job_state.json", state)
                run_comparison(settings, ROOT, "cuda", prepare_only=True)
                if read(folder / "split_ids.json") != read(ROOT / suite["reference_run"] / "split_ids.json"):
                    raise AssertionError("Formal source split differs from the locked reference.")
                names = ("inverse_parameters.pt", "physical_parameters.npz", "baseline_config.json", "assisted_config.json", "split_ids.json")
                write_json(prepared, {name: sha256_file(folder / name) for name in names})
            scores = {}
            for branch in ("baseline", "assisted"):
                state.update(variant=variant["name"], stage=branch + "_training")
                write_json(output / "job_state.json", state)
                model, history, metrics = train_experiment(read(folder / f"{branch}_config.json"), ROOT, "cuda")
                scores[branch] = {"best_epoch_zero_based": history.best_epoch, **metrics}
                del model, history
                gc.collect()
                torch.cuda.empty_cache()
            write_json(folder / "source_comparison.json", scores)
            state.update(stage="frozen_target_evaluation")
            write_json(output / "job_state.json", state)
            for record in evaluate_targets(folder, suite):
                collected.append({"variant": variant["name"], **record})
            write_json(output / "cross_event_metrics.json", collected)
        state.update(state="complete", stage="complete", completed_utc=utc_now())
        write_json(output / "job_state.json", state)
        lines = ["方案2：源训练尺度处理与BN/LayerNorm对照", "", "两组均重训PINN及原始/辅助Transformer；固定原目标开发区，p > 0.5。", "",
                 "|方案|事件|模型|样本数|AUC|AP|F1|Recall|FPR|Balanced accuracy|",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in collected:
            lines.append(f"|{r['variant']}|{r['event']}|{r['model']}|{r['n_samples']}|{r['auc']:.6f}|{r['ap']:.6f}|{r['f1']:.6f}|{r['recall']:.6f}|{r['fpr']:.6f}|{r['balanced_accuracy']:.6f}|")
        (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), failed_utc=utc_now())
        write_json(output / "job_state.json", state)
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    suite = read(args.config)
    torch.set_num_threads(2)
    if not args.prepare and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this unchanged full-waveform experiment.")
    (prepare if args.prepare else preflight if args.preflight else run)(suite)


if __name__ == "__main__":
    main()
