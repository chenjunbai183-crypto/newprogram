"""Artificial Prc_m sensitivity probe, not a repaired-transfer performance experiment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))
from mlp_pinn.inversion import export_parameters, load_inverse
from src.checkpoint import load_checkpoint
from src.cross_event import frozen, metric_record, predict_rows, state_digest, write_csv, write_json
from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file


def replace_one_feature(values, rows, column, replacement):
    """Return a copy and prove that only the selected development feature changed."""
    original = np.asarray(values)
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or not len(rows) or len(np.unique(rows)) != len(rows) or (rows < 0).any() or (rows >= len(original)).any():
        raise ValueError("Nonempty unique in-range development rows are required.")
    if not np.isfinite(replacement):
        raise ValueError("Replacement must be finite.")
    replaced = original.copy()
    replaced[rows, column] = replacement
    other_columns = np.arange(original.shape[1]) != column
    np.testing.assert_array_equal(replaced[:, other_columns], original[:, other_columns])
    other_rows = np.ones(len(original), dtype=bool); other_rows[rows] = False
    np.testing.assert_array_equal(replaced[other_rows], original[other_rows])
    return replaced


def boundary_summary(parameters):
    return {"phi_at_lower_bound_fraction": float(np.mean(parameters[:, 0] == .5)),
            "phi_at_upper_float32_bound_fraction": float(np.mean(parameters[:, 0] == 1.)),
            "q_zero_fraction": float(np.mean(parameters[:, 1] == 0.)),
            "phi_median_rad": float(np.median(parameters[:, 0])),
            "phi_unique_values": int(len(np.unique(parameters[:, 0]))),
            "q_median_kpa_per_m": float(np.median(parameters[:, 1])),
            "q_unique_values": int(len(np.unique(parameters[:, 1])))}


def run(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    # Read the completed semantic audit before declaring the artificial intervention.
    audit = json.loads((args.output / "input_audit_status.json").read_text(encoding="utf-8"))
    if audit["status"] != "complete" or not audit["label_waveform_events_match"]:
        raise ValueError("Complete the input semantics audit first.")
    models, payloads = {}, {}
    for name in ("baseline", "assisted"):
        models[name], payloads[name] = load_checkpoint(args.source_run / name / "best.pt", args.device, return_payload=True)
        frozen(models[name])
    inverter, preprocessor, provenance = load_inverse(args.source_run / "inverse_parameters.pt", args.device)
    model_digests = {name: state_digest(model) for name, model in models.items()}
    inverse_digest = state_digest(inverter)
    preprocessor_before = deepcopy(preprocessor.state_dict())
    protected = [*(args.source_output.rglob("*")), args.source_run / "baseline/best.pt", args.source_run / "assisted/best.pt",
                 args.source_run / "inverse_parameters.pt", args.source_run / "split_ids.json", args.dataset_root / "metadata.json"]
    protected += [p for region in ("Nepal", "noto", "Kaikōura") for p in (args.dataset_root / region).iterdir()
                  if p.is_file() and p.name != "v_TP_flt.npy"]
    before = {str(p.resolve()): sha256_file(p) for p in protected if p.is_file()}
    source = EarthquakeBundle(args.dataset_root, "Nepal")
    original_audit = json.loads((args.source_output / "source_audit.json").read_text(encoding="utf-8"))
    n_optimization = original_audit["source_optimization_samples"]
    optimization = np.asarray(payloads["baseline"]["metadata"]["train_indices"][:n_optimization], dtype=np.int64)
    np.testing.assert_array_equal(optimization, payloads["assisted"]["metadata"]["train_indices"][:n_optimization])
    column = STATIC_FEATURES.index("Prc_m")
    median = float(np.median(source.covariates[optimization, column]))
    protocol = {"intervention": "replace_only_Prc_m_by_Nepal_optimization_median",
                "source_optimization_samples": len(optimization), "replacement_value_in_original_storage_units": median,
                "replacement_selected_using_target_labels": False,
                "paths_changed": {"baseline": "raw static Prc_m", "assisted": "raw static Prc_m and the same Prc_m fed through frozen source PINN preprocessing/inverter"},
                "threshold": .5, "decision": "p > threshold", "partition": "development", "waveforms_changed": False,
                "source_preprocessor_reused": True, "interpretation": "Artificial sensitivity diagnostic only; not physical correction, deployable inputs, causal proof, or corrected-transfer performance",
                "training_steps": 0, "target_preprocessing_fit_calls": 0, "threshold_searches": 0,
                "source_optimization_indices_sha256": __import__("hashlib").sha256(optimization.tobytes()).hexdigest()}
    write_json(args.output / "precipitation_sensitivity_protocol.json", protocol)
    summaries, boundaries, execution = [], [], {}
    for event in ("noto", "Kaikōura"):
        print(f"{event}: replacing development Prc_m with {median:.9f}; frozen PINN then two classifiers", flush=True)
        reference = pd.read_csv(args.source_output / "predictions" / f"{event}_development.csv")
        split = pd.read_csv(args.source_output / "splits" / f"{event}.csv")
        development = split.loc[split.partition == "development"]
        np.testing.assert_array_equal(reference.sample_id, development.sample_id)
        if not reference.partition.eq("development").all():
            raise AssertionError("Final and buffer rows must remain sealed.")
        bundle = EarthquakeBundle(args.dataset_root, event)
        rows = reference.array_row_index.to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(bundle.sample_ids[rows], reference.sample_id)
        bundle.covariates = replace_one_feature(bundle.covariates, rows, column, median)
        parameter_table = pd.DataFrame(bundle.covariates[rows], columns=STATIC_FEATURES)
        parameter_table.insert(0, "sample_id", bundle.sample_ids[rows])
        # No target labels are passed into preprocessing or the inverse network.
        parameter_path = args.output / "sensitivity_parameters" / f"{event}_Prc_source_median.npz"
        export_parameters(inverter, preprocessor, provenance, parameter_table, parameter_path,
                          checkpoint_sha256=before[str((args.source_run / "inverse_parameters.pt").resolve())])
        with np.load(parameter_path, allow_pickle=False) as archive:
            parameters = archive["parameters"].copy()
            np.testing.assert_array_equal(archive["sample_ids"], bundle.sample_ids[rows])
        original_parameters = reference[["phi_rad", "cohesion_per_thickness_kpa_per_m"]].to_numpy(dtype=np.float32)
        for condition, parameter_values in (("original_saved", original_parameters), ("Prc_source_median_artificial", parameters)):
            boundaries.append({"event": event, "condition": condition, "samples": len(rows), **boundary_summary(parameter_values)})
        result = reference[["event", "sample_id", "array_row_index", "partition", "spatial_block_id", "waveform_record_id", "label", "strict_label", "constructed_negative"]].copy()
        for i, name in enumerate(("phi_rad", "cohesion_per_thickness_kpa_per_m")):
            result["original_" + name] = original_parameters[:, i]
            result["sensitivity_" + name] = parameters[:, i]
        for name in ("baseline", "assisted"):
            print(f"{event}/{name}: frozen prediction", flush=True)
            logits, probabilities, check = predict_rows(models[name], bundle, rows, parameters if name == "assisted" else None,
                                                         batch_size=args.batch_size, cache_bank=True,
                                                         progress=lambda done, total: print(f"  {done}/{total}", flush=True))
            execution[f"{event}/{name}"] = check
            original = reference[name + "_probabilities"].to_numpy(dtype=np.float32)
            result[name + "_original_probability"] = original
            result[name + "_sensitivity_probability"] = probabilities
            result[name + "_sensitivity_logit"] = logits
            for condition, p in (("original_saved", original), ("Prc_source_median_artificial", probabilities)):
                summaries.append({"event": event, "model": name, "condition": condition, **metric_record(reference.label.to_numpy(), p),
                                  "probability_mean": float(p.mean()), "probability_median": float(np.median(p)),
                                  "probability_p95": float(np.quantile(p, .95)), "probability_mean_absolute_delta_from_original": float(np.mean(np.abs(p - original))),
                                  "predicted_positive_fraction": float(np.mean(p > .5))})
        path = args.output / "sensitivity_predictions" / f"{event}_development.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
        np.savez_compressed(path.with_suffix(".npz"), **{key: result[key].to_numpy(dtype=str) if result[key].dtype == object else result[key].to_numpy() for key in result.columns})
    after = {p: sha256_file(p) for p in before}
    if before != after:
        raise AssertionError("Protected input/original-run files changed.")
    if preprocessor_before != preprocessor.state_dict() or inverse_digest != state_digest(inverter):
        raise AssertionError("Frozen PINN or saved preprocessing changed.")
    if model_digests != {name: state_digest(model) for name, model in models.items()}:
        raise AssertionError("Classifier parameters changed.")
    write_csv(args.output / "precipitation_sensitivity_metrics.csv", summaries)
    write_csv(args.output / "precipitation_sensitivity_boundaries.csv", boundaries)
    write_json(args.output / "sensitivity_execution_checks.json", execution)
    write_json(args.output / "sensitivity_protected_files_sha256.json", before)
    write_json(args.output / "sensitivity_status.json", {"status": "complete", "elapsed_seconds": time.monotonic() - started,
                                                       "frozen_classifier_runs": 4, "all_states_and_protected_files_unchanged": True,
                                                       "only_selected_development_Prc_changed": True, "final_holdout_predicted_or_scored": False,
                                                       "comparison_to_saved_original_outputs": True, "new_training_steps": 0})
    print(json.dumps({"status": "complete", "replacement": median, "boundaries": boundaries}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "Dataset")
    parser.add_argument("--source-run", type=Path, default=ROOT / "checkpoints/nepal_comparison_20260914")
    parser.add_argument("--source-output", type=Path, default=ROOT / "results/cross_event_frozen_20260915")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cross_event_diagnostics_20260915")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
