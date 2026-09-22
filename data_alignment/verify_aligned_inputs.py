"""Verify all current static inputs and run isolated 80-sample integration pilots.

These one-epoch runs test the data interface; they are not performance results.
Only individual waveform batches are materialized from the compact bank.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
TRANSFORMER = PROJECT / "TransformerLandslide-main/TransformerLandslide-main"
sys.path[:0] = [str(TRANSFORMER), str(PROJECT / "MLP-PINN")]

import numpy as np
import torch
from torch.utils.data import DataLoader
import mlp_pinn
from mlp_pinn import align_table, read_table
from mlp_pinn.data import TabularPreprocessor
from src.dataset_bundle import EarthquakeBundle, open_config_bundle
from src.parameter_system import run_comparison

from sync_qgis_static import FEATURES, REGIONS, RETAINED, digest, read_json, read_rows, require, write_json


def verify(run, pilot=True, device="auto"):
    root = PROJECT / "Dataset"
    alignment = read_json(run / "alignment_report.json")
    source = Path(alignment["source_run"])
    binding = read_json(TRANSFORMER / "data_interfaces/dataset_binding.json")
    report = {"release": alignment["release"], "dataset_root": str(root), "regions": {},
              "python": sys.executable, "torch": str(torch.__version__), "mlp_pinn_import": mlp_pinn.__file__,
              "transformer_import": str(Path(sys.modules[EarthquakeBundle.__module__].__file__).resolve()),
              "full_experiment_run": False, "device": device, "waveforms_expanded_to_disk": False}
    require(Path(mlp_pinn.__file__).resolve().is_relative_to(PROJECT / "MLP-PINN"), "Wrong MLP-PINN package imported")
    before_metadata = read_json(run / "backup/Dataset/metadata.json")
    current_metadata = read_json(root / "metadata.json")
    require(before_metadata["datasets"]["Nepal"] == current_metadata["datasets"]["Nepal"], "Nepal regional metadata changed")
    torch.set_num_threads(2)
    for region in ("Nepal", "noto", "Kaikōura"):
        started = time.perf_counter()
        bundle = EarthquakeBundle(root, region)
        table = read_table(TRANSFORMER / "data_interfaces" / region / "pinn_features.csv")
        aligned_table = align_table(table, bundle.sample_ids)
        numerical = aligned_table[FEATURES].to_numpy(dtype=np.float32)
        require(np.array_equal(numerical.view(np.uint32), bundle.covariates.view(np.uint32)), f"{region}: feature CSV/NPY mismatch")
        require(np.array_equal(aligned_table["Landslide"].to_numpy(dtype=np.int8), bundle.labels), f"{region}: label table mismatch")
        require(np.array_equal(np.load(TRANSFORMER / "data_interfaces" / region / "sample_ids.npy", allow_pickle=False), bundle.sample_ids), f"{region}: sample_ids")
        record = {"rows": len(bundle), "columns": FEATURES, "all_feature_values_finite": bool(np.isfinite(numerical).all()),
                  "interface_features_bitwise_equal": True, "labels_and_ids_match": True,
                  "waveform_storage": bundle.storage, "stored_waveform_shape": list(bundle.waveforms.shape)}
        if region in REGIONS:
            _, candidate_rows = read_rows(source / REGIONS[region] / "sample_candidates.csv")
            lookup = {row["unit_id"]: int(row["array_row_index"]) for row in candidate_rows}
            mapping = np.array([lookup[row["unit_id"]] for row in bundle.index])
            candidate = np.load(source / REGIONS[region] / "covars_nepal_candidate.npy", allow_pickle=False)[mapping]
            require(np.array_equal(candidate.view(np.uint32), bundle.covariates.view(np.uint32)), f"{region}: candidate by ID")
            previous = np.load(run / "backup/Dataset" / region / "covars_extended.npy", allow_pickle=False)
            require(np.array_equal(previous[:, RETAINED].view(np.uint32), candidate[:, RETAINED].view(np.uint32)), f"{region}: retained features")
            for name in ("waveform_bank.npy", "waveform_index.npy", "labels.npy", "sample_index.csv"):
                require(digest(root / region / name) == alignment["before_sha256"][f"{region}/{name}"], f"{region}: protected {name}")
            record["all_rows_match_qgis_candidates_by_unit_id"] = True
            record["retained_columns_bitwise_equal"] = True
            rows = [int(np.flatnonzero(bundle.waveform_index == k)[0]) for k in range(len(bundle.waveforms))]
            rows = np.array(list(reversed(rows)) + [len(bundle) - 1, len(bundle) // 2])
        else:
            rows = np.array([len(bundle) - 1, 0, 123, 4567, 20000, 20, 9000, 34123])
        # Deliberately nonmonotonic rows exercise index-based wave lookup.
        waves, static, labels = next(iter(DataLoader(bundle.dataset(rows), batch_size=len(rows), shuffle=False)))
        require(tuple(waves.shape) == (len(rows), 6513, 3), f"{region}: batch waveform axes")
        require(np.array_equal(static.numpy(), numerical[rows]), f"{region}: static batch mapping")
        require(np.array_equal(labels.numpy().ravel(), bundle.labels[rows]), f"{region}: batch label mapping")
        for i, row in enumerate(rows):
            k = row if bundle.storage == "dense" else bundle.waveform_index[row]
            require(np.array_equal(waves[i].numpy(), bundle.waveforms[k].T.astype(np.float32)), f"{region}: batch wave mapping")
        record["nonmonotonic_batch_verified"] = len(rows)
        profile = TRANSFORMER / "params/datasets_aligned_20260915" / f"{region}_baseline.json"
        baseline = read_json(profile)
        opened = open_config_bundle(baseline, TRANSFORMER)
        require(opened.region == region and opened.folder == root / region, f"{region}: config path")
        system = read_json(profile.with_name(f"{region}_system.json"))
        require(system["inverse"]["preprocessing"]["include_lithology"] is False, f"{region}: numeric-only config")
        preprocessor = TabularPreprocessor(include_lithology=False).fit(aligned_table.iloc[rows])
        prepared = preprocessor.transform(aligned_table.iloc[rows])
        require(prepared["encoded_features"].shape == (len(rows), 12), f"{region}: MLP input width")
        require(torch.isfinite(prepared["encoded_features"]).all().item(), f"{region}: MLP finite")
        require(np.array_equal(prepared["slope"].numpy().ravel(), numerical[rows, 4]), f"{region}: physics slope")
        require(np.array_equal(prepared["pga"].numpy().ravel(), numerical[rows, 7]), f"{region}: physics PGA")
        entry = next(x for x in binding["regions"] if x["region"] == region)
        require(bundle.signature() == entry["source_signature"], f"{region}: stale dataset binding")
        record["dataset_binding_signature_current"] = True
        if pilot:
            rng = np.random.default_rng(420)
            selected = np.concatenate([rng.choice(np.flatnonzero(bundle.labels == value), 40, replace=False) for value in (0, 1)])
            rng.shuffle(selected)
            destination = run / "smoke" / region
            base = deepcopy(baseline)
            base["dataprepinargs"]["sample_rows"] = selected.tolist()
            base["trainparam"].update(nepoch=1, batchsize=8, verbose=False, ckpt=str(destination / "baseline/best.pt"))
            write_json(destination / "pilot_baseline.json", base)
            config = deepcopy(system)
            config["baseline_params"] = str(destination / "pilot_baseline.json")
            config["output_dir"] = str(destination)
            config["transformer_epochs"] = 1
            config["inverse"]["training"].update(epochs=1, batch_size=8, verbose=False)
            write_json(destination / "pilot_system.json", config)
            result = run_comparison(config, root=TRANSFORMER, device=device)
            predictions = np.load(destination / "paired_test_predictions.npz", allow_pickle=False)
            require(predictions["baseline_probabilities"].shape == (8, 1), f"{region}: prediction shape")
            require(np.isfinite(predictions["baseline_probabilities"]).all() and np.isfinite(predictions["assisted_probabilities"]).all(), f"{region}: nonfinite prediction")
            np.testing.assert_array_equal(predictions["labels"].ravel(), bundle.labels[predictions["row_indices"]])
            np.testing.assert_array_equal(predictions["sample_ids"], bundle.sample_ids[predictions["row_indices"]])
            record["pilot"] = {"samples": 80, "inverse_epochs": 1, "baseline_epochs": 1, "assisted_epochs": 1,
                               "test_samples": 8, "both_predictions_finite": True, "paired_test_ids_match": True,
                               "inverse_frozen_and_unchanged": result["inverse_frozen_and_unchanged"],
                               "use_as_performance_result": False, "output": str(destination)}
        record["seconds"] = round(time.perf_counter() - started, 3)
        record["passed"] = True
        report["regions"][region] = record
        write_json(run / "integration_verification.json", report)
        print(f"INTEGRATION PASSED: {region}, {len(bundle):,} rows, pilot={pilot}", flush=True)
    report["verified_utc"] = datetime.now(timezone.utc).isoformat()
    report["all_passed"] = True
    write_json(run / "integration_verification.json", report)
    print(f"ALL PASSED: {run / 'integration_verification.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(read_json(PROJECT / "data_alignment/latest.json")["run_directory"]))
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    verify(args.run.resolve(), pilot=not args.data_only, device=args.device)
