"""Validate source extraction and the paired system without modifying user data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT.parents[1] / "MLP-PINN"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HELPER))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch

from mlp_pinn import ParameterInverter, import_original_checkpoint, load_inverse
from mlp_pinn.data import NUMERICAL_COLUMNS
from mlp_pinn.inversion import _calibration_logits, file_sha256
from src.parameter_features import ParameterAugmentedTransformer
from smoke_test import create_fixture


def verify_source(source_root):
    import geopandas as gpd
    source_root = Path(source_root)
    sys.path.insert(0, str(source_root))
    import GallenModel as source
    checkpoint = source_root / "results/nepal_six_models_100ep_es30/mlp/best_model.pt"
    original, original_prep, payload = source.load_model(checkpoint, device="cpu")
    frame = gpd.read_file(source_root / "Data/NepalEqUSGSGallen.gpkg", rows=512)
    keep = (frame.Slp_m > 10) & np.isfinite(frame.loc[:, list(NUMERICAL_COLUMNS)].to_numpy(dtype=float)).all(1)
    frame = frame.loc[keep].copy()
    if frame.empty:
        raise ValueError("No complete original rows available for source-parity validation.")
    with tempfile.TemporaryDirectory(prefix="inverse_source_parity_") as tmp:
        extracted = import_original_checkpoint(checkpoint, Path(tmp) / "parameters_only.pt")
        inverter, preprocessor, provenance = load_inverse(extracted, "cpu")
        inputs = original_prep.transform(frame)
        reduced = preprocessor.transform(frame)
        torch.testing.assert_close(inputs["encoded_features"], reduced["encoded_features"], atol=0, rtol=0)
        with torch.inference_mode():
            old = original.forward_with_components(inputs)
            expected = torch.cat((old["internal_friction"], old["cohesion"]), dim=1)
            actual = inverter(reduced["encoded_features"])
            probabilities = torch.sigmoid(_calibration_logits(actual, inputs["slope"], inputs["pga"]))
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(probabilities, old["susceptibility"], atol=1e-7, rtol=1e-6)
        count = sum(p.numel() for p in inverter.parameters())
        assert count == sum(p.numel() for p in original.parameters())
        return {"checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
                "source_model_sha256": file_sha256(source_root / "GallenModel.py"),
                "source_license_sha256": file_sha256(source_root / "LICENSE"),
                "rows_read": 512, "rows_compared": len(frame), "preprocessor_exact_match": True,
                "max_parameter_abs_error": float((actual - expected).abs().max()),
                "max_calibration_probability_abs_error": float((probabilities - old["susceptibility"]).abs().max()),
                "parameter_count": count, "frozen": not any(p.requires_grad for p in inverter.parameters()),
                "external_old_repository_required_at_runtime": False,
                "imported_provenance_scope": provenance["scope"]}


def verify_paired_pipeline():
    with tempfile.TemporaryDirectory(prefix="paired_parameter_system_") as tmp:
        work = Path(tmp)
        labels = create_fixture(work)
        ids = np.array([f"toy-{index:03d}" for index in range(len(labels))])
        np.save(work / "Data/sample_ids.npy", ids)
        rng = np.random.default_rng(311)
        table = pd.DataFrame(rng.normal(size=(len(ids), 12)), columns=NUMERICAL_COLUMNS)
        table["Slp_m"] = rng.uniform(15, 40, len(ids))
        table["PGA_Usgs"] = rng.uniform(0.15, 0.65, len(ids))
        table["GLG"] = ["A", "B", "C", "D"] * (len(ids) // 4)
        table["Landslide"], table["sample_id"] = labels, ids
        table.sample(frac=1, random_state=33).to_csv(work / "Data/pinn_features.csv", index=False)
        config_path = work / "params/paramsParameterSystem.json"
        config = json.loads(config_path.read_text())
        config["inverse"].update(model={"depth": 1, "hidden_units": 8})
        config["inverse"]["training"].update(epochs=2, batch_size=7, verbose=False)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(HELPER), "PYTHONUTF8": "1",
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        def command(arguments):
            result = subprocess.run([sys.executable, *arguments], cwd=work, env=env,
                                    text=True, capture_output=True, timeout=180)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            return result.stdout

        command(["-m", "src.parameter_system", "--config", str(config_path), "--device", "cpu"])
        print("Paired inversion/baseline/assisted training passed.", flush=True)
        output = work / "checkpoints/parameter_system"
        summary = json.loads((output / "comparison.json").read_text())
        assert summary["inverse_frozen_and_unchanged"]
        splits = json.loads((output / "split_ids.json").read_text())
        used = set(splits["inverse_fit_ids"]) | set(splits["inverse_selection_ids"])
        assert used <= set(splits["transformer_optimization_ids"])
        assert not used & (set(splits["transformer_validation_ids"]) | set(splits["test_ids"]))
        with np.load(output / "paired_test_predictions.npz") as paired:
            np.testing.assert_array_equal(paired["sample_ids"], splits["test_ids"])
            assert paired["baseline_probabilities"].shape == paired["assisted_probabilities"].shape
        with np.load(output / "physical_parameters.npz") as archive:
            assert archive["parameters"].shape == (len(ids), 2)
            assert "probabilities" not in archive.files and "displacement" not in archive.files
        common = ["--params", str(output / "assisted_config.json"),
                  "--checkpoint", str(output / "assisted/best.pt"), "--device", "cpu"]
        for args in [
            ["predict", *common, "--split", "all", "--batch-size", "7", "--output", "assisted_predictions.npz"],
            ["evaluate", *common, "--output", "assisted_test_metrics.json"],
            ["explain", *common, "--method", "integrated_gradients", "--steps", "3", "--batch-size", "7",
             "--output", "assisted_explanations"],
        ]:
            command(["-m", "src", *args])
            print("Assisted CLI passed:", args[0], flush=True)
        with np.load(work / "assisted_predictions.npz") as archive:
            assert archive["probabilities"].shape == (len(ids), 1)
        assert np.load(work / "assisted_explanations/all_scores_3d.npy").shape == (len(ids), 48, 3)
        return {"synthetic_data_only": True, "samples": len(ids), "waveform_length": 48,
                "inverse_epochs": 2, "transformer_epochs": 1, "parameter_columns": 2,
                "both_transformers_trained": True, "inverse_frozen_and_unchanged": True,
                "test_ids_identical": True, "no_outer_labels_used_by_inverse": True,
                "assisted_cli": ["predict", "evaluate", "explain"],
                "baseline_parameters": summary["results"]["baseline"]["trainable_parameters"],
                "assisted_parameters": summary["results"]["assisted"]["trainable_parameters"]}


def verify_full_length():
    torch.set_num_threads(2)
    torch.manual_seed(420)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    checks = []
    for device in devices:
        params = json.loads((ROOT / "params/paramsWithPINN.json").read_text())["modelparam"]
        model = ParameterAugmentedTransformer(params).to(device).train()
        batch = 1 if device == "cpu" else 16
        wave, covar = torch.randn(batch, 6513, 3, device=device), torch.randn(batch, 5, device=device)
        values = torch.empty(batch, 2, device=device)
        values[:, 0], values[:, 1] = 0.7, 4.0
        values.requires_grad_(True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        output = model(wave, covar, values)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(output, torch.zeros_like(output))
        loss.backward()
        assert values.grad is None
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        record = {"device": device, "batch_size": batch, "waveform_shape": [batch, 6513, 3],
                  "physical_input_shape": [batch, 2], "physical_input_gradient": None,
                  "finite_transformer_gradients": True, "seconds": time.perf_counter() - started,
                  "trainable_parameters": sum(p.numel() for p in model.parameters())}
        if device == "cuda":
            record.update(gpu=torch.cuda.get_device_name(0),
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2)
        print("Assisted full-length check:", json.dumps(record), flush=True)
        checks.append(record)
        del model, wave, covar, values, optimizer, output, loss
        if device == "cuda":
            torch.cuda.empty_cache()
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--full-length", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "migration/parameter_system/system_validation.json")
    args = parser.parse_args()
    report = {"torch": str(torch.__version__), "paired_pipeline": verify_paired_pipeline()}
    if args.source_root:
        report["source_parity"] = verify_source(args.source_root)
        print("Original MLP extraction parity passed.", flush=True)
    if args.full_length:
        report["full_length_checks"] = verify_full_length()
    protected = json.loads((ROOT / "migration/parameter_system/protected_baseline_hashes.json").read_text())
    assert all(file_sha256(ROOT / name) == sha for name, sha in protected.items())
    report["protected_baseline_files_unchanged"] = len(protected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", args.output, flush=True)
