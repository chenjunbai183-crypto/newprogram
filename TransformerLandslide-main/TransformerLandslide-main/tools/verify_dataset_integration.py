"""Verify real bundle I/O with isolated, small baseline pilot runs (not performance experiments)."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.dataset_bundle import EarthquakeBundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "Dataset")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "migration/dataset_integration/real_data_pilot.json")
    args = parser.parse_args()
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT),
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    report = {"pilot_only": True, "full_performance_experiment": False, "device": args.device,
              "torch": str(torch.__version__), "regions": []}
    with tempfile.TemporaryDirectory(prefix="real_bundle_pilot_") as tmp:
        stage = Path(tmp)
        for region in ("Nepal", "noto", "Kaikōura"):
            started = time.perf_counter()
            bundle = EarthquakeBundle(args.dataset_root, region)
            config = json.loads((ROOT / "params/datasets" / f"{region}_baseline.json").read_text(encoding="utf-8"))
            rng = np.random.default_rng(420)
            selected = np.concatenate([rng.choice(np.flatnonzero(bundle.labels == label), 40, replace=False) for label in (0, 1)])
            rng.shuffle(selected)
            config["dataprepinargs"]["sample_rows"] = selected.tolist()
            destination = stage / region
            destination.mkdir()
            checkpoint = destination / "best.pt"
            config["trainparam"].update(nepoch=1, batchsize=8, ckpt=str(checkpoint), verbose=False)
            config_file = destination / "pilot_config.json"
            config_file.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            def command(arguments):
                completed = subprocess.run([sys.executable, "-X", "utf8", "-m", "src", *arguments],
                    cwd=ROOT, env=env, text=True, capture_output=True, timeout=240)
                if completed.returncode:
                    raise RuntimeError(completed.stdout + completed.stderr)
            common = ["--params", str(config_file), "--device", args.device]
            command(["train", *common])
            prediction_file = destination / "predictions.npz"
            command(["predict", *common, "--checkpoint", str(checkpoint), "--split", "test",
                     "--batch-size", "8", "--output", str(prediction_file)])
            command(["evaluate", *common, "--checkpoint", str(checkpoint), "--split", "test",
                     "--output", str(destination / "metrics.json")])
            with np.load(prediction_file) as values:
                assert np.isfinite(values["probabilities"]).all()
                assert values["probabilities"].shape == (8, 1)
            record = {"region": region, "total_samples": len(bundle), "pilot_samples": len(selected),
                      "epochs": 1, "waveform_shape_per_sample": [6513, 3], "static_input_features": 12,
                      "storage": bundle.storage, "cli": ["train", "predict", "evaluate"],
                      "all_probabilities_finite": True, "test_samples": 8}
            if region == "Nepal":
                config["dataprepinargs"]["sample_rows"] = selected[:8].tolist()
                config_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
                explained = destination / "explanations"
                command(["explain", *common, "--checkpoint", str(checkpoint), "--method", "integrated_gradients",
                         "--steps", "2", "--batch-size", "4", "--output", str(explained)])
                scores = np.load(explained / "all_scores_3d.npy")
                assert scores.shape == (8, 6513, 3) and np.isfinite(scores).all()
                record["streamed_explanation_shape"] = list(scores.shape)
                record["cli"].append("explain")
            record["seconds"] = time.perf_counter() - started
            report["regions"].append(record)
            print("Real-data pilot passed:", json.dumps(record, ensure_ascii=False), flush=True)
    protected = json.loads((ROOT / "migration/parameter_system/protected_baseline_hashes.json").read_text())
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected for name, expected in protected.items())
    report["protected_baseline_files_unchanged"] = len(protected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", args.output, flush=True)


if __name__ == "__main__":
    main()
