"""Durable Nepal-only paired experiment with VRAM telemetry and epoch resume."""
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))
import numpy as np
import torch

from src.dataset_bundle import open_config_bundle, sha256_file
from src.experiments import train_experiment
from src.parameter_system import comparison_split, run_comparison


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run(run_dir):
    config_path = run_dir / "system_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base_path = Path(config["baseline_params"])
    base = json.loads(base_path.read_text(encoding="utf-8"))
    if base["dataprepinargs"].get("bundle_region") != "Nepal":
        raise ValueError("This runner is restricted to Nepal.")
    if base["dataprepinargs"].get("sample_rows") is not None:
        raise ValueError("Formal Nepal comparison must use the full dataset.")
    if Path(config["output_dir"]).resolve() != run_dir:
        raise ValueError("System output directory must equal the run directory.")
    preflight = json.loads((run_dir / "gpu_preflight.json").read_text())
    selected = preflight["selected"]
    if int(base["trainparam"]["batchsize"]) != selected["batch_size"] or int(base["modelparam"]["attention_chunk_size"]) != selected["attention_chunk_size"]:
        raise ValueError("Training settings differ from the measured memory profile.")
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    state = {"pid": os.getpid(), "state": "running", "region": "Nepal",
             "started_utc": datetime.now(timezone.utc).isoformat(), "stage": "preparing",
             "gpu": torch.cuda.get_device_name(0), "batch_size": selected["batch_size"],
             "transformer_epochs_per_model": base["trainparam"]["nepoch"],
             "inverse_epochs": config["inverse"]["training"]["epochs"]}
    state_path = run_dir / "job_state.json"
    def status(**changes):
        state.update(changes, updated_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(state_path, state)
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info()
                atomic_json(run_dir / "gpu_live.json", {
                    "utc": datetime.now(timezone.utc).isoformat(), "free_mib": free / 2**20,
                    "total_mib": total / 2**20, "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                    "reserved_mib": torch.cuda.memory_reserved() / 2**20,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
            except Exception as exc:
                print(f"GPU telemetry warning: {exc}", flush=True)
            stop.wait(5)
    telemetry = threading.Thread(target=monitor, daemon=True)
    telemetry.start()
    try:
        status()
        # Allow substantial room above the measured allocator peak before starting.
        required_free_mib = max(3072.0, selected["peak_reserved_mib"] * 3)
        while torch.cuda.mem_get_info()[0] / 2**20 < required_free_mib:
            status(stage="waiting_for_gpu_memory", required_free_mib=required_free_mib)
            time.sleep(30)
        bundle = open_config_bundle(base, ROOT)
        inputs = {str(path): sha256_file(path) for path in
                  (config_path, base_path, Path(config["pinn_features"]), Path(config["sample_ids"]))}
        inputs["bundle"] = bundle.signature()
        prepared = run_dir / "prepared_manifest.json"
        if prepared.exists():
            old = json.loads(prepared.read_text(encoding="utf-8"))
            if old["inputs"] != inputs or any(sha256_file(run_dir / name) != digest for name, digest in old["outputs"].items()):
                raise ValueError("Prepared inverse/config artifacts changed; use a new run directory.")
            print("Reusing verified frozen inverse and parameter exports.", flush=True)
        else:
            if any((run_dir / branch / "last.pt").exists() for branch in ("baseline", "assisted")):
                raise ValueError("Training checkpoint exists without its prepared-artifact manifest.")
            status(stage="inverse_fitting")
            run_comparison(config, ROOT, "cuda", prepare_only=True)
            output_names = ("inverse_parameters.pt", "physical_parameters.npz", "baseline_config.json",
                            "assisted_config.json", "split_ids.json")
            atomic_json(prepared, {"inputs": inputs,
                                  "outputs": {name: sha256_file(run_dir / name) for name in output_names}})
        with np.load(run_dir / "physical_parameters.npz", allow_pickle=False) as archive:
            values = archive["parameters"]
            atomic_json(run_dir / "parameter_statistics.json", {
                "feature_names": archive["feature_names"].tolist(), "feature_units": archive["feature_units"].tolist(),
                "samples": len(values), "minimum": values.min(0).tolist(), "maximum": values.max(0).tolist(),
                "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                "nonconstant_columns": (values.std(0) > 1e-6).tolist(),
                "note": "Descriptive export check only; not parameter recovery ground truth."})
        inverse_digest = sha256_file(run_dir / "inverse_parameters.pt")
        results = {}
        for branch in ("baseline", "assisted"):
            status(stage=branch + "_training")
            settings = json.loads((run_dir / f"{branch}_config.json").read_text(encoding="utf-8"))
            print(f"START {branch}: {settings['trainparam']['nepoch']} epochs on all Nepal rows", flush=True)
            model, history, metrics = train_experiment(settings, ROOT, "cuda")
            results[branch] = {"checkpoint": history.best_checkpoint, "best_epoch_zero_based": history.best_epoch,
                               "trainable_parameters": sum(p.numel() for p in model.parameters()), **metrics}
            atomic_json(run_dir / "partial_results.json", results)
            del model, history
            gc.collect()
            torch.cuda.empty_cache()
        with np.load(run_dir / "baseline/test_predictions.npz") as left, np.load(run_dir / "assisted/test_predictions.npz") as right:
            assert np.array_equal(left["row_indices"], right["row_indices"])
            assert np.array_equal(left["labels"], right["labels"])
            rows = left["row_indices"]
            np.savez(run_dir / "paired_test_predictions.npz", sample_ids=bundle.sample_ids[rows], row_indices=rows,
                     labels=left["labels"], baseline_probabilities=left["probabilities"], assisted_probabilities=right["probabilities"])
        assert inverse_digest == sha256_file(run_dir / "inverse_parameters.pt")
        metrics = ("auc", "f1", "binary_accuracy", "precision", "recall", "binary_io_u")
        deltas = {key: results["assisted"][key] - results["baseline"][key] for key in metrics}
        comparison = {"region": "Nepal", "full_dataset_samples": len(bundle), "test_samples": len(rows),
                      "seed": base["trainparam"]["seed"], "threshold": 0.5,
                      "probability_rule": "p > 0.5", "same_test_ids": True, "inverse_checkpoint_unchanged": True,
                      "inverse_input": "12 numerical features; no lithology; recalibrated on optimization IDs only",
                      "results": results, "assisted_minus_baseline": deltas,
                      "scope": "One seed and one shared holdout split, not cross-validation or significance testing."}
        atomic_json(run_dir / "comparison.json", comparison)
        lines = ["# Nepal 参数辅助对照实验", "", "仅 Nepal；相同训练/验证/测试划分，阈值 p > 0.5。", "",
                 "| 指标 | 基线（12 参数） | 辅助版（12+2 参数） | 辅助版减基线 |", "| --- | ---: | ---: | ---: |"]
        for key in metrics:
            lines.append(f"| {key} | {results['baseline'][key]:.6f} | {results['assisted'][key]:.6f} | {deltas[key]:+.6f} |")
        lines.extend(["", "单次划分结果；不代表交叉验证均值或统计显著性。PINN 使用 12 项数值输入重新反演，未使用缺失的岩性列。"])
        (run_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        status(state="complete", stage="complete", comparison_file=str(run_dir / "comparison.json"))
        print(json.dumps(comparison, indent=2, ensure_ascii=False), flush=True)
    except BaseException as exc:
        status(state="failed", stage=state.get("stage"), error_type=type(exc).__name__, error=str(exc),
               resume_note="Run this same command again after resolving the error; completed inverse artifacts and epoch checkpoints are verified and reused.")
        traceback.print_exc()
        raise
    finally:
        stop.set()
        telemetry.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "worker.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Keep this long computation awake without changing the user's power plan
        # or forcing the screen to remain on. Windows clears the request on exit.
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run(run_dir)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
