"""Exercise all workflows on isolated synthetic data; never alter user data.

python tools/smoke_test.py --notebooks --full-length
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.common import seed_everything
from src.transformermodel import TransformerLandslide


def create_fixture(root):
    shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "params", root / "params")
    for path in ROOT.glob("*.ipynb"):
        shutil.copy2(path, root / path.name)
    data = root / "Data"
    data.mkdir()
    rng = np.random.default_rng(420)
    n, length = 40, 48
    labels = (np.arange(n) % 2).astype(np.float32)
    covariates = rng.normal(size=(n, 5)).astype(np.float32)
    covariates[:, 0] = (labels * 2 - 1) * 0.5
    arrays = {
        "v_TP_flt.npy": rng.normal(size=(n, 3, length)).astype(np.float32),
        "covars.npy": covariates, "Ls.npy": labels[:, None],
        "ariasintensity.npy": rng.uniform(0.1, 2, size=(n, 1)).astype(np.float32),
    }
    for name in ("PGV2020", "PGV2015", "PGA2020", "PGA2015"):
        arrays[name + ".npy"] = rng.uniform(0.1, 2, size=(n, 1)).astype(np.float32)
    for name, array in arrays.items():
        np.save(data / name, array)
    for path in (root / "params").glob("*.json"):
        config = json.loads(path.read_text())
        if "modelparam" not in config or "trainparam" not in config:
            continue
        config["modelparam"].update(timewindow=length, constwidth=8, constdepth=1,
                                    outfeatures=8, mlpunits=[8], attention_chunk_size=16)
        config["trainparam"].update(nepoch=1, batchsize=7, device="cpu", verbose=False)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return labels


def full_length_checks():
    results = []
    torch.set_num_threads(2)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        seed_everything(420)
        config = json.loads((ROOT / "params/paramsFilter.json").read_text())
        params = config["modelparam"]
        batch = 1 if device == "cpu" else config["trainparam"]["batchsize"]
        model = TransformerLandslide(params).to(device).train()
        wave = torch.randn(batch, 6513, 3, device=device)
        covar = torch.randn(batch, 5, device=device)
        labels = (torch.arange(batch, device=device) % 2).float().unsqueeze(1)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
        logits = model(wave, covar)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        record = {"device": device, "batch_size": batch, "shape": [batch, 6513, 3],
                  "loss": float(loss.detach()), "finite_gradients": True,
                  "seconds": time.perf_counter() - started,
                  "trainable_parameters": sum(p.numel() for p in model.parameters())}
        if device == "cuda":
            record["gpu"] = torch.cuda.get_device_name(0)
            record["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        print("Full-length check:", json.dumps(record), flush=True)
        results.append(record)
        del model, optimizer, wave, covar, logits, loss
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def run(output, notebooks=False, full_length=False):
    report = {"synthetic_data_only": True, "python": sys.version.split()[0],
              "torch": str(torch.__version__), "cli_commands": [], "notebooks": []}
    with tempfile.TemporaryDirectory(prefix="landslide_pytorch_smoke_") as tmp:
        work = Path(tmp)
        labels = create_fixture(work)
        env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg",
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        common = ["--params", "params/paramsCombined.json", "--device", "cpu"]
        ckpt = ["--checkpoint", "checkpoints/cli/best.pt"]
        commands = [
            ["train", *common, *ckpt, "--epochs", "2"],
            ["predict", *common, *ckpt, "--output", "predictions.npz", "--batch-size", "7"],
            ["evaluate", *common, *ckpt, "--output", "metrics.json"],
            ["explain", *common, *ckpt, "--output", "cli_explanations", "--method", "integrated_gradients",
             "--steps", "4", "--batch-size", "7"],
        ]
        for args in commands:
            result = subprocess.run([sys.executable, "-m", "src", *args], cwd=work,
                                    env=env, text=True, capture_output=True, timeout=180)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            print("CLI passed:", args[0], flush=True)
            report["cli_commands"].append({"command": args[0], "returncode": result.returncode})
        with np.load(work / "predictions.npz") as predictions:
            assert predictions["probabilities"].shape == (40, 1)
            np.testing.assert_array_equal(predictions["labels"], labels)
        assert np.load(work / "cli_explanations/all_scores_3d.npy").shape == (40, 48, 3)
        if notebooks:
            import geopandas as gpd
            import nbformat
            from nbclient import NotebookClient
            from shapely.geometry import Point

            stations = gpd.GeoDataFrame({
                "Landslide": labels.astype(int), "LsArea": np.where(labels > 0, np.arange(40) * 25.0, 0),
                "stcode": np.arange(40),
            }, geometry=[Point(85 + index * 0.001, 28) for index in range(40)], crs="EPSG:4326")
            stations.to_file(work / "Data/stations.shp")
            order = ["TransformerModels.ipynb", "StatiModels.ipynb", "EvalBenchmark.ipynb",
                     "ExplainModels.ipynb", "PlotExplanations.ipynb", "SizeEvaluation.ipynb"]
            for name in order:
                notebook = nbformat.read(work / name, as_version=4)
                # CPU execution is explicit and confined to the temporary test copy.
                for cell in notebook.cells:
                    if cell.cell_type == "code":
                        cell.source = cell.source.replace('DEVICE = "auto"', 'DEVICE = "cpu"')
                started = time.perf_counter()
                client = NotebookClient(notebook, timeout=180, kernel_name="python3",
                                        resources={"metadata": {"path": str(work)}})
                client.execute(env=env)
                errors = [item for cell in notebook.cells if cell.cell_type == "code"
                          for item in cell.get("outputs", []) if item.output_type == "error"]
                assert not errors, (name, errors)
                report["notebooks"].append({"name": name, "cells": len(notebook.cells),
                                            "seconds": time.perf_counter() - started, "errors": 0})
                print("Notebook passed:", name, flush=True)
            import pandas as pd
            metrics = pd.read_csv(work / "Plots/benchmark_metrics.csv")
            assert len(metrics) == 11
            assert np.load(work / "Data/ExplainedGradients/all_scores_3d.npy").shape == (40, 48, 3)
            locations = gpd.read_file(work / "Data/allProbs.gpkg")
            assert len(locations) == 40
            assert all(key in locations.columns for key in ("probTsTr", "probTs", "probPgTr", "probTr", "probPg"))
            report["experiment_count"] = 11
            report["geospatial_rows"] = len(locations)
            report["attribution_shape"] = [40, 48, 3]
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work / "Plots/correct_both.png", output.parent / "synthetic_attribution_preview.png")
    if full_length:
        report["full_length_checks"] = full_length_checks()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Smoke report:", output, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", action="store_true")
    parser.add_argument("--full-length", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "migration/smoke_results.json")
    args = parser.parse_args()
    run(args.output, args.notebooks, args.full_length)
