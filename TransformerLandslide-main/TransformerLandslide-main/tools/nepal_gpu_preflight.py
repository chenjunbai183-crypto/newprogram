"""Measure full-shape Nepal training memory before launching the paired experiment."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.bundle_experiments import _split
from src.common import seed_everything
from src.dataset_bundle import open_config_bundle
from src.parameter_features import ParameterAugmentedTransformer
from src.traintransformer import binary_loss, make_optimizer
from src.transformermodel import TransformerLandslide


def probe(config, batch_size, chunk, assisted, steps=24):
    seed_everything(420)
    bundle = open_config_bundle(config, ROOT)
    _, _, rows, _ = _split(bundle, config)
    wave = torch.from_numpy(np.stack([bundle.waveform(int(row)) for row in rows[:batch_size]])).cuda()
    static = torch.tensor(np.asarray(bundle.covariates[rows[:batch_size]]), device="cuda")
    target = torch.tensor(bundle.labels[rows[:batch_size]], device="cuda")[:, None]
    params = deepcopy(config["modelparam"])
    params.update(attention_chunk_size=chunk, checkpoint_attention=True, infeatures=14 if assisted else 12)
    model = (ParameterAugmentedTransformer if assisted else TransformerLandslide)(params).cuda().train()
    physical = torch.tensor([[.7, 3.]] * batch_size, device="cuda")
    optimizer, scheduler = make_optimizer(model)
    inputs = (wave, static, physical) if assisted else (wave, static)
    # Warm Adam state and allocator before measuring a steady sequence.
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        logits = model(*inputs)
        loss = binary_loss(logits, target, model.modelparam)
        loss.backward()
        optimizer.step()
        scheduler.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = []
    started = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(*inputs)
        loss = binary_loss(logits, target, model.modelparam)
        if not torch.isfinite(loss):
            raise FloatingPointError("Preflight produced nonfinite loss.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        allocated.append(torch.cuda.memory_allocated())
    seconds = (time.perf_counter() - started) / steps
    with torch.inference_mode():
        model.eval()
        assert torch.isfinite(model(*inputs)).all()
        assert torch.isfinite(model(*(value[:1] for value in inputs))).all()
    record = {"model": "assisted" if assisted else "baseline", "batch_size": batch_size,
              "attention_chunk_size": chunk, "waveform_shape": [batch_size, 6513, 3],
              "warmup_steps": 4, "measured_training_steps": steps,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "steady_allocated_start_mib": allocated[0] / 2**20,
              "steady_allocated_end_mib": allocated[-1] / 2**20,
              "steady_growth_mib": (allocated[-1] - allocated[0]) / 2**20,
              "seconds_per_training_step": seconds, "finite_loss": True,
              "full_and_tail_inference_passed": True,
              "physical_features": "Synthetic constants for shape/memory profiling only; not experiment inputs."}
    del model, optimizer, scheduler, inputs, wave, static, physical, target, logits, loss, bundle
    gc.collect()
    torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--params", type=Path, default=ROOT / "params/datasets/Nepal_baseline.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; do not start the requested GPU experiment.")
    torch.set_num_threads(2)
    config = json.loads(args.params.read_text(encoding="utf-8"))
    free, total = torch.cuda.mem_get_info()
    report = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "total_mib": total / 2**20, "free_before_mib": free / 2**20, "profiles": []}
    candidates = [(16, 256), (16, 1024)] if free > 6 * 1024**3 else [(8, 256), (16, 256)]
    for batch_size, chunk in candidates:
        for assisted in (False, True):
            record = probe(config, batch_size, chunk, assisted)
            report["profiles"].append(record)
            print(json.dumps(record), flush=True)
    limit = min(free * .5, total * .45) / 2**20
    eligible = []
    for batch_size, chunk in candidates:
        profiles = [p for p in report["profiles"] if p["batch_size"] == batch_size and p["attention_chunk_size"] == chunk]
        if max(p["peak_reserved_mib"] for p in profiles) < limit and max(p["steady_growth_mib"] for p in profiles) < 32:
            eligible.append((sum(p["seconds_per_training_step"] for p in profiles) / 2, batch_size, chunk, profiles))
    if not eligible:
        raise RuntimeError("No tested configuration satisfies conservative VRAM headroom.")
    _, batch_size, chunk, profiles = min(eligible, key=lambda value: value[0])
    peak = max(p["peak_reserved_mib"] for p in profiles)
    report["selected"] = {"batch_size": batch_size, "attention_chunk_size": chunk,
                          "checkpoint_attention": True, "peak_reserved_mib": peak,
                          "measured_headroom_mib": free / 2**20 - peak, "memory_budget_mib": limit,
                          "sequence_length": 6513, "precision": "float32", "models_run_sequentially": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SELECTED:", json.dumps(report["selected"]), flush=True)


if __name__ == "__main__":
    main()
