"""Streaming training and inference using the unchanged model/loss/optimizer."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from .checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from .common import resolve_device, seed_everything
from .dataset_bundle import open_config_bundle, read_bundle_parameters
from .evaluation import binary_metrics
from .parameter_features import ParameterAugmentedTransformer, validate_inverse_training_scope, validate_parameter_source
from .traintransformer import History, _run_epoch, make_optimizer
from .transformermodel import TransformerLandslide


def _parameters(config, root, bundle):
    if config["model_type"] != "parameter_transformer":
        return None, None
    path = Path(config["dataprepinargs"]["geotechnical"])
    values, metadata, digest = read_bundle_parameters(path if path.is_absolute() else Path(root) / path, bundle)
    scope = SimpleNamespace(geotechnical_metadata=metadata, geotechnical_archive_sha256=digest,
                            sample_ids_sha256=bundle.sample_ids_sha256)
    return values, scope


def _split(bundle, config):
    data = config["dataprepinargs"]
    rows = np.arange(len(bundle))
    # Explicit row subsets are for separately recorded pilot runs, never implicit filtering.
    if data.get("sample_rows") is not None:
        rows = np.asarray(data["sample_rows"], dtype=np.int64)
        if rows.ndim != 1 or len(np.unique(rows)) != len(rows) or (rows < 0).any() or (rows >= len(bundle)).any():
            raise ValueError("sample_rows must be unique valid array row indices.")
    train, test = train_test_split(rows, test_size=data.get("testsize", 0.1),
                                   random_state=int(data.get("random_state", 420)),
                                   stratify=bundle.labels[rows] if data.get("stratify", False) else None)
    fraction = float(config["trainparam"].get("valsplit", 0.3))
    if not 0 <= fraction < 1:
        raise ValueError("valsplit must be in [0,1).")
    at = int(len(train) * (1 - fraction))
    if at < 1:
        raise ValueError("No optimization samples remain.")
    return train, test, train[:at], train[at:]


def _probabilities(model, dataset, device, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    outputs = []
    model.eval()
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            probabilities = torch.sigmoid(model(*(value.to(device) for value in batch)))
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError("Nonfinite predictions.")
            outputs.append(probabilities.cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, 1), dtype=np.float32)


def train_bundle_experiment(config, root=".", device="auto"):
    from .experiments import resolve_checkpoint
    config = deepcopy(config)
    args = config["trainparam"]
    epochs, batch_size = int(args.get("nepoch", 20)), int(args.get("batchsize", 16))
    workers = int(args.get("num_workers", 0))
    if epochs < 1 or batch_size < 1 or workers != 0:
        raise ValueError("Require positive epochs/batchsize and num_workers=0 for memory-mapped bundle loading.")
    bundle = open_config_bundle(config, root)
    train, test, optimization, validation = _split(bundle, config)
    parameters, scope = _parameters(config, root, bundle)
    seed = int(args.get("seed", 420))
    seed_everything(seed)
    constructor = ParameterAugmentedTransformer if parameters is not None else TransformerLandslide
    model = constructor(config["modelparam"])
    model.fit_static_scaler(np.asarray(bundle.covariates[optimization]))
    if scope is not None:
        scope.Y_train, scope.sample_ids_train = bundle.labels[train], bundle.sample_ids[train]
        validate_inverse_training_scope(scope, args)
        model.fit_parameter_scaler(parameters[optimization])
    resolved = resolve_device(device)
    model.to(resolved)
    # Match the original training function's reseeding after model construction.
    seed_everything(seed)
    loader = DataLoader(bundle.dataset(optimization, parameters), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_loader = None if not len(validation) else DataLoader(
        bundle.dataset(validation, parameters), batch_size=batch_size, shuffle=False, num_workers=0)
    optimizer, scheduler = make_optimizer(model)
    model.optimizer, model.scheduler = optimizer, scheduler
    metadata = {"config": deepcopy({key: value for key, value in config.items() if key != "trainparam"}),
                "train_indices": train.tolist(), "test_indices": test.tolist(),
                "data_row_count": len(bundle), "dataset_bundle": bundle.signature()}
    if scope is not None:
        metadata["geotechnical"] = {"generator_sha256": scope.geotechnical_metadata["generator_sha256"],
                                    "archive_sha256": scope.geotechnical_archive_sha256,
                                    "sample_ids_sha256": bundle.sample_ids_sha256,
                                    "provenance": scope.geotechnical_metadata["provenance"]}
    destination = resolve_checkpoint(config, root).resolve()
    history, best = History(), float("inf")
    start_epoch = 0
    last_path = destination.with_name("last.pt")
    if args.get("resume", False) and last_path.is_file():
        previous = read_checkpoint(last_path)
        previous_metadata = previous["metadata"]
        if (previous_metadata.get("config") != metadata["config"]
                or previous_metadata.get("dataset_bundle") != metadata["dataset_bundle"]
                or previous_metadata.get("geotechnical") != metadata.get("geotechnical")
                or previous["modelparam"] != model.modelparam):
            raise ValueError("Resume checkpoint inputs, model, or parameter generator changed.")
        for key, default in (("batchsize", 16), ("seed", 420), ("valsplit", .3),
                             ("apply_class_weights", False), ("grad_clip", None)):
            if previous_metadata["trainparam"].get(key, default) != args.get(key, default):
                raise ValueError(f"Cannot change {key} when resuming a paired experiment.")
        model.load_state_dict(previous["model_state_dict"])
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        scheduler.load_state_dict(previous["scheduler_state_dict"])
        history.history = deepcopy(previous["history"])
        history.epoch = list(range(len(history.history.get("loss", []))))
        state = previous_metadata["resume_state"]
        history.best_epoch = int(state["best_epoch"])
        history.best_checkpoint = str(destination)
        best, start_epoch = float(previous["best_loss"]), int(previous["epoch"]) + 1
        if start_epoch > epochs:
            raise ValueError("Requested epochs precede the resume checkpoint.")
        torch.set_rng_state(state["torch_rng_state"])
        loader.generator.set_state(state["loader_rng_state"])
        if resolved.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(f"Resuming {config['model_type']} at epoch {start_epoch + 1}", flush=True)
    weighted = bool(args.get("apply_class_weights", False))
    for epoch in range(start_epoch, epochs):
        started = time.perf_counter()
        if resolved.type == "cuda" and args.get("record_gpu_memory", True):
            torch.cuda.reset_peak_memory_stats()
        logs = _run_epoch(model, loader, resolved, weighted, optimizer, scheduler, args.get("grad_clip"))
        if val_loader is not None:
            logs.update({"val_" + key: value for key, value in _run_epoch(model, val_loader, resolved, weighted).items()})
        logs["lr"] = float(optimizer.param_groups[0]["lr"])
        history.add(epoch, logs)
        monitored = logs.get("val_loss", logs["loss"])
        if monitored < best:
            best, history.best_epoch = monitored, epoch
            history.best_checkpoint = str(save_checkpoint(
                model, destination, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
                best_loss=best, history=history.history,
                metadata={"trainparam": {**args, "device": str(resolved)}, **metadata}))
        if args.get("save_last", False):
            resume_state = {"best_epoch": history.best_epoch, "torch_rng_state": torch.get_rng_state(),
                            "loader_rng_state": loader.generator.get_state(),
                            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if resolved.type == "cuda" else []}
            save_checkpoint(model, last_path, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
                            best_loss=best, history=history.history,
                            metadata={"trainparam": {**args, "device": str(resolved)},
                                      **metadata, "resume_state": resume_state})
        progress = {"state": "training", "model_type": model.model_type, "epochs_completed": epoch + 1,
                    "epochs_planned": epochs, "best_epoch_zero_based": history.best_epoch,
                    "best_validation_loss": best, "latest": logs, "epoch_seconds": time.perf_counter() - started}
        if resolved.type == "cuda" and args.get("record_gpu_memory", True):
            progress["gpu"] = {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                                "free_mib": torch.cuda.mem_get_info()[0] / 2**20}
        progress_tmp = destination.parent / "progress.json.tmp"
        progress_tmp.write_text(json.dumps(progress, indent=2, allow_nan=False), encoding="utf-8")
        progress_tmp.replace(destination.parent / "progress.json")
        if args.get("verbose", True):
            print(f"Epoch {epoch + 1}/{epochs} loss={logs['loss']:.6f} monitored_loss={monitored:.6f}", flush=True)
    if args.get("restore_best", True):
        model.load_state_dict(read_checkpoint(destination)["model_state_dict"])
    model.eval()
    destination.with_name(destination.stem + ".history.json").write_text(json.dumps(
        {"history": history.history, "best_epoch": history.best_epoch,
         "best_checkpoint": history.best_checkpoint, "epoch_indexing": "zero-based"}, indent=2, allow_nan=False), encoding="utf-8")
    probabilities = _probabilities(model, bundle.dataset(test, parameters, False), resolved, batch_size)
    scores = binary_metrics(bundle.labels[test], probabilities)
    np.savez(destination.parent / "test_predictions.npz", row_indices=test, sample_ids=bundle.sample_ids[test],
             labels=bundle.labels[test], probabilities=probabilities)
    (destination.parent / "test_metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")
    final_progress = {"state": "complete", "model_type": model.model_type, "epochs_completed": len(history.epoch),
                      "epochs_planned": epochs, "best_epoch_zero_based": history.best_epoch, "test_metrics": scores}
    progress_tmp = destination.parent / "progress.json.tmp"
    progress_tmp.write_text(json.dumps(final_progress, indent=2, allow_nan=False), encoding="utf-8")
    progress_tmp.replace(destination.parent / "progress.json")
    return model, history, scores


def predict_bundle_experiment(config, root=".", checkpoint=None, split="test", device="auto", batch_size=16):
    from .experiments import resolve_checkpoint, validate_preprocessing
    model, payload = load_checkpoint(checkpoint or resolve_checkpoint(config, root), device, True)
    validate_preprocessing(config, payload)
    bundle = open_config_bundle(config, root)
    parameters, scope = _parameters(config, root, bundle)
    metadata = payload.get("metadata", {})
    if scope is not None:
        validate_parameter_source(scope, metadata, split)
    if split == "test":
        if metadata.get("dataset_bundle") != bundle.signature():
            raise ValueError("Held-out dataset bundle changed since training.")
        rows = np.asarray(metadata["test_indices"], dtype=np.int64)
    elif split == "all":
        rows = np.arange(len(bundle))
    else:
        raise ValueError("split must be test or all.")
    probabilities = _probabilities(model, bundle.dataset(rows, parameters, False),
                                   next(model.parameters()).device, batch_size)
    return probabilities, bundle.labels[rows], rows, binary_metrics(bundle.labels[rows], probabilities)


def explain_bundle_experiment(config, root, checkpoint, output, *, device="auto",
                              method="gradient_ratio", steps=32, batch_size=4, segment_size=30):
    """Stream attribution files to disk while keeping static/physical inputs fixed."""
    from .experiments import validate_preprocessing
    from .explanations import explain_waveforms, peak_segments
    if batch_size < 1 or steps < 1 or segment_size < 1:
        raise ValueError("batch_size, steps and segment_size must be positive.")
    model, payload = load_checkpoint(checkpoint, device, True)
    validate_preprocessing(config, payload)
    bundle = open_config_bundle(config, root)
    parameters, scope = _parameters(config, root, bundle)
    if scope is not None:
        validate_parameter_source(scope, payload.get("metadata", {}), "all")
    rows = np.asarray(config["dataprepinargs"].get("sample_rows", np.arange(len(bundle))), dtype=np.int64)
    dataset = bundle.dataset(rows, parameters, False)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shape = (len(rows), bundle.timewindow, 3)
    stores = {"all_scores_3d": np.lib.format.open_memmap(output / "all_scores_3d.npy", mode="w+", dtype="float32", shape=shape)}
    bins = (bundle.timewindow + segment_size - 1) // segment_size
    for axis in (0, 1, 2, "all"):
        for name in ("prepeakgm", "postpeakgm", "prepeakshap", "postpeakshap"):
            key = f"{name}_{axis}"
            stores[key] = np.lib.format.open_memmap(output / f"{key}.npy", mode="w+", dtype="float32", shape=(len(rows), bins))
    start = 0
    try:
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            wave, static = batch[:2]
            physical = batch[2] if parameters is not None else None
            scores = explain_waveforms(model, wave, static, parameters=physical, method=method,
                                       steps=steps, batch_size=batch_size)
            stop = start + len(wave)
            stores["all_scores_3d"][start:stop] = scores
            for axis in (0, 1, 2, "all"):
                for name, values in peak_segments(wave.numpy(), scores, axis, segment_size).items():
                    target = stores[f"{name}_{axis}"]
                    target[start:stop] = np.nan
                    if values.shape[1]:
                        left = bins - values.shape[1] if name.startswith("pre") else 0
                        target[start:stop, left:left + values.shape[1]] = values
            start = stop
        for buffer in stores.values():
            buffer.flush()
    finally:
        stores.clear()
    np.save(output / "row_indices.npy", rows)
    np.save(output / "sample_ids.npy", bundle.sample_ids[rows])
    (output / "metadata.json").write_text(json.dumps({
        "method": method, "segment_size": segment_size, "baseline": "zero waveform",
        "output": "probability", "static_covariates": "held fixed", "physical_parameters": "held fixed",
        "padding": "NaN; pre-peak right aligned, post-peak left aligned; full waveform bin capacity",
        "waveforms_expanded_in_memory": False, "score_shape": list(shape),
        "legacy_shap_filenames": "Custom gradient attribution, not SHAP."}, indent=2), encoding="utf-8")
    return shape
