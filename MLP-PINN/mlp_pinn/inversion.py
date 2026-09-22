"""Two-parameter calibration, checkpoint conversion, and frozen export.

The source Newmark relation exists ONLY in the inversion objective. Neither
displacement nor the calibration logit is exported to the Transformer.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import TabularPreprocessor, align_table, sample_ids
from .model import FEATURE_NAMES, FEATURE_UNITS, ParameterInverter
from .health import DegenerateInversionError, parameter_health, require_healthy


def resolve_device(device="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _calibration_logits(parameters, slope, pga, *, pga_scale=10.0, return_diagnostics=False):
    """Legacy empirical relation, with explicit PGA-to-SI acceleration scale.

    Default 10 preserves historical checkpoints/experiments. New runs specify
    9.81 for PGA stored in g. Empirical coefficients and hard bounds are unchanged.
    """
    friction, cohesion_per_thickness = parameters[:, :1], parameters[:, 1:2]
    slope_rad = slope.reshape(-1, 1) * (math.pi / 180.0)
    strength = cohesion_per_thickness * 1000.0
    # Retain reciprocal-then-multiply ordering from GallenModel.DisplacementLayer.
    raw_safety = strength * (1.0 / (2300.0 * 9.81 * torch.sin(slope_rad))) + torch.tan(friction) / torch.tan(slope_rad)
    safety = raw_safety.clamp(1.2, 15.0)
    critical = (safety - 1.0) * 9.81 * torch.sin(slope_rad)
    raw_ratio = critical / (pga.reshape(-1, 1) * pga_scale)
    ratio = raw_ratio.clamp(0.001, 0.999)
    displacement = torch.exp(0.251 + torch.log((1.0 - ratio).pow(2.53) * ratio.pow(-1.438)) + 0.5)
    logits = F.relu(displacement) - 5.0
    if return_diagnostics:
        return logits, {"fs_clamped_low": raw_safety < 1.2, "fs_clamped_high": raw_safety > 15.,
                        "ratio_clamped_low": raw_ratio < .001, "ratio_clamped_high": raw_ratio > .999,
                        "probability_saturated": (logits.sigmoid() >= 1 - 1e-7) | (logits.sigmoid() <= 1e-7)}
    return logits


def _inverse_loss(logits, labels, *, loss_name, positive_weight=1.0):
    if loss_name == "bce_logits":
        return F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=logits.new_tensor(positive_weight), reduction="none")
    if loss_name != "legacy_probability_bce":
        raise ValueError("Unknown inverse loss.")
    probability = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    losses = -(labels * torch.log(probability) + (1.0 - labels) * torch.log1p(-probability))
    return losses * torch.where(labels > 0, positive_weight, 1.0)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _dataset_health(model, dataset, pga_scale, min_std, batch_size=1024):
    model.eval()
    outputs, counts = [], {}
    device = next(model.parameters()).device
    with torch.no_grad():
        for encoded, slope, pga, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            parameters = model(encoded.to(device))
            _, stages = _calibration_logits(parameters, slope.to(device), pga.to(device),
                                             pga_scale=pga_scale, return_diagnostics=True)
            outputs.append(parameters.cpu().numpy())
            for name, mask in stages.items():
                counts[name] = counts.get(name, 0) + int(mask.sum())
    result = parameter_health(np.concatenate(outputs), model, min_std)
    result["physics_fractions"] = {name: count / len(dataset) for name, count in counts.items()}
    return result


def save_inverse(path, model, preprocessor, provenance):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "mlp-pinn-parameter-inverter-v1", "model_config": model.config(),
               "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
               "preprocessor_state": preprocessor.state_dict(), "provenance": provenance,
               "feature_names": list(FEATURE_NAMES), "feature_units": list(FEATURE_UNITS)}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def load_inverse(path, device="auto"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "mlp-pinn-parameter-inverter-v1":
        raise ValueError("Use import-checkpoint to convert original MLP checkpoints first.")
    if tuple(payload["feature_names"]) != FEATURE_NAMES or tuple(payload["feature_units"]) != FEATURE_UNITS:
        raise ValueError("Unexpected parameter names or units.")
    preprocessor = TabularPreprocessor.from_state_dict(payload["preprocessor_state"])
    model = ParameterInverter(**payload["model_config"])
    if model.encoded_feature_count != preprocessor.encoded_feature_count:
        raise ValueError("Model and preprocessor feature counts differ.")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(resolve_device(device)).freeze(), preprocessor, payload["provenance"]


def import_original_checkpoint(source, destination):
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if payload.get("framework") != "pytorch" or payload.get("model_type", "mlp") != "mlp":
        raise ValueError("Only original MLP-PINN checkpoints are accepted; KAN/pure MLP are not substitutes.")
    model = ParameterInverter(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    preprocessor = TabularPreprocessor.from_state_dict(payload["preprocessor_state"])
    if model.encoded_feature_count != preprocessor.encoded_feature_count:
        raise ValueError("Model and preprocessor feature counts differ.")
    provenance = {"scope": "legacy_unknown", "source_checkpoint_sha256": file_sha256(source),
                  "fit_sample_ids": None, "selection_sample_ids": None,
                  "note": "Original checkpoint has no verified sample-level training provenance. Use for inference, not a new held-out comparison."}
    return save_inverse(destination, model.freeze(), preprocessor, provenance)


def fit_inverse(table, fit_ids, selection_ids, *, id_column="sample_id", model_config=None,
                training=None, checkpoint_path="checkpoints/inverter.pt", device="auto", preprocessing=None):
    """Fit only explicitly selected IDs; return a frozen two-output network."""
    config = {"epochs": 100, "batch_size": 32, "learning_rate": 1e-4,
              "decay_steps": 10000, "decay_rate": 0.9, "positive_weight": 5.0,
              "seed": 420, "verbose": True, **(training or {})}
    fit_ids, selection_ids = sample_ids(fit_ids), sample_ids(selection_ids)
    if not len(fit_ids) or not len(selection_ids) or set(fit_ids) & set(selection_ids):
        raise ValueError("Inverse fit and selection IDs must be nonempty and disjoint.")
    if int(config["epochs"]) < 1 or int(config["batch_size"]) < 1 or int(config["decay_steps"]) < 1:
        raise ValueError("Invalid inverse training sizes.")
    if not 0 < float(config["decay_rate"]) <= 1 or float(config["learning_rate"]) <= 0 or float(config["positive_weight"]) <= 0:
        raise ValueError("Invalid inverse optimizer or class weight settings.")
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    fit_table, val_table = align_table(table, fit_ids, id_column), align_table(table, selection_ids, id_column)
    preprocessor = TabularPreprocessor(**(preprocessing or {})).fit(fit_table)
    model = ParameterInverter(preprocessor.encoded_feature_count, **(model_config or {}))
    device = resolve_device(device)
    model.to(device)
    smooth = model.output_parameterization != "legacy"
    config.setdefault("loss", "bce_logits" if smooth else "legacy_probability_bce")
    config.setdefault("pga_scale", 9.81 if smooth else 10.0)
    config.setdefault("fail_on_degenerate", smooth)
    config.setdefault("zero_gradient_patience", 8)
    config.setdefault("min_parameter_std", [1e-6, 1e-5])
    if config["loss"] not in {"bce_logits", "legacy_probability_bce"}:
        raise ValueError("Unknown inverse loss.")
    if not math.isfinite(float(config["pga_scale"])) or float(config["pga_scale"]) <= 0:
        raise ValueError("PGA acceleration scale must be finite and positive.")
    if int(config["zero_gradient_patience"]) < 1:
        raise ValueError("zero_gradient_patience must be positive.")
    guarded = bool(config["fail_on_degenerate"])
    progress_path = Path(checkpoint_path).with_suffix(".progress.json")
    start_time = time.monotonic()

    def dataset(frame):
        values = preprocessor.transform(frame)
        labels = frame["Landslide"].to_numpy(dtype=np.float32)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Inverse calibration requires binary Landslide labels.")
        if not ((values["slope"] > 0) & (values["slope"] < 90)).all() or not (values["pga"] > 0).all():
            raise ValueError("Physical calibration requires 0 < slope < 90 degrees and PGA_Usgs > 0.")
        return TensorDataset(values["encoded_features"], values["slope"], values["pga"],
                             torch.from_numpy(labels)[:, None])

    fit_dataset, val_dataset = dataset(fit_table), dataset(val_table)
    fit_loader = DataLoader(fit_dataset, batch_size=int(config["batch_size"]), shuffle=True,
                            generator=torch.Generator().manual_seed(int(config["seed"])))
    val_loader = DataLoader(val_dataset, batch_size=int(config["batch_size"]), shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), eps=1e-7)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: float(config["decay_rate"]) ** (step / int(config["decay_steps"])))
    best, best_state, history, best_epoch = float("inf"), None, [], -1
    initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()} if guarded else None
    health_history, first_update = [], None
    zero_gradient_batches = 0
    if guarded:
        initial_health = _dataset_health(model, fit_dataset, float(config["pga_scale"]), config["min_parameter_std"])
        _write_json(progress_path, {"status": "initial_checks", "completed_epochs": 0,
                                    "initial_health": initial_health, "training": config})
        require_healthy(initial_health, "Before inverse training")

    def epoch(loader, train):
        nonlocal zero_gradient_batches, first_update
        model.train(train)
        total, count = 0.0, 0
        gradient_norms, active_head_rows = [], np.zeros(2, dtype=np.int64)
        with torch.set_grad_enabled(train):
            for encoded, slope, pga, labels in loader:
                encoded, slope, pga, labels = [x.to(device) for x in (encoded, slope, pga, labels)]
                if train:
                    optimizer.zero_grad(set_to_none=True)
                raw = model.raw_heads(encoded)
                if train and guarded:
                    raw.retain_grad()
                logits = _calibration_logits(model.parameters_from_raw(raw), slope, pga,
                                             pga_scale=float(config["pga_scale"]))
                losses = _inverse_loss(logits, labels, loss_name=config["loss"],
                                       positive_weight=float(config["positive_weight"]) if train else 1.0)
                loss = losses.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite inverse calibration loss.")
                if train:
                    loss.backward()
                    if guarded:
                        grads = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
                        norm = float(torch.linalg.vector_norm(grads))
                        if not math.isfinite(norm):
                            raise FloatingPointError("Nonfinite inverse gradient.")
                        gradient_norms.append(norm)
                        active_head_rows += (raw.grad != 0).sum(0).detach().cpu().numpy()
                        zero_gradient_batches = zero_gradient_batches + 1 if norm == 0 else 0
                        if zero_gradient_batches >= int(config["zero_gradient_patience"]):
                            raise DegenerateInversionError("Inverse network gradients stayed zero across consecutive training batches.")
                        before_step = ({k: v.detach().clone() for k, v in model.named_parameters()}
                                       if first_update is None and norm > 0 else None)
                    optimizer.step()
                    scheduler.step()
                    if guarded and before_step is not None:
                        delta = max(float((p.detach() - before_step[k]).abs().max()) for k, p in model.named_parameters())
                        if delta == 0:
                            raise DegenerateInversionError("Nonzero gradients produced no inverse weight update.")
                        first_update = {"gradient_l2": norm, "max_weight_delta": delta,
                                        "raw_head_active_fraction_q_phi": ((raw.grad != 0).float().mean(0)).detach().cpu().tolist()}
                        _write_json(progress_path, {"status": "training", "completed_epochs": 0,
                                                    "initial_health": initial_health, "first_update": first_update})
                total += float(loss.detach()) * len(labels)
                count += len(labels)
        diagnostic = None
        if train and guarded:
            diagnostic = {"gradient_l2_min": min(gradient_norms), "gradient_l2_max": max(gradient_norms),
                          "zero_gradient_batches": sum(v == 0 for v in gradient_norms),
                          "raw_head_active_fraction_q_phi": (active_head_rows / count).tolist()}
        return total / count, diagnostic

    try:
        for index in range(int(config["epochs"])):
            fit_loss, gradients = epoch(fit_loader, True)
            val_loss, _ = epoch(val_loader, False)
            history.append({"epoch": index, "loss": fit_loss, "val_loss": val_loss})
            if guarded:
                fit_health = _dataset_health(model, fit_dataset, float(config["pga_scale"]), config["min_parameter_std"])
                val_health = _dataset_health(model, val_dataset, float(config["pga_scale"]), config["min_parameter_std"])
                health_history.append({"epoch": index, "fit": fit_health, "selection": val_health, "gradients": gradients})
                require_healthy(fit_health, f"Inverse epoch {index + 1} source fit")
                require_healthy(val_health, f"Inverse epoch {index + 1} source selection")
                if first_update is None:
                    raise DegenerateInversionError("The inverse epoch completed without an effective weight update.")
            if val_loss < best:
                best, best_epoch = val_loss, index
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if guarded:
                _write_json(progress_path, {"status": "training", "completed_epochs": index + 1,
                    "total_epochs": int(config["epochs"]), "best_epoch": best_epoch, "best_val_loss": best,
                    "elapsed_seconds": time.monotonic() - start_time, "first_update": first_update,
                    "history": history, "latest_health": health_history[-1]})
            if config["verbose"]:
                print(f"Inverse epoch {index + 1}/{config['epochs']} loss={fit_loss:.5f} val_loss={val_loss:.5f}", flush=True)
    except BaseException as exc:
        if guarded:
            _write_json(progress_path, {"status": "failed", "error": repr(exc), "history": history,
                                        "health_history": health_history, "first_update": first_update})
        raise
    model.load_state_dict(best_state)
    model.freeze()
    provenance = {"scope": "explicit_ids", "fit_sample_ids": fit_ids.tolist(),
                  "selection_sample_ids": selection_ids.tolist(), "best_epoch": best_epoch,
                  "training": config, "history": history,
                  "input_features": list(preprocessor.numerical_columns) + list(preprocessor.categorical_columns),
                  "preprocessing": dict(preprocessing or {}),
                  "calibration": "original Newmark relation; label likelihood used only in inverse fitting"}
    if guarded:
        weight_delta = max(float((v.cpu() - initial_state[k]).abs().max()) for k, v in model.state_dict().items())
        if weight_delta == 0:
            raise DegenerateInversionError("Selected inverse checkpoint equals its untrained initialization.")
        selected_health = _dataset_health(model, fit_dataset, float(config["pga_scale"]), config["min_parameter_std"])
        require_healthy(selected_health, "Selected inverse checkpoint")
        provenance["health"] = {"initial": initial_health, "first_update": first_update,
                                "selected": selected_health, "max_weight_delta_from_initial": weight_delta}
        provenance["physics_config"] = {"relation": "legacy empirical coefficients, explicit SI PGA conversion",
            "pga_scale": float(config["pga_scale"]), "gravity": 9.81, "density_kg_m3": 2300.,
            "fs_bounds": [1.2, 15.], "ratio_bounds": [.001, .999],
            "intercept": .251, "one_minus_ratio_exponent": 2.53, "ratio_exponent": -1.438,
            "fixed_log_offset": .5, "displacement_threshold": 5., "log_base": "e"}
        provenance["calibration"] = "Legacy empirical Newmark coefficients with explicit PGA scale; stable label likelihood"
        _write_json(Path(checkpoint_path).with_suffix(".health.json"),
                    {"initial": initial_health, "first_update": first_update, "epochs": health_history,
                     "selected": selected_health, "best_epoch": best_epoch, "weight_delta": weight_delta})
    save_inverse(checkpoint_path, model, preprocessor, provenance)
    if guarded:
        _write_json(progress_path, {"status": "complete", "completed_epochs": len(history),
            "total_epochs": int(config["epochs"]), "best_epoch": best_epoch, "best_val_loss": best,
            "history": history, "selected_health": selected_health, "first_update": first_update,
            "max_weight_delta_from_initial": weight_delta, "elapsed_seconds": time.monotonic() - start_time})
    return model, preprocessor, provenance


def export_parameters(model, preprocessor, provenance, table, output, *, id_column="sample_id",
                      batch_size=1024, checkpoint_sha256=None, require_nondegenerate=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    ids = sample_ids(table[id_column].to_numpy())
    if not len(ids):
        raise ValueError("Cannot export an empty table.")
    values = preprocessor.transform(table)["encoded_features"]
    model.freeze()
    device = next(model.parameters()).device
    with torch.inference_mode():
        parts = [model(values[start:start + batch_size].to(device)).cpu().numpy()
                 for start in range(0, len(values), batch_size)]
    parameters = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(parameters).all() or (parameters[:, 1] < 0).any():
        raise FloatingPointError("Inverter produced invalid parameters.")
    guarded = (model.output_parameterization != "legacy" or provenance.get("training", {}).get("fail_on_degenerate", False)
               if require_nondegenerate is None else bool(require_nondegenerate))
    health = parameter_health(parameters, model, provenance.get("training", {}).get("min_parameter_std", [1e-6, 1e-5]))
    if guarded:
        require_healthy(health, "Parameter export")
    fingerprint = hashlib.sha256(json.dumps(
        {"model": model.config(), "preprocessor": preprocessor.state_dict()}, sort_keys=True
    ).encode("utf-8"))
    for key, value in sorted(model.state_dict().items()):
        fingerprint.update(key.encode("utf-8"))
        fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
    metadata = {"format": "mlp-pinn-parameters-v1", "provenance": deepcopy(provenance),
                "generator_sha256": fingerprint.hexdigest(),
                "checkpoint_sha256": checkpoint_sha256, "generator_frozen": True}
    if guarded:
        metadata["parameter_health"] = health
        metadata["nondegenerate_export_required"] = True
    path = Path(output)
    if path.suffix.lower() != ".npz":
        raise ValueError("Parameter output must end in .npz.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sample_ids=ids, parameters=parameters,
                        feature_names=np.array(FEATURE_NAMES), feature_units=np.array(FEATURE_UNITS),
                        metadata_json=np.array(json.dumps(metadata, allow_nan=False)))
    return path
