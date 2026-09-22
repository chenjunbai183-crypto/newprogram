"""Frozen Nepal -> target-event inference with a locked spatial holdout.

No optimizer, fitting, threshold search, or target-label-dependent selection lives
in this module. The only evaluated target partition is ``development``.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn import metrics
import torch

from .checkpoint import load_checkpoint
from .dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file
from .evaluation import binary_metrics
from .parameter_features import ParameterAugmentedTransformer, PARAMETER_NAMES, PARAMETER_UNITS
from .transformermodel import TransformerLandslide


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, records):
    if not records:
        raise ValueError("Cannot export an empty table.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def state_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen(model):
    model.eval().requires_grad_(False)
    return model


def require_frozen(model):
    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Cross-event inference requires every module frozen and in eval mode.")


def metric_record(labels, probabilities, threshold=0.5):
    result = binary_metrics(labels, probabilities, threshold)
    y, p = np.asarray(labels).reshape(-1), np.asarray(probabilities).reshape(-1)
    tn, fp, fn, tp = metrics.confusion_matrix(y, p > threshold, labels=[0, 1]).ravel()
    result.update(ap=float(metrics.average_precision_score(y, p)) if np.any(y == 1) else None,
                  fpr=float(fp / (tn + fp)) if tn + fp else None,
                  tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                  positives=int((y == 1).sum()), negatives=int((y == 0).sum()),
                  prevalence=float(y.mean()), predicted_positive_fraction=float((p > threshold).mean()),
                  threshold=float(threshold), probability_rule="p > threshold")
    return result


def spatial_partition(index, region, crs, final_fraction=0.2, buffer_m=1000.0, block_size_m=10000.0):
    """Select northern complete blocks using coordinates/counts, never labels.

    Sort by native-grid northing, then easting, descending. Reserve whole blocks
    until at least final_fraction of rows is reached. Exclude development points
    within buffer_m of ANY reserved block rectangle (not just sampled centers).
    """
    if not 0 < final_fraction < 0.5 or buffer_m < 0 or block_size_m <= 0:
        raise ValueError("Invalid spatial split settings.")
    lon = np.array([float(row["longitude"]) for row in index])
    lat = np.array([float(row["latitude"]) for row in index])
    if not len(lon) or not np.isfinite([lon, lat]).all() or (np.abs(lon) > 180).any() or (np.abs(lat) > 90).any():
        raise ValueError("Require finite WGS84 longitude/latitude.")
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    x, y = np.asarray(x), np.asarray(y)
    blocks = np.array([row["spatial_block_id"] for row in index])
    positions = {}
    for block in np.unique(blocks):
        match = re.fullmatch(r".+_b10km_(-?\d+)_(-?\d+)", block)
        if match is None:
            raise ValueError(f"Unrecognized 10 km block ID: {block}")
        bx, by = map(int, match.groups())
        inside = blocks == block
        # Small tolerance accommodates round-trip projection of CSV coordinates.
        if not ((x[inside] >= bx * block_size_m - .1).all()
                and (x[inside] <= (bx + 1) * block_size_m + .1).all()
                and (y[inside] >= by * block_size_m - .1).all()
                and (y[inside] <= (by + 1) * block_size_m + .1).all()):
            raise ValueError(f"Block coordinates disagree with {crs}: {block}")
        positions[block] = (bx, by)
    counts = Counter(blocks)
    ordered = sorted(positions, key=lambda b: (positions[b][1], positions[b][0], b), reverse=True)
    selected, count = [], 0
    for block in ordered:
        selected.append(block)
        count += counts[block]
        if count >= len(index) * final_fraction:
            break
    final = np.isin(blocks, selected)
    distance = np.full(len(index), np.inf)
    for block in selected:
        bx, by = positions[block]
        dx = np.maximum(np.maximum(bx * block_size_m - x, x - (bx + 1) * block_size_m), 0)
        dy = np.maximum(np.maximum(by * block_size_m - y, y - (by + 1) * block_size_m), 0)
        distance = np.minimum(distance, np.hypot(dx, dy))
    partition = np.full(len(index), "development", dtype="<U16")
    partition[(distance <= buffer_m) & ~final] = "buffer"
    partition[final] = "final_holdout"
    dev = partition == "development"
    if not dev.any() or not final.any():
        raise ValueError("Spatial partition left an empty development or final partition.")
    minimum_distance = cKDTree(np.c_[x[final], y[final]]).query(np.c_[x[dev], y[dev]])[0].min()
    if minimum_distance <= buffer_m:
        raise AssertionError("Development/final center separation does not exceed the buffer.")
    records = [{"event": region, "sample_id": f"{region}:{row['unit_id']}",
                "array_row_index": i, "spatial_block_id": row["spatial_block_id"],
                "partition": str(partition[i]), "longitude": float(lon[i]), "latitude": float(lat[i])}
               for i, row in enumerate(index)]
    summary = {"region": region, "native_crs": crs, "coordinate_order": "longitude, latitude",
               "block_size_m": block_size_m, "requested_final_fraction": final_fraction,
               "buffer_m": buffer_m, "selection_rule": "northing_then_easting_descending_whole_blocks_until_sample_fraction",
               "target_labels_used_for_split": False, "target_predictions_used_for_split": False,
               "counts": dict(Counter(partition.tolist())), "final_block_ids": selected,
               "development_blocks": int(len(np.unique(blocks[dev]))),
               "final_blocks": int(len(selected)), "all_blocks": int(len(positions)),
               "minimum_development_final_sample_distance_m": float(minimum_distance)}
    return records, summary


def lock_splits(data_root, output, regions, settings):
    """Persist label-free split manifests before opening target labels/predictions."""
    data_root, output = Path(data_root), Path(output)
    metadata = json.loads((data_root / "metadata.json").read_text(encoding="utf-8"))
    lock_path = output / "spatial_split_lock.json"
    identity = {"settings": settings, "regions": regions,
                "metadata_sha256": sha256_file(data_root / "metadata.json"),
                "index_sha256": {region: sha256_file(data_root / region / "sample_index.csv") for region in regions}}
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["identity"] != identity:
            raise ValueError("Locked split inputs/settings changed; do not change a split after viewing results.")
        for region, digest in lock["manifest_sha256"].items():
            if sha256_file(output / "splits" / f"{region}.csv") != digest:
                raise ValueError("Locked spatial split file changed.")
        return lock
    if (output / "metrics.csv").exists() or (output / "predictions").exists():
        raise ValueError("Results exist without a locked split. Refusing post-hoc partition selection.")
    summaries, hashes = {}, {}
    for region in regions:
        with (data_root / region / "sample_index.csv").open(encoding="utf-8", newline="") as handle:
            index = list(csv.DictReader(handle))
        records, summaries[region] = spatial_partition(index, region, metadata["datasets"][region]["original_grid_crs"], **settings)
        path = output / "splits" / f"{region}.csv"
        write_csv(path, records)
        hashes[region] = sha256_file(path)
    lock = {"created_utc": utc_now(), "identity": identity, "manifest_sha256": hashes, "regions": summaries}
    write_json(lock_path, lock)
    return lock


@torch.inference_mode()
def encode_waveforms(model, waveforms):
    require_frozen(model)
    x = waveforms
    for encoder in model.encoders:
        x = encoder(x)
    return x.mean(dim=2 if model.pooling == "legacy_features" else 1)


@torch.inference_mode()
def cached_logits(model, encoded_waveforms, covariates, parameters=None):
    """The original static/fusion path, after separately cached waveform encoding."""
    require_frozen(model)
    if type(model) not in (TransformerLandslide, ParameterAugmentedTransformer):
        raise TypeError("Cached path only supports the audited original model classes.")
    if isinstance(model, ParameterAugmentedTransformer):
        if parameters is None or parameters.shape != (len(covariates), 2):
            raise ValueError("Assisted inference requires phi_rad, c/t in that order.")
        if not torch.isfinite(parameters).all() or not ((parameters[:, 0] >= 0) & (parameters[:, 0] < np.pi / 2)).all() or not (parameters[:, 1] >= 0).all():
            raise ValueError("Invalid PINN proxy values.")
        covariates = torch.cat((covariates, (parameters.detach() - model.geotechnical_mean) / model.geotechnical_scale), dim=1)
    elif parameters is not None:
        raise ValueError("Baseline cannot receive PINN proxies.")
    if covariates.shape != (len(encoded_waveforms), int(model.modelparam["infeatures"])):
        raise ValueError("Incorrect static input shape.")
    static = torch.relu(model.const_output(model.const_tower(covariates)))
    return model.classifier(model.mlp(torch.cat((encoded_waveforms, static), dim=1)))


@torch.inference_mode()
def predict_rows(model, bundle, rows, parameters=None, batch_size=16, cache_bank=True, progress=None):
    """Return real logits and sigmoid probabilities in the exact requested order.

    Indexed waveforms are encoded once PER MODEL. Verify the cached path against
    the original forward on every used station, random rows, and the final row.
    """
    require_frozen(model)
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or not len(rows) or len(np.unique(rows)) != len(rows) or (rows < 0).any() or (rows >= len(bundle)).any():
        raise ValueError("Rows must be nonempty, unique and in range.")
    if batch_size < 1 or (parameters is not None and np.shape(parameters) != (len(rows), 2)):
        raise ValueError("Invalid batch size or row-aligned physical parameters.")
    device = next(model.parameters()).device
    before = state_digest(model)
    use_cache = cache_bank and bundle.waveform_index is not None
    validation = {"cached": bool(use_cache), "parameter_state_before": before}
    values = np.empty(len(rows), dtype=np.float32)
    if use_cache:
        bank_indices = np.asarray(bundle.waveform_index[rows], dtype=np.int64)
        unique = np.unique(bank_indices)
        cache = {}
        for bank_row in unique:
            wave = torch.tensor(np.asarray(bundle.waveforms[bank_row]).T[None], dtype=torch.float32, device=device)
            cache[int(bank_row)] = encode_waveforms(model, wave)[0]
        lookup = torch.stack([cache[int(i)] for i in unique])
        mapped = np.searchsorted(unique, bank_indices)
        checks = sorted(set([int(np.flatnonzero(bank_indices == i)[0]) for i in unique]
                            + np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=int).tolist()))
        max_logit, max_prob = 0.0, 0.0
        for start in range(0, len(checks), min(8, batch_size)):
            positions = np.asarray(checks[start:start + min(8, batch_size)])
            wave = torch.tensor(np.stack([bundle.waveform(int(i)) for i in rows[positions]]), device=device)
            static = torch.tensor(np.asarray(bundle.covariates[rows[positions]]), dtype=torch.float32, device=device)
            physical = None if parameters is None else torch.tensor(parameters[positions], device=device)
            direct = model(wave, static) if physical is None else model(wave, static, physical)
            cached = cached_logits(model, lookup[mapped[positions]], static, physical)
            torch.testing.assert_close(cached, direct, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(cached.sigmoid(), direct.sigmoid(), atol=2e-6, rtol=2e-6)
            max_logit = max(max_logit, float((cached - direct).abs().max()))
            max_prob = max(max_prob, float((cached.sigmoid() - direct.sigmoid()).abs().max()))
        validation.update(unique_waveforms_encoded=len(unique), original_forward_rows_checked=len(checks),
                          max_absolute_logit_difference=max_logit, max_absolute_probability_difference=max_prob)
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        selected = rows[start:stop]
        static = torch.tensor(np.asarray(bundle.covariates[selected]), dtype=torch.float32, device=device)
        physical = None if parameters is None else torch.tensor(parameters[start:stop], dtype=torch.float32, device=device)
        if use_cache:
            logits = cached_logits(model, lookup[mapped[start:stop]], static, physical)
        else:
            wave = torch.tensor(np.stack([bundle.waveform(int(i)) for i in selected]), device=device)
            logits = model(wave, static) if physical is None else model(wave, static, physical)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite model logits.")
        values[start:stop] = logits.flatten().cpu().numpy()
        if progress and (start == 0 or stop == len(rows) or start % (batch_size * 100) == 0):
            progress(stop, len(rows))
    after = state_digest(model)
    if before != after:
        raise AssertionError("Model weights or normalization buffers changed during inference.")
    validation.update(parameter_state_after=after, state_unchanged=True, rows=len(rows))
    probabilities = torch.from_numpy(values).sigmoid().numpy()
    return values, probabilities, validation


def audit_training_scope(payloads, provenance, splits, source):
    """Check every provenance ID against the actual checkpoint split."""
    left, right = (payloads[name]["metadata"] for name in ("baseline", "assisted"))
    if left["train_indices"] != right["train_indices"] or left["test_indices"] != right["test_indices"]:
        raise ValueError("Transformer checkpoints do not share identical source rows/order.")
    train, test = np.asarray(left["train_indices"]), np.asarray(left["test_indices"])
    if len(np.unique(np.r_[train, test])) != len(source) or len(train) + len(test) != len(source):
        raise ValueError("Invalid or overlapping Nepal checkpoint partitions.")
    at = int(len(train) * (1 - float(left["trainparam"]["valsplit"])))
    expected = {"transformer_optimization_ids": source.sample_ids[train[:at]].tolist(),
                "transformer_validation_ids": source.sample_ids[train[at:]].tolist(),
                "test_ids": source.sample_ids[test].tolist()}
    for key, ids in expected.items():
        if splits[key] != ids:
            raise ValueError(f"Saved split manifest does not match checkpoint: {key}")
    if provenance.get("scope") != "explicit_ids":
        raise ValueError("Unverified PINN training scope.")
    fit, selection = set(provenance["fit_sample_ids"]), set(provenance["selection_sample_ids"])
    optimization, validation, test_ids = (set(expected[key]) for key in expected)
    if not fit or not selection or fit & selection or not (fit | selection) <= optimization:
        raise ValueError("PINN fitting/selection used rows outside Nepal optimization partition.")
    if set(splits["inverse_fit_ids"]) != fit or set(splits["inverse_selection_ids"]) != selection:
        raise ValueError("Inverse manifest/checkpoint IDs differ.")
    if right["geotechnical"]["provenance"] != provenance:
        raise ValueError("Assisted checkpoint came from a different PINN provenance.")
    return {"same_transformer_train_test_ids_and_order": True,
            "source_optimization_samples": len(optimization), "source_validation_samples": len(validation),
            "source_test_samples": len(test_ids), "inverse_fit_samples": len(fit), "inverse_selection_samples": len(selection),
            "inverse_overlap_with_transformer_validation": len((fit | selection) & validation),
            "inverse_overlap_with_transformer_test": len((fit | selection) & test_ids),
            "scope": "current numeric-only Nepal inverse checkpoint; older PINN experiments are not used"}


def feature_diagnostics(source_values, target_values, preprocessor):
    source_values, target_values = np.asarray(source_values), np.asarray(target_values)
    means, scale = np.array(preprocessor.means), np.maximum(np.sqrt(preprocessor.variances), np.finfo(np.float32).eps)
    output = []
    for i, feature in enumerate(STATIC_FEATURES):
        a, b = source_values[:, i], target_values[:, i]
        z = (b - means[i]) / scale[i]
        output.append({"feature": feature, "source_optimization_min": float(a.min()),
                       "source_optimization_median": float(np.median(a)), "source_optimization_max": float(a.max()),
                       "target_development_min": float(b.min()), "target_development_median": float(np.median(b)),
                       "target_development_max": float(b.max()),
                       "target_outside_source_range_fraction": float(((b < a.min()) | (b > a.max())).mean()),
                       "target_abs_source_z_gt_5_fraction": float((np.abs(z) > 5).mean()),
                       "target_median_source_z": float(np.median(z))})
    return output


def validate_bundle_files(data_root, regions, include_source_waveform=True):
    """Verify complete file hashes, including compact waveform banks."""
    data_root = Path(data_root)
    expected = {}
    for line in (data_root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    checked = {}
    for name, digest in expected.items():
        first = name.split("/")[0]
        if "/" in name and first not in regions:
            continue
        if not include_source_waveform and name == "Nepal/v_TP_flt.npy":
            continue
        actual = sha256_file(data_root / name)
        if actual != digest:
            raise ValueError(f"Dataset checksum mismatch: {name}")
        checked[name] = actual
    return checked


def run_evaluation(config, root, progress=print):
    """Run exactly the two frozen models on the two locked development cohorts."""
    from mlp_pinn.inversion import export_parameters, load_inverse
    root = Path(root).resolve()
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else root / path
    output, source_run, data_root = (resolve(config[key]).resolve() for key in ("output_dir", "source_run", "dataset_root"))
    output.mkdir(parents=True, exist_ok=True)
    regions = config["regions"]
    if regions != ["noto", "Kaikōura"] or config.get("threshold") != 0.5:
        raise ValueError("This protocol requires noto/Kaikōura and the source p > 0.5 rule.")
    lock = lock_splits(data_root, output, regions, config["spatial_split"])
    progress("Spatial splits locked; final holdouts and buffers will not be predicted or scored.")
    checkpoint_paths = {name: source_run / name / "best.pt" for name in ("baseline", "assisted")}
    inverse_path = source_run / "inverse_parameters.pt"
    protected = [*checkpoint_paths.values(), inverse_path, source_run / "physical_parameters.npz",
                 source_run / "split_ids.json", source_run / "comparison.json",
                 *(source_run / name / "test_predictions.npz" for name in checkpoint_paths)]
    before_hashes = {str(path): sha256_file(path) for path in protected}
    code_paths = [*sorted((root / "src").glob("*.py")), *sorted((root.parents[1] / "MLP-PINN/mlp_pinn").glob("*.py")),
                  root / "tools/run_cross_event_evaluation.py"]
    code_hashes = {str(path): sha256_file(path) for path in code_paths}
    historical = json.loads((source_run / "source_hashes.json").read_text(encoding="utf-8"))
    required_sources = [root / "src" / name for name in
                        ("transformermodel.py", "common.py", "parameter_features.py", "dataset_bundle.py", "bundle_experiments.py")]
    required_sources += [root.parents[1] / "MLP-PINN/mlp_pinn" / name for name in ("model.py", "data.py", "inversion.py")]
    source_code_check = {str(path): {"current_sha256": sha256_file(path), "training_sha256": historical.get(str(path))}
                         for path in required_sources}
    if any(v["training_sha256"] is not None and v["training_sha256"] != v["current_sha256"] for v in source_code_check.values()):
        raise ValueError("Model/preprocessing source changed since source training. Audit compatibility first.")
    identity = {"config": config, "protected_source_files_sha256": before_hashes,
                "implementation_sha256": code_hashes, "split_lock_sha256": sha256_file(output / "spatial_split_lock.json")}
    identity_path = output / "run_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Run artifacts/configuration/code changed. Use a separate output directory and reuse the locked split.")
    write_json(identity_path, identity)
    write_json(output / "status.json", {"state": "running", "stage": "audit", "started_utc": utc_now()})
    progress("Verifying dataset files against the supplied SHA256 manifest.")
    data_hashes = validate_bundle_files(data_root, ["Nepal", *regions])
    device = config.get("device", "auto")
    models, payloads = {}, {}
    for name, path in checkpoint_paths.items():
        models[name], payloads[name] = load_checkpoint(path, device, return_payload=True)
        frozen(models[name])
    inverter, preprocessor, provenance = load_inverse(inverse_path, device)
    inverter_before = state_digest(inverter)
    prep_before = deepcopy(preprocessor.state_dict())
    if tuple(preprocessor.numerical_columns) != STATIC_FEATURES or preprocessor.categorical_columns:
        raise ValueError("These checkpoints require the numeric-only 12-feature inverse input.")
    source = EarthquakeBundle(data_root, "Nepal")
    for name, payload in payloads.items():
        meta = payload["metadata"]
        if meta["dataset_bundle"] != source.signature():
            raise ValueError("Nepal input signature differs from the saved checkpoint.")
        if meta["config"]["dataprepinargs"]["bundle_region"] != "Nepal":
            raise ValueError("Only Nepal-trained checkpoints are permitted.")
        if models[name].timewindow != 6513 or models[name].timefeature != 3:
            raise ValueError("Unexpected source waveform contract.")
        if int(payload["modelparam"]["infeatures"]) != (12 if name == "baseline" else 14):
            raise ValueError("Unexpected static feature width.")
    split_ids = json.loads((source_run / "split_ids.json").read_text(encoding="utf-8"))
    source_audit = audit_training_scope(payloads, provenance, split_ids, source)
    source_audit["implementation_hash_check"] = source_code_check
    with np.load(source_run / "physical_parameters.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["sample_ids"], source.sample_ids):
            raise ValueError("Nepal parameter sample IDs differ.")
        source_parameters = archive["parameters"].copy()
        parameter_metadata = json.loads(str(archive["metadata_json"].item()))
    if parameter_metadata["generator_sha256"] != payloads["assisted"]["metadata"]["geotechnical"]["generator_sha256"]:
        raise ValueError("Assisted checkpoint and physical archive generator differ.")
    train = np.asarray(payloads["baseline"]["metadata"]["train_indices"])
    optimization = train[:source_audit["source_optimization_samples"]]
    gt = models["assisted"]
    expected_mean = source_parameters[optimization].mean(0)
    expected_scale = source_parameters[optimization].std(0)
    expected_scale = np.where(expected_scale > 1e-6, expected_scale, 1.)
    np.testing.assert_allclose(gt.geotechnical_mean.cpu().numpy(), expected_mean, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(gt.geotechnical_scale.cpu().numpy(), expected_scale, atol=1e-6, rtol=1e-6)
    preprocessing = {"pinn_preprocessor": prep_before,
                     "assisted_parameter_names": list(PARAMETER_NAMES), "assisted_parameter_units": list(PARAMETER_UNITS),
                     "assisted_parameter_mean": gt.geotechnical_mean.cpu().tolist(),
                     "assisted_parameter_scale": gt.geotechnical_scale.cpu().tolist(),
                     "waveform_transform": "NCT float64 -> NTC float32; no new filtering/resampling/scaling",
                     "static_transform": "identity then float32; existing bundle training used raw 12 columns",
                     "normalize_flag_note": "The saved legacy normalize=true flag is not applied by the bundle loader used for training.",
                     "missing_values": "all required target inputs must be finite; no target-fitted imputer",
                     "lithology": "absent and unused by both source models and the numeric-only inverter",
                     "fitted_on_target": False}
    write_json(output / "preprocessing.json", preprocessing)
    source_audit["saved_prediction_metrics"] = {}
    source_audit["reinference_checks"] = {}
    saved_reference = None
    for name in checkpoint_paths:
        with np.load(source_run / name / "test_predictions.npz", allow_pickle=False) as archive:
            rows, y, p = (archive[k].reshape(-1) for k in ("row_indices", "labels", "probabilities"))
            if not np.array_equal(rows, payloads[name]["metadata"]["test_indices"]) or not np.array_equal(archive["sample_ids"], source.sample_ids[rows]):
                raise ValueError("Saved source predictions have incorrect test IDs/order.")
            if not np.array_equal(y, source.labels[rows]):
                raise ValueError("Saved source test labels differ.")
            if saved_reference is not None and not np.array_equal(saved_reference, rows):
                raise ValueError("Source model prediction cohorts differ.")
            saved_reference = rows.copy()
            source_audit["saved_prediction_metrics"][name] = metric_record(y, p)
            count = min(int(config.get("source_verification_rows", 64)), len(rows))
            positions = np.linspace(0, len(rows) - 1, count, dtype=int)
            check_rows = rows[positions]
            physical = source_parameters[check_rows] if name == "assisted" else None
            progress(f"Checking {name} checkpoint on {count} saved Nepal test rows.")
            _, reproduced, check = predict_rows(models[name], source, check_rows, physical,
                                                batch_size=16, cache_bank=False)
            np.testing.assert_allclose(reproduced, p[positions], atol=2e-6, rtol=2e-6)
            check["max_absolute_probability_difference_from_saved"] = float(np.max(np.abs(reproduced - p[positions])))
            source_audit["reinference_checks"][name] = check
    write_json(output / "source_audit.json", source_audit)
    compatibility = {"waveform_contract": source.metadata["waveform_contract"],
                     "static_feature_columns": source.metadata["static_feature_columns"],
                     "nepal_original_feature_semantics": source.metadata.get("nepal_feature_unit_note"),
                     "assessment": "exploratory direct transfer with unresolved source acquisition/product semantics",
                     "limitations": [
                         "Nepal original effective bandwidth, acquisition units/directions/UTC cannot be independently verified from the delivered bundle.",
                         "Nepal precipitation window, curvature algorithm, NDVI source/dates, soil depth/complete units are unverified; matching column names is not proof of equivalent physical inputs.",
                         "Targets use 0.25-1.5 Hz station velocity products upsampled to 100 Hz; no new frequency content is created.",
                         "Targets share only 7/6 station records. Spatial sample holdouts do not imply independent held-out waveforms.",
                         "Kaikoura negative labels are constructed weak negatives, not independently confirmed stable-slope ground truth.",
                         "Only complete-case delivered samples are evaluated; missing-feature cells outside this package are excluded upstream.",
                         "One source checkpoint pair and one spatial development split; no significance or final-test generalization claim."],
                     "events": {}}
    all_metrics, execution = [], {}
    for region in regions:
        progress(f"START {region}: frozen PINN -> baseline/assisted development predictions.")
        write_json(output / "status.json", {"state": "running", "stage": region, "updated_utc": utc_now()})
        bundle = EarthquakeBundle(data_root, region)
        manifest = pd.read_csv(output / "splits" / f"{region}.csv", encoding="utf-8-sig", keep_default_na=False)
        if not np.array_equal(manifest["sample_id"], bundle.sample_ids) or not np.array_equal(manifest["array_row_index"], np.arange(len(bundle))):
            raise ValueError("Spatial manifest and bundle IDs/order differ.")
        rows = np.flatnonzero(manifest["partition"].to_numpy() == "development")
        ids = bundle.sample_ids[rows]
        if (set(ids) & (set(provenance["fit_sample_ids"]) | set(provenance["selection_sample_ids"]))) or any(not str(i).startswith(region + ":") for i in ids):
            raise ValueError("Target sample IDs overlap source training IDs.")
        # Deliberately construct a table with NO label, partition, location or ID-derived covariates.
        table = pd.DataFrame(np.asarray(bundle.covariates[rows]), columns=STATIC_FEATURES)
        table.insert(0, "sample_id", ids)
        parameter_path = output / "parameters" / f"{region}_development.npz"
        export_parameters(inverter, preprocessor, provenance, table, parameter_path, checkpoint_sha256=before_hashes[str(inverse_path)])
        with np.load(parameter_path, allow_pickle=False) as archive:
            if not np.array_equal(archive["sample_ids"], ids):
                raise ValueError("Target PINN export ID mismatch.")
            physical = archive["parameters"].copy()
            meta = json.loads(str(archive["metadata_json"].item()))
        if meta["generator_sha256"] != parameter_metadata["generator_sha256"]:
            raise ValueError("Target PINN generator differs from the source trained generator.")
        event_info = bundle.metadata["datasets"][region]
        if (event_info["effective_source_band_hz"] != [.25, 1.5]
                or event_info["input_observation_coverage"] != 1.0
                or bundle.metadata["waveform_contract"]["quantity"] != "velocity"
                or bundle.metadata["waveform_contract"]["units"] != "m/s"
                or bundle.metadata["waveform_contract"]["sample_interval_s"] != .01):
            raise ValueError("Target waveform physical contract changed.")
        compatibility["events"][region] = {key: event_info[key] for key in
                                            ("effective_source_band_hz", "verified_station_record_count", "waveform_processing",
                                             "label_source", "precipitation", "soil", "curvature", "ndvi")}
        profile = feature_diagnostics(source.covariates[optimization], bundle.covariates[rows], preprocessor)
        write_csv(output / "diagnostics" / f"{region}_feature_shift.csv", profile)
        execution[region] = {"rows": len(rows), "generator_sha256": meta["generator_sha256"], "models": {}}
        predictions = {}
        for name, model in models.items():
            start = time.monotonic()
            def batch_progress(done, total):
                progress(f"{region} {name}: {done:,}/{total:,}")
            logits, probabilities, check = predict_rows(model, bundle, rows, physical if name == "assisted" else None,
                                                        batch_size=int(config.get("cached_batch_size", 256)),
                                                        cache_bank=True, progress=batch_progress)
            check["elapsed_seconds"] = time.monotonic() - start
            execution[region]["models"][name] = check
            predictions[name + "_logits"] = logits
            predictions[name + "_probabilities"] = probabilities
            # Target labels are accessed by the evaluation stage only after all fixed-input predictions.
        y = bundle.labels[rows].astype(np.int8)
        for name in models:
            row = {"event": region, "partition": "development", "model": name,
                   **metric_record(y, predictions[name + "_probabilities"], config["threshold"])}
            all_metrics.append(row)
        pred_dir = output / "predictions"
        pred_dir.mkdir(exist_ok=True)
        np.savez_compressed(pred_dir / f"{region}_development.npz", event=np.full(len(rows), region), sample_ids=ids,
                            row_indices=rows, spatial_block_id=manifest["spatial_block_id"].to_numpy(dtype=str)[rows],
                            labels=y, phi_rad=physical[:, 0], cohesion_per_thickness_kpa_per_m=physical[:, 1], **predictions)
        records = []
        for i, row_index in enumerate(rows):
            index_row = bundle.index[int(row_index)]
            record = {"event": region, "sample_id": str(ids[i]), "array_row_index": int(row_index),
                      "original_row_index": index_row["original_row_index"],
                      "partition": "development", "spatial_block_id": index_row["spatial_block_id"],
                      "longitude": index_row["longitude"], "latitude": index_row["latitude"], "label": int(y[i]),
                      "strict_label": index_row["strict_label"], "constructed_negative": index_row["constructed_negative"],
                      "waveform_record_id": index_row["waveform_record_id"], "station_distance_km": index_row["station_distance_km"],
                      "phi_rad": float(physical[i, 0]), "phi_deg": float(np.rad2deg(physical[i, 0])),
                      "cohesion_per_thickness_kpa_per_m": float(physical[i, 1]),
                      **{key: float(value[i]) for key, value in predictions.items()},
                      "baseline_prediction": int(predictions["baseline_probabilities"][i] > config["threshold"]),
                      "assisted_prediction": int(predictions["assisted_probabilities"][i] > config["threshold"]),
                      "threshold": config["threshold"]}
            records.append(record)
        write_csv(pred_dir / f"{region}_development.csv", records)
        blocks = manifest["spatial_block_id"].to_numpy()[rows]
        block_metrics = [{"event": region, "spatial_block_id": block, "model": name,
                          **metric_record(y[blocks == block], predictions[name + "_probabilities"][blocks == block])}
                         for block in sorted(set(blocks)) for name in models]
        write_csv(output / "diagnostics" / f"{region}_block_metrics.csv", block_metrics)
        stats = {"source_optimization_proxy_quantiles": np.quantile(source_parameters[optimization], [0, .01, .5, .99, 1], axis=0).tolist(),
                 "target_development_proxy_quantiles": np.quantile(physical, [0, .01, .5, .99, 1], axis=0).tolist(),
                 "quantile_levels": [0, .01, .5, .99, 1], "parameter_order": list(PARAMETER_NAMES),
                 "constructed_negative_count": sum(r["constructed_negative"] == "1" for r in records),
                 "unique_waveform_records_in_development": len({r["waveform_record_id"] for r in records}),
                 "prediction_distributions": {name: {"logit_quantiles": np.quantile(predictions[name + "_logits"], [0, .01, .5, .99, 1]).tolist(),
                     "probability_quantiles": np.quantile(predictions[name + "_probabilities"], [0, .01, .5, .99, 1]).tolist(),
                     "probability_zero_fraction": float((predictions[name + "_probabilities"] == 0).mean()),
                     "probability_one_fraction": float((predictions[name + "_probabilities"] == 1).mean())} for name in models}}
        write_json(output / "diagnostics" / f"{region}_distributions.json", stats)
        write_json(output / "execution_checks.json", execution)
    if before_hashes != {str(path): sha256_file(path) for path in protected}:
        raise AssertionError("Source checkpoint or source results changed during this run.")
    if inverter_before != state_digest(inverter) or prep_before != preprocessor.state_dict():
        raise AssertionError("PINN or preprocessing changed during target inference.")
    write_csv(output / "metrics.csv", all_metrics)
    write_json(output / "metrics.json", all_metrics)
    write_json(output / "input_compatibility.json", compatibility)
    summary = {"completed_utc": utc_now(), "status": "complete", "model_training_steps": 0,
               "target_preprocessing_fit_calls": 0, "threshold_searches": 0, "main_inference_groups": len(all_metrics),
               "source_files_unchanged": True, "pinn_and_preprocessor_unchanged": True,
               "final_holdout_predicted": False, "final_holdout_scored": False,
               "split_summary": lock["regions"], "dataset_files_sha256_verified": data_hashes,
               "model_checkpoints": {name: {"path": str(path), "sha256": before_hashes[str(path)],
                                           "epoch_zero_based": payloads[name]["epoch"]} for name, path in checkpoint_paths.items()},
               "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                           "device": str(next(models["baseline"].parameters()).device),
                           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                           "model_compute_dtype": "float32", "mixed_precision": False}, "metrics": all_metrics}
    write_json(output / "run_manifest.json", summary)
    write_json(output / "status.json", {"state": "complete", "completed_utc": utc_now()})
    return summary
