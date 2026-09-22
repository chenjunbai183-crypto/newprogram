"""Offline-only data access, provenance checks and fold model fitting.

NPZ members are compressed vectors: slicing a label member decompresses that
member internally. Only the explicitly allowed T_k slice escapes this module;
V_k labels are never returned to training or online objects. The evaluator opens
its separate capability only after every output for the fold is frozen on disk.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .computation_gain import buffered_folds, observed_gain, probabilities
from .dataset_bundle import sha256_file
from .harm_routing import PreCallBatch, SharedCost, post_features
from .parameter_gain import PARAMETER_GAIN_FEATURE_NAMES, mean_gain_plan


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in (data.files if keys is None else keys)}


def equal(a, b, description):
    if not np.array_equal(a, b):
        raise ValueError(f"Identity mismatch: {description}.")


def valid_positions(rows, n):
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows)
            or (rows < 0).any() or (rows >= n).any()):
        raise ValueError("Duplicate/out-of-range/noninteger positions.")
    return rows


@dataclass
class EventData:
    batch: PreCallBatch
    rows: np.ndarray
    physical: np.ndarray
    xy: np.ndarray
    cost: SharedCost
    profile: dict
    splits: list
    baseline_folder: Path
    student_folder: Path
    expert_folder: Path
    baseline: dict
    provenance: dict
    input_paths: list


def load_event(root, config, event):
    root = Path(root)
    base = read_json(root / config["baseline_config_path"])
    folder = root / config["baseline_output_dir"] / event
    student = root / base["student_runs"] / event
    expert = root / base["expert_runs"] / event
    protocol = read_json(root / config["baseline_output_dir"] / "protocol.json")
    for key in ("regions", "minimum_brier_gain", "gain_model", "spatial_folds", "buffer_m", "block_size_m"):
        if base[key] != protocol["config"][key]:
            raise ValueError(f"Baseline config no longer matches saved protocol: {key}")
    if (base["gain_model"] != config["gain_model"] or config.get("harm_model", config["gain_model"]) != config["gain_model"]
            or config["minimum_brier_gain"] != base["minimum_brier_gain"]
            or base["spatial_folds"] != 4 or base["block_size_m"] != 10000 or base["buffer_m"] != 1000):
        raise ValueError("This first version locks the original forest, threshold and spatial specification.")
    cheap = read_npz(folder / "cheap_features.npz")
    saved = read_npz(student / "spatial_evaluation_predictions.npz",
                     ["sample_ids", "row_indices", "probabilities", "parameters"])
    paired = read_npz(expert / "spatial_evaluation_predictions.npz", ["sample_ids", "row_indices", "parameters"])
    for key in ("sample_ids", "row_indices"):
        equal(cheap[key], saved[key], key)
        equal(saved[key], paired[key], key)
    equal(saved["parameters"], paired["parameters"], "base physical parameters")
    equal(cheap["physical_parameters"], saved["parameters"], "cached physical parameters")
    equal(cheap["feature_names"], np.array(PARAMETER_GAIN_FEATURE_NAMES), "25 feature names/order")
    batch = PreCallBatch(saved["sample_ids"], cheap["features"], saved["probabilities"],
                         cheap["groups"], cheap["blocks"])
    equal(batch.student, batch.features[:, 14], "student feature probability")
    n, rows = len(batch.student), saved["row_indices"]
    if rows.dtype.kind not in "iu" or (rows < 0).any() or len(np.unique(rows)) != n:
        raise ValueError("Invalid global row identities.")
    paths = [folder / "cheap_features.npz", folder / "cost_profile.json", folder / "oof_predictions.npz",
             root / config["baseline_config_path"], root / config["baseline_output_dir"] / "protocol.json",
             root / base["student_loader"]]
    counts, partition_arrays = {}, {}
    for label, directory in (("student", student), ("expert", expert)):
        split = read_npz(directory / "split_rows.npz")
        equal(split["spatial_evaluation"], rows, f"{label} evaluation rows")
        for name, values in split.items():
            if len(np.unique(values)) != len(values) or (values < 0).any():
                raise ValueError("Invalid base split rows.")
            if name != "spatial_evaluation" and np.intersect1d(values, rows).size:
                raise ValueError(f"Base {label} {name} overlaps routed rows.")
        partition_arrays[label] = split
        base_protocol = read_json(directory / "protocol.json")
        counts[label] = base_protocol["counts"]
        paths += [directory / name for name in ("split_rows.npz", "spatial_evaluation_predictions.npz",
                                                 "protocol.json", "input_identity.json")]
    for name, values in partition_arrays["student"].items():
        equal(values, partition_arrays["expert"][name], f"paired partition {name}")
    paths += [student / "best.pt", expert / "assisted/best.pt", expert / "inverse_parameters.pt"]
    # Hash against the historical lock BEFORE unpickling any reused gain model.
    historical = protocol["input_sha256"]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen baseline artifact missing: {path}")
        expected = historical.get(str(path.resolve()))
        if expected is not None and sha256_file(path) != expected:
            raise ValueError(f"Frozen baseline source changed: {path}")
    reconstructed = list(buffered_folds(cheap["blocks"], cheap["xy"], 4, 1000., 10000.))
    if len(reconstructed) != 4:
        raise ValueError("Expected exactly four outer folds.")
    splits = []
    for fold, (train, test) in enumerate(reconstructed):
        split_path = folder / f"fold_{fold}" / "split.npz"
        split = read_npz(split_path)
        for key, values in (("train_positions", train), ("test_positions", test),
                            ("train_row_indices", rows[train]), ("test_row_indices", rows[test])):
            equal(split[key], values, f"fold {fold} {key}")
        buffer = np.setdiff1d(np.arange(n), np.union1d(train, test))
        splits.append((train, test, buffer))
        paths += [split_path, folder / f"fold_{fold}" / "gain_mean.joblib",
                  folder / f"fold_{fold}" / "pre_call_plan.npz"]
    profile = read_json(folder / "cost_profile.json")
    provenance = dict(base_counts=counts, base_predictions="frozen target-trained base models on their disjoint spatial evaluation partition",
                      base_predictions_are_base_training_in_sample=False, base_predictions_are_fourfold_oof=False,
                      router_predictions_are_fourfold_buffered_crossfit=True, offline_expert_supplement_rows=0,
                      final_holdout_access=False, raw_labels_npy_loaded=False,
                      npz_label_decompression="compressed source member is decompressed offline; only explicit T_k labels returned for fitting",
                      base_checkpoints={"student": str(student / "best.pt"), "expert": str(expert / "assisted/best.pt"),
                                        "inverse": str(expert / "inverse_parameters.pt")})
    return EventData(batch, rows, saved["parameters"], cheap["xy"],
                     SharedCost.from_profile(profile, config["minimum_brier_gain"]), profile, splits,
                     folder, student, expert, base, provenance, paths)


def training_pairs(data, fold):
    """Only allowed training positions are exposed, never a full paired online array."""
    train, test, buffer = data.splits[fold]
    if np.intersect1d(train, np.union1d(test, buffer)).size:
        raise ValueError("Training intersects evaluation or buffer.")
    with np.load(data.student_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
        y = source["labels"][train].copy()
    with np.load(data.expert_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
        equal(source["labels"][train], y, "training labels across base archives")
        e = probabilities(source["probabilities"][train].copy())
    gain = observed_gain(y, data.batch.student[train], e)
    return train, y, e, gain, np.maximum(-gain, 0.)


def fit_fold(data, fold, dest, config):
    train, y, expert, gain, harm = training_pairs(data, fold)
    test, buffer = data.splits[fold][1:]
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "split.npz", train_positions=train, test_positions=test,
                        buffer_positions=buffer, train_row_indices=data.rows[train], test_row_indices=data.rows[test],
                        buffer_row_indices=data.rows[buffer], train_ids=data.batch.sample_ids[train],
                        test_ids=data.batch.sample_ids[test], buffer_ids=data.batch.sample_ids[buffer])
    np.savez_compressed(dest / "offline_training_targets.npz", sample_ids=data.batch.sample_ids[train],
                        labels=y, student=data.batch.student[train], expert=expert, gain=gain, harm=harm)
    source = data.baseline_folder / f"fold_{fold}" / "gain_mean.joblib"
    gain_model = joblib.load(source)
    # Reuse rather than refit: verify full original fold forecasts AND exact calls.
    predicted, plan = mean_gain_plan(gain_model, data.batch.features[test], data.batch.shared_group_ids[test],
                                    data.profile, config["minimum_brier_gain"])
    original = read_npz(data.baseline_folder / f"fold_{fold}" / "pre_call_plan.npz")
    equal(predicted, original["gains"], "reused gain prediction")
    equal(plan.rows, original["selected_local_positions"], "original mean route calls")
    shutil.copyfile(source, dest / "gain_mean.joblib")
    start = time.perf_counter()
    harm_model = ExtraTreesRegressor(**config["harm_model"]).fit(data.batch.features[train], harm)
    harm_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    post_model = ExtraTreesRegressor(**config["post_model"]).fit(
        post_features(data.batch.features[train], data.batch.student[train], expert), gain)
    post_ms = (time.perf_counter() - start) * 1000
    joblib.dump(harm_model, dest / "harm.joblib")
    joblib.dump(post_model, dest / "post_gain.joblib")
    audit = dict(train_n=len(train), test_n=len(test), buffer_n=len(buffer), gain_refit=False,
                 original_mean_forecasts_and_calls_exact=True, harm_fit_rows=len(train),
                 harm_zero_target_rows=int((harm == 0).sum()), post_fit_rows=len(train), post_features=31,
                 training_selection="all legal paired T_k rows, no routing-based filtering",
                 offline_harm_fit_ms=harm_ms, offline_post_fit_ms=post_ms)
    return gain_model, harm_model, post_model, audit


class ReplayExecutor:
    """Executor capability; full source pE never reaches the planner/arbitrator."""
    def __init__(self, data, positions):
        self.path = data.expert_folder / "spatial_evaluation_predictions.npz"
        self.positions = np.asarray(positions)
        self.ids = data.batch.sample_ids[self.positions]
        self.predicted_rows = []

    def __call__(self, local_rows):
        valid_positions(local_rows, len(self.positions))
        with np.load(self.path, allow_pickle=False) as source:
            equal(source["sample_ids"][self.positions].astype(str), self.ids, "replay executor IDs")
            result = source["probabilities"][self.positions[local_rows]].copy()
        self.predicted_rows.extend(local_rows.tolist())
        return result


def evaluation_reference(data, positions, frozen_paths):
    """Evaluation capability opens only after nonempty frozen-output receipts exist."""
    if not frozen_paths or not all(Path(p).is_file() for p in frozen_paths):
        raise ValueError("Freeze every method output before opening evaluation labels.")
    with np.load(data.student_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
        labels = source["labels"][positions].copy()
    with np.load(data.expert_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
        equal(source["labels"][positions], labels, "evaluation labels across base archives")
        expert = probabilities(source["probabilities"][positions].copy())
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid evaluation labels.")
    return labels, expert
