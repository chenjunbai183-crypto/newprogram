"""Read-only diagnosis of the current aligned frozen cross-event experiment.

Never trains, changes dataset values, or reads/predicts target final holdouts.
Writes new diagnostics beside this script. Run with the activated project environment.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             confusion_matrix, f1_score)

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1]
ROOT = WORK / "TransformerLandslide-main/TransformerLandslide-main"
DATA = WORK / "Dataset"
RUN = ROOT / "results/cross_event_aligned_20260915"
SOURCE = ROOT / "checkpoints/nepal_comparison_20260914"
sys.path[:0] = [str(ROOT), str(WORK / "MLP-PINN")]
from mlp_pinn.inversion import load_inverse
from src.checkpoint import load_checkpoint

torch.set_num_threads(4)
Q = [0, .01, .25, .5, .75, .99, 1]
protected = {}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def protect(path):
    path = Path(path)
    protected[str(path)] = digest(path)
    return path


def npz(path):
    with np.load(protect(path), allow_pickle=False) as a:
        return {k: a[k] for k in a.files if k != "metadata_json"}


def quantiles(x):
    return dict(zip(map(str, Q), np.quantile(x, Q).tolist()))


def parameter_stats(x):
    return {"n": len(x), "phi_rad_quantiles": quantiles(x[:, 0]),
            "phi_at_0_5_fraction": float(np.mean(x[:, 0] == .5)),
            "phi_unique": len(np.unique(x[:, 0])),
            "cohesion_quantiles": quantiles(x[:, 1]),
            "cohesion_zero_fraction": float(np.mean(x[:, 1] == 0)),
            "both_at_floor_fraction": float(np.mean((x[:, 0] == .5) & (x[:, 1] == 0)))}


def metrics(y, p, z):
    tn, fp, fn, tp = confusion_matrix(y, p > .5, labels=[0, 1]).ravel()
    return {"auc_probability": float(roc_auc_score(y, p)),
            "auc_logit": float(roc_auc_score(y, z)),
            "ap": float(average_precision_score(y, p)),
            "f1": float(f1_score(y, p > .5)),
            "recall": float(tp / (tp + fn)),
            "tn_fp_fn_tp": [int(v) for v in (tn, fp, fn, tp)],
            "probability_quantiles": quantiles(p), "logit_quantiles": quantiles(z),
            "mean_probability": float(p.mean()),
            "positive_probability_median": float(np.median(p[y == 1])),
            "negative_probability_median": float(np.median(p[y == 0]))}


def station_decomposition(y, p, z, groups):
    unique = np.unique(groups)
    group_metrics = []
    pair_metrics = []
    within_wins, within_pairs, all_wins, all_pairs = 0., 0, 0., 0
    group_means = np.empty(len(y), dtype=float)
    for g in unique:
        mask = groups == g
        yg, zg, pg = y[mask], z[mask], p[mask]
        group_means[mask] = zg.mean()
        group_metrics.append({"record_id": str(g), "n": int(mask.sum()),
            "positives": int(yg.sum()), "prevalence": float(yg.mean()),
            "auc": float(roc_auc_score(yg, zg)) if len(np.unique(yg)) == 2 else None,
            "mean_logit": float(zg.mean()), "median_probability": float(np.median(pg)),
            "positive_median_probability": float(np.median(pg[yg == 1])),
            "negative_median_probability": float(np.median(pg[yg == 0]))})
    for gp in unique:
        pos = z[(groups == gp) & (y == 1)].astype(float)
        for gn in unique:
            neg = np.sort(z[(groups == gn) & (y == 0)].astype(float))
            count = len(pos) * len(neg)
            lo, hi = np.searchsorted(neg, pos, side="left"), np.searchsorted(neg, pos, side="right")
            wins = float(np.sum(lo + (hi - lo) * .5))
            pair_metrics.append({"positive_record": str(gp), "negative_record": str(gn),
                                 "pairs": count, "auc": wins / count if count else None})
            all_wins += wins
            all_pairs += count
            if gp == gn:
                within_wins += wins
                within_pairs += count
    overall = all_wins / all_pairs
    np.testing.assert_allclose(overall, roc_auc_score(y, z), atol=1e-12, rtol=0)
    return {"overall_auc": overall, "within_auc": within_wins / within_pairs,
            "between_auc": (all_wins - within_wins) / (all_pairs - within_pairs),
            "within_pair_fraction": within_pairs / all_pairs,
            "station_mean_explained_logit_variance_fraction": float(np.var(group_means) / np.var(z.astype(float))),
            "stations": group_metrics, "pair_matrix": pair_metrics}


@torch.inference_mode()
def inverse_diagnostics(model, preprocessor, x, expected):
    raw_heads, outputs = [], []
    hook = model.geotechnical_param.register_forward_hook(
        lambda module, args, output: raw_heads.append(output.detach().cpu().numpy()))
    means = np.asarray(preprocessor.means, dtype=np.float32)
    scale = np.maximum(np.sqrt(np.asarray(preprocessor.variances, dtype=np.float32)), np.finfo(np.float32).eps)
    try:
        for start in range(0, len(x), 1024):
            encoded = (x[start:start + 1024].astype(np.float32) - means) / scale
            outputs.append(model(torch.from_numpy(encoded)).cpu().numpy())
    finally:
        hook.remove()
    actual, heads = np.concatenate(outputs), np.concatenate(raw_heads)
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=5e-5)
    return {"max_abs_reconstruction_error": float(np.max(np.abs(actual - expected))),
            "raw_friction_head_quantiles": quantiles(heads[:, 1]),
            "raw_friction_head_nonpositive_fraction": float(np.mean(heads[:, 1] <= 0)),
            "raw_cohesion_head_quantiles": quantiles(heads[:, 0]),
            "raw_cohesion_head_nonpositive_fraction": float(np.mean(heads[:, 0] <= 0)),
            "parameter_stats": parameter_stats(expected)}


def standardized_input_stats(preprocessor, x):
    means = np.asarray(preprocessor.means, dtype=float)
    scale = np.maximum(np.sqrt(np.asarray(preprocessor.variances, dtype=float)), np.finfo(np.float32).eps)
    z = (x.astype(float) - means) / scale
    return [{"feature": name, "mean_source_z": float(z[:, i].mean()),
             "median_source_z": float(np.median(z[:, i])),
             "abs_z_over_5_fraction": float(np.mean(np.abs(z[:, i]) > 5))}
            for i, name in enumerate(preprocessor.numerical_columns)]


@torch.inference_mode()
def static_bn_diagnostics(model, x, physical):
    sums, counts, high = {}, {}, {}
    handles = []
    def capture(name):
        def hook(module, args):
            standardized = (args[0] - module.running_mean) / torch.sqrt(module.running_var + module.eps)
            arr = standardized.cpu().numpy().astype(float)
            sums[name] = sums.get(name, 0.) + np.abs(arr).sum()
            counts[name] = counts.get(name, 0) + arr.size
            high[name] = high.get(name, 0) + int((np.abs(arr) > 5).sum())
        return hook
    for name, module in model.const_tower.named_modules():
        if hasattr(module, "running_mean") and hasattr(module, "running_var"):
            handles.append(module.register_forward_pre_hook(capture(name)))
    try:
        for start in range(0, len(x), 1024):
            batch = torch.from_numpy(x[start:start + 1024].astype(np.float32))
            if hasattr(model, "geotechnical_mean"):
                phys = torch.from_numpy(physical[start:start + 1024].astype(np.float32))
                batch = torch.cat((batch, (phys - model.geotechnical_mean) / model.geotechnical_scale), dim=1)
            model.const_tower(batch)
    finally:
        for handle in handles:
            handle.remove()
    return [{"layer": name, "mean_absolute_frozen_normalized_activation": float(sums[name] / counts[name]),
             "abs_frozen_normalized_activation_over_5_fraction": high[name] / counts[name]} for name in sums]


def main():
    result = {"scope": "current aligned development predictions; source optimization rows; no training or target holdout use",
              "quantiles": Q, "events": {}, "verification": {}}
    inverse, preprocessor, _ = load_inverse(protect(SOURCE / "inverse_parameters.pt"), device="cpu")
    source_parameters = npz(SOURCE / "physical_parameters.npz")
    splits = json.loads(protect(SOURCE / "split_ids.json").read_text(encoding="utf-8"))
    source_ids = source_parameters["sample_ids"]
    source_rows = np.flatnonzero(np.isin(source_ids, splits["transformer_optimization_ids"]))
    assert len(source_rows) == 31329
    np.testing.assert_array_equal(source_ids, np.load(ROOT / "data_interfaces/Nepal/sample_ids.npy", allow_pickle=False))
    source_x = np.load(protect(DATA / "Nepal/covars_extended.npy"), allow_pickle=False)[source_rows]
    source_params = source_parameters["parameters"][source_rows]
    result["source_optimization"] = inverse_diagnostics(inverse, preprocessor, source_x, source_params)
    result["source_optimization"]["standardized_inputs"] = standardized_input_stats(preprocessor, source_x)
    frozen = json.loads(protect(RUN / "metrics.json").read_text(encoding="utf-8"))
    threshold_metrics = json.loads(protect(ROOT / "results/assisted_threshold_tuning_20260919/metrics.json").read_text(encoding="utf-8"))
    models = {name: load_checkpoint(protect(SOURCE / name / "best.pt"), device="cpu").requires_grad_(False)
              for name in ("baseline", "assisted")}
    result["source_optimization"]["static_batchnorm"] = {
        name: static_bn_diagnostics(model, source_x, source_params) for name, model in models.items()}
    for event in ("noto", "Kaikōura"):
        a = npz(RUN / f"predictions/{event}_development.npz")
        table = pd.read_csv(protect(RUN / f"predictions/{event}_development.csv"),
                            usecols=["sample_id", "array_row_index", "waveform_record_id", "label"])
        np.testing.assert_array_equal(a["sample_ids"], table.sample_id.to_numpy())
        np.testing.assert_array_equal(a["row_indices"], table.array_row_index.to_numpy())
        np.testing.assert_array_equal(a["labels"], table.label.to_numpy())
        y, groups = a["labels"], table.waveform_record_id.to_numpy()
        current_ids = np.load(protect(ROOT / f"data_interfaces/{event}/sample_ids.npy"), mmap_mode="r", allow_pickle=False)
        current_labels = np.load(protect(DATA / event / "labels.npy"), mmap_mode="r", allow_pickle=False)
        np.testing.assert_array_equal(a["sample_ids"], current_ids[a["row_indices"]])
        np.testing.assert_array_equal(y, current_labels[a["row_indices"]])
        x = np.load(protect(DATA / event / "covars_extended.npy"), mmap_mode="r", allow_pickle=False)[a["row_indices"]]
        physical = np.column_stack((a["phi_rad"], a["cohesion_per_thickness_kpa_per_m"]))
        item = {"n": len(y), "positive_count": int(y.sum()), "positive_fraction": float(y.mean()),
                "all_positive_f1": float(2 * y.mean() / (1 + y.mean())), "models": {},
                "inverse": inverse_diagnostics(inverse, preprocessor, x, physical),
                "standardized_inputs": standardized_input_stats(preprocessor, x)}
        for name, model in models.items():
            p, z = a[name + "_probabilities"], a[name + "_logits"]
            m = metrics(y, p, z)
            old = next(r for r in frozen if r["event"] == event and r["model"] == name)
            for key, computed in [("auc", m["auc_probability"]), ("ap", m["ap"]), ("f1", m["f1"]), ("recall", m["recall"])]:
                np.testing.assert_allclose(old[key], computed, atol=1e-12, rtol=0)
            m["station_decomposition"] = station_decomposition(y, p, z, groups)
            m["static_batchnorm"] = static_bn_diagnostics(model, x, physical)
            item["models"][name] = m
        tuned = next(r for r in threshold_metrics if r["event"] == event and r["method"] == "assisted_tuned")
        tuned_prediction = a["assisted_probabilities"].astype(float) > tuned["threshold"]
        np.testing.assert_allclose(f1_score(y, tuned_prediction), tuned["f1"], rtol=0, atol=1e-12)
        item["existing_same_development_threshold_result"] = tuned
        result["events"][event] = item
        print(json.dumps({"event": event, "phi_floor": item["inverse"]["parameter_stats"]["phi_at_0_5_fraction"],
                          "cohesion_zero": item["inverse"]["parameter_stats"]["cohesion_zero_fraction"],
                          "within_auc": item["models"]["assisted"]["station_decomposition"]["within_auc"],
                          "between_auc": item["models"]["assisted"]["station_decomposition"]["between_auc"]}, ensure_ascii=False), flush=True)
    for path, old_hash in protected.items():
        assert digest(Path(path)) == old_hash, f"Protected input changed: {path}"
    result["verification"].update({"all_accessed_protected_file_hashes_unchanged": True,
            "protected_file_sha256": protected, "four_frozen_metric_rows_recomputed": True,
            "station_pair_decomposition_recomputed": True,
            "development_ids_and_labels_match_current_dataset": True,
            "inverse_outputs_reconstructed_from_current_features_and_source_checkpoint": True,
            "threshold_results_recomputed": True, "training_updates": 0,
            "dataset_writes": 0, "target_final_holdout_predictions_or_scores": 0,
            "verification_scope": "Listed small model/prediction/static files only; no full waveform/archive audit."})
    (OUT / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(OUT / "audit.json"), flush=True)


if __name__ == "__main__":
    main()
