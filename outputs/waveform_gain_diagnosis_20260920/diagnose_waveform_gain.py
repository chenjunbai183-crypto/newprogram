"""Read-only diagnosis of saved spatial-validation predictions and sample metadata.

No model training, threshold optimization, or final-holdout evaluation.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

WORK = Path(__file__).resolve().parents[2]
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
SEARCH = ENGINE / "results/waveform_seed_search_0_100_20260920"
PAIRED = ENGINE / "results/target_local_ln_20260920"
NO_WAVE = ENGINE / "results/target_parameter_only_ln_20260920"
OUT = SEARCH / "waveform_gain_diagnosis"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric(y, p):
    positive, pred = y == 1, p > 0.5
    tp = int(np.sum(positive & pred))
    fp = int(np.sum(~positive & pred))
    fn = int(np.sum(positive & ~pred))
    tn = int(np.sum(~positive & ~pred))
    both = bool(positive.any() and (~positive).any())
    return {
        "auc": float(roc_auc_score(y, p)) if both else None,
        "ap": float(average_precision_score(y, p)) if both else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2 if both else None,
        "brier": float(brier_score_loss(y, p)),
        "predicted_positive_fraction": float(pred.mean()),
        "mean_p_on_positive": float(p[positive].mean()) if positive.any() else None,
        "mean_p_on_negative": float(p[~positive].mean()) if (~positive).any() else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def aggregate_metrics(y, wave, baseline):
    b = metric(y, baseline)
    results = [metric(y, p) for p in wave]
    mean = {k: float(np.mean([m[k] for m in results])) if b[k] is not None else None for k in b}
    return {"n": len(y), "positive_fraction": float(y.mean()), "no_wave": b,
            "wave_mean_of_per_seed_metrics": mean,
            "wave_minus_no_wave": {k: mean[k] - b[k] if b[k] is not None else None for k in b}}


def describe_partition(frame):
    count = frame.waveform_record_id.value_counts()
    fraction = count / len(frame)
    neg = frame[frame.labels == 0]
    return {
        "n": len(frame), "positive_count": int(frame.labels.sum()),
        "positive_fraction": float(frame.labels.mean()),
        "waveform_records": int(len(count)),
        "record_counts": {str(k): int(v) for k, v in count.items()},
        "record_fractions": {str(k): float(v) for k, v in fraction.items()},
        "dominant_record_fraction": float(fraction.max()),
        "effective_records_inverse_simpson": float(1 / np.sum(fraction ** 2)),
        "station_distance_km": {str(q): float(np.percentile(frame.station_distance_km, q))
                                for q in [0, 25, 50, 75, 95, 100]},
        "constructed_negatives": int(neg.constructed_negative.sum()),
        "constructed_fraction_of_negatives": float(neg.constructed_negative.mean()),
        "strict_negative_count": int((neg.strict_label == 0).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [row["seed"] for row in read_json(SEARCH / "top10_joint.json")]
    metadata = read_json(WORK / "Dataset/metadata.json")
    outputs = {}
    hashes = {}
    for source in [WORK / "Dataset/metadata.json", SEARCH / "top10_joint.json", SEARCH / "ranking_all_101_seeds.csv"]:
        hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    for event in ["noto", "Kaikōura"]:
        index = pd.read_csv(WORK / "Dataset" / event / "sample_index.csv").set_index("array_row_index")
        path = PAIRED / "runs" / event
        for source in [WORK / "Dataset" / event / "sample_index.csv", path / "selected_rows.npz", path / "split_rows.npz", path / "protocol.json"]:
            hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(path / "selected_rows.npz", allow_pickle=False) as archive:
            selected = index.loc[archive["row_indices"]].copy()
            selected["sample_id"] = event + ":" + selected.unit_id.astype(str)
            np.testing.assert_array_equal(selected.sample_id.values, archive["sample_ids"])
            selected["labels"] = archive["labels"].astype(int)
            selected["bank_index"] = archive["bank_indices"]
            np.testing.assert_array_equal(np.load(WORK / "Dataset" / event / "waveform_index.npy", allow_pickle=False)[archive["row_indices"]], archive["bank_indices"])
        with np.load(path / "split_rows.npz", allow_pickle=False) as archive:
            partitions = {k: selected.loc[archive[k]].copy()
                          for k in ["classifier_optimization", "classifier_selection", "spatial_evaluation"]}
        summaries = {k: describe_partition(v) for k, v in partitions.items()}
        opt, evaluation = partitions["classifier_optimization"], partitions["spatial_evaluation"]
        opt_dist, val_dist = opt.waveform_record_id.value_counts(normalize=True), evaluation.waveform_record_id.value_counts(normalize=True)
        record_union = opt_dist.index.union(val_dist.index)
        total_variation = float((opt_dist.reindex(record_union, fill_value=0) - val_dist.reindex(record_union, fill_value=0)).abs().sum() / 2)
        unseen_fraction = float((~evaluation.waveform_record_id.isin(opt.waveform_record_id.unique())).mean())
        baseline_path = NO_WAVE / "runs" / event / "spatial_evaluation_predictions.npz"
        hashes[str(baseline_path)] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
        with np.load(baseline_path, allow_pickle=False) as archive:
            rows, ids, y, baseline = [archive[k].reshape(-1).copy() for k in ["row_indices", "sample_ids", "labels", "probabilities"]]
        evaluation = evaluation.loc[rows]
        np.testing.assert_array_equal(evaluation.labels.values, y)
        np.testing.assert_array_equal(evaluation.sample_id.values, ids)
        wave = []
        for seed in seeds:
            pred_path = SEARCH / "runs" / event / f"seed_{seed:03d}" / "spatial_predictions.npz"
            hashes[str(pred_path)] = hashlib.sha256(pred_path.read_bytes()).hexdigest()
            with np.load(pred_path, allow_pickle=False) as archive:
                for key, expected in [("row_indices", rows), ("sample_ids", ids), ("labels", y)]:
                    np.testing.assert_array_equal(archive[key].reshape(-1), expected)
                wave.append(archive["probabilities"].reshape(-1).copy())
        wave = np.stack(wave)
        grouped = []
        for record in evaluation.waveform_record_id.unique():
            mask = evaluation.waveform_record_id.values == record
            grouped.append({"record": str(record), "station_id": metadata["datasets"][event]["waveform_records"][record]["station_id"],
                            "bank_index": int(evaluation.loc[mask, "bank_index"].iloc[0]),
                            "median_distance_km": float(evaluation.loc[mask, "station_distance_km"].median()),
                            **aggregate_metrics(y[mask], wave[:, mask], baseline[mask])})
        distance_groups = []
        distances = evaluation.station_distance_km.values
        for lower, upper in [(0, 15), (15, 30), (30, 50), (50, 100)]:
            mask = (distances >= lower) & (distances < upper)
            if mask.any():
                distance_groups.append({"distance_bin_km": [lower, upper],
                                        **aggregate_metrics(y[mask], wave[:, mask], baseline[mask])})
        outputs[event] = {"partitions": summaries, "station_share_total_variation_train_vs_validation": total_variation,
                          "validation_fraction_unseen_record_in_optimization": unseen_fraction,
                          "overall": aggregate_metrics(y, wave, baseline),
                          "spearman_wave_vs_no_wave_mean": float(np.mean([spearmanr(baseline, p).statistic for p in wave])),
                          "by_waveform_record": grouped, "by_distance": distance_groups}
        ranking = pd.read_csv(SEARCH / "ranking_all_101_seeds.csv")
        prefix = "noto" if event == "noto" else "kaikoura"
        outputs[event]["all_101_seed_metrics"] = {
            key: {"mean": float(ranking[f"{prefix}_{key}"].mean()),
                  "sample_std": float(ranking[f"{prefix}_{key}"].std(ddof=1)),
                  "min": float(ranking[f"{prefix}_{key}"].min()),
                  "max": float(ranking[f"{prefix}_{key}"].max())}
            for key in ["auc", "f1"]}
    document = {"selected_seeds": seeds, "decision_rule": "probability > 0.5",
                "aggregation": "arithmetic mean of individual seed metrics, not ensemble predictions",
                "scope": "fixed optimization, inner selection and previously used spatial validation; no final-holdout labels or predictions used in calculations",
                "events": outputs, "input_sha256": hashes}
    (OUT / "diagnostics.json").write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({event: {k: v for k, v in result.items() if k not in ["by_distance"]}
                      for event, result in outputs.items()}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
