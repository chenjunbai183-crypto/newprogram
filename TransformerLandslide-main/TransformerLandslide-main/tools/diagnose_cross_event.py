"""Station-stratified diagnosis using saved development predictions only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cross_event import metric_record, write_csv, write_json
from src.dataset_bundle import sha256_file


def pair_wins(positive_scores, negative_scores):
    """Exact Mann-Whitney numerator: win=1, tie=1/2, loss=0."""
    positive_scores, negative_scores = np.asarray(positive_scores), np.sort(negative_scores)
    if not len(positive_scores) or not len(negative_scores):
        return 0., 0
    left = np.searchsorted(negative_scores, positive_scores, side="left")
    right = np.searchsorted(negative_scores, positive_scores, side="right")
    return float(np.sum((left + right) / 2)), int(len(positive_scores) * len(negative_scores))


def distribution(values):
    if not len(values):
        return {key: None for key in ("mean", "p05", "median", "p95")}
    return dict(mean=float(np.mean(values)), p05=float(np.quantile(values, .05)),
                median=float(np.median(values)), p95=float(np.quantile(values, .95)))


def station_analysis(source_output, data_root, output):
    metadata = json.loads((data_root / "metadata.json").read_text(encoding="utf-8"))
    all_groups, pairs, summaries, inputs = [], [], [], {}
    for event in ("noto", "Kaikōura"):
        path = source_output / "predictions" / f"{event}_development.csv"
        inputs[str(path.resolve())] = sha256_file(path)
        table = pd.read_csv(path, keep_default_na=False)
        split = pd.read_csv(source_output / "splits" / f"{event}.csv", keep_default_na=False)
        expected = split.loc[split["partition"] == "development"]
        np.testing.assert_array_equal(table["sample_id"], expected["sample_id"])
        if not (table["partition"] == "development").all() or not (table["threshold"] == .5).all():
            raise AssertionError("Only previously evaluated development rows at p > 0.5 are allowed.")
        stations = metadata["datasets"][event]["waveform_records"]
        if isinstance(stations, list):
            stations = {row["record_id"]: row for row in stations}
        grouped = sorted(table["waveform_record_id"].unique())
        if any(not key for key in grouped):
            raise ValueError("Missing station waveform record IDs.")
        for model in ("baseline", "assisted"):
            probabilities = table[model + "_probabilities"].to_numpy(dtype=np.float32)
            labels = table["label"].to_numpy(dtype=np.int8)
            groups = table["waveform_record_id"].to_numpy()
            for group in grouped:
                selected = groups == group
                y, p = labels[selected], probabilities[selected]
                station = stations[group]
                record = {"event": event, "waveform_record_id": group,
                          "station": station["station_id"], "model": model,
                          **metric_record(y, p), "auc_eligible_both_classes": bool(len(np.unique(y)) == 2)}
                for label, name in ((0, "negative"), (1, "positive")):
                    record.update({name + "_probability_" + key: value for key, value in distribution(p[y == label]).items()})
                subgroup = table.loc[selected]
                record.update(phi_lower_bound_fraction=float((subgroup["phi_rad"] == .5).mean()),
                              q_zero_fraction=float((subgroup["cohesion_per_thickness_kpa_per_m"] == 0).mean()),
                              station_distance_median_km=float(subgroup["station_distance_km"].median()),
                              station_distance_max_km=float(subgroup["station_distance_km"].max()))
                all_groups.append(record)
            totals = {"within": [0., 0], "between": [0., 0]}
            for pos_group in grouped:
                for neg_group in grouped:
                    wins, count = pair_wins(probabilities[(groups == pos_group) & (labels == 1)],
                                            probabilities[(groups == neg_group) & (labels == 0)])
                    kind = "within" if pos_group == neg_group else "between"
                    totals[kind][0] += wins; totals[kind][1] += count
                    pairs.append({"event": event, "model": model, "positive_waveform_record_id": pos_group,
                                  "negative_waveform_record_id": neg_group, "pair_type": kind,
                                  "positive_negative_pairs": count, "wins_plus_half_ties": wins,
                                  "pair_auc": wins / count if count else None})
            w, b = totals["within"], totals["between"]
            total_pairs = w[1] + b[1]
            pooled = float(roc_auc_score(labels, probabilities))
            if not np.isclose((w[0] + b[0]) / total_pairs, pooled, rtol=0, atol=1e-12):
                raise AssertionError("Station-pair AUC decomposition does not recover pooled AUC.")
            eligible = [r for r in all_groups if r["event"] == event and r["model"] == model and r["auc_eligible_both_classes"]]
            summaries.append({"event": event, "model": model, "samples": len(table), "station_groups": len(grouped),
                              "auc_eligible_groups": len(eligible), "pooled_auc": pooled,
                              "within_station_pair_weighted_auc": w[0] / w[1] if w[1] else None,
                              "between_station_pair_weighted_auc": b[0] / b[1] if b[1] else None,
                              "within_station_pair_fraction": w[1] / total_pairs,
                              "between_station_pair_fraction": b[1] / total_pairs,
                              "within_station_macro_auc": float(np.mean([r["auc"] for r in eligible])) if eligible else None,
                              "groups_auc_above_half": sum(r["auc"] > .5 for r in eligible),
                              "groups_auc_below_half": sum(r["auc"] < .5 for r in eligible),
                              "decomposition_reconciled": True})
    write_csv(output / "station_metrics.csv", all_groups)
    write_csv(output / "station_pair_auc.csv", pairs)
    write_csv(output / "station_auc_summary.csv", summaries)
    write_json(output / "station_analysis.json", {"status": "complete", "source_predictions_sha256": inputs,
                                                  "new_model_inference": False, "partition": "development", "summary": summaries})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, default=ROOT / "results/cross_event_frozen_20260915")
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "Dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cross_event_diagnostics_20260915")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(station_analysis(args.source_output, args.dataset_root, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
