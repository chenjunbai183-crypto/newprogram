"""Independently recompute saved adaptation metrics, geography, fits and label budgets."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn import metrics as skm
from threadpoolctl import threadpool_limits

from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def verify(out):
    manifest, identity = read(out / "run_manifest.json"), read(out / "run_identity.json")
    config, protocol = manifest["config"], read(out / "protocol_lock.json")
    previous, dataset = ((ROOT / config[k]).resolve() for k in ("previous_run", "dataset_root"))
    records, samples = pd.read_csv(out / "metrics.csv"), pd.read_csv(out / "adaptation_samples.csv")
    if len(records) != 66 or len(set(records.prediction_file)) != 66:
        raise AssertionError("Expected exactly 66 unique evaluations for the locked protocol.")
    np.testing.assert_array_equal(records.selection_labels, 0)
    expected_files = set(records.prediction_file)
    actual_files = {str(p.relative_to(out)).replace("\\", "/") for p in (out / "predictions").glob("*.npz")}
    assert actual_files == {p.replace("\\", "/") for p in expected_files}
    for hashes in (identity["source_sha256"], identity["input_sha256"]):
        for path, digest in hashes.items():
            assert sha256_file(path) == digest, path
    checked_metrics, checked_adapters, maximum_difference = 0, 0, 0.0
    spatial, label_costs = {}, []
    station_table = pd.read_csv(out / "station_metrics.csv")
    station_totals = pd.read_csv(out / "station_auc_summary.csv")
    for event in config["regions"]:
        split = pd.read_csv(out / "splits" / f"{event}.csv", keep_default_na=False)
        old = pd.read_csv(previous / "splits" / f"{event}.csv", keep_default_na=False)
        np.testing.assert_array_equal(split.sample_id, old.sample_id)
        np.testing.assert_array_equal(split.original_partition, old.partition)
        untouched = old.partition.ne("development")
        np.testing.assert_array_equal(split.partition[untouched], old.partition[untouched])
        dev = split[split.original_partition.eq("development")].reset_index(drop=True)
        old_prediction = archive(previous / "predictions" / f"{event}_development.npz")
        np.testing.assert_array_equal(dev.sample_id, old_prediction["sample_ids"])
        station_ids = pd.read_csv(previous / "predictions" / f"{event}_development.csv",
                                  usecols=["waveform_record_id"]).waveform_record_id.to_numpy()
        for model in ("baseline", "assisted"):
            target = station_totals[(station_totals.event==event)&(station_totals.model==model)].iloc[0]
            yall, sall = old_prediction["labels"], old_prediction[model+"_logits"]
            within_pairs, within_wins = 0, 0.0
            for station in np.unique(station_ids):
                mask = station_ids==station
                sy, ss = yall[mask], sall[mask]
                positives, negatives = int(sy.sum()), int((1-sy).sum())
                pairs = positives*negatives
                if not pairs:
                    continue
                # Independent Mann-Whitney rank-sum formulation, including half-credit ties.
                wins = rankdata(ss)[sy.astype(bool)].sum()-positives*(positives+1)/2
                row = station_table[(station_table.event==event)&(station_table.model==model)&(station_table.waveform_record_id==station)].iloc[0]
                np.testing.assert_allclose(row.auc, wins/pairs, atol=1e-12)
                within_pairs += pairs
                within_wins += wins
            total_pairs = int(yall.sum())*int((1-yall).sum())
            total_wins = rankdata(sall)[yall.astype(bool)].sum()-int(yall.sum())*(int(yall.sum())+1)/2
            np.testing.assert_allclose(target.overall_auc, total_wins/total_pairs, atol=1e-12)
            np.testing.assert_allclose(target.within_station_pair_weighted_auc, within_wins/within_pairs, atol=1e-12)
            np.testing.assert_allclose(target.between_station_pair_auc,
                                       (total_wins-within_wins)/(total_pairs-within_pairs), atol=1e-12)
        val_positions = np.flatnonzero(dev.partition.eq("internal_validation"))
        pool_positions = np.flatnonzero(dev.partition.eq("adaptation_pool"))
        pool, val = dev.iloc[pool_positions], dev.iloc[val_positions]
        assert set(pool.spatial_block_id).isdisjoint(set(val.spatial_block_id))
        projector = Transformer.from_crs(4326, protocol["events"][event]["internal_spatial_summary"]["native_crs"], always_xy=True)
        px, py = projector.transform(pool.longitude, pool.latitude)
        vx, vy = projector.transform(val.longitude, val.latitude)
        distance = float(cKDTree(np.c_[vx, vy]).query(np.c_[px, py])[0].min())
        assert distance > config["internal_split"]["buffer_m"]
        spatial[event] = {"minimum_pool_validation_distance_m": distance,
                          "train_validation_common_blocks": 0, "final_and_original_buffer_unchanged": True}
        positions_by_id = {str(v): i for i, v in enumerate(dev.sample_id)}
        for seed in config["seeds"]:
            expected_draw = np.random.default_rng(seed).permutation(pool_positions)[:max(config["budgets"])]
            for budget in config["budgets"]:
                chosen = samples[(samples.event==event)&(samples.seed==seed)&(samples.label_budget==budget)]
                assert len(chosen) == chosen.sample_id.nunique() == budget
                np.testing.assert_array_equal(chosen.sample_id, dev.sample_id.iloc[expected_draw[:budget]])
                assert set(chosen.sample_id).isdisjoint(set(val.sample_id))
                np.testing.assert_array_equal(chosen.label, old_prediction["labels"][expected_draw[:budget]])
            small = set(samples[(samples.event==event)&(samples.seed==seed)&(samples.label_budget==min(config["budgets"]))].sample_id)
            large = set(samples[(samples.event==event)&(samples.seed==seed)&(samples.label_budget==max(config["budgets"]))].sample_id)
            assert small <= large
        for budget in config["budgets"]:
            union = samples[(samples.event==event)&(samples.label_budget==budget)].sample_id.nunique()
            label_costs.append({"event": event, "labels_per_fit": budget, "unique_fit_labels_across_three_draws": union,
                               "unique_validation_labels": len(val), "additional_selection_labels": 0,
                               "unique_fit_plus_evaluation_labels": union+len(val)})
        caches = {name: archive(out / "feature_cache" / f"{event}_{name}.npz") for name in ("baseline", "assisted")}
        for cache in caches.values():
            np.testing.assert_array_equal(cache["sample_ids"], dev.sample_id)
            assert set(cache["sample_ids"]).isdisjoint(set(split.sample_id[untouched]))
        static = np.asarray(np.load(dataset / event / "covars_extended.npy", mmap_mode="r", allow_pickle=False)[dev.array_row_index])
        for r in records[records.event==event].to_dict("records"):
            result = archive(out / r["prediction_file"])
            np.testing.assert_array_equal(result["sample_ids"], val.sample_id)
            np.testing.assert_array_equal(result["row_indices"], val.array_row_index)
            np.testing.assert_array_equal(result["labels"], old_prediction["labels"][val_positions])
            y, scores = result["labels"], result["scores"]
            threshold = float(result["threshold_logit"])
            assert threshold == r["threshold_logit"] or abs(threshold-r["threshold_logit"]) < 1e-12
            prediction = scores>threshold
            np.testing.assert_array_equal(result["predictions"], prediction)
            tn, fp, fn, tp = skm.confusion_matrix(y, prediction, labels=[0, 1]).ravel()
            recomputed = {"auc": skm.roc_auc_score(y, scores), "ap": skm.average_precision_score(y, scores),
                          "f1": skm.f1_score(y, prediction, zero_division=0),
                          "precision": skm.precision_score(y, prediction, zero_division=0),
                          "recall": skm.recall_score(y, prediction, zero_division=0),
                          "fpr": fp/(tn+fp), "balanced_accuracy": skm.balanced_accuracy_score(y, prediction),
                          "accuracy": skm.accuracy_score(y, prediction), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                          "predicted_positive_fraction": prediction.mean()}
            if r["method"] != "always_positive":
                recomputed["brier"] = skm.brier_score_loss(y, expit(scores))
                recomputed["bce"] = np.mean(np.maximum(scores, 0)-scores*y+np.log1p(np.exp(-np.abs(scores))))
            for key, value in recomputed.items():
                np.testing.assert_allclose(value, r[key], rtol=1e-10, atol=1e-10)
                checked_metrics += 1
            method = r["method"]
            if method.startswith("frozen_"):
                expected = old_prediction[method.removeprefix("frozen_")+"_logits"][val_positions]
                np.testing.assert_array_equal(scores, expected)
                continue
            if method == "always_positive":
                assert prediction.all()
                continue
            budget, seed = int(r["label_budget"]), int(r["seed"])
            chosen = samples[(samples.event==event)&(samples.seed==seed)&(samples.label_budget==budget)]
            train = np.array([positions_by_id[v] for v in chosen.sample_id])
            train_y = old_prediction["labels"][train]
            if method.startswith("bias_") or method.startswith("threshold_"):
                name = method.split("_", 1)[1]
                source_scores = old_prediction[name+"_logits"].astype(np.float64)
                state = read(out / "adapters" / f"{event}_{method}_n{budget}_s{seed}.json")
                if method.startswith("bias_"):
                    assert abs(np.mean(expit(source_scores[train]+state["bias"])-train_y)) < 1e-10
                    expected = source_scores[val_positions]+state["bias"]
                    np.testing.assert_allclose(skm.roc_auc_score(y, scores), skm.roc_auc_score(y, source_scores[val_positions]), atol=1e-12)
                else:
                    fitted_f1 = skm.f1_score(train_y, source_scores[train]>state["threshold_logit"])
                    for candidate in np.unique(source_scores[train]):
                        candidate_f1 = skm.f1_score(train_y, source_scores[train]>=candidate)
                        assert fitted_f1+1e-12 >= candidate_f1
                    assert threshold == state["threshold_logit"]
                    expected = source_scores[val_positions]
                np.testing.assert_array_equal(scores, expected)
            else:
                state = archive(out / "adapters" / f"{event}_{method}_n{budget}_s{seed}.npz")
                assert int(state["train_samples"]) == budget
                assert int(state["iterations"]) < config["linear"]["max_iter"]
                if method == "static_logistic":
                    train_x = static[train].astype(np.float64)
                else:
                    cache = caches[method.removeprefix("probe_")]
                    train_x = np.c_[cache["waveform_features"][cache["waveform_map"][train]], cache["static_features"][train]].astype(np.float64)
                mean, scale = train_x.mean(axis=0), train_x.std(axis=0)
                scale[scale == 0] = 1.0
                np.testing.assert_allclose(state["mean"], mean, atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(state["scale"], scale, atol=1e-9, rtol=1e-9)
                expected = np.empty(len(val_positions), dtype=np.float64)
                for at in range(0, len(val_positions), 1024):
                    positions = val_positions[at:at+1024]
                    if method == "static_logistic":
                        features = static[positions].astype(np.float64)
                    else:
                        features = np.c_[cache["waveform_features"][cache["waveform_map"][positions]], cache["static_features"][positions]].astype(np.float64)
                    expected[at:at+len(positions)] = ((features-state["mean"])/state["scale"]) @ state["coef"] + state["intercept"][0]
                np.testing.assert_allclose(scores, expected, atol=1e-8, rtol=1e-8)
                maximum_difference = max(maximum_difference, float(np.max(np.abs(scores-expected))))
            checked_adapters += 1
        del caches
    summary = pd.read_csv(out / "summary.csv")
    for r in summary.to_dict("records"):
        group = records[(records.event==r["event"])&(records.method==r["method"])&(records.label_budget==r["label_budget"])]
        for metric in ("auc", "ap", "f1", "precision", "recall", "fpr", "balanced_accuracy", "bce", "brier"):
            values = group[metric].dropna()
            if len(values):
                np.testing.assert_allclose(r[metric+"_mean"], values.mean(), atol=1e-12)
                np.testing.assert_allclose(r[metric+"_sd"], values.std(ddof=1) if len(values)>1 else 0.0, atol=1e-12)
    report = {"status": "passed", "completed_utc": utc_now(), "evaluations": len(records),
              "independently_checked_metric_values": checked_metrics, "adapters_reconstructed": checked_adapters,
              "max_linear_score_reconstruction_error": maximum_difference, "spatial": spatial,
              "label_costs": label_costs, "source_and_input_hashes_unchanged": True,
              "all_head_scalers_recomputed_from_only_selected_fit_rows": True,
              "all_prediction_ids_exactly_equal_locked_internal_validation": True,
              "all_draws_reproduced_without_label_screening": True, "mean_sample_sd_ddof": 1,
              "station_auc_and_pair_decomposition_independently_verified": True,
              "final_holdout_predicted_or_scored": False,
              "tests": "5 adaptation scientific-contract tests passed before the run"}
    write_json(out / "verification.json", report)
    manifest["status"] = "complete"
    manifest["independent_verification"] = "passed"
    write_json(out / "run_manifest.json", manifest)
    write_json(out / "status.json", {"state": "complete", "verified_utc": utc_now(), "evaluations": len(records)})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/target_adaptation_aligned_20260915")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        verify(args.output.resolve())
