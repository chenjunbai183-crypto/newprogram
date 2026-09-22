"""Independent reconstruction of spatial folds, fitted means, calls, and metrics."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/original_student_gain_20260921")
    args = parser.parse_args()
    out = (ROOT/args.results).resolve()
    protocol = read(out/"protocol.json")
    config = protocol["config"]
    for path, digest in protocol["input_sha256"].items():
        assert sha256_file(path) == digest, path
    summaries = read(out/"comparison.json")
    verification = {}
    with threadpool_limits(limits=2):
        for event in config["regions"]:
            folder = out/event
            predictions, cheap = load(folder/"oof_predictions.npz"), load(folder/"cheap_features.npz")
            cost = read(folder/"cost_profile.json")
            original = load((ROOT/config["student_runs"])/event/"spatial_evaluation_predictions.npz")
            expert_original = load((ROOT/config["expert_runs"])/event/"spatial_evaluation_predictions.npz")
            y, s, e = predictions["labels"].astype(float), predictions["student"], predictions["expert_live"]
            np.testing.assert_array_equal(predictions["row_indices"], original["row_indices"])
            np.testing.assert_array_equal(predictions["sample_ids"], original["sample_ids"])
            np.testing.assert_array_equal(s, original["probabilities"])
            np.testing.assert_array_equal(y, original["labels"])
            np.testing.assert_allclose(e, expert_original["probabilities"], atol=3e-6, rtol=2e-5)
            np.testing.assert_array_equal(cheap["physical_parameters"], original["parameters"])
            assert cheap["feature_names"][12:14].tolist() == ["normalized_phi_rad", "normalized_c_over_t_kpa_per_m"]
            assert cheap["features"].shape == (len(y), 25)
            observed = (y-s)**2-(y-expert_original["probabilities"])**2
            covered = np.zeros(len(y), dtype=int)
            reconstructed = s.astype(float).copy()
            expected_called = np.zeros(len(y), dtype=bool)
            distances, importances = [], []
            for fold in range(config["spatial_folds"]):
                current = folder/f"fold_{fold}"
                split, plan = load(current/"split.npz"), load(current/"pre_call_plan.npz")
                train, test = split["train_positions"], split["test_positions"]
                assert not set(train) & set(test)
                assert not set(cheap["blocks"][train]) & set(cheap["blocks"][test])
                covered[test] += 1
                np.testing.assert_array_equal(predictions["fold_id"][test], np.repeat(fold, len(test)))
                np.testing.assert_array_equal(plan["test_positions"], test)
                for cell in np.unique(np.floor(cheap["xy"][test]/config["block_size_m"]), axis=0):
                    lo, hi = cell*config["block_size_m"], (cell+1)*config["block_size_m"]
                    offset = np.maximum(np.maximum(lo-cheap["xy"][train], cheap["xy"][train]-hi), 0)
                    minimum = float(np.linalg.norm(offset, axis=1).min())
                    assert minimum > config["buffer_m"]
                    distances.append(minimum)
                saved = joblib.load(current/"gain_mean.joblib")
                refitted = ExtraTreesRegressor(**config["gain_model"]).fit(cheap["features"][train], observed[train])
                # Independent training reconstruction proves that the saved model
                # uses only its declared other-fold labels with the fixed settings.
                gain = refitted.predict(cheap["features"][test])
                np.testing.assert_array_equal(gain, saved.predict(cheap["features"][test]))
                np.testing.assert_array_equal(gain, plan["gains"])
                np.testing.assert_array_equal(gain, predictions["gain_mean"][test])
                importances.append(saved.feature_importances_[12:14].tolist())
                # Independently solve the uncapped separable group-surplus rule.
                chosen = np.zeros(len(test), dtype=bool)
                groups = cheap["groups"][test]
                for group in np.unique(groups):
                    candidate = (groups == group) & (gain > config["minimum_brier_gain"])
                    surplus = (gain[candidate]-config["minimum_brier_gain"]).sum()
                    setup_penalty = cost["setup_ms"][str(group)]*config["minimum_brier_gain"]/cost["row_ms"]
                    if surplus > setup_penalty:
                        chosen |= candidate
                np.testing.assert_array_equal(np.flatnonzero(chosen), plan["selected_local_positions"])
                np.testing.assert_array_equal(test[chosen], plan["selected_positions"])
                selected = test[chosen]
                expected_called[selected] = True
                reconstructed[selected] = e[selected]
            np.testing.assert_array_equal(covered, np.ones(len(y), dtype=int))
            np.testing.assert_array_equal(expected_called, predictions["called"])
            np.testing.assert_allclose(reconstructed, predictions["routed"], atol=2e-6, rtol=2e-5)
            np.testing.assert_array_equal(predictions["routed"][~expected_called], s[~expected_called])
            for method, p in (("original_static_12_plus_2", s), ("gain_mean_routing_12_plus_2", predictions["routed"]), ("all_expert", e)):
                result = next(r for r in summaries if r["event"] == event and r["method"] == method)
                values = {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
                          "f1": f1_score(y, p>.5), "binary_accuracy": accuracy_score(y, p>.5),
                          "brier": np.mean((y-p)**2)}
                for key, value in values.items():
                    assert abs(value-result[key]) < 1e-12, (event, method, key)
                tn, fp, fn, tp = confusion_matrix(y, p>.5).ravel()
                assert (int(tn), int(fp), int(fn), int(tp)) == tuple(result[k] for k in ("tn", "fp", "fn", "tp"))
            assert (np.asarray(importances)>0).all(), "Both inverse inputs must participate in every gain forest."
            verification[event] = {"rows": len(y), "all_metrics_recomputed": True,
                "every_saved_gain_model_reconstructed_from_only_declared_train_fold": True,
                "calls_reconstructed_without_test_labels_or_expert_outputs": True,
                "whole_test_blocks_plus_buffer_excluded": True, "minimum_train_distance_to_test_rectangle_m": min(distances),
                "physical_parameter_importance_by_fold_phi_c_over_t": importances,
                "both_inverse_parameters_used_in_every_fold": True,
                "original_static_predictions_reused_exactly": True, "full_spatial_evaluation_coverage": True}
            print(event, "VERIFIED", len(y), "rows; gain folds, parameters, calls, metrics", flush=True)
    write_json(out/"independent_verification.json", {"created_utc": utc_now(), "status": "passed",
        "auditor_sha256": sha256_file(Path(__file__)), "events": verification,
        "input_hashes_match_locked_run": True})


if __name__ == "__main__":
    main()
