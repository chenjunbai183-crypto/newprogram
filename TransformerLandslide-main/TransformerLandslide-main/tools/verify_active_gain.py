"""Independent audit of query exposure, costs, spatial splits, decisions and scores.

Does not import the new acquisition, oracle, or scoring code. Final forests are
reloaded, not independently retrained. Ensemble actions are recomputed directly.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score,
                             accuracy_score, f1_score, precision_score, recall_score,
                             balanced_accuracy_score, confusion_matrix)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as source:
        return {k:source[k].copy() for k in source.files}


def plain_mean_mask(mu, groups, profile, threshold):
    """Independent closed form of the ORIGINAL unbounded mean planner."""
    mask = np.zeros(len(mu), bool)
    for group in np.unique(groups):
        candidate = (groups == group) & (mu > threshold)
        if np.sum(mu[candidate]-threshold) > threshold/profile["row_ms"]*profile["setup_ms"][group]:
            mask |= candidate
    return mask


def shared_cost(rows, groups, profile):
    return len(groups[rows])*profile["row_ms"] + sum(profile["setup_ms"][g] for g in np.unique(groups[rows]))


def check_spatial(train, test, blocks, xy):
    assert not np.intersect1d(train, test).size
    assert not np.intersect1d(blocks[train], blocks[test]).size
    for cell in np.unique(np.floor(xy[test]/10000).astype(int), axis=0):
        lo, hi = cell*10000, (cell+1)*10000
        offset = np.maximum(np.maximum(lo-xy[train], xy[train]-hi), 0)
        assert (np.linalg.norm(offset, axis=1) > 1000).all(), "Buffer violation"


def verify(out):
    out = Path(out)
    config, manifest = read(out/"resolved_config.json"), read(out/"manifest.json")
    records = read(out/"fold_records.json")
    for kind in ("input_sha256", "code_sha256"):
        for name, digest in manifest[kind].items():
            assert sha256(Path(name).read_bytes()).hexdigest() == digest, f"Changed source {name}"
    checked_queries = checked_decisions = checked_outputs = checked_splits = 0
    base = read(ROOT/config["baseline_config_path"])
    for event in config["regions"]:
        online = archive(out/event/"online_inputs.npz")
        profile = read(out/event/"cost_profile.json")
        # Auditor access occurs AFTER all predictions are frozen.
        student = archive(ROOT/base["student_runs"]/event/"spatial_evaluation_predictions.npz")
        expert = archive(ROOT/base["expert_runs"]/event/"spatial_evaluation_predictions.npz")
        np.testing.assert_array_equal(student["sample_ids"], online["sample_ids"])
        np.testing.assert_array_equal(expert["sample_ids"], online["sample_ids"])
        seen = []
        for fold in config["fold_ids"]:
            folder = out/event/f"fold_{fold}"
            split = archive(folder/"split.npz")
            tr, te, buf = (split[k] for k in ("train_positions", "test_positions", "buffer_positions"))
            np.testing.assert_array_equal(np.sort(np.r_[tr, te, buf]), np.arange(len(online["student"])))
            check_spatial(tr, te, online["blocks"], online["xy"])
            checked_splits += 1
            seen.extend(te)
            reference = archive(folder/"offline_evaluation.npz")
            np.testing.assert_array_equal(reference["positions"], te)
            np.testing.assert_array_equal(reference["labels"], student["labels"][te])
            initial_sets = {}
            groups = online["groups"][tr]
            for record in (r for r in records if r["event"] == event and r["fold"] == fold):
                path = Path(record["output_path"])
                current = path.parent
                output, plan = archive(path), archive(current/"pre_call_plan.npz")
                assert sha256(path.read_bytes()).hexdigest() == record["output_sha256"]
                assert sha256((current/"pre_call_plan.npz").read_bytes()).hexdigest() == record["plan_sha256"]
                observations = archive(current/"observed_training.npz")
                queried = np.empty(0, int)
                for round_record in record["rounds"]:
                    qpath = current/round_record["query_path"]
                    assert sha256(qpath.read_bytes()).hexdigest() == round_record["query_sha256"]
                    query = archive(qpath)
                    rows = query["selected_local_positions"]
                    assert rows.dtype.kind in "iu" and len(rows) == len(np.unique(rows))
                    assert (rows >= 0).all() and (rows < len(tr)).all()
                    assert not np.intersect1d(queried, rows).size
                    np.testing.assert_array_equal(query["queried_before"], queried)
                    np.testing.assert_array_equal(query["selected_positions"], tr[rows])
                    if round_record["round"] == 0 and record["method"] != "full":
                        key = record["budget"], record["seed"]
                        if key in initial_sets:
                            np.testing.assert_array_equal(rows, initial_sets[key])
                        initial_sets[key] = rows
                    if round_record["round"] > 0:
                        assert round_record["ensemble_fit_rows"] == (0 if record["method"] in ("random", "spatial_random") else len(queried))
                        if record["method"] in ("decision_shared_spatial", "spatial_random"):
                            assert np.unique(online["blocks"][tr[rows]], return_counts=True)[1].max() <= config["spatial_cap"]
                        if record["method"] == "decision_shared_spatial":
                            values = archive(current/f"decision_{round_record['round']:03d}.npz")
                            actions = np.array([plain_mean_mask(v, groups, profile, config["minimum_brier_gain"])
                                                for v in values["forecasts"]])
                            q = actions.mean(axis=0)
                            np.testing.assert_array_equal(values["q"], q)
                            np.testing.assert_array_equal(values["instability"], 4*q*(1-q))
                            expected = np.ones(len(rows)) if round_record["zero_information_fallback"] else values["instability"][rows]
                            np.testing.assert_array_equal(round_record["selected_utility"], expected)
                            checked_decisions += 1
                    queried = np.sort(np.r_[queried, rows])
                    actual_cost = shared_cost(queried, groups, profile)
                    assert actual_cost <= record["budget_ms"]+1e-8
                    np.testing.assert_allclose(actual_cost, round_record["cumulative_profile_ms"], rtol=1e-12)
                    checked_queries += 1
                np.testing.assert_array_equal(observations["local_positions"], queried)
                np.testing.assert_array_equal(observations["positions"], tr[queried])
                selected = tr[queried]
                y = student["labels"][selected].astype(float)
                s = online["student"][selected].astype(float)
                e = expert["probabilities"][selected].astype(float)
                np.testing.assert_array_equal(observations["observed_gain"], (y-s)**2-(y-e)**2)
                np.testing.assert_allclose(record["profile_cost_ms"], shared_cost(queried, groups, profile), rtol=1e-12)
                np.testing.assert_array_equal(output["positions"], te)
                np.testing.assert_array_equal(output["called"], plan["called"])
                called = output["called"]
                assert np.isnan(output["expert"][~called]).all()
                np.testing.assert_array_equal(output["final"][~called], online["student"][te][~called])
                np.testing.assert_array_equal(output["final"][called], expert["probabilities"][te][called])
                if len(queried):
                    forest = joblib.load(current/"gain_mean.joblib")
                    mu = forest.predict(online["features"][te])
                    np.testing.assert_array_equal(mu, output["gains"])
                    np.testing.assert_array_equal(called, plain_mean_mask(mu, online["groups"][te], profile, config["minimum_brier_gain"]))
                    assert forest.get_params() | config["gain_model"] == forest.get_params()
                else:
                    assert record["status"] == "infeasible_first_group_activation" and not called.any()
                    assert record["budget_ms"] < min(profile["setup_ms"][g] for g in np.unique(groups))+profile["row_ms"]
                if record["method"] == "full":
                    old = archive(ROOT/config["baseline_output_dir"]/event/f"fold_{fold}"/"pre_call_plan.npz")
                    np.testing.assert_array_equal(output["gains"], old["gains"])
                    np.testing.assert_array_equal(np.flatnonzero(called), old["selected_local_positions"])
                labels, p = reference["labels"], output["final"]
                binary = p > .5
                tn, fp, fn, tp = confusion_matrix(labels, binary, labels=[0,1]).ravel()
                metrics = dict(auc=roc_auc_score(labels, p), ap=average_precision_score(labels, p),
                    brier=brier_score_loss(labels, p), accuracy=accuracy_score(labels, binary),
                    f1=f1_score(labels, binary, zero_division=0), precision=precision_score(labels,binary,zero_division=0),
                    recall=recall_score(labels,binary,zero_division=0), balanced_accuracy=balanced_accuracy_score(labels,binary),
                    fpr=fp/(fp+tn), deployment_expert_proxy_ms=shared_cost(called, online["groups"][te], profile))
                for key, value in metrics.items():
                    # Repository metric names are inspected instead of assuming aliases.
                    if key in record:
                        np.testing.assert_allclose(record[key], value, atol=1e-12, rtol=1e-12)
                checked_outputs += 1
        assert len(seen) == len(np.unique(seen))
        if len(config["fold_ids"]) == 4:
            np.testing.assert_array_equal(np.sort(seen), np.arange(len(online["student"])))
    return dict(passed=True, checked_outputs=checked_outputs, checked_query_batches=checked_queries,
        checked_decision_ensembles=checked_decisions, checked_spatial_splits=checked_splits,
        query_budget_and_targets_verified=True, common_seed_verified=True,
        final_forests_reloaded=True, original_full_router_exact=True,
        mean_planner_independently_recomputed=True, unchanged_source_hashes=True,
        final_holdout_access=False, outer_labels_excluded_from_acquisition=True,
        scope="Logical selected-only oracle boundary; does not prove physical NPZ row isolation or independently refit ensembles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    print(json.dumps(verify(parser.parse_args().output), ensure_ascii=False, indent=2))
