"""Independent audit before label release; independent metrics after release."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from src.active_gain import ProfilingCost
from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file
from src.one_shot_gain import select_profile
from run_final_holdout_gain import read, archive, unchanged


def predictions(out):
    assert not (out / "label_access.json").exists(), "Fit reproduction must precede final label access"
    protocol = read(out / "protocol_lock.json")
    cfg, base = protocol["config"], protocol["baseline"]
    unchanged(protocol["input_sha256"])
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    trials = read(out / "prepared_trials.json")
    audit = []
    for event in cfg["regions"]:
        dest = out / event
        pool, cheap = archive(dest / "gain_pool.npz"), archive(dest / "final_cheap_inputs.npz")
        split = pd.read_csv(ROOT / base["spatial_reference"] / "splits" / f"{event}.csv").set_index("array_row_index")
        assert split.loc[cheap["row_indices"]].partition.eq("final_holdout").all()
        assert split.loc[pool["row_indices"]].partition.eq("internal_validation").all()
        assert not np.intersect1d(pool["row_indices"], cheap["row_indices"]).size
        np.testing.assert_array_equal(cheap["feature_names"], pool["feature_names"])
        policy = read(dest / "cost_policy.json")
        profile = policy["profile"]
        for group in policy["added_groups"]:
            assert profile["setup_ms"][group] == np.median(list(policy["development_setup_ms"].values()))
        cost = ProfilingCost(profile["row_ms"], profile["setup_ms"])
        run = ROOT / cfg["retrained_run"]
        with np.load(run / "base_student/runs" / event / "spatial_evaluation_predictions.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["row_indices"], pool["row_indices"])
            dev_y, dev_s = f["labels"].astype(float), f["probabilities"].astype(float)
        with np.load(run / "base_expert/runs" / event / "spatial_evaluation_predictions.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["row_indices"], pool["row_indices"])
            dev_e = f["probabilities"].astype(float)
        full_e = archive(dest / "full_expert_output.npz")["probabilities"]
        for r in [r for r in trials if r["event"] == event]:
            folder = Path(r["path"])
            query, targets = archive(folder / "query.npz"), archive(folder / "training_targets.npz")
            q = query["positions"]
            plan, output = archive(folder / "pre_call_plan.npz"), archive(folder / "output.npz")
            np.testing.assert_array_equal(query["row_indices"], pool["row_indices"][q])
            np.testing.assert_array_equal(query["sample_ids"], pool["sample_ids"][q])
            full_cost = len(pool["groups"])*cost.row_ms + sum(cost.setup_ms[str(g)] for g in np.unique(pool["groups"]))
            q_cost = len(q)*cost.row_ms + sum(cost.setup_ms[str(g)] for g in np.unique(pool["groups"][q]))
            assert q_cost <= r["budget"]*full_cost + 1e-8
            np.testing.assert_allclose(q_cost/full_cost, r["actual_profile_fraction"], atol=1e-14, rtol=0)
            repeat_selection = select_profile(pool["features"], pool["groups"], pool["blocks"], cost,
                r["budget"]*full_cost, r["seed"], r["method"], cfg["selection"])
            np.testing.assert_array_equal(repeat_selection.rows, q)
            target = (dev_y[q]-dev_s[q])**2 - (dev_y[q]-dev_e[q])**2
            np.testing.assert_array_equal(target, targets["observed_gain"])
            expected_call = np.zeros(len(cheap["groups"]), dtype=bool)
            if len(q):
                # Audit refitting uses development labels only, before final labels
                # are released, and never replaces any frozen deployed model.
                refit = ExtraTreesRegressor(**base["gain_model"]).fit(pool["features"][q], target)
                np.testing.assert_array_equal(refit.predict(cheap["features"]), plan["gains"])
                original = joblib.load(folder / "gain_mean.joblib")
                np.testing.assert_array_equal(original.predict(cheap["features"]), plan["gains"])
                # Independent closed-form reconstruction for the unbounded mean
                # planner: positive row surplus must pay each cold group setup.
                lam = .01 / cost.row_ms
                for group in np.unique(cheap["groups"]):
                    candidate = (cheap["groups"] == group) & (plan["gains"] > .01)
                    n = int(candidate.sum())
                    if n and plan["gains"][candidate].sum() > lam*(n*cost.row_ms+cost.setup_ms[str(group)]):
                        expected_call[candidate] = True
            np.testing.assert_array_equal(expected_call, plan["called"])
            np.testing.assert_array_equal(output["called"], expected_call)
            np.testing.assert_array_equal(output["row_indices"], cheap["row_indices"])
            np.testing.assert_array_equal(output["final"][~expected_call], cheap["student"][~expected_call])
            np.testing.assert_allclose(output["final"][expected_call], full_e[expected_call], atol=3e-6, rtol=2e-5)
            assert np.isfinite(output["final"]).all() and ((output["final"] >= 0) & (output["final"] <= 1)).all()
        audit.append(dict(event=event, verified_trials=sum(r["event"] == event for r in trials),
            n_final=len(cheap["row_indices"]), selection_exact=True, gain_models_reproduced_from_dev_only=True,
            independent_shared_cost_decisions_exact=True, no_final_label_access=True))
        print(f"[{event}] independent selection, fitting, spatial separation and routing audit passed", flush=True)
    unchanged(protocol["input_sha256"])
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    write_json(out / "pre_score_verification.json", dict(completed_utc=utc_now(), status="verified",
        script_sha256=sha256_file(__file__), events=audit, final_labels_accessed=False))


def scores(out):
    assert read(out / "pre_score_verification.json")["status"] == "verified"
    protocol = read(out / "protocol_lock.json")
    unchanged(protocol["input_sha256"])
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    rows, summary = read(out / "metrics_by_seed.json"), read(out / "summary.json")
    prepared = read(out / "prepared_trials.json")
    for event in protocol["config"]["regions"]:
        cheap = archive(out / event / "final_cheap_inputs.npz")
        labels = archive(out / event / "final_labels_for_scoring.npz")
        np.testing.assert_array_equal(labels["row_indices"], cheap["row_indices"])
        y = labels["labels"]
        for row in [r for r in rows if r["event"] == event]:
            if row["method"] == "student":
                p = cheap["student"]
            elif row["method"] == "full_expert":
                p = archive(out / event / "full_expert_output.npz")["probabilities"]
            else:
                trial = next(r for r in prepared if all(r[k] == row[k] for k in ("event", "method", "budget", "seed")))
                p = archive(Path(trial["path"]) / "output.npz")["final"]
            # Match the experiment's explicit float64 loss arithmetic, including
            # the float32 student/expert endpoint archives.
            p = np.asarray(p, dtype=np.float64)
            independent = dict(auc=float(metrics.roc_auc_score(y, p)), brier=float(metrics.brier_score_loss(y, p)),
                ap=float(metrics.average_precision_score(y, p)), f1=float(metrics.f1_score(y, p > .5, zero_division=0)),
                binary_accuracy=float(metrics.accuracy_score(y, p > .5)))
            for key, value in independent.items():
                np.testing.assert_allclose(value, row[key], atol=1e-12, rtol=0)
            full = next(r for r in rows if r["event"] == event and r["method"] == "full")
            student = next(r for r in rows if r["event"] == event and r["method"] == "student")
            if row["method"] not in ("student", "full_expert"):
                diff = student["brier"]-full["brier"]
                if diff > 1e-12:
                    np.testing.assert_allclose((student["brier"]-row["brier"])/diff, row["brier_improvement_retained"], atol=1e-12, rtol=0)
                else:
                    assert row["brier_improvement_retained"] is None
        for s in [s for s in summary if s["event"] == event]:
            same = [r for r in rows if r["event"] == event and r["method"] == s["method"] and r["budget"] == s["budget"]]
            assert len(same) == s["n_seeds"]
            for key in ("auc", "ap", "brier", "f1", "call_rate", "brier_improvement_retained"):
                values = [r[key] for r in same]
                if all(v is not None for v in values):
                    np.testing.assert_allclose(np.mean(values), s[key+"_mean"], atol=1e-12, rtol=0)
                    if len(values) > 1:
                        np.testing.assert_allclose(np.std(values, ddof=1), s[key+"_sd"], atol=1e-12, rtol=0)
        print(f"[{event}] independent final metrics and three-query-seed aggregation passed", flush=True)
    write_json(out / "metric_verification.json", dict(completed_utc=utc_now(), status="verified", records=len(rows),
        script_sha256=sha256_file(__file__), raw_metrics_recomputed=True, retention_denominators_checked=True,
        three_query_seeds_ddof_one=True, no_fitting_after_final_label_access=True, frozen_predictions_unchanged=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="results/final_holdout_gain_20260921/run01")
    p.add_argument("--stage", required=True, choices=("predictions", "scores"))
    a = p.parse_args()
    with threadpool_limits(limits=2):
        {"predictions": predictions, "scores": scores}[a.stage]((ROOT / a.output).resolve())
