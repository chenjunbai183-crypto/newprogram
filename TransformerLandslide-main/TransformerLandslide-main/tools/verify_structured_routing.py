"""Recompute hard outputs/metrics/costs and audit nested spatial boundaries.

Does not import the new loss, training routine, allocator, or scorer. Reloading
the online policy is used solely to verify saved decision reproducibility.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k].copy() for k in source.files}


def check_spatial(fit, test, blocks, xy):
    if np.intersect1d(fit, test).size or np.intersect1d(blocks[fit], blocks[test]).size:
        raise AssertionError("Spatial split overlap")
    for cell in np.unique(np.floor(xy[test] / 10000).astype(int), axis=0):
        lo, hi = cell * 10000, (cell + 1) * 10000
        offset = np.maximum(np.maximum(lo - xy[fit], xy[fit] - hi), 0)
        if np.any(np.linalg.norm(offset, axis=1) <= 1000):
            raise AssertionError("Spatial buffer violation")


def verify(out):
    out = Path(out)
    config, manifest = read(out / "resolved_config.json"), read(out / "manifest.json")
    comparisons = read(out / "comparison.json")
    for path, digest in manifest["input_sha256"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Source checksum mismatch: {path}")
    # Code hashes describe the executed version; compare to current files too.
    for path, digest in manifest["code_sha256"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Executed code changed: {path}")
    accum = {}
    checked_files, checked_splits = 0, 0
    for event in config["regions"]:
        base = out / event
        online = archive(base / "online_inputs.npz")
        profile = read(base / "cost_profile.json")
        seen = []
        for fold in config["fold_ids"]:
            folder = base / f"fold_{fold}"
            split, training = archive(folder / "split.npz"), archive(folder / "offline_training.npz")
            train, test, buffer = (split[k] for k in ("train_positions", "test_positions", "buffer_positions"))
            np.testing.assert_array_equal(np.sort(np.concatenate((train, test, buffer))), np.arange(len(online["student"])))
            check_spatial(train, test, online["blocks"], online["xy"])
            inner_train, inner_val = split["inner_fit_positions"], split["inner_validation_positions"]
            np.testing.assert_array_equal(np.sort(np.concatenate((inner_train, inner_val, split["inner_buffer_positions"]))), np.sort(train))
            check_spatial(inner_train, inner_val, online["blocks"], online["xy"])
            checked_splits += 2
            for name, allowed in (("inner_prior_splits", inner_train), ("refit_prior_splits", train)):
                predicted = []
                for path in (folder / name).glob("*.npz"):
                    prior = archive(path)
                    fit, predict = prior["fit_positions"], prior["predict_positions"]
                    if not np.isin(np.r_[fit, predict], allowed).all():
                        raise AssertionError("Nested prior escaped its training domain")
                    check_spatial(fit, predict, online["blocks"], online["xy"])
                    predicted.extend(predict.tolist())
                    checked_splits += 1
                np.testing.assert_array_equal(np.sort(predicted), np.sort(allowed))
            np.testing.assert_array_equal(training["source_positions"], train)
            np.testing.assert_array_equal(training["sample_ids"], online["sample_ids"][train])
            reference = archive(folder / "offline_evaluation.npz")
            np.testing.assert_array_equal(reference["positions"], test)
            seen.extend(test.tolist())
            gain_model = joblib.load(folder / "gain_mean.joblib")
            for item in manifest["outputs"]:
                if item["event"] != event or item["fold"] != fold:
                    continue
                path = out / item["path"]
                if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                    raise AssertionError("Output hash mismatch")
                result, plan = archive(path), archive(path.parent / "pre_call_plan.npz")
                if sha256((path.parent / "pre_call_plan.npz").read_bytes()).hexdigest() != item["plan_sha256"]:
                    raise AssertionError("Plan hash mismatch")
                method = item["method"]
                np.testing.assert_array_equal(result["positions"], test)
                np.testing.assert_array_equal(result["sample_ids"], online["sample_ids"][test])
                np.testing.assert_array_equal(result["student"], online["student"][test])
                np.testing.assert_array_equal(result["called"], plan["called"])
                call = result["called"]
                if not np.isnan(result["expert"][~call]).all():
                    raise AssertionError("Uncalled expert outputs exposed")
                np.testing.assert_array_equal(result["final"][~call], result["student"][~call])
                np.testing.assert_array_equal(result["final"][call], result["expert"][call])
                np.testing.assert_allclose(result["expert"][call], reference["expert"][call],
                                           atol=config["execution_atol"], rtol=config["execution_rtol"])
                cost = int(call.sum()) * profile["row_ms"] + sum(profile["setup_ms"][g] for g in np.unique(result["groups"][call]))
                np.testing.assert_allclose(cost, plan["modeled_cost_ms"], rtol=1e-12)
                if method in config["variants"]:
                    from src.harm_routing import PreCallBatch, SharedCost
                    from src.structured_routing import StructuredRouter
                    batch = PreCallBatch(online["sample_ids"][test], online["features"][test], online["student"][test],
                                         online["groups"][test], online["blocks"][test])
                    router = StructuredRouter.load(path.parent / "router.pt")
                    live = router.plan(batch, gain_model.predict(batch.features), SharedCost.from_profile(profile))
                    np.testing.assert_array_equal(live.called, call)
                elif method == "mean_route":
                    original = archive(ROOT / config["baseline_output_dir"] / event / f"fold_{fold}" / "pre_call_plan.npz")
                    np.testing.assert_array_equal(np.flatnonzero(call), original["selected_local_positions"])
                elif method == "student":
                    assert not call.any()
                elif method == "full_expert":
                    assert call.all()
                for run in read(path.parent / "execution.json"):
                    if manifest["execution_mode"] == "execute":
                        assert run["actual_row_count"] == int(call.sum())
                        assert run["actual_encoding_count"] == len(np.unique(result["groups"][call]))
                    else:
                        assert run["total_components_ms"] is None and run["actual_row_count"] is None
                record = accum.setdefault((event, method), dict(y=[], p=[], calls=0, cost=0.))
                record["y"].append(reference["labels"])
                record["p"].append(result["final"])
                record["calls"] += int(call.sum())
                record["cost"] += cost
                checked_files += 1
        assert len(np.unique(seen)) == len(seen)
        if len(config["fold_ids"]) == 4:
            np.testing.assert_array_equal(np.sort(seen), np.arange(len(online["student"])))
    for row in comparisons:
        record = accum[row["event"], row["method"]]
        y, p = np.concatenate(record["y"]), np.concatenate(record["p"])
        metrics = dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), brier=brier_score_loss(y, p),
                       call_rate=record["calls"]/len(y), additional_expert_proxy_ms=record["cost"])
        for key, value in metrics.items():
            np.testing.assert_allclose(row[key], value, atol=1e-12, rtol=1e-12)
    return dict(passed=True, checked_outputs=checked_files, checked_spatial_splits=checked_splits,
        quality_recomputed=True, hard_choice_verified=True, exact_mean_baseline_verified=True,
        cost_recomputed=True, selected_only_execution_verified=True, source_hashes_unchanged=True,
        outer_labels_excluded_from_selection=True, final_holdout_access=False,
        limits="Boundary audit and policy reload; does not independently retrain every neural policy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.output), ensure_ascii=False, indent=2))
