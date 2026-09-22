"""Independent artifact audit: no imports of the new allocator or scoring code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import metrics
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(a, b, tolerance=1e-10):
    if a is None or b is None:
        if a is not None or b is not None:
            raise AssertionError((a, b))
    elif not np.isfinite(a) or not np.isfinite(b) or abs(a - b) > tolerance:
        raise AssertionError((a, b, tolerance))


def scores(y, p):
    binary = p > .5
    tn, fp, fn, tp = metrics.confusion_matrix(y, binary, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(auc=float(metrics.roc_auc_score(y, p)) if both else None,
        ap=float(metrics.average_precision_score(y, p)) if np.any(y == 1) else None,
        f1=float(metrics.f1_score(y, binary, zero_division=0)),
        binary_accuracy=float(metrics.accuracy_score(y, binary)),
        balanced_accuracy=float(metrics.balanced_accuracy_score(y, binary)) if both else None,
        binary_io_u=float(metrics.jaccard_score(y, binary, zero_division=0)),
        precision=float(metrics.precision_score(y, binary, zero_division=0)),
        recall=float(metrics.recall_score(y, binary, zero_division=0)),
        fpr=float(fp / (tn + fp)) if tn + fp else None, brier=float(np.mean((y-p)**2)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), positives=int((y == 1).sum()),
        negatives=int((y == 0).sum()), prevalence=float(np.mean(y)),
        predicted_positive_fraction=float(np.mean(binary)), threshold=.5, n_samples=len(y))


def manual_post(x, s, e):
    def entropy(p):
        p = np.clip(p, 1e-12, 1-1e-12)
        return -(p*np.log(p)+(1-p)*np.log1p(-p))
    return np.column_stack((x, e, e-s, np.abs(e-s), entropy(e), entropy(e)-entropy(s),
                            ((s>.5)!=(e>.5)).astype(float)))


def verify(out):
    out = Path(out)
    config, manifest = read(out / "resolved_config.json"), read(out / "manifest.json")
    for path, digest in {**manifest["input_sha256"], **manifest["code_sha256"]}.items():
        if file_hash(path) != digest:
            raise AssertionError(f"Hash mismatch: {path}")
    comparison = read(out / "comparison.json")
    diagnostics = read(out / "oracle_diagnostics.json")
    region_table = read(out / "region_harm_metrics.json")
    costs = read(out / "cost_breakdown.json")
    all_checks = []
    for event in config["regions"]:
        folder = out / event
        inputs = archive(folder / "online_inputs.npz")
        if set(inputs) & {"labels", "expert", "pE", "gain", "harm"}:
            raise AssertionError("Offline-only information in online input snapshot.")
        source = read(ROOT / config["baseline_config_path"])
        original_s = archive(ROOT / source["student_runs"] / event / "spatial_evaluation_predictions.npz")
        original_e = archive(ROOT / source["expert_runs"] / event / "spatial_evaluation_predictions.npz")
        np.testing.assert_array_equal(inputs["student"], original_s["probabilities"])
        np.testing.assert_array_equal(inputs["sample_ids"], original_s["sample_ids"])
        profile = read(ROOT / config["baseline_output_dir"] / event / "cost_profile.json")
        kappa = config["minimum_brier_gain"] / profile["row_ms"]
        models = {}
        min_distance = float("inf")
        for fold in config["fold_ids"]:
            current = folder / f"fold_{fold}"
            split = archive(current / "split.npz")
            train, test, buffer = [split[key + "_positions"] for key in ("train", "test", "buffer")]
            if set(train) & (set(test) | set(buffer)) or set(test) & set(buffer):
                raise AssertionError("Spatial split intersection.")
            if set(train) | set(test) | set(buffer) != set(range(len(inputs["student"]))):
                raise AssertionError("Missing spatial IDs.")
            for name, positions in (("train", train), ("test", test), ("buffer", buffer)):
                np.testing.assert_array_equal(split[name + "_ids"], inputs["sample_ids"][positions])
                np.testing.assert_array_equal(split[name + "_row_indices"], inputs["row_indices"][positions])
            if set(inputs["blocks"][train]) & set(inputs["blocks"][test]):
                raise AssertionError("Held block enters training.")
            other = np.setdiff1d(np.arange(len(inputs["student"])), test)
            distance = np.full(len(other), np.inf)
            for cell in np.unique(np.floor(inputs["xy"][test] / 10000), axis=0):
                low, high = cell * 10000, (cell + 1) * 10000
                delta = np.maximum(np.maximum(low - inputs["xy"][other], inputs["xy"][other] - high), 0)
                distance = np.minimum(distance, np.linalg.norm(delta, axis=1))
            np.testing.assert_array_equal(train, other[distance > 1000])
            np.testing.assert_array_equal(buffer, other[distance <= 1000])
            min_distance = min(min_distance, float(distance[distance > 1000].min()))
            target = archive(current / "offline_training_targets.npz")
            y = original_s["labels"][train].astype(float)
            s, e = original_s["probabilities"][train].astype(float), original_e["probabilities"][train].astype(float)
            gain = (y-s)**2 - (y-e)**2
            harm = np.maximum(-gain, 0)
            for key, expected in (("gain", gain), ("harm", harm), ("labels", y), ("sample_ids", inputs["sample_ids"][train])):
                np.testing.assert_array_equal(target[key], expected)
            fitted = {}
            for name, parameters, x, objective in (
                ("gain_mean", config["gain_model"], inputs["features"][train], gain),
                ("harm", config["harm_model"], inputs["features"][train], harm),
                ("post_gain", config["post_model"], manual_post(inputs["features"][train], s, e), gain)):
                saved = joblib.load(current / (name + ".joblib"))
                reconstructed = ExtraTreesRegressor(**parameters).fit(x, objective)
                np.testing.assert_array_equal(saved.predict(x), reconstructed.predict(x))
                fitted[name] = saved
            models[fold] = fitted
        grouped = {}
        per_fold_outputs = {}
        for item in manifest["method_files"]:
            if item["event"] != event:
                continue
            path = out / item["file"]
            if file_hash(path) != item["sha256"]:
                raise AssertionError("Frozen output changed.")
            d = archive(path)
            fold, key = item["fold_id"], item["method_key"]
            plan_path = path.parent / "pre_call_plan.npz"
            plan, meta = archive(plan_path), read(path.parent / "pre_call_plan.json")
            if file_hash(plan_path) != meta["sha256"]:
                raise AssertionError("Plan changed.")
            if meta["uses_test_labels"] or meta["uses_expert_outputs"]:
                raise AssertionError("Invalid pre-call boundary.")
            positions = d["source_position"]
            np.testing.assert_array_equal(positions, archive(path.parent.parent / "split.npz")["test_positions"])
            np.testing.assert_array_equal(d["sample_id"], inputs["sample_ids"][positions])
            np.testing.assert_array_equal(d["row_index"], inputs["row_indices"][positions])
            np.testing.assert_array_equal(d["pS"], inputs["student"][positions])
            np.testing.assert_array_equal(d["called"], plan["called"])
            np.testing.assert_array_equal(d["mu_pre"], models[fold]["gain_mean"].predict(inputs["features"][positions]))
            np.testing.assert_array_equal(d["harm_pre"], models[fold]["harm"].predict(inputs["features"][positions]))
            c, a = d["called"], d["accepted"]
            if (a & ~c).any() or not np.isnan(d["pE"][~c]).all() or not np.isnan(d["post_gain"][~c]).all():
                raise AssertionError("Unexecuted output was exposed/adopted.")
            np.testing.assert_allclose(d["pE"][c], original_e["probabilities"][positions][c],
                                       atol=config["execution_atol"], rtol=config["execution_rtol"])
            np.testing.assert_array_equal(d["p_final"][~a], d["pS"][~a])
            np.testing.assert_array_equal(d["p_final"][a], d["pE"][a])
            if item["post"] and c.any():
                prediction = models[fold]["post_gain"].predict(manual_post(inputs["features"][positions][c], d["pS"][c], d["pE"][c]))
                np.testing.assert_array_equal(prediction, d["post_gain"][c])
                np.testing.assert_array_equal(a[c], prediction > config["post_threshold"])
            elif not item["post"]:
                np.testing.assert_array_equal(a, c)
                if not np.isnan(d["post_gain"]).all():
                    raise AssertionError("Direct replacement ran a post model.")
            if item["family"] in ("mean_route", "harm_route"):
                if not (d["mu_pre"][c] > config["minimum_brier_gain"]).all():
                    raise AssertionError("Candidate threshold violated.")
                for g in np.unique(d["shared_group_id"][c]):
                    mask = c & (d["shared_group_id"] == g)
                    if (d["mu_pre"][mask] - .01).sum() <= kappa * profile["setup_ms"][g]:
                        raise AssertionError("Uneconomic retained shared group.")
            if item["family"] == "mean_route" or (item["family"] == "harm_route" and item["budget"] is None):
                old = archive(ROOT / config["baseline_output_dir"] / event / f"fold_{fold}" / "pre_call_plan.npz")
                np.testing.assert_array_equal(np.flatnonzero(c), old["selected_local_positions"])
            if item["family"] == "harm_route" and item["budget"] is not None:
                for b in np.unique(d["protection_region_id"]):
                    inside = d["protection_region_id"] == b
                    if d["harm_pre"][c & inside].sum()/inside.sum() > item["budget"] + config["feasibility_tolerance"]:
                        raise AssertionError("Predicted harm budget violated.")
            if item["family"] == "student" and c.any():
                raise AssertionError("Student called expert.")
            if item["family"] == "full_expert" and not c.all():
                raise AssertionError("Full expert incomplete.")
            grouped.setdefault(key, []).append((item, d))
            per_fold_outputs[fold, key] = d
            for log in read(path.parent / "execution_log.json"):
                if config["execution_mode"] == "execute":
                    if log["actual_executed_source_positions"] != positions[c].tolist():
                        raise AssertionError("Unexpected actual executed positions.")
                    if log["actual_encoded_group_ids"] != sorted(set(map(int, d["shared_group_id"][c]))):
                        raise AssertionError("Actual waveform encoding IDs do not match calls.")
                    close(log["actual_local_forward_batches"], np.ceil(c.sum()/config["benchmark"]["batch_size"]))
                if log["pre_call_plan_sha256"] != meta["sha256"] or log["cache_initial_state"] != "empty independent method/fold/repetition":
                    raise AssertionError("Execution lacks an independent cold-cache sealed plan.")
        for (fold, key), d in per_fold_outputs.items():
            if key.endswith("_post"):
                direct = per_fold_outputs[fold, key[:-5]]
                np.testing.assert_array_equal(d["called"], direct["called"])
                np.testing.assert_allclose(d["pE"][d["called"]], direct["pE"][d["called"]],
                                           atol=config["execution_atol"], rtol=config["execution_rtol"])
                post_cost = [r for r in costs if r["event"] == event and r["fold_id"] == fold and r["method_key"] == key]
                direct_cost = [r for r in costs if r["event"] == event and r["fold_id"] == fold and r["method_key"] == key[:-5]]
                for p, base in zip(post_cost, direct_cost):
                    for field in ("called_n", "planned_encoding_count", "actual_encoding_count", "actual_local_forward_rows",
                                  "actual_local_forward_batches", "additional_expert_proxy_ms"):
                        close(p[field], base[field])
            if key in ("harm_infinite", "harm_infinite_post"):
                baseline_key = "mean_route_post" if key.endswith("_post") else "mean_route"
                np.testing.assert_array_equal(d["accepted"], per_fold_outputs[fold, baseline_key]["accepted"])
                np.testing.assert_array_equal(d["p_final"], per_fold_outputs[fold, baseline_key]["p_final"])
        for key, parts in grouped.items():
            item = parts[0][0]
            d = {name: np.concatenate([v[name] for _, v in parts]) for name in parts[0][1]}
            positions, c, a = d["source_position"], d["called"], d["accepted"]
            y, s = original_s["labels"][positions].astype(float), d["pS"]
            e = original_e["probabilities"][positions].astype(float).copy()
            e[c] = d["pE"][c]
            gain = (y-s)**2 - (y-e)**2
            positive, harm = np.maximum(gain, 0), np.maximum(-gain, 0)
            expected = scores(y, d["p_final"])
            expected.update(called_n=int(c.sum()), accepted_n=int(a.sum()), call_rate=float(c.mean()),
                adoption_rate=float(a.mean()), post_rejection_rate=float((c & ~a).sum()/c.sum()) if c.any() else None,
                recovered_harm=float(harm[c & ~a].sum()/len(y)), forgone_positive_gain=float(positive[c & ~a].sum()/len(y)),
                student_brier=float(np.mean((y-s)**2)))
            for prefix, mask in (("called", c), ("accepted", a)):
                expected.update({prefix+"_positive_gain_mass": float(positive[mask].sum()/len(y)),
                    prefix+"_harm_mass": float(harm[mask].sum()/len(y)),
                    prefix+"_harmful_fraction": float((gain[mask]<0).mean()) if mask.any() else None})
            result = next(row for row in comparison if row["event"] == event and row["method_key"] == key)
            if result["uses_test_labels"] or not result["deployable"]:
                raise AssertionError("Oracle mixed into deployable table.")
            for metric, value in expected.items():
                close(value, result[metric], config["numerical_tolerance"])
            direct = np.where(c, e, s)
            oracle = np.where(c & (gain > 0), e, s)
            student_brier, final_brier, direct_brier, oracle_brier = [float(np.mean((y-p)**2)) for p in (s, d["p_final"], direct, oracle)]
            close(student_brier-final_brier, (positive[a].sum()-harm[a].sum())/len(y), config["numerical_tolerance"])
            close(direct_brier-oracle_brier, harm[c].sum()/len(y), config["numerical_tolerance"])
            close(direct_brier-final_brier, (harm[c & ~a].sum()-positive[c & ~a].sum())/len(y), config["numerical_tolerance"])
            if harm[a].sum() > harm[c].sum()+config["numerical_tolerance"]:
                raise AssertionError("Post-selection increased positive harm mass.")
            if item["family"] in ("mean_route", "harm_route") and not item["post"]:
                diagnostic = next(row for row in diagnostics if row["event"] == event and row["method_key"] == key)
                if not diagnostic["uses_test_labels"] or diagnostic["deployable"]:
                    raise AssertionError("Oracle flags invalid.")
                for metric, value in scores(y, oracle).items():
                    close(value, diagnostic[metric])
                close(diagnostic["direct_brier"]-diagnostic["brier"], diagnostic["recoverable_called_harm"])
                close(diagnostic["call_rate"], c.mean())
            for row in (r for r in region_table if r["event"] == event and r["method_key"] == key):
                inside = (d["fold_id"] == row["fold_id"]) & (d["protection_region_id"] == row["protection_region_id"])
                n = inside.sum()
                predicted = d["harm_pre"][c & inside].sum()/n
                ac, aa = harm[c & inside].sum()/n, harm[a & inside].sum()/n
                for name, expected_value in dict(n_region=n, predicted_called_harm=predicted,
                    predicted_accepted_harm=d["harm_pre"][a & inside].sum()/n,
                    actual_called_harm=ac, actual_accepted_harm=aa,
                    called_n=(c & inside).sum(), accepted_n=(a & inside).sum(),
                    student_brier=np.mean((y[inside]-s[inside])**2),
                    final_brier=np.mean((y[inside]-d["p_final"][inside])**2)).items():
                    close(row[name], expected_value)
                limit = row["epsilon"]
                if row["predicted_budget_satisfied"] != (limit is None or predicted <= limit+config["feasibility_tolerance"]):
                    raise AssertionError("Incorrect predicted-budget flag.")
                for name, value in (("actual_called_budget_exceeded", ac), ("actual_accepted_budget_exceeded", aa)):
                    if row[name] != (limit is not None and value > limit+config["feasibility_tolerance"]):
                        raise AssertionError("Incorrect actual-budget flag.")
            for row in (r for r in costs if r["event"] == event and r["method_key"] == key):
                fd = per_fold_outputs[row["fold_id"], key]
                call = fd["called"]
                groups = np.unique(fd["shared_group_id"][call])
                proxy = call.sum()*profile["row_ms"]+sum(profile["setup_ms"][g] for g in groups)
                close(row["additional_expert_proxy_ms"], proxy)
                close(row["called_n"], call.sum())
                close(row["accepted_n"], fd["accepted"].sum())
                close(row["planned_encoding_count"], len(groups))
                if config["execution_mode"] == "replay":
                    for field in ("actual_encoding_count", "actual_local_forward_rows", "expert_execution_ms", "total_components_ms"):
                        if row[field] is not None:
                            raise AssertionError("Fictitious replay inference measurement.")
                else:
                    close(row["actual_encoding_count"], len(groups))
                    close(row["actual_local_forward_rows"], call.sum())
                    close(row["total_components_ms"], sum(row[field] for field in (
                        "common_inverse_ms", "student_head_ms", "pre_feature_ms", "pre_prediction_ms",
                        "allocation_repair_ms", "expert_execution_ms", "post_feature_arbitration_ms")))
                    if item["family"] == "full_expert":
                        close(row["student_head_ms"], 0.)
            all_checks.append(dict(event=event, method_key=key, n=len(y), metrics_recomputed=True,
                all_three_brier_identities=True, accepted_subset_and_harm_monotonicity=True,
                budget_and_cost_recomputed=True, sample_identity_and_information_boundary=True))
        all_checks.append(dict(event=event, models_independently_refit_from_T_only=True,
            minimum_train_distance_to_test_block_m=min_distance, original_mean_mask_exact=True,
            infinite_budget_mask_exact=True, original_student_elementwise_exact=True))
    return dict(status="passed", independent_verifier_sha256=file_hash(__file__), checks=all_checks,
        final_holdout_loaded=False, random_seed_standard_deviations_reported=False,
        actual_risk_guarantee=False, optimality_guarantee=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare-with", help="Other completed replay/execute result; same folds/config required")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    with threadpool_limits(limits=2):
        result = verify(out)
        if args.compare_with:
            result["mode_comparison"] = compare_runs(out, (ROOT / args.compare_with).resolve())
    (out / "independent_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("VERIFIED", out)


def compare_runs(left, right):
    left, right = Path(left), Path(right)
    configs = [read(p / "resolved_config.json") for p in (left, right)]
    for key in ("regions", "fold_ids", "harm_budgets", "gain_model", "harm_model", "post_model",
                "minimum_brier_gain", "post_threshold", "dual_iterations", "dual_step_size"):
        if configs[0][key] != configs[1][key]:
            raise AssertionError(f"Different mode-comparison setting: {key}")
    manifests = [read(p / "manifest.json") for p in (left, right)]
    indexes = [{(item["event"], item["fold_id"], item["method_key"]): item for item in m["method_files"]}
               for m in manifests]
    if set(indexes[0]) != set(indexes[1]):
        raise AssertionError("Mode comparison coverage mismatch.")
    max_difference = 0.
    for key in indexes[0]:
        data = [archive(p / index[key]["file"]) for p, index in zip((left, right), indexes)]
        for name in ("sample_id", "fold_id", "called", "accepted", "pS", "mu_pre", "harm_pre"):
            np.testing.assert_array_equal(data[0][name], data[1][name])
        for name in ("pE", "post_gain", "p_final"):
            np.testing.assert_allclose(data[0][name], data[1][name], equal_nan=True,
                atol=configs[0]["execution_atol"], rtol=configs[0]["execution_rtol"])
        max_difference = max(max_difference, float(np.max(np.abs(data[0]["p_final"]-data[1]["p_final"]))))
    result = dict(status="passed", other_output=str(right), compared_method_folds=len(indexes[0]),
                  call_and_adoption_masks_exact=True, max_final_probability_difference=max_difference)
    (left / "replay_execute_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
