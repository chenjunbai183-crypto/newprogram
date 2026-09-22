"""Locked development-only calibration, then frozen held-out inference/score.

Stages run in separate processes. Existing final labels have been inspected in
an earlier diagnosis, so this is explicitly exploratory, not a pristine test.
Sparse profiling variants expose only their original queried expert answers to
calibration. Original source artifacts are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss, f1_score
from threadpoolctl import threadpool_limits

from src.calibrated_mean_routing import decoupled_mean_plan, choose_operating_point
from src.computation_gain import buffered_folds, observed_gain

SOURCE = ROOT / "results/repartition_transfer_20260922/run01"
DEFAULT_OUT = ROOT / "results/cost_calibrated_gain_20260922/run01"
EVENTS = ("noto", "Kaikōura")
SPLITS = (42, 43, 44)
VARIANTS = ("original25", "calibrated25", "calibrated24")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(paths):
    return {str(Path(p).resolve()): sha(p) for p in paths}


def unchanged(hashes):
    for path, expected in hashes.items():
        assert sha(path) == expected, path


def seal(out, name, extra):
    files = [p for p in out.rglob("*") if p.is_file() and p.name != name and p.suffix != ".log"]
    write(out / name, dict(created_utc=now(), files_sha256=identity(files), **extra))


def quality(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                f1=float(f1_score(y, p > .5, zero_division=0)))


def unit_path(out, u):
    return out / f'split_{u["split_seed"]}' / u["event"] / u["method"] / f'b{round(u["budget"]*100):03d}' / f's{u["seed"]}'


def original_dir(u):
    return SOURCE / f'split_{u["split_seed"]}' / "final" / u["event"]


def check(out):
    protocol = read(out / "protocol_lock.json")
    unchanged(protocol["source_sha256"])
    unchanged(protocol["implementation_sha256"])
    return protocol


def init(out):
    if out.exists():
        raise FileExistsError(out)
    assert out != SOURCE and SOURCE not in out.parents
    manifest = read(SOURCE / "delivery_manifest.json")
    unchanged({str(SOURCE / p): value for p, value in manifest.items()})
    units, paths = [], [SOURCE / "delivery_manifest.json"]
    for split in SPLITS:
        run = SOURCE / f"split_{split}"
        paths += [run / "baseline_config.json", run / "final_config.json"]
        for r in read(run / "final/prepared_trials.json"):
            if r["method"] != "full" and not (r["method"] == "representative_shared" and r["budget"] in (.3, .4)):
                continue
            u = {k: r[k] for k in ("event", "method", "budget", "seed", "queried_n", "actual_profile_fraction", "full_profile_proxy_ms")}
            u.update(split_seed=split, source_trial=r["path"])
            units.append(u)
            paths += [Path(r["path"]) / name for name in ("query.npz", "training_targets.npz", "gain_mean.joblib", "pre_call_plan.npz")]
        for event in EVENTS:
            d = run / "final" / event
            paths += [d / name for name in ("gain_pool.npz", "final_cheap_inputs.npz", "cost_policy.json")]
            for arm in ("student", "expert"):
                base = run / f"base_{arm}/runs" / event
                paths += [base / "spatial_evaluation_predictions.npz", base / "split_rows.npz"]
            paths += [run / "base_student/runs" / event / "best.pt",
                run / "base_expert/runs" / event / "assisted/best.pt",
                run / "base_expert/runs" / event / "inverse_parameters.pt"]
    implementations = [Path(__file__), ROOT / "src/calibrated_mean_routing.py", ROOT / "src/computation_gain.py",
        ROOT / "src/parameter_gain.py", ROOT / "src/one_shot_gain.py", ROOT / "src/gain_expert.py",
        ROOT / "tools/repartition_final_gain.py", ROOT / "tests/test_calibrated_mean_routing.py"]
    out.mkdir(parents=True)
    write(out / "protocol_lock.json", dict(created_utc=now(), source=str(SOURCE), units=units,
        variants=list(VARIANTS), alpha_grid=[0., .03125, .0625, .125, .25, .5, 1., 2., 4.],
        minimum_gain=.01, auc_tolerance=.002, brier_tolerance=.001,
        selection_rule="AUC within .002 of best development candidate; Brier within .001 of best in that set; minimize actual proxy cost; student wins zero-cost ties",
        explicit_student_candidate=True, final_labels_previously_seen=True,
        evaluation_status="exploratory follow-up on already diagnosed final partitions",
        no_current_final_labels_for_calibration=True, fresh_target_adaptation=False,
        calibration_folds=4, buffer_m=1000., block_size_m=10000.,
        calibration_map="stitch all spatial OOF gain predictions across the full cheap development pool; pay each cold group setup once",
        calibration_quality="only original queried Q expert answers; no unqueried expert answers; unweighted conditional-on-Q metrics",
        calibration_limitation="sparse Q need not represent unqueried groups; folds with no Q have no quality evidence",
        calibration_cost="all planned positions in full cheap development map, including positions outside Q; measured historical profile, not a discounted setup price",
        removed_feature="shared_group_fraction", acquisition_queries_unchanged=True,
        acquisition_features_unchanged=True, gain_model_settings_unchanged=True,
        benchmark=dict(device="cpu", torch_threads=2, batch_size=256, warmup=1, repeats=3,
                       query_seed=42, full_seed=420, calibration_timing="one measured construction pass"),
        warm_timing="same fixed call plan, same model and waveforms, cache filled by first cold call; no claim of free first encoding",
        lifecycle_deployments=[1, 5, 10, 50, 100],
        source_sha256=identity(paths), implementation_sha256=identity(implementations)))
    print(f"Protocol locked: {len(units)} profiling settings x 3 variants", flush=True)


def make_candidates(oof, pool, q, answers, profile, protocol):
    candidates = []
    for alpha in protocol["alpha_grid"]:
        lam = alpha * protocol["minimum_gain"] / profile["row_ms"]
        plan = decoupled_mean_plan(oof, pool["groups"], profile, minimum_gain=protocol["minimum_gain"], cost_weight=lam)
        called = np.zeros(len(oof), bool)
        called[plan.rows] = True
        p = np.where(called[q], answers["expert"], answers["student"])
        candidates.append(dict(id=f"alpha_{alpha:g}", kind="router", alpha=alpha, cost_weight=lam,
            **quality(answers["labels"], p), proxy_ms=plan.modeled_cost,
            pool_call_rate=float(called.mean()), validation_query_call_rate=float(called[q].mean())))
    candidates.append(dict(id="student", kind="student", alpha=None, cost_weight=None,
        **quality(answers["labels"], answers["student"]), proxy_ms=0., pool_call_rate=0., validation_query_call_rate=0.))
    choice = choose_operating_point(candidates, auc_tolerance=protocol["auc_tolerance"], brier_tolerance=protocol["brier_tolerance"])
    return candidates, choice, next(c for c in candidates if c["id"] == choice["chosen_id"])


def prepare(out):
    protocol = check(out)
    if (out / "prepared_freeze.json").exists():
        raise FileExistsError("Call plans already frozen")
    records = []
    for number, u in enumerate(protocol["units"]):
        path, orig = unit_path(out, u), original_dir(u)
        path.mkdir(parents=True, exist_ok=False)
        pool, cheap = archive(orig / "gain_pool.npz"), archive(orig / "final_cheap_inputs.npz")
        assert not np.intersect1d(pool["row_indices"], cheap["row_indices"]).size
        assert not set(pool["blocks"]) & set(cheap["blocks"])
        profile = read(orig / "cost_policy.json")["profile"]
        base = read(SOURCE / f'split_{u["split_seed"]}/baseline_config.json')
        query = archive(Path(u["source_trial"]) / "query.npz")
        q = query["positions"]
        np.testing.assert_array_equal(query["row_indices"], pool["row_indices"][q])
        # NPZ is a container; only Q is exposed as an expert answer to the algorithm.
        base_dir = SOURCE / f'split_{u["split_seed"]}'
        with np.load(base_dir / "base_student/runs" / u["event"] / "spatial_evaluation_predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["row_indices"], pool["row_indices"])
            labels, student = z["labels"][q].astype(float), z["probabilities"][q].astype(float)
        with np.load(base_dir / "base_expert/runs" / u["event"] / "spatial_evaluation_predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["row_indices"], pool["row_indices"])
            expert = z["probabilities"][q].astype(float)
        targets = observed_gain(labels, student, expert)
        np.testing.assert_array_equal(targets, archive(Path(u["source_trial"]) / "training_targets.npz")["observed_gain"])
        answers = dict(positions=q, row_indices=pool["row_indices"][q], labels=labels, student=student, expert=expert, gains=targets)
        np.savez_compressed(path / "queried_answers.npz", **answers)
        shutil.copy2(Path(u["source_trial"]) / "query.npz", path / "query.npz")
        if len(np.unique(labels)) != 2:
            raise ValueError("Predeclared AUC calibration requires both classes in Q")
        folds = list(buffered_folds(pool["blocks"], pool["xy"], protocol["calibration_folds"], protocol["buffer_m"], protocol["block_size_m"]))
        names = pool["feature_names"].astype(str).tolist()
        np.testing.assert_array_equal(cheap["feature_names"], pool["feature_names"])
        drop = names.index(protocol["removed_feature"])
        for dim in (25, 24):
            dest = path / f"features{dim}"
            dest.mkdir()
            columns = np.arange(25) if dim == 25 else np.delete(np.arange(25), drop)
            x = pool["features"][:, columns]
            oof = np.full(len(x), np.nan)
            fold_ids = np.full(len(x), -1, dtype=int)
            audit = []
            start = time.perf_counter()
            for fold_id, (train, test) in enumerate(folds):
                tr = np.flatnonzero(np.isin(q, train))
                validation_q = np.flatnonzero(np.isin(q, test))
                assert len(tr) >= 8
                assert not np.intersect1d(q[tr], test).size
                fitted = ExtraTreesRegressor(**base["gain_model"]).fit(x[q[tr]], targets[tr])
                oof[test] = fitted.predict(x[test])
                fold_ids[test] = fold_id
                audit.append(dict(fold_id=fold_id, query_train_positions=q[tr].tolist(),
                    heldout_pool_positions=test.tolist(), query_validation_n=len(validation_q),
                    training_query_groups=sorted(np.unique(pool["groups"][q[tr]]).astype(str).tolist()),
                    validation_query_groups=sorted(np.unique(pool["groups"][q[validation_q]]).astype(str).tolist())))
            assert np.isfinite(oof).all() and (fold_ids >= 0).all()
            candidates, choice, selected = make_candidates(oof, pool, q, answers, profile, protocol)
            calibration_ms = (time.perf_counter()-start)*1000
            np.savez_compressed(dest / "spatial_oof.npz", gains=oof, fold_ids=fold_ids, pool_row_indices=pool["row_indices"])
            write(dest / "calibration.json", dict(feature_columns=columns.tolist(), removed_feature=None if dim == 25 else names[drop],
                candidates=candidates, choice=choice, selected=selected, calibration_ms=calibration_ms,
                validated_query_n=len(q), folds_with_queried_validation=sum(a["query_validation_n"] > 0 for a in audit),
                query_spatial_blocks=len(np.unique(pool["blocks"][q])), folds=audit,
                unqueried_expert_answers_accessed_by_algorithm=0, final_labels_accessed_in_this_stage=False))
            if dim == 25:
                shutil.copy2(Path(u["source_trial"]) / "gain_mean.joblib", dest / "gain_mean.joblib")
                model = joblib.load(dest / "gain_mean.joblib")
            else:
                model = ExtraTreesRegressor(**base["gain_model"]).fit(x[q], targets)
                joblib.dump(model, dest / "gain_mean.joblib")
            gains = model.predict(cheap["features"][:, columns])
            for variant in (("original25", "calibrated25") if dim == 25 else ("calibrated24",)):
                d = path / variant
                d.mkdir()
                selected_policy = dict(kind="router", alpha=1., cost_weight=.01/profile["row_ms"], id="original") if variant == "original25" else selected
                called = np.zeros(len(gains), bool)
                proxy_ms = 0.
                if selected_policy["kind"] == "router":
                    plan = decoupled_mean_plan(gains, cheap["groups"], profile, cost_weight=selected_policy["cost_weight"])
                    called[plan.rows] = True
                    proxy_ms = plan.modeled_cost
                if variant == "original25":
                    previous = archive(Path(u["source_trial"]) / "pre_call_plan.npz")
                    np.testing.assert_array_equal(previous["gains"], gains)
                    np.testing.assert_array_equal(previous["called"], called)
                np.savez_compressed(d / "pre_call_plan.npz", row_indices=cheap["row_indices"], gains=gains, called=called)
                records.append(dict(**u, variant=variant, path=str(d), model_path=str(dest / "gain_mean.joblib"),
                    feature_columns=columns.tolist(), policy_kind=selected_policy["kind"], alpha=selected_policy["alpha"],
                    cost_weight=selected_policy["cost_weight"], calibration_ms=0. if variant == "original25" else calibration_ms,
                    folds_with_queried_validation=sum(a["query_validation_n"] > 0 for a in audit),
                    called_n=int(called.sum()), call_rate=float(called.mean()), proxy_ms=proxy_ms))
        print(f"Prepared {number+1}/{len(protocol['units'])}: {u['event']} split {u['split_seed']} {u['method']} {u['budget']} s{u['seed']}", flush=True)
    write(out / "records.json", records)
    check(out)
    seal(out, "prepared_freeze.json", dict(status="all_models_weights_and_call_plans_locked", records=len(records), final_labels_used_for_calibration=False))


def benchmarked(r, protocol):
    return r["method"] == "full" or r["seed"] == protocol["benchmark"]["query_seed"]


def warm_call(rt, physical, positions, reference, repeats):
    if not len(positions):
        return dict(median_wall_ms=0., repeats=[], first_cold_encoding_not_free=True)
    executor = rt.adapter(physical)
    np.testing.assert_allclose(executor(positions), reference, atol=3e-6, rtol=2e-5)
    samples = []
    for _ in range(repeats):
        executor.predicted_rows.clear()
        executor.encoded_groups.clear()
        executor.encoding_ms = executor.row_ms = 0.
        start = time.perf_counter()
        p = executor(positions)
        samples.append((time.perf_counter()-start)*1000)
        assert not executor.encoded_groups and executor.encoding_ms == 0.
        np.testing.assert_array_equal(executor.predicted_rows, positions)
        np.testing.assert_allclose(p, reference, atol=3e-6, rtol=2e-5)
    return dict(median_wall_ms=float(np.median(samples)), repeats=samples, first_cold_encoding_not_free=True)


def predict(out):
    import torch
    from repartition_final_gain import Runtime, live_call
    from src.active_gain import ProfilingCost
    from src.one_shot_gain import select_profile
    protocol = check(out)
    unchanged(read(out / "prepared_freeze.json")["files_sha256"])
    if (out / "prediction_freeze.json").exists():
        raise FileExistsError("Predictions already sealed")
    torch.set_num_threads(protocol["benchmark"]["torch_threads"])
    torch.set_num_interop_threads(1)
    records = read(out / "records.json")
    deployment, builds = [], []
    for split in SPLITS:
        cfg = read(SOURCE / f"split_{split}/final_config.json")
        base = read(SOURCE / f"split_{split}/baseline_config.json")
        for event in EVENTS:
            original = SOURCE / f"split_{split}/final" / event
            cheap, pool = archive(original / "final_cheap_inputs.npz"), archive(original / "gain_pool.npz")
            profile = read(original / "cost_policy.json")["profile"]
            reference = archive(original / "full_expert_output.npz")
            np.testing.assert_array_equal(reference["row_indices"], cheap["row_indices"])
            rt = Runtime(cfg, base, event, cheap["row_indices"])
            np.testing.assert_array_equal(rt.groups, cheap["groups"])
            np.testing.assert_array_equal(rt.ids, cheap["sample_ids"])
            common_times = []
            for rep in range(4):
                physical, student, features, timing = rt.common(cheap["xy"])
                np.testing.assert_allclose(physical, cheap["physical_parameters"], atol=3e-6, rtol=2e-5)
                np.testing.assert_allclose(student, cheap["student"], atol=3e-6, rtol=2e-5)
                np.testing.assert_allclose(features, cheap["features"], atol=3e-6, rtol=2e-5)
                if rep:
                    common_times.append(timing)
            common_ms = {k: float(np.median([t[k] for t in common_times])) for k in common_times[0]}
            write(out / f"split_{split}" / event / "common_benchmark.json", dict(median=common_ms, repeats=common_times))
            selected = [r for r in records if r["event"] == event and r["split_seed"] == split]
            for r in np.random.default_rng(20260922).permutation(selected):
                path = Path(r["path"])
                assert not (path / "output.npz").exists()
                plan = archive(path / "pre_call_plan.npz")
                called = plan["called"]
                repeats = 3 if benchmarked(r, protocol) else 1
                warmup = 1 if benchmarked(r, protocol) else 0
                p, timing = live_call(rt, cheap["physical_parameters"], np.flatnonzero(called), repeats, warmup)
                np.testing.assert_allclose(p, reference["probabilities"][called], atol=3e-6, rtol=2e-5)
                final = cheap["student"].astype(float).copy()
                final[called] = p
                np.savez_compressed(path / "output.npz", row_indices=cheap["row_indices"], final=final, called=called, selected_expert=p)
                write(path / "cold_execution.json", timing)
                route_times = []
                if r["policy_kind"] == "router":
                    model = joblib.load(r["model_path"])
                    for _ in range(repeats):
                        start = time.perf_counter()
                        mu = model.predict(cheap["features"][:, r["feature_columns"]])
                        decision = decoupled_mean_plan(mu, cheap["groups"], profile, cost_weight=r["cost_weight"])
                        route_times.append((time.perf_counter()-start)*1000)
                        np.testing.assert_array_equal(mu, plan["gains"])
                        np.testing.assert_array_equal(decision.rows, np.flatnonzero(called))
                route_ms = float(np.median(route_times)) if route_times else 0.
                if benchmarked(r, protocol):
                    hot = warm_call(rt, cheap["physical_parameters"], np.flatnonzero(called), p, 3)
                    write(path / "same_plan_warm_execution.json", hot)
                    deployment.append(dict(split_seed=split, event=event, method=r["method"], budget=r["budget"], seed=r["seed"], variant=r["variant"],
                        common_ms=sum(common_ms.values()), route_ms=route_ms,
                        cold_expert_ms=timing["median"]["wall_ms"], warm_expert_ms=hot["median_wall_ms"],
                        cold_deployment_ms=sum(common_ms.values())+route_ms+timing["median"]["wall_ms"],
                        warm_deployment_ms=sum(common_ms.values())+route_ms+hot["median_wall_ms"]))
            rt.verify()
            prt = Runtime(cfg, base, event, pool["row_indices"])
            for u in [u for u in protocol["units"] if u["split_seed"] == split and u["event"] == event and benchmarked(u, protocol)]:
                path = unit_path(out, u)
                a = archive(path / "queried_answers.npz")
                q = a["positions"]
                selection_times = []
                for rep in range(4):
                    start = time.perf_counter()
                    selection = select_profile(pool["features"], pool["groups"], pool["blocks"],
                        ProfilingCost(profile["row_ms"], profile["setup_ms"]), u["budget"]*u["full_profile_proxy_ms"],
                        u["seed"], u["method"], cfg["selection"])
                    elapsed = (time.perf_counter()-start)*1000
                    np.testing.assert_array_equal(selection.rows, q)
                    if rep:
                        selection_times.append(elapsed)
                actual, prof_timing = live_call(prt, pool["physical_parameters"], q, 3, 1)
                np.testing.assert_allclose(actual, a["expert"], atol=3e-6, rtol=2e-5)
                fit_times = {}
                for dim in (25, 24):
                    cal = read(path / f"features{dim}/calibration.json")
                    x = pool["features"][:, cal["feature_columns"]]
                    frozen = joblib.load(path / f"features{dim}/gain_mean.joblib")
                    times = []
                    for rep in range(4):
                        start = time.perf_counter()
                        model = ExtraTreesRegressor(**base["gain_model"]).fit(x[q], a["gains"])
                        elapsed = (time.perf_counter()-start)*1000
                        np.testing.assert_array_equal(model.predict(x[q]), frozen.predict(x[q]))
                        if rep:
                            times.append(elapsed)
                    fit_times[dim] = float(np.median(times))
                for variant in VARIANTS:
                    dim = 24 if variant == "calibrated24" else 25
                    calibration_ms = 0. if variant == "original25" else read(path / f"features{dim}/calibration.json")["calibration_ms"]
                    selection_ms, profile_ms = float(np.median(selection_times)), prof_timing["median"]["wall_ms"]
                    builds.append(dict(split_seed=split, event=event, method=u["method"], budget=u["budget"], seed=u["seed"], variant=variant,
                        selection_ms=selection_ms, expert_profile_ms=profile_ms, fit_ms=fit_times[dim], calibration_ms=calibration_ms,
                        build_ms=selection_ms+profile_ms+fit_times[dim]+calibration_ms,
                        excludes_common_base_adaptation_cheap_feature_preparation_and_io=True))
            prt.verify()
            print(f"Live inference and cold/warm timing complete: {event} split {split}", flush=True)
    write(out / "deployment_benchmarks.json", deployment)
    write(out / "build_benchmarks.json", builds)
    check(out)
    unchanged(read(out / "prepared_freeze.json")["files_sha256"])
    seal(out, "prediction_freeze.json", dict(status="all_new_predictions_frozen", final_labels_used_in_current_run=False, trials=len(records)))


def verify_before_score(out):
    protocol = check(out)
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    records = read(out / "records.json")
    for u in protocol["units"]:
        path, orig = unit_path(out, u), original_dir(u)
        pool = archive(orig / "gain_pool.npz")
        a = archive(path / "queried_answers.npz")
        q = a["positions"]
        np.testing.assert_array_equal(a["row_indices"], pool["row_indices"][q])
        np.testing.assert_array_equal(q, archive(Path(u["source_trial"]) / "query.npz")["positions"])
        np.testing.assert_array_equal(a["gains"], observed_gain(a["labels"], a["student"], a["expert"]))
        profile = read(orig / "cost_policy.json")["profile"]
        price = len(q)*profile["row_ms"] + sum(profile["setup_ms"][g] for g in np.unique(pool["groups"][q]).astype(str))
        assert price <= u["budget"]*u["full_profile_proxy_ms"]+1e-7
        folds = list(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.))
        for dim in (25, 24):
            cal = read(path / f"features{dim}/calibration.json")
            oof = archive(path / f"features{dim}/spatial_oof.npz")
            for audit, (train, test) in zip(cal["folds"], folds):
                np.testing.assert_array_equal(audit["query_train_positions"], q[np.isin(q, train)])
                np.testing.assert_array_equal(audit["heldout_pool_positions"], test)
                assert not np.intersect1d(audit["query_train_positions"], test).size
            candidates, selection, chosen = make_candidates(oof["gains"], pool, q, a, profile, protocol)
            assert selection == cal["choice"] and chosen == cal["selected"]
            for x, y in zip(candidates, cal["candidates"]):
                assert x == y
    for r in records:
        orig = original_dir(r)
        cheap = archive(orig / "final_cheap_inputs.npz")
        profile = read(orig / "cost_policy.json")["profile"]
        model = joblib.load(r["model_path"])
        mu = model.predict(cheap["features"][:, r["feature_columns"]])
        plan, output = archive(Path(r["path"]) / "pre_call_plan.npz"), archive(Path(r["path"]) / "output.npz")
        np.testing.assert_array_equal(mu, plan["gains"])
        expected = np.zeros(len(mu), bool)
        groups = cheap["groups"].astype(str)
        if r["policy_kind"] == "router":
            lam = r["cost_weight"]
            for group in np.unique(groups):
                eligible = (groups == group) & (mu > max(.01, lam*profile["row_ms"]))
                if float((mu[eligible]-lam*profile["row_ms"]).sum()) > lam*profile["setup_ms"][group]:
                    expected[eligible] = True
        np.testing.assert_array_equal(expected, plan["called"])
        np.testing.assert_array_equal(expected, output["called"])
        np.testing.assert_array_equal(output["row_indices"], cheap["row_indices"])
        np.testing.assert_array_equal(output["final"][~expected], cheap["student"][~expected])
        pe = archive(orig / "full_expert_output.npz")["probabilities"]
        np.testing.assert_allclose(output["final"][expected], pe[expected], atol=3e-6, rtol=2e-5)
    write(out / "pre_score_verification.json", dict(status="verified", completed_utc=now(), records=len(records),
        queried_only_calibration=True, spatial_buffers_verified=True, choices_recomputed=True,
        final_gain_predictions_reproduced=True, independent_group_decisions_verified=True,
        live_selected_expert_predictions_verified=True))


def score(out):
    if (out / "score_receipt.json").exists():
        raise FileExistsError("Already scored")
    verify_before_score(out)
    write(out / "label_access.json", dict(created_utc=now(), previous_experiment_labels_already_diagnosed=True,
        current_models_and_policies_frozen=True, allowed_use="exploratory evaluation only"))
    records, rows = read(out / "records.json"), []
    for split in SPLITS:
        for event in EVENTS:
            orig = SOURCE / f"split_{split}/final" / event
            cheap = archive(orig / "final_cheap_inputs.npz")
            labels = archive(orig / "final_labels_for_scoring.npz")
            np.testing.assert_array_equal(labels["row_indices"], cheap["row_indices"])
            y = labels["labels"]
            for method, p in (("student", cheap["student"]), ("full_expert", archive(orig / "full_expert_output.npz")["probabilities"])):
                rows.append(dict(event=event, split_seed=split, method=method, budget=0. if method == "student" else 1.,
                    seed=420, variant="endpoint", alpha=None, policy_kind="endpoint", call_rate=0. if method == "student" else 1.,
                    queried_n=None, actual_profile_fraction=None, **quality(y, p)))
            for r in [r for r in records if r["split_seed"] == split and r["event"] == event]:
                output = archive(Path(r["path"]) / "output.npz")
                rows.append(dict(**{k: r[k] for k in ("event", "split_seed", "method", "budget", "seed", "variant", "alpha", "policy_kind", "call_rate", "queried_n", "actual_profile_fraction")},
                                 **quality(y, output["final"])))
    write(out / "metrics_by_seed.json", rows)
    pd.DataFrame(rows).to_csv(out / "metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    # Independent recomputation from elementary float64 Brier arithmetic.
    for r in rows:
        if r["variant"] == "endpoint":
            continue
        original = original_dir(r)
        y = archive(original / "final_labels_for_scoring.npz")["labels"].astype(float)
        p = archive(unit_path(out, r) / r["variant"] / "output.npz")["final"].astype(float)
        assert abs(float(np.mean((y-p)**2))-r["brier"]) < 1e-14
    check(out)
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    write(out / "score_receipt.json", dict(status="complete", completed_utc=now(), metrics=len(rows),
        prediction_freeze_unchanged=True, all_source_models_and_results_unchanged=True, exploratory=True))
    print(f"Scored {len(rows)} records", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["init", "prepare", "predict", "score"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    with threadpool_limits(limits=2):
        globals()[args.stage](out)


if __name__ == "__main__":
    main()
