"""Authorized final spatial holdout: seal selection, seal predictions, then score.

The three CLI stages are separate processes. The prepare and predict stages
never interpret final labels, including the duplicate labels in sample_index.
Existing development-only model selection and original mean routing are fixed.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "MLP-PINN")]

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import torch

from mlp_pinn.inversion import load_inverse
from src.active_gain import ProfilingCost
from src.checkpoint import load_checkpoint
from src.computation_gain import observed_gain, point_loss
from src.cross_event import frozen, metric_record, state_digest, utc_now, write_csv, write_json
from src.dataset_bundle import sha256_file
from src.gain_expert import LazyWaveformExpert
from src.one_shot_gain import METHODS, select_profile
from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES, mean_gain_plan, parameter_gain_features
from run_original_student_gain import common_inference


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def identity(paths):
    return {str(Path(p).resolve()): sha256_file(p) for p in paths}


def unchanged(digests):
    for path, digest in digests.items():
        assert sha256_file(path) == digest, f"Frozen input changed: {path}"


def seal(out, name, payload):
    files = [p for p in out.rglob("*") if p.is_file() and p.name != name]
    payload.update(created_utc=utc_now(), files_sha256=identity(files))
    write_json(out / name, payload)


def setup(config_path):
    config = read(config_path)
    baseline = read(ROOT / config["baseline_config"])
    assert config["evaluation_partition"] == "final_holdout"
    assert config["gain_pool_partition"] == "internal_validation"
    assert config["methods"] == list(METHODS)
    assert not config["final_labels_for_fitting_selection_or_tuning"]
    assert baseline["minimum_brier_gain"] == .01 and baseline["expert_weight"] == 1.
    assert baseline["classification_threshold"] == .5
    torch.set_num_threads(config["benchmark"]["threads"])
    torch.set_num_interop_threads(1)
    return config, baseline, (ROOT / config["output_dir"]).resolve()


def benchmarked(record, config):
    b = config["benchmark"]
    return record["method"] == "full" or (record["method"] in b["methods"]
        and record["budget"] in b["budgets"] and record["seed"] in b["seeds"])


def projected(split, crs):
    return np.column_stack(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        split.longitude, split.latitude))


def check_separation(pool_xy, final_xy, block_size=10000., buffer=1000.):
    nearest = np.full(len(pool_xy), np.inf)
    for cell in np.unique(np.floor(final_xy / block_size).astype(np.int64), axis=0):
        lo, hi = cell * block_size, (cell + 1) * block_size
        delta = np.maximum(np.maximum(lo - pool_xy, pool_xy - hi), 0)
        nearest = np.minimum(nearest, np.linalg.norm(delta, axis=1))
    assert np.all(nearest > buffer), f"Final buffer violation: {nearest.min()}"
    return float(nearest.min())


class Runtime:
    """Only frozen checkpoints and explicitly selected nonlabel columns."""
    def __init__(self, config, baseline, event, rows):
        self.baseline = baseline
        self.rows = np.asarray(rows, dtype=int)
        spec = importlib.util.spec_from_file_location("final_static_loader", ROOT / baseline["student_loader"])
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        student_dir, expert_dir = [ROOT / baseline[k] / event for k in ("student_runs", "expert_runs")]
        self.student = frozen(loader.load_parameter_only(student_dir / "best.pt", device="cpu"))
        self.expert = frozen(load_checkpoint(expert_dir / "assisted/best.pt", device="cpu"))
        self.inverse, self.prep, _ = load_inverse(expert_dir / "inverse_parameters.pt", device="cpu")
        self.digests = {k: state_digest(getattr(self, k)) for k in ("student", "expert", "inverse")}
        folder = ROOT / baseline["dataset_root"] / event
        self.raw = np.asarray(np.load(folder / "covars_extended.npy", mmap_mode="r")[self.rows], dtype=np.float32)
        self.groups = np.asarray(np.load(folder / "waveform_index.npy", mmap_mode="r")[self.rows], dtype=int)
        self.waves = np.load(folder / "waveform_bank.npy", mmap_mode="r")
        index = pd.read_csv(folder / "sample_index.csv", usecols=["array_row_index", "unit_id", "station_distance_km"])
        np.testing.assert_array_equal(index.array_row_index, np.arange(len(index)))
        self.ids = (event + ":" + index.unit_id.iloc[self.rows].astype(str)).to_numpy(dtype=str)
        self.distance = index.station_distance_km.iloc[self.rows].to_numpy()

    def common(self, xy):
        physical, student, inverse_ms, student_ms = common_inference(
            self.student, self.inverse, self.prep, self.raw, self.baseline["batch_size"])
        start = time.perf_counter()
        scale = self.student.modelparam["static_preprocessing"]
        features = parameter_gain_features(self.raw, physical, student, xy, self.groups, self.distance,
            scale["center"], scale["scale"], self.student.geotechnical_mean.cpu().numpy(),
            self.student.geotechnical_scale.cpu().numpy(), self.baseline["neighbors"])
        times = dict(inverse_ms=inverse_ms, student_ms=student_ms, features_ms=(time.perf_counter()-start)*1000)
        return physical, student, features, times

    def adapter(self, physical):
        return LazyWaveformExpert(self.expert, self.waves, self.groups, self.raw,
            batch_size=self.baseline["batch_size"], physical_parameters=physical)

    def verify(self):
        for k, expected in self.digests.items():
            assert state_digest(getattr(self, k)) == expected, k


def prepare(config, baseline, out, config_path):
    out.mkdir(parents=True, exist_ok=False)
    run = ROOT / config["retrained_run"]
    old_lock = ROOT / baseline["spatial_reference"] / "protocol_lock.json"
    geography = read(old_lock)
    paths = [config_path, ROOT / config["baseline_config"], old_lock, Path(__file__),
        ROOT / baseline["student_loader"], run / "base_retraining_verification.json",
        ROOT / baseline["dataset_root"] / "metadata.json", ROOT / "tools/run_original_student_gain.py"]
    paths += list((ROOT / "src").glob("*.py"))
    paths += list((ROOT.parents[1] / "MLP-PINN/mlp_pinn").glob("*.py"))
    for event in config["regions"]:
        ds = ROOT / baseline["dataset_root"] / event
        paths += [ds / name for name in ("covars_extended.npy", "waveform_bank.npy", "waveform_index.npy", "sample_index.csv")]
        paths += [ROOT / baseline["spatial_reference"] / "splits" / f"{event}.csv"]
        for arm in ("student", "expert"):
            p = run / f"base_{arm}" / "runs" / event
            paths += [p / name for name in ("protocol.json", "input_identity.json", "split_rows.npz", "spatial_evaluation_predictions.npz")]
        paths += [run / "base_student/runs" / event / "best.pt",
            run / "base_expert/runs" / event / "assisted/best.pt",
            run / "base_expert/runs" / event / "inverse_parameters.pt"]
        paths += [run / "mean_router" / event / name for name in (
            "cheap_features.npz", "cost_profile.json", "gain_mean_final_for_future_inference.joblib")]
    protocol = dict(created_utc=utc_now(), config=config, baseline=baseline, input_sha256=identity(paths),
        final_labels_accessed=False, source_weights_frozen=True, nepal_training_resumed=False,
        target_models="fresh 100/20/20 target retraining for current representative spatial split",
        old_protocol_preserved=True, no_final_labels_for_training_selection_or_thresholds=True,
        evaluation="new representative spatial holdout per event and split; all split predictions frozen before final scoring",
        gain_pool="all current internal_validation rows; base learners never trained or selected on these rows",
        holdout_is_station_disjoint=False, hardware=dict(platform=platform.platform(), python=sys.version),
        sd_definition="sample SD ddof=1 across three profiling-query seeds within current split; report split variation separately")
    write_json(out / "protocol_lock.json", protocol)
    records = []
    for event in config["regions"]:
        dest = out / event
        dest.mkdir()
        pool = archive(run / "mean_router" / event / "cheap_features.npz")
        split_path = ROOT / baseline["spatial_reference"] / "splits" / f"{event}.csv"
        assert sha256_file(split_path) == geography["events"][event]["manifest_sha256"]
        split = pd.read_csv(split_path, keep_default_na=False).set_index("array_row_index", drop=False)
        pool_split = split.loc[pool["row_indices"]]
        assert pool_split.partition.eq("internal_validation").all()
        np.testing.assert_array_equal(pool_split.sample_id, pool["sample_ids"])
        final_split = split.loc[split.partition.eq("final_holdout")]
        rows = final_split.array_row_index.to_numpy()
        assert len(rows) == config["expected_test_rows"][event]
        assert not set(rows) & set(pool["row_indices"])
        assert not set(final_split.spatial_block_id) & set(pool["blocks"])
        crs = geography["events"][event]["internal_spatial_summary"]["native_crs"]
        xy = projected(final_split, crs)
        train_counts = {}
        for arm in ("student", "expert"):
            for name, ids in archive(run / f"base_{arm}/runs" / event / "split_rows.npz").items():
                assert not set(ids) & set(rows)
                expected = "internal_validation" if name == "spatial_evaluation" else "adaptation_pool"
                assert split.loc[ids].partition.eq(expected).all()
                train_counts[f"{arm}_{name}"] = len(ids)
        legal_split = split.loc[split.partition.isin(["adaptation_pool", "internal_validation"])]
        min_distance = check_separation(projected(legal_split, crs), xy)
        profile = read(run / "mean_router" / event / "cost_profile.json")
        rt = Runtime(config, baseline, event, rows)
        np.testing.assert_array_equal(rt.ids, final_split.sample_id)
        original_setup = dict(profile["setup_ms"])
        new_groups = sorted(set(map(str, np.unique(rt.groups))) - set(original_setup))
        for group in new_groups:
            profile["setup_ms"][group] = float(np.median(list(original_setup.values())))
        write_json(dest / "cost_policy.json", dict(profile=profile, development_setup_ms=original_setup,
            added_groups=new_groups, extension_rule=config["unseen_waveform_setup_cost"], final_label_access=False))
        common_inference(rt.student, rt.inverse, rt.prep, rt.raw[:256], baseline["batch_size"])
        common_times = []
        for rep in range(config["benchmark"]["warmup"] + config["benchmark"]["repeats"]):
            physical, student, features, times = rt.common(xy)
            if rep >= config["benchmark"]["warmup"]:
                common_times.append(times)
        common_summary = {key: float(np.median([r[key] for r in common_times])) for key in common_times[0]}
        write_json(dest / "common_timing.json", dict(median=common_summary, repeats=common_times,
            excludes_weight_loading_io=True, inference_uses_fresh_parameters=True))
        np.savez_compressed(dest / "final_cheap_inputs.npz", row_indices=rows, sample_ids=rt.ids,
            student=student, physical_parameters=physical, features=features, groups=rt.groups,
            xy=xy, blocks=final_split.spatial_block_id.to_numpy(dtype=str),
            feature_names=np.asarray(PARAMETER_GAIN_FEATURE_NAMES))
        np.savez_compressed(dest / "gain_pool.npz", **pool)
        write_json(dest / "separation.json", dict(event=event, final_rows=len(rows), gain_pool_rows=len(pool["row_indices"]),
            final_blocks=len(final_split.spatial_block_id.unique()), gain_pool_blocks=len(np.unique(pool["blocks"])),
            min_training_to_final_grid_rectangle_m=min_distance, native_crs=crs, base_training=train_counts,
            final_group_counts={str(g):int((rt.groups == g).sum()) for g in np.unique(rt.groups)},
            gain_pool_group_counts={str(g):int((pool["groups"] == g).sum()) for g in np.unique(pool["groups"])}))
        # Selection sees only cheap development features. All query lists are
        # sealed before the first selected development target is revealed.
        cost = ProfilingCost(profile["row_ms"], original_setup)
        full_cost = cost.total(np.arange(len(pool["features"])), pool["groups"])
        trials = [(m, b, s) for m in config["methods"] for b in config["budgets"] for s in config["seeds"]]
        trials.append(("full", 1., config["full_seed"]))
        event_records = []
        for method, budget, seed in trials:
            path = dest / "trials" / method / f"b{round(budget*100):03d}" / f"s{seed}"
            path.mkdir(parents=True)
            start = time.perf_counter()
            selection = select_profile(pool["features"], pool["groups"], pool["blocks"], cost,
                budget*full_cost, seed, method, config["selection"])
            elapsed = (time.perf_counter()-start)*1000
            q = selection.rows
            np.savez_compressed(path / "query.npz", positions=q, row_indices=pool["row_indices"][q],
                                sample_ids=pool["sample_ids"][q], **selection.arrays)
            write_json(path / "selection.json", selection.audit)
            event_records.append(dict(event=event, method=method, budget=budget, seed=seed,
                path=str(path), status=selection.audit["status"], queried_n=len(q),
                queried_fraction=len(q)/len(pool["features"]), profile_proxy_ms=cost.total(q, pool["groups"]),
                full_profile_proxy_ms=full_cost, actual_profile_fraction=cost.total(q, pool["groups"])/full_cost,
                selection_ms=elapsed, query_sha256=sha256_file(path / "query.npz")))
        write_json(dest / "query_freeze.json", dict(created_utc=utc_now(), selected_before_gain_access=True,
            records=event_records, files_sha256=identity([Path(r["path"]) / "query.npz" for r in event_records])))
        for number, record in enumerate(event_records):
            path = Path(record["path"])
            q = archive(path / "query.npz")["positions"]
            assert sha256_file(path / "query.npz") == record["query_sha256"]
            mu, called, fit_ms, plan_ms, target = np.zeros(len(rows)), np.zeros(len(rows), bool), 0., 0., np.empty(0)
            modeled_cost = 0.
            opened = []
            if len(q):
                with np.load(run / "base_student/runs" / event / "spatial_evaluation_predictions.npz", allow_pickle=False) as a:
                    np.testing.assert_array_equal(a["row_indices"], pool["row_indices"])
                    y, ps = a["labels"][q].copy(), a["probabilities"][q].copy()
                with np.load(run / "base_expert/runs" / event / "spatial_evaluation_predictions.npz", allow_pickle=False) as a:
                    np.testing.assert_array_equal(a["row_indices"], pool["row_indices"])
                    np.testing.assert_array_equal(a["labels"][q], y)
                    pe = a["probabilities"][q].copy()
                target = observed_gain(y, ps, pe)
                start = time.perf_counter()
                model = ExtraTreesRegressor(**baseline["gain_model"]).fit(pool["features"][q], target)
                fit_ms = (time.perf_counter()-start)*1000
                joblib.dump(model, path / "gain_mean.joblib")
                start = time.perf_counter()
                mu, plan = mean_gain_plan(model, features, rt.groups, profile, baseline["minimum_brier_gain"])
                plan_ms = (time.perf_counter()-start)*1000
                called[plan.rows] = True
                modeled_cost, opened = plan.modeled_cost, list(plan.newly_opened_groups)
                if record["method"] == "full":
                    old = joblib.load(run / "mean_router" / event / "gain_mean_final_for_future_inference.joblib")
                    np.testing.assert_array_equal(old.predict(features), mu)
            np.savez_compressed(path / "training_targets.npz", positions=q, observed_gain=target)
            np.savez_compressed(path / "pre_call_plan.npz", row_indices=rows, gains=mu, called=called,
                selected_local_positions=np.flatnonzero(called), selected_row_indices=rows[called])
            record.update(fit_ms=fit_ms, plan_ms=plan_ms, deployment_proxy_ms=modeled_cost,
                          called_n=int(called.sum()), call_rate=float(called.mean()), opened_groups=opened)
            write_json(path / "pre_call_plan.json", dict(created_utc=utc_now(), record=record,
                final_labels_seen=False, final_expert_predictions_seen=False, minimum_gain=.01))
            if (number+1) % 20 == 0 or number+1 == len(event_records):
                print(f"[{event}] frozen gain models and call plans {number+1}/{len(event_records)}", flush=True)
        rt.verify()
        records.extend(event_records)
    write_json(out / "prepared_trials.json", records)
    unchanged(protocol["input_sha256"])
    seal(out, "pre_call_freeze.json", dict(status="all_queries_models_and_call_plans_frozen",
        trials=len(records), both_events_frozen=True, final_labels_accessed=False, final_expert_predictions_accessed=False))


def live_call(rt, physical, positions, repetitions=1, warmup=0):
    times = []
    result = None
    for rep in range(warmup + repetitions):
        executor = rt.adapter(physical)
        start = time.perf_counter()
        current = executor(positions) if len(positions) else np.empty(0, dtype=np.float32)
        wall_ms = (time.perf_counter()-start)*1000
        np.testing.assert_array_equal(executor.predicted_rows, positions)
        assert set(executor.encoded_groups) == set(map(int, np.unique(rt.groups[positions])))
        if result is not None:
            np.testing.assert_allclose(current, result, atol=3e-6, rtol=2e-5)
        result = current
        if rep >= warmup:
            times.append(dict(wall_ms=wall_ms, encoding_ms=executor.encoding_ms, rows_ms=executor.row_ms))
    return result, dict(median={k:float(np.median([t[k] for t in times])) for k in times[0]}, repeats=times,
                       warmup=warmup, cold_cache_each_repeat=True, live_selected_rows_verified=True)


def build_benchmark(config, baseline, record, rt, pool, profile):
    path = Path(record["path"])
    q = archive(path / "query.npz")["positions"]
    target = archive(path / "training_targets.npz")["observed_gain"]
    model = joblib.load(path / "gain_mean.joblib")
    cost = ProfilingCost(profile["row_ms"], profile["setup_ms"])
    run = ROOT / config["retrained_run"]
    with np.load(run / "base_expert/runs" / record["event"] / "spatial_evaluation_predictions.npz", allow_pickle=False) as a:
        reference = a["probabilities"][q].copy()
    before = []
    for rep in range(config["benchmark"]["warmup"]+config["benchmark"]["repeats"]):
        start = time.perf_counter()
        selection = select_profile(pool["features"], pool["groups"], pool["blocks"], cost,
            record["budget"]*record["full_profile_proxy_ms"], record["seed"], record["method"], config["selection"])
        select_ms = (time.perf_counter()-start)*1000
        np.testing.assert_array_equal(selection.rows, q)
        answer, expert_times = live_call(rt, pool["physical_parameters"], q)
        np.testing.assert_allclose(answer, reference, atol=3e-6, rtol=2e-5)
        start = time.perf_counter()
        fitted = ExtraTreesRegressor(**baseline["gain_model"]).fit(pool["features"][q], target)
        fit_ms = (time.perf_counter()-start)*1000
        np.testing.assert_array_equal(fitted.predict(pool["features"]), model.predict(pool["features"]))
        if rep >= config["benchmark"]["warmup"]:
            before.append(dict(selection_ms=select_ms, expert_profile_ms=expert_times["median"]["wall_ms"], fit_ms=fit_ms,
                               build_ms=select_ms+expert_times["median"]["wall_ms"]+fit_ms))
    return dict(event=record["event"], method=record["method"], budget=record["budget"], seed=record["seed"],
                median={k:float(np.median([b[k] for b in before])) for k in before[0]}, repeats=before,
                common_gain_pool_preparation_excluded=True, model_loading_io_excluded=True,
                real_selected_only_expert_execution=True)


def predict(config, baseline, out):
    if (out / "prediction_freeze.json").exists() or (out / "label_access.json").exists():
        raise FileExistsError("This locked test has already been predicted/scored; do not replace predictions.")
    protocol = read(out / "protocol_lock.json")
    unchanged(protocol["input_sha256"])
    unchanged(read(out / "pre_call_freeze.json")["files_sha256"])
    records = read(out / "prepared_trials.json")
    builds, deployment = [], []
    for event in config["regions"]:
        dest = out / event
        cheap = archive(dest / "final_cheap_inputs.npz")
        rt = Runtime(config, baseline, event, cheap["row_indices"])
        np.testing.assert_array_equal(rt.groups, cheap["groups"])
        np.testing.assert_array_equal(rt.ids, cheap["sample_ids"])
        profile = read(dest / "cost_policy.json")["profile"]
        for number, r in enumerate([r for r in records if r["event"] == event]):
            path = Path(r["path"])
            assert not (path / "output.npz").exists(), path
            plan = archive(path / "pre_call_plan.npz")
            called = plan["called"]
            repeats = config["benchmark"]["repeats"] if benchmarked(r, config) else 1
            warmup = config["benchmark"]["warmup"] if benchmarked(r, config) else 0
            prediction, timing = live_call(rt, cheap["physical_parameters"], np.flatnonzero(called), repeats, warmup)
            final = cheap["student"].astype(float).copy()
            final[called] = prediction
            np.savez_compressed(path / "output.npz", row_indices=cheap["row_indices"], final=final,
                selected_expert=prediction, called=called)
            write_json(path / "execution.json", timing)
            route_samples = []
            if r["queried_n"]:
                model = joblib.load(path / "gain_mean.joblib")
                for _ in range(repeats):
                    start = time.perf_counter()
                    gain, planned = mean_gain_plan(model, cheap["features"], cheap["groups"], profile, .01)
                    route_samples.append((time.perf_counter()-start)*1000)
                    np.testing.assert_array_equal(gain, plan["gains"])
                    np.testing.assert_array_equal(np.sort(planned.rows), np.flatnonzero(called))
            timing_row = dict(event=event, method=r["method"], budget=r["budget"], seed=r["seed"],
                expert_ms=timing["median"]["wall_ms"], route_ms=float(np.median(route_samples)) if route_samples else 0.,
                repeats=repeats, cold_cache=True)
            deployment.append(timing_row)
            if (number+1) % 20 == 0 or number+1 == 109:
                print(f"[{event}] actual final-holdout selected expert execution {number+1}/109; labels remain sealed", flush=True)
        reference, times = live_call(rt, cheap["physical_parameters"], np.arange(len(rt.rows)),
            config["benchmark"]["repeats"], config["benchmark"]["warmup"])
        np.savez_compressed(dest / "full_expert_output.npz", row_indices=rt.rows, probabilities=reference)
        write_json(dest / "full_expert_timing.json", times)
        for r in [r for r in records if r["event"] == event]:
            output = archive(Path(r["path"]) / "output.npz")
            np.testing.assert_allclose(output["selected_expert"], reference[output["called"]], atol=3e-6, rtol=2e-5)
            np.testing.assert_array_equal(output["final"][~output["called"]], cheap["student"][~output["called"]])
        rt.verify()
        pool = archive(dest / "gain_pool.npz")
        prt = Runtime(config, baseline, event, pool["row_indices"])
        np.testing.assert_array_equal(prt.groups, pool["groups"])
        for r in [r for r in records if r["event"] == event and benchmarked(r, config)]:
            builds.append(build_benchmark(config, baseline, r, prt, pool, profile))
        prt.verify()
        print(f"[{event}] full-expert reference and live build timing frozen; labels remain sealed", flush=True)
    write_json(out / "build_benchmark.json", builds)
    write_json(out / "deployment_benchmark.json", deployment)
    unchanged(protocol["input_sha256"])
    unchanged(read(out / "pre_call_freeze.json")["files_sha256"])
    seal(out, "prediction_freeze.json", dict(status="all_final_probabilities_frozen_before_labels",
        trials=len(records), both_events_complete=True, final_labels_accessed=False,
        deployment_is_real_selected_only_inference=True, all_expert_outputs_used_only_as_frozen_comparator=True))


def quality(y, p):
    return dict(**metric_record(y, p, .5), brier=float(point_loss(y, p).mean()))


def score(config, baseline, out):
    if (out / "label_access.json").exists():
        raise FileExistsError("Final labels already opened. Preserve the original score and audit.")
    protocol = read(out / "protocol_lock.json")
    receipt = read(out / "prediction_freeze.json")
    unchanged(protocol["input_sha256"])
    unchanged(receipt["files_sha256"])
    write_json(out / "label_access.json", dict(created_utc=utc_now(), explicit_user_authorization=config["final_holdout_authorization"],
        prediction_freeze_sha256=sha256_file(out / "prediction_freeze.json"), both_events_prediction_hashes_verified=True,
        access="Only labels.npy[locked final_holdout row indices]; no fitting or further predictions after access"))
    results, all_summary = [], []
    records = read(out / "prepared_trials.json")
    for event in config["regions"]:
        dest = out / event
        cheap = archive(dest / "final_cheap_inputs.npz")
        # This is the only final-label interpretation in the experiment.
        all_labels = np.load(ROOT / baseline["dataset_root"] / event / "labels.npy", mmap_mode="r", allow_pickle=False)
        y = np.asarray(all_labels[cheap["row_indices"]]).reshape(-1).copy()
        del all_labels
        assert np.isin(y, [0, 1]).all()
        np.savez_compressed(dest / "final_labels_for_scoring.npz", row_indices=cheap["row_indices"], labels=y)
        event_records = [r for r in records if r["event"] == event]
        full = next(r for r in event_records if r["method"] == "full")
        full_metrics = quality(y, archive(Path(full["path"]) / "output.npz")["final"])
        student_metrics = quality(y, cheap["student"])
        expert_metrics = quality(y, archive(dest / "full_expert_output.npz")["probabilities"])
        denominator = student_metrics["brier"]-full_metrics["brier"]
        auc_denominator = full_metrics["auc"]-student_metrics["auc"] if full_metrics["auc"] is not None else None
        for r in event_records:
            metrics = quality(y, archive(Path(r["path"]) / "output.npz")["final"])
            result = dict(event=event, method=r["method"], budget=r["budget"], seed=r["seed"], status=r["status"],
                queried_n=r["queried_n"], actual_profile_fraction=r["actual_profile_fraction"],
                call_rate=r["call_rate"], **metrics,
                brier_improvement_retained=(student_metrics["brier"]-metrics["brier"])/denominator if denominator > 1e-12 else None,
                auc_improvement_retained=(metrics["auc"]-student_metrics["auc"])/auc_denominator if auc_denominator is not None and auc_denominator > 1e-12 else None,
                brier_retention_reason="" if denominator > 1e-12 else "Full mean router does not improve student Brier; retention undefined")
            results.append(result)
        for method, metrics, call in (("student", student_metrics, 0.), ("full_expert", expert_metrics, 1.)):
            results.append(dict(event=event, method=method, budget=0. if method == "student" else 1., seed=420,
                status="endpoint", queried_n=0, actual_profile_fraction=0., call_rate=call, **metrics,
                brier_improvement_retained=None, auc_improvement_retained=None, brier_retention_reason="endpoint"))
        event_results = [r for r in results if r["event"] == event]
        for method, budget in dict.fromkeys((r["method"], r["budget"]) for r in event_results):
            same = [r for r in event_results if r["method"] == method and r["budget"] == budget]
            summary = dict(event=event, method=method, budget=budget, n_seeds=len(same),
                n_samples=len(y), positives=int(y.sum()), negatives=int(len(y)-y.sum()),
                sd_ddof=1, complete=all(r["status"] in ("ok", "endpoint") for r in same),
                brier_retention_reason=same[0]["brier_retention_reason"])
            for key in ("auc", "ap", "brier", "f1", "binary_accuracy", "balanced_accuracy", "precision", "recall", "fpr",
                        "actual_profile_fraction", "queried_n", "call_rate", "brier_improvement_retained", "auc_improvement_retained"):
                values = [r[key] for r in same]
                summary[key+"_mean"] = float(np.mean(values)) if all(v is not None for v in values) else None
                summary[key+"_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 and all(v is not None for v in values) else None
            all_summary.append(summary)
        print(f"[{event}] final labels scored once: n={len(y)}, positives={int(y.sum())}, "
              f"student AUC={student_metrics['auc']:.6f}, full mean AUC={full_metrics['auc']:.6f}, "
              f"student Brier={student_metrics['brier']:.6f}, full mean Brier={full_metrics['brier']:.6f}", flush=True)
    write_json(out / "metrics_by_seed.json", results)
    write_csv(out / "metrics_by_seed.csv", results)
    write_json(out / "summary.json", all_summary)
    write_csv(out / "summary.csv", all_summary)
    unchanged(protocol["input_sha256"])
    unchanged(receipt["files_sha256"])
    write_json(out / "score_receipt.json", dict(completed_utc=utc_now(), status="scored",
        predictions_and_inputs_unchanged=True, final_labels_used_only_for_metrics=True,
        label_access_sha256=sha256_file(out / "label_access.json"), scored_records=len(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params/final_holdout_gain_20260921.json")
    parser.add_argument("--stage", required=True, choices=("prepare", "predict", "score"))
    args = parser.parse_args()
    cfg_path = (ROOT / args.config).resolve()
    cfg, base, destination = setup(cfg_path)
    with threadpool_limits(limits=cfg["benchmark"]["threads"]):
        if args.stage == "prepare":
            prepare(cfg, base, destination, cfg_path)
        else:
            {"predict": predict, "score": score}[args.stage](cfg, base, destination)
