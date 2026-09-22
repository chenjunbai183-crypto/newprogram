"""Run the locked mean router with hidden-pool active expert profiling."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from src.active_gain import (METHODS, ProfilingCost, acquire, decision_statistics,
                             fit_ensemble, initial_queries)
from src.active_gain_oracle import HiddenGainOracle
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from src.harm_data import load_event, read_json, equal, evaluation_reference, ReplayExecutor
from src.harm_evaluation import quality
from src.parameter_gain import mean_gain_plan


def trial_key(method, budget, seed):
    return f"{method}/b{int(round(budget*100)):03d}/s{seed}"


def run_trial(data, fold, folder, config, method, fraction, seed):
    folder.mkdir(parents=True)
    train, test, _ = data.splits[fold]
    x = data.batch.features[train]
    groups = data.batch.shared_group_ids[train]
    blocks = data.batch.protection_region_ids[train]
    cost = ProfilingCost(data.cost.row_ms, dict(data.cost.setup_ms))
    full_cost = cost.total(np.arange(len(train)), groups)
    budget_ms = fraction*full_cost
    oracle = HiddenGainOracle(data, fold, budget_ms)
    queried, targets, rounds = np.empty(0, int), np.empty(0), []
    time_fields = ("ensemble_fit_ms", "ensemble_prediction_ms", "decision_planning_ms",
                   "acquisition_selection_ms", "oracle_replay_io_ms", "final_router_fit_ms")
    times = dict.fromkeys(time_fields, 0.)
    feasible = budget_ms+1e-10 >= cost.minimum(groups)
    start = time.perf_counter()
    selected = (np.arange(len(train)) if method == "full" else
                initial_queries(groups, blocks, cost, budget_ms, seed, config["seed_rows"]))
    times["acquisition_selection_ms"] += (time.perf_counter()-start)*1000
    round_id = 0
    while len(selected):
        query_path = folder / f"query_{round_id:03d}.npz"
        # Durable selection precedes the oracle's read of these expert answers.
        np.savez_compressed(query_path, selected_local_positions=selected,
                            selected_positions=train[selected], queried_before=queried)
        start = time.perf_counter()
        answers = oracle.reveal(selected, query_path)
        oracle_ms = (time.perf_counter()-start)*1000
        times["oracle_replay_io_ms"] += oracle_ms
        queried = np.r_[queried, selected]
        targets = np.r_[targets, answers]
        order = np.argsort(queried)
        queried, targets = queried[order], targets[order]
        round_record = dict(round=round_id, query_path=query_path.name,
            query_sha256=sha256_file(query_path), queried_n=len(queried), batch_n=len(selected),
            cumulative_profile_ms=oracle.spent_ms, opened_groups=np.unique(groups[queried]).tolist())
        if round_id:
            round_record.update(acquisition_audit)
        rounds.append(round_record)
        round_id += 1
        if method == "full" or len(queried) == len(train):
            break
        unknown = np.ones(len(train), bool)
        unknown[queried] = False
        opened = set(groups[queried])
        least = min(cost.row_ms+(0 if g in opened else cost.setup_ms[g]) for g in np.unique(groups[unknown]))
        if oracle.spent_ms+least > budget_ms+1e-9:
            break
        statistics = None
        if method not in ("random", "spatial_random"):
            forecasts, fit_ms, predict_ms = fit_ensemble(x, queried, targets, config, seed, round_id)
            times["ensemble_fit_ms"] += fit_ms
            times["ensemble_prediction_ms"] += predict_ms
            start = time.perf_counter()
            if method == "decision_shared_spatial":
                statistics = decision_statistics(forecasts, x, groups, data.profile, config["minimum_brier_gain"])
            else:
                statistics = dict(mean=forecasts.mean(axis=0), std=forecasts.std(axis=0, ddof=1))
            times["decision_planning_ms"] += (time.perf_counter()-start)*1000
            if method == "decision_shared_spatial":
                np.savez_compressed(folder / f"decision_{round_id:03d}.npz", forecasts=forecasts,
                                    q=statistics["q"], instability=statistics["instability"])
        start = time.perf_counter()
        selected, audit = acquire(method, queried, groups, blocks, cost, budget_ms,
                                   seed, round_id, config, statistics)
        times["acquisition_selection_ms"] += (time.perf_counter()-start)*1000
        acquisition_audit = dict(zero_information_fallback=audit["zero_information_fallback"],
            selected_utility=audit["selected_utility"].tolist(),
            ensemble_fit_rows=len(queried) if statistics is not None else 0,
            decision_scope="all legal training-pool positions" if method == "decision_shared_spatial" else None)
    if feasible and not len(queried):
        raise AssertionError("Feasible budget failed to query a seed")
    np.savez_compressed(folder / "observed_training.npz", local_positions=queried,
        positions=train[queried], sample_ids=data.batch.sample_ids[train[queried]], observed_gain=targets)
    model = None
    if len(queried):
        start = time.perf_counter()
        model = ExtraTreesRegressor(**config["gain_model"]).fit(x[queried], targets)
        times["final_router_fit_ms"] = (time.perf_counter()-start)*1000
        joblib.dump(model, folder / "gain_mean.joblib")
        mu, plan = mean_gain_plan(model, data.batch.features[test], data.batch.shared_group_ids[test],
                                  data.profile, config["minimum_brier_gain"])
        called = np.zeros(len(test), bool)
        called[plan.rows] = True
    else:
        # This is an explicitly marked infeasible-budget endpoint, not a trained router.
        mu, called = np.zeros(len(test)), np.zeros(len(test), bool)
    if method == "full":
        with np.load(data.baseline_folder/f"fold_{fold}"/"pre_call_plan.npz", allow_pickle=False) as original:
            equal(mu, original["gains"], "full refit matches original mean forecasts exactly")
            equal(np.flatnonzero(called), original["selected_local_positions"], "full refit exact mean calls")
    plan_path = folder / "pre_call_plan.npz"
    np.savez_compressed(plan_path, positions=test, gains=mu, called=called,
                        selected_positions=test[called])
    # Only the selected expert slice reaches prediction replay after plan saving.
    executor = ReplayExecutor(data, test)
    expert = np.full(len(test), np.nan)
    expert[called] = executor(np.flatnonzero(called)) if called.any() else np.empty(0)
    final = np.where(called, expert, data.batch.student[test])
    output_path = folder / "output.npz"
    np.savez_compressed(output_path, positions=test, sample_ids=data.batch.sample_ids[test],
        student=data.batch.student[test], expert=expert, final=final, called=called, gains=mu)
    acquisition_ms = sum(times[k] for k in ("ensemble_fit_ms", "ensemble_prediction_ms",
                                            "decision_planning_ms", "acquisition_selection_ms"))
    record = dict(method=method, budget=fraction, seed=seed, fold=fold,
        status="ok" if feasible else "infeasible_first_group_activation",
        train_n=len(train), test_n=len(test), queried_n=len(queried), query_rounds=len(rounds),
        queried_fraction=len(queried)/len(train), profile_cost_ms=oracle.spent_ms,
        full_profile_cost_ms=full_cost, actual_profile_fraction=oracle.spent_ms/full_cost,
        minimum_feasible_fraction=cost.minimum(groups)/full_cost, budget_ms=budget_ms,
        activated_groups=len(np.unique(groups[queried])),
        available_groups=len(np.unique(groups)),
        deployment_expert_proxy_ms=data.cost.total(called, data.batch.shared_group_ids[test]),
        deployment_calls=int(called.sum()), acquisition_ms=acquisition_ms,
        build_proxy_plus_measured_controller_ms=oracle.spent_ms+acquisition_ms+times["final_router_fit_ms"],
        **times, rounds=rounds, plan_sha256=sha256_file(plan_path), output_sha256=sha256_file(output_path),
        output_path=str(output_path), model_path=str(folder/"gain_mean.joblib") if model else None,
        deployment_changed=False, full_baseline_exact=(method == "full"))
    write_json(folder / "trial.json", record)
    return record


def run_event(event, out, config, manifest):
    data = load_event(ROOT, config, event)
    dest = out/event
    dest.mkdir()
    write_json(dest/"cost_profile.json", data.profile)
    write_json(dest/"provenance.json", data.provenance)
    np.savez_compressed(dest/"online_inputs.npz", sample_ids=data.batch.sample_ids, features=data.batch.features,
        student=data.batch.student, groups=data.batch.shared_group_ids, blocks=data.batch.protection_region_ids,
        xy=data.xy, rows=data.rows)
    manifest["input_sha256"].update({str(p.resolve()): sha256_file(p) for p in data.input_paths})
    write_json(out/"manifest.json", manifest)
    records = []
    for fold in config["fold_ids"]:
        folder = dest/f"fold_{fold}"
        folder.mkdir()
        train, test, buffer = data.splits[fold]
        np.savez_compressed(folder/"split.npz", train_positions=train, test_positions=test, buffer_positions=buffer)
        fold_records = []
        # Complete every hidden-pool trajectory before opening the full reference.
        for seed in config["seeds"]:
            for method in config["methods"]:
                for budget in config["budgets"]:
                    if budget == 1.:
                        continue
                    target = folder/trial_key(method, budget, seed)
                    record = run_trial(data, fold, target, config, method, budget, seed)
                    record["event"] = event
                    fold_records.append(record)
                print(f"[{event} fold={fold} seed={seed}] {method}: budgets completed", flush=True)
        record = run_trial(data, fold, folder/trial_key("full", 1., 420), config, "full", 1., 420)
        record["event"] = event
        fold_records.append(record)
        labels, reference = evaluation_reference(data, test, [r["output_path"] for r in fold_records])
        np.savez_compressed(folder/"offline_evaluation.npz", positions=test, labels=labels, expert=reference)
        for record in fold_records:
            with np.load(record["output_path"], allow_pickle=False) as saved:
                called = saved["called"]
                equal(saved["expert"][called], reference[called], "selected replay expert identity")
                record.update(quality(labels, saved["final"]))
        records.extend(fold_records)
        write_json(dest/"fold_records.json", records)
        print(f"[{event} fold={fold}] {len(fold_records)} outputs frozen and evaluated; full baseline exact", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params/active_gain_20260921.json")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--output")
    args = parser.parse_args()
    path = ROOT/args.config
    config = read_json(path)
    if config["methods"] != list(METHODS) or config["final_holdout_access"] or config["select_using_outer_labels"]:
        raise ValueError("Invalid experimental boundary")
    if args.mode == "smoke":
        config.update(fold_ids=[0], seeds=[42], budgets=[.05, .20, .40, 1.])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (ROOT/args.output).resolve() if args.output else ROOT/config["output_dir"]/f"{args.mode}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    config["mode"] = args.mode
    write_json(out/"resolved_config.json", config)
    sources = [ROOT/p for p in ("src/active_gain.py", "src/active_gain_oracle.py", "src/parameter_gain.py",
        "src/computation_gain.py", "tools/run_active_gain.py", "tools/verify_active_gain.py")]
    manifest = dict(created_utc=utc_now(), status="running", input_sha256={str(path):sha256_file(path)},
        code_sha256={str(p):sha256_file(p) for p in sources},
        base_model_updates=0, deployment_planner_modified=False, final_holdout_access=False,
        profiling_mode="hidden selected-only replay of pre-existing expert predictions",
        expert_profiling_cost_kind="linear shared-cost proxy, not saved real wall time",
        acquisition_timing_kind="measured serial CPU controller; disk audit and oracle replay excluded",
        budget_policy="independent trajectories, common seed pool per seed/budget/method",
        hardware=dict(platform=platform.platform(), python=sys.version, threads=config["benchmark"]["threads"]))
    write_json(out/"manifest.json", manifest)
    records = []
    start = time.perf_counter()
    with threadpool_limits(limits=config["benchmark"]["threads"]):
        for event in config["regions"]:
            records.extend(run_event(event, out, config, manifest))
            write_json(out/"fold_records.json", records)
    manifest["wall_seconds_including_io_and_audit"] = time.perf_counter()-start
    for name, digest in manifest["input_sha256"].items():
        if sha256_file(name) != digest:
            raise AssertionError(f"Frozen input changed: {name}")
    manifest["status"] = "frozen_pending_verification"
    write_json(out/"manifest.json", manifest)
    from verify_active_gain import verify
    verification = verify(out)
    write_json(out/"verification.json", verification)
    manifest["status"] = "verified"
    write_json(out/"manifest.json", manifest)
    from summarize_active_gain import summarize
    summarize(out)
    print(f"Verified active profiling results: {out}", flush=True)


if __name__ == "__main__":
    main()
