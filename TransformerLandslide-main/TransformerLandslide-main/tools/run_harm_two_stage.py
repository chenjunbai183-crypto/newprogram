"""Spatial harm-constrained routing with frozen original student/expert models."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
import torch

from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file
from src.harm_data import (ReplayExecutor, equal, evaluation_reference, fit_fold,
                           load_event, read_json, read_npz)
from src.harm_evaluation import protection_metrics, score_output
from src.harm_routing import (FrozenOutput, RoutingPlan, SolverSettings, allocate,
                             arbitrate, execute_sealed, predict_pre, seal_plan)
from src.harm_runtime import FrozenRuntime


def method_specs(budgets):
    specs = [("student", "student", None, False), ("full_expert", "full_expert", None, False),
             ("mean_route", "mean_route", None, False), ("mean_route_post", "mean_route", None, True)]
    for budget in budgets:
        tag = "infinite" if budget is None else format(budget, ".10g")
        for post in (False, True):
            specs.append(("harm_" + tag + ("_post" if post else ""), "harm_route", budget, post))
    return specs


def solver_settings(config):
    return SolverSettings(**{key: config[key] for key in SolverSettings.__slots__})


def validate_config(config):
    solver_settings(config)
    if config["execution_mode"] not in ("replay", "execute"):
        raise ValueError("execution_mode must be replay or execute.")
    if (config["select_best_budget"] or config["final_holdout_access"]
            or config["post_threshold"] != 0 or config["cost"]["reprofile"]
            or config["cost"]["warm_groups"] or config["benchmark"]["device"] != "cpu"):
        raise ValueError("First version: fixed post threshold, cold CPU runs, no selection/holdout/reprofiling.")
    if (config["cost"]["lambda_cost"] != "legacy_equivalent_kappa_times_Cref_div_N"
            or config["cost"]["kappa"] != "minimum_brier_gain_div_profiled_row_ms"
            or config["cost"]["profile_filename"] != "cost_profile.json"
            or config["protection_region"]["definition"] != "original_label_free_10km_spatial_block"
            or config["protection_region"]["block_size_m"] != 10000):
        raise ValueError("Unsupported cost or protection-region convention.")
    budgets = config["harm_budgets"]
    if (None not in budgets or len(set(budgets)) != len(budgets)
            or any(b is not None and (not np.isfinite(b) or b < 0) for b in budgets)):
        raise ValueError("Unique nonnegative finite budgets plus null are required.")
    bench = config["benchmark"]
    if any(not isinstance(bench[k], int) or bench[k] < (0 if k == "warmup" else 1)
           for k in ("threads", "batch_size", "warmup", "repeats")):
        raise ValueError("Invalid benchmark settings.")
    if bench["enabled"] and config["execution_mode"] != "execute":
        raise ValueError("Replay cannot report real inference benchmarks.")
    if len(set(config["regions"])) != len(config["regions"]) or not config["regions"]:
        raise ValueError("Unique nonempty regions required.")
    if any(config[k]["random_state"] != config["random_state"] for k in ("gain_model", "harm_model", "post_model")):
        raise ValueError("Forest seeds must match the fixed random_state.")


def make_plan(batch, mu, harm, cost, family, budget, settings):
    if family in ("student", "full_expert"):
        called = np.full(len(batch.student), family == "full_expert", bool)
        return RoutingPlan(called, mu, harm, cost.total(called, batch.shared_group_ids), (), ())
    return allocate(batch, mu, harm, cost, budget if family == "harm_route" else None, settings)


def run_once(data, positions, batch, sealed, plan, family, budget, post, models, runtime, config):
    gain_model, harm_model, post_model = models
    routed = family in ("mean_route", "harm_route")
    components = {key: None for key in ("common_inverse_ms", "student_head_ms", "pre_feature_ms",
        "pre_prediction_ms", "allocation_repair_ms", "expert_execution_ms", "encoding_ms",
        "local_expert_ms", "post_feature_arbitration_ms", "total_components_ms")}
    actual_groups, actual_rows, common_rows, encoded_ids, executed_positions = None, None, None, None, None
    if runtime is not None:
        common = runtime.common(positions, family != "full_expert", routed)
        common_rows = common["common_rows_executed"]
        for key in ("common_inverse_ms", "student_head_ms", "pre_feature_ms"):
            components[key] = common[key]
        components["pre_prediction_ms"], components["allocation_repair_ms"] = 0., 0.
        if routed:
            start = time.perf_counter()
            # Independently charge model predictions to each measured method run.
            live_mu = gain_model.predict(batch.features)
            live_harm = harm_model.predict(batch.features) if family == "harm_route" else plan.harm
            components["pre_prediction_ms"] = (time.perf_counter() - start) * 1000
            equal(live_mu, plan.mu, "execute gain predictions")
            if family == "harm_route":
                equal(live_harm, plan.harm, "execute harm predictions")
            start = time.perf_counter()
            live_plan = make_plan(batch, live_mu, live_harm, data.cost, family, budget, solver_settings(config))
            components["allocation_repair_ms"] = (time.perf_counter() - start) * 1000
            equal(live_plan.called, plan.called, "execute vs frozen call plan")
        executor = runtime.fresh_executor()
        inference_elapsed = []
        def timed_expert(local):
            start = time.perf_counter()
            values = executor(positions[local])
            inference_elapsed.append((time.perf_counter() - start) * 1000)
            return values
        # Seal hashing/NPZ reading happen outside the timed expert callback.
        executed = execute_sealed(batch, sealed, timed_expert)
        components["expert_execution_ms"] = sum(inference_elapsed)
        actual_groups, actual_rows = len(executor.encoded_groups), len(executor.predicted_rows)
        encoded_ids, executed_positions = list(executor.encoded_groups), list(executor.predicted_rows)
        expected_rows = positions[np.flatnonzero(plan.called)].tolist()
        if executor.predicted_rows != expected_rows:
            raise ValueError("Executor ran unexpected positions.")
        if len(set(executor.encoded_groups)) != actual_groups:
            raise ValueError("A group was encoded more than once.")
        expected_groups = set(map(int, batch.shared_group_ids[plan.called]))
        if set(executor.encoded_groups) != expected_groups:
            raise ValueError("Executor did not use precisely the planned cold groups.")
        components["encoding_ms"], components["local_expert_ms"] = executor.encoding_ms, executor.row_ms
    else:
        executor = ReplayExecutor(data, positions)
        executed = execute_sealed(batch, sealed, executor)
        if executor.predicted_rows != np.flatnonzero(plan.called).tolist():
            raise ValueError("Replay fetched unplanned positions.")
    start = time.perf_counter()
    output = arbitrate(batch, executed, post_model if post else None, config["post_threshold"])
    if runtime is not None:
        components["post_feature_arbitration_ms"] = (time.perf_counter() - start) * 1000 if post else 0.
        components["total_components_ms"] = sum(components[key] for key in (
            "common_inverse_ms", "student_head_ms", "pre_feature_ms", "pre_prediction_ms",
            "allocation_repair_ms", "expert_execution_ms", "post_feature_arbitration_ms"))
    groups = len(np.unique(batch.shared_group_ids[output.called]))
    cref = data.cost.total(np.ones(len(batch.student), bool), batch.shared_group_ids)
    log = dict(execution_mode=config["execution_mode"], called_n=int(output.called.sum()),
        accepted_n=int(output.accepted.sum()), call_rate=float(output.called.mean()),
        adoption_rate=float(output.accepted.mean()), planned_encoding_count=groups,
        actual_encoding_count=actual_groups, actual_local_forward_rows=actual_rows,
        actual_encoded_group_ids=encoded_ids, actual_executed_source_positions=executed_positions,
        actual_local_forward_batches=(int(np.ceil(actual_rows/config["benchmark"]["batch_size"]))
                                      if runtime is not None else None),
        replay_probability_rows=int(output.called.sum()) if runtime is None else 0,
        additional_expert_proxy_ms=plan.modeled_cost_ms, full_expert_proxy_ms=cref,
        cost_weight_brier_per_ms=data.cost.kappa, normalized_lambda_cost=data.cost.kappa * cref / len(batch.student),
        common_rows_executed=common_rows, cache_initial_state="empty independent method/fold/repetition",
        real_timing_missing_reason="replay uses cached probabilities, not expert inference" if runtime is None else "",
        **components)
    return output, log


def save_output(path, batch, positions, rows, fold, plan, output):
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, sample_id=batch.sample_ids, row_index=rows,
            source_position=positions, fold_id=np.full(len(rows), fold),
            shared_group_id=batch.shared_group_ids, protection_region_id=batch.protection_region_ids,
            pS=batch.student, pE=output.expert, mu_pre=plan.mu, harm_pre=plan.harm,
            called=output.called, post_gain=output.post_gain, accepted=output.accepted, p_final=output.final)


def concatenate_outputs(outputs):
    return FrozenOutput(*(np.concatenate([getattr(o, key) for o in outputs]) for key in FrozenOutput.__slots__))


def run_event(event, root, out, config, manifest):
    print(f"[{event}] checking frozen baseline and spatial folds", flush=True)
    data = load_event(root, config, event)
    dest = out / event
    dest.mkdir()
    # Online input snapshot contains neither labels nor expert probabilities.
    np.savez_compressed(dest / "online_inputs.npz", sample_ids=data.batch.sample_ids, row_indices=data.rows,
        features=data.batch.features, student=data.batch.student, groups=data.batch.shared_group_ids,
        blocks=data.batch.protection_region_ids, xy=data.xy)
    write_json(dest / "provenance.json", data.provenance)
    manifest["input_sha256"].update({str(p.resolve()): sha256_file(p) for p in data.input_paths})
    manifest["events"][event] = {"available_evaluation_n": len(data.rows), **data.provenance}
    runtime = FrozenRuntime(root, data, event, config) if config["execution_mode"] == "execute" else None
    if runtime is not None:
        # Do not hash/read whole covariate arrays containing reserved rows. Their
        # historical whole-file hashes are in the baseline lock; snapshot only
        # the permitted rows actually used by this run.
        manifest["events"][event]["runtime_model_and_file_load_ms_excluded"] = runtime.load_ms
        manifest["events"][event]["runtime_selected_static_sha256"] = __import__("hashlib").sha256(runtime.raw.tobytes()).hexdigest()
    specs = method_specs(config["harm_budgets"])
    folded_outputs = {key: [] for key, _, _, _ in specs}
    labels_parts, reference_parts, position_parts, fold_parts, harm_parts = [], [], [], [], []
    costs, method_files = [], []
    for fold in config["fold_ids"]:
        train, positions, buffer = data.splits[fold]
        current = dest / f"fold_{fold}"
        gain_model, harm_model, post_model, fit_audit = fit_fold(data, fold, current, config)
        write_json(current / "training_audit.json", fit_audit)
        models = gain_model, harm_model, post_model
        batch = data.batch.take(positions)
        mu, harm = predict_pre(batch, gain_model, harm_model)
        plans = {}
        for _, family, budget, _ in specs:
            if (family, budget) not in plans:
                start = time.perf_counter()
                plan = make_plan(batch, mu, harm, data.cost, family, budget, solver_settings(config))
                plans[family, budget] = plan
                key = family + ("_infinite" if budget is None else "_" + str(budget))
                write_json(current / (key + "_solver_trace.json"), {"offline_planning_ms": (time.perf_counter()-start)*1000,
                    "trace": plan.trace, "region_checks": plan.region_checks, "optimality_claim": False})
        equal(plans["mean_route", None].called, plans["harm_route", None].called, "infinite budget exact legacy")
        receipts = []
        for key, family, budget, post in specs:
            method_dir = current / key
            method_dir.mkdir()
            plan = plans[family, budget]
            sealed = seal_plan(method_dir / "pre_call_plan.npz", batch, plan)
            write_json(method_dir / "pre_call_plan.json", dict(created_utc=utc_now(), sha256=sealed.digest,
                uses_test_labels=False, uses_expert_outputs=False, family=family, budget=budget,
                called_n=int(plan.called.sum()), modeled_cost_ms=plan.modeled_cost_ms,
                groups_to_encode=np.unique(batch.shared_group_ids[plan.called]).tolist()))
            repetitions = config["benchmark"]["repeats"] if config["benchmark"]["enabled"] else 1
            warmups = config["benchmark"]["warmup"] if config["benchmark"]["enabled"] else 0
            retained = None
            executions = []
            for iteration in range(-warmups, repetitions):
                output, log = run_once(data, positions, batch, sealed, plan, family, budget, post, models, runtime, config)
                log.update(repetition=iteration, is_warmup=iteration < 0, event=event, fold_id=fold,
                    method=family + ("_post" if post else ""), budget=budget, budget_key="infinite" if budget is None else str(budget),
                    post=post, method_key=key, pre_call_plan_sha256=sealed.digest)
                executions.append(log)
                if iteration >= 0:
                    costs.append({k: v for k, v in log.items() if k not in
                        ("actual_encoded_group_ids", "actual_executed_source_positions")})
                    if retained is None:
                        retained = output
                    else:
                        equal(output.called, retained.called, "benchmark called mask")
                        equal(output.accepted, retained.accepted, "benchmark accepted mask")
                        np.testing.assert_allclose(output.final, retained.final, atol=config["execution_atol"], rtol=config["execution_rtol"])
            write_json(method_dir / "execution_log.json", executions)
            write_json(method_dir / "arbitration_plan.json", dict(post=post, post_threshold=config["post_threshold"],
                accepted_local_positions=np.flatnonzero(retained.accepted).tolist(), called_n=int(retained.called.sum()),
                accepted_n=int(retained.accepted.sum()), expert_cost_is_sunk=True, uses_test_labels=False))
            receipt = method_dir / "frozen_output.npz"
            save_output(receipt, batch, positions, data.rows[positions], fold, plan, retained)
            receipts.append(receipt)
            folded_outputs[key].append(retained)
            method_files.append(dict(event=event, fold_id=fold, method_key=key, family=family, budget=budget,
                                     post=post, file=str(receipt.relative_to(out)), sha256=sha256_file(receipt)))
        # Label/evaluation capability is activated only here, after all methods.
        labels, reference = evaluation_reference(data, positions, receipts)
        for outputs in folded_outputs.values():
            output = outputs[-1]
            np.testing.assert_allclose(output.expert[output.called], reference[output.called],
                                       atol=config["execution_atol"], rtol=config["execution_rtol"])
        np.savez_compressed(current / "offline_evaluation_reference.npz", sample_ids=batch.sample_ids,
                            labels=labels, expert=reference, uses_test_labels=True, deployable=False)
        labels_parts.append(labels)
        reference_parts.append(reference)
        position_parts.append(positions)
        fold_parts.append(np.full(len(positions), fold))
        harm_parts.append(harm)
        print(f"[{event}] fold {fold}: train={len(train)}, eval={len(positions)}, buffer={len(buffer)}, "
              f"mean_calls={plans['mean_route', None].called.sum()}, all {len(specs)} methods frozen", flush=True)
    positions, folds, labels, reference, predicted_harm = map(np.concatenate,
        (position_parts, fold_parts, labels_parts, reference_parts, harm_parts))
    batch = data.batch.take(positions)
    comparisons, diagnostics, regional, point_tables = [], [], [], []
    for key, family, budget, post in specs:
        output = concatenate_outputs(folded_outputs[key])
        record, oracle, gain = score_output(labels, batch.student, reference, output)
        meta = dict(event=event, method=family + ("_post" if post else ""), method_key=key,
            budget=budget, budget_key="infinite" if budget is None else str(budget), post=post,
            scope=config["run_mode"], fold_count=len(config["fold_ids"]))
        comparisons.append({**meta, **record})
        if family in ("mean_route", "harm_route") and not post:
            diagnostics.append({**meta, "diagnostic": "oracle_post", **oracle})
        regional.extend({**meta, **row} for row in protection_metrics(labels, batch.student, output, gain,
            predicted_harm, batch.protection_region_ids, folds, budget, config["feasibility_tolerance"]))
        frame = pd.DataFrame(dict(sample_id=batch.sample_ids, fold_id=folds,
            shared_group_id=batch.shared_group_ids, protection_region_id=batch.protection_region_ids,
            pS=batch.student, pE=output.expert, harm_pre=predicted_harm,
            called=output.called, post_gain=output.post_gain, accepted=output.accepted, p_final=output.final))
        frame["mu_pre"] = np.concatenate([read_npz(out / item["file"], ["mu_pre"])["mu_pre"]
            for item in method_files if item["method_key"] == key])
        for name, value in meta.items():
            frame[name] = np.nan if value is None else value
        point_tables.append(frame)
    pd.concat(point_tables, ignore_index=True).to_csv(dest / "point_results.csv", index=False, encoding="utf-8-sig")
    manifest["events"][event]["evaluated_n"] = len(positions)
    manifest["method_files"].extend(method_files)
    return comparisons, diagnostics, regional, costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params/harm_two_stage_20260921.json")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--execution-mode", choices=["replay", "execute"])
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output-dir", help="New, nonexistent result directory; default adds a UTC run ID")
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve()
    config = read_json(config_path)
    if args.execution_mode:
        config["execution_mode"] = args.execution_mode
    if args.benchmark:
        config["benchmark"]["enabled"] = True
    config["run_mode"] = args.mode
    config["fold_ids"] = config["smoke"]["fold_ids"] if args.mode == "smoke" else list(range(4))
    if (not config["fold_ids"] or len(set(config["fold_ids"])) != len(config["fold_ids"])
            or any(not isinstance(f, int) or f not in range(4) for f in config["fold_ids"])):
        raise ValueError("Invalid smoke fold IDs.")
    validate_config(config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (ROOT / args.output_dir if args.output_dir else ROOT / config["output_dir"] /
           f"{args.mode}_{config['execution_mode']}_{stamp}").resolve()
    historical = (ROOT / config["baseline_output_dir"]).resolve()
    if out == historical or historical in out.parents or out in historical.parents:
        raise ValueError("New output must be separate from historical baseline.")
    out.mkdir(parents=True, exist_ok=False)
    config["resolved_output_dir"] = str(out)
    write_json(out / "resolved_config.json", config)
    np.random.seed(config["random_state"])
    torch.manual_seed(config["random_state"])
    torch.set_num_threads(config["benchmark"]["threads"])
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    source_files = sorted((ROOT / "src").glob("*.py")) + [Path(__file__), ROOT / "tools/verify_harm_two_stage.py",
                    ROOT / "tests/test_harm_two_stage.py", ROOT / "HARM_TWO_STAGE.md"]
    manifest = dict(created_utc=utc_now(), status="running", execution_mode=config["execution_mode"],
        code_version=revision.stdout.strip() if revision.returncode == 0 else "no committed HEAD; use code_sha256",
        code_sha256={str(p): sha256_file(p) for p in source_files},
        input_sha256={str(config_path): sha256_file(config_path)}, events={}, method_files=[],
        hardware=dict(platform=platform.platform(), processor=platform.processor(), python=sys.version,
                      numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                      threads=config["benchmark"]["threads"], batch_size=config["benchmark"]["batch_size"]),
        timing_scope=dict(kind="loaded-model components", file_loading_included=False, model_loading_included=False,
            logging_included=False, offline_expert_preparation_included=False, profiling_included=False,
            forest_training_included=False, end_to_end_deployment_measured=False,
            routed_context="full original unlabelled validation map recomputed independently per fold/method/repetition",
            canonical_inputs="original frozen student and inverse exports; fresh CPU common outputs checked for tolerance",
            component_total_excludes_validation_and_artifact_io=True),
        budget_selection=False, final_holdout_access=False, model_training_updates_student_expert=0)
    write_json(out / "manifest.json", manifest)
    tables = [[], [], [], []]
    with threadpool_limits(limits=config["benchmark"]["threads"]):
        for event in config["regions"]:
            results = run_event(event, ROOT, out, config, manifest)
            for table, records in zip(tables, results):
                table.extend(records)
            write_json(out / "manifest.json", manifest)
    for name, records in zip(("comparison", "oracle_diagnostics", "region_harm_metrics", "cost_breakdown"), tables):
        pd.DataFrame(records).to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
        write_json(out / (name + ".json"), records)
    for path, digest in manifest["input_sha256"].items():
        if sha256_file(path) != digest:
            raise ValueError(f"Input changed during experiment: {path}")
    manifest["historical_inputs_unchanged"] = True
    manifest["status"] = "frozen_pending_independent_verification"
    manifest["completed_utc"] = utc_now()
    write_json(out / "manifest.json", manifest)
    (out / "README.md").write_text((ROOT / "HARM_TWO_STAGE.md").read_text(encoding="utf-8"), encoding="utf-8")
    from verify_harm_two_stage import verify
    verification = verify(out)
    write_json(out / "independent_verification.json", verification)
    manifest["status"] = "complete"
    write_json(out / "manifest.json", manifest)
    print(f"COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()
