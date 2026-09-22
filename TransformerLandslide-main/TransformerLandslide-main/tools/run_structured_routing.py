"""Train only lightweight routing policies, freeze hard plans, then execute/score."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file
from src.harm_data import ReplayExecutor, equal, evaluation_reference, load_event, read_json
from src.harm_evaluation import quality
from src.harm_runtime import FrozenRuntime
from src.parameter_gain import mean_gain_plan
from src.structured_routing import (VARIANTS, StructuredPlan, StructuredRouter, execute_hard_plan,
                                   seal_structured_plan, train_policy)
from src.structured_training import prepare_fold


def baseline_plan(batch, mu, cost, called):
    return StructuredPlan(called, batch.shared_group_ids, np.ones(len(called)), called.astype(float), mu,
                          cost.total(called, batch.shared_group_ids))


def measured_run(data, positions, batch, sealed, plan, method, model, gain_model, runtime, config):
    repetitions = config["benchmark"]["repeats"] if runtime else 1
    warmups = config["benchmark"]["warmup"] if runtime else 0
    runs, retained = [], None
    for iteration in range(-warmups, repetitions):
        record = dict(iteration=iteration, warmup=iteration < 0, cache="independent empty cache",
            common_inverse_ms=None, student_head_ms=None, pre_feature_ms=None,
            mean_gain_ms=None, policy_plan_ms=None, expert_ms=None, total_components_ms=None,
            encoding_ms=None, row_forward_ms=None, actual_encoding_count=None, actual_row_count=None)
        if runtime:
            common = runtime.common(positions, method != "full_expert", method not in ("student", "full_expert"))
            for key in ("common_inverse_ms", "student_head_ms", "pre_feature_ms"):
                record[key] = common[key]
            record["mean_gain_ms"], record["policy_plan_ms"] = 0., 0.
            if method not in ("student", "full_expert"):
                start = time.perf_counter()
                mu = gain_model.predict(batch.features)
                record["mean_gain_ms"] = (time.perf_counter() - start) * 1000
                equal(mu, plan.mean_gain, "live gain")
                start = time.perf_counter()
                if model:
                    live = model.plan(batch, mu, data.cost).called
                else:
                    # Time only allocation here; mean prediction is already billed.
                    from src.computation_gain import plan_calls
                    allocation = plan_calls(mu, batch.shared_group_ids, data.cost.row_ms,
                                            data.profile["setup_ms"], cost_weight=data.cost.kappa)
                    live = np.zeros(len(mu), bool)
                    live[allocation.rows] = True
                record["policy_plan_ms"] = (time.perf_counter() - start) * 1000
                equal(live, plan.called, "live plan")
            executor = runtime.fresh_executor()
            elapsed = []
            def callback(local):
                start = time.perf_counter()
                result = executor(positions[local])
                elapsed.append((time.perf_counter() - start) * 1000)
                return result
            executed, final = execute_hard_plan(batch, sealed, callback)
            equal(np.asarray(executor.predicted_rows, dtype=int), positions[plan.called], "executed rows")
            if set(map(str, executor.encoded_groups)) != set(batch.shared_group_ids[plan.called]):
                raise ValueError("Expert encoded different groups from sealed plan.")
            if len(executor.encoded_groups) != len(set(executor.encoded_groups)):
                raise ValueError("Duplicate group encoding.")
            record.update(expert_ms=sum(elapsed), encoding_ms=executor.encoding_ms, row_forward_ms=executor.row_ms,
                          actual_encoding_count=len(executor.encoded_groups), actual_row_count=len(executor.predicted_rows))
            record["total_components_ms"] = sum(record[k] for k in
                ("common_inverse_ms", "student_head_ms", "pre_feature_ms", "mean_gain_ms", "policy_plan_ms", "expert_ms"))
        else:
            executor = ReplayExecutor(data, positions)
            executed, final = execute_hard_plan(batch, sealed, executor)
            equal(np.asarray(executor.predicted_rows, dtype=int), np.flatnonzero(plan.called), "replay rows")
        if iteration >= 0:
            if retained is None:
                retained = executed, final
            else:
                np.testing.assert_allclose(final, retained[1], atol=config["execution_atol"], rtol=config["execution_rtol"])
        runs.append(record)
    return *retained, runs


def run_event(event, out, config, manifest):
    print(f"[{event}] validating frozen artifacts", flush=True)
    data = load_event(ROOT, config, event)
    dest = out / event
    dest.mkdir()
    write_json(dest / "provenance.json", data.provenance)
    write_json(dest / "cost_profile.json", data.profile)
    np.savez_compressed(dest / "online_inputs.npz", sample_ids=data.batch.sample_ids, features=data.batch.features,
        student=data.batch.student, groups=data.batch.shared_group_ids, blocks=data.batch.protection_region_ids,
        xy=data.xy, rows=data.rows)
    manifest["input_sha256"].update({str(p.resolve()): sha256_file(p) for p in data.input_paths})
    runtime = FrozenRuntime(ROOT, data, event, config) if config["execution_mode"] == "execute" else None
    all_results = {name: [] for name in ["student", "full_expert", "mean_route", *config["variants"]]}
    all_labels, timings, folds = [], {}, []
    for fold in config["fold_ids"]:
        current = dest / f"fold_{fold}"
        prepared = prepare_fold(data, fold, current, config)
        positions = data.splits[fold][1]
        batch, mu = data.batch.take(positions), prepared["mean_gain"]
        mean_mask = np.zeros(len(mu), bool)
        mean_mask[prepared["mean_rows"]] = True
        plans = {"student": baseline_plan(batch, mu, data.cost, np.zeros(len(mu), bool)),
                 "full_expert": baseline_plan(batch, mu, data.cost, np.ones(len(mu), bool)),
                 "mean_route": baseline_plan(batch, mu, data.cost, mean_mask)}
        models = {}
        for variant in config["variants"]:
            print(f"[{event} fold {fold}] train {variant}", flush=True)
            method_dir = current / variant
            method_dir.mkdir()
            start = time.perf_counter()
            _, selection, selection_trace = train_policy(*prepared["inner_train"], data.cost, config["training"],
                variant=variant, validation=prepared["inner_validation"])
            router, _, refit_trace = train_policy(*prepared["train"], data.cost, config["training"],
                variant=variant, fixed_selection=selection)
            write_json(method_dir / "training.json", dict(selection=selection, selection_trace=selection_trace,
                refit_trace=refit_trace, offline_fit_ms=(time.perf_counter() - start) * 1000, metadata=router.metadata))
            router.save(method_dir / "router.pt")
            models[variant] = StructuredRouter.load(method_dir / "router.pt")
            plans[variant] = models[variant].plan(batch, mu, data.cost)
        receipts = []
        for method, plan in plans.items():
            method_dir = current / method
            method_dir.mkdir(exist_ok=True)
            sealed = seal_structured_plan(method_dir / "pre_call_plan.npz", batch, plan)
            write_json(method_dir / "pre_call_plan.json", dict(sha256=sealed.digest, called_n=int(plan.called.sum()),
                modeled_cost_ms=plan.modeled_cost_ms, uses_labels=False, uses_expert_probability=False,
                groups_to_encode=np.unique(batch.shared_group_ids[plan.called]).tolist(), post_arbitration=False))
            executed, final, runs = measured_run(data, positions, batch, sealed, plan, method, models.get(method),
                                                  prepared["gain_model"], runtime, config)
            write_json(method_dir / "execution.json", runs)
            path = method_dir / "output.npz"
            np.savez_compressed(path, sample_ids=batch.sample_ids, positions=positions, groups=batch.shared_group_ids,
                student=batch.student, expert=executed.expert, called=executed.called, final=final)
            receipts.append(path)
            all_results[method].append(dict(final=final, calls=executed.called, cost=plan.modeled_cost_ms,
                encoding_count=len(np.unique(batch.shared_group_ids[plan.called]))))
            timings.setdefault(method, []).append([r["total_components_ms"] for r in runs if not r["warmup"]])
            manifest["outputs"].append(dict(event=event, fold=fold, method=method, path=str(path.relative_to(out)),
                                           sha256=sha256_file(path), plan_sha256=sealed.digest))
        labels, reference = evaluation_reference(data, positions, receipts)
        np.savez_compressed(current / "offline_evaluation.npz", labels=labels, expert=reference, positions=positions)
        for path in receipts:
            with np.load(path, allow_pickle=False) as saved:
                calls = saved["called"]
                np.testing.assert_allclose(saved["expert"][calls], reference[calls],
                                           atol=config["execution_atol"], rtol=config["execution_rtol"])
        all_labels.append(labels)
        folds.append(fold)
        print(f"[{event} fold {fold}] all hard outputs frozen; mean calls={mean_mask.sum()}, "
              f"structured calls={plans.get('structured', plans['mean_route']).called.sum()}", flush=True)
    labels = np.concatenate(all_labels)
    records = []
    for method, outputs in all_results.items():
        record = dict(event=event, method=method, n=len(labels), folds=folds,
            **quality(labels, np.concatenate([r["final"] for r in outputs])),
            calls=int(sum(r["calls"].sum() for r in outputs)),
            call_rate=float(np.concatenate([r["calls"] for r in outputs]).mean()),
            additional_expert_proxy_ms=sum(r["cost"] for r in outputs),
            planned_encoding_count=sum(r["encoding_count"] for r in outputs),
            total_components_ms=sum(float(np.median(r)) for r in timings[method]) if runtime else None)
        records.append(record)
    manifest["events"][event] = dict(evaluated_n=len(labels), folds=folds, provenance=data.provenance,
                                    model_loading_ms=runtime.load_ms if runtime else None)
    return records


def report(out, rows, config):
    lines = ["# 共享成本结构化路由：首次空间验证", "",
        "冻结学生、专家及反演代理；仅训练前置策略。外层4折复用10 km块及1 km缓冲；"
        "阈值与轮次仅在外层训练区内部选择，收益先验训练输入另做空间交叉拟合。",
        "", "|地区|方法|AUC|AP|Brier|调用比例|追加专家成本代理 ms|组件总计 ms|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        timing = "未测量" if r["total_components_ms"] is None else f'{r["total_components_ms"]:.1f}'
        lines.append(f'|{r["event"]}|{r["method"]}|{r["auc"]:.6f}|{r["ap"]:.6f}|{r["brier"]:.6f}|'
                     f'{r["call_rate"]:.2%}|{r["additional_expert_proxy_ms"]:.1f}|{timing}|')
    lines += ["", "指标为全部已运行外层验证点合并后的结果，折不是独立随机种子，不计算折均值±标准差。",
        "实际计时为每折冷缓存重复的中位数之和，含公共反演、学生、原廉价特征、收益森林、集合汇总与路由器、按需专家。"
        "原廉价特征使用整张开发地图上下文，各独立折收费时重算此上下文；不含模型/文件加载、训练、日志和校验，不能当作完整端到端部署时间。",
        "追加专家代理沿用历史成本文件，仅用于计划与优化；不保证墙钟上限。有限波形组、已查看过的开发区域限制外部推广。",
        "", "固定 beta=0.1、排序温度=0.1、历史成本换算；未按外层成绩改变配置或挑选变体。"
        "阈值与轮次虽经内层硬验证选择，但不能消除随机训练到确定性硬执行、内外部署集合大小变化的偏差。",
        "", "比较应同时查看AUC/AP、Brier和实际成本；成本不同不能声称等成本胜出，排序损失下降不能证明AUC/AP提升。"
        "no_interaction删去交互项，只是归因消融，已不再是原排序损失的期望。"
        "independent_rank用独立逐点门控、保留真实共享成本；amortized_cost只在训练中均摊启动费，执行仍真实计费。"]
    (out / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params/structured_routing_20260921.json")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--execution-mode", choices=["replay", "execute"])
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    path = (ROOT / args.config).resolve()
    config = read_json(path)
    if args.execution_mode:
        config["execution_mode"] = args.execution_mode
    config["fold_ids"] = [0] if args.mode == "smoke" else list(range(4))
    if (config["final_holdout_access"] or config["select_using_outer_labels"]
            or config["benchmark"]["device"] != "cpu" or config["execution_mode"] not in ("replay", "execute")
            or not config["variants"] or not set(config["variants"]) <= set(VARIANTS)
            or len(set(config["variants"])) != len(config["variants"])):
        raise ValueError("Unsupported experiment contract.")
    bench, training = config["benchmark"], config["training"]
    if (any(not isinstance(bench[k], int) or bench[k] < (0 if k == "warmup" else 1)
            for k in ("threads", "batch_size", "warmup", "repeats"))
            or any(not isinstance(training[k], int) or training[k] < 1
                   for k in ("epochs", "hidden", "pairs_per_epoch", "validation_pairs", "validation_every"))
            or not training["threshold_grid"] or any(not 0 <= t <= 1 for t in training["threshold_grid"])):
        raise ValueError("Invalid training/benchmark settings.")
    torch.set_num_threads(bench["threads"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (ROOT / args.output_dir if args.output_dir else
           ROOT / config["output_dir"] / f"{args.mode}_{config['execution_mode']}_{stamp}").resolve()
    historical = (ROOT / config["baseline_output_dir"]).resolve()
    if out == historical or out in historical.parents or historical in out.parents:
        raise ValueError("Output must be separate from historical results.")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "resolved_config.json", config)
    sources = list((ROOT / "src").glob("*.py")) + [Path(__file__), ROOT / "tools/verify_structured_routing.py",
                ROOT / "tests/test_structured_routing.py", ROOT / "STRUCTURED_ROUTING.md"]
    manifest = dict(created_utc=utc_now(), status="running", execution_mode=config["execution_mode"],
        input_sha256={str(path): sha256_file(path)}, code_sha256={str(p): sha256_file(p) for p in sources},
        events={}, outputs=[], base_model_updates=0, final_holdout_access=False,
        actual_timing_measured=config["execution_mode"] == "execute", end_to_end_timing_measured=False,
        hardware=dict(platform=platform.platform(), python=sys.version, torch=torch.__version__, threads=bench["threads"]))
    write_json(out / "manifest.json", manifest)
    rows = []
    with threadpool_limits(limits=bench["threads"]):
        for event in config["regions"]:
            rows.extend(run_event(event, out, config, manifest))
            write_json(out / "comparison.json", rows)
            write_json(out / "manifest.json", manifest)
    for filename, digest in manifest["input_sha256"].items():
        if sha256_file(filename) != digest:
            raise ValueError(f"Frozen source modified during run: {filename}")
    manifest["historical_inputs_unchanged"] = True
    manifest["status"] = "frozen_pending_verification"
    write_json(out / "manifest.json", manifest)
    report(out, rows, config)
    from verify_structured_routing import verify
    verification = verify(out)
    write_json(out / "verification.json", verification)
    manifest["status"] = "verified"
    write_json(out / "manifest.json", manifest)
    print(f"Verified results: {out}", flush=True)


if __name__ == "__main__":
    main()
