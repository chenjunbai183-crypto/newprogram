"""Rebuild mean and one-shot routers from newly trained target base models.

Preserves the original calibrated cost policy for before/after quality
comparisons, while independently remeasuring current real expert execution.
No harm, structured, or iterative acquisition controller is executed.
"""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.cross_event import utc_now, write_json, write_csv
from src.dataset_bundle import sha256_file
from src.harm_data import read_json, load_event


def mean_stage(root):
    import run_original_student_gain as original
    config_path = ROOT/"params/full_transfer_mean_20260921.json"
    config = read_json(config_path)
    assert Path(config["output_dir"]).resolve() == root/"mean_router"
    out = Path(config["output_dir"])
    geography, identity = original.lock(config, out, config_path)
    identity.update({str(Path(__file__).resolve()): sha256_file(__file__)})
    protocol = read_json(out/"protocol.json")
    protocol.update(base_models="new target retraining in this run; original source encoder frozen",
                    cost_policy="original calibrated shared cost held fixed; fresh calibration saved separately",
                    final_holdout_access=False, harm_router_executed=False, structured_router_executed=False)
    spec = importlib.util.spec_from_file_location("retrained_static_loader", ROOT/config["student_loader"])
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    records, audits, timings = [], {}, {}
    started = time.perf_counter()
    actual_class = original.LazyWaveformExpert
    with threadpool_limits(limits=2):
        for event in config["regions"]:
            receipt = read_json(root/"base_retraining"/event/"receipt.json")
            assert receipt["status"] == "complete"
            profile_path = ROOT/"results/original_student_gain_20260921"/event/"cost_profile.json"
            fixed = read_json(profile_path)
            identity[str(profile_path.resolve())] = sha256_file(profile_path)

            class ControlledCostExpert(actual_class):
                def profile(self, rows, repeats=3):
                    current = super().profile(rows, repeats)
                    assert set(current["setup_ms"]) == set(fixed["setup_ms"])
                    write_json(out/event/"fresh_cost_calibration.json", current)
                    return deepcopy(fixed)

            original.LazyWaveformExpert = ControlledCostExpert
            current, audits[event], timings[event] = original.run_event(
                config, out, event, geography, loader.load_parameter_only)
            records.extend(current)
    original.LazyWaveformExpert = actual_class
    protocol["input_sha256"] = identity
    write_json(out/"protocol.json", protocol)
    for path, expected in identity.items():
        assert sha256_file(path) == expected, path
    write_json(out/"comparison.json", records)
    write_csv(out/"comparison.csv", records)
    write_json(out/"verification.json", dict(status="complete", inputs_unchanged=True, events=audits,
               elapsed_seconds=time.perf_counter()-started, final_holdout_access=False))
    print("Newly trained mean router rebuilt with controlled costs", flush=True)


def profiling_stage(root):
    from run_one_shot_gain import run_event
    from verify_one_shot_gain import verify
    from summarize_retrained_gain import summarize
    config = read_json(ROOT/"params/one_shot_gain_20260921.json")
    config.update(baseline_config_path="params/full_transfer_mean_20260921.json",
                  baseline_output_dir=str(root/"mean_router"),
                  historical_one_shot_dir="results/one_shot_gain_20260921/full_run01",
                  mode="full_retrained", refresh_iterative_budgets=[],
                  benchmark_budgets=[.3, .4, 1.],
                  benchmark_methods=["representative_shared", "representation_only", "random", "spatial_random", "full"],
                  benchmark_seeds=[42], cost_policy="historical fixed shared costs; actual current execution measured separately")
    out = root/"one_shot"
    out.mkdir(exist_ok=False)
    write_json(out/"resolved_config.json", config)
    paths = [ROOT/name for name in ("tools/run_retrained_gain_pipeline.py", "tools/run_one_shot_gain.py",
        "tools/verify_one_shot_gain.py", "tools/summarize_retrained_gain.py", "src/one_shot_gain.py",
        "src/parameter_gain.py", "src/active_gain.py", "src/active_gain_oracle.py", "src/computation_gain.py")]
    inputs = [root/"protocol_lock.json", ROOT/"params/full_transfer_mean_20260921.json"]
    manifest = dict(created_utc=utc_now(), status="running", base_model_updates="fresh 100/20/20 target epochs",
        deployment_planner_modified=False, final_holdout_access=False, harm_router_executed=False,
        structured_router_executed=False, iterative_controller_executed=False,
        code_sha256={str(p.resolve()):sha256_file(p) for p in paths},
        input_sha256={str(p.resolve()):sha256_file(p) for p in inputs},
        hardware=dict(platform=platform.platform(), python=sys.version, threads=2))
    write_json(out/"manifest.json", manifest)
    records = []
    started = time.perf_counter()
    with threadpool_limits(limits=2):
        for event in config["regions"]:
            records.extend(run_event(event, out, config, manifest))
            write_json(out/"fold_records.json", records)
    manifest.update(status="frozen_pending_verification", experiment_seconds_including_io=time.perf_counter()-started)
    write_json(out/"manifest.json", manifest)
    write_json(out/"verification.json", verify(out))
    manifest["status"] = "verified"
    write_json(out/"manifest.json", manifest)
    summarize(out)
    print("All one-shot profiling methods independently verified", flush=True)


def benchmark_stage(root):
    from benchmark_active_gain import benchmark_trial
    from benchmark_one_shot_gain import lifecycle
    from src.harm_runtime import FrozenRuntime
    from audit_active_gain_summary import audit
    out = root/"one_shot"
    config, manifest = read_json(out/"resolved_config.json"), read_json(out/"manifest.json")
    assert manifest["status"] == "verified"
    destination = out/"runtime_benchmark.json"
    if destination.exists():
        raise FileExistsError(destination)
    records, results = read_json(out/"fold_records.json"), []
    meta = dict(created_utc=utc_now(), status="running", script_sha256=sha256_file(__file__),
                benchmark=config["benchmark"], input_sha256={},
                timing_is_end_to_end=False, base_training_cost_reported_separately=True,
                excluded_controllers=["harm", "structured", "iterative"])
    write_json(out/"runtime_benchmark_manifest.json", meta)
    with threadpool_limits(limits=2):
        for event in config["regions"]:
            data = load_event(ROOT, config, event)
            runtime = FrozenRuntime(ROOT, data, event, config)
            meta["input_sha256"].update({str(p.resolve()):sha256_file(p) for p in runtime.input_paths})
            candidates = [r for r in records if r["event"]==event and r["status"]=="ok"
                          and r["method"] in config["benchmark_methods"]
                          and r["budget"] in config["benchmark_budgets"]
                          and (r["seed"]==42 or r["method"]=="full")]
            for record in candidates:
                results.append(benchmark_trial(data, runtime, record, config))
                write_json(destination, results)
                print(f"[{event} fold={record['fold']}] newly trained live {record['method']} {record['budget']:.0%}", flush=True)
    for path, expected in {**manifest["input_sha256"], **meta["input_sha256"]}.items():
        assert sha256_file(path) == expected, path
    meta.update(status="verified", checked_conditions=len(results), selected_only_real_execution_verified=True,
                source_hashes_unchanged=True, cache_activation_counts_verified=True)
    write_json(out/"runtime_benchmark_manifest.json", meta)
    lifecycle(out, config, results)
    # Shared arithmetic generator has a historical-iterative paragraph; no
    # historical controller is run in this experiment. Keep this provenance clear.
    p = out/"生命周期成本.md"
    text = p.read_text(encoding="utf-8")
    old = "旧iterative策略的30%/40%预算按原代码、原种子本轮重新运行，最终查询集、收益预测和调用名单必须逐点等于历史记录；没有优化它的参数或策略。其选择器时间也是本轮重测。新方法每轨迹只做一次专家查询，旧方法按原各轮顺序执行并复用轮间编码缓存；方法/折/重复之间缓存独立。"
    text = text.replace(old, "本轮所有学生/专家均来自重新训练的目标域模型。未执行损害、结构化或迭代主动控制器。每个可行轨迹只做一次查询；方法/折/重复之间缓存独立。目标域基模型训练成本另外单列。")
    p.write_text(text, encoding="utf-8")
    write_json(out/"summary_verification.json", audit(out))
    print("Real profiling/deployment benchmark and arithmetic verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("mean", "profiling", "benchmark"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    {"mean":mean_stage,"profiling":profiling_stage,"benchmark":benchmark_stage}[args.stage](Path(args.output).resolve())
