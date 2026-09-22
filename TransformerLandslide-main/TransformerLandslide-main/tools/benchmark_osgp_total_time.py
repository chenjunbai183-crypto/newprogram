"""Add one real complete-grid deployment to the approved OSGP build times.

Frozen models only.
No evaluation labels are loaded.
"""
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import os
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.paper_experiments import EVENTS, SPLITS, archive, plan_scores, read, sha, write
from src.paper_runtime import PaperRuntime
from benchmark_paper import export_grid

RUN = ROOT / "results/osgp_budget_30_100_20260923/run01"
BUILD = RUN / "build_time_20260923/run01"
OUT = RUN / "total_time_20260923/run01"
BUDGETS = tuple(i / 100 for i in range(30, 101, 10))
SPECS = [("representative_shared", b, s) for b in BUDGETS[:-1] for s in (42, 43, 44)] + [("full", 1., 420)]
PARTS = ("input_ms", "inverse_ms", "cheap_ms", "features_ms", "routing_ms", "expert_ms", "output_ms")


def stamp():
    return datetime.now().astimezone().isoformat()


def folder(split, event, spec):
    return RUN / "profiling" / f"split_{split}" / event / spec[0] / f"b{round(spec[1]*100):03d}" / f"s{spec[2]}"


def sources():
    paths = [Path(__file__), ROOT / "tools/benchmark_paper.py", ROOT / "src/paper_runtime.py",
             ROOT / "src/paper_experiments.py", RUN / "OSGP_30-100_实验结果.md",
             BUILD / "conditions.json", BUILD / "summary.json", BUILD / "verification.json"]
    paths += list((RUN / "figures_2x4_600dpi").glob("*"))
    base = ROOT / "results/repartition_transfer_20260922/run01"
    for split in SPLITS:
        for event in EVENTS:
            paths += [base / f"split_{split}/baseline_config.json",
                      base / f"split_{split}/final" / event / "cost_policy.json",
                      base / f"split_{split}/base_student/runs" / event / "best.pt",
                      base / f"split_{split}/base_expert/runs" / event / "assisted/best.pt",
                      base / f"split_{split}/base_expert/runs" / event / "inverse_parameters.pt"]
            for spec in SPECS:
                paths += [folder(split, event, spec) / name for name in ("gain_model.joblib", "calibration.json")]
    return {str(p): sha(p) for p in paths if p.is_file()}


def one_deployment(rt, model, policy, profile, output_path, frozen):
    ticks = [time.perf_counter_ns()]
    rt.read_inputs()
    ticks.append(time.perf_counter_ns())
    physical = rt.physical()
    ticks.append(time.perf_counter_ns())
    cheap = rt.cheap(physical)
    ticks.append(time.perf_counter_ns())
    features = rt.features(physical, cheap)
    ticks.append(time.perf_counter_ns())
    scores = model.predict(features)
    called = np.zeros(len(cheap), dtype=bool)
    if policy["kind"] != "student":
        called, _ = plan_scores(scores, rt.groups, profile, policy["alpha"])
    ticks.append(time.perf_counter_ns())
    probabilities = cheap.copy()
    adapter = rt.adapter(physical)
    positions = np.flatnonzero(called)
    if len(positions):
        probabilities[positions] = adapter(positions)
    ticks.append(time.perf_counter_ns())
    export_grid(rt, probabilities, output_path)
    ticks.append(time.perf_counter_ns())
    parts = {key: (ticks[i+1] - ticks[i]) / 1e6 for i, key in enumerate(PARTS)}
    parts["deployment_ms"] = (ticks[-1] - ticks[0]) / 1e6
    # Verification and archival work are outside the measured interval.
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    assert len(probabilities) == len(rt.rows) and np.array_equal(rt.rows, np.arange(len(rt.rows)))
    np.testing.assert_array_equal(np.asarray(adapter.predicted_rows, int), positions)
    assert len(adapter.encoded_groups) == len(set(adapter.encoded_groups)) == len(np.unique(rt.groups[called]))
    np.testing.assert_array_equal(probabilities[~called], cheap[~called])
    rows = frozen["row_indices"]
    np.testing.assert_allclose(cheap[rows], frozen["student"], atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(sum(parts[key] for key in PARTS), parts["deployment_ms"], rtol=1e-14)
    return dict(**parts, n=len(rt.rows), called_n=int(called.sum()),
                activated_groups=len(adapter.encoded_groups),
                calls_sha256=hashlib.sha256(called.tobytes()).hexdigest(),
                probabilities_sha256=hashlib.sha256(probabilities.tobytes()).hexdigest(),
                cheap_matches_frozen_final=True), probabilities, called


def summarize(out):
    measurements = [read(p) for p in sorted((out / "measurements").glob("*/*/*.json"))]
    assert len(measurements) == 396
    build = {(r["split"], r["event"], r["budget"], r["seed"]): r for r in read(BUILD / "conditions.json")}
    conditions = []
    for split in SPLITS:
        for event in EVENTS:
            for method, budget, seed in SPECS:
                samples = [r for r in measurements if (r["split"], r["event"], r["budget"], r["seed"]) == (split, event, budget, seed)]
                assert len(samples) == 3 and {r["repeat"] for r in samples} == {0, 1, 2}
                assert len({r["calls_sha256"] for r in samples}) == 1
                assert len({r["probabilities_sha256"] for r in samples}) == 1
                chosen = sorted(samples, key=lambda r: r["deployment_ms"])[1]
                b = build[(split, event, budget, seed)]
                conditions.append(dict(split=split, event=event, method=method, budget=budget, seed=seed,
                    build_ms=b["total_ms"], deployment_ms=chosen["deployment_ms"],
                    combined_ms=b["total_ms"] + chosen["deployment_ms"],
                    build_selected_repeat=b["selected_repeat"], deployment_selected_repeat=chosen["repeat"],
                    n=chosen["n"], called_n=chosen["called_n"],
                    **{key: chosen[key] for key in PARTS}))
    metrics = ("build_ms", "deployment_ms", "combined_ms", *PARTS)
    within, summaries = [], []
    for event in EVENTS:
        for budget in BUDGETS:
            splits = []
            for split in SPLITS:
                group = [r for r in conditions if (r["event"], r["budget"], r["split"]) == (event, budget, split)]
                assert len(group) == (1 if budget == 1. else 3)
                value = dict(event=event, budget=budget, split=split,
                             **{key: float(np.mean([r[key] for r in group])) for key in metrics})
                within.append(value)
                splits.append(value)
            record = dict(event=event, budget=budget)
            for metric in metrics:
                record[metric + "_mean"] = float(np.mean([r[metric] for r in splits]))
                record[metric + "_std"] = float(np.std([r[metric] for r in splits], ddof=1))
            for metric in ("build", "deployment", "combined"):
                for stat in ("mean", "std"):
                    record[f"{metric}_seconds_{stat}"] = record[f"{metric}_ms_{stat}"] / 1000
            np.testing.assert_allclose(record["build_ms_mean"] + record["deployment_ms_mean"], record["combined_ms_mean"], rtol=1e-14)
            summaries.append(record)
    previous = {(r["event"], r["budget"]): r for r in read(BUILD / "summary.json")}
    for r in summaries:
        old = previous[(r["event"], r["budget"])]
        for stat in ("mean", "std"):
            assert r[f"build_seconds_{stat}"] == old[f"seconds_{stat}"]
    write(out / "conditions.json", conditions)
    write(out / "within_split.json", within)
    write(out / "summary.json", summaries)
    lines = ["# OSGP 路由构建与一次完整部署合计时间", "",
             "合计时间 = 已审核路由构建时间 + 一次完整部署时间；单位：秒。", "",
             "",
             "",
             "",
             "", "",
             "|预算|能登构建|能登部署|能登合计|凯库拉构建|凯库拉部署|凯库拉合计|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    lookup = {(r["event"], r["budget"]): r for r in summaries}
    for budget in BUDGETS:
        values = [f"{budget:.0%}"]
        for event in EVENTS:
            r = lookup[(event, budget)]
            values += [f"{r[f'{name}_seconds_mean']:.3f} ± {r[f'{name}_seconds_std']:.3f}" for name in ("build", "deployment", "combined")]
        lines.append("|" + "|".join(values) + "|")
    lines += ["", "本地运行计时汇总。"]
    report = out / "OSGP_30-100_合计时间.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    status = dict(status="running", started_local=stamp(), pid=os.getpid(), completed_measurements=0,
                  total_measurements=1 if args.smoke else 396, figures_generated=False)
    write(out / "status.json", status)
    try:
        assert read(BUILD / "verification.json")["status"] == "passed"
        hashed = sources()
        write(out / "protocol.json", dict(created_local=stamp(), source_hashes=hashed,
              scope="approved incremental construction plus one complete available-grid deployment",
              device="cpu", cpu=platform.processor(), threads=2, forest_jobs=1, batch_size=256,
              conditions=132, repeats=3, warmups_per_event_split=2, included_deployment=list(PARTS),
              excluded=["base model training", "model weight loading", "audit and archival I/O"],
              grid_sizes=dict(noto=53655, Kaikōura=81006), cold_waveform_cache_each_repeat=True,
              os_disk_cache="not flushed", final_labels_read=False, timing_review_required=False,
              user_authorized_direct_generation=True))
        with threadpool_limits(limits=2):
            for split in (SPLITS[:1] if args.smoke else SPLITS):
                for event_index, event in enumerate(EVENTS[:1] if args.smoke else EVENTS):
                    specs = SPECS[:1] if args.smoke else SPECS
                    runtime = PaperRuntime(split, event)
                    base = ROOT / "results/repartition_transfer_20260922/run01" / f"split_{split}/final" / event
                    frozen = archive(base / "final_cheap_inputs.npz")
                    profile = read(base / "cost_policy.json")["profile"]
                    models = {spec: joblib.load(folder(split, event, spec) / "gain_model.joblib") for spec in specs}
                    policies = {spec: read(folder(split, event, spec) / "calibration.json")["selected"] for spec in specs}
                    scratch = out / "scratch" / f"split_{split}" / event / "deployment.tif"
                    scratch.parent.mkdir(parents=True, exist_ok=True)
                    expected = {}
                    for spec in (specs[:1] if args.smoke else (specs[0], specs[-1])):
                        record, _, _ = one_deployment(runtime, models[spec], policies[spec], profile, scratch, frozen)
                        write(out / "warmups" / f"split_{split}" / event / f"b{round(spec[1]*100):03d}.json", record)
                    for repeat in range(1 if args.smoke else 3):
                        order = np.random.default_rng(20260924 + split*100 + event_index*10 + repeat).permutation(len(specs))
                        for index in order:
                            spec = specs[int(index)]
                            record, probabilities, called = one_deployment(runtime, models[spec], policies[spec], profile, scratch, frozen)
                            pair = (record["calls_sha256"], record["probabilities_sha256"])
                            assert spec not in expected or expected[spec] == pair
                            expected[spec] = pair
                            record.update(split=split, event=event, method=spec[0], budget=spec[1], seed=spec[2], repeat=repeat, completed_local=stamp())
                            path = out / "measurements" / f"split_{split}" / event / f"r{repeat}_b{round(spec[1]*100):03d}_s{spec[2]}.json"
                            write(path, record)
                            if repeat == 0:
                                target = out / "frozen_deployment_outputs" / f"split_{split}" / event
                                target.mkdir(parents=True, exist_ok=True)
                                np.savez_compressed(target / f"b{round(spec[1]*100):03d}_s{spec[2]}.npz",
                                                    row_indices=runtime.rows, probabilities=probabilities, called=called)
                            status["completed_measurements"] += 1
                        status.update(current_event=event, current_split=split, last_completed_repeat=repeat)
                        write(out / "status.json", status)
                        print(f"MEASURED {status['completed_measurements']}/{status['total_measurements']}: split={split} event={event} repeat={repeat+1}", flush=True)
                    del runtime, models, frozen
        for path, digest in hashed.items():
            assert sha(path) == digest, path
        if args.smoke:
            report, summaries = None, []
        else:
            report, summaries = summarize(out)
        result = dict(status="passed", completed_local=stamp(), elapsed_seconds=time.perf_counter()-started,
                      measured_deployments=status["completed_measurements"], conditions=1 if args.smoke else 132,
                      existing_build_times_reused_exactly=True, repeated_call_masks_and_probabilities_identical=True,
                      all_cheap_outputs_match_frozen_evaluation_inputs=True, original_inputs_unchanged=True,
                      component_sums_verified=True, final_labels_read=False, figures_generated=False,
                      timing_review_required=False, summary_rows=len(summaries), report=str(report))
        write(out / "verification.json", result)
        status.update(status="complete", completed_local=stamp(), elapsed_seconds=result["elapsed_seconds"], report=str(report))
        write(out / "status.json", status)
        print(result, flush=True)
        if report:
            print(report.read_text(encoding="utf-8"), flush=True)
    except BaseException as error:
        status.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        write(out / "status.json", status)
        raise


if __name__ == "__main__":
    main()
