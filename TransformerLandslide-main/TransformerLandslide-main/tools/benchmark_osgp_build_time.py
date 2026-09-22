"""Measure real OSGP construction costs for all frozen 30%-100% trials.

CPU execution, two library threads, cold waveform cache for every trial.
Selection + actual teacher query + gain labels + spatial calibration + final
forest fit are timed together. Frozen models, query plans and quality tables
are read-only. This entry point writes tables and does not generate figures.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from run_paper_routing import calibrate
from src.computation_gain import buffered_folds, observed_gain
from src.one_shot_gain import select_profile
from src.paper_experiments import EVENTS, SEEDS, SPLITS, SharedCost, archive, get_unit, now, read, sha, write
from src.paper_runtime import PaperRuntime

RUN = ROOT / "results/osgp_budget_30_100_20260923/run01"
OUT = RUN / "build_time_20260923/run01"
BUDGETS = tuple(i / 100 for i in range(30, 101, 10))
SPECS = [("representative_shared", b, s) for b in BUDGETS[:-1] for s in SEEDS] + [("full", 1., 420)]
PARTS = ("selection_ms", "expert_ms", "gain_labels_ms", "calibration_ms", "final_fit_ms")
REPEATS = 3


def trial_path(split, event, spec):
    method, budget, seed = spec
    return RUN / "profiling" / f"split_{split}" / event / method / f"b{round(budget*100):03d}" / f"s{seed}"


def stamp():
    return datetime.now().astimezone().isoformat()


def prepare(out):
    paths = [Path(__file__), ROOT / "tools/run_paper_routing.py",
             *[ROOT / "src" / n for n in ("paper_runtime.py", "paper_experiments.py", "one_shot_gain.py",
                "computation_gain.py", "calibrated_mean_routing.py", "gain_expert.py", "parameter_gain.py")],
             RUN / "OSGP_30-100_实验结果.md", RUN / "all_plans_frozen.json"]
    sizes = []
    for split in SPLITS:
        for event in EVENTS:
            d = get_unit(split, event, load_expert_answers=False)
            sizes.append(dict(event=event, split=split, pool_rows=len(d["pool"]["row_indices"])))
            paths += [d["base"] / "baseline_config.json", d["base"] / "final_config.json",
                      d["final_dir"] / "gain_pool.npz", d["final_dir"] / "final_cheap_inputs.npz",
                      d["final_dir"] / "cost_policy.json", d["expert_dir"] / "inverse_parameters.pt",
                      d["expert_dir"] / "assisted/best.pt",
                      d["base"] / "base_student/runs" / event / "best.pt"]
            paths += [d["base"] / f"base_{arm}/runs" / event / "spatial_evaluation_predictions.npz"
                      for arm in ("student", "expert")]
            for spec in SPECS:
                folder = trial_path(split, event, spec)
                receipt = read(folder / "receipt.json")
                assert receipt["status"] == "ready"
                for name in ("query.npz", "pre_call_plan.npz", "calibration.json", "receipt.json"):
                    paths.append(folder / name)
                assert sha(folder / "query.npz") == receipt["query_sha256"]
                assert sha(folder / "pre_call_plan.npz") == receipt["plan_sha256"]
    original_figures = RUN / "figures_updated_600dpi"
    paths += [p for p in original_figures.iterdir() if p.is_file()]
    metadata = dict(created_local=stamp(), mode="real incremental router construction benchmark",
                    device="cpu", cpu=platform.processor(), logical_processors=os.cpu_count(),
                    threads=2, forest_jobs=1, batch_size=256, platform=platform.platform(),
                    python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                    events=list(EVENTS), splits=list(SPLITS), budgets=list(BUDGETS), seeds=list(SEEDS), full_seed=420,
                    conditions=132, repeats=REPEATS, measured_constructions=132 * REPEATS,
                    warmups_per_event_split=["30% seed42", "100% seed420"],
                    cold_waveform_cache_each_repeat=True, os_disk_cache="not flushed",
                    order="seeded shuffled complete condition order independently per repetition within each event/split",
                    included=list(PARTS), excluded=["base model training", "model and file loading",
                    "pre-existing cheap development features and physical parameters", "fixed spatial fold preparation",
                    "deployment prediction", "output and verification I/O"],
                    fitting_targets="frozen development expert answers, checked against live teacher queries on every measured construction",
                    summary="median total-time repeat per condition; average query seeds within split; mean and sample SD over three overlapping splits (ddof=1)",
                    component_summary="components from the same median-total repeat, so component means sum to the total mean",
                    figures_generated=False, final_labels_read=False, sizes=sizes,
                    source_hashes={str(p): sha(p) for p in sorted(set(paths))})
    write(out / "protocol.json", metadata)
    write(out / "pending_figure_revision.json", dict(status="awaiting_user_review_of_timing_table",
          rows=2, columns=4, row_order=["Noto", "Kaikōura"], column_order=["F1", "Brier", "AUC", "Construction time (s)"],
          font="Times New Roman", font_size_pt=12, dpi=600, titles=False, shaded_bands=False,
          x_tick_labels="30%, 40%, 50%, 60%, 70%, 80%, 90%, 100% on both rows",
          y_label_placement="horizontal above the left side of each panel", special_100_percent_label=False))
    return metadata


def check_sources(protocol):
    for path, expected in protocol["source_hashes"].items():
        assert sha(path) == expected, f"Original input changed: {path}"


def one_construction(d, runtime, cost, total, folds, spec, expected):
    method, budget, seed = spec
    pool = d["pool"]
    x, groups = pool["features"], pool["groups"]
    start = time.perf_counter_ns()
    selection = select_profile(x, groups, pool["blocks"], cost, budget * total, seed, method, d["selection"])
    q = selection.rows
    after_selection = time.perf_counter_ns()
    adapter = runtime.adapter(pool["physical_parameters"])
    live_probabilities = adapter(q)
    after_expert = time.perf_counter_ns()
    # Preserve the exact frozen fitting target after separately measuring the
    # actual expert. The live answers are checked outside the timing interval.
    gains = observed_gain(d["pool_y"][q], d["pool_student"][q], d["pool_expert"][q])
    after_labels = time.perf_counter_ns()
    oof = np.full(len(x), np.nan)
    for training, validation in folds:
        mask = np.isin(q, training)
        model = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q[mask]], gains[mask])
        oof[validation] = model.predict(x[validation])
    candidates, selected = calibrate(oof, d, q)
    after_calibration = time.perf_counter_ns()
    model = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q], gains)
    stop = time.perf_counter_ns()
    ticks = (start, after_selection, after_expert, after_labels, after_calibration, stop)
    parts = {name: (ticks[i + 1] - ticks[i]) / 1e6 for i, name in enumerate(PARTS)}
    parts["total_ms"] = (stop - start) / 1e6
    # Verification is outside the measured interval and cannot change policy.
    np.testing.assert_array_equal(q, expected["q"])
    assert cost.total(q, groups) <= budget * total + 1e-8
    np.testing.assert_allclose(live_probabilities, d["pool_expert"][q], atol=3e-6, rtol=2e-5)
    np.testing.assert_array_equal(adapter.predicted_rows, q)
    assert len(adapter.encoded_groups) == len(set(adapter.encoded_groups)) == len(np.unique(groups[q]))
    assert np.isfinite(oof).all() and selected["id"] == expected["selected"]["id"]
    np.testing.assert_array_equal(model.predict(d["test"]["features"]), expected["scores"])
    np.testing.assert_allclose(sum(parts[k] for k in PARTS), parts["total_ms"], rtol=1e-14, atol=1e-9)
    return dict(method=method, budget=budget, seed=seed, queried_n=len(q),
                queried_groups=len(adapter.encoded_groups), selected_id=selected["id"],
                max_live_expert_probability_difference=float(np.max(np.abs(live_probabilities - d["pool_expert"][q]))),
                query_replayed_exactly=True, gain_scores_reproduced_exactly=True,
                calibration_choice_reproduced=True, **parts)


def summarize(out):
    paths = sorted((out / "measurements").glob("*/*/*.json"))
    records = [read(p) for p in paths]
    assert len(records) == 396
    metrics = (*PARTS, "total_ms")
    conditions = []
    for split in SPLITS:
        for event in EVENTS:
            for method, budget, seed in SPECS:
                chosen = [r for r in records if (r["split"], r["event"], r["budget"], r["seed"]) == (split, event, budget, seed)]
                assert len(chosen) == 3 and {r["repeat"] for r in chosen} == {0, 1, 2}
                median = sorted(chosen, key=lambda r: r["total_ms"])[1]
                conditions.append(dict(event=event, split=split, method=method, budget=budget, seed=seed,
                      selected_repeat=median["repeat"], repeat_total_ms=[r["total_ms"] for r in sorted(chosen, key=lambda r: r["repeat"])],
                      **{k: median[k] for k in metrics}))
    within, summary = [], []
    for event in EVENTS:
        for budget in BUDGETS:
            rows = []
            for split in SPLITS:
                group = [r for r in conditions if (r["event"], r["budget"], r["split"]) == (event, budget, split)]
                assert len(group) == (1 if budget == 1. else 3)
                row = dict(event=event, budget=budget, split=split,
                           **{k: float(np.mean([r[k] for r in group])) for k in metrics})
                within.append(row)
                rows.append(row)
            stat = dict(event=event, budget=budget,
                        **{f"{k}_{s}": float(getattr(np, s)([r[k] for r in rows], **({"ddof": 1} if s == "std" else {})))
                           for k in metrics for s in ("mean", "std")})
            stat.update(seconds_mean=stat["total_ms_mean"] / 1000., seconds_std=stat["total_ms_std"] / 1000.)
            np.testing.assert_allclose(sum(stat[k + "_mean"] for k in PARTS), stat["total_ms_mean"], rtol=1e-14, atol=1e-9)
            summary.append(stat)
    write(out / "conditions.json", conditions)
    write(out / "within_split.json", within)
    write(out / "summary.json", summary)
    lookup = {(r["event"], r["budget"]): r for r in summary}
    lines = ["# OSGP 30%–100% 路由构建时间", "", "本地运行计时汇总。", "",
             "计时范围：采样＋实际专家查询＋收益标签计算＋四折空间校准＋最终收益森林拟合。",
             "",
             "",
             "", "",
             "| 预算 | 能登构建时间（s） | 凯库拉构建时间（s） |", "| --- | ---: | ---: |"]
    for budget in BUDGETS:
        values = [f"{lookup[(e, budget)]['seconds_mean']:.3f} ± {lookup[(e, budget)]['seconds_std']:.3f}" for e in EVENTS]
        lines.append("| " + " | ".join([f"{budget:.0%}", *values]) + " |")
    lines += ["", "分项均值（ms）：采用产生总耗时中位数的同一次测量中的分项，因此各分项均值相加等于总耗时均值。", "",
              "| 地区 | 预算 | 采样 | 专家查询 | 标签计算 | 四折校准 | 最终拟合 | 合计 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append("| " + " | ".join(["能登" if r["event"] == "noto" else "凯库拉", f"{r['budget']:.0%}",
                     *[f"{r[k + '_mean']:.2f}" for k in metrics]]) + " |")
    lines += ["", "", ""]
    report = out / "OSGP_30-100_路由构建时间_待审核.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return records, summary, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    status = dict(status="running", started_local=stamp(), pid=os.getpid(), completed_measurements=0,
                  total_measurements=396, figures_generated=False)
    write(out / "status.json", status)
    try:
        protocol = read(out / "protocol.json") if (out / "protocol.json").exists() else prepare(out)
        check_sources(protocol)
        with threadpool_limits(limits=2):
            for split in SPLITS:
                for event_index, event in enumerate(EVENTS):
                    d = get_unit(split, event)
                    runtime = PaperRuntime(split, event, d["pool"]["row_indices"])
                    np.testing.assert_array_equal(runtime.rows, d["pool"]["row_indices"])
                    np.testing.assert_array_equal(runtime.groups, d["pool"]["groups"])
                    cost = SharedCost(d["profile"]["row_ms"], d["profile"]["setup_ms"])
                    total = cost.total(np.arange(len(d["pool"]["features"])), d["pool"]["groups"])
                    folds = list(buffered_folds(d["pool"]["blocks"], d["pool"]["xy"], 4, 1000., 10000.))
                    expected = {}
                    for spec in SPECS:
                        folder = trial_path(split, event, spec)
                        expected[spec] = dict(q=archive(folder / "query.npz")["positions"],
                                              scores=archive(folder / "pre_call_plan.npz")["scores"],
                                              selected=read(folder / "calibration.json")["selected"])
                    warmup = [one_construction(d, runtime, cost, total, folds, spec, expected[spec]) for spec in (SPECS[0], SPECS[-1])]
                    write(out / "warmups" / f"split_{split}" / f"{event}.json", warmup)
                    print(f"WARMED split={split} event={event}", flush=True)
                    for repeat in range(REPEATS):
                        order = np.random.default_rng(20260923 + split * 100 + event_index * 10 + repeat).permutation(len(SPECS))
                        for number in order:
                            spec = SPECS[int(number)]
                            path = out / "measurements" / f"split_{split}" / event / f"r{repeat}_b{round(spec[1]*100):03d}_s{spec[2]}.json"
                            if not path.exists():
                                record = one_construction(d, runtime, cost, total, folds, spec, expected[spec])
                                record.update(event=event, split=split, repeat=repeat, completed_local=stamp())
                                write(path, record)
                            status["completed_measurements"] += 1
                        status.update(current_event=event, current_split=split, last_completed_repeat=repeat)
                        write(out / "status.json", status)
                        print(f"MEASURED {status['completed_measurements']}/396: split={split} event={event} repeat={repeat+1}/3", flush=True)
                    del runtime, d
        records, summary, report = summarize(out)
        check_sources(protocol)
        result = dict(status="passed", completed_local=stamp(), conditions=132, measured_constructions=len(records),
                      rows=len(summary), repeated_actual_expert_queries=True, all_queries_replayed_exactly=True,
                      all_gain_predictions_reproduced_exactly=True, all_calibration_choices_reproduced=True,
                      cold_waveform_cache_each_repeat=True, component_sums_verified=True,
                      source_quality_table_and_figures_unchanged=True, final_labels_read=False, figures_generated=False,
                      max_live_expert_probability_difference=max(r["max_live_expert_probability_difference"] for r in records),
                      elapsed_seconds=time.perf_counter()-started, report=str(report))
        write(out / "verification.json", result)
        status.update(status="complete", completed_local=stamp(), wall_seconds=time.perf_counter()-started, report=str(report))
        write(out / "status.json", status)
        print(report.read_text(encoding="utf-8"), flush=True)
        print(result, flush=True)
    except BaseException as exc:
        status.update(status="failed", failed_local=stamp(), error=repr(exc), traceback=traceback.format_exc())
        write(out / "status.json", status)
        raise


if __name__ == "__main__":
    main()
