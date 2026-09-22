"""Complete the fixed-protocol OSGP 30%-100% sweep and write three-metric tables.

Reuse frozen trials at 30/40/60/100%; fit the missing 50/70/80/90% trials.
Freeze every query and deployment plan before opening final scoring answers.
This is retrospective evaluation using the existing frozen base probabilities.
"""
import argparse
import csv
from datetime import datetime, timedelta
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

import run_paper_routing as routing
from src.computation_gain import buffered_folds, observed_gain
from src.one_shot_gain import select_profile
from src.paper_experiments import (
    EVENTS, OUTPUT as PREVIOUS, SEEDS, SOURCE, SPLITS, SharedCost,
    archive, get_unit, now, plan_scores, read, sha, write,
)

BUDGETS = tuple(i / 100 for i in range(30, 101, 10))
SPECS = [("representative_shared", b, s) for b in BUDGETS[:-1] for s in SEEDS]
SPECS.append(("full", 1., 420))
METRICS = ("f1", "brier", "auc")
NAMES = {"noto": "能登（Noto）", "Kaikōura": "凯库拉（Kaikōura）"}
TRIAL_FILES = ("query.npz", "query_receipt.json", "queried_answers.npz",
               "gain_model.joblib", "spatial_oof.npz", "calibration.json",
               "pre_call_plan.npz", "receipt.json")
REPORT = "OSGP_30-100_实验结果.md"


def folder(root, split, event, method, budget, seed):
    return root / "profiling" / f"split_{split}" / event / method / f"b{round(budget*100):03d}" / f"s{seed}"


def write_report(out, summary=None, state="已准备，等待后台实验启动"):
    lookup = {(r["event"], r["budget"]): r for r in (summary or [])}
    lines = ["# OSGP 30%–100%：F1、Brier、AUC", "", f"状态：{state}。", "",
             "预算是收益开发阶段的专家查询成本比例；100%为完整收益监督端点，不是部署时全部调用专家。",
             "",
             "",
             "", ""]
    for event in EVENTS:
        lines += [f"**{NAMES[event]}**", "", "| 预算 | F1 ↑ | Brier ↓ | AUC ↑ |",
                  "| --- | ---: | ---: | ---: |"]
        for budget in BUDGETS:
            r = lookup.get((event, budget))
            values = [f"{r[m + '_mean']:.4f} ± {r[m + '_std']:.4f}" if r else "待完成" for m in METRICS]
            lines.append("| " + " | ".join([f"{budget:.0%}", *values]) + " |")
        lines.append("")
    if summary:
        lines += ["", ""]
    target = out / REPORT
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(target)


def prepare(out):
    if (out / "status.json").exists():
        raise RuntimeError("Use a new output directory; an experiment already has a status file here.")
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / "tools/run_paper_routing.py",
             *[ROOT / "src" / name for name in ("paper_experiments.py", "one_shot_gain.py",
               "computation_gain.py", "calibrated_mean_routing.py", "parameter_gain.py")],
             PREVIOUS / "tables/E5_profiling.csv"]
    preserved = ROOT / "results/paper_figures_user_confirmed_20260922/user_confirmed_figure_data.csv"
    if preserved.is_file():
        files.append(preserved)
    units, reused, timings = [], [], {e: [] for e in EVENTS}
    for split in SPLITS:
        for event in EVENTS:
            d = get_unit(split, event, load_expert_answers=False)
            pool, test = d["pool"], d["test"]
            assert pool["features"].shape == (len(pool["row_indices"]), 25)
            assert test["features"].shape == (len(test["row_indices"]), 25)
            assert np.isfinite(pool["features"]).all() and np.isfinite(test["features"]).all()
            assert not np.intersect1d(pool["row_indices"], test["row_indices"]).size
            folds = list(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.))
            assert len(folds) == 4
            assert d["config"]["classification_threshold"] == .5
            assert d["config"]["gain_model"]["random_state"] == 420
            assert d["pool_expert"] is None
            units.append(dict(event=event, split=split, pool_rows=len(pool["row_indices"]),
                              evaluation_rows=len(test["row_indices"]), spatial_folds=4))
            files += [d["base"] / "baseline_config.json", d["base"] / "final_config.json",
                      d["final_dir"] / "gain_pool.npz", d["final_dir"] / "final_cheap_inputs.npz",
                      d["final_dir"] / "cost_policy.json", d["expert_dir"] / "selected_rows.npz",
                      d["expert_dir"] / "physical_parameters.npz", d["expert_dir"] / "split_rows.npz"]
            files += [d["base"] / f"base_{arm}/runs" / event / "spatial_evaluation_predictions.npz"
                      for arm in ("student", "expert")]
            for name in ("final_labels_for_scoring.npz", "full_expert_output.npz"):
                assert (d["final_dir"] / name).is_file(), name
            for method, budget, seed in SPECS:
                old = folder(PREVIOUS, split, event, method, budget, seed)
                if not (old / "receipt.json").exists():
                    assert budget in (.5, .7, .8, .9), str(old)
                    continue
                r = read(old / "receipt.json")
                assert (r["split"], r["event"], r["method"], r["budget"], r["seed"]) == (split, event, method, budget, seed)
                assert not r["final_labels_accessed"] and not r["final_expert_answers_accessed"]
                assert sha(old / "query.npz") == r["query_sha256"]
                assert sha(old / "pre_call_plan.npz") == r["plan_sha256"]
                members = [old / name for name in TRIAL_FILES if (old / name).is_file()]
                files += members
                reused.append(dict(source=str(old), relative=str(old.relative_to(PREVIOUS)),
                                   files=[p.name for p in members]))
                if budget == .6:
                    timings[event].append((r["fit_ms"] + r["calibration_ms"]) / 1000)
    assert len(reused) == 60 and len(SPECS) * len(SPLITS) * len(EVENTS) == 132
    manifest = dict(prepared_utc=now(), python=sys.executable, events=list(EVENTS),
                    budgets=list(BUDGETS), splits=list(SPLITS), query_seeds=list(SEEDS),
                    full_seed=420, total_trials=132, reused_trials=60, new_trials=72,
                    new_budgets=[.5, .7, .8, .9], expected_minutes=[3, 6],
                    timing_reference_seconds={e: dict(median=float(np.median(v)), maximum=max(v), n=len(v))
                                              for e, v in timings.items()},
                    base_network_retraining=False, frozen_probabilities_reused=True,
                    user_requested_no_monitoring=True, threshold="p > 0.5",
                    summary="within-split query-seed mean, then split mean and sample SD (ddof=1)",
                    units=units, input_hashes={str(p): sha(p) for p in sorted(set(files))},
                    final_scoring_files_opened_during_preflight=False)
    write(out / "preflight.json", manifest)
    write(out / "reused_trials.json", reused)
    write_report(out)
    print({k: manifest[k] for k in ("total_trials", "reused_trials", "new_trials", "expected_minutes", "timing_reference_seconds")}, flush=True)
    return manifest


def check_inputs(manifest):
    for path, digest in manifest["input_hashes"].items():
        assert sha(path) == digest, f"Input changed: {path}"


def verify_and_score(out):
    frozen = read(out / "all_plans_frozen.json")
    assert len(frozen["plans"]) == 132
    for path, digest in frozen["plans"].items():
        assert sha(path) == digest, path
    records, checks, scoring_hashes = [], [], {}
    for split in SPLITS:
        for event in EVENTS:
            d = get_unit(split, event)
            pool, test = d["pool"], d["test"]
            cost = SharedCost(d["profile"]["row_ms"], d["profile"]["setup_ms"])
            total = cost.total(np.arange(len(pool["row_indices"])), pool["groups"])
            folds = list(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.))
            # All 132 plans have been frozen before either final scoring file is read.
            labels_path = d["final_dir"] / "final_labels_for_scoring.npz"
            expert_path = d["final_dir"] / "full_expert_output.npz"
            ref, expert = archive(labels_path), archive(expert_path)
            scoring_hashes.update({str(p): sha(p) for p in (labels_path, expert_path)})
            np.testing.assert_array_equal(ref["row_indices"], test["row_indices"])
            np.testing.assert_array_equal(expert["row_indices"], test["row_indices"])
            y = ref["labels"]
            for method, budget, seed in SPECS:
                dest = folder(out, split, event, method, budget, seed)
                r, cal = read(dest / "receipt.json"), read(dest / "calibration.json")
                query, plan = archive(dest / "query.npz"), archive(dest / "pre_call_plan.npz")
                q = query["positions"]
                assert len(np.unique(q)) == len(q) and ((q >= 0) & (q < len(pool["row_indices"]))).all()
                np.testing.assert_array_equal(query["row_indices"], pool["row_indices"][q])
                assert not np.intersect1d(query["row_indices"], test["row_indices"]).size
                assert cost.total(q, pool["groups"]) <= budget * total + 1e-8
                replay = select_profile(pool["features"], pool["groups"], pool["blocks"], cost,
                                        budget * total, seed, method, d["selection"])
                np.testing.assert_array_equal(q, replay.rows)
                assert sha(dest / "query.npz") == r["query_sha256"]
                assert sha(dest / "pre_call_plan.npz") == r["plan_sha256"]
                assert not r["final_labels_accessed"] and not cal["final_labels_accessed"]
                assert not r["final_expert_answers_accessed"] and cal["extra_expert_queries"] == 0
                answers = archive(dest / "queried_answers.npz")
                np.testing.assert_array_equal(answers["positions"], q)
                np.testing.assert_array_equal(answers["gains"], observed_gain(d["pool_y"][q], d["pool_student"][q], d["pool_expert"][q]))
                if r["status"] == "ready":
                    assert all(np.isin(q, tr).sum() >= 8 for tr, _ in folds)
                    model = joblib.load(dest / "gain_model.joblib")
                    assert model.n_features_in_ == 25
                    for key, value in d["config"]["gain_model"].items():
                        assert model.get_params()[key] == value, key
                    np.testing.assert_array_equal(plan["scores"], model.predict(test["features"]))
                    oof = archive(dest / "spatial_oof.npz")["scores"]
                    candidates, chosen = routing.calibrate(oof, d, q)
                    assert chosen["id"] == cal["selected"]["id"]
                    for a, b in zip(candidates, cal["candidates"], strict=True):
                        assert a["id"] == b["id"]
                        np.testing.assert_allclose([a[k] for k in (*METRICS, "proxy_ms")],
                                                   [b[k] for k in (*METRICS, "proxy_ms")], rtol=1e-12, atol=1e-12)
                if r["policy_kind"] == "student":
                    called = np.zeros(len(test["row_indices"]), bool)
                else:
                    called, _ = plan_scores(plan["scores"], test["groups"], d["profile"], r["alpha"])
                np.testing.assert_array_equal(called, plan["called"])
                np.testing.assert_array_equal(plan["row_indices"], test["row_indices"])
                p = np.asarray(np.where(called, expert["probabilities"], test["student"]), dtype=np.float64)
                assert p.shape == y.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                values = dict(f1=float(f1_score(y, p > .5, zero_division=0)),
                              brier=float(brier_score_loss(y, p)), auc=float(roc_auc_score(y, p)))
                positive, pred = y == 1, p > .5
                tp, fp, fn = np.sum(positive & pred), np.sum(~positive & pred), np.sum(positive & ~pred)
                manual_f1 = float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.
                npos, nneg = int(positive.sum()), int((~positive).sum())
                manual_auc = (rankdata(p)[positive].sum() - npos * (npos + 1) / 2) / (npos * nneg)
                np.testing.assert_allclose(list(values.values()),
                                           [manual_f1, float(np.mean((y - p) ** 2)), manual_auc], rtol=1e-12, atol=1e-12)
                np.savez_compressed(dest / "scored_output.npz", row_indices=test["row_indices"], probabilities=p, called=called)
                records.append(dict(event=event, split=split, budget=budget, seed=seed,
                                    reused=(dest / "reuse_receipt.json").exists(), **values))
                checks.append(dict(event=event, split=split, budget=budget, seed=seed, query_n=len(q),
                                   profile_fraction=cost.total(q, pool["groups"]) / total, status=r["status"]))
    assert len(records) == 132 and sum(r["reused"] for r in records) == 60
    within, summary = [], []
    for event in EVENTS:
        for budget in BUDGETS:
            subset = []
            for split in SPLITS:
                trials = [r for r in records if (r["event"], r["budget"], r["split"]) == (event, budget, split)]
                assert len(trials) == (1 if budget == 1. else 3)
                row = dict(event=event, budget=budget, split=split,
                           **{m: float(np.mean([r[m] for r in trials])) for m in METRICS})
                within.append(row)
                subset.append(row)
            summary.append(dict(event=event, budget=budget,
                                **{f"{m}_{stat}": float(getattr(np, stat)([r[m] for r in subset], **({"ddof": 1} if stat == "std" else {})))
                                   for m in METRICS for stat in ("mean", "std")}))
    with (PREVIOUS / "tables/E5_profiling.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    for row in summary:
        if row["budget"] not in (.3, .4, .6, 1.):
            continue
        method = "full" if row["budget"] == 1. else "representative_shared"
        reference = next(r for r in old if r["event"] == row["event"] and r["method"] == method and float(r["budget"]) == row["budget"])
        for key in (f"{m}_{s}" for m in METRICS for s in ("mean", "std")):
            np.testing.assert_allclose(row[key], float(reference[key]), rtol=1e-12, atol=1e-12)
    return records, within, summary, checks, scoring_hashes


def run(out):
    manifest = read(out / "preflight.json")
    check_inputs(manifest)
    started = time.perf_counter()
    local_start = datetime.now().astimezone()
    status = dict(status="running", pid=os.getpid(), started_local=local_start.isoformat(),
                  estimated_completion_local=[(local_start + timedelta(minutes=n)).isoformat() for n in (3, 6)])
    write(out / "status.json", status)
    write_report(out, state="后台实验运行中；完整表格将在评分核验通过后自动写入")
    print(status, flush=True)
    try:
        routing.OUTPUT, routing.BUDGETS, routing.METHODS = out, BUDGETS, ("representative_shared",)
        for item in read(out / "reused_trials.json"):
            source, dest = Path(item["source"]), out / item["relative"]
            dest.mkdir(parents=True, exist_ok=True)
            for name in item["files"]:
                shutil.copy2(source / name, dest / name)
            write(dest / "reuse_receipt.json", dict(source=str(source), copied_utc=now(),
                  files={name: sha(dest / name) for name in item["files"]}))
        with threadpool_limits(limits=2):
            for split in SPLITS:
                for event in EVENTS:
                    routing.freeze_queries(split, event, get_unit(split, event, load_expert_answers=False))
            write(out / "all_queries_frozen.json", dict(frozen_utc=now(), count=132,
                  new_selection_uses_expert_answers=False, new_selection_uses_labels=False))
            for split in SPLITS:
                for event in EVENTS:
                    print(f"Fitting OSGP missing budgets: split={split}, event={event}", flush=True)
                    routing.profiling_unit(split, event)
            plans = {str(folder(out, split, event, m, b, s) / "pre_call_plan.npz"):
                     sha(folder(out, split, event, m, b, s) / "pre_call_plan.npz")
                     for split in SPLITS for event in EVENTS for m, b, s in SPECS}
            write(out / "all_plans_frozen.json", dict(frozen_utc=now(), plans=plans,
                  new_run_final_labels_accessed=False, new_run_final_expert_answers_accessed=False))
            print("All 132 plans frozen. Verifying and scoring.", flush=True)
            records, within, summary, checks, scoring_hashes = verify_and_score(out)
        check_inputs(manifest)
        write(out / "metrics_by_split_seed.json", records)
        write(out / "metrics_by_split.json", within)
        write(out / "summary.json", summary)
        write(out / "verification.json", dict(status="passed", completed_utc=now(), trials=len(records),
              reused_trials=60, new_trials=72, table_rows=len(summary), units=checks,
              query_replay=True, budgets_verified=True, calibration_recomputed_on_queried_rows_only=True,
              all_policies_frozen_before_scoring=True, metrics_independently_recomputed=True,
              previous_raw_summary_reproduced=True, original_inputs_unchanged=True,
              final_scoring_files_sha256=scoring_hashes, wall_seconds=time.perf_counter()-started))
        write_report(out, summary, state="已完成，逐样本评分与查询预算核验通过")
        status.update(status="complete", completed_local=datetime.now().astimezone().isoformat(),
                      wall_seconds=time.perf_counter()-started, report=str(out / REPORT))
        write(out / "status.json", status)
        print(status, flush=True)
    except BaseException as exc:
        status.update(status="failed", failed_utc=now(), error=repr(exc), traceback=traceback.format_exc())
        write(out / "status.json", status)
        write_report(out, state="实验失败，尚未发布完整结果；错误详情见status.json和stderr.log")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Validate inputs and write the launch plan; do not fit models.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/osgp_budget_30_100_20260923/run01")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.prepare:
        with threadpool_limits(limits=2):
            prepare(out)
    else:
        run(out)


if __name__ == "__main__":
    main()
