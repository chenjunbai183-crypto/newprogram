"""Read-only, post-hoc diagnosis of the frozen repartition experiment.

The replay changes only the price assigned to group setup in an analytical
counterfactual. Physical proxy costs are always reported at their original
values. No model is trained, no threshold is selected, and no frozen output
is overwritten. Final labels are used only for this explicitly post-hoc audit.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.computation_gain import plan_calls

EVENTS = ("noto", "Kaikōura")
NAMES = {"noto": "能登", "Kaikōura": "凯库拉"}
TAU = .01


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def dump(out, name, rows):
    (out / (name + ".json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if isinstance(rows, list) and rows:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)), "brier": float(np.mean((y - p) ** 2))}


def analytical_plan(gains, groups, profile, setup_scale=1.):
    called = np.zeros(len(gains), dtype=bool)
    lam = TAU / profile["row_ms"]
    for group in np.unique(groups):
        eligible = (groups == group) & (gains > TAU)
        surplus = float((gains[eligible] - TAU).sum())
        if surplus > setup_scale * lam * profile["setup_ms"][group]:
            called[eligible] = True
    return called


def physical_cost(called, groups, profile):
    return (sum(profile["setup_ms"][g] for g in np.unique(groups[called]))
            + float(called.sum()) * profile["row_ms"])


def table(columns, rows):
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)] + [
        "| " + " | ".join(map(str, row)) + " |" for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "results/repartition_transfer_20260922/run01")
    parser.add_argument("--out", type=Path, default=ROOT / "results/zero_call_diagnosis_20260922/run01")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Use a fresh diagnostic output directory: {out}")
    assert out != source and source not in out.parents
    original_manifest = read(source / "delivery_manifest.json")
    for name, expected in original_manifest.items():
        assert digest(source / name) == expected, name
    out.mkdir(parents=True)
    tracked = {}

    def load(path, kind="npz"):
        tracked[str(path.resolve())] = digest(path)
        return archive(path) if kind == "npz" else read(path)

    summaries, group_rows, replays, budgets, trial_audits, context_rows = [], [], [], [], [], []
    frozen_metrics = read(source / "all_metrics_by_split_query.json")
    coverage = read(source / "optimization_coverage.json")
    verified_plans = 0
    for split in (42, 43, 44):
        folder = source / f"split_{split}" / "final"
        records = load(folder / "prepared_trials.json", "json")
        for event in EVENTS:
            dest = folder / event
            cheap = load(dest / "final_cheap_inputs.npz")
            pool = load(dest / "gain_pool.npz")
            labels = load(dest / "final_labels_for_scoring.npz")
            expert = load(dest / "full_expert_output.npz")
            profile = load(dest / "cost_policy.json", "json")["profile"]
            timing = load(dest / "full_expert_timing.json", "json")["median"]
            for a in (labels, expert):
                np.testing.assert_array_equal(a["row_indices"], cheap["row_indices"])
            groups, pool_groups = cheap["groups"].astype(str), pool["groups"].astype(str)
            y, student, pe = labels["labels"].astype(float), cheap["student"].astype(float), expert["probabilities"].astype(float)
            truth = (y - student) ** 2 - (y - pe) ** 2
            qs, qe = metrics(y, student), metrics(y, pe)
            parts = [r for r in records if r["event"] == event]
            full = next(r for r in parts if r["method"] == "full")
            fpath = Path(full["path"])
            fplan = load(fpath / "pre_call_plan.npz")
            target = load(fpath / "training_targets.npz")
            np.testing.assert_array_equal(target["positions"], np.arange(len(pool_groups)))
            observed_pool = target["observed_gain"]
            gains = fplan["gains"]
            names = cheap["feature_names"].astype(str).tolist()
            tracked[str((fpath / "gain_mean.joblib").resolve())] = digest(fpath / "gain_mean.joblib")
            model = joblib.load(fpath / "gain_mean.joblib")
            np.testing.assert_array_equal(model.predict(cheap["features"]), gains)
            lam = TAU / profile["row_ms"]
            fractions = []
            for column, name in enumerate(names):
                context_rows.append(dict(event=event, split_seed=split, feature=name,
                    impurity_importance=float(model.feature_importances_[column]),
                    root_tree_count=int(sum(t.tree_.feature[0] == column for t in model.estimators_)),
                    gain_pool_mean=float(pool["features"][:, column].mean()),
                    final_mean=float(cheap["features"][:, column].mean()),
                    final_outside_pool_minmax=float(((cheap["features"][:, column] < pool["features"][:, column].min()) |
                                                    (cheap["features"][:, column] > pool["features"][:, column].max())).mean())))
            for group in np.unique(groups):
                gm, pm = groups == group, pool_groups == group
                eligible = gm & (gains > TAU)
                n = int(eligible.sum())
                surplus = float((gains[eligible] - TAU).sum())
                penalty = lam * profile["setup_ms"][group]
                fractions.append(surplus / penalty)
                gc = dict(event=event, split_seed=split, group=group,
                    final_n=int(gm.sum()), gain_pool_n=int(pm.sum()), candidate_n=n,
                    final_group_fraction=float(gm.mean()), gain_pool_group_fraction=float(pm.mean()),
                    pool_observed_gain_mean=float(observed_pool[pm].mean()) if pm.any() else None,
                    final_predicted_gain_mean=float(gains[gm].mean()),
                    final_observed_gain_mean=float(truth[gm].mean()),
                    candidate_predicted_gain_mean=float(gains[eligible].mean()) if n else None,
                    candidate_observed_gain_mean=float(truth[eligible].mean()) if n else None,
                    predicted_surplus=surplus, setup_penalty=penalty,
                    surplus_to_setup_ratio=surplus / penalty,
                    average_candidate_gain_required=TAU + penalty / n if n else None,
                    setup_row_equivalent=profile["setup_ms"][group] / profile["row_ms"],
                    final_brier_improvement_if_only_this_candidate_group=float(truth[eligible].sum() / len(y)),
                    observed_cost_penalized_surplus=float(truth[eligible].sum() - n * TAU - penalty),
                    activated=bool(fplan["called"][gm].any()))
                group_rows.append(gc)
            pool_cost = sum(profile["setup_ms"][g] for g in np.unique(pool_groups)) + len(pool_groups) * profile["row_ms"]
            first_cost = min(profile["setup_ms"][g] for g in np.unique(pool_groups)) + profile["row_ms"]
            ctx = next(c for c in context_rows if c["event"] == event and c["split_seed"] == split and c["feature"] == "shared_group_fraction")
            cov = next(c for c in coverage if c["event"] == event and c["scheme"] == str(split))
            row = dict(event=event, split_seed=split, final_n=len(y), gain_pool_n=len(pool_groups),
                candidate_n=int((gains > TAU).sum()), candidate_fraction=float((gains > TAU).mean()),
                full_called_n=int(fplan["called"].sum()), full_call_rate=float(fplan["called"].mean()),
                student_auc=qs["auc"], student_brier=qs["brier"], expert_auc=qe["auc"], expert_brier=qe["brier"],
                expert_brier_improvement=qs["brier"] - qe["brier"],
                pool_mean_observed_gain=float(observed_pool.mean()), final_mean_predicted_gain=float(gains.mean()),
                largest_group_surplus_ratio=max(fractions),
                minimum_feasible_profile_fraction=first_cost / pool_cost,
                full_profile_proxy_ms=pool_cost, first_profile_query_ms=first_cost,
                cost_weight_brier_per_ms=lam, row_ms=profile["row_ms"],
                setup_ms_mean=float(np.mean([profile["setup_ms"][g] for g in np.unique(groups)])),
                measured_encoding_ms_per_group=timing["encoding_ms"] / len(np.unique(groups)),
                measured_rows_ms_per_row=timing["rows_ms"] / len(y),
                shared_group_fraction_importance=ctx["impurity_importance"],
                final_unseen_adaptation_group_fraction=cov["final_unseen_group_fraction"])
            summaries.append(row)
            for method in ("student", "full_expert"):
                old = next(r for r in frozen_metrics if r["event"] == event and r["split_seed"] == split and r["method"] == method)
                recomputed = qs if method == "student" else qe
                for metric in ("auc", "brier"):
                    np.testing.assert_allclose(recomputed[metric], old[metric], atol=1e-12, rtol=0)
            for record in parts:
                path = Path(record["path"])
                plan = load(path / "pre_call_plan.npz")
                np.testing.assert_array_equal(plan["row_indices"], cheap["row_indices"])
                called = analytical_plan(plan["gains"], groups, profile)
                np.testing.assert_array_equal(called, plan["called"])
                assert int(called.sum()) == record["called_n"]
                verified_plans += 1
                if not record["queried_n"]:
                    reason = "profiling_budget_cannot_activate_first_group"
                elif called.any():
                    reason = "nonzero_calls"
                elif not (plan["gains"] > TAU).any():
                    reason = "no_point_above_gain_floor"
                else:
                    reason = "all_candidate_groups_fail_setup_gate"
                ratios = [float((plan["gains"][(groups == g) & (plan["gains"] > TAU)] - TAU).sum()) /
                          (lam * profile["setup_ms"][g]) for g in np.unique(groups)]
                query_groups, query_gain_mean = None, None
                if record["method"] == "full" or (record["method"] == "representative_shared" and record["budget"] in (.3, .4)):
                    query = load(path / "query.npz")
                    qt = load(path / "training_targets.npz")
                    np.testing.assert_array_equal(query["positions"], qt["positions"])
                    np.testing.assert_array_equal(query["row_indices"], pool["row_indices"][query["positions"]])
                    query_groups = ",".join(np.unique(pool_groups[query["positions"]]).tolist())
                    query_gain_mean = float(qt["observed_gain"].mean())
                trial_audits.append(dict(event=event, split_seed=split, method=record["method"],
                    budget=record["budget"], query_seed=record["seed"], queried_n=record["queried_n"],
                    called_n=record["called_n"], call_rate=record["call_rate"], reason=reason,
                    candidate_n=int((plan["gains"] > TAU).sum()),
                    largest_group_surplus_ratio=max(ratios), final_mean_predicted_gain=float(plan["gains"].mean()),
                    queried_groups=query_groups, query_observed_gain_mean=query_gain_mean))
            for budget in sorted({r["budget"] for r in parts}):
                matches = [t for t in trial_audits if t["event"] == event and t["split_seed"] == split and t["budget"] == budget]
                budgets.append(dict(event=event, split_seed=split, budget=budget, trials=len(matches),
                    zero_calls=sum(r["called_n"] == 0 for r in matches),
                    infeasible_profiling=sum(r["reason"] == "profiling_budget_cannot_activate_first_group" for r in matches),
                    no_positive_candidates=sum(r["reason"] == "no_point_above_gain_floor" for r in matches),
                    setup_gate_blocks_all=sum(r["reason"] == "all_candidate_groups_fail_setup_gate" for r in matches)))
            for scale in (1., .9, .5, 0.):
                called = analytical_plan(gains, groups, profile, scale)
                # Independently verify the closed-form replay against the actual planner.
                replay = plan_calls(gains, groups, profile["row_ms"],
                    {g: scale * v for g, v in profile["setup_ms"].items()}, cost_weight=lam)
                np.testing.assert_array_equal(np.flatnonzero(called), replay.rows)
                q = metrics(y, np.where(called, pe, student))
                replays.append(dict(event=event, split_seed=split, setup_penalty_scale=scale,
                    diagnostic_only=True, call_rate=float(called.mean()), called_n=int(called.sum()),
                    opened_groups=",".join(np.unique(groups[called]).tolist()),
                    auc=q["auc"], brier=q["brier"], brier_improvement_vs_student=qs["brier"] - q["brier"],
                    physical_proxy_ms=physical_cost(called, groups, profile),
                    cost_is_measured_wall_time=False, retraining=False))
            print(f"Diagnosed {event}, split {split}: {full['called_n']} full-router calls", flush=True)
    for name, rows in (("split_summary", summaries), ("group_gate_audit", group_rows),
                       ("posthoc_gate_replay", replays), ("zero_call_by_budget", budgets),
                       ("all_trial_reasons", trial_audits), ("feature_context", context_rows)):
        dump(out, name, rows)
    report = ["# 能登与凯库拉零调用诊断", "",
        "", "",
        "## 实际发生了什么", "",
        "Full 表示 100% 收益监督的均值路由，不表示强制调用全量专家。", ""]
    report += table(["地区", "划分", "最终样本", "预测收益>0.01", "Full调用率", "最大组启动比", "学生Brier", "全量专家Brier"], [
        [NAMES[r["event"]], r["split_seed"], r["final_n"], f'{r["candidate_fraction"]:.2%}', f'{r["full_call_rate"]:.2%}',
         f'{r["largest_group_surplus_ratio"]:.4f}', f'{r["student_brier"]:.6f}', f'{r["expert_brier"]:.6f}'] for r in summaries])
    report += ["", "## 直接原因：单点门槛与整组启动条件不同", "",
        "", "",
        "```text", "候选位置：gain_i > 0.01", "组内盈余：S_g = sum(gain_i - 0.01, over candidates in g)",
        "启动成本的效用价格：L_g = (0.01 / row_ms) * setup_ms[g]", "整组启动：S_g > L_g", "```", "",
        "", "",
        "", "",
        "## 零调用划分：最接近启动的组", ""]
    zero_keys = {(r["event"], r["split_seed"]) for r in summaries if r["full_called_n"] == 0}
    best = [max((g for g in group_rows if (g["event"], g["split_seed"]) == key), key=lambda g: g["surplus_to_setup_ratio"])
            for key in sorted(zero_keys)]
    report += table(["地区", "划分", "波形组", "候选数", "盈余S", "门槛L", "比值", "该组候选实际平均收益"], [
        [NAMES[g["event"]], g["split_seed"], g["group"], g["candidate_n"], f'{g["predicted_surplus"]:.4f}',
         f'{g["setup_penalty"]:.4f}', f'{g["surplus_to_setup_ratio"]:.4f}', f'{g["candidate_observed_gain_mean"]:.6f}'] for g in best])
    report += ["", "## 冻结预测的门槛回放（事后诊断）", "",
        "", ""]
    report += table(["地区", "划分", "启动惩罚κ", "调用率", "AUC", "Brier", "相对学生Brier改善", "原成本代理ms"], [
        [NAMES[r["event"]], r["split_seed"], r["setup_penalty_scale"], f'{r["call_rate"]:.2%}', f'{r["auc"]:.6f}',
         f'{r["brier"]:.6f}', f'{r["brier_improvement_vs_student"]:+.6f}', f'{r["physical_proxy_ms"]:.2f}']
        for r in replays if (r["event"], r["split_seed"]) in zero_keys])
    report += ["", "回放的解释需区分地区和划分：", "",
        "", "",
        "", "",
        "", "",
        "", "",
        "κ 回放只用于定位组启动机制，不等于后文解耦 τ、λ 后的正式实验；这里没有选择最优 κ，也没有将编码费用从实际成本中删掉。", "",
        "## 为什么 One-shot 有时有调用，而 Full 没有", "",
        "", ""]
    report += table(["查询种子", "最大组启动比", "调用率"], [
        [r["query_seed"], f'{r["largest_group_surplus_ratio"]:.6f}', f'{r["call_rate"]:.2%}']
        for r in trial_audits if r["event"] == "Kaikōura" and r["split_seed"] == 43
        and r["method"] == "representative_shared" and r["budget"] == .3])
    shot44 = [r for r in trial_audits if r["event"] == "noto" and r["split_seed"] == 44
              and r["method"] == "representative_shared" and r["budget"] == .4]
    assert all(r["queried_groups"] == "0,1" for r in shot44)
    report += ["", f'能登 44 的 40% One-shot 只查询波形组 0、1，三个种子的最终平均预测收益为 '
        f'{np.mean([r["final_mean_predicted_gain"] for r in shot44]):.6f}。'
        "其调用增多来自训练子集改变后的预测差异；这不是共享成本自动变低，也不能仅凭多调用证明少量监督更准确。后续应同时比较收益校准、预测质量与真实调用成本。", ""]
    report += ["", "## 另一类零调用：profiling 预算连第一组都无法启动", "",
        "这是构建阶段零查询，与训练好模型之后的部署零调用不同。比例预算的分母变小后，最小可行比例会上升。", ""]
    report += table(["地区", "划分", "全量profiling代理ms", "首条查询代理ms", "最低可行比例"], [
        [NAMES[r["event"]], r["split_seed"], f'{r["full_profile_proxy_ms"]:.3f}',
         f'{r["first_profile_query_ms"]:.3f}', f'{r["minimum_feasible_profile_fraction"]:.2%}'] for r in summaries])
    report += ["", "", "",
        "", "",
        "## 覆盖与廉价特征的附加诊断", "",
        "", "",
        "", ""]
    report += table(["地区", "划分", "shared_group_fraction重要性", "最终未适配组样本占比", "原编码代理ms/组", "实测ms/组"], [
        [NAMES[r["event"]], r["split_seed"], f'{r["shared_group_fraction_importance"]:.2%}',
         f'{r["final_unseen_adaptation_group_fraction"]:.2%}', f'{r["setup_ms_mean"]:.2f}',
         f'{r["measured_encoding_ms_per_group"]:.2f}'] for r in summaries])
    report += ["", "## 建议的小改动顺序", "",
        "", "",
        "", "",
        "", "",
        "", "",
        "", "",
        "", "",
        ""]
    (out / "零调用原因与小改动方案.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    for path, expected in tracked.items():
        assert digest(path) == expected, path
    for name, expected in original_manifest.items():
        assert digest(source / name) == expected, name
    assert verified_plans == 654
    dump(out, "receipt", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        status="complete", source=str(source), verified_saved_plans=verified_plans,
        replay_plans_checked_against_original_planner=len(replays),
        base_endpoint_metrics_recomputed=True, models_retrained=False,
        posthoc_final_labels_accessed=True, production_policy_changed=False,
        source_results_unchanged=True, original_delivery_manifest_files=len(original_manifest),
        diagnostic_script_sha256=digest(__file__), inputs_sha256=tracked))
    print(f"Complete: {out}", flush=True)


if __name__ == "__main__":
    main()
