"""Publish frozen final-holdout results without fitting or changing predictions."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.cross_event import utc_now, write_csv, write_json
from src.dataset_bundle import sha256_file
from run_final_holdout_gain import read, archive, identity, unchanged, quality

OUT = ROOT / "results/final_holdout_gain_20260921/run01"
NAMES = dict(student="静态学生", full_expert="全量波形专家", full="100%监督均值路由",
    representative_shared="One-shot（完整方案）", random="Random", spatial_random="Spatial Random",
    representation_only="仅表示覆盖", state_spatial="状态＋空间覆盖", no_shared_optimization="不优化共享组成本")
EVENTS = {"noto": "能登", "Kaikōura": "凯库拉"}


def stat(row, key, digits=5, percent=False):
    value, sd = row.get(key+"_mean"), row.get(key+"_sd")
    if value is None:
        return "不适用"
    scale = 100 if percent else 1
    suffix = "%" if percent else ""
    if row["n_seeds"] > 1 and sd is not None:
        return f"{value*scale:.{digits}f} ± {sd*scale:.{digits}f}{suffix}"
    return f"{value*scale:.{digits}f}{suffix}"


def table(header, values):
    return ["| " + " | ".join(header) + " |", "|" + "---|"*len(header)] + [
        "| " + " | ".join(map(str, row)) + " |" for row in values]


def main():
    protocol = read(OUT / "protocol_lock.json")
    cfg, baseline = protocol["config"], protocol["baseline"]
    assert read(OUT / "metric_verification.json")["status"] == "verified"
    unchanged(protocol["input_sha256"])
    unchanged(read(OUT / "prediction_freeze.json")["files_sha256"])
    summary = read(OUT / "summary.json")
    find = lambda e, m, b: next(r for r in summary if (r["event"], r["method"], r["budget"]) == (e, m, b))
    retrained = ROOT / cfg["retrained_run"]
    old_summary = read(retrained / "one_shot/summary.json")
    old_endpoints = read(retrained / "one_shot/endpoints.json")
    # Exact former comparison records include all endpoints and all methods.
    old_comparison = read(retrained / "before_after_verification.json")
    import csv
    with (retrained / "quality_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        old_table = list(csv.DictReader(f))
    prepared = read(OUT / "prepared_trials.json")
    comparisons = []
    for event in cfg["regions"]:
        for method, budget in (("student", 0.), ("full_expert", 1.), ("full", 1.),
                               ("representative_shared", .3), ("representative_shared", .4)):
            previous = next(r for r in old_table if r["event"] == event and r["method"] == method and float(r["budget"]) == budget)
            current = find(event, method, budget)
            comparisons.append(dict(event=event, method=method, budget=budget,
                previous_internal_auc=float(previous["current_auc"]), final_holdout_auc=current["auc_mean"], final_holdout_auc_sd=current["auc_sd"],
                previous_internal_brier=float(previous["current_brier"]), final_holdout_brier=current["brier_mean"], final_holdout_brier_sd=current["brier_sd"],
                previous_internal_f1=float(previous["current_f1"]), final_holdout_f1=current["f1_mean"],
                different_evaluation_rows_and_final_gain_fit=True))
    write_json(OUT / "internal_vs_final.json", comparisons)
    write_csv(OUT / "internal_vs_final.csv", comparisons)

    group_records, prevalence = [], []
    for event in cfg["regions"]:
        cheap = archive(OUT / event / "final_cheap_inputs.npz")
        labels = archive(OUT / event / "final_labels_for_scoring.npz")["labels"]
        pool = archive(OUT / event / "gain_pool.npz")
        expert = archive(OUT / event / "full_expert_output.npz")["probabilities"]
        full = next(r for r in prepared if r["event"] == event and r["method"] == "full")
        full_p = archive(Path(full["path"]) / "output.npz")["final"]
        with np.load(retrained / "base_student/runs" / event / "spatial_evaluation_predictions.npz") as f:
            dev_y = f["labels"].copy()
        prevalence.append(dict(event=event, development_n=len(dev_y), development_prevalence=float(np.mean(dev_y)),
            final_n=len(labels), final_prevalence=float(np.mean(labels))))
        for group in np.unique(cheap["groups"]):
            mask = cheap["groups"] == group
            dr = pool["groups"] == group
            group_records.append(dict(event=event, waveform_group=int(group), development_n=int(dr.sum()),
                development_fraction=float(dr.mean()), final_n=int(mask.sum()), final_fraction=float(mask.mean()),
                final_prevalence=float(labels[mask].mean()),
                student_brier=quality(labels[mask], cheap["student"][mask])["brier"],
                full_expert_brier=quality(labels[mask], expert[mask])["brier"],
                full_router_brier=quality(labels[mask], full_p[mask])["brier"]))
    write_json(OUT / "waveform_group_diagnostics.json", group_records)
    write_csv(OUT / "waveform_group_diagnostics.csv", group_records)
    write_json(OUT / "prevalence.json", prevalence)

    builds = read(OUT / "build_benchmark.json")
    deployments = read(OUT / "deployment_benchmark.json")
    cost_rows, life = [], []
    for build in builds:
        event = build["event"]
        dep = next(d for d in deployments if all(d[k] == build[k] for k in ("event", "method", "budget", "seed")))
        common = read(OUT / event / "common_timing.json")["median"]
        total_deploy = sum(common.values())+dep["route_ms"]+dep["expert_ms"]
        b = build["median"]
        cost_rows.append(dict(event=event, method=build["method"], budget=build["budget"], seed=build["seed"],
            controller_s=b["selection_ms"]/1000, expert_profiling_s=b["expert_profile_ms"]/1000,
            gain_forest_fit_s=b["fit_ms"]/1000, build_s=b["build_ms"]/1000,
            deployment_s=total_deploy/1000, deployment_is_sum_of_component_medians=True,
            profile_common_features_and_adaptation_training_excluded=True))
    for row in cost_rows:
        full = next(r for r in cost_rows if r["event"] == row["event"] and r["method"] == "full")
        row["build_ratio_to_full"] = row["build_s"]/full["build_s"]
        for m in cfg["lifetime_deployments"]:
            numerator = row["build_s"]+m*row["deployment_s"]
            denominator = full["build_s"]+m*full["deployment_s"]
            life.append(dict(event=row["event"], method=row["method"], budget=row["budget"], seed=row["seed"],
                deployments=m, incremental_router_lifecycle_s=numerator,
                full_incremental_router_lifecycle_s=denominator, ratio=numerator/denominator,
                excludes_common_base_training_and_gain_pool_features=True))
    write_json(OUT / "cost_summary.json", cost_rows)
    write_csv(OUT / "cost_summary.csv", cost_rows)
    write_json(OUT / "lifecycle.json", life)
    write_csv(OUT / "lifecycle.csv", life)

    main_conditions = [("student", 0.), ("full_expert", 1.), ("full", 1.),
                       ("representative_shared", .3), ("representative_shared", .4)]
    lines = ["# 两目标地区最终保留区：冻结模型泛化测试", "",
        "", "",
        "", "",
        "## 评价合同", "",
        "",
        "",
        "",
        "",
        "",
        "- 两地全部查询、模型、调用计划先冻结；全部实际专家输出再冻结；通过独立复核后才读取保留区标签。所有历史模型和结果原样保留。",
        "",
        "",
        "- 这是有监督目标域适配后的空间外推测试，不能称为完全零样本迁移；空间保留不代表台站/波形全部独立。", ""]
    split_rows = []
    for event in cfg["regions"]:
        separation = read(OUT / event / "separation.json")
        p = next(p for p in prevalence if p["event"] == event)
        split_rows.append([EVENTS[event], p["development_n"], separation["gain_pool_blocks"], p["final_n"],
                           separation["final_blocks"], f"{separation['min_training_to_final_grid_rectangle_m']:.1f} m",
                           f"{p['development_prevalence']:.2%}", f"{p['final_prevalence']:.2%}"])
    lines += table(["地区", "收益训练池位置", "训练池空间块", "最终保留位置", "保留区空间块", "训练到保留块最小距离", "训练池正例率", "保留区正例率"], split_rows)
    lines += ["", "## 最终保留区主结果", "", "", ""]
    values = []
    for event in cfg["regions"]:
        for method, budget in main_conditions:
            s = find(event, method, budget)
            label = NAMES[method] + (f" {budget:.0%}" if method == "representative_shared" else "")
            values.append([EVENTS[event], label, stat(s, "auc"), stat(s, "brier"), stat(s, "f1"),
                stat(s, "call_rate", 2, True), stat(s, "brier_improvement_retained", 2, True)])
    lines += table(["地区", "方法", "AUC ↑", "Brier ↓", "F1 ↑", "专家调用率", "Brier 改善保留率"], values)
    lines += ["", "", "",
        "", "",
        "## 与此前内部验证直接对照", "",
        "", ""]
    values = []
    for r in comparisons:
        label = NAMES[r["method"]] + (f" {r['budget']:.0%}" if r["method"] == "representative_shared" else "")
        s = find(r["event"], r["method"], r["budget"])
        values.append([EVENTS[r["event"]], label, f"{r['previous_internal_auc']:.5f}", stat(s, "auc"),
                       f"{r['previous_internal_brier']:.5f}", stat(s, "brier")])
    lines += table(["地区", "方法", "原内部 AUC", "最终 AUC", "原内部 Brier", "最终 Brier"], values)
    lines += ["", "## 30%/40% 对照与消融", "",
        "方法和预算均在读取保留区标签前确定；以下结果不用于重新选择主方法。", ""]
    values = []
    for event in cfg["regions"]:
        for budget in (.3, .4):
            for method in cfg["methods"]:
                s = find(event, method, budget)
                values.append([EVENTS[event], f"{budget:.0%}", NAMES[method], stat(s, "auc"), stat(s, "brier"),
                    stat(s, "call_rate", 2, True), stat(s, "brier_improvement_retained", 2, True)])
    lines += table(["地区", "预算", "方法", "AUC", "Brier", "调用率", "Brier 改善保留率"], values)
    lines += ["", "", "",
        "## 实测构建与部署组件成本", "",
        "", "",
        "", ""]
    values = []
    for e in cfg["regions"]:
        for r in [r for r in cost_rows if r["event"] == e and r["method"] in ("full", "representative_shared")]:
            values.append([EVENTS[e], NAMES[r["method"]], f"{r['budget']:.0%}", f"{r['controller_s']:.4f}",
                f"{r['expert_profiling_s']:.4f}", f"{r['gain_forest_fit_s']:.4f}", f"{r['build_s']:.4f}",
                f"{1-r['build_ratio_to_full']:.2%}", f"{r['deployment_s']:.4f}"])
    lines += table(["地区", "方法", "预算", "选择器/s", "专家 profiling/s", "收益森林拟合/s", "增量构建/s", "构建减少", "部署组件/s"], values)
    lines += ["", "", ""]
    values = []
    for event in cfg["regions"]:
        for budget in (.3, .4):
            same = [r for r in life if r["event"] == event and r["method"] == "representative_shared" and r["budget"] == budget]
            values.append([EVENTS[event], f"{budget:.0%}"] + [f"{r['ratio']:.3f}" for r in same])
    lines += table(["地区", "One-shot预算"] + [f"M={m}" for m in cfg["lifetime_deployments"]], values)
    lines += ["", "上表为 (增量构建＋M×部署组件)/(Full增量构建＋M×Full部署组件)。共同基模型训练和收益池准备不计入分子分母。", ""]
    base_times = []
    for event in cfg["regions"]:
        r = read(retrained / "base_retraining" / event / "receipt.json")
        base_times.append([EVENTS[event], f"{r['expert_and_inverse_wall_seconds']:.2f}",
                          f"{r['student_wall_seconds']:.2f}", f"{r['elapsed_seconds']:.2f}"])
    lines += table(["地区", "本轮目标逆模型＋专家训练/s", "目标学生训练/s", "基础重训总墙钟/s"], base_times)
    lines += ["", "## 固定预测后的诊断", "",
        "", ""]
    values = [[EVENTS[r["event"]], r["waveform_group"], r["development_n"], r["final_n"],
               f"{r['development_fraction']:.2%}", f"{r['final_fraction']:.2%}", f"{r['final_prevalence']:.2%}",
               f"{r['student_brier']:.5f}", f"{r['full_expert_brier']:.5f}", f"{r['full_router_brier']:.5f}"] for r in group_records]
    lines += table(["地区", "波形组", "收益池数", "最终数", "收益池占比", "最终占比", "最终正例率", "学生Brier", "专家Brier", "Full路由Brier"], values)
    lines += ["", "", "",
        "## 全预算曲线与逐种子记录", "",
        "", "",
        "![Final holdout quality vs profiling cost](quality_vs_cost.png)", "",
        "## 验证与复现", "",
        "", "",
        "```powershell",
        "# 已完成的命令；已有 run01 被保护，不应覆盖或在测试结果上重调。",
        "& 'python' -X utf8 tools/run_final_holdout_gain.py --stage prepare",
        "& 'python' -X utf8 tools/run_final_holdout_gain.py --stage predict",
        "& 'python' -X utf8 tools/verify_final_holdout_gain.py --stage predictions",
        "& 'python' -X utf8 tools/run_final_holdout_gain.py --stage score",
        "& 'python' -X utf8 tools/verify_final_holdout_gain.py --stage scores",
        "```", ""]
    (OUT / "最终保留区实验报告.md").write_text("\n".join(lines), encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    plot_names = {"representative_shared":"One-shot full", "random":"Random", "spatial_random":"Spatial random",
                  "representation_only":"Representation only"}
    colors = {"representative_shared":"#b83535", "random":"#8b8b8b", "spatial_random":"#459256", "representation_only":"#3466aa"}
    for col, event in enumerate(cfg["regions"]):
        for row, key in enumerate(("auc", "brier")):
            ax = axes[row, col]
            for method, label in plot_names.items():
                points = sorted([s for s in summary if s["event"] == event and s["method"] == method and s["complete"]], key=lambda s:s["budget"])
                ax.errorbar([100*s["actual_profile_fraction_mean"] for s in points], [s[key+"_mean"] for s in points],
                    yerr=[s[key+"_sd"] for s in points], marker="o", markersize=4, capsize=3, linewidth=1.4,
                    color=colors[method], label=label)
            ax.axhline(find(event, "full", 1.)[key+"_mean"], color="#222222", linestyle="--", label="Full mean router")
            ax.axhline(find(event, "student", 0.)[key+"_mean"], color="#e5a529", linestyle=":", label="Student")
            ax.set(xlabel="Profiling cost / full profiling (%)", ylabel=key.upper() if key == "auc" else "Brier score", xlim=(12, 65))
            ax.grid(alpha=.18)
            if row == 0:
                ax.set_title("Noto: final spatial holdout" if event == "noto" else "Kaikoura: final spatial holdout")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Frozen final-holdout evaluation (3 query seeds; error bars = sample SD)")
    fig.savefig(OUT / "quality_vs_cost.png", dpi=220)
    fig.savefig(OUT / "quality_vs_cost.svg")
    plt.close(fig)
    unchanged(protocol["input_sha256"])
    unchanged(read(OUT / "prediction_freeze.json")["files_sha256"])
    deliverables = [p for p in OUT.iterdir() if p.is_file() and p.name != "delivery_manifest.json"]
    write_json(OUT / "delivery_manifest.json", dict(completed_utc=utc_now(), status="complete", final_holdout_used=True,
        training_or_tuning_on_final_holdout=False, research_conclusion="Kaikoura largely retains gain; Noto fails spatial extrapolation even with full supervision",
        script_sha256=sha256_file(__file__), files_sha256=identity(deliverables)))
    print(OUT / "最终保留区实验报告.md", flush=True)


if __name__ == "__main__":
    main()
