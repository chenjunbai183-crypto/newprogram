"""Build the review report from frozen, verified quality and runtime records.

Does not rerun selection, refit models, or overwrite original experiment files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("noto", "Kaikōura")
EVENT_NAMES = {"noto": "能登", "Kaikōura": "凯库拉"}
LABELS = {
    "representative_shared": "一次性完整覆盖",
    "representation_only": "仅表示覆盖",
    "state_spatial": "仅状态/空间覆盖",
    "no_shared_optimization": "去掉组组合优化",
    "random": "一次性随机",
    "spatial_random": "一次性空间随机",
    "iterative_reference": "上一轮迭代主动",
    "old_random": "上一轮随机",
    "full": "完整监督",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(rows, event, method, budget):
    matches = [r for r in rows if (r["event"], r["method"], r["budget"]) == (event, method, budget)]
    assert len(matches) == 1
    return matches[0]


def stat(row, key, digits=6, scale=1):
    mean, sd = row[key + "_mean"] * scale, row[key + "_sd"] * scale
    return f"{mean:.{digits}f}" if row["method"] == "full" else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def link(path, label):
    return f"[{label}](<{path.resolve().as_posix()}>)"


def figures(out, quality, historical, lifecycle):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    methods = [
        ("representative_shared", "One-shot: full coverage", "#bb3543", "-"),
        ("representation_only", "One-shot: representation only", "#a16eba", "-"),
        ("spatial_random", "One-shot: spatial random", "#2296a6", "-"),
        ("random", "One-shot: random", "#84939a", "-"),
        ("iterative_reference", "Iterative active (previous)", "#634b9d", "--"),
        ("old_random", "Random (previous; different warm start)", "#537088", "--"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8))
    for i, event in enumerate(EVENTS):
        full = pick(quality, event, "full", 1.)
        for j, (metric, ylabel, scale) in enumerate([
            ("auc", "ROC AUC", 1), ("brier", "Brier score", 1),
            ("brier_retention", "Brier improvement retained (%)", 100),
        ]):
            ax = axes[i, j]
            for method, label, color, style in methods:
                rows = sorted([r for r in quality + historical if r["event"] == event
                               and r["method"] == method and r["status"] == "ok"],
                              key=lambda r: r["budget"])
                ax.errorbar([100*r["actual_profile_fraction_mean"] for r in rows],
                            [scale*r[metric+"_mean"] for r in rows],
                            yerr=[scale*r[metric+"_sd"] for r in rows],
                            label=label, color=color, linestyle=style, marker="o",
                            linewidth=2 if method == "representative_shared" else 1.1,
                            markersize=3.5, capsize=2)
            ax.axhline(scale*full[metric+"_mean"], color="#242424", ls=":", label="Full supervision")
            ax.scatter([100], [scale*full[metric+"_mean"]], color="#242424", marker="*", s=75)
            ax.set(title=event, xlabel="Profiling cost / full cost (%)", ylabel=ylabel, xlim=(15, 103))
            ax.grid(alpha=.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, -.025), fontsize=9)
    fig.suptitle("One-shot gain profiling with the original mean router\n"
                 "Four spatial folds pooled per seed; three query seeds, mean ± sample SD", fontsize=14)
    fig.subplots_adjust(left=.065, right=.99, top=.87, bottom=.18, wspace=.34, hspace=.4)
    for suffix in ("png", "svg"):
        fig.savefig(out/f"quality_review.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    specs = [("full", 1., "Full 100%"), ("iterative_reference", .4, "Iterative 40%"),
             ("representative_shared", .3, "One-shot 30%"), ("representative_shared", .4, "One-shot 40%")]
    components = [("build_common_input_ms", "Cheap input preparation", "#aab9c6"),
                  ("expert_profile_ms", "Real expert profiling", "#398ea3"),
                  ("acquisition_ms", "Query selector", "#c94b50"),
                  ("final_router_fit_ms", "Final gain-forest fit", "#9a7bb4")]
    for ax, event in zip(axes, EVENTS):
        rows = [pick(lifecycle, event, method, budget) for method, budget, _ in specs]
        left = np.zeros(len(rows))
        for key, label, color in components:
            values = np.array([r[key]/1000 for r in rows])
            ax.barh(np.arange(len(rows)), values, left=left, color=color, label=label, height=.6)
            left += values
        for i, value in enumerate(left):
            ax.text(value+.018*max(left), i, f"{value:.3f} s", va="center", fontsize=9)
        ax.set(yticks=np.arange(len(rows)), yticklabels=[s[2] for s in specs],
               xlabel="Router-build components (s; sum of four folds)", title=event,
               xlim=(0, max(left)*1.21))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.17)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.045))
    fig.suptitle("Current CPU measurements: fixed query seed 42\n"
                 "Expert/common components: warmup + 3 cold repeats; median per fold", fontsize=13)
    fig.tight_layout(rect=(0, .10, 1, .90))
    for suffix in ("png", "svg"):
        fig.savefig(out/f"build_components.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def report(out):
    quality, historical = read(out/"summary.json"), read(out/"historical_comparison.json")
    lifecycle, pooled = read(out/"lifecycle.json"), read(out/"pooled_by_seed.json")
    verification, audit = read(out/"verification.json"), read(out/"summary_verification.json")
    runtime = read(out/"runtime_benchmark_manifest.json")
    assert verification["passed"] and audit["passed"] and runtime["status"] == "verified"
    lines = ["# 一次性共享成本代表性收益获取：本轮结论", "",
        "", "",
        "## 方法和冻结范围", "",
        "", "",
        "", "",
        "## 主方法质量", "",
        "", "",
        "|地区|成本预算|AUC|Brier|F1|Brier改善保留率|选择器ms|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.2, .3, .4, .6, 1.):
            r = pick(quality, event, "full" if budget == 1. else "representative_shared", budget)
            lines.append(f"|{EVENT_NAMES[event]}|{budget:.0%}|{stat(r,'auc')}|{stat(r,'brier')}|{stat(r,'f1')}|{stat(r,'brier_retention',2,100)}%|{stat(r,'acquisition_ms',2)}|")
    lines += ["", "", "",
              "|地区|预算|种子42保留率|种子43保留率|种子44保留率|平均专家调用率|完整监督调用率|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        full = pick(quality, event, "full", 1.)
        for budget in (.3, .4):
            r = pick(quality, event, "representative_shared", budget)
            parts = [next(v for v in pooled if (v["event"],v["method"],v["budget"],v["seed"])
                          == (event,"representative_shared",budget,seed)) for seed in (42,43,44)]
            lines.append(f"|{EVENT_NAMES[event]}|{budget:.0%}|" + "|".join(f"{v['brier_retention']:.2%}" for v in parts)
                         + f"|{r['call_rate_mean']:.2%}|{full['call_rate_mean']:.2%}|")
    lines += ["", "", "",
        "## 与冻结历史及消融比较", "",
        "|地区|预算|方法|AUC|Brier|Brier改善保留率|",
        "|---|---:|---|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.3, .4):
            for method in ("representative_shared", "representation_only", "state_spatial", "no_shared_optimization", "random", "spatial_random", "iterative_reference", "old_random"):
                r = pick(quality+historical, event, method, budget)
                lines.append(f"|{EVENT_NAMES[event]}|{budget:.0%}|{LABELS[method]}|{stat(r,'auc')}|{stat(r,'brier')}|{stat(r,'brier_retention',2,100)}%|")
    lines += ["", "", "",
        "", "",
        "", "",
        "## 真实构建成本", "",
        "", "",
        "|地区|方法|预算|真实专家s|选择器s|最终森林s|公共准备s|构建总s|较Full构建减少|部署组件s|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for method, budget in (("full",1.), ("iterative_reference",.3), ("iterative_reference",.4),
                               ("representative_shared",.3), ("representative_shared",.4)):
            r = pick(lifecycle, event, method, budget)
            lines.append(f"|{EVENT_NAMES[event]}|{LABELS[method]}|{budget:.0%}|{r['expert_profile_ms']/1000:.3f}|{r['acquisition_ms']/1000:.3f}|{r['final_router_fit_ms']/1000:.3f}|{r['build_common_input_ms']/1000:.3f}|{r['build_components_ms']/1000:.3f}|{1-r['build_ratio_to_full']:.2%}|{r['deployment_components_ms']/1000:.3f}|")
    lines.append("")
    for event in EVENTS:
        a, b = (pick(lifecycle, event, "representative_shared", v) for v in (.3,.4))
        old = pick(lifecycle, event, "iterative_reference", .4)
        lines += [f"{EVENT_NAMES[event]}30%/40%构建时间分别减少{1-a['build_ratio_to_full']:.2%}/{1-b['build_ratio_to_full']:.2%}。同40%预算时，选择器从旧方法{old['acquisition_ms']/1000:.3f}s降到{b['acquisition_ms']/1000:.3f}s，减少{1-b['acquisition_ms']/old['acquisition_ms']:.2%}。", ""]
    lines += ["", "",
        "## 生命周期仍有限制", "",
        "下表为(构建+M×部署)/Full，M表示同样四折工作量重复M次，每次冷启动。", "",
        "|地区|预算|M=1|M=5|M=10|M=50|M=100|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.3,.4):
            r = pick(lifecycle, event, "representative_shared", budget)
            lines.append(f"|{EVENT_NAMES[event]}|{budget:.0%}|" + "|".join(f"{r[f'total_M{m}_ratio_to_full']:.4f}" for m in (1,5,10,50,100)) + "|")
    lines += ["", "", "",
        "## 核验和可追溯交付", "",
        f"质量独立核验通过：{verification['checked_outputs']}份输出、{verification['checked_query_batches']}批查询、{verification['checked_coverage_objectives']}个覆盖目标、{verification['checked_spatial_splits']}个空间划分；另做{verification['selector_replays']}次选择器重放。完整监督逐点复现原均值路由，原始输入/冻结代码哈希不变，未访问最终保留区。", "",
        f"统计审计通过：重算{audit['pooled_seed_records']}条种子合并记录、{audit['summary_rows']}行统计、{audit['runtime_conditions']}个真实计时条件及{audit['lifecycle_rows']}行生命周期记录。16份旧迭代策略重跑的查询集、收益、预测、调用结果均与历史逐点相同。新增5项单元测试已通过，包含小规模穷举覆盖最优性、费用可行性、无标签接口和确定性重放。", "",
        "", "",
        "", "",
        link(ROOT/"ONE_SHOT_GAIN_PROFILING.md", "方法、公式和复现命令") + "；" + link(out/"实验报告.md", "全部预算原始指标") + "；" + link(out/"生命周期成本.md", "全部真实时间分项") + "。", "",
        f"![质量与profiling成本]({(out/'quality_review.png').as_posix()})", "",
        f"![构建时间分项]({(out/'build_components.png').as_posix()})", ""]
    (out/"本轮结论.md").write_text("\n".join(lines), encoding="utf-8")
    figures(out, quality, historical, lifecycle)
    sources = [out/name for name in ("summary.json", "pooled_by_seed.json", "historical_comparison.json",
               "lifecycle.json", "manifest.json", "runtime_benchmark.json", "runtime_benchmark_manifest.json",
               "verification.json", "summary_verification.json", "controller_refresh_verification.json")]
    sources += [ROOT/name for name in ("src/one_shot_gain.py", "params/one_shot_gain_20260921.json",
                "tests/test_one_shot_gain.py", "tools/run_one_shot_gain.py", "tools/verify_one_shot_gain.py",
                "tools/summarize_one_shot_gain.py", "tools/benchmark_one_shot_gain.py",
                "tools/report_one_shot_gain.py", "ONE_SHOT_GAIN_PROFILING.md")]
    products = [out/name for name in ("本轮结论.md", "quality_review.png", "quality_review.svg",
                                     "build_components.png", "build_components.svg")]
    manifest = {"status": "complete", "derived_report_only": True, "quality_verification": verification,
                "summary_verification": audit, "unit_tests_passed_during_implementation": 5,
                "new_runtime_conditions": 104, "unchanged_iterative_runtime_conditions": 16,
                "sources_sha256": {str(p.resolve()): digest(p) for p in sources},
                "products_sha256": {str(p.resolve()): digest(p) for p in products}}
    (out/"delivery_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(f"Verified review report and figures: {out/'本轮结论.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    report(Path(parser.parse_args().output).resolve())
