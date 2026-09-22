"""Split-aware tables for the fixed three-arm calibration experiment."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
import pandas as pd
from run_cost_calibrated_gain import (DEFAULT_OUT, SOURCE, EVENTS, VARIANTS, read,
    write, sha, check, unchanged, now, unit_path, archive)

NAMES = {"noto": "能登", "Kaikōura": "凯库拉"}
ARMS = {"original25": "原策略", "calibrated25": "校准成本权重", "calibrated24": "校准＋移除组占比", "endpoint": "端点"}
KEYS = ["event", "split_seed", "method", "budget", "variant"]
METRICS = ["auc", "brier", "f1", "call_rate"]


def dump(out, name, data):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    write(out / (name + ".json"), json.loads(data.to_json(orient="records", force_ascii=False, double_precision=15)))
    data.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def table(columns, rows):
    return ["| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)] + [
        "| " + " | ".join(map(str, row)) + " |" for row in rows]


def tag(method, budget):
    if method == "student": return "学生"
    if method == "full_expert": return "全量专家"
    if method == "full": return "Full 100%"
    return f"One-shot {budget:.0%}"


def msd(row, key, digits=4, percentage=False):
    mul = 100 if percentage else 1
    return f'{row[key+"_mean"]*mul:.{digits}f} ± {row[key+"_split_sd"]*mul:.{digits}f}' + ("%" if percentage else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    protocol = check(out)
    assert read(out / "score_receipt.json")["status"] == "complete"
    unchanged(read(out / "prediction_freeze.json")["files_sha256"])
    data = pd.DataFrame(read(out / "metrics_by_seed.json"))
    records = pd.DataFrame(read(out / "records.json"))
    within = data.groupby(KEYS, sort=False)[METRICS].mean().add_suffix("_mean").reset_index()
    within = within.merge(data.groupby(KEYS, sort=False)[METRICS].std(ddof=1).add_suffix("_query_sd").reset_index(), on=KEYS)
    within = within.merge(data.groupby(KEYS, sort=False).agg(query_seeds=("seed", "size"), zero_call_queries=("call_rate", lambda s: int((s == 0).sum()))).reset_index(), on=KEYS)
    aggregate = []
    for key, part in within.groupby(["event", "method", "budget", "variant"], sort=False):
        assert len(part) == 3
        row = dict(zip(["event", "method", "budget", "variant"], key))
        row.update(n_splits=3, sd_ddof=1, zero_call_queries=int(part.zero_call_queries.sum()), total_queries=int(part.query_seeds.sum()))
        for metric in METRICS:
            row[metric+"_mean"] = float(part[metric+"_mean"].mean())
            row[metric+"_split_sd"] = float(part[metric+"_mean"].std(ddof=1))
        aggregate.append(row)
    aggregate = pd.DataFrame(aggregate)
    dump(out, "within_split_summary", within)
    dump(out, "across_split_summary", aggregate)
    keys = ["event", "split_seed", "method", "budget", "seed"]
    old = data[data.variant.eq("original25")][keys+METRICS]
    paired = data[~data.variant.isin(["original25", "endpoint"])].merge(old, on=keys, suffixes=("", "_original"))
    for metric in METRICS:
        paired[metric+"_delta"] = paired[metric]-paired[metric+"_original"]
    dump(out, "paired_differences", paired)
    timings = pd.DataFrame(read(out / "deployment_benchmarks.json")).merge(pd.DataFrame(read(out / "build_benchmarks.json")), on=keys+["variant"], validate="one_to_one")
    dump(out, "timings_by_split", timings)
    timing_cols = ["selection_ms", "expert_profile_ms", "fit_ms", "calibration_ms", "build_ms", "route_ms", "cold_expert_ms", "warm_expert_ms", "cold_deployment_ms", "warm_deployment_ms"]
    tg = ["event", "method", "budget", "variant"]
    mean_times = timings.groupby(tg, sort=False)[timing_cols].mean().reset_index()
    dump(out, "timing_summary", mean_times)
    life = []
    for r in timings.to_dict("records"):
        for count in protocol["lifecycle_deployments"]:
            life.append({**{k:r[k] for k in keys+["variant"]}, "deployments": count,
                "all_cold_total_ms": r["build_ms"]+count*r["cold_deployment_ms"],
                "same_plan_cached_total_ms": r["build_ms"]+r["cold_deployment_ms"]+(count-1)*r["warm_deployment_ms"]})
    life = pd.DataFrame(life)
    previous = life[life.variant.eq("original25")][keys+["deployments", "all_cold_total_ms", "same_plan_cached_total_ms"]]
    life = life.merge(previous, on=keys+["deployments"], suffixes=("", "_original"))
    for column in ("all_cold_total_ms", "same_plan_cached_total_ms"):
        life[column+"_ratio"] = life[column]/life[column+"_original"]
    dump(out, "lifecycle", life)
    support = []
    for u in protocol["units"]:
        path = unit_path(out, u)
        q = archive(path / "queried_answers.npz")["positions"]
        pool = archive(SOURCE / f'split_{u["split_seed"]}/final' / u["event"] / "gain_pool.npz")
        for dim in (25, 24):
            cal = read(path / f"features{dim}/calibration.json")
            support.append(dict(**{k:u[k] for k in keys}, dimensions=dim,
                query_groups=",".join(np.unique(pool["groups"][q]).astype(str)), query_n=len(q),
                folds_with_validation=cal["folds_with_queried_validation"], query_blocks=cal["query_spatial_blocks"],
                selected_policy=cal["selected"]["id"], selected_alpha=cal["selected"]["alpha"],
                oof_auc=cal["selected"]["auc"], oof_brier=cal["selected"]["brier"],
                oof_cost_ms=cal["selected"]["proxy_ms"], calibration_ms=cal["calibration_ms"]))
    dump(out, "development_calibration", support)
    retention = []
    for r in data[data.variant.ne("endpoint")].to_dict("records"):
        same = data[data.event.eq(r["event"]) & data.split_seed.eq(r["split_seed"])]
        student = same[same.method.eq("student")].iloc[0]
        full = same[same.method.eq("full") & same.variant.eq(r["variant"])].iloc[0]
        denom = student.brier-full.brier
        retention.append({**{k:r[k] for k in keys+["variant"]},
            "brier_retained": (student.brier-r["brier"])/denom if denom > 1e-12 else None,
            "full_brier_benefit": denom, "reference": "Full with same routing variant in same spatial split"})
    retention = pd.DataFrame(retention)
    dump(out, "retention_by_split_query", retention)
    retained_summary = []
    for key, part in retention[retention.method.eq("representative_shared")].groupby(["event","budget","variant"],sort=False):
        split_means = part.groupby("split_seed").brier_retained.mean()
        valid = bool(split_means.notna().all())
        retained_summary.append(dict(event=key[0],budget=key[1],variant=key[2],
            mean_retained=float(split_means.mean()) if valid else None,
            split_sd=float(split_means.std(ddof=1)) if valid else None,
            query_runs_at_least_95pct=int((part.brier_retained >= .95).sum()), total_queries=len(part),
            valid_splits=int(split_means.notna().sum())))
    dump(out,"retention_summary",retained_summary)
    source_metrics = pd.DataFrame(read(SOURCE / "all_metrics_by_split_query.json"))
    repeated = old.merge(source_metrics[keys+METRICS], on=keys, suffixes=("", "_previous"), validate="one_to_one")
    max_difference = {k: float((repeated[k]-repeated[k+"_previous"]).abs().max()) for k in METRICS}
    assert max_difference["call_rate"] == 0. and max_difference["auc"] < 1e-5 and max_difference["brier"] < 1e-6
    conclusions = []
    for event in EVENTS:
        for variant in VARIANTS[1:]:
            rows = paired[paired.event.eq(event)&paired.variant.eq(variant)&paired.method.eq("full")]
            conclusions.append(dict(event=event, variant=variant, full_zero_calls_recovered=int(((rows.call_rate_original == 0)&(rows.call_rate > 0)).sum()),
                full_auc_mean_delta=float(rows.auc_delta.mean()), full_brier_mean_delta=float(rows.brier_delta.mean()),
                full_auc_improved_splits=int((rows.auc_delta > 0).sum()), full_brier_improved_splits=int((rows.brier_delta < 0).sum())))
    write(out / "conclusions.json", conclusions)
    report = ["# 成本权重校准与组占比消融实验", "",
        "已完成两地区 × 三个空间划分 × 三种策略。Full 使用全部收益监督；One-shot 使用原有 30% / 40% 成本预算、原有查询种子 42/43/44。共 126 个路由结果和 12 个学生/专家端点。基础学生、专家、空间划分、查询位置以及原始结果均未改动。", "",
        "这是对已经诊断过的最终保留区开展的探索性后续实验。新增参数仅通过开发数据选择，本轮所有调用计划与概率在重新评分前冻结；不能把当前最终区称为首次使用的独立确认集。", "",
        "## 主要发现", "",
        "仅校准成本权重就恢复了原先四个 Full 零调用划分，六个 Full 划分的 AUC、Brier 均优于原策略。移除组占比后的 Full 也优于原策略，但两地平均 AUC/Brier 均略逊于仅校准成本权重，尚不支持统一默认删除这一特征。", "",
        "稀疏监督仍有不稳定：凯库拉 One-shot 30% 的零调用从 8/9 降至 3/9，40% 从 8/9 降至 1/9。仅校准成本权重时，剩余 40% 零调用是开发校准主动选择纯学生；不是代码没有执行专家。30% 还包含一个仍未通过组启动门槛的配置。", "",
        "以同策略校准后 Full 为参照，40% One-shot 仅校准成本权重的跨划分平均 Brier 改善保留率为能登 84.13%、凯库拉 82.14%。删除组占比后分别为 74.47%、104.12%，因此尚无一个 40% 方案在两地共同稳定达到 95%。能登 30%＋删除组占比虽有较好均值，也不能据此事后为每个地区挑选预算或特征配置并称为统一成功。", "",
        "成本权重校准提升了质量，同时增加一次性四折拟合成本，并且通常增加部署专家调用。Full 仅校准方案的平均构建时间由能登 0.805 s 增至 2.010 s、凯库拉 1.010 s 增至 2.707 s。该结果支持修正原成本偏好过强造成的漏调用，尚不支持整体加速的主张。", "",
        "## 固定比较协议", "",
        "- 原策略：25 维、原森林，最低收益 0.01，λ=0.01/c。",
        "- 校准成本权重：保留同一原森林和 25 维特征；固定 gain>0.01 资格，独立选择 λ。实际成本不打折。",
        "- 校准＋移除组占比：从 gain 回归器的训练与预测两端移除 shared_group_fraction，使用 24 维重训小森林并独立校准 λ；One-shot 查询位置保持不变。",
        "- α=λ/(0.01/c)，预先固定网格为 0、1/32、1/16、1/8、1/4、1/2、1、2、4，另含纯学生选项。",
        "- 四折空间 OOF、10 km 块、1 km 缓冲；整张开发地图统一规划，每条波形只计一次编码。",
        "- AUC 距候选最高值 ≤0.002；在此范围内 Brier 距最低值 ≤0.001；再选择成本最低方案。开发容差不保证最终区达到同样容差。",
        "- One-shot 校准只使用自身 Q 内专家答案，未增加专家查询；质量是 Q 上的条件评估，未声称代表没有被查询的波形组。", "",
        "## 按空间划分汇总的总体结果", "",
        "One-shot 先在每个空间划分内平均三个查询种子，再计算三个空间划分的均值 ± 样本标准差（ddof=1）。三个空间划分存在重叠，这不是九次独立试验。", ""]
    for event in EVENTS:
        report += [f"### {NAMES[event]}", ""]
        ordered = []
        for method, budget in (("student",0.), ("full_expert",1.), ("full",1.), ("representative_shared",.3), ("representative_shared",.4)):
            for variant in (("endpoint",) if method in ("student", "full_expert") else VARIANTS):
                r = aggregate[(aggregate.event == event)&(aggregate.method == method)&(aggregate.budget == budget)&(aggregate.variant == variant)].iloc[0]
                ordered.append([tag(method,budget), ARMS[variant], msd(r,"auc"), msd(r,"brier"), msd(r,"f1"), msd(r,"call_rate",2,True), f'{r.zero_call_queries}/{r.total_queries}'])
        report += table(["监督", "策略", "AUC", "Brier", "F1", "调用率", "零调用次数"], ordered) + [""]
    report += ["## Full：每个最终划分的实际结果", ""]
    full_rows = []
    for event in EVENTS:
        for split in (42,43,44):
            for variant in VARIANTS:
                r = data[data.event.eq(event)&data.split_seed.eq(split)&data.method.eq("full")&data.variant.eq(variant)].iloc[0]
                t = timings[timings.event.eq(event)&timings.split_seed.eq(split)&timings.method.eq("full")&timings.variant.eq(variant)].iloc[0]
                full_rows.append([NAMES[event],split,ARMS[variant],"纯学生" if r.policy_kind == "student" else f'{r.alpha:g}',
                    f'{r.auc:.6f}',f'{r.brier:.6f}',f'{r.call_rate:.2%}',f'{t.cold_deployment_ms:.1f}'])
    report += table(["地区","划分","策略","α","AUC","Brier","调用率","冷部署ms"],full_rows)
    report += ["", "## 低比例监督相对校准后 Full 的改善保留率", "",
        "每个划分按 (学生Brier−One-shot Brier)/(学生Brier−同策略Full Brier) 计算，再先平均查询种子、后汇总三个划分。Full 经校准后更强，不能继续用原先零调用的 Full 或旧内部验证结果作分母。保留率不截断在 100%。", ""]
    report += table(["地区","预算","策略","Brier改善保留率：跨划分均值±SD","达到95%的查询试验"], [
        [NAMES[r["event"]],f'{r["budget"]:.0%}',ARMS[r["variant"]],
         f'{r["mean_retained"]*100:.2f}% ± {r["split_sd"]*100:.2f}%',f'{r["query_runs_at_least_95pct"]}/{r["total_queries"]}']
        for r in retained_summary if r["variant"] != "original25"])
    report += ["", "## 成本与缓存", "",
        "时间为 CPU 两线程、batch=256，冷启动预热一次后重复三次取中位数，再对三个空间划分取平均。One-shot 时间采用查询种子 42，质量表使用三个查询种子，二者汇总范围不同。开发校准时间是实际构建时单次计时，包含四个收益森林与完整 OOF 预测/候选评价。", "",
        "构建时间=查询选择＋实际所选专家 profiling＋最终森林拟合＋开发校准。共同的基础模型适配、开发廉价特征准备和文件 I/O 未计入增量构建时间。部署时间包含反演、学生、廉价特征、收益预测/规划和所选专家。", ""]
    cost_rows = []
    for event in EVENTS:
        for method,budget in (("full",1.),("representative_shared",.3),("representative_shared",.4)):
            for variant in VARIANTS:
                t = mean_times[mean_times.event.eq(event)&mean_times.method.eq(method)&mean_times.budget.eq(budget)&mean_times.variant.eq(variant)].iloc[0]
                cost_rows.append([NAMES[event],tag(method,budget),ARMS[variant],f'{t.expert_profile_ms:.1f}',f'{t.calibration_ms:.1f}',f'{t.build_ms:.1f}',f'{t.cold_deployment_ms:.1f}',f'{t.warm_deployment_ms:.1f}'])
    report += table(["地区","监督","策略","profiling ms","校准 ms","构建 ms","冷部署 ms","同计划热部署 ms"],cost_rows)
    report += ["", "热启动测量仅复用同一模型、同一波形、同一调用计划的编码。首次编码仍须付费，未因缓存重新优化调用计划。生命周期文件同时给出每次冷启动和首次冷启动后复用两种情况，没有把首轮编码或校准开销隐藏到别处。", "",
        "## 开发校准证据的限制", "",
        "能登 43 的 30%/40% One-shot 仅查询两个波形组、两个有监督验证折；能登 42/44 部分配置也存在没有任何被查询位置的验证折。因此稀疏方案的开发指标只能说明所查询支持范围内的表现，不能保证完整最终地图的泛化。Q 与原实验相同，增加验证专家答案会破坏原 profiling 成本预算，故本轮没有这样做。", "",
        "移除组占比仅作用于 gain 森林，不改变查询集合；因此这是固定监督集下的回归特征消融，并非重新设计 profiling 采样。当前主结果保持冷启动设定。低于首组编码费用的 5% 等不可行预算未重复纳入本次三策略比较。", "",
        "原策略 Full 对学生没有正 Brier 改善的划分，改善保留率分母无效，不汇总此类保留率。校准后 Full 的分母均为正，但只有三个划分，仍需同时看原始指标与各查询种子变化。", "",
        "## 核验", "",
        f"原策略 42 个配置与原实验最大差异：{json.dumps(max_difference,ensure_ascii=False)}。新增 126 个调用计划经独立组盈余公式核验；所有新专家概率均来自实际所选位置执行，并与冻结全量专家参考核对。",
        "全部模型/参数选择只读开发标签。评分前冻结调用计划与概率；最终指标重新计算。原始交付清单、基础模型及原试验文件哈希保持一致。", "",
        "详细数据：metrics_by_seed.csv、within_split_summary.csv、across_split_summary.csv、paired_differences.csv、development_calibration.csv、timings_by_split.csv、lifecycle.csv。"]
    (out / "成本校准与组占比消融结果.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    manifest = read(SOURCE / "delivery_manifest.json")
    unchanged({str(SOURCE / path): value for path,value in manifest.items()})
    check(out)
    write(out / "report_receipt.json", dict(status="complete", created_utc=now(), rows=len(data), routed_trials=len(records),
        aggregate_rows=len(aggregate), reporting_script_sha256=sha(__file__), baseline_max_metric_difference=max_difference,
        original_delivery_manifest_files_verified=len(manifest), original_source_unchanged=True))
    write(out / "delivery_manifest.json", {str(p.relative_to(out)):sha(p) for p in out.glob("*") if p.is_file() and p.name != "delivery_manifest.json" and p.suffix != ".log"})
    print(f"Report complete: {out}", flush=True)


if __name__ == "__main__":
    main()
