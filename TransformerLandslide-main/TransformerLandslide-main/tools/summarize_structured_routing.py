"""Describe fixed-run evidence without changing or selecting routing policies."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(out):
    out = Path(out)
    rows = read(out / "comparison.json")
    config = read(out / "resolved_config.json")
    verification = read(out / "verification.json")
    lookup = {(r["event"], r["method"]): r for r in rows}
    details = []
    settings = config["training"]
    lines = ["# 结构化路由固定配置结果解读", "",
        f'本轮只检验预先固定的一组偏好（beta={settings["beta"]}，T={settings["rank_temperature"]}，'
        f'原成本权重乘{settings["cost_multiplier"]}），没有按外层成绩调参。'
        f'{len(config["regions"])}个地区、{len(config["fold_ids"])}折，模式为{config["execution_mode"]}；'
        f'{verification["checked_outputs"]}份硬输出与{verification["checked_spatial_splits"]}个空间划分通过独立核验。'
        "学生、专家、反演代理和历史均值森林均保持冻结，最终保留区未使用。",
        "", "|地区|方法|AUC|AP|Brier|专家调用率|追加成本代理 ms|实测组件 ms|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for event in config["regions"]:
        mean, structured = lookup[event, "mean_route"], lookup[event, "structured"]
        for name, r in (("原均值路由", mean), ("结构化路由", structured)):
            timing = "未测" if r["total_components_ms"] is None else f'{r["total_components_ms"]:.1f}'
            lines.append(f'|{event}|{name}|{r["auc"]:.6f}|{r["ap"]:.6f}|{r["brier"]:.6f}|'
                         f'{r["call_rate"]:.2%}|{r["additional_expert_proxy_ms"]:.1f}|{timing}|')
        profile = read(out / event / "cost_profile.json")
        for fold in config["fold_ids"]:
            root = out / event / f"fold_{fold}"
            with np.load(root / "mean_route/pre_call_plan.npz") as baseline, np.load(root / "structured/pre_call_plan.npz") as policy:
                bc, pc, groups = baseline["called"], policy["called"], policy["group_ids"]
                meta = read(root / "structured/training.json")["metadata"]
                q, r = policy["q"], policy["r"]
                groups_off = sum(q[groups == g][0] <= meta["group_threshold"] for g in np.unique(groups))
                groups_active_mean, groups_active_structured = np.unique(groups[bc]), np.unique(groups[pc])
                details.append(dict(event=event, fold=fold, mean_calls=int(bc.sum()), structured_calls=int(pc.sum()),
                    mean_groups=groups_active_mean.tolist(), structured_groups=groups_active_structured.tolist(),
                    groups_rejected_by_q=int(groups_off), eligible_groups=len(np.unique(groups)),
                    added_calls=int((pc & ~bc).sum()), removed_calls=int((bc & ~pc).sum()),
                    expected_random_cost_ms=float(np.sum(q*r)*profile["row_ms"] + sum(
                        profile["setup_ms"][g]*q[groups == g][0]*(1-np.prod(1-r[groups == g])) for g in np.unique(groups))),
                    hard_cost_ms=float(policy["modeled_cost_ms"]), selected_epochs=meta["epochs"]))
    lines += ["", f'计时口径：每折{config["benchmark"]["warmup"]}次预热后'
        f'{config["benchmark"]["repeats"]}次独立冷缓存的组件总计中位数，再对{len(config["fold_ids"])}折求和；'
        "包括公共路径、路由及专家，不含文件/模型加载、训练、日志和校验。它不是完整端到端耗时。",
        "", "## 如何解读", ""]
    for event in config["regions"]:
        mean, structured = lookup[event, "mean_route"], lookup[event, "structured"]
        group_mean = sum(len(d["mean_groups"]) for d in details if d["event"] == event)
        group_structured = sum(len(d["structured_groups"]) for d in details if d["event"] == event)
        group_off = sum(d["groups_rejected_by_q"] for d in details if d["event"] == event)
        delta_cost = (structured["additional_expert_proxy_ms"]/mean["additional_expert_proxy_ms"]-1
                      if mean["additional_expert_proxy_ms"] else None)
        cost_text = f"追加成本代理变化{delta_cost:+.1%}；" if delta_cost is not None else "原均值路由追加成本为零，比例变化未定义；"
        delta_time = (structured["total_components_ms"]/mean["total_components_ms"]-1
                      if structured["total_components_ms"] is not None else None)
        timing_text = "实际组件耗时未测。" if delta_time is None else f"实际组件耗时变化{delta_time:+.1%}。"
        lines.append(f'- **{event}**：AUC变化{structured["auc"]-mean["auc"]:+.6f}，'
            f'AP变化{structured["ap"]-mean["ap"]:+.6f}，Brier变化{structured["brier"]-mean["brier"]:+.6f}。'
            f'{cost_text}{timing_text}'
            f'{len(config["fold_ids"])}个冷启动批次的计划编码次数合计由{group_mean}变为{group_structured}；'
            f'新策略组头明确关闭的组-批次合计{group_off}。编码次数不能解释为独立波形数量。')
    lines += ["", "成本增加时，单看排序指标改善不能称作等成本胜出。以下仅比较数值，不构成统计显著性或外部事件泛化结论：", ""]
    for event in config["regions"]:
        structured = lookup[event, "structured"]
        better = []
        for method in ["mean_route", *[v for v in config["variants"] if v != "structured"]]:
            other = lookup[event, method]
            if (other["auc"] > structured["auc"] and other["ap"] > structured["ap"]
                    and other["brier"] < structured["brier"]
                    and other["additional_expert_proxy_ms"] < structured["additional_expert_proxy_ms"]):
                better.append(method)
        lines.append(f'- {event}：' + ("、".join(better) + "的AUC/AP均更高、Brier及追加成本代理均更低，未支持完整结构优势。"
            if better else "未发现上述四项均优于完整策略的所列对照；仍需判断成本接近程度与结构归因，不能据此认定成功。"))
    lines += ["", "调用落入额外波形组会增加启动费用，可以结合逐折组数与位置数分析成本变化。"
        "至于策略为何学到这种计划，可能涉及有限组级变化、训练集合与外层部署集合的规模差异、以及随机策略转硬阈值的偏差。"
        "这些仍是待检验解释，不能从本轮指标断言。",
        "", "原均值收益路由仍作为有效基线；新模块的判断以全部固定操作点和消融为依据。"
        "后续如继续，应围绕完整部署批次的组激活学习与预先设定的等成本曲线检验，不能靠外层评价结果反复挑阈值。",
        "", "完整设计见工程根目录 STRUCTURED_ROUTING.md；全部对照见同目录 实验报告.md。"
        "逐折成本/组激活诊断见 structure_diagnostics.json；这些诊断不回流训练。"]
    (out / "首轮结论.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (out / "structure_diagnostics.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.output), ensure_ascii=False, indent=2))
