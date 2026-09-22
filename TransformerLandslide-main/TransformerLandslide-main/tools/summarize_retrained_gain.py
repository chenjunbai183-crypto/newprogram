"""Pool freshly retrained-router results and compare with frozen prior results."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.cross_event import write_json
from src.harm_data import read_json
from src.harm_evaluation import quality
from summarize_active_gain import csv_file
from summarize_one_shot_gain import plot, report


def summarize(out):
    out = Path(out)
    config, records = read_json(out/"resolved_config.json"), read_json(out/"fold_records.json")
    sum_keys = ("profile_cost_ms", "full_profile_cost_ms", "acquisition_ms", "ensemble_fit_ms",
        "ensemble_prediction_ms", "decision_planning_ms", "acquisition_selection_ms", "final_router_fit_ms",
        "deployment_expert_proxy_ms", "deployment_calls", "queried_n", "train_n", "activated_groups",
        "query_rounds", "build_proxy_plus_measured_controller_ms")
    pooled, endpoints = [], []
    for event in config["regions"]:
        labels, students, experts = [], [], []
        for fold in config["fold_ids"]:
            with np.load(out/event/f"fold_{fold}"/"offline_evaluation.npz") as data:
                labels.append(data["labels"])
                experts.append(data["expert"])
            with np.load(out/event/f"fold_{fold}"/"full/b100/s420/output.npz") as data:
                students.append(data["student"])
        y, s, e = map(np.concatenate, (labels, students, experts))
        for method, p in (("student", s), ("full_expert", e)):
            endpoints.append(dict(event=event, method=method, n=len(y), **quality(y, p)))
        keys = sorted(set((r["method"],r["budget"],r["seed"]) for r in records if r["event"]==event))
        for method, budget, seed in keys:
            parts = sorted([r for r in records if (r["event"],r["method"],r["budget"],r["seed"])
                            == (event,method,budget,seed)], key=lambda r:r["fold"])
            assert len(parts) == 4
            predictions = []
            for r in parts:
                with np.load(r["output_path"]) as saved:
                    predictions.append(saved["final"])
            row = dict(event=event, method=method, budget=budget, seed=seed, n=len(y),
                status="ok" if all(r["status"]=="ok" for r in parts) else "infeasible_first_group_activation",
                **quality(y, np.concatenate(predictions)), **{k:sum(r[k] for r in parts) for k in sum_keys})
            row.update(actual_profile_fraction=row["profile_cost_ms"]/row["full_profile_cost_ms"],
                       queried_fraction=row["queried_n"]/row["train_n"], call_rate=row["deployment_calls"]/len(y))
            pooled.append(row)
        full = next(r for r in pooled if r["event"]==event and r["method"]=="full")
        student = next(r for r in endpoints if r["event"]==event and r["method"]=="student")
        for r in (r for r in pooled if r["event"]==event):
            for metric, sign in (("brier", -1), ("auc", 1)):
                denom = sign*(full[metric]-student[metric])
                r[metric+"_retention"] = (sign*(r[metric]-student[metric])/denom
                    if denom>1e-12 and r["status"]=="ok" else None)
                r[metric+"_delta_full"] = r[metric]-full[metric]
    stat_keys = ("auc", "ap", "brier", "f1", "binary_accuracy", "precision", "recall", "fpr", "balanced_accuracy",
        "brier_retention", "auc_retention", "actual_profile_fraction", "queried_fraction", "call_rate", "profile_cost_ms",
        "acquisition_ms", "final_router_fit_ms", "deployment_expert_proxy_ms", "build_proxy_plus_measured_controller_ms",
        "brier_delta_full", "auc_delta_full")
    stats = []
    for event, method, budget in sorted(set((r["event"],r["method"],r["budget"]) for r in pooled)):
        parts = [r for r in pooled if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        row = dict(event=event, method=method, budget=budget, n_seeds=len(parts), status=parts[0]["status"])
        for key in stat_keys:
            values = [r[key] for r in parts if r[key] is not None]
            row[key+"_mean"] = float(np.mean(values)) if values else None
            row[key+"_sd"] = float(np.std(values,ddof=1)) if len(values)>1 else (0. if values else None)
        stats.append(row)
    for name, rows in (("summary",stats),("pooled_by_seed",pooled),("endpoints",endpoints)):
        write_json(out/f"{name}.json",rows)
        csv_file(out/f"{name}.csv",rows)
    old = read_json(ROOT/config["historical_one_shot_dir"]/"summary.json")
    compare = []
    for r in stats:
        previous = next(o for o in old if (o["event"],o["method"],o["budget"])==(r["event"],r["method"],r["budget"]))
        item = {k:r[k] for k in ("event","method","budget","status")}
        for metric in ("auc", "brier", "f1", "brier_retention", "call_rate", "actual_profile_fraction"):
            before, after = previous[metric+"_mean"], r[metric+"_mean"]
            item.update({"previous_"+metric:before, "current_"+metric:after,
                         "delta_"+metric:None if before is None or after is None else after-before})
        compare.append(item)
    write_json(out/"before_after.json",compare)
    csv_file(out/"before_after.csv",compare)
    plot(out,config,stats,[])
    report(out,config,stats,[],endpoints)
    p = out/"实验报告.md"
    p.write_text(p.read_text(encoding="utf-8").replace(
        "仅构建期的查询集合变化；学生、专家、25维部署特征、64棵收益森林规格和原均值规划器冻结。",
        "两地反演、专家适配部分和静态学生均已按原设置重新训练；随后冻结这些新模型，比较收益获取方法。25维部署特征、64棵收益森林规格和原均值规划器不变。"),encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    summarize(Path(parser.parse_args().output).resolve())
