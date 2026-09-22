"""Real profiling/deployment timings and unchanged iterative-controller refresh."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.cross_event import write_json,utc_now
from src.dataset_bundle import sha256_file
from src.harm_data import load_event,read_json
from src.harm_runtime import FrozenRuntime
from benchmark_active_gain import benchmark_trial
from run_active_gain import run_trial as refresh_iterative_trial
from summarize_one_shot_gain import LABELS
from summarize_active_gain import csv_file


def lifecycle(out,config,records):
    rows=[]
    for event,method,budget in sorted(set((r["event"],r["method"],r["budget"]) for r in records)):
        parts=[r for r in records if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        keys=("profile_cost_ms","expert_profile_ms","acquisition_ms","final_router_fit_ms","build_common_input_ms",
              "build_components_ms","mean_router_ms","deployment_expert_ms","deployment_components_ms")
        row=dict(event=event,method=method,budget=budget,seed=parts[0]["seed"],n_folds=len(parts),
                 **{k:sum(r[k] for r in parts) for k in keys})
        for count in config["lifetime_deployments"]:
            row[f"total_M{count}_ms"]=row["build_components_ms"]+count*row["deployment_components_ms"]
        rows.append(row)
    for row in rows:
        full=next(r for r in rows if r["event"]==row["event"] and r["method"]=="full")
        for name in ("build","deployment"):
            row[name+"_ratio_to_full"]=row[name+"_components_ms"]/full[name+"_components_ms"]
        for count in config["lifetime_deployments"]:
            row[f"total_M{count}_ratio_to_full"]=row[f"total_M{count}_ms"]/full[f"total_M{count}_ms"]
    write_json(out/"lifecycle.json",rows)
    csv_file(out/"lifecycle.csv",rows)
    text=["# 一次性收益获取：真实组件与生命周期成本", "",
        "查询名单和路由器先冻结，再真实执行专家。固定种子42，完整监督为420。每条件1次预热＋3次独立冷缓存重复；各折取中位数后相加。所有表都是四个独立构建/部署批次的合计，不是一个最终模型的单次训练。", "",
        "构建=公共廉价输入准备+专家profiling+选择器+最终收益森林训练。选择器/森林时间来自本轮串行构建；公共路径、真实专家和部署路径在此基准测量。公共输入包含整张原开发地图的反演、学生和无标签邻域特征，与原调用合同一致。排除模型/文件加载、审计I/O、独立校验和已存在基模型的训练成本；这是组件基准，不是新地图端到端计时。", "",
        "旧iterative策略的30%/40%预算按原代码、原种子本轮重新运行，最终查询集、收益预测和调用名单必须逐点等于历史记录；没有优化它的参数或策略。其选择器时间也是本轮重测。新方法每轨迹只做一次专家查询，旧方法按原各轮顺序执行并复用轮间编码缓存；方法/折/重复之间缓存独立。", "",
        "|事件|方法|预算|专家profiling代理ms|真实profiling ms|选择器ms|森林训练ms|公共准备ms|构建总ms|部署组件ms|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"|{r['event']}|{LABELS[r['method']]}|{r['budget']:.0%}|{r['profile_cost_ms']:.2f}|{r['expert_profile_ms']:.2f}|{r['acquisition_ms']:.2f}|{r['final_router_fit_ms']:.2f}|{r['build_common_input_ms']:.2f}|{r['build_components_ms']:.2f}|{r['deployment_components_ms']:.2f}|")
    text += ["", "|事件|方法|预算|M=1总ms|M=5总ms|M=10总ms|M=50总ms|M=100总ms|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"|{r['event']}|{LABELS[r['method']]}|{r['budget']:.0%}|"+"|".join(f"{r[f'total_M{m}_ms']:.2f}" for m in config["lifetime_deployments"])+"|")
    text += ["", "|事件|方法|预算|M=1/Full|M=5/Full|M=10/Full|M=50/Full|M=100/Full|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["method"] in ("representative_shared","iterative_reference"):
            text.append(f"|{r['event']}|{LABELS[r['method']]}|{r['budget']:.0%}|"+"|".join(f"{r[f'total_M{m}_ratio_to_full']:.4f}" for m in config["lifetime_deployments"])+"|")
    text += ["", "M表示相同四折部署工作量重复M次、每次冷启动。质量均值来自3个查询种子，而此处计时只用预先指定种子42；不能将计时种子的偶然质量当作3种子结论。更快但质量下降的方案不能认定成功。", ""]
    (out/"生命周期成本.md").write_text("\n".join(text),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    out=Path(parser.parse_args().output).resolve()
    config=read_json(out/"resolved_config.json")
    manifest=read_json(out/"manifest.json")
    if manifest["status"]!="verified":
        raise ValueError("Quality experiment must be frozen and verified first")
    destination=out/"runtime_benchmark.json"
    if destination.exists():
        raise FileExistsError("Do not overwrite raw runtime measurements")
    records=read_json(out/"fold_records.json")
    old_root=ROOT/config["historical_active_dir"]
    old_config=read_json(old_root/"resolved_config.json")
    old_records=read_json(old_root/"fold_records.json")
    old_manifest=read_json(old_root/"manifest.json")
    for name,digest in old_manifest["code_sha256"].items():
        assert sha256_file(name)==digest,f"Historical controller changed: {name}"
    torch.set_num_threads(config["benchmark"]["threads"])
    torch.set_num_interop_threads(1)
    meta=dict(created_utc=utc_now(),status="running",script_sha256=sha256_file(__file__),
        reused_benchmark_sha256=sha256_file(ROOT/"tools/benchmark_active_gain.py"),benchmark=config["benchmark"],
        timing_is_end_to_end=False,input_sha256={},original_manifest_sha256=sha256_file(out/"manifest.json"))
    write_json(out/"runtime_benchmark_manifest.json",meta)
    results,refresh_checks=[],[]
    with threadpool_limits(limits=config["benchmark"]["threads"]):
        for event in config["regions"]:
            data=load_event(ROOT,config,event)
            runtime=FrozenRuntime(ROOT,data,event,config)
            meta["input_sha256"].update({str(p.resolve()):sha256_file(p) for p in runtime.input_paths})
            candidates=[r for r in records if r["event"]==event and r["status"]=="ok"
                and r["method"] in config["benchmark_methods"] and r["budget"] in config["benchmark_budgets"]
                and (r["seed"] in config["benchmark_seeds"] or r["method"]=="full")]
            for record in candidates:
                result=benchmark_trial(data,runtime,record,config)
                result["controller_timing_source"]="current one-shot construction"
                results.append(result)
                write_json(destination,results)
                print(f"[{event} fold={record['fold']}] real one-shot {record['method']} {record['budget']:.0%}",flush=True)
            prior=[r for r in old_records if r["event"]==event and r["fold"] in config["fold_ids"]
                and r["method"]=="decision_shared_spatial" and r["budget"] in config["refresh_iterative_budgets"]
                and r["seed"] in config["benchmark_seeds"]]
            for old in prior:
                folder=out/"runtime_controller_refresh"/event/f"fold_{old['fold']}"/f"b{round(old['budget']*100):03d}"
                fresh=refresh_iterative_trial(data,old["fold"],folder,old_config,old["method"],old["budget"],old["seed"])
                original=Path(old["output_path"]).parent
                for filename,keys in (("output.npz",["final","gains","called"]),("observed_training.npz",["positions","observed_gain"])):
                    with np.load(folder/filename) as a,np.load(original/filename) as b:
                        for key in keys:
                            np.testing.assert_array_equal(a[key],b[key])
                fresh.update(event=event,method="iterative_reference")
                result=benchmark_trial(data,runtime,fresh,config)
                result["controller_timing_source"]="current unchanged iterative controller rerun; exact historical identity verified"
                results.append(result)
                refresh_checks.append(dict(event=event,fold=old["fold"],budget=old["budget"],seed=old["seed"],
                    historical_output_sha256=old["output_sha256"],current_output_sha256=fresh["output_sha256"],
                    exact_queries_targets_forecasts_calls_and_outputs=True))
                write_json(destination,results)
                write_json(out/"controller_refresh_verification.json",refresh_checks)
                print(f"[{event} fold={old['fold']}] unchanged iterative {old['budget']:.0%} remeasured",flush=True)
    for name,digest in {**manifest["input_sha256"],**meta["input_sha256"]}.items():
        assert sha256_file(name)==digest,f"Frozen source changed: {name}"
    meta.update(status="verified",checked_conditions=len(results),unchanged_iterative_refreshes=len(refresh_checks),
        selected_only_real_execution_verified=True,cache_activation_counts_verified=True,source_hashes_unchanged=True)
    write_json(out/"runtime_benchmark_manifest.json",meta)
    lifecycle(out,config,results)
    from audit_active_gain_summary import audit
    write_json(out/"summary_verification.json",audit(out))
    print(f"One-shot runtime and lifecycle verified: {out}",flush=True)


if __name__=="__main__":
    main()
