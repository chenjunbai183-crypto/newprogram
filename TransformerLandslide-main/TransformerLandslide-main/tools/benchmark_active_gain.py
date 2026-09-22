"""Replay frozen query schedules through the REAL expert and benchmark deployment.

All query schedules/routers are frozen first. Model loading and audit I/O are
excluded. Every repetition uses a fresh group cache; profiling keeps that cache
across acquisition rounds within a repetition, exactly as the cost contract.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.cross_event import write_json,utc_now
from src.dataset_bundle import sha256_file
from src.harm_data import load_event,read_json,equal
from src.harm_runtime import FrozenRuntime
from src.parameter_gain import mean_gain_plan


def benchmark_trial(data,runtime,record,config):
    folder=Path(record["output_path"]).parent
    tr,te,_=data.splits[record["fold"]]
    with np.load(folder/"output.npz") as saved:
        called,forecast,final=saved["called"],saved["gains"],saved["final"]
    with np.load(folder/"observed_training.npz") as saved:
        queried=saved["positions"]
    # Schedule files are read outside the timed expert operations.
    batches=[]
    for item in record["rounds"]:
        with np.load(folder/item["query_path"]) as saved:
            batches.append(saved["selected_positions"])
    model=joblib.load(folder/"gain_mean.joblib")
    with np.load(data.expert_folder/"spatial_evaluation_predictions.npz") as source:
        expected=source["probabilities"].copy()
    repetitions=[]
    for iteration in range(-config["benchmark"]["warmup"],config["benchmark"]["repeats"]):
        profile_executor=runtime.fresh_executor()
        profile_ms=0.
        for rows in batches:
            start=time.perf_counter()
            actual=profile_executor(rows)
            profile_ms+=(time.perf_counter()-start)*1000
            np.testing.assert_allclose(actual,expected[rows],atol=config["execution_atol"],rtol=config["execution_rtol"])
        equal(np.sort(np.asarray(profile_executor.predicted_rows)),queried,"live profiling queries")
        assert len(profile_executor.encoded_groups)==len(np.unique(data.batch.shared_group_ids[queried]))
        assert len(profile_executor.encoded_groups)==len(set(profile_executor.encoded_groups))
        # Includes real inverse/student/features, with the historical export
        # reused after its fresh recomputation is checked for baseline fidelity.
        common=runtime.common(te,True,True)
        start=time.perf_counter()
        gain,plan=mean_gain_plan(model,data.batch.features[te],data.batch.shared_group_ids[te],
                                 data.profile,config["minimum_brier_gain"])
        route_ms=(time.perf_counter()-start)*1000
        equal(gain,forecast,"live mean forecast")
        equal(plan.rows,np.flatnonzero(called),"live deployment plan")
        deployment_executor=runtime.fresh_executor()
        start=time.perf_counter()
        live=deployment_executor(te[called]) if called.any() else np.empty(0)
        expert_ms=(time.perf_counter()-start)*1000 if called.any() else 0.
        np.testing.assert_allclose(live,final[called],atol=config["execution_atol"],rtol=config["execution_rtol"])
        equal(np.asarray(deployment_executor.predicted_rows,dtype=int),te[called],"live deployment rows")
        common_ms=sum(common[k] for k in ("common_inverse_ms","student_head_ms","pre_feature_ms"))
        repetitions.append(dict(iteration=iteration,warmup=iteration<0,
            expert_profile_ms=profile_ms,profile_encoding_ms=profile_executor.encoding_ms,
            profile_row_ms=profile_executor.row_ms,profile_rows=len(queried),
            profile_groups=len(profile_executor.encoded_groups),profile_rounds=len(batches),
            build_common_input_ms=common_ms,common_inverse_ms=common["common_inverse_ms"],
            student_head_ms=common["student_head_ms"],cheap_features_ms=common["pre_feature_ms"],
            mean_router_ms=route_ms,deployment_expert_ms=expert_ms,
            deployment_encoding_ms=deployment_executor.encoding_ms,
            deployment_rows=int(called.sum()),deployment_groups=len(deployment_executor.encoded_groups),
            deployment_components_ms=common_ms+route_ms+expert_ms))
    result={key:record[key] for key in ("event","fold","method","budget","seed","profile_cost_ms",
        "acquisition_ms","final_router_fit_ms","deployment_expert_proxy_ms","queried_n","deployment_calls")}
    for key in ("expert_profile_ms","build_common_input_ms","common_inverse_ms","student_head_ms",
                 "cheap_features_ms","mean_router_ms","deployment_expert_ms","deployment_components_ms"):
        result[key]=float(np.median([r[key] for r in repetitions if not r["warmup"]]))
    result["build_components_ms"]=sum(result[k] for k in ("build_common_input_ms","expert_profile_ms",
                                                            "acquisition_ms","final_router_fit_ms"))
    result["source_output_sha256"]=record["output_sha256"]
    result["repetitions"]=repetitions
    return result


def lifecycle(out,config,records):
    rows=[]
    for event,method,budget in sorted(set((r["event"],r["method"],r["budget"]) for r in records)):
        parts=[r for r in records if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        keys=("profile_cost_ms","expert_profile_ms","acquisition_ms","final_router_fit_ms",
              "build_common_input_ms","build_components_ms","mean_router_ms","deployment_expert_ms",
              "deployment_components_ms")
        row=dict(event=event,method=method,budget=budget,seed=parts[0]["seed"],n_folds=len(parts),
                 **{k:sum(r[k] for r in parts) for k in keys})
        for count in config["lifetime_deployments"]:
            row[f"total_M{count}_ms"]=row["build_components_ms"]+count*row["deployment_components_ms"]
        rows.append(row)
    for row in rows:
        full=next(r for r in rows if r["event"]==row["event"] and r["method"]=="full")
        row["build_ratio_to_full"]=row["build_components_ms"]/full["build_components_ms"]
        row["deployment_ratio_to_full"]=row["deployment_components_ms"]/full["deployment_components_ms"]
        for count in config["lifetime_deployments"]:
            row[f"total_M{count}_ratio_to_full"]=row[f"total_M{count}_ms"]/full[f"total_M{count}_ms"]
        delta_build=row["build_components_ms"]-full["build_components_ms"]
        deploy_saving=full["deployment_components_ms"]-row["deployment_components_ms"]
        row["break_even_M_if_deployment_faster"]=max(0.,delta_build/deploy_saving) if deploy_saving>0 else None
    write_json(out/"lifecycle.json",rows)
    from summarize_active_gain import csv_file,LABELS
    csv_file(out/"lifecycle.csv",rows)
    text=["# 主动收益获取的实测组件与生命周期成本","",
        "先冻结全部查询、模型和输出，再按保存名单真实运行冻结专家。固定种子42（完整监督为420），全部4折；每条件1次预热＋3次独立冷缓存测量。每折取中位数，再求和。未按评价质量挑选要计时的预算。", "",
        "profiling在单次轨迹的各轮间共享编码缓存；不同方法、预算、折、重复及部署阶段重新冷启动。真实检查调用行和编码组。这里是冻结产物上的组件基准，不是新地图的端到端墙钟。权重/文件加载、审计落盘和校验不计时。", "",
        "构建=公共廉价输入准备＋专家profiling＋主动控制器＋最终森林训练。主动控制器和森林训练取原构建串行测量；其余组件在本次基准重测。公共输入准备使用同样的整张无标签开发地图，与原路由上下文一致，按每个独立构建计一次。学生/专家既有训练成本和既有硬件标定属于各方法共享的沉没成本，未计入。", "",
        "每行是整套四折评价的四次独立构建与四个部署批次合计，不是单个最终模型的训练耗时。M表示整套同样部署工作量重复M次，各次冷启动；不据此声称不同地图可直接泛化。", "",
        "|事件|方法|预算|profiling代理ms|profiling实测ms|主动控制器ms|森林训练ms|公共准备ms|构建合计ms|部署合计ms|","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"|{r['event']}|{LABELS[r['method']]}|{r['budget']:.0%}|{r['profile_cost_ms']:.1f}|{r['expert_profile_ms']:.1f}|{r['acquisition_ms']:.1f}|{r['final_router_fit_ms']:.1f}|{r['build_common_input_ms']:.1f}|{r['build_components_ms']:.1f}|{r['deployment_components_ms']:.1f}|")
    text += ["", "|事件|方法|预算|M=1总ms|M=5总ms|M=10总ms|M=50总ms|M=100总ms|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"|{r['event']}|{LABELS[r['method']]}|{r['budget']:.0%}|"+"|".join(f"{r[f'total_M{m}_ms']:.1f}" for m in config["lifetime_deployments"])+"|")
    text += ["", "全套3个种子的质量应以实验报告为准；此处计时只覆盖预先指定的一个种子，不能把其波动当成3种子的平均加速。部分预算调用很少时，质量也可能下降，不能仅凭总时间宣称成功。", ""]
    (out/"生命周期成本.md").write_text("\n".join(text),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    out=Path(args.output).resolve()
    config=read_json(out/"resolved_config.json")
    manifest=read_json(out/"manifest.json")
    if manifest["status"]!="verified":
        raise ValueError("Freeze and independently verify all acquisition outputs first")
    destination=out/"runtime_benchmark.json"
    if destination.exists():
        raise FileExistsError("Do not overwrite benchmark observations")
    records=read_json(out/"fold_records.json")
    torch.set_num_threads(config["benchmark"]["threads"])
    torch.set_num_interop_threads(1)
    results=[]
    metadata=dict(created_utc=utc_now(),script_sha256=sha256_file(__file__),
        benchmark=config["benchmark"],seeds=config["benchmark_seeds"],timing_is_end_to_end=False,
        status="running",original_manifest_sha256=sha256_file(out/"manifest.json"))
    write_json(out/"runtime_benchmark_manifest.json",metadata)
    with threadpool_limits(limits=config["benchmark"]["threads"]):
        for event in config["regions"]:
            data=load_event(ROOT,config,event)
            runtime=FrozenRuntime(ROOT,data,event,config)
            candidates=[r for r in records if r["event"]==event and r["status"]=="ok"
                and r["method"] in config["benchmark_methods"] and r["budget"] in config["benchmark_budgets"]
                and (r["seed"] in config["benchmark_seeds"] or r["method"]=="full")]
            for record in candidates:
                results.append(benchmark_trial(data,runtime,record,config))
                write_json(destination,results)
                print(f"[{event} fold={record['fold']}] live profiling/deployment {record['method']} {record['budget']:.0%}",flush=True)
    for name,digest in manifest["input_sha256"].items():
        assert sha256_file(name)==digest,f"Changed frozen source: {name}"
    metadata.update(status="verified",checked_conditions=len(results),selected_only_real_execution_verified=True,
        cache_activation_counts_verified=True,source_hashes_unchanged=True)
    write_json(out/"runtime_benchmark_manifest.json",metadata)
    lifecycle(out,config,results)
    print(f"Runtime benchmark complete: {destination}",flush=True)


if __name__=="__main__":
    main()
