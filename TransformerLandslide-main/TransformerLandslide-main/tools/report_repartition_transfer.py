"""Descriptive split-aware aggregation of all frozen new-partition results."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.cross_event import write_json,write_csv,utc_now
from src.dataset_bundle import sha256_file
from setup_repartition_transfer import OUT,SEEDS,EVENTS,read
from repartition_final_gain import archive,quality,unchanged

OLD=ROOT/"results/final_holdout_gain_20260921/run01"
NAMES=dict(student="静态学生",full_expert="全量专家",full="100% 均值路由",
    representative_shared="One-shot",random="Random",spatial_random="Spatial Random",
    representation_only="仅表示覆盖",state_spatial="状态＋空间覆盖",no_shared_optimization="不优化共享成本")
EVENT_NAMES={"noto":"能登","Kaikōura":"凯库拉"}
PRIMARY=[("student",0.),("full_expert",1.),("full",1.),("representative_shared",.3),("representative_shared",.4),
         ("random",.3),("random",.4),("spatial_random",.3),("spatial_random",.4)]
KEYS=("auc","brier","f1","ap","call_rate","actual_profile_fraction","queried_n",
      "brier_improvement_retained","auc_improvement_retained")


def fmt(value,sd=None,digits=4,percent=False):
    if value is None or not np.isfinite(value):return "不适用"
    scale=100 if percent else 1
    text=f"{value*scale:.{digits}f}"
    if sd is not None and np.isfinite(sd):text+=f" ± {sd*scale:.{digits}f}"
    return text+("%" if percent else "")


def table(columns,rows):
    return ["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)]+["| "+" | ".join(map(str,row))+" |" for row in rows]


def dump(name,rows):
    write_json(OUT/(name+".json"),rows)
    write_csv(OUT/(name+".csv"),rows)


def prediction(folder,event,method,budget,seed):
    cheap=archive(folder/event/"final_cheap_inputs.npz")
    if method=="student":return cheap["row_indices"],cheap["student"]
    if method=="full_expert":return cheap["row_indices"],archive(folder/event/"full_expert_output.npz")["probabilities"]
    records=read(folder/"prepared_trials.json")
    r=next(r for r in records if (r["event"],r["method"],r["budget"],r["seed"])==(event,method,budget,seed))
    output=archive(Path(r["path"])/"output.npz")
    return output["row_indices"],output["final"]


def main():
    assert read(OUT/"evaluation_receipt.json")["status"]=="complete"
    lock=read(OUT/"protocol_lock.json")
    unchanged(lock["protected_sha256"])
    unchanged(read(OUT/"evaluation_implementation_lock.json")["implementation_sha256"])
    freeze=read(OUT/"all_splits_prediction_freeze.json")
    all_rows,within=[],[]
    for seed in SEEDS:
        folder=OUT/f"split_{seed}/final"
        assert sha256_file(folder/"prediction_freeze.json")==freeze["split_prediction_sha256"][str(seed)]
        assert read(folder/"metric_verification.json")["status"]=="verified"
        unchanged(read(folder/"prediction_freeze.json")["files_sha256"])
        all_rows.extend(dict(r,split_seed=seed) for r in read(folder/"metrics_by_seed.json"))
        within.extend(dict(r,split_seed=seed) for r in read(folder/"summary.json"))
    dump("all_metrics_by_split_query",all_rows)
    dump("within_split_summary",within)
    aggregated=[]
    for event,method,budget in dict.fromkeys((r["event"],r["method"],r["budget"]) for r in within):
        part=[r for r in within if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        assert len(part)==3 and {r["split_seed"] for r in part}==set(SEEDS)
        row=dict(event=event,method=method,budget=budget,n_spatial_splits=3,
            query_seeds_per_split=part[0]["n_seeds"],sd_ddof=1,weighting="equal split weights after within-split query averaging",
            all_query_trajectories_feasible=all(r["complete"] for r in part),
            valid_brier_retention_splits=sum(r["brier_improvement_retained_mean"] is not None for r in part))
        for key in KEYS:
            vals=[r[key+"_mean"] for r in part]
            okay=all(v is not None and np.isfinite(v) for v in vals)
            row[key+"_mean"]=float(np.mean(vals)) if okay else None
            row[key+"_split_sd"]=float(np.std(vals,ddof=1)) if okay else None
            qs=[r.get(key+"_sd") for r in part]
            row[key+"_query_sd_mean"]=float(np.mean(qs)) if all(v is not None for v in qs) else None
        for metric in ("auc","brier","f1"):
            differences=[]
            for r in part:
                student=next(s for s in within if s["event"]==event and s["split_seed"]==r["split_seed"] and s["method"]=="student")
                differences.append(r[metric+"_mean"]-student[metric+"_mean"])
            row[metric+"_minus_student_mean"]=float(np.mean(differences))
            row[metric+"_minus_student_split_sd"]=float(np.std(differences,ddof=1))
        aggregated.append(row)
    dump("across_split_summary",aggregated)

    old=read(OLD/"summary.json")
    internal=pd.read_csv(ROOT/"results/full_transfer_oneshot_20260921/run01/quality_comparison.csv")
    oldnew=[]
    for event in EVENTS:
        for method,budget in PRIMARY[:5]:
            a=next(r for r in old if (r["event"],r["method"],r["budget"])==(event,method,budget))
            b=next(r for r in aggregated if (r["event"],r["method"],r["budget"])==(event,method,budget))
            previous=internal.loc[internal.event.eq(event)&internal.method.eq(method)&internal.budget.eq(budget)]
            assert len(previous)==1
            previous=previous.iloc[0]
            oldnew.append(dict(event=event,method=method,budget=budget,old_auc=a["auc_mean"],new_auc=b["auc_mean"],new_auc_split_sd=b["auc_split_sd"],
                previous_internal_auc=float(previous.current_auc),previous_internal_brier=float(previous.current_brier),
                old_brier=a["brier_mean"],new_brier=b["brier_mean"],new_brier_split_sd=b["brier_split_sd"],
                old_f1=a["f1_mean"],new_f1=b["f1_mean"],different_test_rows=True))
    dump("old_vs_new_protocol",oldnew)

    router_diagnostics=[]
    for seed in SEEDS:
        folder=OUT/f"split_{seed}/final"
        records=read(folder/"prepared_trials.json")
        for event in EVENTS:
            cheap=archive(folder/event/"final_cheap_inputs.npz")
            labels=archive(folder/event/"final_labels_for_scoring.npz")["labels"]
            expert=archive(folder/event/"full_expert_output.npz")["probabilities"]
            full=next(r for r in records if r["event"]==event and r["method"]=="full")
            model=joblib.load(Path(full["path"])/"gain_mean.joblib")
            predicted=model.predict(cheap["features"])
            called=archive(Path(full["path"])/"pre_call_plan.npz")["called"]
            target=archive(Path(full["path"])/"training_targets.npz")["observed_gain"]
            observed_final=(labels-cheap["student"])**2-(labels-expert)**2
            router_diagnostics.append(dict(event=event,split_seed=seed,
                gain_pool_observed_gain_mean=float(target.mean()),
                final_full_expert_gain_mean=float(observed_final.mean()),
                final_predicted_gain_mean=float(predicted.mean()),
                final_predicted_gain_max=float(predicted.max()),
                final_fraction_predicted_above_001=float((predicted>.01).mean()),
                full_call_rate=float(called.mean()),
                positive_threshold_rows_but_no_group_activation=bool((predicted>.01).any() and not called.any()),
                interpretation="Group surplus did not cover the shared cold setup cost" if (predicted>.01).any() and not called.any() else "Calls activated or no row exceeded threshold"))
    dump("full_router_diagnostics",router_diagnostics)

    common_results=[]
    plan=read(OUT/"analysis_plan.json")
    for item in plan["common_test_sets"]:
        event,seed=item["event"],item["split_seed"]
        current=OUT/f"split_{seed}/final"
        rows=np.load(OUT/f"split_{seed}/common_old_new_test_{event}.npy")
        assert len(rows)==item["rows"]
        label_arch=archive(current/event/"final_labels_for_scoring.npz")
        position={int(row):i for i,row in enumerate(label_arch["row_indices"])}
        y=label_arch["labels"][[position[int(row)] for row in rows]]
        old_lab=archive(OLD/event/"final_labels_for_scoring.npz")
        old_pos={int(row):i for i,row in enumerate(old_lab["row_indices"])}
        np.testing.assert_array_equal(y,old_lab["labels"][[old_pos[int(row)] for row in rows]])
        for method,budget in PRIMARY[:5]:
            seeds=(42,43,44) if method=="representative_shared" else (420,)
            stats={}
            for name,folder in (("old",OLD),("new",current)):
                values=[]
                for query_seed in seeds:
                    source_rows,p=prediction(folder,event,method,budget,query_seed)
                    lookup={int(row):i for i,row in enumerate(source_rows)}
                    values.append(quality(y,p[[lookup[int(row)] for row in rows]]))
                for metric in ("auc","brier","f1"):
                    stats[name+"_"+metric]=float(np.mean([r[metric] for r in values]))
            common_results.append(dict(event=event,split_seed=seed,method=method,budget=budget,
                n_common_rows=len(rows),n_common_blocks=item["n_blocks"],**stats))
    dump("common_test_comparison",common_results)

    cost_rows,life=[],[]
    for seed in SEEDS:
        folder=OUT/f"split_{seed}/final"
        deployments=read(folder/"deployment_benchmark.json")
        for b in read(folder/"build_benchmark.json"):
            d=next(r for r in deployments if all(r[k]==b[k] for k in ("event","method","budget","seed")))
            common=read(folder/b["event"]/"common_timing.json")["median"]
            bm=b["median"]
            cost_rows.append(dict(event=b["event"],split_seed=seed,method=b["method"],budget=b["budget"],query_seed=b["seed"],
                controller_s=bm["selection_ms"]/1000,expert_profile_s=bm["expert_profile_ms"]/1000,
                gain_fit_s=bm["fit_ms"]/1000,build_s=bm["build_ms"]/1000,
                deployment_s=(sum(common.values())+d["route_ms"]+d["expert_ms"])/1000))
    for row in cost_rows:
        full=next(r for r in cost_rows if r["event"]==row["event"] and r["split_seed"]==row["split_seed"] and r["method"]=="full")
        row["build_ratio_to_full"]=row["build_s"]/full["build_s"]
        for m in (1,5,10,50,100):
            total=row["build_s"]+m*row["deployment_s"]
            full_total=full["build_s"]+m*full["deployment_s"]
            life.append(dict(event=row["event"],split_seed=row["split_seed"],method=row["method"],budget=row["budget"],
                deployments=m,incremental_total_s=total,full_incremental_total_s=full_total,ratio=total/full_total,
                excludes_base_adaptation_and_gain_pool_cheap_feature_preparation=True))
    dump("runtime_by_split",cost_rows)
    dump("lifecycle_by_split",life)
    cost_summary=[]
    for event,method,budget in dict.fromkeys((r["event"],r["method"],r["budget"]) for r in cost_rows):
        same=[r for r in cost_rows if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        item=dict(event=event,method=method,budget=budget,n_splits=len(same),query_seed=420 if method=="full" else 42)
        for k in ("controller_s","expert_profile_s","gain_fit_s","build_s","deployment_s","build_ratio_to_full"):
            item[k+"_mean"]=float(np.mean([r[k] for r in same]));item[k+"_sd"]=float(np.std([r[k] for r in same],ddof=1))
        cost_summary.append(item)
    dump("runtime_summary",cost_summary)

    training=[dict(read(OUT/f"split_{seed}/base_retraining"/event/"receipt.json")) for seed in SEEDS for event in EVENTS]
    write_json(OUT/"base_training_times.json",training)
    find=lambda e,m,b:next(r for r in aggregated if (r["event"],r["method"],r["budget"])==(e,m,b))
    lines=["# 两目标地区重新分区与完整目标域重训", "",
        "本轮改变适配区、收益监督区和最终留出区的整块分配规则，保留模型结构、训练设置、25 维收益特征和原均值路由。三个划分种子全部纳入，不按测试成绩替换区块或选择种子。", "",
        "## 结果摘要", ""]
    conclusions=[]
    for event in EVENTS:
        winners=0;retained=0;valid=0;auc_winners=0
        for seed in SEEDS:
            subset=[r for r in within if r["event"]==event and r["split_seed"]==seed]
            s=next(r for r in subset if r["method"]=="student")
            f=next(r for r in subset if r["method"]=="full")
            a=next(r for r in subset if r["method"]=="representative_shared" and r["budget"]==.4)
            winners+=int(f["brier_mean"]<s["brier_mean"]);auc_winners+=int(f["auc_mean"]>s["auc_mean"])
            if a["brier_improvement_retained_mean"] is not None:
                valid+=1;retained+=int(a["brier_improvement_retained_mean"]>=.95)
        conclusions.append(dict(event=event,full_brier_better_than_student_splits=winners,
            full_auc_better_than_student_splits=auc_winners,valid_retention_splits=valid,
            oneshot_40_retention_at_least_95pct_splits=retained))
        lines += [f"- {EVENT_NAMES[event]}：Full Mean 在 {winners}/3 个划分的 Brier 优于学生，在 {auc_winners}/3 个划分的 AUC 优于学生。40% One-shot 在 {valid} 个保留率可定义的划分中，有 {retained} 个达到至少 95% 的平均 Brier 改善保留率。"]
    write_json(OUT/"conclusions.json",conclusions)
    lines += ["", "## 结论边界", "",
        "重新分区解决了能登最明显的训练覆盖缺口：最终区未知波形组比例由 93.49% 降到 0%–3.29%，全量专家在三个新最终区的 Brier 均优于学生。能登 Full Mean 在其中两个划分产生正收益；这两个划分上，40% One-shot 分别保留 103.87% 和 96.21% 的 Brier 改善。第三个划分的 Full Mean 因共享组启动成本没有调用专家，保留率不定义，但 30%/40% One-shot 仍优于学生。", "",
        "因此，能登支持“较少收益监督可以得到有用路由”，也部分支持 40% profiling 接近 Full；但不能写成三个划分都恢复完整路由收益。按三个划分等权平均，30% One-shot 的 AUC/Brier 为 0.7785/0.1994，优于 Full 的 0.7619/0.2068，但其平均专家调用率为 56.21%，高于 Full 的 23.30%，部署代价不同。", "",
        "凯库拉不支持原来的收益保留主张：三个 Full Mean 都没有调用专家，因而 Full 与学生完全相同。30%/40% One-shot 仅产生约 1.18%/1.13% 的平均调用率，Brier 相对学生平均改善约 0.00036/0.00035；这只能视为很小的探索性变化，不能称为保留了完整路由收益。", "",
        "代表性 one-shot 也没有稳定支配简单对照。能登 30% 时 Spatial Random 的平均 AUC/Brier 为 0.7833/0.1990，和 proposed 的 0.7785/0.1994 相当；40% 时各方法的 AUC、Brier 排序也不一致。因此，本轮最可靠的发现是区域划分与适配覆盖对结果有决定性影响，而不是当前 one-shot 选择规则已经稳定优于简单采样。", ""]
    lines += ["", "以下均值±标准差：先在每个空间划分内平均三个查询种子，再对三个划分的均值等权汇总，标准差 ddof=1。学生、专家和 Full 每个划分只有一套模型。划分相互重叠，这些标准差描述划分敏感性，不是三个独立事件的不确定度。", ""]
    for event in EVENTS:
        lines += [f"## {EVENT_NAMES[event]}：新划分主对照", ""]
        rows=[]
        for m,b in PRIMARY:
            r=find(event,m,b)
            rows.append([NAMES[m]+(f" {b:.0%}" if m not in ("student","full_expert","full") else ""),
                fmt(r["auc_mean"],r["auc_split_sd"]),fmt(r["brier_mean"],r["brier_split_sd"]),
                fmt(r["f1_mean"],r["f1_split_sd"]),fmt(r["call_rate_mean"],r["call_rate_split_sd"],2,True),
                fmt(r["brier_improvement_retained_mean"],r["brier_improvement_retained_split_sd"],2,True)])
        lines+=table(["方法/预算","AUC","Brier ↓","F1","专家调用率","Brier 改善保留率"],rows)+[""]
    lines += ["## 各划分展开", ""]
    rows=[]
    for seed in SEEDS:
        for event in EVENTS:
            part=[r for r in within if r["split_seed"]==seed and r["event"]==event]
            s=next(r for r in part if r["method"]=="student");f=next(r for r in part if r["method"]=="full")
            a=next(r for r in part if r["method"]=="representative_shared" and r["budget"]==.4)
            rows.append([EVENT_NAMES[event],seed,s["n_samples"],fmt(s["positives"]/s["n_samples"],digits=2,percent=True),fmt(s["auc_mean"]),fmt(f["auc_mean"]),fmt(a["auc_mean"],a["auc_sd"]),
                fmt(s["brier_mean"]),fmt(f["brier_mean"]),fmt(a["brier_mean"],a["brier_sd"]),fmt(a["brier_improvement_retained_mean"],a["brier_improvement_retained_sd"],2,True)])
    lines+=table(["地区","划分种子","测试数","测试正类比例","学生 AUC","Full AUC","40% AUC（查询均值±SD）","学生 Brier","Full Brier","40% Brier","40% 保留率"],rows)+[""]
    lines += ["## 旧协议与新协议（测试位置不同）", "", "此表展示协议变化后的总体表现，不单独作为模型因果改进证据。原北部连续留出属于更强的地域外推，新方案主要检验有代表性适配覆盖下的独立区块泛化。", ""]
    lines+=table(["地区","方法","旧最终区 AUC","新 AUC","旧最终区 Brier","新 Brier"],[
        [EVENT_NAMES[r["event"]],NAMES[r["method"]]+(f" {r['budget']:.0%}" if r["method"]=="representative_shared" else ""),
         fmt(r["old_auc"]),fmt(r["new_auc"],r["new_auc_split_sd"]),fmt(r["old_brier"]),fmt(r["new_brier"],r["new_brier_split_sd"])] for r in oldnew])+[""]
    lines += ["原内部验证参照如下。原路由数值来自内部空间折外预测，新数值来自每个新划分的最终区；它们可以用于观察量级，不能当作同一测试集上的配对改善。", ""]
    lines+=table(["地区","方法","原内部 AUC","新最终区 AUC","原内部 Brier","新最终区 Brier"],[
        [EVENT_NAMES[r["event"]],NAMES[r["method"]]+(f" {r['budget']:.0%}" if r["method"]=="representative_shared" else ""),
         fmt(r["previous_internal_auc"]),fmt(r["new_auc"],r["new_auc_split_sd"]),fmt(r["previous_internal_brier"]),fmt(r["new_brier"],r["new_brier_split_sd"])]
        for r in oldnew if r["method"] in ("full","representative_shared")])+[""]
    lines += ["## 新旧共同测试位置上的对照", "",
        "交集在计分前仅按几何划分确定，两套对应模型都没有把这些位置用于训练或检查点选择。两套系统均用其已冻结的整图预测取交集计分。能登交集只有 1–2 个区块，不能据此推断整个原北部测试区都已恢复。", ""]
    lines+=table(["地区","新划分种子","共同样本/区块","旧 Full AUC","新 Full AUC","旧 Full Brier","新 Full Brier"],[
        [EVENT_NAMES[r["event"]],r["split_seed"],f"{r['n_common_rows']}/{r['n_common_blocks']}",fmt(r["old_auc"]),fmt(r["new_auc"]),fmt(r["old_brier"]),fmt(r["new_brier"])]
        for r in common_results if r["method"]=="full"])+[""]
    lines += ["## 实际优化样本的覆盖与空间划分", "",
        "下表以实际 classifier_optimization 样本为参照，区别于只统计适配候选池。组覆盖表示至少存在同组优化样本，不代表该组监督数量充分，也不代表完整多变量分布一致。", ""]
    coverage=read(OUT/"optimization_coverage.json")
    lines+=table(["地区","划分","实际优化数","收益池数","最终区数","测试未知波形组比例","降雨超出优化范围","降雨 KS","缓冲剔除"],[
        [EVENT_NAMES[r["event"]],r["scheme"],r["optimization_rows"],r["gain_rows"],r["final_rows"],
         fmt(r["final_unseen_group_fraction"],digits=2,percent=True),fmt(r["final_precipitation_outside_fit_minmax"],digits=2,percent=True),
         fmt(r["precipitation_ks"],digits=3),fmt(r["buffered_out_fraction"],digits=2,percent=True)] for r in coverage])+["",
        "能登小组 6 只有 285 个样本和 2 个原始区块，仍不能满足三个角色的充分覆盖；凯库拉划分 44 的小组 4 实际优化样本仅 5 个。这些少量组没有因覆盖不足被删掉。", "",
        "![原划分与三个新划分](spatial_partitions.png)", ""]
    lines += ["## Full Mean 的零调用诊断", "",
        "路由先要求单点预测收益大于 0.01，再要求同一波形组的总预测盈余足以支付共享冷启动编码成本。因此，存在大于 0.01 的位置并不保证该组被激活。下表中的收益均以 Brier 减少为正。", ""]
    lines+=table(["地区","划分","收益池真实收益均值","最终区全量专家真实收益","最终预测收益均值","预测 >0.01","Full 调用率","诊断"],[
        [EVENT_NAMES[r["event"]],r["split_seed"],fmt(r["gain_pool_observed_gain_mean"],digits=5),
         fmt(r["final_full_expert_gain_mean"],digits=5),fmt(r["final_predicted_gain_mean"],digits=5),
         fmt(r["final_fraction_predicted_above_001"],digits=2,percent=True),fmt(r["full_call_rate"],digits=2,percent=True),
         "组收益不足以支付启动成本" if r["positive_threshold_rows_but_no_group_activation"] else "已激活调用"] for r in router_diagnostics])+["",
        "凯库拉三个划分分别仍有 6.89%、20.28%、11.41% 的位置预测收益超过 0.01，但没有任何波形组的总盈余通过共享固定成本约束。能登划分 44 同样如此。这是原均值规划器在新收益分布下的结果，未修改阈值或成本。", ""]
    lines += ["## 实际执行计时", "",
        "CPU 2 线程，每个划分用查询种子 42（Full 固定 420），预热 1 次、重复 3 次、冷波形缓存。下面先对重复取中位数，再对三个划分汇总。实际只执行被查询/调用的专家位置，并与冻结完整专家输出逐点核对。", ""]
    lines+=table(["地区","方法/预算","选择器 ms","专家 profiling s","森林拟合 s","路由构建 s","部署 s","构建/Full"],[
        [EVENT_NAMES[r["event"]],NAMES[r["method"]]+(f" {r['budget']:.0%}" if r["method"]!="full" else ""),
         fmt(1000*r["controller_s_mean"],1000*r["controller_s_sd"],2),fmt(r["expert_profile_s_mean"],r["expert_profile_s_sd"],3),
         fmt(r["gain_fit_s_mean"],r["gain_fit_s_sd"],3),fmt(r["build_s_mean"],r["build_s_sd"],3),
         fmt(r["deployment_s_mean"],r["deployment_s_sd"],3),fmt(r["build_ratio_to_full_mean"],r["build_ratio_to_full_sd"],3)]
        for r in cost_summary if r["method"] in ("full","representative_shared")])+["",
        "构建成本为选择器、实际专家 profiling 和最终森林拟合的增量成本，不包括所有方案共用的基模型训练、收益池廉价特征生成或模型加载。部署时间为组件中位数之和。预算分母为固定的共享组成本代理，不是样本数比例。", "",
        "基模型训练耗时单列于 base_training_times.json；本轮多个独立目标模型在 GPU 上并发训练，训练墙钟时间不能当作隔离性能基准。CPU profiling/部署计时在全部训练进程结束后进行。生命周期 M=1/5/10/50/100 的逐划分增量费用见 lifecycle_by_split.csv。", "",
        "## 评价合同与审计", "",
        "- 10 km 整块、1 km 缓冲；划分仅使用坐标、波形映射与 12 维静态特征，名义比例 60/20/20，缓冲后实际样本量分别报告。",
        "- 三个空间种子 42/43/44；基模型训练种子始终 420，反演/专家/学生为 100/20/20 epochs。检查点只按适配池内原有 30% 选择集的 BCE 选取；源 Nepal 编码器冻结。",
        "- 原 25 维廉价特征（包括 shared_group_fraction）、ExtraTrees 64 树、深度 6、叶节点至少 12 样本、收益阈值 0.01、分类阈值 p>0.5 均未改变。",
        "- 每个划分保留原六种 one-shot 对照和 5/10/20/30/40/60% 成本预算、三个查询种子，再加 Full。两地三个划分共 654 条路由轨迹，含学生/专家共 666 条计分记录。",
        "- 小预算若不足以支付任何波形组的启动成本，轨迹按原规则退回学生，不宣称已训练有效收益模型。逐轨迹 status、查询数和汇总可行性字段保留；曲线中的这类端点应按学生回退解释。",
        "- 每个模型只使用该划分合法的训练标签；重复划分之间允许角色轮换。所有六套模型及全部最终预测冻结后才开始本轮最终计分，没有根据最终成绩重选划分或调参。",
        "- 这是旧测试诊断后重新设计的探索性重复空间留出，不能称为从未查看过的确认性测试，也不是零样本目标域迁移。共享同一波形的区块可以跨角色；本实验没有评估完全未知台站/波形的泛化。",
        "- Full 对学生的 Brier 改善非正时，保留率不定义；任一划分不定义时，不给出跨全部三划分的保留率均值。各划分分母和原始指标保留。",
        "- 全量专家预测作为隐藏监督池；选样函数不读取收益真值。选样后仿真读取指定监督，并另行测量实际选中位置的冷缓存专家执行。",
        "- 原数据、原划分、原训练结果未覆盖。独立复核重建了选样、收益拟合、共享成本调用决策和评分。", "",
        "完整原始记录见 all_metrics_by_split_query.csv；同划分查询波动见 within_split_summary.csv；跨划分汇总见 across_split_summary.csv。", "",
        "![质量与 profiling 成本](quality_vs_cost.png)", ""]
    (OUT/"重新分区完整实验报告.md").write_text("\n".join(lines),encoding="utf-8")

    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    english=dict(representative_shared="One-shot shared",random="Random",spatial_random="Spatial random",representation_only="Representation",state_spatial="State + spatial",no_shared_optimization="No shared optimization")
    for ax,event in zip(axes,EVENTS):
        for m,label in english.items():
            rows=sorted([r for r in aggregated if r["event"]==event and r["method"]==m],key=lambda r:r["budget"])
            xx=np.array([100*r["actual_profile_fraction_mean"] for r in rows]);yy=np.array([r["brier_mean"] for r in rows]);sd=np.array([r["brier_split_sd"] for r in rows])
            line=ax.plot(xx,yy,"o-",label=label,linewidth=2 if m=="representative_shared" else 1,markersize=3)[0]
            if m=="representative_shared":ax.fill_between(xx,yy-sd,yy+sd,color=line.get_color(),alpha=.12)
        ax.axhline(find(event,"full",1.)["brier_mean"],color="black",ls="--",label="Full mean")
        ax.axhline(find(event,"student",0.)["brier_mean"],color="grey",ls=":",label="Student")
        ax.set(title=event,xlabel="Profiling cost (% of full)",ylabel="Final Brier (lower is better)")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8,loc="best")
    fig.suptitle("New spatial partitions: equal split means; shading = split SD (n=3)",fontsize=11)
    fig.tight_layout();fig.savefig(OUT/"quality_vs_cost.png",dpi=220);fig.savefig(OUT/"quality_vs_cost.svg");plt.close(fig)
    write_json(OUT/"report_receipt.json",dict(created_utc=utc_now(),raw_records=len(all_rows),split_summary_records=len(within),
        aggregated_records=len(aggregated),nested_query_split_aggregation=True,common_test_rows_frozen_pre_score=True,
        prediction_hashes_verified=True,all_original_inputs_unchanged=True,report_script_sha256=sha256_file(__file__)))
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="delivery_manifest.json"]
    write_json(OUT/"delivery_manifest.json",{str(p.name):sha256_file(p) for p in files})
    print("Report ready:",OUT/"重新分区完整实验报告.md",flush=True)


if __name__=="__main__":main()
