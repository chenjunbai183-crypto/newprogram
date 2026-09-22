"""One-shot quality, coverage cost and historical controller comparisons."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.cross_event import write_json
from src.harm_evaluation import quality
from summarize_active_gain import read,csv_file,fmt

LABELS={"random":"One-shot random","spatial_random":"One-shot spatial random",
    "representation_only":"Representation only","state_spatial":"State + spatial",
    "no_shared_optimization":"No group optimization","representative_shared":"Representative + shared cost",
    "full":"Full profiling","iterative_reference":"Iterative active (previous)","old_random":"Random (previous)"}
COLORS={"random":"#7b8997","spatial_random":"#2398ac","representation_only":"#a579ba",
    "state_spatial":"#c49737","no_shared_optimization":"#719343","representative_shared":"#be3a43",
    "iterative_reference":"#714e9b","old_random":"#526d85"}


def summarize(out):
    out=Path(out)
    config=read(out/"resolved_config.json")
    records=read(out/"fold_records.json")
    pooled,endpoints=[],[]
    sum_keys=("profile_cost_ms","full_profile_cost_ms","acquisition_ms","ensemble_fit_ms",
        "ensemble_prediction_ms","decision_planning_ms","acquisition_selection_ms","final_router_fit_ms",
        "deployment_expert_proxy_ms","deployment_calls","queried_n","train_n","activated_groups",
        "query_rounds","build_proxy_plus_measured_controller_ms")
    for event in config["regions"]:
        ys,ss,es=[],[],[]
        for fold in config["fold_ids"]:
            with np.load(out/event/f"fold_{fold}"/"offline_evaluation.npz") as ref:
                ys.append(ref["labels"])
                es.append(ref["expert"])
            with np.load(out/event/f"fold_{fold}"/"full/b100/s420/output.npz") as ref:
                ss.append(ref["student"])
        y,s,e=np.concatenate(ys),np.concatenate(ss),np.concatenate(es)
        for name,p in (("student",s),("full_expert",e)):
            endpoints.append(dict(event=event,method=name,n=len(y),**quality(y,p)))
        keys=sorted(set((r["method"],r["budget"],r["seed"]) for r in records if r["event"]==event))
        for method,budget,seed in keys:
            parts=sorted([r for r in records if (r["event"],r["method"],r["budget"],r["seed"])==(event,method,budget,seed)],key=lambda r:r["fold"])
            probs=[]
            for part in parts:
                with np.load(part["output_path"]) as saved:
                    probs.append(saved["final"])
            row=dict(event=event,method=method,budget=budget,seed=seed,n=len(y),
                status="ok" if all(r["status"]=="ok" for r in parts) else "infeasible_first_group_activation",
                **quality(y,np.concatenate(probs)),**{k:sum(r[k] for r in parts) for k in sum_keys})
            row["actual_profile_fraction"]=row["profile_cost_ms"]/row["full_profile_cost_ms"]
            row["queried_fraction"]=row["queried_n"]/row["train_n"]
            row["call_rate"]=row["deployment_calls"]/len(y)
            pooled.append(row)
        full=next(r for r in pooled if r["event"]==event and r["method"]=="full")
        student=next(r for r in endpoints if r["event"]==event and r["method"]=="student")
        for row in (r for r in pooled if r["event"]==event):
            for metric in ("brier","auc"):
                sign=-1 if metric=="brier" else 1
                denom=sign*(full[metric]-student[metric])
                row[metric+"_retention"]=(sign*(row[metric]-student[metric])/denom if denom>1e-12 and row["status"]=="ok" else None)
                row[metric+"_delta_full"]=row[metric]-full[metric]
    stat_keys=("auc","ap","brier","f1","binary_accuracy","precision","recall","fpr","balanced_accuracy",
        "brier_retention","auc_retention","actual_profile_fraction","queried_fraction","call_rate","profile_cost_ms",
        "acquisition_ms","final_router_fit_ms","deployment_expert_proxy_ms","build_proxy_plus_measured_controller_ms",
        "brier_delta_full","auc_delta_full")
    stats=[]
    for event,method,budget in sorted(set((r["event"],r["method"],r["budget"]) for r in pooled)):
        parts=[r for r in pooled if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        row=dict(event=event,method=method,budget=budget,n_seeds=len(parts),status=parts[0]["status"])
        for key in stat_keys:
            values=[r[key] for r in parts if r[key] is not None]
            row[key+"_mean"]=float(np.mean(values)) if values else None
            row[key+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else (0. if values else None)
        stats.append(row)
    write_json(out/"pooled_by_seed.json",pooled)
    write_json(out/"summary.json",stats)
    write_json(out/"endpoints.json",endpoints)
    csv_file(out/"pooled_by_seed.csv",pooled)
    csv_file(out/"summary.csv",stats)
    historical=[]
    if config["fold_ids"]==[0,1,2,3]:
        original=read(ROOT/config["historical_active_dir"]/"summary.json")
        for row in original:
            if row["method"] in ("decision_shared_spatial","random"):
                copied=dict(row)
                copied["method"]="iterative_reference" if row["method"]=="decision_shared_spatial" else "old_random"
                historical.append(copied)
        for event in config["regions"]:
            a=next(r for r in stats if r["event"]==event and r["method"]=="full")
            b=next(r for r in original if r["event"]==event and r["method"]=="full")
            for key in ("auc_mean","brier_mean","ap_mean","f1_mean"):
                np.testing.assert_allclose(a[key],b[key],atol=1e-12,rtol=1e-12)
    write_json(out/"historical_comparison.json",historical)
    plot(out,config,stats,historical)
    report(out,config,stats,historical,endpoints)


def plot(out,config,stats,historical):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    series=["random","spatial_random","representative_shared"]+["iterative_reference","old_random"]*bool(historical)
    for filename,methods,columns in (("quality_vs_profiling_cost",series,["auc","brier","brier_retention"]),
        ("coverage_ablations",["representative_shared","representation_only","state_spatial","no_shared_optimization"],["auc","brier"]),
        ("controller_cost",series,["acquisition_ms"])):
        fig,axes=plt.subplots(len(config["regions"]),len(columns),figsize=(5*len(columns),7.8),squeeze=False)
        for idx,event in enumerate(config["regions"]):
            full=next(r for r in stats if r["event"]==event and r["method"]=="full")
            for col,metric in enumerate(columns):
                ax=axes[idx,col]
                for method in methods:
                    rows=sorted([r for r in [*stats,*historical] if r["event"]==event and r["method"]==method and r["status"]=="ok"],key=lambda r:r["budget"])
                    x=[r["actual_profile_fraction_mean"]*100 for r in rows]
                    y=[r[metric+"_mean"] for r in rows]
                    sd=[r[metric+"_sd"] for r in rows]
                    ax.errorbar(x,y,yerr=sd,color=COLORS[method],marker="o",ms=3.5,capsize=2,
                        linestyle="--" if method in ("iterative_reference","old_random") else "-",
                        lw=2 if method=="representative_shared" else 1.2,label=LABELS[method])
                if metric=="acquisition_ms":
                    ax.set_yscale("log")
                    ylabel="Controller time (ms, log scale)"
                else:
                    ax.axhline(full[metric+"_mean"],color="#222222",ls="--",lw=1.2,label="Full profiling")
                    ax.scatter([100],[full[metric+"_mean"]],marker="*",s=80,color="#222222")
                    ylabel=metric.replace("_"," ").upper() if metric=="auc" else metric.replace("_"," ").title()
                ax.set(xlim=(10,103 if metric!="acquisition_ms" else 65),xlabel="Expert profiling cost / full cost (%)",
                    ylabel=ylabel,title=f"{event} — {metric.replace('_',' ')}")
                ax.grid(alpha=.18)
        entries={}
        for ax in axes.flat:
            handles,labels=ax.get_legend_handles_labels()
            entries.update(zip(labels,handles))
        fig.legend(list(entries.values()),list(entries),loc="lower center",ncol=2 if len(columns)==1 else 3,frameon=False,bbox_to_anchor=(.5,.005),fontsize=8 if len(columns)==1 else 9)
        fig.suptitle("One-shot representative gain profiling\nFixed mean router; query-seed mean ± sample SD",fontsize=13,y=.985)
        fig.subplots_adjust(left=.17 if len(columns)==1 else .065,right=.98,bottom=.20,top=.86,wspace=.3,hspace=.45)
        fig.savefig(out/f"{filename}.png",dpi=300)
        fig.savefig(out/f"{filename}.svg")
        plt.close(fig)


def report(out,config,stats,historical,endpoints):
    text=["# 一次性共享成本代表性收益获取实验", "",
        "仅构建期的查询集合变化；学生、专家、25维部署特征、64棵收益森林规格和原均值规划器冻结。选样没有gain warm start，没有bootstrap，没有未查询专家答案。每个可行轨迹只提交一次完整查询名单。", "",
        f"模式={config['mode']}，事件={config['regions']}，外层折={config['fold_ids']}，查询种子={config['seeds']}。每个种子拼接各折输出后计算指标，再给种子间均值±样本SD(ddof=1)；不是折间SD或置信区间。", "",
        "原10 km完整空间块、1 km缓冲和最终保留区边界保持不变。此前这些开发区已用于多轮探索，因此结果不构成全新独立验证。5%/10%预算低于首次组激活费，不可行；预算指共享费用比例，不是查询点数比例。", "",
        "## 主方法预算曲线", "", "|事件|预算|实际成本比例|查询点比例|AUC|Brier|F1|Brier改善保留率|控制器ms|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in (r for r in stats if r["method"] in ("representative_shared","full")):
        if r["status"]!="ok":
            text.append(f"|{r['event']}|{r['budget']:.0%}|0%|0%|不可行|不可行|不可行|NA|NA|")
        else:
            text.append(f"|{r['event']}|{r['budget']:.0%}|{r['actual_profile_fraction_mean']:.2%}|{r['queried_fraction_mean']:.2%}|{fmt(r,'auc',6)}|{fmt(r,'brier',6)}|{fmt(r,'f1',6)}|{fmt(r,'brier_retention',4)}|{fmt(r,'acquisition_ms',2)}|")
    text += ["", "Brier保留率=(Brier学生−Brier当前)/(Brier学生−Brier完整路由)，不截断，也不替代原始指标。100%是公共完整监督参照，只拟合一次，不虚构3次独立重复。", "",
        "## 全部新对照和消融", "", "|事件|预算|方法|AUC|AP|Brier|F1|调用率|控制器ms|", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted((r for r in stats if r["status"]=="ok"),key=lambda r:(r["event"],r["budget"],r["method"])):
        text.append(f"|{r['event']}|{r['budget']:.0%}|{LABELS[r['method']]}|{fmt(r,'auc',6)}|{fmt(r,'ap',6)}|{fmt(r,'brier',6)}|{fmt(r,'f1',6)}|{r['call_rate_mean']:.2%}|{fmt(r,'acquisition_ms',2)}|")
    if historical:
        text += ["", "## 30%/40%与上一轮的直接比较", "",
            "相同学生/专家/外层划分/费用。旧Random有128行共享Q0，新Random没有warm start；协议差异明确保留。旧控制器ms来自上一轮串行测量；若执行实时基准，其中30%/40%迭代策略会按原代码重新执行并逐点核验，另报本轮计时。", "",
            "|事件|预算|方法|AUC|Brier|Brier改善保留率|控制器ms|", "|---|---:|---|---:|---:|---:|---:|"]
        rows=[r for r in [*stats,*historical] if r["budget"] in (.3,.4) and r["method"] in ("representative_shared","random","spatial_random","iterative_reference","old_random")]
        for r in sorted(rows,key=lambda r:(r["event"],r["budget"],r["method"])):
            text.append(f"|{r['event']}|{r['budget']:.0%}|{LABELS[r['method']]}|{fmt(r,'auc',6)}|{fmt(r,'brier',6)}|{fmt(r,'brier_retention',4)}|{fmt(r,'acquisition_ms',2)}|")
    text += ["", "## 成本与解释边界", "",
        "控制器计时包括稳健缩放、投影/分层、排序和组组合枚举，没有免费预计算复用；不含审计落盘。所有成本表为四折独立构建/部署的合计工作量。专家profiling代理、选择器实测和最终森林训练分项在summary.csv；真实专家执行、部署组件及M=1/5/10/50/100生命周期另见生命周期成本.md。", "",
        "离散覆盖单元是固定近似；它不是连续k-center或完整facility-location目标。一次选样并不保证每个预算都恢复完整收益，也不保证覆盖分数越高，AUC/Brier就越好。外层成绩不反向选择投影维数、覆盖指数或预算。", "",
        "完整逐点查询/预测、森林、选择日志和来源哈希保留在事件/折目录。verification.json核验一次查询、费用、空间隔离、覆盖目标、真实gain、森林重载及原均值规划器。", ""]
    (out/"实验报告.md").write_text("\n".join(text),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    summarize(parser.parse_args().output)
