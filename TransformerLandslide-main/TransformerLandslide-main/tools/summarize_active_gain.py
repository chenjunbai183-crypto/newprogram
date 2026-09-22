"""Pool outer predictions per query seed, then report seed SD and cost curves."""
import argparse
import csv
import json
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

LABELS={"random":"Random", "spatial_random":"Spatial random", "gain_uncertainty":"Gain uncertainty",
        "near_threshold":"Near threshold", "uncertainty_cost":"Uncertainty / cost",
        "decision_shared_spatial":"Decision + shared cost + spatial", "full":"Full profiling"}
COLORS={"random":"#87919e","spatial_random":"#4198b9","gain_uncertainty":"#d19a37",
        "near_threshold":"#9478b8","uncertainty_cost":"#58905a","decision_shared_spatial":"#c13f45"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_file(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,"w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    out=Path(out)
    config=read(out/"resolved_config.json")
    records=read(out/"fold_records.json")
    pooled, endpoints=[],[]
    sum_keys=("profile_cost_ms","full_profile_cost_ms","acquisition_ms","ensemble_fit_ms",
              "ensemble_prediction_ms","decision_planning_ms","acquisition_selection_ms",
              "final_router_fit_ms","deployment_expert_proxy_ms","deployment_calls","queried_n",
              "train_n","activated_groups","query_rounds","build_proxy_plus_measured_controller_ms")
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
            selected=sorted([r for r in records if (r["event"],r["method"],r["budget"],r["seed"])==(event,method,budget,seed)],key=lambda r:r["fold"])
            probs=[]
            for r in selected:
                with np.load(r["output_path"]) as saved:
                    probs.append(saved["final"])
            p=np.concatenate(probs)
            row=dict(event=event,method=method,budget=budget,seed=seed,n=len(y),
                status="ok" if all(r["status"]=="ok" for r in selected) else "infeasible_first_group_activation",
                **quality(y,p),**{k:sum(r[k] for r in selected) for k in sum_keys})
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
                row[metric+"_retention"]=(sign*(row[metric]-student[metric])/denom
                    if denom>1e-12 and row["status"]=="ok" else None)
                row[metric+"_delta_full"]=row[metric]-full[metric]
    stats=[]
    stat_keys=("auc","ap","brier","f1","binary_accuracy","precision","recall","fpr","balanced_accuracy",
        "brier_retention","auc_retention","actual_profile_fraction","queried_fraction","call_rate",
        "profile_cost_ms","acquisition_ms","final_router_fit_ms","deployment_expert_proxy_ms",
        "build_proxy_plus_measured_controller_ms","brier_delta_full","auc_delta_full")
    for event,method,budget in sorted(set((r["event"],r["method"],r["budget"]) for r in pooled)):
        rows=[r for r in pooled if (r["event"],r["method"],r["budget"])==(event,method,budget)]
        result=dict(event=event,method=method,budget=budget,n_seeds=len(rows),status=rows[0]["status"])
        for key in stat_keys:
            values=[r[key] for r in rows if r.get(key) is not None]
            result[key+"_mean"]=float(np.mean(values)) if values else None
            result[key+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else (0. if values else None)
        stats.append(result)
    write_json(out/"pooled_by_seed.json",pooled)
    write_json(out/"summary.json",stats)
    write_json(out/"endpoints.json",endpoints)
    csv_file(out/"pooled_by_seed.csv",pooled)
    csv_file(out/"summary.csv",stats)
    plot(out,config,stats,endpoints)
    report(out,config,stats,endpoints)


def fmt(row,key,digits=4):
    mean,sd=row.get(key+"_mean"),row.get(key+"_sd")
    return "NA" if mean is None else f"{mean:.{digits}f}±{sd:.{digits}f}"


def plot(out,config,stats,endpoints):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(len(config["regions"]),3,figsize=(15,8),squeeze=False)
    for idx,event in enumerate(config["regions"]):
        full=next(r for r in stats if r["event"]==event and r["method"]=="full")
        student=next(r for r in endpoints if r["event"]==event and r["method"]=="student")
        for col,key in enumerate(("auc","brier","brier_retention")):
            ax=axes[idx,col]
            for method in config["methods"]:
                rows=sorted([r for r in stats if r["event"]==event and r["method"]==method and r["status"]=="ok"],key=lambda r:r["budget"])
                xs=np.array([r["actual_profile_fraction_mean"]*100 for r in rows])
                ys=np.array([r[key+"_mean"] for r in rows])
                ds=np.array([r[key+"_sd"] for r in rows])
                ax.errorbar(xs,ys,yerr=ds,marker="o",ms=4,capsize=2,color=COLORS[method],
                    lw=2.2 if method=="decision_shared_spatial" else 1.2,label=LABELS[method])
            ax.axhline(full[key+"_mean"],color="#222222",ls="--",lw=1.2,label="Full profiling")
            ax.scatter([100],[full[key+"_mean"]],marker="*",s=90,color="#222222",zorder=6)
            if key != "brier_retention":
                ax.axhline(student[key],color="#9a9a9a",ls=":",label="Student")
            else:
                ax.axhline(.95,color="#777777",ls="-.",label="95% retention")
            ax.axvspan(0,10,color="#dddddd",alpha=.4)
            ax.set(xlim=(0,103),xlabel="Expert profiling cost / full cost (%)",ylabel=key.replace("_"," ").title(),title=f"{event} — {key.replace('_',' ')}")
            ax.grid(alpha=.18)
    entries={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels()
        entries.update(zip(labels,handles))
    fig.legend(list(entries.values()),list(entries),loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle("Fixed mean router: hidden-pool expert profiling\nMean ± sample SD across query seeds; identical buffered spatial folds",fontsize=14,y=.99)
    fig.subplots_adjust(left=.065,right=.985,bottom=.20,top=.85,wspace=.28,hspace=.43)
    fig.savefig(out/"quality_vs_profiling_cost.png",dpi=300)
    fig.savefig(out/"quality_vs_profiling_cost.svg")
    plt.close(fig)


def report(out,config,stats,endpoints):
    text=["# 主动收益获取：隐藏式 profiling 实验", "",
        "冻结学生、专家、25维特征、收益监督定义及原均值规划器。全量监督重拟合逐点复现历史森林预测和调用名单。损害约束、结构化策略和调用后仲裁均不参与本轮。", "",
        f"运行模式：{config['mode']}；事件：{', '.join(config['regions'])}；外层折：{config['fold_ids']}；查询种子：{config['seeds']}。", "",
        "每个种子先拼接完整外层预测，再算指标；表内±为查询种子间样本标准差(ddof=1)，不是折间标准差或置信区间。分类阈值为p>0.5。最终保留区未使用。", "",
        "预算按独立训练池中所有可用组的冷启动成本归一化。5%和10%低于首次激活成本，标为不可行，不作为训练成功的路由。各预算独立启动；相同种子/预算的六方法共用初始Q0。", "",
        "## 冻结端点", "", "|事件|方法|AUC|AP|Brier|F1|", "|---|---|---:|---:|---:|---:|"]
    for r in endpoints:
        text.append(f"|{r['event']}|{r['method']}|{r['auc']:.6f}|{r['ap']:.6f}|{r['brier']:.6f}|{r['f1']:.6f}|")
    for r in (r for r in stats if r['method']=='full'):
        text.append(f"|{r['event']}|完整均值路由|{r['auc_mean']:.6f}|{r['ap_mean']:.6f}|{r['brier_mean']:.6f}|{r['f1_mean']:.6f}|")
    text += ["", "## 主动方案的预算曲线", "", "|事件|预算上限|实际成本比例|AUC|Brier|Brier收益保留率|AUC增益保留率|", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in (r for r in stats if r['method']=='decision_shared_spatial'):
        if r['status']!='ok':
            text.append(f"|{r['event']}|{r['budget']:.0%}|0%|不可行|不可行|NA|NA|")
        else:
            text.append(f"|{r['event']}|{r['budget']:.0%}|{r['actual_profile_fraction_mean']:.2%}|{fmt(r,'auc',6)}|{fmt(r,'brier',6)}|{fmt(r,'brier_retention',4)}|{fmt(r,'auc_retention',4)}|")
    text += ["", "保留率不截断：Brier=(Brier学生−Brier方法)/(Brier学生−Brier完整均值路由)，AUC类似；仅在完整路由较学生改善时定义。大于1不是计算错误。它们不能替代原始指标。", "",
        "## 全部固定对照", "", "|事件|预算|方法|AUC|AP|Brier|F1|实际成本比例|调用率|", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted((r for r in stats if r['status']=='ok'),key=lambda r:(r['event'],r['budget'],r['method'])):
        text.append(f"|{r['event']}|{r['budget']:.0%}|{LABELS[r['method']]}|{fmt(r,'auc',6)}|{fmt(r,'ap',6)}|{fmt(r,'brier',6)}|{fmt(r,'f1',6)}|{r['actual_profile_fraction_mean']:.2%}|{r['call_rate_mean']:.2%}|")
    text += ["", "## 成本分项", "", "下面为一个种子下整套外层评价工作量：各折独立构建、独立冷启动，再求和。不能解释为一个最终模型的一次训练。专家费用是原CPU标定线性代理，主动控制器和森林训练为本机串行实测；不把它们混称为全程实测时间。", "",
        "|事件|预算|方法|专家profiling代理ms|主动选择ms|最终森林训练ms|部署专家代理ms|", "|---|---:|---|---:|---:|---:|---:|"]
    for r in (r for r in stats if r['status']=='ok' and r['method'] in ('full','random','spatial_random','decision_shared_spatial')):
        text.append(f"|{r['event']}|{r['budget']:.0%}|{LABELS[r['method']]}|{fmt(r,'profile_cost_ms',1)}|{fmt(r,'acquisition_ms',1)}|{fmt(r,'final_router_fit_ms',1)}|{fmt(r,'deployment_expert_proxy_ms',1)}|")
    text += ["", "主动选择成本包括bootstrap森林训练、池内预测、原均值规划器重复调用及选样。原始缓存专家预测早已生成，因此本轮只模拟可避免的专家计算，并未实际撤销历史成本。部署结构不增加模型，但查询集改变会改变专家调用量，所以部署总耗时不保证相同。", "",
        "曲线：quality_vs_profiling_cost.png；完整指标和种子结果：summary.csv、pooled_by_seed.csv；逐点计划、查询日志、模型、完整核验记录保存在各事件/折目录。实时组件与生命周期计时若执行，另见lifecycle报告。", ""]
    (out/"实验报告.md").write_text("\n".join(text),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    summarize(parser.parse_args().output)
