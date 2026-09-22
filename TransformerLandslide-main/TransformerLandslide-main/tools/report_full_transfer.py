"""Deliver before/after tables for the fully retrained transfer replication."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.cross_event import write_json
from src.dataset_bundle import sha256_file
from src.harm_data import read_json
from summarize_active_gain import csv_file

EVENTS=("noto","Kaikōura")
NAMES={"noto":"能登","Kaikōura":"凯库拉"}
METHODS={"student":"静态学生（12+2）","full_expert":"全量波形专家","full":"完整监督均值路由",
         "representative_shared":"一次性完整覆盖","representation_only":"仅表示覆盖",
         "state_spatial":"仅状态/空间覆盖","random":"一次性随机","spatial_random":"一次性空间随机",
         "no_shared_optimization":"去掉组组合优化"}


def find(rows,event,method,budget=None):
    hits=[r for r in rows if r["event"]==event and r["method"]==method and (budget is None or r["budget"]==budget)]
    assert len(hits)==1,(event,method,budget)
    return hits[0]


def stat(row,key,digits=6,percent=False):
    scale=100 if percent else 1
    if key+"_mean" not in row:
        return f"{row[key]*scale:.{digits}f}"+("%" if percent else "")
    m,s=row[key+"_mean"]*scale,row[key+"_sd"]*scale
    return (f"{m:.{digits}f}" if row["method"]=="full" else f"{m:.{digits}f} ± {s:.{digits}f}")+("%" if percent else "")


def report(root):
    out=root/"one_shot"
    oldroot=ROOT/"results/one_shot_gain_20260921/full_run01"
    base=read_json(root/"base_retraining_verification.json")
    assert base["passed"] and read_json(out/"verification.json")["passed"]
    assert read_json(root/"mean_router/independent_verification.json")["status"]=="passed"
    assert read_json(out/"summary_verification.json")["passed"]
    stats,oldstats=read_json(out/"summary.json"),read_json(oldroot/"summary.json")
    endpoints,oldpoints=read_json(out/"endpoints.json"),read_json(oldroot/"endpoints.json")
    life,oldlife=read_json(out/"lifecycle.json"),read_json(oldroot/"lifecycle.json")
    records,oldrecords=read_json(out/"fold_records.json"),read_json(oldroot/"fold_records.json")
    old_index={(r["event"],r["fold"],r["method"],r["budget"],r["seed"]):r for r in oldrecords}
    exact_queries=exact_outputs=0
    max_prediction_difference=0.
    for r in records:
        old=old_index[(r["event"],r["fold"],r["method"],r["budget"],r["seed"])]
        with np.load(r["output_path"]) as a,np.load(old["output_path"]) as b:
            np.testing.assert_array_equal(a["sample_ids"],b["sample_ids"])
            same=all(np.array_equal(a[k],b[k],equal_nan=True) for k in ("final","gains","called","student","expert"))
            exact_outputs+=int(same)
            max_prediction_difference=max(max_prediction_difference,float(np.max(np.abs(a["final"]-b["final"]))))
        with np.load(Path(r["output_path"]).parent/"observed_training.npz") as a,np.load(Path(old["output_path"]).parent/"observed_training.npz") as b:
            exact_queries+=int(np.array_equal(a["positions"],b["positions"]))
    replication=dict(checked_trials=len(records),exact_query_sets=exact_queries,
                     exact_saved_forecasts_calls_and_outputs=exact_outputs,
                     maximum_probability_difference=max_prediction_difference,
                     same_base_seed=420,query_seeds=[42,43,44],same_locked_cost_policy=True,
                     base_models_retrained=True,not_new_holdout=True)
    write_json(root/"before_after_verification.json",replication)
    lines=["# 两目标地区完整重新训练与泛化迁移对比", "",
           "本轮从头重训两地的参数反演、专家目标域适配部分与12+2静态学生，再重建完整监督收益森林和一次性收益获取模型。Nepal源波形编码器仍冻结。损害路由、结构化路由及迭代主动控制器均未执行。", "",
           "评估使用原空间划分：能登11,890点、凯库拉17,374点；基础模型训练/选优与这些评价点隔离，路由在评价区进一步做4折10 km整块交叉拟合和1 km缓冲。基础训练种子420；查询种子42/43/44。一次性方法先合并4折再给查询种子均值±样本标准差(ddof=1)，分类采用严格p>0.5。", "",
           "这是同数据、同划分、同训练种子的全流程重复性实验，不是新训练种子稳健性检验，也不是最终保留区上的独立泛化验证。最终保留区未访问。", "",
           "## 基模型与完整监督均值路由", "",
           "|地区|方法|上轮AUC|重跑AUC|上轮Brier|重跑Brier|上轮F1|重跑F1|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    comparison=[]
    for event in EVENTS:
        for method in ("student","full_expert","full"):
            a=find(endpoints if method!="full" else stats,event,method)
            b=find(oldpoints if method!="full" else oldstats,event,method)
            lines.append(f"|{NAMES[event]}|{METHODS[method]}|{stat(b,'auc')}|{stat(a,'auc')}|{stat(b,'brier')}|{stat(a,'brier')}|{stat(b,'f1')}|{stat(a,'f1')}|")
            row=dict(event=event,method=method,budget=1. if method!="student" else 0.)
            for metric in ("auc","ap","brier","f1","binary_accuracy","precision","recall","fpr","balanced_accuracy"):
                av,bv=a.get(metric+"_mean",a.get(metric)),b.get(metric+"_mean",b.get(metric))
                row.update({"previous_"+metric:bv,"current_"+metric:av,"delta_"+metric:av-bv})
            comparison.append(row)
    lines += ["", "## 一次性收益获取主方法：30%与40%", "",
              "成本比例包含共享波形首次编码费，沿用上轮已标定费用进行受控质量对比；机器即时计时没有反向改变查询或部署策略。新硬件标定结果另外保存在mean_router/<地区>/fresh_cost_calibration.json，真实profiling/部署单独重测。", "",
              "|地区|预算|上轮AUC|重跑AUC|上轮Brier|重跑Brier|上轮Brier改善保留率|重跑保留率|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.3,.4):
            a,b=find(stats,event,"representative_shared",budget),find(oldstats,event,"representative_shared",budget)
            lines.append(f"|{NAMES[event]}|{budget:.0%}|{stat(b,'auc')}|{stat(a,'auc')}|{stat(b,'brier')}|{stat(a,'brier')}|{stat(b,'brier_retention',2,True)}|{stat(a,'brier_retention',2,True)}|")
    comparison += [r for r in read_json(out/"before_after.json") if r["method"]!="full"]
    write_json(root/"quality_comparison.json",comparison)
    csv_file(root/"quality_comparison.csv",comparison)
    lines += ["", "保留率=(Brier学生−Brier当前)/(Brier学生−Brier完整路由)，使用同一轮学生/Full作为分母；大于100%不表示额外的统计显著性或必然泛化增益。", "",
              "## 本轮全部主要对照与消融", "",
              "|地区|预算|方法|AUC|Brier|F1|专家调用率|Brier改善保留率|",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.3,.4):
            for method in ("representative_shared","representation_only","state_spatial","no_shared_optimization","random","spatial_random"):
                r=find(stats,event,method,budget)
                lines.append(f"|{NAMES[event]}|{budget:.0%}|{METHODS[method]}|{stat(r,'auc')}|{stat(r,'brier')}|{stat(r,'f1')}|{stat(r,'call_rate',2,True)}|{stat(r,'brier_retention',2,True)}|")
    lines += ["", "5%/10%低于首次共享组激活费用，明确记为不可行；20%/60%及全部分类指标保留在one_shot/实验报告.md和summary.csv。不根据这些外层成绩修改选样分层或模型超参数。", "",
              "## 真实时间与全流程成本口径", "",
              "基模型使用GPU，按每地区本次实际训练进程计时。两地区并发执行，下面每地区耗时不能相加当作任务墙钟；它包括该进程的训练、检查及保存。反演+专家和静态学生阶段串行。", "",
              "|地区|反演轮数|专家适配轮数|学生轮数|反演+专家秒|学生秒|该地区基模型流程秒|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        r=base["events"][event]["fresh_training_receipt"]
        lines.append(f"|{NAMES[event]}|100|20|20|{r['expert_and_inverse_wall_seconds']:.2f}|{r['student_wall_seconds']:.2f}|{r['elapsed_seconds']:.2f}|")
    lines += ["", "路由组件基准使用CPU双线程、batch256；真实专家/公共输入/部署为1次预热+3次独立冷缓存重复，各折取中位数后合计。查询种子42，Full为420。选择器和最终森林训练来自本轮串行构建。排除权重/文件加载及审计I/O；该表不是完整GPU训练+CPU部署的端到端墙钟。", "",
              "|地区|方法|预算|上轮构建s|本轮构建s|本轮相对Full减少|本轮选择器ms|本轮部署s|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for method,budget in (("full",1.),("representative_shared",.3),("representative_shared",.4)):
            a,b=find(life,event,method,budget),find(oldlife,event,method,budget)
            lines.append(f"|{NAMES[event]}|{METHODS[method]}|{budget:.0%}|{b['build_components_ms']/1000:.3f}|{a['build_components_ms']/1000:.3f}|{1-a['build_ratio_to_full']:.2%}|{a['acquisition_ms']:.2f}|{a['deployment_components_ms']/1000:.3f}|")
    lines += ["", "基模型训练为所有路由方案共同承担，不能将本表的路由构建减少比例宣称为完整训练流程减少比例。若仅将已测基模型流程时间作为共同项相加，可得到以下粗略账面估计（训练计时含I/O、路由组件不含I/O，口径差异保留）：", "",
              "|地区|预算|基模型共同时间+Full路由构建s|基模型共同时间+当前路由构建s|账面减少|",
              "|---|---:|---:|---:|---:|"]
    for event in EVENTS:
        common=base["events"][event]["fresh_training_receipt"]["elapsed_seconds"]
        full=common+find(life,event,"full",1.)["build_components_ms"]/1000
        for budget in (.3,.4):
            total=common+find(life,event,"representative_shared",budget)["build_components_ms"]/1000
            lines.append(f"|{NAMES[event]}|{budget:.0%}|{full:.3f}|{total:.3f}|{1-total/full:.3%}|")
    lines += ["", "生命周期仍分别报告：下表是路由构建+M次同工作量部署相对Full的比例，未加入共同的基模型训练时间。", "",
              "|地区|预算|M=1|M=5|M=10|M=50|M=100|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for event in EVENTS:
        for budget in (.3,.4):
            r=find(life,event,"representative_shared",budget)
            lines.append(f"|{NAMES[event]}|{budget:.0%}|"+"|".join(f"{r[f'total_M{m}_ratio_to_full']:.4f}" for m in (1,5,10,50,100))+"|")
    lines += ["", "## 重复性核验", "",
              f"已对{len(records)}条同事件/折/方法/预算/种子的记录逐项比较；查询集完全相同{exact_queries}条，收益预测/调用名单/最终概率等输出完全相同{exact_outputs}条，最终概率最大绝对差{max_prediction_difference:.12g}。", "",
              "|地区|反演权重与上轮逐值相同|专家权重与上轮逐值相同|学生权重与上轮逐值相同|学生/专家概率最大差|",
              "|---|---|---|---|---:|"]
    for event in EVENTS:
        r=base["events"][event]
        lines.append(f"|{NAMES[event]}|{r['inverse_state']['states_exactly_equal']}|{r['expert_state']['states_exactly_equal']}|{r['student_state']['states_exactly_equal']}|{max(r['predictions'][v]['maximum_probability_difference'] for v in ('student','expert')):.12g}|")
    if exact_outputs==len(records):
        lines += ["", "本轮在固定训练种子和原空间划分下维持了上述预测结果，且是经过100/20/20轮重新训练后得到。预测完全复现说明流程可重复；不会增加独立训练种子数，亦不会消除先前开发区被反复使用、完整覆盖未稳定优于消融/随机，以及部署调用率可能提高等限制。"]
    else:
        lines += ["", "本轮存在逐点差异，应以上述原始指标和保留率判断是否维持，不能仅凭训练设置相同宣称完全复现。"]
    lines += ["", "基础权重/划分/选优核验见base_retraining_verification.json；完整监督森林独立重训核验见mean_router/independent_verification.json；一次性查询/费用/空间隔离核验见one_shot/verification.json；逐点指标与时间算术核验见one_shot/summary_verification.json。原实验输出和已暂停的Nepal训练状态未修改。", ""]
    destination=root/"完整重跑对比报告.md"
    destination.write_text("\n".join(lines),encoding="utf-8")
    sources=[root/"protocol_lock.json",root/"base_retraining_verification.json",root/"before_after_verification.json",
             root/"quality_comparison.json",root/"quality_comparison.csv",destination,
             root/"mean_router/independent_verification.json",out/"verification.json",out/"summary_verification.json",
             out/"manifest.json",out/"summary.json",out/"lifecycle.json",out/"runtime_benchmark_manifest.json"]
    sources += [ROOT/"tools"/f for f in ("retrain_transfer_base.py","run_retrained_gain_pipeline.py",
                "summarize_retrained_gain.py","verify_retrained_transfer.py","report_full_transfer.py")]
    write_json(root/"delivery_manifest.json",dict(status="complete",created_from_verified_outputs=True,
               final_holdout_access=False,excluded_routers=["harm","structured","iterative"],
               sha256={str(p.resolve()):sha256_file(p) for p in sources}))
    print(destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    report(Path(parser.parse_args().output).resolve())
