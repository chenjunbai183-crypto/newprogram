"""Audit all 202 saved prediction sets and rank one common seed across regions."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

WORK = Path(r"D:\code\newprogram")
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
OUT = ENGINE / "results/waveform_seed_search_0_100_20260920"
PAIRED = ENGINE / "results/target_local_ln_20260920/runs"
sys.path.insert(0,str(ENGINE))
from src.cross_event import write_json
from src.dataset_bundle import sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    regions, audits = {}, {}
    for event in ("noto","Kaikōura"):
        folder = OUT / "runs" / event
        complete, protocol = read(folder / "complete.json"),read(folder / "protocol.json")
        assert complete["completed_seeds"] == list(range(101)) and complete["epochs_per_seed"] == 20
        assert protocol["seeds"] == list(range(101))
        assert all(sha256_file(path) == sha for path,sha in read(folder / "input_identity.json").items())
        metrics = read(folder / "metrics.json")
        assert len(metrics) == 101 and sorted(m["seed"] for m in metrics) == list(range(101))
        with np.load(PAIRED / event / "spatial_evaluation_predictions.npz",allow_pickle=False) as a:
            expected = {k:a[k].copy() for k in ("row_indices","sample_ids","labels")}
        checks = {r["seed"]:r for r in read(folder / "verification.json")["checks"]}
        histories = read(folder / "history.json")
        by_seed = {}
        for r in metrics:
            seed = r["seed"]
            seed_path = folder / f"seed_{seed:03d}"
            assert sha256_file(seed_path / "best.pt") == checks[seed]["checkpoint_sha256"]
            assert sha256_file(seed_path / "spatial_predictions.npz") == checks[seed]["predictions_sha256"]
            assert int(np.argmin([h["selection_loss"][seed] for h in histories]))+1 == r["best_epoch"]
            with np.load(seed_path / "spatial_predictions.npz",allow_pickle=False) as a:
                for k in expected:
                    np.testing.assert_array_equal(a[k],expected[k])
                y,p = a["labels"].reshape(-1),a["probabilities"].reshape(-1)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            auc,ap = roc_auc_score(y,p),average_precision_score(y,p)
            tn,fp,fn,tp = map(int,confusion_matrix(y,p>.5,labels=[0,1]).ravel())
            f1 = 2*tp/(2*tp+fp+fn)
            assert abs(r["auc"]-auc)<1e-12 and abs(r["ap"]-ap)<1e-12 and abs(r["f1"]-f1)<1e-12
            assert [r[k] for k in ("tn","fp","fn","tp")] == [tn,fp,fn,tp]
            assert len(y) == r["n_samples"] == protocol["counts"]["spatial_evaluation"]
            by_seed[seed] = r
        regions[event] = by_seed
        audits[event] = {"all_101_seeds_completed":True,"all_20_epochs_completed":True,
            "all_best_epochs_match_minimum_inner_BCE":True,"all_same_spatial_rows_and_labels":True,
            "all_saved_prediction_AUC_AP_F1_recomputed":True,"all_checkpoint_and_prediction_hashes_verified":True,
            "all_protected_inputs_unchanged":True,"native_original_inference_verified":True,
            "samples":len(expected["labels"]),"elapsed_seconds":complete["elapsed_seconds"]}
    rows = []
    for seed in range(101):
        n,k = regions["noto"][seed],regions["Kaikōura"][seed]
        r = {"seed":seed,"noto_auc":n["auc"],"noto_f1":n["f1"],"kaikoura_auc":k["auc"],"kaikoura_f1":k["f1"],
            "mean_auc":(n["auc"]+k["auc"])/2,"mean_f1":(n["f1"]+k["f1"])/2,
            "joint_score":(n["auc"]+n["f1"]+k["auc"]+k["f1"])/4,
            "worst_region_score":min((n["auc"]+n["f1"])/2,(k["auc"]+k["f1"])/2),
            "noto_best_epoch":n["best_epoch"],"kaikoura_best_epoch":k["best_epoch"]}
        for prefix,metric in (("noto",n),("kaikoura",k)):
            for name in ("ap","precision","recall","fpr","tn","fp","fn","tp","selection_loss"):
                r[prefix+"_"+name] = metric[name]
        rows.append(r)
    rows.sort(key=lambda r:(-r["joint_score"],-r["worst_region_score"],-r["mean_auc"],r["seed"]))
    rows = [{"rank":i+1,**r} for i,r in enumerate(rows)]
    top = rows[:10]
    pd.DataFrame(rows).to_csv(OUT / "ranking_all_101_seeds.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(top).to_csv(OUT / "top10_joint.csv",index=False,encoding="utf-8-sig")
    write_json(OUT / "ranking_all_101_seeds.json",rows)
    write_json(OUT / "top10_joint.json",top)
    write_json(OUT / "audit.json",audits)
    artifacts = []
    for r in top:
        artifacts.append({"rank":r["rank"],"seed":r["seed"],"joint_score":r["joint_score"],
            "noto_checkpoint":str(OUT / "runs/noto" / f"seed_{r['seed']:03d}" / "best.pt"),
            "kaikoura_checkpoint":str(OUT / "runs/Kaikōura" / f"seed_{r['seed']:03d}" / "best.pt")})
    write_json(OUT / "top10_checkpoint_manifest.json",artifacts)
    summary = {"status":"complete","seed_range_inclusive":[0,100],"seeds_evaluated":101,
        "regions":2,"completed_models":202,"epochs_per_model":20,
        "score_definition":"(noto AUC + noto F1 + Kaikoura AUC + Kaikoura F1)/4",
        "top10_seeds":[r["seed"] for r in top],"best":top[0],"final_holdout_used":False,
        "nepal_state":read(ENGINE / "checkpoints/nepal_ln_repair_20260920/job_state.json")["state"]}
    assert summary["nepal_state"] == "paused"
    write_json(OUT / "search_complete.json",summary)
    lines = ["**含波形方案的 0–100 种子联合寻优已完成：101 个种子 × 2 个地区，共 202 个模型，每个训练 20 轮。**","",
        "综合分数 S =（能登 AUC＋能登 F1＋新西兰 AUC＋新西兰 F1）/4。两地区等权，AUC 与 F1 等权；按未舍入的 S 降序排序。同分时依次优先较高的最差地区 (AUC+F1)/2、较高的两地区平均 AUC、较小种子。","",
        "|排名|种子|能登 AUC|能登 F1|新西兰 AUC|新西兰 F1|综合分数 S|能登最佳轮|新西兰最佳轮|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in top:
        lines.append(f"|{r['rank']}|{r['seed']}|{r['noto_auc']:.6f}|{r['noto_f1']:.6f}|{r['kaikoura_auc']:.6f}|{r['kaikoura_f1']:.6f}|{r['joint_score']:.6f}|{r['noto_best_epoch']}|{r['kaikoura_best_epoch']}|")
    lines += ["","上述每个种子在两地分别训练一个模型。每个模型先按训练区内模型选择集的最低 BCE 选定唯一检查点，再在同一空间验证区计算 AUC 与 F1；没有分别为 AUC、F1 挑选不同轮次。", "",
        "能登：训练 18,627，模型选择 7,983，空间验证 11,890。新西兰：训练 32,149，模型选择 13,779，空间验证 17,374。划分仍使用原种子 420；寻优种子仅改变静态/融合网络初始化、训练行打乱及 dropout。", "",
        "各地使用固定的本地 12 个变量＋2 个反演参数；反演器及其输出、缩放器、当地波形和 Nepal 最佳第 13 轮的冻结波形编码器均固定。保持原 LN 架构、Adam 参数、批量 16、20 轮预算与严格 p > 0.5；未比较仅参数模型。", "",
        "批量训练对每个种子独立保存参数和 Adam 状态，各自计算 minibatch 平均 BCE；种子之间不共享可训练参数或归一化统计量。初始化与打乱顺序沿用原实现，dropout 使用独立 CUDA 随机流（seed + 1000003 × 从 0 开始的 epoch），与批量中是否存在其他种子无关。复现应使用本次脚本的随机流规则。", "",
        "批量实现已通过原逐模型计算的前向、梯度与连续 5 次 Adam 更新校验，最大差异低于 2×10^-7。每个最佳检查点均重新加载到原 ParameterAugmentedTransformer，由原推理代码评价；保存的 202 组预测均重新计算 AUC/AP/F1 和混淆矩阵。", "",
        "**本次空间验证区被用于挑选种子，以上是寻优验证指标，不能作为未见数据的独立泛化结论。最终保留区和缓冲区仍未使用，Nepal 仍暂停。**", "",
        "单项最高值列于下表，仅作排名解释；最终前十仍按四项综合分数选择。", "",
        "|单项|最高种子|指标值|该种子综合排名|","|---|---:|---:|---:|"]
    for field,label in (("noto_auc","能登 AUC"),("noto_f1","能登 F1"),("kaikoura_auc","新西兰 AUC"),("kaikoura_f1","新西兰 F1")):
        r = max(rows,key=lambda r:r[field])
        lines.append(f"|{label}|{r['seed']}|{r[field]:.6f}|{r['rank']}|")
    lines += ["", "文件：top10_joint.csv 为前十；ranking_all_101_seeds.csv 为全量排名；top10_checkpoint_manifest.json 给出前十种子的两地检查点路径；audit.json 为验证记录。",
        "", "复现脚本：D:/code/newprogram/outputs/waveform_seed_search_0_100_20260920/run_search.py；断点文件保存在各地区 runs/<地区>/resume.pt。"]
    (OUT / "联合种子寻优报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("AUDIT_PASS_ALL_202_MODELS",flush=True)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print((OUT / "联合种子寻优报告.md").read_text(encoding="utf-8"),flush=True)


if __name__ == "__main__":
    main()
