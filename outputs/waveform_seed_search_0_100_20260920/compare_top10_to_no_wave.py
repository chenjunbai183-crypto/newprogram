"""Aggregate actual selected-seed metrics and compare to stored no-wave results."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

WORK = Path(r"D:\code\newprogram")
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
SEARCH = ENGINE / "results/waveform_seed_search_0_100_20260920"
NO_WAVE = ENGINE / "results/target_parameter_only_ln_20260920"
OUT = SEARCH / "top10_vs_no_wave"
sys.path.insert(0,str(ENGINE))
from src.dataset_bundle import sha256_file
from src.cross_event import write_json

FIELDS = ["auc","ap","f1","precision","recall","fpr"]
LABELS = ["AUC↑","AP↑","F1↑","Precision↑","Recall↑","FPR↓"]
NAMES = {"noto":"能登","Kaikōura":"新西兰"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calculate(archive):
    y,p = archive["labels"].reshape(-1),archive["probabilities"].reshape(-1)
    tn,fp,fn,tp = map(int,confusion_matrix(y,p>.5,labels=[0,1]).ravel())
    return {"auc":float(roc_auc_score(y,p)),"ap":float(average_precision_score(y,p)),
        "f1":2*tp/(2*tp+fp+fn),"precision":tp/(tp+fp) if tp+fp else 0.,
        "recall":tp/(tp+fn),"fpr":fp/(fp+tn),
        "accuracy":(tp+tn)/len(y),"balanced_accuracy":(tp/(tp+fn)+tn/(tn+fp))/2,
        "iou":tp/(tp+fp+fn),"tn":tn,"fp":fp,"fn":fn,"tp":tp,"n_samples":len(y)}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ranked = read(SEARCH / "top10_joint.json")
    seeds = [r["seed"] for r in ranked]
    assert len(seeds) == len(set(seeds)) == 10
    records,summary,delta,hashes = [],[],[],{}
    tables,changes = [],[]
    for event,name in NAMES.items():
        baseline_path = NO_WAVE / "runs" / event / "spatial_evaluation_predictions.npz"
        with np.load(baseline_path,allow_pickle=False) as a:
            expected = {k:a[k].copy() for k in ("sample_ids","row_indices","labels")}
            baseline = calculate(a)
        stored = next(r for r in read(NO_WAVE / "runs" / event / "metrics.json")
                      if r["model"] == "parameters_only_12_plus_2" and r["partition"] == "spatial_evaluation")
        for key in FIELDS:
            assert abs(baseline[key]-stored[key])<1e-12
        hashes[str(baseline_path)] = sha256_file(baseline_path)
        wave = []
        for seed in seeds:
            folder = SEARCH / "runs" / event / f"seed_{seed:03d}"
            path = folder / "spatial_predictions.npz"
            with np.load(path,allow_pickle=False) as a:
                for k in expected:
                    np.testing.assert_array_equal(a[k],expected[k])
                scores = calculate(a)
            stored = read(folder / "metrics.json")
            for key in FIELDS:
                assert abs(scores[key]-stored[key])<1e-12
            prefix = "noto" if event == "noto" else "kaikoura"
            ranked_row = next(r for r in ranked if r["seed"] == seed)
            for key in FIELDS:
                assert abs(scores[key]-ranked_row[prefix+"_"+key])<1e-12
            hashes[str(path)] = sha256_file(path)
            wave.append(scores)
            records.append({"event":event,"seed":seed,**scores})
        cols = FIELDS+["accuracy","balanced_accuracy","iou"]
        means = {k:float(np.mean([r[k] for r in wave])) for k in cols}
        stds = {k:float(np.std([r[k] for r in wave],ddof=1)) for k in cols}
        difference = {k:means[k]-baseline[k] for k in cols}
        entry = {"event":event,"evaluation_samples":len(expected["labels"]),"waveform_mean":means,
                 "waveform_sample_std":stds,"no_waveform":baseline,"waveform_minus_no_waveform":difference}
        summary.append(entry)
        delta.append({"地区":name,**{k:100*difference[k] for k in cols}})
        baseline_cells = [f"{baseline[k]:.4f}" for k in FIELDS]
        wave_cells = [f"{means[k]:.4f} ± {stds[k]:.4f}" for k in FIELDS]
        tables.extend([{"地区":name,"方案":"无波形",**dict(zip(LABELS,baseline_cells))},
                       {"地区":name,"方案":"含波形",**dict(zip(LABELS,wave_cells))}])
        changes.append({"地区":name,**{label:f"{difference[k]*100:+.2f}" for k,label in zip(FIELDS,LABELS)}})
    write_json(OUT / "summary.json",summary)
    write_json(OUT / "provenance.json",{"selected_seeds":seeds,"aggregation":"arithmetic mean of per-seed metrics",
        "standard_deviation_ddof":1,"no_waveform_source":"previous saved evaluation results",
        "threshold":.5,"threshold_rule":"p > 0.5","evaluation":"same spatial validation rows per event",
        "selected_on_this_validation":True,"ensemble_predictions_used":False,
        "all_metrics_recomputed_from_saved_predictions":True,"input_sha256":hashes})
    pd.DataFrame(records).to_csv(OUT / "per_seed_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(tables).to_csv(OUT / "指标对比表.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(changes).to_csv(OUT / "指标差值_百分点.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(delta).to_csv(OUT / "metric_differences_full_precision.csv",index=False,encoding="utf-8-sig")
    lines = ["含波形为所选 10 个种子的均值 ± 标准差（ddof=1）；无波形沿用此前结果。两方案在相同空间验证样本上评价，固定严格 p > 0.5。", "",
        "|地区|方案|"+"|".join(LABELS)+"|", "|---|---|"+"|".join(["---:"]*len(FIELDS))+"|"]
    for r in tables:
        lines.append("|"+"|".join(r[k] for k in ["地区","方案",*LABELS])+"|")
    lines += ["", "差值＝含波形均值－无波形，单位为百分点；FPR 正差表示误报率增加。", "",
        "|地区|"+"|".join("Δ"+v for v in LABELS)+"|", "|---|"+"|".join(["---:"]*len(FIELDS))+"|"]
    for r in changes:
        lines.append("|"+"|".join(r[k] for k in ["地区",*LABELS])+"|")
    lines += ["", "种子："+"、".join(map(str,seeds))+"。能登验证样本 11,890 条，新西兰 17,374 条。",
        "", "含波形统计来自综合排名前十的种子，属于寻优后的空间验证结果；最终保留区未使用。"]
    (OUT / "指标对比表.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("VERIFIED_20_SELECTED_PREDICTION_SETS_AND_2_BASELINES")
    print((OUT / "指标对比表.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
