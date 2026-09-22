"""Recompute published pooled metrics, seed SD, retention and lifecycle arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             accuracy_score, f1_score, precision_score, recall_score,
                             balanced_accuracy_score, confusion_matrix)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(out):
    out=Path(out)
    records=read(out/"fold_records.json")
    pooled=read(out/"pooled_by_seed.json")
    summary=read(out/"summary.json")
    endpoints=read(out/"endpoints.json")
    for row in pooled:
        matching=sorted([r for r in records if all(r[k]==row[k] for k in ("event","method","budget","seed"))],key=lambda r:r["fold"])
        ys,ps=[],[]
        for r in matching:
            with np.load(r["output_path"],allow_pickle=False) as data:
                ps.append(data["final"])
            with np.load(out/r["event"]/f"fold_{r['fold']}"/"offline_evaluation.npz",allow_pickle=False) as data:
                ys.append(data["labels"])
        y,p=np.concatenate(ys),np.concatenate(ps)
        binary=p>.5
        tn,fp,fn,tp=confusion_matrix(y,binary,labels=[0,1]).ravel()
        expected=dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),
            binary_accuracy=accuracy_score(y,binary),f1=f1_score(y,binary,zero_division=0),
            precision=precision_score(y,binary,zero_division=0),recall=recall_score(y,binary,zero_division=0),
            fpr=fp/(tn+fp),balanced_accuracy=balanced_accuracy_score(y,binary))
        for key,value in expected.items():
            np.testing.assert_allclose(row[key],value,atol=1e-12,rtol=1e-12)
        student=next(r for r in endpoints if r["event"]==row["event"] and r["method"]=="student")
        full=next(r for r in pooled if r["event"]==row["event"] and r["method"]=="full")
        for key in ("brier","auc"):
            if row["status"]=="ok":
                retain=(row[key]-student[key])/(full[key]-student[key])
                np.testing.assert_allclose(row[key+"_retention"],retain,rtol=1e-12,atol=1e-12)
            else:
                assert row[key+"_retention"] is None
    for row in summary:
        matching=[r for r in pooled if all(r[k]==row[k] for k in ("event","method","budget"))]
        assert len(matching)==row["n_seeds"]
        for key in row:
            if not key.endswith("_mean"):
                continue
            metric=key[:-5]
            values=[r[metric] for r in matching if r.get(metric) is not None]
            if values:
                np.testing.assert_allclose(row[key],np.mean(values),rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(row[metric+"_sd"],np.std(values,ddof=1) if len(values)>1 else 0.,rtol=1e-12,atol=1e-12)
            else:
                assert row[key] is None and row[metric+"_sd"] is None
    runtime=read(out/"runtime_benchmark.json")
    lifecycle=read(out/"lifecycle.json")
    config=read(out/"resolved_config.json")
    for row in runtime:
        runs=[r for r in row["repetitions"] if not r["warmup"]]
        assert len(runs)==config["benchmark"]["repeats"]
        assert all(r["profile_rows"]==row["queried_n"] and r["deployment_rows"]==row["deployment_calls"] for r in runs)
        for key in ("expert_profile_ms","build_common_input_ms","common_inverse_ms","student_head_ms",
                    "cheap_features_ms","mean_router_ms","deployment_expert_ms","deployment_components_ms"):
            np.testing.assert_allclose(row[key],np.median([r[key] for r in runs]),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(row["build_components_ms"],sum(row[k] for k in
            ("build_common_input_ms","expert_profile_ms","acquisition_ms","final_router_fit_ms")),rtol=1e-12,atol=1e-12)
    for row in lifecycle:
        matching=[r for r in runtime if all(r[k]==row[k] for k in ("event","method","budget"))]
        assert len(matching)==row["n_folds"]
        for key in ("build_components_ms","deployment_components_ms","expert_profile_ms"):
            np.testing.assert_allclose(row[key],sum(r[key] for r in matching),rtol=1e-12,atol=1e-12)
        for count in config["lifetime_deployments"]:
            np.testing.assert_allclose(row[f"total_M{count}_ms"],row["build_components_ms"]+count*row["deployment_components_ms"],rtol=1e-12,atol=1e-12)
    return dict(passed=True,pooled_seed_records=len(pooled),summary_rows=len(summary),runtime_conditions=len(runtime),
        lifecycle_rows=len(lifecycle),raw_metrics_and_retention_recomputed=True,sample_sd_ddof=1,
        runtime_medians_and_lifecycle_sums_recomputed=True,classification_rule="p > 0.5")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    result=audit(args.output)
    (Path(args.output)/"summary_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
