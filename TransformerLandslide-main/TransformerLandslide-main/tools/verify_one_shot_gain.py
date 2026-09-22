"""Independent one-shot cost/coverage/target/metric audit plus selector replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,
    accuracy_score,f1_score,precision_score,recall_score,balanced_accuracy_score,confusion_matrix)
from verify_active_gain import read,archive,check_spatial,plain_mean_mask,shared_cost


def verify(out):
    out=Path(out)
    config,manifest=read(out/"resolved_config.json"),read(out/"manifest.json")
    records=read(out/"fold_records.json")
    for kind in ("input_sha256","code_sha256"):
        for name,digest in manifest[kind].items():
            assert sha256(Path(name).read_bytes()).hexdigest()==digest,f"Changed input/code {name}"
    base=read(ROOT/config["baseline_config_path"])
    checked=queries=covers=replayed=0
    for event in config["regions"]:
        online=archive(out/event/"online_inputs.npz")
        profile=read(out/event/"cost_profile.json")
        student=archive(ROOT/base["student_runs"]/event/"spatial_evaluation_predictions.npz")
        expert=archive(ROOT/base["expert_runs"]/event/"spatial_evaluation_predictions.npz")
        np.testing.assert_array_equal(student["sample_ids"],online["sample_ids"])
        np.testing.assert_array_equal(expert["sample_ids"],online["sample_ids"])
        seen=[]
        for fold in config["fold_ids"]:
            folder=out/event/f"fold_{fold}"
            split=archive(folder/"split.npz")
            tr,te,buf=(split[k] for k in ("train_positions","test_positions","buffer_positions"))
            np.testing.assert_array_equal(np.sort(np.r_[tr,te,buf]),np.arange(len(online["student"])))
            check_spatial(tr,te,online["blocks"],online["xy"])
            seen.extend(te)
            reference=archive(folder/"offline_evaluation.npz")
            np.testing.assert_array_equal(reference["labels"],student["labels"][te])
            groups=online["groups"][tr]
            for record in (r for r in records if r["event"]==event and r["fold"]==fold):
                current=Path(record["output_path"]).parent
                for filename,key in (("output.npz","output_sha256"),("pre_call_plan.npz","plan_sha256"),
                                     ("selection.json","selection_sha256"),("selection_arrays.npz","selection_arrays_sha256")):
                    assert sha256((current/filename).read_bytes()).hexdigest()==record[key]
                selection=read(current/"selection.json")
                assert selection["gain_models_fitted_for_selection"]==selection["warm_start_labels"]==0
                assert not selection["target_access"] and record["selection_expert_answers_seen"]==0
                obs=archive(current/"observed_training.npz")
                q=obs["local_positions"]
                assert q.dtype.kind in "iu" and len(q)==len(np.unique(q))
                assert (q>=0).all() and (q<len(tr)).all()
                assert record["query_rounds"]==int(len(q)>0)==len(record["rounds"])
                assert selection["expert_query_batches"]==record["query_rounds"]
                np.testing.assert_array_equal(obs["positions"],tr[q])
                price=shared_cost(q,groups,profile)
                assert price<=record["budget_ms"]+1e-8
                np.testing.assert_allclose(price,record["profile_cost_ms"],rtol=1e-12)
                if len(q):
                    qr=archive(current/"query_000.npz")
                    np.testing.assert_array_equal(qr["selected_local_positions"],q)
                    np.testing.assert_array_equal(qr["selected_positions"],tr[q])
                    assert len(qr["queried_before"])==0
                    assert sha256((current/"query_000.npz").read_bytes()).hexdigest()==record["rounds"][0]["query_sha256"]
                    queries+=1
                else:
                    assert record["status"]=="infeasible_first_group_activation"
                y=student["labels"][tr[q]].astype(float)
                s=online["student"][tr[q]].astype(float)
                e=expert["probabilities"][tr[q]].astype(float)
                np.testing.assert_array_equal(obs["observed_gain"],(y-s)**2-(y-e)**2)
                arrays=archive(current/"selection_arrays.npz")
                if "cell_ids" in arrays:
                    cell=arrays["cell_ids"]
                    counts=np.bincount(cell)
                    np.testing.assert_array_equal(counts,arrays["cell_counts"])
                    selected_counts=np.bincount(cell[q],minlength=len(counts))
                    tau=counts.astype(float)**config["selection"]["coverage_power"]
                    score=float(np.sum(counts/counts.sum()*(1-np.exp(-selected_counts/tau))))
                    np.testing.assert_allclose(score,selection["coverage"],atol=1e-12,rtol=1e-12)
                    np.testing.assert_allclose(score,arrays["marginal"][q].sum(),atol=1e-12,rtol=1e-12)
                    for item in selection["evaluated_group_subsets"]:
                        assert item["cost_ms"]<=record["budget_ms"]+1e-8
                        assert item["coverage"]<=score+1e-12
                    covers+=1
                # Selector replay is clearly separated from the independent
                # objective/cost audit above; it rechecks every selected identity.
                from src.one_shot_gain import select_profile
                from src.active_gain import ProfilingCost
                live=select_profile(online["features"][tr],groups,online["blocks"][tr],
                    ProfilingCost(profile["row_ms"],profile["setup_ms"]),record["budget_ms"],record["seed"],record["method"],config["selection"])
                np.testing.assert_array_equal(live.rows,q)
                replayed+=1
                output,plan=archive(current/"output.npz"),archive(current/"pre_call_plan.npz")
                np.testing.assert_array_equal(output["positions"],te)
                np.testing.assert_array_equal(output["called"],plan["called"])
                calls=output["called"]
                assert np.isnan(output["expert"][~calls]).all()
                np.testing.assert_array_equal(output["final"][~calls],online["student"][te][~calls])
                np.testing.assert_array_equal(output["final"][calls],reference["expert"][calls])
                if len(q):
                    forest=joblib.load(current/"gain_mean.joblib")
                    for k,v in config["gain_model"].items():
                        assert forest.get_params()[k]==v
                    mu=forest.predict(online["features"][te])
                    np.testing.assert_array_equal(mu,output["gains"])
                    np.testing.assert_array_equal(calls,plain_mean_mask(mu,online["groups"][te],profile,config["minimum_brier_gain"]))
                else:
                    assert not calls.any()
                if record["method"]=="full":
                    old=archive(ROOT/config["baseline_output_dir"]/event/f"fold_{fold}"/"pre_call_plan.npz")
                    np.testing.assert_array_equal(output["gains"],old["gains"])
                    np.testing.assert_array_equal(np.flatnonzero(calls),old["selected_local_positions"])
                labels,p=reference["labels"],output["final"]
                pred=p>.5
                tn,fp,fn,tp=confusion_matrix(labels,pred,labels=[0,1]).ravel()
                metrics=dict(auc=roc_auc_score(labels,p),ap=average_precision_score(labels,p),brier=brier_score_loss(labels,p),
                    binary_accuracy=accuracy_score(labels,pred),f1=f1_score(labels,pred,zero_division=0),
                    precision=precision_score(labels,pred,zero_division=0),recall=recall_score(labels,pred,zero_division=0),
                    balanced_accuracy=balanced_accuracy_score(labels,pred),fpr=fp/(fp+tn),
                    deployment_expert_proxy_ms=shared_cost(calls,online["groups"][te],profile))
                for k,v in metrics.items():
                    np.testing.assert_allclose(record[k],v,atol=1e-12,rtol=1e-12)
                checked+=1
        assert len(seen)==len(np.unique(seen))
        if len(config["fold_ids"])==4:
            np.testing.assert_array_equal(np.sort(seen),np.arange(len(online["student"])))
    return dict(passed=True,checked_outputs=checked,checked_query_batches=queries,
        checked_coverage_objectives=covers,selector_replays=replayed,
        checked_spatial_splits=len(config["regions"])*len(config["fold_ids"]),
        single_query_per_feasible_trial=True,no_gain_warm_start=True,original_full_router_exact=True,
        labels_excluded_from_selector_interface=True,query_targets_costs_and_metrics_recomputed=True,
        unchanged_input_and_code_hashes=True,final_holdout_access=False,
        limits="Logical oracle isolation; selector replay is not a second independent implementation of its partition")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    print(json.dumps(verify(parser.parse_args().output),ensure_ascii=False,indent=2))
