"""Verify frozen artifacts, then score all paper experiments and build tables."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import joblib
import numpy as np
import pandas as pd
from src.paper_experiments import (ALPHAS,BUDGETS,CALIBRATED,DATA,EVENTS,OUTPUT,SEEDS,SOURCE,SPLITS,
    SharedCost,archive,get_unit,now,plan_scores,quality,read,sha,write)
from src.calibrated_mean_routing import choose_operating_point
from src.computation_gain import buffered_folds,observed_gain
from run_paper_routing import trial_path

TABLES=OUTPUT/"tables"
METRICS=("auc","brier","ap","f1","recall","call_rate","proxy_fraction")


def save_table(name,records):
    TABLES.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(records)
    frame.to_csv(TABLES/f"{name}.csv",index=False,encoding="utf-8-sig")
    return frame


def hierarchical(frame,keys):
    columns=[m for m in METRICS if m in frame]
    within=frame.groupby([*keys,"split"],dropna=False)[columns].mean().reset_index()
    grouped=within.groupby(keys,dropna=False)[columns].agg(["mean","std"])
    grouped.columns=[f"{a}_{b}" for a,b in grouped.columns]
    return within,grouped.reset_index()


def verify():
    expected=dict(external=24,profiling=510,routing=6,ablations=12)
    for kind,count in expected.items():
        actual=len(list((OUTPUT/kind).rglob("receipt.json")))
        assert actual==count,(kind,actual,count)
    checked=0;reused=0
    for split in SPLITS:
        for event in EVENTS:
            d=get_unit(split,event)
            rows=d["test"]["row_indices"]
            for kind in ("external","ablations"):
                for receipt in (OUTPUT/kind/f"split_{split}"/event).glob("*/receipt.json"):
                    r=read(receipt);folder=receipt.parent
                    assert not r["final_labels_accessed"]
                    assert sha(folder/"frozen_predictions.npz")==r["predictions_sha256"]
                    p=archive(folder/"frozen_predictions.npz")
                    np.testing.assert_array_equal(p["row_indices"],rows)
                    assert np.isfinite(p["probabilities"]).all()
                    if kind=="external":
                        search=read(folder/"search_results.json")
                        assert len(search)==20 and {s["index"] for s in search}==set(range(20))
                        best=min(search,key=lambda z:(z["validation_brier"],z["iterations"],z["index"]))
                        assert best==r["chosen"]
                        for path,expected_hash in read(folder/"search_lock.json")["inputs_sha256"].items():
                            assert sha(path)==expected_hash,path
                        tuning=archive(folder.parent/"tuning_split.npz")
                        assert not np.intersect1d(tuning["refit_rows"],rows).size
                        assert not np.intersect1d(tuning["training_rows"],tuning["validation_rows"]).size
                        for inverse_role in ("inverse_fit","inverse_selection"):
                            assert not np.intersect1d(d["rowsets"][inverse_role],tuning["validation_rows"]).size
                    else:
                        history=read(folder/"history.json")
                        assert len(history)==20 and np.argmin([h["val_loss"] for h in history])+1==r["best_epoch"]
                    checked+=1
            profile=SharedCost(d["profile"]["row_ms"],d["profile"]["setup_ms"])
            for receipt in (OUTPUT/"profiling"/f"split_{split}"/event).glob("*/*/*/receipt.json"):
                folder=receipt.parent;r=read(receipt);q=archive(folder/"query.npz")["positions"]
                assert sha(folder/"query.npz")==r["query_sha256"]
                assert not np.intersect1d(d["pool"]["row_indices"][q],rows).size
                assert profile.total(q,d["pool"]["groups"])<=r["budget"]*r["full_profile_proxy_ms"]+1e-8
                answers=archive(folder/"queried_answers.npz")
                np.testing.assert_array_equal(answers["gains"],observed_gain(answers["labels"],answers["student"],answers["expert"]))
                plan=archive(folder/"pre_call_plan.npz")
                np.testing.assert_array_equal(plan["row_indices"],rows)
                assert sha(folder/"pre_call_plan.npz")==r["plan_sha256"]
                cal=read(folder/"calibration.json")
                assert cal["extra_expert_queries"]==0 and not cal["final_labels_accessed"]
                if cal["candidates"]:
                    assert choose_operating_point(cal["candidates"])["chosen_id"]==cal["selected"]["id"]
                if r["policy_kind"]=="student":
                    expected_calls=np.zeros(len(rows),bool)
                else:
                    model=joblib.load(folder/"gain_model.joblib")
                    np.testing.assert_array_equal(plan["scores"],model.predict(d["test"]["features"]))
                    expected_calls,_=plan_scores(plan["scores"],d["test"]["groups"],d["profile"],r["alpha"])
                np.testing.assert_array_equal(expected_calls,plan["called"])
                reused+=int(r["reused_fitted_router"]);checked+=1
            route=read(OUTPUT/"routing"/f"split_{split}"/event/"receipt.json")
            for r in route["records"]:
                folder=Path(r["path"])
                assert sha(folder/"pre_call_plans.npz")==r["plan_sha256"]
                np.testing.assert_array_equal(archive(folder/"pre_call_plans.npz")["row_indices"],rows)
                cal=read(folder/"calibration.json")
                assert r["chosen"]==choose_operating_point(cal["candidates"])["chosen_id"]
                checked+=1
    result=dict(status="passed",verified_utc=now(),counts=expected,checked_units=checked,
       reused_fitted_routers=reused,tree_search_trials=480,threshold="p > 0.5",sd="ddof=1 after within-split seed mean",
       final_regions_previously_inspected=True,all_new_policies_frozen_before_this_scoring=True,
       final_labels_used_for_training=False,query_budget_verified=True,
       original_input_hashes_verified=True)
    write(OUTPUT/"verification.json",result)
    return result


def score():
    checks=verify()
    system,profiling,curves,router_main,gain_rows,strata,coverage,ci=[],[],[],[],[],[],[],[]
    for split in SPLITS:
        for event in EVENTS:
            d=get_unit(split,event)
            ref=archive(d["final_dir"]/"final_labels_for_scoring.npz")
            np.testing.assert_array_equal(ref["row_indices"],d["test"]["row_indices"])
            y=ref["labels"];student=d["test"]["student"]
            expert=archive(d["final_dir"]/"full_expert_output.npz")["probabilities"]
            cost=SharedCost(d["profile"]["row_ms"],d["profile"]["setup_ms"])
            fullcost=cost.total(np.arange(len(y)),d["test"]["groups"])
            outputs={"Cheap-14":student,"GPET-all":expert}
            for category in ("external","ablations"):
                for folder in (OUTPUT/category/f"split_{split}"/event).iterdir():
                    if folder.is_dir() and (folder/"frozen_predictions.npz").exists():
                        outputs[folder.name]=archive(folder/"frozen_predictions.npz")["probabilities"]
            for name,p in outputs.items():
                system.append(dict(event=event,split=split,method=name,budget=0.,seed=420,**quality(y,p),
                    call_rate=float(name in ("GPET-all","Waveform-Base")),proxy_fraction=float(name in ("GPET-all","Waveform-Base"))))
            full_primary=None
            for receipt in (OUTPUT/"profiling"/f"split_{split}"/event).glob("*/*/*/receipt.json"):
                r=read(receipt);plan=archive(receipt.parent/"pre_call_plan.npz");called=plan["called"]
                p=np.where(called,expert,student)
                np.savez_compressed(receipt.parent/"scored_output.npz",row_indices=ref["row_indices"],probabilities=p,called=called)
                row=dict(event=event,split=split,method=r["method"],budget=r["budget"],seed=r["seed"],**quality(y,p),
                    call_rate=float(called.mean()),proxy_fraction=cost.total(np.flatnonzero(called),d["test"]["groups"])/fullcost,
                    actual_profile_fraction=r["actual_profile_fraction"],queried_n=r["queried_n"],
                    queried_groups=len(r["queried_groups"]),queried_blocks=r["queried_blocks"])
                profiling.append(row)
                if r["method"] in ("full","representative_shared"):
                    system.append(dict(row,method="SCGR-Full" if r["method"]=="full" else "Full-OSGP"))
                if r["method"]=="full":full_primary=p
                if r["method"]=="representative_shared" and r["budget"]==.3 and r["seed"]==42:
                    outputs["Full-OSGP30"]=p
                    call30=called
            outputs["SCGR-Full"]=full_primary
            for r in read(OUTPUT/"routing"/f"split_{split}"/event/"receipt.json")["records"]:
                folder=Path(r["path"]);plans=archive(folder/"pre_call_plans.npz")
                for point,called in plans.items():
                    if point in ("row_indices","scores"):continue
                    p=np.where(called,expert,student)
                    row=dict(event=event,split=split,method=r["method"],seed=r["seed"],point=point,**quality(y,p),
                       call_rate=float(called.mean()),proxy_ms=cost.total(np.flatnonzero(called),d["test"]["groups"]),
                       proxy_fraction=cost.total(np.flatnonzero(called),d["test"]["groups"])/fullcost,
                       activated_groups=len(np.unique(d["test"]["groups"][called])),selected=point==r["chosen"])
                    curves.append(row)
                    if row["selected"]:router_main.append(row)
            for prefix,cheap,teacher in (("with_proxies",student,expert),
                                          ("without_proxies",outputs["Cheap-12"],outputs["Waveform-Base"])):
                gain=observed_gain(y,cheap,teacher)
                gain_rows.append(dict(event=event,split=split,configuration=prefix,mean_gain=float(gain.mean()),
                    positive_fraction=float((gain>0).mean()),negative_fraction=float((gain<0).mean()),
                    oracle_positive_gain=float(np.maximum(gain,0).mean())))
            gain=observed_gain(y,student,expert)
            for feature,index in (("slope",4),("PGA",7)):
                bounds=np.quantile(np.asarray(d["raw"][d["selected"]["row_indices"],index]),[.25,.5,.75])
                bins=np.searchsorted(bounds,np.asarray(d["raw"][ref["row_indices"],index]),side="right")
                for bin_id in range(4):
                    take=bins==bin_id
                    if not take.any():continue
                    strata.append(dict(event=event,split=split,feature=feature,bin=bin_id+1,n=int(take.sum()),
                        mean_gain=float(gain[take].mean()),call_rate=float(call30[take].mean()),
                        positive_gain_fraction=float((gain[take]>0).mean())))
            for method,p in outputs.items():
                order=np.lexsort((ref["row_indices"],-p))
                for fraction in (.05,.1,.2):
                    selected=order[:int(np.ceil(len(order)*fraction))]
                    coverage.append(dict(event=event,split=split,method=method,top_sample_fraction=fraction,
                        positive_sample_recall=float(y[selected].sum()/y.sum()),selected_rows=len(selected),
                        scope="sample-count fraction, NOT region area"))
            blocks,inverse=np.unique(d["test"]["blocks"],return_inverse=True)
            counts=np.bincount(inverse)
            rng=np.random.default_rng(420)
            sampled=rng.integers(0,len(blocks),(10000,len(blocks)))
            for method,p in outputs.items():
                if method=="Cheap-14":continue
                delta=(y-student)**2-(y-p)**2
                sums=np.bincount(inverse,weights=delta)
                draws=sums[sampled].sum(1)/counts[sampled].sum(1)
                lo,hi=np.quantile(draws,[.025,.975])
                ci.append(dict(event=event,split=split,method=method,delta_brier=float(delta.mean()),
                    low=float(lo),high=float(hi),blocks=len(blocks),replicates=10000,
                    scope="paired complete 10 km blocks within one exploratory split"))
    frames={"system_by_split_seed":save_table("system_by_split_seed",system),
            "profiling_by_split_seed":save_table("profiling_by_split_seed",profiling),
            "routing_curves":save_table("routing_curves",curves),
            "routing_operating_points":save_table("routing_operating_points",router_main)}
    for source,name,keys in (("system_by_split_seed","E1_system",["event","method","budget"]),
                            ("profiling_by_split_seed","E5_profiling",["event","method","budget"]),
                            ("routing_operating_points","E3_routing",["event","method"])):
        within,summary=hierarchical(frames[source],keys)
        within.to_csv(TABLES/f"{name}_within_split.csv",index=False,encoding="utf-8-sig")
        summary.to_csv(TABLES/f"{name}.csv",index=False,encoding="utf-8-sig")
    save_table("E2_gain_space",gain_rows);save_table("E6_geoscience_strata",strata)
    save_table("E6_top_sample_coverage",coverage);save_table("paired_block_bootstrap",ci)
    pairs=[]
    f=frames["system_by_split_seed"]
    for split in SPLITS:
        for event in EVENTS:
            unit=f[(f.split==split)&(f.event==event)]
            for a,b in (("Cheap-12","Cheap-14"),("Waveform-Base","GPET-all"),("LightGBM-12","LightGBM-14"),("CatBoost-12","CatBoost-14")):
                left,right=unit[unit.method==a].iloc[0],unit[unit.method==b].iloc[0]
                pairs.append(dict(event=event,split=split,pair=f"{a} -> {b}",
                    **{f"delta_{m}":float(right[m]-left[m]) for m in ("auc","brier","ap","f1","recall")}))
    save_table("E2_paired_changes",pairs)
    # Paired routing comparisons choose the closest feasible cost, never the best test metric.
    near=[];f=frames["routing_curves"]
    for split in SPLITS:
        for event in EVENTS:
            unit=f[(f.split==split)&(f.event==event)]
            for _,r in unit[(unit.method=="SCGR-Full")&~unit.point.isin(["all","student"])].iterrows():
                for method in unit.method.unique():
                    if method=="SCGR-Full":continue
                    choices=unit[unit.method==method].copy()
                    choices["distance"]=abs(choices.proxy_fraction-r.proxy_fraction)
                    picked=choices.sort_values(["distance","point","seed"]).iloc[0]
                    near.append(dict(event=event,split=split,scgr_point=r.point,comparison=method,
                        other_point=picked.point,scgr_cost=r.proxy_fraction,other_cost=picked.proxy_fraction,
                        cost_gap=picked.distance,within_2p5_percent_full_cost=bool(picked.distance<=.025),
                        delta_brier=float(r.brier-picked.brier),delta_auc=float(r.auc-picked.auc)))
    save_table("E3_cost_neighbors",near)
    write(OUTPUT/"score_receipt.json",dict(scored_utc=now(),counts={k:len(v) for k,v in frames.items()},
          evaluation="exploratory existing partitions",verification=checks))
    print(pd.read_csv(TABLES/"E1_system.csv").to_string(index=False),flush=True)


if __name__=="__main__":score()
