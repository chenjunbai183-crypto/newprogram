"""Additional paired ablations, runtime accounting, and lifecycle tables."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import joblib
import numpy as np
import pandas as pd
from src.paper_experiments import CALIBRATED,EVENTS,OUTPUT,SOURCE,SPLITS,SharedCost,archive,get_unit,quality,read,sha,write,plan_scores
from src.calibrated_mean_routing import choose_operating_point
from report_paper_results import hierarchical,save_table,TABLES


def main():
    legacy=[];compact=[];times=[];curve_times=[];builds=[];lifecycle=[]
    for split in SPLITS:
        for event in EVENTS:
            d=get_unit(split,event,load_expert_answers=False)
            y=archive(d["final_dir"]/"final_labels_for_scoring.npz")["labels"]
            for r in read(CALIBRATED/"records.json"):
                if r["split_seed"]!=split or r["event"]!=event:continue
                out=archive(Path(r["path"])/"output.npz")
                np.testing.assert_array_equal(out["row_indices"],d["test"]["row_indices"])
                legacy.append(dict(event=event,split=split,method=r["method"],variant=r["variant"],budget=r["budget"],seed=r["seed"],
                                   call_rate=float(out["called"].mean()),**quality(y,out["final"])))
            folder=OUTPUT/"without_proxies"/f"split_{split}"/event
            r=read(folder/"receipt.json")
            cheap=archive(OUTPUT/"ablations"/f"split_{split}"/event/"Cheap-12/frozen_predictions.npz")["probabilities"]
            expert=archive(OUTPUT/"ablations"/f"split_{split}"/event/"Waveform-Base/frozen_predictions.npz")["probabilities"]
            inputs=archive(folder/"inputs.npz")
            profile=read(folder/"cost_profile.json");cost=SharedCost(profile["row_ms"],profile["setup_ms"])
            full=cost.total(np.arange(len(y)),d["test"]["groups"])
            for record in r["records"]:
                path=Path(record["path"]);plan=archive(path/"plan.npz")
                assert sha(path/"plan.npz")==record["plan_sha256"]
                np.testing.assert_array_equal(plan["row_indices"],d["test"]["row_indices"])
                cal=read(path/"calibration.json")
                assert cal["extra_queries"]==0 and not cal["final_labels_accessed"]
                if cal["candidates"]:assert cal["selected"]["id"]==choose_operating_point(cal["candidates"])["chosen_id"]
                if cal["selected"]["kind"]!="student":
                    model=joblib.load(path/"gain_model.joblib")
                    np.testing.assert_array_equal(plan["scores"],model.predict(inputs["test_features"]))
                    expected,_=plan_scores(plan["scores"],d["test"]["groups"],profile,cal["selected"]["alpha"])
                    np.testing.assert_array_equal(plan["called"],expected)
                q=archive(path/"query.npz")["positions"]
                assert not np.intersect1d(d["pool"]["row_indices"][q],d["test"]["row_indices"]).size
                assert cost.total(q,d["pool"]["groups"])<=record["budget"]*cost.total(np.arange(len(inputs["features"])),d["pool"]["groups"])+1e-8
                p=np.where(plan["called"],expert,cheap)
                np.savez_compressed(path/"scored_output.npz",row_indices=plan["row_indices"],probabilities=p,called=plan["called"])
                compact.append(dict(event=event,split=split,method="NoProxy-SCGR" if record["method"]=="Full" else "NoProxy-OSGP",
                    budget=record["budget"],seed=record["seed"],**quality(y,p),call_rate=float(plan["called"].mean()),
                    proxy_fraction=cost.total(np.flatnonzero(plan["called"]),d["test"]["groups"])/full,
                    actual_profile_fraction=record["actual_profile_fraction"]))
            timing=read(OUTPUT/"timing"/f"split_{split}"/event/"final_execution.json")
            for row in timing["records"]:
                curve_times.append(dict(event=event,split=split,method=row["method"],seed=row["seed"],point=row["point"],
                    expert_cold_ms=row["cold"]["median_ms"],expert_warm_ms=row["warm"]["median_ms"],
                    common_ms=timing["inverse"]["median_ms"]+timing["cheap"]["median_ms"]+timing["features"]["median_ms"],
                    call_rate=row["call_rate"],activated_groups=row["activated_groups"]))
            for row in read(OUTPUT/"timing"/f"split_{split}"/event/"construction.json")["records"]:
                builds.append(dict(event=event,split=split,method=row["method"],budget=row["budget"],seed=row["seed"],
                    build_ms=row["build_ms"],selection_ms=row.get("selection",{}).get("median_ms",row["build_ms"]),
                    expert_ms=row.get("expert",{}).get("median_ms",0.),fit_ms=row.get("fit",{}).get("median_ms",0.),
                    calibration_ms=row.get("calibration_ms",0.)))
    for event in EVENTS:
        timing=read(OUTPUT/"maps/split_42"/event/"timing.json")
        base=read(SOURCE/"split_42/base_retraining"/event/"receipt.json")["elapsed_seconds"]
        base_build=[r for r in builds if r["event"]==event and r["split"]==42]
        for row in timing["results"]:
            times.append(dict(event=event,split=42,method=row["method"],n=row["n"],groups=row["groups"],**row["median"]))
            if row["method"] not in ("SCGR-Full","Full-OSGP30"):continue
            method="full" if row["method"]=="SCGR-Full" else "representative_shared"
            budget=1. if method=="full" else .3
            build=next(r["build_ms"] for r in base_build if r["method"]==method and r["budget"]==budget)/1000
            for k in (1,5,10,50,100):
                lifecycle.append(dict(event=event,split=42,method=row["method"],deployments=k,base_training_seconds=base,
                    routing_build_seconds=build,map_seconds=row["median"]["total_ms"]/1000,
                    incremental_lifetime_seconds=build+k*row["median"]["total_ms"]/1000,
                    with_base_training_seconds=base+build+k*row["median"]["total_ms"]/1000))
    frame=save_table("E4_legacy_by_split_seed",legacy)
    _,summary=hierarchical(frame,["event","method","variant","budget"])
    summary.to_csv(TABLES/"E4_legacy.csv",index=False,encoding="utf-8-sig")
    frame=save_table("E4_without_proxies_by_split_seed",compact)
    _,summary=hierarchical(frame,["event","method","budget"])
    summary.to_csv(TABLES/"E4_without_proxies.csv",index=False,encoding="utf-8-sig")
    save_table("E7_available_grid",times);save_table("E7_expert_runtime_points",curve_times)
    save_table("E7_construction",builds);save_table("E7_lifecycle",lifecycle)
    curve=pd.read_csv(TABLES/"routing_curves.csv").merge(pd.DataFrame(curve_times),on=["event","split","method","seed","point"],suffixes=("","_timing"),validate="one_to_one")
    curve.to_csv(TABLES/"E3_actual_expert_time_curves.csv",index=False,encoding="utf-8-sig")
    # Retention is paired within split before any across-split aggregation.
    profile=pd.read_csv(TABLES/"profiling_by_split_seed.csv")
    system=pd.read_csv(TABLES/"system_by_split_seed.csv")
    retained=[]
    for _,r in profile.iterrows():
        cheap=system[(system.event==r.event)&(system.split==r.split)&(system.method=="Cheap-14")].iloc[0].brier
        full=profile[(profile.event==r.event)&(profile.split==r.split)&(profile.method=="full")].iloc[0].brier
        denominator=cheap-full
        retained.append(dict(event=r.event,split=r.split,method=r.method,budget=r.budget,seed=r.seed,
                             retention=(cheap-r.brier)/denominator if denominator>1e-12 else np.nan))
    f=save_table("E5_retention",retained)
    summary=f.groupby(["event","split","method","budget"]).retention.mean().groupby(["event","method","budget"]).agg(["mean","std"]).reset_index()
    summary.to_csv(TABLES/"E5_retention_summary.csv",index=False,encoding="utf-8-sig")
    write(OUTPUT/"supplementary_verification.json",dict(status="passed",without_proxies_units=len(compact),
        legacy_reused_units=len(legacy),runtime_points=len(curve_times),map_conditions=len(times),
        without_proxies_inputs=23,without_proxies_inverse_loaded=False))
    print(pd.read_csv(TABLES/"E4_without_proxies.csv").to_string(index=False),flush=True)


if __name__=="__main__":main()
