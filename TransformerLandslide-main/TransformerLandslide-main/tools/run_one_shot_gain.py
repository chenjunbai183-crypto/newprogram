"""Frozen mean router experiment with a single expert-free profiling selection."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from src.active_gain import ProfilingCost
from src.active_gain_oracle import HiddenGainOracle
from src.one_shot_gain import METHODS,select_profile
from src.cross_event import write_json,utc_now
from src.dataset_bundle import sha256_file
from src.harm_data import load_event,read_json,equal,evaluation_reference,ReplayExecutor
from src.harm_evaluation import quality
from src.parameter_gain import mean_gain_plan


def trial_key(method,budget,seed):
    return f"{method}/b{round(budget*100):03d}/s{seed}"


def run_trial(data,fold,folder,config,method,fraction,seed):
    folder.mkdir(parents=True)
    train,test,_=data.splits[fold]
    x=data.batch.features[train]
    groups=data.batch.shared_group_ids[train]
    blocks=data.batch.protection_region_ids[train]
    cost=ProfilingCost(data.cost.row_ms,dict(data.cost.setup_ms))
    full_cost=cost.total(np.arange(len(train)),groups)
    budget_ms=fraction*full_cost
    start=time.perf_counter()
    selection=select_profile(x,groups,blocks,cost,budget_ms,seed,method,config["selection"])
    selection_ms=(time.perf_counter()-start)*1000
    queried=selection.rows
    # Whole Q and every cheap partition/priority are sealed BEFORE oracle access.
    write_json(folder/"selection.json",selection.audit)
    np.savez_compressed(folder/"selection_arrays.npz",**selection.arrays)
    selection_digest=sha256_file(folder/"selection.json")
    array_digest=sha256_file(folder/"selection_arrays.npz")
    rounds=[]
    targets=np.empty(0)
    oracle_io=0.
    oracle=HiddenGainOracle(data,fold,budget_ms)
    if len(queried):
        query_path=folder/"query_000.npz"
        np.savez_compressed(query_path,selected_local_positions=queried,selected_positions=train[queried],queried_before=np.empty(0,int))
        start=time.perf_counter()
        targets=oracle.reveal(queried,query_path)
        oracle_io=(time.perf_counter()-start)*1000
        rounds.append(dict(round=0,query_path=query_path.name,query_sha256=sha256_file(query_path),
            queried_n=len(queried),batch_n=len(queried),cumulative_profile_ms=oracle.spent_ms,
            opened_groups=np.unique(groups[queried]).tolist()))
    np.savez_compressed(folder/"observed_training.npz",local_positions=queried,positions=train[queried],
                        sample_ids=data.batch.sample_ids[train[queried]],observed_gain=targets)
    fit_ms=0.
    if len(queried):
        start=time.perf_counter()
        model=ExtraTreesRegressor(**config["gain_model"]).fit(x[queried],targets)
        fit_ms=(time.perf_counter()-start)*1000
        joblib.dump(model,folder/"gain_mean.joblib")
        mu,plan=mean_gain_plan(model,data.batch.features[test],data.batch.shared_group_ids[test],data.profile,config["minimum_brier_gain"])
        called=np.zeros(len(test),bool)
        called[plan.rows]=True
    else:
        mu,called=np.zeros(len(test)),np.zeros(len(test),bool)
    if method=="full":
        with np.load(data.baseline_folder/f"fold_{fold}"/"pre_call_plan.npz",allow_pickle=False) as old:
            equal(mu,old["gains"],"full forest prediction exactly matches original")
            equal(np.flatnonzero(called),old["selected_local_positions"],"full original calls")
    plan_path=folder/"pre_call_plan.npz"
    np.savez_compressed(plan_path,positions=test,gains=mu,called=called,selected_positions=test[called])
    executor=ReplayExecutor(data,test)
    expert=np.full(len(test),np.nan)
    if called.any():
        expert[called]=executor(np.flatnonzero(called))
    final=np.where(called,expert,data.batch.student[test])
    output=folder/"output.npz"
    np.savez_compressed(output,positions=test,sample_ids=data.batch.sample_ids[test],
        student=data.batch.student[test],expert=expert,final=final,called=called,gains=mu)
    record=dict(method=method,budget=fraction,seed=seed,fold=fold,status=selection.audit["status"],
        train_n=len(train),test_n=len(test),queried_n=len(queried),query_rounds=len(rounds),
        queried_fraction=len(queried)/len(train),profile_cost_ms=oracle.spent_ms,
        full_profile_cost_ms=full_cost,actual_profile_fraction=oracle.spent_ms/full_cost,
        minimum_feasible_fraction=cost.minimum(groups)/full_cost,budget_ms=budget_ms,
        activated_groups=len(np.unique(groups[queried])),available_groups=len(np.unique(groups)),
        deployment_expert_proxy_ms=data.cost.total(called,data.batch.shared_group_ids[test]),
        deployment_calls=int(called.sum()),acquisition_ms=selection_ms,
        ensemble_fit_ms=0.,ensemble_prediction_ms=0.,decision_planning_ms=0.,
        acquisition_selection_ms=selection_ms,oracle_replay_io_ms=oracle_io,final_router_fit_ms=fit_ms,
        build_proxy_plus_measured_controller_ms=oracle.spent_ms+selection_ms+fit_ms,
        selection_sha256=selection_digest,selection_arrays_sha256=array_digest,
        coverage=selection.audit.get("coverage"),full_coverage=selection.audit.get("full_coverage"),
        total_cells=selection.audit.get("total_cells"),represented_cells=selection.audit.get("represented_cells"),
        rounds=rounds,plan_sha256=sha256_file(plan_path),output_sha256=sha256_file(output),output_path=str(output),
        model_path=str(folder/"gain_mean.joblib") if len(queried) else None,
        deployment_changed=False,full_baseline_exact=method=="full",selection_expert_answers_seen=0)
    write_json(folder/"trial.json",record)
    return record


def run_event(event,out,config,manifest):
    data=load_event(ROOT,config,event)
    dest=out/event
    dest.mkdir()
    write_json(dest/"cost_profile.json",data.profile)
    write_json(dest/"provenance.json",data.provenance)
    np.savez_compressed(dest/"online_inputs.npz",sample_ids=data.batch.sample_ids,features=data.batch.features,
        student=data.batch.student,groups=data.batch.shared_group_ids,blocks=data.batch.protection_region_ids,
        xy=data.xy,rows=data.rows)
    manifest["input_sha256"].update({str(p.resolve()):sha256_file(p) for p in data.input_paths})
    write_json(out/"manifest.json",manifest)
    records=[]
    for fold in config["fold_ids"]:
        folder=dest/f"fold_{fold}"
        folder.mkdir()
        tr,te,buf=data.splits[fold]
        np.savez_compressed(folder/"split.npz",train_positions=tr,test_positions=te,buffer_positions=buf)
        current=[]
        for seed in config["seeds"]:
            for method in config["methods"]:
                for budget in config["budgets"]:
                    if budget==1.:
                        continue
                    row=run_trial(data,fold,folder/trial_key(method,budget,seed),config,method,budget,seed)
                    row["event"]=event
                    current.append(row)
            print(f"[{event} fold={fold} seed={seed}] all one-shot methods/budgets frozen",flush=True)
        row=run_trial(data,fold,folder/trial_key("full",1.,420),config,"full",1.,420)
        row["event"]=event
        current.append(row)
        labels,reference=evaluation_reference(data,te,[r["output_path"] for r in current])
        np.savez_compressed(folder/"offline_evaluation.npz",positions=te,labels=labels,expert=reference)
        for row in current:
            with np.load(row["output_path"],allow_pickle=False) as saved:
                calls=saved["called"]
                equal(saved["expert"][calls],reference[calls],"replay expert identity")
                row.update(quality(labels,saved["final"]))
        records.extend(current)
        write_json(dest/"fold_records.json",records)
        print(f"[{event} fold={fold}] {len(current)} outputs evaluated; original full route exact",flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="params/one_shot_gain_20260921.json")
    parser.add_argument("--mode",choices=["smoke","full"],default="full")
    parser.add_argument("--output")
    args=parser.parse_args()
    path=ROOT/args.config
    config=read_json(path)
    if config["methods"]!=list(METHODS) or config["final_holdout_access"] or config["select_using_outer_labels"]:
        raise ValueError("Protocol boundary changed")
    if args.mode=="smoke":
        config.update(fold_ids=[0],seeds=[42],budgets=[.05,.3,.4,1.])
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out=(ROOT/args.output).resolve() if args.output else ROOT/config["output_dir"]/f"{args.mode}_{stamp}"
    out.mkdir(parents=True,exist_ok=False)
    config["mode"]=args.mode
    write_json(out/"resolved_config.json",config)
    sources=[ROOT/p for p in ("src/one_shot_gain.py","src/active_gain.py","src/active_gain_oracle.py",
        "src/parameter_gain.py","src/computation_gain.py","tools/run_one_shot_gain.py","tools/verify_one_shot_gain.py",
        "tools/summarize_one_shot_gain.py","tests/test_one_shot_gain.py")]
    historical=ROOT/config["historical_active_dir"]
    inputs=[path]+[historical/f for f in ("manifest.json","verification.json","summary.json","pooled_by_seed.json","fold_records.json","resolved_config.json")]
    manifest=dict(created_utc=utc_now(),status="running",input_sha256={str(p):sha256_file(p) for p in inputs},
        code_sha256={str(p):sha256_file(p) for p in sources},base_model_updates=0,deployment_planner_modified=False,
        final_holdout_access=False,profiling_mode="one selected-only oracle batch after complete expert-free query plan",
        expert_cost_kind="shared linear profiling proxy; real execution benchmark separate",
        acquisition_timing_kind="complete one-shot controller including partition/scaling/selection; audit IO excluded",
        hardware=dict(platform=platform.platform(),python=sys.version,threads=config["benchmark"]["threads"]))
    write_json(out/"manifest.json",manifest)
    start=time.perf_counter()
    records=[]
    with threadpool_limits(limits=config["benchmark"]["threads"]):
        for event in config["regions"]:
            records.extend(run_event(event,out,config,manifest))
            write_json(out/"fold_records.json",records)
    manifest["experiment_seconds_including_io"]=time.perf_counter()-start
    for name,digest in manifest["input_sha256"].items():
        assert sha256_file(name)==digest,f"Frozen input changed: {name}"
    manifest["status"]="frozen_pending_verification"
    write_json(out/"manifest.json",manifest)
    from verify_one_shot_gain import verify
    write_json(out/"verification.json",verify(out))
    manifest["status"]="verified"
    write_json(out/"manifest.json",manifest)
    from summarize_one_shot_gain import summarize
    summarize(out)
    print(f"Verified one-shot experiment: {out}",flush=True)


if __name__=="__main__":
    main()
