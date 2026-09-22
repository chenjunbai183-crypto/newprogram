"""Real cache-aware execution, full available-grid export, and construction costs.

Run after training jobs finish. Model-loading is recorded separately. Cold
means fresh waveform cache, not a flushed operating-system disk cache.
"""
import argparse
import hashlib
from pathlib import Path
import platform
import sys
import time
import warnings
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
from src.paper_experiments import (DATA,EVENTS,OUTPUT,SPLITS,SharedCost,archive,get_unit,
    now,plan_scores,read,sha,timed,write)
from src.paper_runtime import PaperRuntime
from src.one_shot_gain import select_profile
from src.computation_gain import buffered_folds,observed_gain
from src.paper_experiments import kcenter_profile
from run_paper_routing import trial_path,calibrate
from run_paper_baselines import predict_tree
warnings.filterwarnings("ignore",message="X does not have valid feature names",category=UserWarning)


def selected_executor(rt, physical, rows):
    adapter=rt.adapter(physical)
    p=adapter(rows)
    return p,dict(groups=adapter.encoded_groups,rows=len(adapter.predicted_rows),
                   encoding_ms=adapter.encoding_ms,row_ms=adapter.row_ms)


def final_curves(split,event):
    folder=OUTPUT/"timing"/f"split_{split}"/event
    if (folder/"final_execution.json").exists():return
    folder.mkdir(parents=True,exist_ok=True)
    d=get_unit(split,event,load_expert_answers=False)
    before=time.perf_counter()
    rt=PaperRuntime(split,event,d["test"]["row_indices"])
    startup_ms=(time.perf_counter()-before)*1000
    physical,inverse_t=timed(rt.physical)
    cheap,cheap_t=timed(lambda:rt.cheap(physical))
    features,feature_t=timed(lambda:rt.features(physical,cheap))
    np.testing.assert_allclose(cheap,d["test"]["student"],atol=3e-6,rtol=2e-5)
    np.testing.assert_allclose(features,d["test"]["features"],atol=2e-4,rtol=2e-4)
    full=archive(d["final_dir"]/"full_expert_output.npz")["probabilities"]
    poolmask={}
    jobs=[]
    for r in read(OUTPUT/"routing"/f"split_{split}"/event/"receipt.json")["records"]:
        plans=archive(Path(r["path"])/"pre_call_plans.npz")
        for point,called in plans.items():
            if point in ("row_indices","scores"):continue
            jobs.append(dict(method=r["method"],seed=r["seed"],point=point,called=called))
    for method in ("representative_shared","random","spatial_random","kcenter","full"):
        for budget in ([1.] if method=="full" else [.2,.3,.4,.6]):
            path=trial_path(split,event,method,budget,420 if method=="full" else 42)
            jobs.append(dict(method=method,seed=420 if method=="full" else 42,point=f"b{round(budget*100)}",
                             called=archive(path/"pre_call_plan.npz")["called"]))
    results=[]
    for job in jobs:
        called=job.pop("called")
        key=hashlib.sha256(called.tobytes()).hexdigest()
        positions=np.flatnonzero(called)
        if key not in poolmask:
            if len(positions):
                (p,parts),timing=timed(lambda:selected_executor(rt,physical,positions))
                np.testing.assert_allclose(p,full[positions],atol=3e-6,rtol=2e-5)
                warm=rt.adapter(physical)
                warm(positions)
                _,warm_t=timed(lambda:warm(positions),warmup=0)
            else:
                parts=dict(groups=[],rows=0,encoding_ms=0.,row_ms=0.)
                timing=dict(median_ms=0.,minimum_ms=0.,maximum_ms=0.,samples_ms=[0.,0.,0.])
                warm_t=timing
            poolmask[key]=dict(cold=timing,warm=warm_t,parts=parts)
        results.append(dict(**job,mask_sha256=key,call_rate=float(called.mean()),called_n=int(called.sum()),
                            activated_groups=int(len(np.unique(rt.groups[called]))),**poolmask[key]))
    write(folder/"final_execution.json",dict(event=event,split=split,created_utc=now(),
        startup_ms=startup_ms,inverse=inverse_t,cheap=cheap_t,features=feature_t,
        unique_call_sets=len(poolmask),records=results,all_live_outputs_match_frozen_expert=True,
        model_loading_excluded_from_component_times=True,device="cpu",threads=2,batch_size=256))
    print(f"TIMING {split} {event}: {len(poolmask)} distinct actual call sets",flush=True)


def export_grid(rt, probabilities, path):
    """GeoTIFF only at observed 100 m cell identities; missing cells stay NoData."""
    import rasterio
    from rasterio.transform import from_origin
    parts=rt.index.unit_id.str.rsplit("_",n=2,expand=True)
    gx,gy=parts[1].astype(int).to_numpy(),parts[2].astype(int).to_numpy()
    # Unit identity, projected cell center, and CRS must agree before rasterizing.
    np.testing.assert_allclose(rt.xy[:,0],(gx+.5)*100.,atol=.2,rtol=0)
    np.testing.assert_allclose(rt.xy[:,1],(gy+.5)*100.,atol=.2,rtol=0)
    array=np.full((gy.max()-gy.min()+1,gx.max()-gx.min()+1),-9999.,np.float32)
    rr,cc=gy.max()-gy,gx-gx.min()
    assert len(np.unique(np.column_stack([rr,cc]),axis=0))==len(rr)
    array[rr,cc]=probabilities
    with rasterio.open(path,"w",driver="GTiff",height=array.shape[0],width=array.shape[1],count=1,
        dtype="float32",crs=rt.crs,transform=from_origin(gx.min()*100.,(gy.max()+1)*100.,100.,100.),
        nodata=-9999.,compress="deflate",tiled=True) as ds:
        ds.write(array,1)
        ds.update_tags(scope="available sampled/labeled dataset cells only; not a complete regional valid-area mask")


def full_grid(split,event):
    folder=OUTPUT/"maps"/f"split_{split}"/event
    if (folder/"timing.json").exists():return
    folder.mkdir(parents=True,exist_ok=True)
    before=time.perf_counter();rt=PaperRuntime(split,event);startup=(time.perf_counter()-before)*1000
    d=get_unit(split,event,load_expert_answers=False)
    methods=["LightGBM-12","LightGBM-14","CatBoost-12","CatBoost-14","Cheap-14","GPET-all","SCGR-Full","Full-OSGP30"]
    results=[]
    for method in methods:
        tree=joblib.load(OUTPUT/"external"/f"split_{split}"/event/method/"model.joblib") if method.startswith(("LightGBM","CatBoost")) else None
        router=None
        if method in ("SCGR-Full","Full-OSGP30"):
            trial=trial_path(split,event,"full" if method=="SCGR-Full" else "representative_shared",1. if method=="SCGR-Full" else .3,420 if method=="SCGR-Full" else 42)
            router=joblib.load(trial/"gain_model.joblib")
            policy=read(trial/"calibration.json")["selected"]
        samples=[]
        for repeat in range(4):
            start=time.perf_counter();rt.read_inputs();input_ms=(time.perf_counter()-start)*1000
            parts=dict(input_ms=input_ms,inverse_ms=0.,cheap_ms=0.,routing_ms=0.,expert_ms=0.,output_ms=0.)
            physical=None;called=np.zeros(len(rt.raw),bool)
            if not method.endswith("-12"):
                start=time.perf_counter();physical=rt.physical();parts["inverse_ms"]=(time.perf_counter()-start)*1000
            if tree is not None:
                start=time.perf_counter();x=rt.raw if physical is None else np.column_stack([rt.raw,physical])
                p=predict_tree(tree,x);parts["cheap_ms"]=(time.perf_counter()-start)*1000
            elif method=="GPET-all":
                called[:]=True
                start=time.perf_counter();p,_=selected_executor(rt,physical,np.arange(len(rt.raw)));parts["expert_ms"]=(time.perf_counter()-start)*1000
            else:
                start=time.perf_counter();p=rt.cheap(physical);parts["cheap_ms"]=(time.perf_counter()-start)*1000
                if router is not None:
                    start=time.perf_counter();features=rt.features(physical,p);scores=router.predict(features)
                    if policy["kind"]!="student":called,_=plan_scores(scores,rt.groups,d["profile"],policy["alpha"])
                    parts["routing_ms"]=(time.perf_counter()-start)*1000
                    start=time.perf_counter()
                    if called.any():p[called]=selected_executor(rt,physical,np.flatnonzero(called))[0]
                    parts["expert_ms"]=(time.perf_counter()-start)*1000
            start=time.perf_counter();export_grid(rt,p,folder/f"{method}.tif");parts["output_ms"]=(time.perf_counter()-start)*1000
            parts["total_ms"]=sum(parts.values())
            if repeat:samples.append(parts)
        np.savez_compressed(folder/f"{method}.npz",row_indices=rt.rows,probabilities=p,called=called)
        results.append(dict(method=method,n=len(rt.raw),groups=len(np.unique(rt.groups)),
            call_rate=float(called.mean()),activated_groups=len(np.unique(rt.groups[called])),
            median={key:float(np.median([s[key] for s in samples])) for key in samples[0]},samples=samples))
    write(folder/"timing.json",dict(event=event,split=split,results=results,startup_ms=startup,
        cpu=platform.processor(),platform=platform.platform(),torch_version=torch.__version__,threads=2,batch_size=256,
        device="cpu",warmup=1,repeats=3,cold_waveform_cache=True,os_page_cache="not flushed",
        model_loading="one-time, reported separately; 12-feature tree needs neither inverter nor teacher",
        map_scope="all available dataset cells only; training/gain/evaluation roles mixed, do not score as held-out",
        raster_resolution_m=100,crs=rt.crs,complete_regional_mask_available=False))
    print(f"AVAILABLE GRID {split} {event}: {len(rt.raw)} cells, {len(methods)} models",flush=True)


def builds(split,event):
    dest=OUTPUT/"timing"/f"split_{split}"/event/"construction.json"
    if dest.exists():return
    d=get_unit(split,event)
    rt=PaperRuntime(split,event,d["pool"]["row_indices"])
    x,groups,blocks=d["pool"]["features"],d["pool"]["groups"],d["pool"]["blocks"]
    physical=d["pool"]["physical_parameters"]
    cost=SharedCost(d["profile"]["row_ms"],d["profile"]["setup_ms"])
    total=cost.total(np.arange(len(x)),groups)
    records=[]
    folds=list(buffered_folds(blocks,d["pool"]["xy"],4,1000.,10000.))
    for method in ("full","representative_shared","random","spatial_random","kcenter"):
        for budget in ([1.] if method=="full" else [.2,.3,.4,.6]):
            seed=420 if method=="full" else 42
            trial=trial_path(split,event,method,budget,seed)
            expected=archive(trial/"query.npz")["positions"]
            def select():
                if method=="kcenter":return kcenter_profile(x,groups,cost,budget*total,seed)[0]
                return select_profile(x,groups,blocks,cost,budget*total,seed,method,d["selection"]).rows
            q,selection_t=timed(select)
            np.testing.assert_array_equal(q,expected)
            if not len(q):
                records.append(dict(method=method,budget=budget,seed=seed,build_ms=selection_t["median_ms"],status="no_query_fallback"));continue
            (p,parts),expert_t=timed(lambda:selected_executor(rt,physical,q))
            np.testing.assert_allclose(p,d["pool_expert"][q],atol=3e-6,rtol=2e-5)
            target=observed_gain(d["pool_y"][q],d["pool_student"][q],d["pool_expert"][q])
            _,fit_t=timed(lambda:ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q],target))
            begin=time.perf_counter()
            if all(np.isin(q,tr).sum()>=8 for tr,_ in folds) and len(np.unique(d["pool_y"][q]))==2:
                oof=np.empty(len(x))
                for tr,va in folds:
                    mask=np.isin(q,tr)
                    model=ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q[mask]],target[mask])
                    oof[va]=model.predict(x[va])
                _,chosen=calibrate(oof,d,q)
                assert chosen["id"]==read(trial/"calibration.json")["selected"]["id"]
                calibration_ms=(time.perf_counter()-begin)*1000
            else:calibration_ms=0.
            records.append(dict(method=method,budget=budget,seed=seed,selection=selection_t,expert=expert_t,fit=fit_t,
                calibration_ms=calibration_ms,calibration_repeats=1,extra_queries_for_calibration=0,
                build_ms=selection_t["median_ms"]+expert_t["median_ms"]+fit_t["median_ms"]+calibration_ms))
    write(dest,dict(event=event,split=split,records=records,scope="incremental routing only; base training and cheap development features separate"))
    print(f"CONSTRUCTION {split} {event}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("final","maps","build","all"),default="all")
    p.add_argument("--split",type=int,choices=SPLITS)
    p.add_argument("--event",choices=EVENTS)
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for split in ([a.split] if a.split else SPLITS):
            for event in ([a.event] if a.event else EVENTS):
                if a.stage in ("all","final"):final_curves(split,event)
                if a.stage in ("all","build"):builds(split,event)
                if a.stage in ("all","maps") and split==42:full_grid(split,event)


if __name__=="__main__":main()
