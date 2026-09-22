"""E4 removal of proxies: rebuild both signed gains and OSGP, using paired 12-input models."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
from src.paper_experiments import DATA,EVENTS,OUTPUT,SPLITS,SEEDS,SharedCost,archive,get_unit,now,plan_scores,read,sha,timed,write
from src.paper_ablation import UnassistedExpert,load_ablation,encode_bank
from src.paper_one_shot import select_osgp
from src.computation_gain import CHEAP_FEATURE_NAMES,cheap_features,observed_gain,buffered_folds
from run_paper_routing import calibrate


def run(split,event):
    folder=OUTPUT/"without_proxies"/f"split_{split}"/event
    if (folder/"receipt.json").exists():return
    folder.mkdir(parents=True,exist_ok=True)
    d=get_unit(split,event,load_expert_answers=False)
    base=OUTPUT/"ablations"/f"split_{split}"/event
    cheap=load_ablation(base/"Cheap-12/best.pt").eval().requires_grad_(False)
    teacher=load_ablation(base/"Waveform-Base/best.pt").eval().requires_grad_(False)
    pdev=archive(base/"Cheap-12/frozen_pool_predictions.npz")["probabilities"]
    ptest=archive(base/"Cheap-12/frozen_predictions.npz")["probabilities"]
    distances=pd.read_csv(DATA/event/"sample_index.csv",usecols=["station_distance_km"]).station_distance_km.to_numpy()
    scaler=cheap.modelparam["static_preprocessing"]
    features=[]
    for data,p in ((d["pool"],pdev),(d["test"],ptest)):
        features.append(cheap_features(np.asarray(d["raw"][data["row_indices"]]),p,data["xy"],data["groups"],
            distances[data["row_indices"]],scaler["center"],scaler["scale"],16))
    x,xt=features
    waves=np.load(DATA/event/"waveform_bank.npy",mmap_mode="r")
    raw=np.asarray(d["raw"][d["pool"]["row_indices"]])
    groups=d["pool"]["groups"]
    setup={}
    for g in np.unique(groups):
        _,timing=timed(lambda:encode_bank(teacher,waves[int(g):int(g)+1],"cpu"))
        setup[str(g)]=timing["median_ms"]
    adapter=UnassistedExpert(teacher,waves,groups,raw)
    positions=np.arange(min(2048,len(raw)))
    adapter(positions)
    _,headtime=timed(lambda:adapter(positions))
    profile=dict(row_ms=headtime["median_ms"]/len(positions),setup_ms=setup)
    for g in np.unique(d["test"]["groups"]):
        profile["setup_ms"].setdefault(str(g),float(np.median(list(setup.values()))))
    write(folder/"cost_profile.json",profile)
    cost=SharedCost(profile["row_ms"],profile["setup_ms"])
    total=cost.total(np.arange(len(x)),groups)
    specs=[("OSGP",b,s) for b in [.2,.3,.4,.6] for s in SEEDS]+[("Full",1.,420)]
    for method,budget,seed in specs:
        dest=folder/method/f"b{round(budget*100):03d}"/f"s{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        before=time.perf_counter()
        q=np.arange(len(x)) if method=="Full" else select_osgp(x,CHEAP_FEATURE_NAMES,groups,d["pool"]["blocks"],cost,budget*total,seed,d["selection"]).rows
        np.savez_compressed(dest/"query.npz",positions=q,row_indices=d["pool"]["row_indices"][q])
        write(dest/"query_receipt.json",dict(method=method,budget=budget,seed=seed,queried_n=len(q),
            selection_ms=(time.perf_counter()-before)*1000,actual_profile_fraction=cost.total(q,groups)/total,
            frozen_utc=now(),expert_answers_accessed=False))
    write(folder/"queries_frozen.json",dict(created_utc=now(),specs=specs,features=len(CHEAP_FEATURE_NAMES)))
    edevelopment=archive(base/"Waveform-Base/frozen_pool_predictions.npz")["probabilities"]
    d["pool_student"],d["pool_expert"],d["profile"]=pdev,edevelopment,profile
    np.savez_compressed(folder/"inputs.npz",features=x,test_features=xt,test_cheap=ptest,pool_cheap=pdev,
                        feature_names=np.array(CHEAP_FEATURE_NAMES),test_rows=d["test"]["row_indices"])
    folds=list(buffered_folds(d["pool"]["blocks"],d["pool"]["xy"],4,1000.,10000.))
    records=[]
    for method,budget,seed in specs:
        dest=folder/method/f"b{round(budget*100):03d}"/f"s{seed}"
        q=archive(dest/"query.npz")["positions"]
        target=observed_gain(d["pool_y"][q],pdev[q],edevelopment[q])
        feasible=len(np.unique(d["pool_y"][q]))==2 and all(np.isin(q,tr).sum()>=8 for tr,_ in folds)
        if feasible:
            oof=np.empty(len(x));start=time.perf_counter()
            for tr,va in folds:
                mask=np.isin(q,tr)
                model=ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q[mask]],target[mask])
                oof[va]=model.predict(x[va])
            candidates,chosen=calibrate(oof,d,q)
            calibration_ms=(time.perf_counter()-start)*1000
            model=ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q],target)
            joblib.dump(model,dest/"gain_model.joblib")
            score=model.predict(xt)
            called,cost_ms=plan_scores(score,d["test"]["groups"],profile,chosen["alpha"]) if chosen["kind"]!="student" else (np.zeros(len(xt),bool),0.)
        else:
            chosen=dict(id="student",kind="student",alpha=None);candidates=[];calibration_ms=0.
            called,cost_ms,score=np.zeros(len(xt),bool),0.,np.zeros(len(xt))
        np.savez_compressed(dest/"plan.npz",row_indices=d["test"]["row_indices"],called=called,scores=score)
        write(dest/"calibration.json",dict(selected=chosen,candidates=candidates,calibration_ms=calibration_ms,
              extra_queries=0,final_labels_accessed=False))
        records.append(dict(**read(dest/"query_receipt.json"),path=str(dest),called_n=int(called.sum()),
            cost_ms=cost_ms,alpha=chosen["alpha"],plan_sha256=sha(dest/"plan.npz")))
    write(folder/"receipt.json",dict(event=event,split=split,records=records,final_labels_accessed=False,
        feature_count=23,proxy_inputs=0,inverter_loaded=False,cost_profile="new measured 12-input expert",
        scope="predeclared E4 removal arm; original three-module results remain separately reported"))
    print(f"NO-PROXY FROZEN {split} {event}: {len(records)} settings",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for split in SPLITS:
            for event in EVENTS:run(split,event)
