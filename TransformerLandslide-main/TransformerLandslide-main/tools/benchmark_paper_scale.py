"""Separate real position-count measurements from synthetic waveform-count stress."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.paper_runtime import PaperRuntime
from src.paper_experiments import EVENTS,OUTPUT,SharedCost,read,write,timed
from src.gain_expert import LazyWaveformExpert
from src.one_shot_gain import select_profile
from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES


def run():
    dest=OUTPUT/"timing/scale.json"
    if dest.exists() and "--force" not in sys.argv:return
    records=[]
    for event in EVENTS:
        rt=PaperRuntime(42,event);physical=rt.physical()
        for n in [1000,5000,10000,len(rt.raw)]:
            rows=np.sort(np.random.default_rng(420).choice(len(rt.raw),n,replace=False))
            def execute():
                return rt.adapter(physical)(rows)
            _,timing=timed(execute)
            records.append(dict(kind="real_position_subset",event=event,n=n,
                groups=len(np.unique(rt.groups[rows])),teacher_ms=timing["median_ms"],timing=timing))
    rt=PaperRuntime(42,"noto",np.arange(10000));physical=rt.physical()
    rng=np.random.default_rng(420)
    for ng in [1,4,8,16,32]:
        waves=np.stack([np.asarray(rt.waves[g%len(rt.waves)]).copy() for g in range(ng)])
        waves+=rng.normal(size=waves.shape)*max(float(waves.std()),1e-8)*1e-4
        mapping=np.arange(len(rt.raw))%ng
        def execute():
            return LazyWaveformExpert(rt.expert,waves,mapping,rt.raw,batch_size=256,
                physical_parameters=physical)(np.arange(len(rt.raw)))
        _,timing=timed(execute)
        records.append(dict(kind="synthetic_distinct_waveform_stress",event="synthetic",n=len(rt.raw),groups=ng,
            teacher_ms=timing["median_ms"],timing=timing,physical_interpretation=False))
    settings=dict(projection_seed=420,projection_bits=6,robust_clip=4.,coverage_power=.5,maximum_enumerated_groups=12)
    for ng in [1,2,4,6,8,10,12,16,32]:
        n=5000;x=rng.normal(size=(n,25))
        x[:,list(PARAMETER_GAIN_FEATURE_NAMES).index("student_probability")]=rng.uniform(size=n)
        groups=(np.arange(n)%ng).astype(str);blocks=(np.arange(n)%20).astype(str)
        cost=SharedCost(.01,{str(g):20. for g in range(ng)})
        total=cost.total(np.arange(n),groups)
        start=time.perf_counter()
        try:
            selection=select_profile(x,groups,blocks,cost,.3*total,42,"representative_shared",settings)
            result=dict(status="supported",queries=len(selection.rows))
        except ValueError as exc:
            if ng<=12:raise
            result=dict(status="unsupported_group_count",message=str(exc))
        records.append(dict(kind="synthetic_OSGP_planning",n=n,groups=ng,
                            planning_ms=(time.perf_counter()-start)*1000,**result))
    write(dest,dict(records=records,threads=2,device="cpu",batch_size=256,
        stress_scope="waveforms perturbed to distinct synthetic records; no geoscientific or quality claim"))
    print("SCALE BENCHMARK COMPLETE",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):run()
