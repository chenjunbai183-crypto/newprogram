"""OSGP with named pre-call features; no fixed width or unused proxy columns."""
import numpy as np
from .one_shot_gain import Selection, marginal_order, subset_allocate, coverage_score


def select_osgp(features, names, groups, blocks, cost, budget, seed, settings):
    x=np.asarray(features,float)
    if x.ndim!=2 or x.shape[1]!=len(names) or not np.isfinite(x).all():
        raise ValueError("Finite named features required")
    keys,gids=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    setup=np.array([cost.setup_ms[g] for g in keys])
    if len(keys)>settings["maximum_enumerated_groups"]:
        raise ValueError("OSGP group enumeration limit exceeded")
    if budget+1e-10<setup.min()+cost.row_ms:
        return Selection(np.empty(0,int),dict(status="infeasible",target_access=False),{})
    lo,center,hi=np.quantile(x,[.25,.5,.75],axis=0)
    scale=np.where(hi-lo>1e-12,hi-lo,1.)
    z=np.clip((x-center)/scale,-settings["robust_clip"],settings["robust_clip"])
    proj=np.random.default_rng(settings["projection_seed"]).normal(size=(x.shape[1],settings["projection_bits"]))
    proj/=np.linalg.norm(proj,axis=0)
    projected=z@proj
    rep=((projected>np.median(projected,axis=0)).astype(np.int64)*(1<<np.arange(settings["projection_bits"]))).sum(1)
    p=x[:,list(names).index("student_probability")]
    ood_name="student_reference_abs_z_mean" if "student_reference_abs_z_mean" in names else "source_abs_z_mean"
    ood=x[:,list(names).index(ood_name)]
    state=np.searchsorted([.2,.4,.6,.8],p,side="right")*3+np.searchsorted(np.quantile(ood,[1/3,2/3]),ood,side="right")
    _,bid=np.unique(blocks,return_inverse=True)
    _,cells,counts=np.unique(np.column_stack([gids,rep,state,bid]),axis=0,return_inverse=True,return_counts=True)
    ranked,marginal,_=marginal_order(cells,counts,seed,settings["coverage_power"])
    rows,trace=subset_allocate(ranked,marginal,gids,setup,cost.row_ms,budget,keys)
    assert cost.total(rows,groups)<=budget+1e-8
    return Selection(rows,dict(status="ok",target_access=False,feature_count=x.shape[1],
        modeled_cost_ms=cost.total(rows,groups),coverage=coverage_score(rows,cells,counts,settings["coverage_power"])),{})
