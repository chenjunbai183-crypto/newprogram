import itertools
import numpy as np
from scipy.optimize import check_grad
from src.paper_experiments import SharedCost, kcenter_profile, plan_scores
from src.paper_deferral import MildLinear, objective


def test_shared_planner_matches_exhaustive_penalized_objective():
    gains = np.array([.05, .03, -.1, .08, .02])
    groups = np.array(["a", "a", "b", "b", "b"])
    profile = dict(row_ms=.5, setup_ms={"a":1.2,"b":2.})
    cost = SharedCost(**profile)
    for alpha in [0., .25, 1., 4.]:
        calls, measured = plan_scores(gains, groups, profile, alpha)
        lam = alpha*.01/profile["row_ms"]
        achieved = gains[calls].sum()-lam*measured
        alternatives=[]
        for bits in itertools.product([False, True], repeat=len(gains)):
            rows=np.flatnonzero(bits)
            if np.any(gains[rows] <= .01):
                continue
            alternatives.append(gains[rows].sum()-lam*cost.total(rows,groups))
        np.testing.assert_allclose(achieved,max(alternatives),atol=1e-12)


def test_kcenter_is_seeded_affordable_and_infeasible_budget_is_empty():
    x=np.arange(80,dtype=float).reshape(20,4)
    groups=np.repeat(["a","b"],10)
    cost=SharedCost(1.,{"a":5.,"b":7.})
    rows,_=kcenter_profile(x,groups,cost,14.,42)
    duplicate,_=kcenter_profile(x,groups,cost,14.,42)
    np.testing.assert_array_equal(rows,duplicate)
    assert len(rows)==len(np.unique(rows)) and cost.total(rows,groups)<=14.
    rows,_=kcenter_profile(x,groups,cost,5.,42)
    assert len(rows)==0


def test_mild_analytic_gradient_and_constant_expert_preference():
    rng=np.random.default_rng(1)
    x=np.column_stack([rng.normal(size=(18,3)),np.ones(18)])
    reward=rng.uniform(.01,1,(18,2))
    rho=np.array([.7,1.3])
    theta=rng.normal(size=4)
    args=(x,reward,rho,.001)
    error=check_grad(lambda w:objective(w,*args)[0],lambda w:objective(w,*args)[1],theta)
    assert error < 1e-6
    features=np.ones((30,3))
    model=MildLinear().fit(features,np.full(30,.01),np.full(30,.5),.1)
    assert np.all(model.predict(features)<0)


def test_independent_planner_is_charged_actual_shared_cost():
    profile=dict(row_ms=1.,setup_ms={"a":10.,"b":10.})
    called,actual=plan_scores(np.array([.3,.3,.0]),np.array(["a","a","b"]),profile,1.,"independent")
    np.testing.assert_array_equal(called,[True,True,False])
    assert actual==12.


def test_proxy_ablation_preserves_remaining_initialization_and_zero_proxy_logits():
    import torch
    from src.common import seed_everything
    from src.parameter_features import ParameterAugmentedTransformer
    from src.paper_ablation import WithoutProxies,encode_bank,CachedTraining
    params=dict(depth=1,infeatures=14,timewindow=9,timefeature=3,outfeatures=16,headsize=1,
        constwidth=8,constdepth=2,mlpunits=[8],num_heads=2,ff_dim=4,includeconst=True,
        pooling="legacy_features",static_normalization="layernorm",static_preprocessing={"mode":"none"})
    seed_everything(420);reference=ParameterAugmentedTransformer(params).eval()
    seed_everything(420);model=WithoutProxies(params,True).eval()
    for name,tensor in model.state_dict().items():
        expected=reference.state_dict()[name]
        if name=="const_tower.input_layer.weight":expected=expected[:,:12]
        torch.testing.assert_close(tensor,expected,atol=0,rtol=0)
    rng=np.random.default_rng(420)
    waves=rng.normal(size=(2,3,9)).astype(np.float64)
    bank=encode_bank(model,waves,"cpu")
    raw=torch.tensor(rng.normal(size=(2,12)),dtype=torch.float32)
    with torch.no_grad():
        full=reference(torch.tensor(waves.transpose(0,2,1),dtype=torch.float32),raw,torch.zeros((2,2)))
        cached=CachedTraining(model,bank)(torch.tensor([0,1],dtype=torch.uint8),raw)
    torch.testing.assert_close(cached,full,atol=1e-6,rtol=1e-6)


def test_named_osgp_matches_original_25_feature_selector():
    from src.paper_one_shot import select_osgp
    from src.one_shot_gain import select_profile
    from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES
    rng=np.random.default_rng(420)
    x=rng.normal(size=(90,25))
    x[:,list(PARAMETER_GAIN_FEATURE_NAMES).index("student_probability")]=rng.uniform(size=90)
    groups=np.repeat(["a","b","c"],30);blocks=np.tile(["x","y","z"],30)
    cost=SharedCost(.5,{"a":2.,"b":3.,"c":4.})
    settings=dict(projection_seed=420,projection_bits=6,robust_clip=4.,coverage_power=.5,maximum_enumerated_groups=12)
    a=select_osgp(x,PARAMETER_GAIN_FEATURE_NAMES,groups,blocks,cost,20.,42,settings)
    b=select_profile(x,groups,blocks,cost,20.,42,"representative_shared",settings)
    np.testing.assert_array_equal(a.rows,b.rows)


def test_diagnostic_oracle_matches_exhaustive_budget_and_avoids_negative_gain():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"tools/analyze_paper_negatives.py"
    spec=importlib.util.spec_from_file_location("negative_diagnostic",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    gain=np.array([.4,-.3,.01,.6,.2,-.1,.05])
    groups=np.array(["a","a","a","b","b","c","c"])
    cost=SharedCost(.5,{"a":1.,"b":2.,"c":.1})
    for budget in [0.,.6,1.5,2.5,4.,10.]:
        rows=module.oracle_at_cost(gain,groups,cost,budget)
        values=[gain[np.flatnonzero(bits)].sum() for bits in itertools.product([0,1],repeat=len(gain))
                if cost.total(np.flatnonzero(bits),groups)<=budget+1e-9]
        np.testing.assert_allclose(gain[rows].sum(),max(values),atol=1e-12)
        assert (gain[rows]>0).all()
