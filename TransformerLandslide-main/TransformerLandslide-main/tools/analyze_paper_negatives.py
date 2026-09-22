"""Post-hoc diagnostics; never select a deployable model with final labels.

Oracles and full-pool counterfactual calibration below are diagnostic upper
bounds only. They do not replace any previously frozen paper policy.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
sys.path.insert(0,str(ROOT.parents[1]/"MLP-PINN"))
import joblib
import numpy as np
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.metrics import r2_score
import torch
from threadpoolctl import threadpool_limits
from src.paper_experiments import DATA, EVENTS, OUTPUT, SPLITS, SharedCost, archive, get_unit, quality, read, write, plan_scores
from src.paper_ablation import load_ablation, encode_bank
from src.computation_gain import buffered_folds
from src.one_shot_gain import subset_allocate
from src.calibrated_mean_routing import choose_operating_point
from report_paper_results import save_table
from run_paper_ablations import predict
from mlp_pinn.inversion import _calibration_logits


def regression(gain, scores):
    gain, scores = np.asarray(gain, float), np.asarray(scores, float)
    rho = float(spearmanr(gain, scores).statistic) if np.std(scores) > 0 and np.std(gain) > 0 else np.nan
    return dict(mean_gain=gain.mean(), mean_score=scores.mean(),
                bias=(scores-gain).mean(), rmse=np.sqrt(np.mean((scores-gain)**2)),
                r2=r2_score(gain, scores), spearman=rho, positive_fraction=np.mean(gain>0))


def oracle_at_cost(gain, groups, cost, budget):
    positive = np.flatnonzero(gain>0)
    if not len(positive) or budget <= 0:
        return np.empty(0, int)
    keys, inv = np.unique(groups[positive].astype(str), return_inverse=True)
    gids = np.zeros(len(groups), int)
    gids[positive] = inv
    ranked = positive[np.lexsort((positive, -gain[positive]))]
    chosen, _ = subset_allocate(ranked, gain, gids,
        np.array([cost.setup_ms[k] for k in keys]), cost.row_ms, budget, keys)
    assert cost.total(chosen, groups) <= budget + 1e-7
    return chosen


def main():
    stages, shifts, regressions, decisions, groups_table, profiles, calibrations, relevance, physics, reduced, wave_bounds = [], [], [], [], [], [], [], [], [], [], []
    for split in SPLITS:
        for event in EVENTS:
            d=get_unit(split,event)
            ref=archive(d["final_dir"]/"final_labels_for_scoring.npz")
            y=ref["labels"].astype(float)
            # A deterministic waveform-only f(w) must tie all locations sharing
            # one exact waveform record. Ordering groups by hindsight prevalence
            # maximizes AUC; that prevalence also minimizes squared error within
            # each group. This is an empirical oracle, never a trained baseline.
            waveform_oracle=np.empty(len(y),float)
            for group in np.unique(d["test"]["groups"]):
                mask=d["test"]["groups"]==group
                waveform_oracle[mask]=y[mask].mean()
            wave_bounds.append(dict(event=event,split=split,
                waveform_records=len(np.unique(d["test"]["groups"])),
                final_labels_used=True,scope="hindsight bound for deterministic waveform-only tied predictions; F1 is not an F1 upper bound",
                **quality(y,waveform_oracle)))
            pc=d["test"]["student"].astype(float)
            pe=archive(d["final_dir"]/"full_expert_output.npz")["probabilities"].astype(float)
            gain=(y-pc)**2-(y-pe)**2
            gp=(d["pool_y"]-d["pool_student"])**2-(d["pool_y"]-d["pool_expert"])**2
            cost=SharedCost(d["profile"]["row_ms"],d["profile"]["setup_ms"])
            fullcost=cost.total(np.arange(len(y)),d["test"]["groups"])
            opt=d["rowsets"]["classifier_optimization"]
            selected=d["selected"]["row_indices"]
            lookup={int(r):i for i,r in enumerate(selected)}
            pos=lambda rows: np.array([lookup[int(r)] for r in rows])
            stage_data={
                "optimization":(opt,d["selected"]["labels"][pos(opt)]),
                "random_validation":(d["rowsets"]["classifier_selection"],d["selected"]["labels"][pos(d["rowsets"]["classifier_selection"])]),
                "spatial_development":(d["pool"]["row_indices"],d["pool_y"]),
                "final":(d["test"]["row_indices"],y)}
            # Re-evaluate frozen 12-input models on DB only to measure generalization gaps.
            mapping=np.load(DATA/event/"waveform_index.npy",mmap_mode="r")
            waves=np.load(DATA/event/"waveform_bank.npy",mmap_mode="r")
            for name,arm in (("Cheap-14","student"),("GPET-all","expert"),("Cheap-12",None),("Waveform-Base",None)):
                if arm:
                    folder=d["base"]/f"base_{arm}/runs"/event
                    h=read(folder/"history.json")
                    epoch=int(np.argmin(h["val_loss"]))
                else:
                    folder=OUTPUT/"ablations"/f"split_{split}"/event/name
                    h=read(folder/"history.json")
                    epoch=read(folder/"receipt.json")["best_epoch"]-1
                    model=load_ablation(folder/"best.pt")
                    bank=encode_bank(model,waves,"cpu") if model.waveform else None
                for stage,(rows,labels) in stage_data.items():
                    if arm:
                        old={"optimization":"classifier_optimization_predictions", "random_validation":"classifier_selection_predictions", "spatial_development":"spatial_evaluation_predictions"}
                        p=(pc if arm=="student" else pe) if stage=="final" else archive(folder/f"{old[stage]}.npz")["probabilities"]
                    elif stage in ("final","spatial_development"):
                        f="frozen_predictions" if stage=="final" else "frozen_pool_predictions"
                        p=archive(folder/f"{f}.npz")["probabilities"]
                    else:
                        p=predict(model,bank,mapping[rows],np.asarray(d["raw"][rows]),"cpu")
                    stages.append(dict(event=event,split=split,model=name,stage=stage,best_epoch=epoch+1,
                        prevalence=float(np.mean(labels)),predicted_mean=float(np.mean(p)),
                        bce=float(np.mean(-labels*np.log(np.clip(p,1e-7,1-1e-7))-(1-labels)*np.log(np.clip(1-p,1e-7,1-1e-7)))),**quality(labels,p)))
            # Compare shift to the original classifier optimization distribution.
            optphysical=d["physical"][pos(opt)]
            basex=np.column_stack([np.asarray(d["raw"][opt]),optphysical])
            names=[f"static_{i}" for i in range(12)]+["phi_rad","c_over_t"]
            for stage,(rows,labels) in stage_data.items():
                physical=d["test"]["physical_parameters"] if stage=="final" else d["physical"][pos(rows)]
                x=np.column_stack([np.asarray(d["raw"][rows]),physical])
                inverse_config=read(d["expert_dir"]/"protocol.json")["inverse_settings"]["training"]
                logits,health=_calibration_logits(torch.tensor(physical,dtype=torch.float32),
                    torch.tensor(x[:,4],dtype=torch.float32),torch.tensor(x[:,7],dtype=torch.float32),
                    pga_scale=inverse_config["pga_scale"],return_diagnostics=True)
                physics.append(dict(event=event,split=split,stage=stage,
                    proxy_correlation=float(np.corrcoef(physical.T)[0,1]),
                    positive_weight=inverse_config["positive_weight"],
                    **{k:float(v.float().mean()) for k,v in health.items()},
                    **quality(labels,logits.sigmoid().flatten().numpy())))
                for j,name in enumerate(names):
                    a,b=basex[:,j],x[:,j]
                    sd=max(float(a.std()),1e-9)
                    lo,hi=np.quantile(a,[.01,.99])
                    shifts.append(dict(event=event,split=split,stage=stage,feature=name,n=len(b),
                        mean=float(b.mean()),sd=float(b.std()),shift_sd=float((b.mean()-a.mean())/sd),
                        wasserstein_sd=float(wasserstein_distance(a,b)/sd),
                        outside_opt_01_99=float(np.mean((b<lo)|(b>hi))),
                        outside_3sd=float(np.mean(np.abs((b-a.mean())/sd)>3)),
                        auc_proxy=float(quality(labels,(b-b.min())/max(float(np.ptp(b)),1e-9))["auc"])))
            fullfolder=OUTPUT/"profiling"/f"split_{split}"/event/"full/b100/s420"
            fullplan=archive(fullfolder/"pre_call_plan.npz")
            oof=archive(fullfolder/"spatial_oof.npz")["scores"]
            for region,gg,score in (("development_oof",gp,oof),("final",gain,fullplan["scores"])):
                regressions.append(dict(event=event,split=split,method="SCGR-Full",region=region,**regression(gg,score)))
            fitted=joblib.load(fullfolder/"gain_model.joblib")
            for name,importance in zip(d["pool"]["feature_names"],fitted.feature_importances_):
                relevance.append(dict(event=event,split=split,feature=str(name),importance=float(importance)))
            for path in (OUTPUT/"profiling"/f"split_{split}"/event).glob("*/*/*/receipt.json"):
                r=read(path);p=archive(path.parent/"pre_call_plan.npz")
                q=archive(path.parent/"query.npz")["positions"]
                qgroups=np.unique(d["pool"]["groups"][q])
                supported=np.isin(d["test"]["groups"],qgroups)
                called=p["called"]
                positive=np.maximum(gain,0)
                mask=np.zeros(len(gp),bool);mask[q]=True
                folds=list(buffered_folds(d["pool"]["blocks"],d["pool"]["xy"],4,1000.,10000.))
                profiles.append(dict(event=event,split=split,method=r["method"],budget=r["budget"],seed=r["seed"],
                    queried_n=len(q),pool_n=len(gp),queried_row_fraction=len(q)/len(gp),
                    queried_groups=len(qgroups),pool_groups=len(np.unique(d["pool"]["groups"])),
                    queried_blocks=len(np.unique(d["pool"]["blocks"][q])),
                    min_validation_queries=min(int(mask[v].sum()) for _,v in folds),
                    gain_query_mean=float(gp[q].mean()) if len(q) else np.nan,gain_pool_mean=float(gp.mean()),
                    positive_rate_query=float(d["pool_y"][q].mean()) if len(q) else np.nan,
                    positive_rate_pool=float(d["pool_y"].mean()),
                    test_group_support=float(supported.mean()),positive_gain_group_support=float(positive[supported].sum()/positive.sum()) if positive.sum() else np.nan,
                    unsupported_called_fraction=float((called&~supported).sum()/max(1,called.sum())),
                    query_gain_bias=float(gp[q].mean()-gp.mean()) if len(q) else np.nan))
                if r["method"] not in ("full","representative_shared") or r["budget"] not in (.3,1.):continue
                method="SCGR-Full" if r["method"]=="full" else "OSGP30"
                price=cost.total(np.flatnonzero(called),d["test"]["groups"])
                oracle=oracle_at_cost(gain,d["test"]["groups"],cost,price)
                improvement=float(gain[called].sum()/len(y))
                oracle_improvement=float(gain[oracle].sum()/len(y))
                assert improvement<=oracle_improvement+1e-6
                good=float(np.maximum(gain[called],0).sum()/len(y))
                bad=float(np.maximum(-gain[called],0).sum()/len(y))
                np.testing.assert_allclose(good-bad,improvement,atol=1e-10)
                decisions.append(dict(event=event,split=split,method=method,seed=r["seed"],
                    called_fraction=called.mean(),cost_fraction=price/fullcost,actual_brier_gain=improvement,
                    captured_positive_gain=good,incurred_negative_gain=bad,
                    missed_positive_gain=float(positive[~called].sum()/len(y)),
                    harmful_among_called=float(np.mean(gain[called]<0)) if called.any() else np.nan,
                    oracle_same_cost_gain=oracle_improvement,
                    oracle_fraction=improvement/oracle_improvement if oracle_improvement else np.nan,
                    all_teacher_brier_gain=float(gain.mean()),score_r2=r2_score(gain,p["scores"]),
                    score_spearman=float(spearmanr(gain,p["scores"]).statistic)))
                if method=="OSGP30":
                    regressions.append(dict(event=event,split=split,method=method,seed=r["seed"],region="final",**regression(gain,p["scores"])))
                # Existing policy evaluated on Q and on all DG: the latter uses
                # budget-external labels/answers and is a diagnostic, never a policy.
                cal=read(path.parent/"calibration.json")
                score=archive(path.parent/"spatial_oof.npz")["scores"]
                counter=[]
                for candidate in cal["candidates"]:
                    choose=np.zeros(len(gp),bool) if candidate["kind"]=="student" else plan_scores(score,d["pool"]["groups"],d["profile"],candidate["alpha"])[0]
                    pred=np.where(choose,d["pool_expert"],d["pool_student"])
                    out=dict(candidate,**quality(d["pool_y"],pred));counter.append(out)
                    calibrations.append(dict(event=event,split=split,method=method,seed=r["seed"],
                        point=candidate["id"],chosen=candidate["id"]==cal["selected"]["id"],
                        query_brier=candidate["brier"],pool_brier=out["brier"],query_auc=candidate["auc"],pool_auc=out["auc"],
                        query_gain=float((gp[q]*choose[q]).mean()),pool_gain=float((gp*choose).mean())))
                if counter:
                    full_choice=choose_operating_point(counter)["chosen_id"]
                    for c in calibrations:
                        if (c["event"],c["split"],c["method"],c["seed"])==(event,split,method,r["seed"]):
                            c["full_pool_diagnostic_choice"]=full_choice
                if r["seed"] not in (42,420):continue
                for group in np.unique(np.r_[d["pool"]["groups"],d["test"]["groups"]]):
                    a=d["pool"]["groups"]==group;b=d["test"]["groups"]==group
                    groups_table.append(dict(event=event,split=split,method=method,group=str(group),
                        queried_n=int((d["pool"]["groups"][q]==group).sum()),development_n=int(a.sum()),final_n=int(b.sum()),
                        development_prevalence=float(d["pool_y"][a].mean()) if a.any() else np.nan,
                        final_prevalence=float(y[b].mean()) if b.any() else np.nan,
                        development_gain=float(gp[a].mean()) if a.any() else np.nan,
                        final_gain=float(gain[b].mean()) if b.any() else np.nan,
                        final_predicted_gain=float(p["scores"][b].mean()) if b.any() else np.nan,
                        call_rate=float(called[b].mean()) if b.any() else np.nan))
            compact=OUTPUT/"without_proxies"/f"split_{split}"/event
            inp=archive(compact/"inputs.npz")
            teacher=archive(OUTPUT/"ablations"/f"split_{split}"/event/"Waveform-Base/frozen_predictions.npz")["probabilities"]
            gg=(y-inp["test_cheap"])**2-(y-teacher)**2
            cp=read(compact/"cost_profile.json");cc=SharedCost(cp["row_ms"],cp["setup_ms"])
            for rr in read(compact/"receipt.json")["records"]:
                if rr["budget"] not in (.3,1.):continue
                plan=archive(Path(rr["path"])/"plan.npz");called=plan["called"]
                price=cc.total(np.flatnonzero(called),d["test"]["groups"])
                oracle=oracle_at_cost(gg,d["test"]["groups"],cc,price)
                reduced.append(dict(event=event,split=split,method=rr["method"],budget=rr["budget"],seed=rr["seed"],
                    call_rate=float(called.mean()),actual_brier_gain=float(gg[called].sum()/len(gg)),
                    oracle_same_cost_gain=float(gg[oracle].sum()/len(gg)),
                    all_teacher_gain=float(gg.mean()),**regression(gg,plan["scores"])))
            print(f"DIAGNOSED {split} {event}",flush=True)
    for name,records in (("D1_learning_stages",stages),("D2_feature_shift",shifts),("D3_gain_regression",regressions),
        ("D4_gain_decomposition",decisions),("D5_query_coverage",profiles),("D6_calibration_bias",calibrations),
        ("D7_group_transfer",groups_table),("D8_router_feature_importance",relevance),("D9_inverse_physics",physics),
        ("D10_no_proxy_gain_routing",reduced),("D11_waveform_only_hindsight_bound",wave_bounds)):
        save_table(name,records)
    write(OUTPUT/"negative_diagnostics.json",dict(status="complete",diagnostic_only=True,
        final_labels_used_for_oracles=True,deployable_policies_changed=False,
        oracle_warning="Hindsight signed Brier upper bound with observed labels; not achievable generalization performance",
        original_final_probabilities_reused=True))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
