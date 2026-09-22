"""Independently recompute gain-routing artifacts, costs, metrics and geography."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset_bundle import sha256_file
from src.cross_event import write_json, utc_now


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def loss(y,p,kind):
    if kind=='brier':
        return np.square(y-p)
    p=np.clip(p,1e-7,1-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def check_folds(audit,blocks,xy,fold_id=None):
    visited=[]
    for fold in audit['folds']:
        train,test=np.array(fold['train_rows']),np.array(fold['test_rows'])
        assert not (set(train)&set(test))
        assert not (set(blocks[train])&set(blocks[test]))
        assert sorted(set(blocks[train]))==fold['train_blocks']
        assert sorted(set(blocks[test]))==fold['test_blocks']
        for cell in np.unique(np.floor(xy[test]/10000),axis=0):
            delta=np.maximum(np.maximum(cell*10000-xy[train],xy[train]-(cell+1)*10000),0)
            assert (np.linalg.norm(delta,axis=1)>fold['buffer_m']).all()
        if fold_id is not None:
            np.testing.assert_array_equal(fold_id[test],fold['fold'])
        visited.extend(test.tolist())
    assert sorted(visited)==list(range(len(blocks)))


def verify(output):
    out=Path(output).resolve()
    protocol=read(out/'protocol.json')
    config=protocol['config']
    assert read(out/'status.json')['state']=='complete'
    for path,digest in protocol['input_sha256'].items():
        assert sha256_file(path)==digest, path
    metrics=pd.read_csv(out/'metrics.csv')
    events={}
    count=0
    for event in config['regions']:
        with np.load(out/f'{event}_cheap.npz',allow_pickle=False) as a:
            cheap={k:a[k] for k in a.files}
        with np.load(out/f'{event}_evaluation.npz',allow_pickle=False) as a:
            evaluation={k:a[k] for k in a.files}
        split=pd.read_csv(out/'splits'/f'{event}.csv')
        dev=split[split.original_partition=='development'].reset_index(drop=True)
        np.testing.assert_array_equal(cheap['row_indices'],dev.array_row_index)
        np.testing.assert_array_equal(cheap['sample_ids'],dev.sample_id)
        ev,pool=cheap['evaluation'],cheap['pool']
        np.testing.assert_array_equal(ev,np.flatnonzero(dev.partition.eq('internal_validation')))
        np.testing.assert_array_equal(pool,np.flatnonzero(dev.partition.eq('adaptation_pool')))
        assert not (set(cheap['blocks'][ev])&set(cheap['blocks'][pool]))
        separation=float(cKDTree(cheap['xy'][ev]).query(cheap['xy'][pool])[0].min())
        assert separation>config['buffer_m']
        assert set(cheap['row_indices']).isdisjoint(split.loc[split.partition=='final_holdout','array_row_index'])
        np.testing.assert_array_equal(evaluation['sample_ids'],cheap['sample_ids'][ev])
        np.testing.assert_array_equal(evaluation['row_indices'],cheap['row_indices'][ev])
        np.testing.assert_array_equal(evaluation['student'],cheap['student'][ev])
        y,p,e=evaluation['labels'],evaluation['student'],evaluation['expert']
        w=config['expert_weight']
        after=(1-w)*p+w*e
        gain=loss(y,p,config['loss'])-loss(y,after,config['loss'])
        np.testing.assert_allclose(evaluation['observed_gain'],gain,atol=1e-14)
        profile=read(out/f'{event}_cost.json')
        setup,row_cost=profile['setup_ms'],profile['row_ms']
        groups=evaluation['groups'].astype(str)
        full=len(y)*row_cost+sum(setup[g] for g in set(groups))
        fitting_union=[]
        for budget in config['label_budgets']:
            for seed in config['seeds']:
                folder=out/'fits'/event/f'n{budget}_s{seed}'
                with np.load(folder/'training.npz',allow_pickle=False) as a:
                    training={k:a[k] for k in a.files}
                positions=training['positions']
                np.testing.assert_array_equal(positions,np.random.default_rng(seed).permutation(pool)[:budget])
                assert len(positions)==budget and set(positions)<=set(pool)
                assert not (set(positions)&set(ev))
                np.testing.assert_array_equal(training['sample_ids'],cheap['sample_ids'][positions])
                tg=loss(training['labels'],training['student'],config['loss'])-loss(training['labels'],
                    (1-w)*training['student']+w*training['expert'],config['loss'])
                np.testing.assert_allclose(training['gain'],tg,atol=1e-14)
                audit=read(folder/'local_audit.json')
                check_folds(audit,cheap['blocks'][positions],cheap['xy'][positions],training['fold_id'])
                residual=training['oof_prediction']-tg
                blockmeans=[residual[cheap['blocks'][positions]==block].mean() for block in np.unique(cheap['blocks'][positions])]
                guard=max(0.,float(np.quantile(blockmeans,config['regressor']['guard_quantile'])))
                np.testing.assert_allclose(guard,audit['summary']['guard_penalty'],atol=1e-14)
                transfer=read(folder/'transfer_audit.json')
                assert transfer['prior_event']!=event
                check_folds(transfer,cheap['blocks'][positions],cheap['xy'][positions])
                fitting_union.extend(positions)
        assert len(set(fitting_union))==read(out/'development_compute.json')[event]['unique_gain_fit_labels_across_draws']
        for _,row in metrics[metrics.event==event].iterrows():
            if row.method=='student':
                output=p
                mask=np.zeros(len(y),dtype=bool)
            elif row.method=='all_expert':
                output=after
                mask=np.ones(len(y),dtype=bool)
            else:
                with np.load(out/row.replay_file,allow_pickle=False) as a:
                    mask,output,score=a['selected'],a['probabilities'],a['score']
                assert mask.dtype.kind=='b' and mask.shape==y.shape
                assert np.isfinite(score).all()
                if row.method.startswith('gain') or row.method in ('other_event_gain','transfer_guarded'):
                    # Reload the deployed estimator, with no labels at inference.
                    fit_event=event
                    filename='transfer.joblib' if row.method=='transfer_guarded' else 'local.joblib'
                    if row.method=='other_event_gain':
                        fit_event=next(v for v in config['regions'] if v!=event)
                    model=joblib.load(out/'fits'/fit_event/f'n{int(row.draw_budget)}_s{int(row.seed)}'/filename)
                    expected=model.predict(cheap['features'][ev],guarded=row.method!='gain_mean')
                    np.testing.assert_allclose(score,expected,atol=1e-14)
            np.testing.assert_array_equal(output[~mask],p[~mask])
            np.testing.assert_allclose(output[mask],after[mask],atol=1e-14)
            cost=int(mask.sum())*row_cost+sum(setup[g] for g in set(groups[mask]))
            assert cost<=row.budget_fraction*full+1e-7
            np.testing.assert_allclose([cost,cost/full,int(mask.sum())],
                [row.cost_ms,row.cost_fraction,row.called_rows],atol=1e-7,rtol=1e-10)
            pred=output>.5
            tp=np.sum(pred&(y==1)); fp=np.sum(pred&(y==0)); fn=np.sum(~pred&(y==1))
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
            actual_metrics=[loss(y,output,'brier').mean(),loss(y,output,'log').mean(),
                roc_auc_score(y,output),average_precision_score(y,output),f1,
                np.sum(gain[mask])/len(y)]
            np.testing.assert_allclose(actual_metrics,[row.brier,row.log_loss,row.auc,row.ap,row.f1,row.realized_gain],
                                       atol=1e-12,rtol=1e-10)
            count+=1
        events[event]={'evaluation_rows':len(y),'fit_labels_union':len(set(fitting_union)),
            'evaluation_blocks':len(set(evaluation['blocks'])), 'minimum_fit_pool_evaluation_distance_m':separation,
            'no_final_holdout_rows':True,'all_metric_rows_recomputed':True,'spatial_folds_audited':True}
    live=read(out/'live_execution.json')
    assert len(live)==len(config['regions'])*len(config['label_budgets'])*len(config['seeds'])
    assert all(row['max_replay_difference']<=3e-5 and row['unselected_predictions_unchanged'] for row in live)
    deployments=[]
    for event in config['regions']:
        folder=out/'deployment'/event
        if not folder.exists():
            continue
        execution=read(folder/'execution.json')
        plan=read(folder/'plan.json')
        assert not execution['label_files_opened'] and not execution['offline_expert_predictions_opened']
        assert execution['plan_saved_before_expert_load'] and execution['exact_selected_rows_called']
        fraction=execution.get('budget_fraction',plan['budget_ms']/execution['timings']['full_expert_cost_proxy_ms'])
        reference=out/'policies'/event/f'n{execution["gain_fit_labels"]}_s{execution["seed"]}'/f'gain_guarded_c{fraction:g}.npz'
        with np.load(folder/'predictions.npz',allow_pickle=False) as actual, np.load(reference,allow_pickle=False) as expected:
            np.testing.assert_array_equal(actual['selected'],expected['selected'])
            np.testing.assert_allclose(actual['predicted_gain'],expected['score'],atol=1e-14)
            np.testing.assert_allclose(actual['probabilities'],expected['probabilities'],atol=3e-6,rtol=2e-5)
            assert int(actual['selected'].sum())==plan['called_rows']
        deployments.append(event)
    result={'verified_utc':utc_now(),'metric_rows_checked':count,'live_plans_checked':len(live),
        'all_input_hashes_match':True,'events':events,
        'artifact_scope':'saved arrays, metrics, counts, geography and estimator reload; live execution checked by runner',
        'independent_metric_cost_recomputation':True,'label_free_deployments_recomputed':deployments}
    write_json(out/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/computation_gain_20260921')
    args=parser.parse_args()
    verify(ROOT/args.output)
