"""Matched-label diagnostic controls, using the original saved cost profiles.

These controls are supplemental after the initial experiment. They never tune
the original routing models, budgets, expert or holdout using evaluation scores.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from src.computation_gain import SparseGainRegressor, execute_plan, plan_calls, point_loss
from src.target_adaptation import fit_bias, fit_linear, linear_scores
from src.cross_event import write_json
from run_computation_gain import read, baseline_plan


def run(output, controls_dir='matched_controls_shared'):
    out=Path(output).resolve()
    protocol=read(out/'protocol.json')
    config=protocol['config']
    folder=out/controls_dir
    folder.mkdir(exist_ok=False)
    write_json(folder/'protocol.json',{'parent':'../protocol.json','timing':'supplemental after initial run',
        'controls':['predicted_student_loss','student_loss_shared','student_bias','static_target_logistic'],
        'labels':'exact saved gain-fit sample IDs; no additional labels',
        'model_hyperparameters':'same prespecified regressor/student hyperparameters; no evaluation selection',
        'costs':'frozen original profile; no retiming or retuning','final_holdout_access':False})
    records=[]
    for event in config['regions']:
        with np.load(out/f'{event}_cheap.npz',allow_pickle=False) as a:
            d={k:a[k] for k in a.files}
        with np.load(out/f'{event}_evaluation.npz',allow_pickle=False) as a:
            evaluation={k:a[k] for k in a.files}
        profile=read(out/f'{event}_cost.json')
        ev=d['evaluation']
        p,y,e=evaluation['student'],evaluation['labels'],evaluation['expert']
        groups=d['groups'][ev]
        total=len(ev)*profile['row_ms']+sum(profile['setup_ms'][str(g)] for g in np.unique(groups))
        for budget in config['label_budgets']:
            for seed in config['seeds']:
                with np.load(out/'fits'/event/f'n{budget}_s{seed}'/'training.npz',allow_pickle=False) as a:
                    train={k:a[k] for k in a.files}
                ix=train['positions']
                student_loss=point_loss(train['labels'],train['student'],config['loss'])
                error_model=SparseGainRegressor(seed=seed,**config['regressor']).fit(
                    d['features'][ix],student_loss,d['blocks'][ix],d['xy'][ix],
                    n_splits=config['spatial_folds'],buffer_m=config['buffer_m'])
                error_score=error_model.predict(d['features'][ev])
                small=np.clip(train['student'],1e-12,1-1e-12)
                logits=np.log(small)-np.log1p(-small)
                bias=fit_bias(logits,train['labels'])
                clipped=np.clip(p,1e-12,1-1e-12)
                biased=expit(np.log(clipped)-np.log1p(-clipped)+bias)
                target_state=fit_linear(d['features'][ix,:12],train['labels'],c=config['student']['C'],
                    max_iter=config['student']['max_iter'],tol=config['student']['tol'])
                target_p=expit(linear_scores(d['features'][ev,:12],target_state))
                samples=[('student_bias',0.,biased,np.zeros(len(ev),bool),0.),
                         ('static_target_logistic',0.,target_p,np.zeros(len(ev),bool),0.)]
                for fraction in config['cost_fractions']:
                    plan=baseline_plan(error_score,groups,profile['row_ms'],profile['setup_ms'],fraction*total)
                    output=execute_plan(p,plan,lambda rows:e[rows],config['expert_weight'])
                    mask=np.zeros(len(ev),bool)
                    mask[plan.rows]=True
                    samples.append(('predicted_student_loss',fraction,output,mask,plan.modeled_cost))
                    shared=plan_calls(error_score,groups,profile['row_ms'],profile['setup_ms'],
                                      budget=fraction*total,cost_weight=config['cost_weight'])
                    output=execute_plan(p,shared,lambda rows:e[rows],config['expert_weight'])
                    mask=np.zeros(len(ev),bool)
                    mask[shared.rows]=True
                    samples.append(('student_loss_shared',fraction,output,mask,shared.modeled_cost))
                for method,fraction,output,mask,cost in samples:
                    np.savez_compressed(folder/f'{event}_{method}_n{budget}_s{seed}_c{fraction:g}.npz',
                        probabilities=output,selected=mask,fit_sample_ids=train['sample_ids'])
                    records.append(dict(event=event,method=method,label_budget=budget,seed=seed,
                        budget_fraction=fraction,brier=float(brier_score_loss(y,output)),
                        log_loss=float(log_loss(y,np.clip(output,1e-7,1-1e-7),labels=[0,1])),
                        auc=float(roc_auc_score(y,output)),ap=float(average_precision_score(y,output)),
                        f1=float(f1_score(y,output>.5,zero_division=0)),called_fraction=float(mask.mean()),
                        cost_fraction=cost/total,expert_cost_ms=cost))
    table=pd.DataFrame(records)
    table.to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
    # Independent round-trip metrics/cost check of all supplemental predictions.
    for r in records:
        with np.load(out/f'{r["event"]}_evaluation.npz',allow_pickle=False) as a:
            y,p,e,g=a['labels'],a['student'],a['expert'],a['groups']
        path=folder/f'{r["event"]}_{r["method"]}_n{r["label_budget"]}_s{r["seed"]}_c{r["budget_fraction"]:g}.npz'
        with np.load(path,allow_pickle=False) as a:
            q,mask=a['probabilities'],a['selected']
            assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
        np.testing.assert_allclose(np.mean((q-y)**2),r['brier'],atol=1e-14)
        if r['method'] in ('predicted_student_loss','student_loss_shared'):
            np.testing.assert_array_equal(q[~mask],p[~mask])
            expected=(1-config['expert_weight'])*p+config['expert_weight']*e
            np.testing.assert_allclose(q[mask],expected[mask],atol=1e-14)
            costs=read(out/f'{r["event"]}_cost.json')
            charge=int(mask.sum())*costs['row_ms']+sum(costs['setup_ms'][str(k)] for k in np.unique(g[mask]))
            np.testing.assert_allclose(charge,r['expert_cost_ms'],atol=1e-8)
    write_json(folder/'verification.json',{'metric_rows':len(records),'saved_predictions_recomputed':True,
        'same_fitting_label_ids':True,'no_extra_labels':True})
    main=pd.read_csv(out/'metrics.csv')
    selected=main[(main.draw_budget==500)&(main.budget_fraction==.25)]
    controls=table[(table.label_budget==500)&(table.budget_fraction.isin([0.,.25]))&
                   ~(table.method.isin(['predicted_student_loss','student_loss_shared'])&(table.budget_fraction==0.))]
    combined=pd.concat([selected,controls])
    lines=['# 同标签预算的补充对照','',
        '此对照在初始收益实验后补充，固定既有空间区域、标签样本、超参数和成本标定；未据此修改原政策。',
        '每次使用相同 500 个本地标签。另一事件迁移方法另需 500 个标签；熵和随机本身不使用标签。',
        '所有路由对照采用 25% 专家成本上限；静态适配方法不调用专家。三种子均值±样本SD（ddof=1）。','',
        '|事件|方法|Brier 均值±SD|AUC 均值|专家成本比例|','|---|---|---:|---:|---:|']
    for (event,method), group in combined.groupby(['event','method']):
        lines.append(f'|{event}|{method}|{group.brier.mean():.6f}±{group.brier.std(ddof=1):.6f}|{group.auc.mean():.6f}|{group.cost_fraction.mean():.2%}|')
    lines+=['','predicted_student_loss 使用与收益模型相同的廉价特征和回归超参数，监督目标改为学生自身的 Brier 损失；其部署排名不使用专家输出。',
        'student_loss_shared 使用相同的学生损失预测，并进一步使用与收益路由完全相同的共享成本规划器，以分开监督目标与规划方式的影响。',
        'student_bias 仅拟合学生 logit 偏置；static_target_logistic 只用同预算目标标签训练 12 静态变量逻辑回归。',
        '这些对照用于分辨“选择追加计算的位置”和“目标域概率校准”的作用。若廉价静态适配已经更好，就不能宣称路由是本项目的最优部署方案。']
    (folder/'报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/computation_gain_20260921')
    parser.add_argument('--controls-dir',default='matched_controls_shared')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(ROOT/args.output,args.controls_dir)
