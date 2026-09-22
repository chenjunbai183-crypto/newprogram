"""Frozen Nepal pair -> sparse target gain learning -> spatial routing evaluation.

Run from any directory; all config paths resolve relative to the engine root.
Evaluation replays are explicitly separated from live lazy-expert validation.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / 'MLP-PINN')]

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from mlp_pinn.inversion import load_inverse
from src.checkpoint import load_checkpoint
from src.computation_gain import (CHEAP_FEATURE_NAMES, CallPlan, SparseGainRegressor,
    after_call, cheap_features, execute_plan, observed_gain, plan_calls, point_loss)
from src.cross_event import frozen, state_digest, utc_now, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from src.gain_expert import LazyWaveformExpert
from src.normalization import robust_statistics
from src.target_adaptation import fit_linear, linear_scores


def resolve(path):
    return (ROOT / path).resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pred = p > .5
    tp, fp, fn = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0))), int(np.sum(~pred & (y == 1)))
    return {'brier': float(point_loss(y, p).mean()), 'log_loss': float(point_loss(y, p, 'log').mean()),
        'auc': float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        'ap': float(average_precision_score(y, p)) if np.any(y == 1) else None,
        'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., 'rows': len(y)}


def lock_inputs(config, out):
    """Check and copy label-free split identity before loading prediction labels."""
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}; preserve it and choose a new output_dir.')
    dataset, reference = resolve(config['dataset_root']), resolve(config['spatial_reference'])
    spatial_lock = read(reference / 'protocol_lock.json')
    metadata = read(dataset / 'metadata.json')
    release = metadata.get('static_release')
    if release != config['dataset_version']:
        raise ValueError(f'Dataset release differs: {release!r}')
    paths = [resolve(config[k]) for k in ('source_splits','expert_checkpoint','inverse_checkpoint')]
    paths += [dataset/'metadata.json', reference/'protocol_lock.json',
              resolve(config['expert_reference'])/'manifest.json', resolve(config['expert_reference'])/'verification.json']
    paths += [dataset/'Nepal'/name for name in ('covars_extended.npy','labels.npy','sample_index.csv')]
    for event in config['regions']:
        split = reference/'splits'/f'{event}.csv'
        if sha256_file(split) != spatial_lock['events'][event]['manifest_sha256']:
            raise ValueError('Existing locked geography changed.')
        paths += [split, resolve(config['expert_reference'])/f'{event}_development.npz']
        paths += [dataset/event/name for name in ('covars_extended.npy','sample_index.csv','waveform_index.npy','waveform_bank.npy')]
    snapshot = read(resolve(config['expert_reference'])/'manifest.json')
    if sha256_file(resolve(config['expert_checkpoint'])) != snapshot['snapshot_sha256']:
        raise ValueError('Expert checkpoint differs from the saved prediction snapshot.')
    verified = read(resolve(config['expert_reference'])/'verification.json')['input_sha256']
    for path in paths:
        if str(path) in verified and sha256_file(path) != verified[str(path)]:
            raise ValueError(f'Input changed since frozen predictions: {path}')
    out.mkdir(parents=True)
    identity = {str(path): sha256_file(path) for path in paths}
    for event in config['regions']:
        dest = out/'splits'/f'{event}.csv'
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((reference/'splits'/f'{event}.csv').read_bytes())
    write_json(out/'protocol.json', {'created_utc': utc_now(), 'config': config,
        'input_sha256': identity, 'feature_names': list(CHEAP_FEATURE_NAMES),
        'evaluation_scope': 'previously inspected spatial internal validation; exploratory, not a pristine test',
        'base_pair_target_fit_labels': 0, 'gain_labels_base_prediction_scope': 'whole other events than Nepal training',
        'gain_calibration': 'buffered spatial group OOF; base pair remains frozen',
        'after_rule': 'fixed convex blend; expert_weight=1 replaces selected positions',
        'final_holdout_access': False, 'target_labels_npy_opened': False,
        'extra_other_event_labels_counted_separately': True,
        'source_expert_epoch_one_based': snapshot['checkpoint_epoch_one_based'],
        'cost_contract': 'sum selected row costs plus once per cold waveform group; expert-only budget',
        'cross_position_effect': 'shared encoding cost and cheap neighborhood context; no expert-output propagation'})
    return identity, spatial_lock


def train_student(config, out, payload):
    folder = resolve(config['dataset_root'])/'Nepal'
    index = pd.read_csv(folder/'sample_index.csv', usecols=['array_row_index','unit_id'])
    np.testing.assert_array_equal(index.array_row_index, np.arange(len(index)))
    ids = ('Nepal:' + index.unit_id.astype(str)).to_numpy()
    split = read(resolve(config['source_splits']))
    lookup = {v: i for i, v in enumerate(ids)}
    train = np.array([lookup[v] for v in split['transformer_optimization_ids']], dtype=int)
    metadata = payload['metadata']
    indices = np.asarray(metadata['train_indices'])
    count = int(len(indices)*(1-float(metadata['trainparam']['valsplit'])))
    np.testing.assert_array_equal(train, indices[:count])
    if set(split['transformer_optimization_ids']) & set(split['test_ids']):
        raise ValueError('Source fitting and test overlap.')
    x = np.asarray(np.load(folder/'covars_extended.npy', mmap_mode='r')[train])
    y = np.load(folder/'labels.npy')[train]
    center, scale, _, _ = robust_statistics(x)
    state = fit_linear(np.arcsinh((x-center)/scale), y, c=config['student']['C'],
                       max_iter=config['student']['max_iter'], tol=config['student']['tol'])
    np.savez_compressed(out/'student.npz', **state, source_center=center, source_scale=scale, fit_sample_ids=ids[train])
    write_json(out/'student.json', {'type': 'source-only static logistic, no distillation',
        'fit_rows': len(train), 'fit_region': 'Nepal', 'target_labels_used': 0,
        'preprocessing': 'Nepal optimization robust_asinh followed by train-only StandardScaler',
        'features': list(STATIC_FEATURES), 'checkpoint_sha256': sha256_file(out/'student.npz')})
    return state, center, scale


def load_event(config, out, event, student, center, scale, spatial_lock):
    folder = resolve(config['dataset_root'])/event
    split = pd.read_csv(out/'splits'/f'{event}.csv', keep_default_na=False)
    dev = split.loc[split.original_partition.eq('development')].reset_index(drop=True)
    # Saved labels contain only the historically unlocked development geography.
    with np.load(resolve(config['expert_reference'])/f'{event}_development.npz', allow_pickle=False) as a:
        rows, ids = a['row_indices'], a['sample_ids']
        np.testing.assert_array_equal(rows, dev.array_row_index)
        np.testing.assert_array_equal(ids, dev.sample_id)
        labels, expert = a['labels'].copy(), a['repaired_probabilities'].copy()
    index = pd.read_csv(folder/'sample_index.csv', usecols=['array_row_index','unit_id','station_distance_km','waveform_record_id'])
    np.testing.assert_array_equal(index.array_row_index, np.arange(len(index)))
    np.testing.assert_array_equal(ids, event+':'+index.unit_id.iloc[rows].astype(str))
    x = np.asarray(np.load(folder/'covars_extended.npy', mmap_mode='r')[rows])
    bank = np.load(folder/'waveform_bank.npy', mmap_mode='r')
    mapping = np.asarray(np.load(folder/'waveform_index.npy', mmap_mode='r')[rows])
    crs = spatial_lock['events'][event]['internal_spatial_summary']['native_crs']
    xy = np.column_stack(Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(dev.longitude,dev.latitude))
    started = time.perf_counter()
    s = expit(linear_scores(np.arcsinh((x-center)/scale), student))
    student_ms = (time.perf_counter()-started)*1000
    started = time.perf_counter()
    features = cheap_features(x, s, xy, mapping, index.station_distance_km.iloc[rows].to_numpy(),
                              center, scale, config['neighbors'])
    feature_ms = (time.perf_counter()-started)*1000
    pool = np.flatnonzero(dev.partition.eq('adaptation_pool'))
    evaluation = np.flatnonzero(dev.partition.eq('internal_validation'))
    if set(dev.spatial_block_id.iloc[pool]) & set(dev.spatial_block_id.iloc[evaluation]):
        raise ValueError('Gain fitting and evaluation spatial blocks overlap.')
    np.savez_compressed(out/f'{event}_cheap.npz', row_indices=rows, sample_ids=ids, student=s,
        features=features, xy=xy, groups=mapping, blocks=dev.spatial_block_id.to_numpy(dtype=str),
        pool=pool, evaluation=evaluation)
    return dict(rows=rows, ids=ids, labels=labels, expert=expert, static=x, waveforms=bank,
        groups=mapping, xy=xy, blocks=dev.spatial_block_id.to_numpy(dtype=str),
        student=s, features=features, pool=pool, evaluation=evaluation,
        student_ms=student_ms, feature_ms=feature_ms)


def baseline_plan(score, groups, row_cost, setup, budget):
    """Label-free rank policy, charged the same actual shared setup/row cost."""
    selected, opened, spent = [], set(), 0.
    for i in np.argsort(-score, kind='stable'):
        group = str(groups[i])
        marginal = row_cost + (0. if group in opened else setup[group])
        if spent + marginal <= budget + 1e-10:
            selected.append(int(i))
            opened.add(group)
            spent += marginal
    return CallPlan(np.sort(np.array(selected,dtype=int)), tuple(sorted(opened)), spent, 0., budget)


def evaluate(config, out, data, models, selections, physical_provider, expert_model):
    records, live_records = [], []
    loss, weight = config['loss'], config['expert_weight']
    for event, d in data.items():
        ev = d['evaluation']
        p, y, e, groups = d['student'][ev], d['labels'][ev], d['expert'][ev], d['groups'][ev]
        profile = read(out/f'{event}_cost.json')
        row_cost, setup = profile['row_ms'], profile['setup_ms']
        full_cost = len(ev)*row_cost+sum(setup[str(g)] for g in np.unique(groups))
        actual = observed_gain(y,p,e,loss,weight)
        np.savez_compressed(out/f'{event}_evaluation.npz', sample_ids=d['ids'][ev],
            row_indices=d['rows'][ev], labels=y, student=p, expert=e, observed_gain=actual,
            blocks=d['blocks'][ev], groups=groups)
        for method, output, cost in [('student',p,0.),('all_expert',after_call(p,e,weight),full_cost)]:
            records.append(dict(event=event,method=method,label_budget=0,other_event_labels=0,seed=-1,
                budget_fraction=0. if method=='student' else 1.,called_rows=0 if method=='student' else len(ev),
                called_fraction=0. if method=='student' else 1.,opened_groups=0 if method=='student' else len(np.unique(groups)),
                cost_ms=cost,full_cost_ms=full_cost,cost_fraction=cost/full_cost,
                realized_gain=float((point_loss(y,p,loss)-point_loss(y,output,loss)).mean()),
                routing_ms=0., **metrics(y,output)))
        for budget in config['label_budgets']:
            for seed in config['seeds']:
                local, transfer, prior = models[(event,budget,seed)]
                started = time.perf_counter()
                predictions = {'gain_mean': local.predict(d['features'][ev]),
                    'gain_guarded': local.predict(d['features'][ev],guarded=True),
                    'other_event_gain': prior.predict(d['features'][ev],guarded=True),
                    'transfer_guarded': transfer.predict(d['features'][ev],guarded=True)}
                prediction_ms = (time.perf_counter()-started)*1000
                rng = np.random.default_rng(seed)
                scores = {'random':rng.random(len(ev)), 'entropy': d['features'][ev,13], **predictions}
                for method, score in scores.items():
                    for fraction in config['cost_fractions']:
                        started = time.perf_counter()
                        if method in ('random','entropy'):
                            plan = baseline_plan(score,groups,row_cost,setup,fraction*full_cost)
                        else:
                            plan = plan_calls(score,groups,row_cost,setup,budget=fraction*full_cost,
                                              cost_weight=config['cost_weight'])
                        routing_ms = (time.perf_counter()-started)*1000
                        # OFFLINE replay, only after the plan is fixed. Not measured as deployment.
                        output = execute_plan(p,plan,lambda selected:e[selected],weight)
                        mask = np.zeros(len(ev),dtype=bool)
                        mask[plan.rows] = True
                        directory = out/'policies'/event/f'n{budget}_s{seed}'
                        directory.mkdir(parents=True,exist_ok=True)
                        path = directory/f'{method}_c{fraction:g}.npz'
                        np.savez_compressed(path,selected=mask,probabilities=output,score=score)
                        record = dict(event=event,method=method,
                            label_budget=0 if method in ('random','entropy','other_event_gain') else budget,
                            other_event_labels=budget if method in ('other_event_gain','transfer_guarded') else 0,
                            seed=seed,budget_fraction=fraction,called_rows=len(plan.rows),
                            called_fraction=len(plan.rows)/len(ev),opened_groups=len(plan.newly_opened_groups),
                            cost_ms=plan.modeled_cost,full_cost_ms=full_cost,cost_fraction=plan.modeled_cost/full_cost,
                            realized_gain=float((point_loss(y,p,loss)-point_loss(y,output,loss)).mean()),
                            routing_ms=routing_ms,**metrics(y,output),
                            replay_file=str(path.relative_to(out)),
                            draw_budget=budget, estimated_gain_sum=plan.predicted_gain,
                            prediction_ms_all_four_gain_methods=prediction_ms)
                        records.append(record)
                        if method=='gain_guarded' and fraction==config['live_fraction']:
                            # A fresh cold cache: no saved expert predictions or fitted gain labels enter this adapter.
                            lazy = LazyWaveformExpert(expert_model,d['waveforms'],groups,d['static'][ev],
                                                      physical_provider,config['batch_size'])
                            started = time.perf_counter()
                            live = execute_plan(p,plan,lazy,weight)
                            elapsed = (time.perf_counter()-started)*1000
                            np.testing.assert_allclose(live,output,atol=3e-6,rtol=2e-5)
                            np.testing.assert_array_equal(lazy.predicted_rows,plan.rows)
                            if set(map(str,lazy.encoded_groups)) != set(plan.newly_opened_groups):
                                raise AssertionError('Unselected waveform was encoded.')
                            live_records.append(dict(event=event,label_budget=budget,seed=seed,
                                budget_fraction=fraction,called_rows=len(plan.rows),
                                encoded_groups=lazy.encoded_groups,actual_expert_ms=elapsed,
                                encoding_ms=lazy.encoding_ms,row_ms=lazy.row_ms,
                                modeled_expert_ms=plan.modeled_cost,max_replay_difference=float(np.max(np.abs(live-output))),
                                unselected_predictions_unchanged=bool(np.array_equal(live[~mask],p[~mask]))))
                print(f'EVALUATED {event} n={budget} seed={seed}',flush=True)
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    write_json(out/'live_execution.json',live_records)
    return records


def report(out, records, data, config):
    frame = pd.DataFrame(records)
    focus = frame[(frame.method.isin(['gain_mean','gain_guarded','transfer_guarded'])) &
                  (frame.budget_fraction==config['live_fraction'])]
    lines = ['# 追加计算收益路由：探索性结果','',
        '学生：仅 Nepal 31,329 个优化样本训练的 12 静态变量逻辑回归。专家：Nepal 第 13 轮参数辅助 Transformer 固定快照。',
        '学生和专家都未用目标事件标签拟合。收益监督来自目标开发区的真实 Brier 损失差，收益模型与校正使用 4 组空间交叉拟合和 1 km 缓冲。',
        '同一目标事件内部验证区沿用既有划分，曾被此前实验查看，因此本结果属于开发证据。最终保留区未预测、未评分。','',
        '调用后规则固定为专家替换；所有政策只用调用前廉价特征。负收益保持为负。',
        '25% 表示专家追加计算的估计预算上限；首次波形编码与逐行 PINN/融合预测分别计费。它不包含学生与路由开销，也不等于端到端加速比例。','',
        '|事件|方法|本地/另一事件标签|Brier 均值±SD|Brier 改善|调用比例|估计成本比例|',
        '|---|---|---:|---:|---:|---:|---:|']
    for event in config['regions']:
        for method in ('student','all_expert'):
            row=frame[(frame.event==event)&(frame.method==method)].iloc[0]
            lines.append(f'|{event}|{method}|0/0|{row.brier:.6f}|{row.realized_gain:.6f}|{row.called_fraction:.2%}|{row.cost_fraction:.2%}|')
        for (method,budget,other), group in focus[focus.event==event].groupby(['method','label_budget','other_event_labels']):
            lines.append(f'|{event}|{method}|{budget}/{other}|{group.brier.mean():.6f}±{group.brier.std(ddof=1):.6f}|{group.realized_gain.mean():.6f}|{group.called_fraction.mean():.2%}|{group.cost_fraction.mean():.2%}|')
    lines += ['', '均值±SD来自种子 42/43/44 的三次标签抽样，ddof=1；不是三折交叉验证或事件泛化置信区间。',
        '完整 metrics.csv 包括随机、熵、直接收益、保守收益、另一事件收益迁移及残差迁移，在 0/10/25/50/100% 成本上限的所有预设结果。未按评价成绩挑选预算、种子或专家。',
        '', '## 适用范围与限制', '',
        '- 本地增益估计使用 200/500 个目标标签，属于少标签适配。other_event_gain 对当前事件用 0 个标签，但使用另一目标事件标签；不能宣称是纯 Nepal 零目标标签学习。',
        '- transfer_guarded 使用另一事件收益先验，加本地残差，并按已观察空间块数收缩；两地标签预算分别记录。',
        '- 保守校正为交叉拟合块均误差惩罚，加廉价特征支持距离衰减；事件偏移下没有分布无关收益保证。',
        '- 共享波形缓存会改变其他位置后续调用的边际成本。当前规则只替换被选中位置，不向邻域传播专家输出，因此没有冒充已建模的预测干预效应。',
        '- 台站代理波形不是每个位置的新观测。cheap_features 加入台站距离和邻域学生预测，仍需未来事件验证。',
        '- 常数代价阈值与共享成本贪心是可复现基线；这些实现本身不构成已证明的新颖性或论文创新。',
        '- 输入读取/模型装载、离线标签生成与计时标定不计入部署专家预算；development_compute.json、timings.json 与 live_execution.json 分别记录开发计算和运行开销。',
        '', '## 复现与核验', '',
        '`python tools/run_computation_gain.py --config params/computation_gain_20260921.json`',
        '`python tools/verify_computation_gain.py --output results/computation_gain_20260921`',
        '重跑需在复制配置中指定新的 output_dir，保护既有结果。模型和全部输入哈希记录在 protocol.json。',
        '', '学习调用策略与代价敏感学习已有研究基础，参见 [Mozannar & Sontag, ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html)。这里的研究价值需要通过稀疏观测、跨事件迁移和共享成本的消融来验证。']
    (out/'报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(config):
    if len(config['regions']) != 2 or config['loss'] not in ('brier','log'):
        raise ValueError('This paired-event runner requires two regions and decomposable loss.')
    out = resolve(config['output_dir'])
    identity, spatial_lock = lock_inputs(config,out)
    write_json(out/'status.json',{'state':'running','utc':utc_now()})
    torch.set_num_threads(config['cpu_threads'])
    torch.set_num_interop_threads(1)
    expert_model,payload=load_checkpoint(resolve(config['expert_checkpoint']),config['device'],return_payload=True)
    frozen(expert_model)
    inverse,preprocessor,provenance=load_inverse(resolve(config['inverse_checkpoint']),config['device'])
    for key in ('fit_sample_ids','selection_sample_ids'):
        if any(not value.startswith('Nepal:') for value in provenance[key]):
            raise ValueError('Inverse model used target labels.')
    if payload['metadata']['geotechnical']['provenance'] != provenance:
        raise ValueError('Inverse model provenance does not match the expert.')
    before = state_digest(expert_model),state_digest(inverse)
    def physical_provider(raw):
        encoded=preprocessor.transform(pd.DataFrame(raw,columns=STATIC_FEATURES))['encoded_features']
        with torch.inference_mode():
            return inverse(encoded.to(next(inverse.parameters()).device))
    student,center,scale=train_student(config,out,payload)
    data={event:load_event(config,out,event,student,center,scale,spatial_lock) for event in config['regions']}
    timings, development, selections, local_models, models = {}, {}, {}, {}, {}
    for event,d in data.items():
        # Pre-computation is explicitly offline. No caches survive into live executions.
        lazy=LazyWaveformExpert(expert_model,d['waveforms'],d['groups'],d['static'],physical_provider,config['batch_size'])
        start=time.perf_counter()
        profile=lazy.profile(d['pool'][:config['batch_size']],config['profile_repeats'])
        write_json(out/f'{event}_cost.json',profile)
        full_live=lazy(d['evaluation'])
        np.testing.assert_allclose(full_live,d['expert'][d['evaluation']],atol=3e-6,rtol=2e-5)
        timings[event]={'student_ms_all_development':d['student_ms'],'cheap_features_ms_all_development':d['feature_ms'],
            'full_expert_evaluation_ms':lazy.encoding_ms+lazy.row_ms,'profile_and_full_check_ms':(time.perf_counter()-start)*1000,
            'full_expert_rows':len(d['evaluation']),'full_expert_bank_groups':lazy.encoded_groups,
            'timing_scope':'CPU wall time; models already loaded; cold encoding cache'}
        print(f'PROFILE {event}: row={profile["row_ms"]:.6f} ms; full expert={timings[event]["full_expert_evaluation_ms"]:.1f} ms',flush=True)
        selected_union=[]
        for seed in config['seeds']:
            permutation=np.random.default_rng(seed).permutation(d['pool'])
            for budget in config['label_budgets']:
                if budget > len(permutation):
                    raise ValueError('Label budget exceeds adaptation pool.')
                selected=permutation[:budget]
                selections[(event,budget,seed)]=selected
                selected_union.extend(selected.tolist())
                gain=observed_gain(d['labels'][selected],d['student'][selected],d['expert'][selected],config['loss'],config['expert_weight'])
                reg=SparseGainRegressor(seed=seed,**config['regressor']).fit(d['features'][selected],gain,d['blocks'][selected],d['xy'][selected],
                    n_splits=config['spatial_folds'],buffer_m=config['buffer_m'])
                local_models[(event,budget,seed)]=reg
                folder=out/'fits'/event/f'n{budget}_s{seed}'
                folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/'training.npz',positions=selected,sample_ids=d['ids'][selected],
                    labels=d['labels'][selected],student=d['student'][selected],expert=d['expert'][selected],
                    gain=gain,fold_id=reg.fold_id_,oof_prediction=reg.oof_prediction_)
                write_json(folder/'local_audit.json',{'summary':reg.audit_,'folds':reg.fold_audit_})
                joblib.dump(reg,folder/'local.joblib')
        unique=np.unique(selected_union)
        actual_labels_expert=lazy(unique)
        np.testing.assert_allclose(actual_labels_expert,d['expert'][unique],atol=3e-6,rtol=2e-5)
        development[event]={'unique_gain_fit_labels_across_draws':len(unique),
            'per_fit_label_budgets':config['label_budgets'],'evaluation_labels':len(d['evaluation']),
            'gain_supervision_actual_expert_rows_checked':len(unique),
            'offline_expert_prediction_rows_preexisting':len(d['rows']),
            'development_expert_rows_this_run':len(lazy.predicted_rows),
            'development_expert_groups_this_run':lazy.encoded_groups,
            'development_expert_ms_excluding_profiling':lazy.encoding_ms+lazy.row_ms,
            'additional_selection_labels':0,'target_base_pair_fit_labels':0}
    for (event,budget,seed), local in local_models.items():
        other=next(v for v in config['regions'] if v!=event)
        prior=local_models[(other,budget,seed)]
        d,selected=data[event],selections[(event,budget,seed)]
        gain=observed_gain(d['labels'][selected],d['student'][selected],d['expert'][selected],config['loss'],config['expert_weight'])
        transfer=SparseGainRegressor(seed=seed,**config['regressor']).fit(d['features'][selected],gain,d['blocks'][selected],d['xy'][selected],
            prior=prior,n_splits=config['spatial_folds'],buffer_m=config['buffer_m'])
        folder=out/'fits'/event/f'n{budget}_s{seed}'
        write_json(folder/'transfer_audit.json',{'summary':transfer.audit_,'folds':transfer.fold_audit_,'prior_event':other})
        joblib.dump(transfer,folder/'transfer.joblib')
        models[(event,budget,seed)]=(local,transfer,prior)
    records=evaluate(config,out,data,models,selections,physical_provider,expert_model)
    write_json(out/'timings.json',timings)
    write_json(out/'development_compute.json',development)
    if before != (state_digest(expert_model),state_digest(inverse)):
        raise AssertionError('Expert or inverse state changed.')
    if any(sha256_file(path)!=digest for path,digest in identity.items()):
        raise AssertionError('Protected input changed during experiment.')
    report(out,records,data,config)
    write_json(out/'status.json',{'state':'complete','utc':utc_now(),'metric_rows':len(records),
        'frozen_states_unchanged':True,'input_hashes_unchanged':True,'final_holdout_access':False})
    print(f'COMPLETE {out}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='params/computation_gain_20260921.json')
    args=parser.parse_args()
    config=read(resolve(args.config))
    with threadpool_limits(limits=config['cpu_threads']):
        run(config)
