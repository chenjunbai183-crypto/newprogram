"""Run saved gain routing on locked development rows, opening no label files.

The routing plan is saved before loading/running the expert. No offline expert
predictions are loaded; PINN parameters and waveform encodings are computed only
for selected rows. This entry is for the saved experiment's internal validation
geography. GainRouter can also serve new label-free maps directly.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT.parents[1]/'MLP-PINN')]

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from threadpoolctl import threadpool_limits
import torch

from mlp_pinn.inversion import load_inverse
from src.checkpoint import load_checkpoint
from src.computation_gain import execute_plan
from src.cross_event import frozen, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from src.gain_expert import LazyWaveformExpert
from src.gain_router import GainRouter


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def predict(experiment,event,label_budget,seed,fraction,output):
    experiment,output=Path(experiment).resolve(),Path(output).resolve()
    protocol=read(experiment/'protocol.json')
    config=protocol['config']
    if event not in config['regions']:
        raise ValueError('Unknown experiment event.')
    if output.exists():
        raise FileExistsError(f'Preserve existing predictions: {output}')
    dataset=(ROOT/config['dataset_root']).resolve()
    split_path=experiment/'splits'/f'{event}.csv'
    spatial=read(ROOT/config['spatial_reference']/'protocol_lock.json')
    if sha256_file(split_path)!=spatial['events'][event]['manifest_sha256']:
        raise ValueError('Locked split changed.')
    folder=dataset/event
    # Hash only deployment inputs; do not open source or target label files.
    for path in [folder/name for name in ('covars_extended.npy','sample_index.csv','waveform_index.npy','waveform_bank.npy')]:
        if sha256_file(path)!=protocol['input_sha256'][str(path)]:
            raise ValueError(f'Deployment input changed: {path}')
    split=pd.read_csv(split_path)
    dev=split.loc[split.original_partition.eq('development')].reset_index(drop=True)
    positions=np.flatnonzero(dev.partition.eq('internal_validation'))
    rows=dev.array_row_index.to_numpy()
    index=pd.read_csv(folder/'sample_index.csv',usecols=['array_row_index','unit_id','station_distance_km'])
    np.testing.assert_array_equal(index.array_row_index,np.arange(len(index)))
    np.testing.assert_array_equal(event+':'+index.unit_id.iloc[rows].astype(str),dev.sample_id)
    raw=np.asarray(np.load(folder/'covars_extended.npy',mmap_mode='r')[rows])
    mapping=np.asarray(np.load(folder/'waveform_index.npy',mmap_mode='r')[rows])
    xy=np.column_stack(Transformer.from_crs('EPSG:4326',spatial['events'][event]['internal_spatial_summary']['native_crs'],
                                           always_xy=True).transform(dev.longitude,dev.latitude))
    with np.load(experiment/'student.npz',allow_pickle=False) as a:
        student={k:a[k] for k in a.files if k!='fit_sample_ids'}
    if sha256_file(experiment/'student.npz')!=read(experiment/'student.json')['checkpoint_sha256']:
        raise ValueError('Saved student changed.')
    # Only load locally created and trusted joblib models.
    model=joblib.load(experiment/'fits'/event/f'n{label_budget}_s{seed}'/'local.joblib')
    profile=read(experiment/f'{event}_cost.json')
    torch.set_num_threads(config['cpu_threads'])
    with threadpool_limits(limits=config['cpu_threads']):
        p,gain,plan,timing=GainRouter(student,model,profile,neighbors=config['neighbors']).plan(
            raw,xy,mapping,index.station_distance_km.iloc[rows].to_numpy(),positions=positions,
            budget_fraction=fraction,cost_weight=config['cost_weight'])
    output.mkdir(parents=True)
    np.savez_compressed(output/'plan_before_expert.npz',sample_ids=dev.sample_id.to_numpy(dtype=str)[positions],
        row_indices=rows[positions],student=p,predicted_gain=gain,selected_positions=plan.rows)
    write_json(output/'plan.json',{'called_rows':len(plan.rows),'new_groups':list(plan.newly_opened_groups),
        'modeled_cost_ms':plan.modeled_cost,'budget_ms':plan.budget,'fixed_expert_weight':config['expert_weight'],
        'expert_outputs_available_during_plan':False})
    runtime={}
    def selected_expert(selected):
        # Constructed after planning; no all-location parameter export/cache.
        paths=[(ROOT/config[k]).resolve() for k in ('expert_checkpoint','inverse_checkpoint')]
        for path in paths:
            if sha256_file(path)!=protocol['input_sha256'][str(path)]:
                raise ValueError('Expert weights changed since gain supervision.')
        started=time.perf_counter()
        expert=frozen(load_checkpoint(paths[0],config['device']))
        inverse,prep,_=load_inverse(paths[1],config['device'])
        runtime['model_load_ms']=(time.perf_counter()-started)*1000
        def physical(x):
            encoded=prep.transform(pd.DataFrame(x,columns=STATIC_FEATURES))['encoded_features']
            with torch.inference_mode():
                return inverse(encoded.to(next(inverse.parameters()).device))
        bank=np.load(folder/'waveform_bank.npy',mmap_mode='r')
        lazy=LazyWaveformExpert(expert,bank,mapping[positions],raw[positions],physical,config['batch_size'])
        started=time.perf_counter()
        result=lazy(selected)
        runtime.update(expert_ms=(time.perf_counter()-started)*1000,
            actual_rows=lazy.predicted_rows,actual_encoded_groups=lazy.encoded_groups)
        return result
    with threadpool_limits(limits=config['cpu_threads']):
        after=execute_plan(p,plan,selected_expert,config['expert_weight'])
    selected=np.zeros(len(p),dtype=bool)
    selected[plan.rows]=True
    np.testing.assert_array_equal(after[~selected],p[~selected])
    np.savez_compressed(output/'predictions.npz',sample_ids=dev.sample_id.to_numpy(dtype=str)[positions],
        row_indices=rows[positions],student=p,probabilities=after,selected=selected,predicted_gain=gain)
    actual_rows=runtime.pop('actual_rows',[])
    np.testing.assert_array_equal(actual_rows,plan.rows)
    write_json(output/'execution.json',{'event':event,'gain_fit_labels':label_budget,'seed':seed,'budget_fraction':fraction,
        'label_files_opened':False,'offline_expert_predictions_opened':False,
        'plan_saved_before_expert_load':True,'exact_selected_rows_called':True,
        'final_holdout_access':False,'timings':{**timing,**runtime},
        'timing_scope':'prediction kernels on prepared raw map; excludes input I/O and includes model load separately'})
    print(json.dumps({'output':str(output),'called_rows':len(plan.rows),'rows':len(p),
        'modeled_cost_ms':plan.modeled_cost,'timings':{**timing,**runtime}},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',default='results/computation_gain_20260921')
    parser.add_argument('--event',required=True)
    parser.add_argument('--label-budget',type=int,default=500)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--budget-fraction',type=float,default=.25)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    predict(ROOT/args.experiment,args.event,args.label_budget,args.seed,args.budget_fraction,ROOT/args.output)
