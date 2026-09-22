"""Replay reduced-system calls with no inverter, labels, or eager wave encoding."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.paper_experiments import DATA,EVENTS,OUTPUT,SPLITS,archive,get_unit,read,write
from src.paper_ablation import load_ablation,UnassistedExpert


@torch.inference_mode()
def main():
    records=[]
    for split in SPLITS:
        for event in EVENTS:
            d=get_unit(split,event,load_expert_answers=False)
            base=OUTPUT/"ablations"/f"split_{split}"/event
            cheap=load_ablation(base/"Cheap-12/best.pt")
            teacher=load_ablation(base/"Waveform-Base/best.pt")
            raw=np.asarray(d["raw"][d["test"]["row_indices"]])
            groups=d["test"]["groups"].astype(int)
            waves=np.load(DATA/event/"waveform_bank.npy",mmap_mode="r")
            p=np.concatenate([cheap(torch.tensor(raw[i:i+256])).sigmoid().flatten().numpy() for i in range(0,len(raw),256)])
            expected=archive(base/"Cheap-12/frozen_predictions.npz")["probabilities"]
            np.testing.assert_allclose(p,expected,atol=3e-6,rtol=2e-5)
            expert_expected=archive(base/"Waveform-Base/frozen_predictions.npz")["probabilities"]
            for arm in ["Full/b100/s420","OSGP/b030/s42"]:
                folder=OUTPUT/"without_proxies"/f"split_{split}"/event/arm
                plan=archive(folder/"plan.npz")
                selected=np.flatnonzero(plan["called"])
                adapter=UnassistedExpert(teacher,waves,groups,raw)
                output=adapter(selected)
                np.testing.assert_allclose(output,expert_expected[selected],atol=3e-6,rtol=2e-5)
                assert len(adapter.encoded_groups)==len(set(adapter.encoded_groups))==len(np.unique(groups[selected]))
                np.testing.assert_array_equal(adapter.predicted_rows,selected)
                pfinal=p.copy();pfinal[selected]=output
                frozen=archive(folder/"scored_output.npz")["probabilities"]
                np.testing.assert_allclose(pfinal,frozen,atol=3e-6,rtol=2e-5)
                records.append(dict(event=event,split=split,arm=arm,rows=len(raw),called=len(selected),
                    encoded_groups=len(adapter.encoded_groups),max_probability_error=float(np.max(np.abs(pfinal-frozen))),
                    inverse_loaded=False,each_called_waveform_encoded_once=True,uncalled_expert_rows=0))
    write(OUTPUT/"without_proxies_runtime_verification.json",dict(status="passed",records=records,
        final_labels_read=False,final_probabilities_frozen_before_verification=True))
    print("NO-PROXY ACTUAL EXECUTION VERIFIED: 12 policies, six paired input units",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
