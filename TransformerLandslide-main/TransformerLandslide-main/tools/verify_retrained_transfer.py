"""Audit fresh training receipts, epochs, splits, selected states and old/new outputs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from src.harm_data import read_json


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k:a[k].copy() for k in a.files}


def state_comparison(current, previous):
    a = torch.load(current, map_location="cpu", weights_only=True)["model_state_dict"]
    b = torch.load(previous, map_location="cpu", weights_only=True)["model_state_dict"]
    assert set(a)==set(b)
    changed, maximum = [], 0.
    for key in a:
        assert a[key].shape==b[key].shape
        if not torch.equal(a[key],b[key]):
            changed.append(key)
            maximum=max(maximum,float((a[key].to(torch.float64)-b[key].to(torch.float64)).abs().max()))
    return dict(tensors=len(a), different_tensors=changed, states_exactly_equal=not changed,
                maximum_absolute_tensor_difference=maximum,
                current_sha256=sha256_file(current), previous_sha256=sha256_file(previous))


def verify(root):
    protocol=read_json(root/"protocol_lock.json")
    for path, expected in protocol["training_source_sha256"].items():
        assert sha256_file(path)==expected,path
    donor=torch.load(ROOT/"results/ln_repair_interim_20260920T163203/assisted_best_snapshot.pt",
                     map_location="cpu",weights_only=True)["model_state_dict"]
    checked={}
    for event in protocol["regions"]:
        expert,student=[root/f"base_{arm}"/"runs"/event for arm in ("expert","student")]
        oldexpert=ROOT/"results/target_local_ln_20260920/runs"/event
        oldstudent=ROOT/"results/target_parameter_only_ln_20260920/runs"/event
        receipt=read_json(root/"base_retraining"/event/"receipt.json")
        assert receipt["status"]=="complete" and receipt["original_training_code_unchanged"]
        assert not receipt["source_nepal_training_resumed"] and not receipt["final_holdout_access"]
        ep,sp=[read_json(p/"protocol.json") for p in (expert,student)]
        assert ep["seed"]==sp["seed"]==420 and not ep["smoke_only"] and not sp["smoke_only"]
        assert Path(sp["paired_run"]).resolve()==expert
        inverse=read_json(expert/"inverse_summary.json")
        assert inverse["epochs_completed"]==protocol["inverse_epochs"]==100
        for folder, epochs in ((expert,20),(student,20)):
            history=read_json(folder/"history.json")
            progress=read_json(folder/"progress.json")
            assert progress["state"]=="complete" and len(history["loss"])==len(history["val_loss"])==epochs
            chosen=torch.load(folder/("assisted/best.pt" if folder==expert else "best.pt"),
                              map_location="cpu",weights_only=True)
            assert chosen["epoch"]==int(np.argmin(history["val_loss"]))
            assert abs(chosen["best_loss"]-min(history["val_loss"]))<1e-12
        splits=archive(expert/"split_rows.npz")
        for current,old in ((expert,oldexpert),(student,oldstudent)):
            for key, rows in archive(current/"split_rows.npz").items():
                np.testing.assert_array_equal(rows,archive(old/"split_rows.npz")[key])
                np.testing.assert_array_equal(rows,splits[key])
                if key!="spatial_evaluation":
                    assert not np.intersect1d(rows,splits["spatial_evaluation"]).size
        current=torch.load(expert/"assisted/best.pt",map_location="cpu",weights_only=True)["model_state_dict"]
        for key in donor:
            if key.startswith("encoders."):
                torch.testing.assert_close(current[key],donor[key],atol=0,rtol=0)
        bases={}
        for arm,new,old in (("student",student,oldstudent),("expert",expert,oldexpert)):
            a,b=[archive(p/"spatial_evaluation_predictions.npz") for p in (new,old)]
            for key in ("row_indices","sample_ids","labels"):
                np.testing.assert_array_equal(a[key],b[key])
            bases[arm]=dict(rows=len(a["labels"]),
                probabilities_exact=np.array_equal(a["probabilities"],b["probabilities"]),
                maximum_probability_difference=float(np.max(np.abs(a["probabilities"]-b["probabilities"]))),
                physical_parameters_exact=np.array_equal(a["parameters"],b["parameters"]),
                maximum_parameter_difference=float(np.max(np.abs(a["parameters"]-b["parameters"]))))
        checked[event]=dict(fresh_training_receipt=receipt, spatial_rows=len(splits["spatial_evaluation"]),
            same_original_train_selection_evaluation_rows=True, base_training_evaluation_disjoint=True,
            inverse_epochs=100, expert_epochs=20, student_epochs=20,
            source_encoder_weights_exact=True, checkpoint_selection_uses_only_own_selection_loss=True,
            student_state=state_comparison(student/"best.pt",oldstudent/"best.pt"),
            expert_state=state_comparison(expert/"assisted/best.pt",oldexpert/"assisted/best.pt"),
            inverse_state=state_comparison(expert/"inverse_parameters.pt",oldexpert/"inverse_parameters.pt"),
            predictions=bases)
    result=dict(passed=True,checked_utc=utc_now(),events=checked,source_hashes_unchanged=True,
                harm_router_executed=False,structured_router_executed=False,final_holdout_access=False,
                seed_scope="one base training seed 420; three later query seeds do not measure base-training seed variation")
    write_json(root/"base_retraining_verification.json",result)
    print({e:{"states_exact":all(v[k]["states_exactly_equal"] for k in ("inverse_state","expert_state","student_state")),
              "rows":v["spatial_rows"]} for e,v in checked.items()},flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    verify(Path(parser.parse_args().output).resolve())
