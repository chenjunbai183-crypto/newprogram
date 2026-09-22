"""Fresh target training for a prelocked representative spatial partition."""
from pathlib import Path
import argparse
import gc
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools")]
from retrain_transfer_base import module, Tee
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from setup_repartition_transfer import read, OUT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--event",required=True)
    args=parser.parse_args()
    lock=read(OUT/"protocol_lock.json")
    assert lock["status"]=="locked_before_training"
    for path,digest in lock["protected_sha256"].items():
        assert sha256_file(path)==digest,path
    dest=OUT/f"split_{args.seed}"
    geo=dest/"geography"
    assert sha256_file(geo/"protocol_lock.json")==lock["splits"][str(args.seed)]["geography_sha256"]
    eventlog=dest/"base_retraining"/args.event
    eventlog.mkdir(parents=True,exist_ok=False)
    log=(eventlog/"training.log").open("w",encoding="utf-8")
    sys.stdout,sys.stderr=Tee(sys.stdout,log),Tee(sys.stderr,log)
    started=time.perf_counter()
    receipt=dict(event=args.event,split_seed=args.seed,base_seed=420,status="running",started_utc=utc_now(),
        protocol_sha256=sha256_file(OUT/"protocol_lock.json"), wrapper_sha256=sha256_file(__file__),
        source_nepal_training_resumed=False,final_holdout_access=False, harm_router_executed=False,
        structured_router_executed=False, target_inverse_retrained=True,target_expert_adaptation_retrained=True,
        target_student_retrained=True)
    write_json(eventlog/"receipt.json",receipt)
    try:
        expert=module("repartition_expert",ROOT/"tools/repartition_target_expert.py")
        expert.OUT,expert.SPATIAL=dest/"base_expert",geo
        t=time.perf_counter()
        expert.run(args.event,smoke=False)
        receipt["expert_and_inverse_wall_seconds"]=time.perf_counter()-t
        write_json(eventlog/"receipt.json",receipt)
        import torch
        gc.collect(); torch.cuda.empty_cache()
        student=module("repartition_student",ROOT.parents[1]/"outputs/target_parameter_only_ln_20260920/run_parameter_only.py")
        student.PAIRED,student.OUT=dest/"base_expert",dest/"base_student"
        t=time.perf_counter()
        student.run(args.event,smoke=False)
        receipt["student_wall_seconds"]=time.perf_counter()-t
        for path,digest in lock["protected_sha256"].items():
            assert sha256_file(path)==digest,path
        receipt.update(status="complete",completed_utc=utc_now(),elapsed_seconds=time.perf_counter()-started)
        write_json(eventlog/"receipt.json",receipt)
    except BaseException as exc:
        receipt.update(status="failed",error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
        write_json(eventlog/"receipt.json",receipt)
        raise


if __name__=="__main__":
    main()
