"""Run all locked profiling/inference trials, freeze all splits, then score."""
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from setup_repartition_transfer import OUT, SEEDS, EVENTS, read
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from retrain_transfer_base import Tee


def run(script,*args):
    command=[sys.executable,"-u",str(ROOT/"tools"/script),*map(str,args)]
    print("RUN",script," ".join(map(str,args)),flush=True)
    child=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        text=True,encoding="utf-8",errors="replace",env={**os.environ,"PYTHONIOENCODING":"utf-8"},
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    for line in child.stdout:
        print(line,end="",flush=True)
    if child.wait():
        raise subprocess.CalledProcessError(child.returncode,command)


def main():
    for seed in SEEDS:
        for event in EVENTS:
            assert read(OUT/f"split_{seed}/base_retraining"/event/"receipt.json")["status"]=="complete"
    receipt_path=OUT/"evaluation_receipt.json"
    assert not receipt_path.exists(),"Do not overwrite an existing evaluation run."
    log=(OUT/"evaluation.log").open("w",encoding="utf-8")
    sys.stdout,sys.stderr=Tee(sys.stdout,log),Tee(sys.stderr,log)
    # Child output is also captured in this run's persistent evaluation log.
    started=time.perf_counter()
    receipt=dict(status="running",started_utc=utc_now(),script_sha256=sha256_file(__file__),
        prediction_stages_complete=[],score_stages_complete=[],final_labels_scored=False)
    write_json(receipt_path,receipt)
    try:
        for seed in SEEDS:
            dest=OUT/f"split_{seed}"
            run("build_repartition_gain_pool.py","--seed",seed)
            for stage in ("prepare","predict"):
                run("repartition_final_gain.py","--config",dest/"final_config.json","--stage",stage)
            run("verify_final_holdout_gain.py","--output",dest/"final","--stage","predictions")
            assert not (dest/"final/label_access.json").exists()
            receipt["prediction_stages_complete"].append(seed)
            write_json(receipt_path,receipt)
        freezes={str(seed):sha256_file(OUT/f"split_{seed}/final/prediction_freeze.json") for seed in SEEDS}
        write_json(OUT/"all_splits_prediction_freeze.json",dict(created_utc=utc_now(),split_prediction_sha256=freezes,
            all_six_base_models_retrained=True,all_six_final_predictions_frozen=True,
            no_final_scores_opened_in_this_run=True,protocol_sha256=sha256_file(OUT/"protocol_lock.json")))
        for seed in SEEDS:
            dest=OUT/f"split_{seed}"
            assert sha256_file(dest/"final/prediction_freeze.json")==freezes[str(seed)]
            run("repartition_final_gain.py","--config",dest/"final_config.json","--stage","score")
            run("verify_final_holdout_gain.py","--output",dest/"final","--stage","scores")
            receipt["score_stages_complete"].append(seed)
            receipt["final_labels_scored"]=True
            write_json(receipt_path,receipt)
        receipt.update(status="complete",completed_utc=utc_now(),elapsed_seconds=time.perf_counter()-started)
        write_json(receipt_path,receipt)
    except BaseException as exc:
        receipt.update(status="failed",error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
        write_json(receipt_path,receipt)
        raise


if __name__=="__main__":
    main()
