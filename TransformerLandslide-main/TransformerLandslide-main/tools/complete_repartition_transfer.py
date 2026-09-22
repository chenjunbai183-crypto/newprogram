"""Continue this one authorized experiment when its running training jobs finish."""
from pathlib import Path
import sys
import time
import os
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from setup_repartition_transfer import OUT,SEEDS,EVENTS,read
from src.cross_event import write_json,utc_now
from src.dataset_bundle import sha256_file


def main():
    state=OUT/"completion_driver.json"
    assert not state.exists(),"One active completion driver only."
    receipt=dict(started_utc=utc_now(),status="waiting_for_target_training",
        driver_sha256=sha256_file(__file__),pid=os.getpid(),single_authorized_run=True)
    write_json(state,receipt)
    while True:
        statuses={}
        for seed in SEEDS:
            for event in EVENTS:
                p=OUT/f"split_{seed}/base_retraining/{event}/receipt.json"
                if not p.exists():status="not_started"
                else:
                    try:status=read(p)["status"]
                    except (ValueError,OSError):status="writing_receipt"
                statuses[f"{seed}/{event}"]=status
        if any(v=="failed" for v in statuses.values()):
            receipt.update(status="training_failed",training_statuses=statuses)
            write_json(state,receipt)
            raise RuntimeError(statuses)
        if all(v=="complete" for v in statuses.values()):break
        receipt.update(training_statuses=statuses,updated_utc=utc_now())
        write_json(state,receipt)
        time.sleep(10)
    receipt.update(status="evaluating",all_training_complete_utc=utc_now())
    write_json(state,receipt)
    env={**os.environ,"PYTHONIOENCODING":"utf-8"}
    for script in ("evaluate_repartition_transfer.py","report_repartition_transfer.py"):
        result=subprocess.run([sys.executable,"-u",str(ROOT/"tools"/script)],cwd=ROOT,env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        if result.returncode:
            receipt.update(status="failed",failed_script=script,returncode=result.returncode,updated_utc=utc_now())
            write_json(state,receipt)
            raise RuntimeError(f"{script} failed: {result.returncode}")
    receipt.update(status="complete",completed_utc=utc_now())
    write_json(state,receipt)


if __name__=="__main__":main()
