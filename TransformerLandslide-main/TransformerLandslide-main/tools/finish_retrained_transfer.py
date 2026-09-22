"""Continue this active run after both base-training processes complete."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    out=Path(args.output).resolve()
    state=out/"workflow_state.json"
    if state.exists():
        raise FileExistsError("The continuation already has a recorded state")
    write(state,dict(status="waiting_for_base_training"))
    started=time.monotonic()
    while True:
        receipts=[json.loads((out/"base_retraining"/event/"receipt.json").read_text(encoding="utf-8"))
                  for event in ("noto","Kaikōura")]
        if any(r["status"]=="failed" for r in receipts):
            write(state,dict(status="failed",reason="base training failed"))
            raise RuntimeError("Base training failed; inspect its receipt")
        if all(r["status"]=="complete" for r in receipts):
            break
        if time.monotonic()-started>3600:
            raise TimeoutError("Base training has not completed within the remaining hour")
        time.sleep(10)
    commands=[
        ("verify_base",["tools/verify_retrained_transfer.py","--output",str(out)]),
        ("mean",["tools/run_retrained_gain_pipeline.py","--stage","mean","--output",str(out)]),
        ("verify_mean",["tools/verify_original_student_gain.py","--results",str(out/"mean_router")]),
        ("profiling",["tools/run_retrained_gain_pipeline.py","--stage","profiling","--output",str(out)]),
        ("benchmark",["tools/run_retrained_gain_pipeline.py","--stage","benchmark","--output",str(out)]),
        ("report",["tools/report_full_transfer.py","--output",str(out)]),
    ]
    for name, command in commands:
        write(state,dict(status="running",stage=name))
        print(f"Starting {name}",flush=True)
        with (out/f"{name}.log").open("w",encoding="utf-8") as log:
            result=subprocess.run([sys.executable,"-u","-X","utf8",*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            write(state,dict(status="failed",stage=name,returncode=result.returncode))
            raise RuntimeError(f"{name} failed; see {out/name}.log")
        print(f"Completed {name}",flush=True)
    write(state,dict(status="complete",report=str(out/"完整重跑对比报告.md")))
    print("Full retraining and all routing comparisons complete",flush=True)


if __name__=="__main__":
    main()
