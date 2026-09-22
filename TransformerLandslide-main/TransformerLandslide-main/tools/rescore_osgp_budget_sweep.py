"""Recover the completed sweep after the float32 scoring check failure.

No fitting, selection, calibration choice, or frozen call plan is changed.
Keep the original input manifest and initial failure/source as audit evidence.
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from threadpoolctl import threadpool_limits
import run_osgp_budget_sweep as sweep
from src.paper_experiments import now, read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/osgp_budget_30_100_20260923/run01")
    args = parser.parse_args()
    out = args.output.resolve()
    recovery = out / "scoring_recovery"
    manifest = read(out / "preflight.json")
    old_source = recovery / "run_osgp_budget_sweep_original.py"
    new_source = Path(sweep.__file__).resolve()
    assert sha(old_source) == manifest["input_hashes"][str(new_source)]
    before = 'p = np.where(called, expert["probabilities"], test["student"])'
    after = 'p = np.asarray(np.where(called, expert["probabilities"], test["student"]), dtype=np.float64)'
    original = old_source.read_text(encoding="utf-8")
    assert original.count(before) == 1
    assert original.replace(before, after) == new_source.read_text(encoding="utf-8")
    effective = dict(manifest, input_hashes=dict(manifest["input_hashes"]))
    effective["input_hashes"][str(new_source)] = sha(new_source)
    sweep.check_inputs(effective)
    initial_status = read(recovery / "status_before_fix.json")
    started = time.perf_counter()
    receipt = dict(started_utc=now(), reason="Use float64 probabilities, matching the established paper quality() scorer; keep 1e-12 verification tolerance.",
                   original_source_sha256=sha(old_source), corrected_source_sha256=sha(new_source),
                   recovery_script_sha256=sha(Path(__file__)), model_refits=0, query_or_call_plan_changes=0,
                   original_manifest_preserved=True)
    write(recovery / "receipt.json", receipt)
    try:
        with threadpool_limits(limits=2):
            records, within, summary, checks, scoring_hashes = sweep.verify_and_score(out)
        sweep.check_inputs(effective)
        write(out / "metrics_by_split_seed.json", records)
        write(out / "metrics_by_split.json", within)
        write(out / "summary.json", summary)
        duration = time.perf_counter() - started
        write(out / "verification.json", dict(status="passed", completed_utc=now(), trials=len(records),
              reused_trials=60, new_trials=72, table_rows=len(summary), units=checks,
              query_replay=True, budgets_verified=True, calibration_recomputed_on_queried_rows_only=True,
              all_policies_frozen_before_scoring=True, metrics_independently_recomputed=True,
              previous_raw_summary_reproduced=True, original_data_and_models_unchanged=True,
              source_change="Single float64 scoring cast; recorded in scoring_recovery/receipt.json",
              final_scoring_files_sha256=scoring_hashes, scoring_recovery_seconds=duration))
        sweep.write_report(out, summary, state="已完成，逐样本评分与查询预算核验通过")
        receipt.update(status="complete", completed_utc=now(), wall_seconds=duration)
        write(recovery / "receipt.json", receipt)
        write(out / "status.json", dict(status="complete", started_local=initial_status["started_local"],
              initial_compute_finished_utc=initial_status["failed_utc"], completed_local=datetime.now().astimezone().isoformat(),
              scoring_recovery_seconds=duration, initial_failure_preserved=str(recovery / "status_before_fix.json"),
              report=str(out / sweep.REPORT)))
        print((out / sweep.REPORT).read_text(encoding="utf-8"), flush=True)
        print(f"Verification passed: {len(records)} trials, {len(summary)} table rows; rescore {duration:.2f}s.", flush=True)
    except BaseException as exc:
        receipt.update(status="failed", failed_utc=now(), error=repr(exc), traceback=traceback.format_exc())
        write(recovery / "receipt.json", receipt)
        raise


if __name__ == "__main__":
    main()
