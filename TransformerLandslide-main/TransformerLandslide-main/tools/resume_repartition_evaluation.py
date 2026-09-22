"""Safely resume the interrupted multi-split evaluation without replacing outputs."""
from pathlib import Path
import sys
import subprocess
import os
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
from setup_repartition_transfer import OUT, SEEDS, EVENTS, read
from repartition_final_gain import Runtime, archive, unchanged, seal
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file


def run(script, *args):
    command = [sys.executable, "-u", str(ROOT / "tools" / script), *map(str, args)]
    print("RUN", script, " ".join(map(str, args)), flush=True)
    child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING":"utf-8"},
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    for line in child.stdout:
        print(line, end="", flush=True)
    if child.wait():
        raise subprocess.CalledProcessError(child.returncode, command)


def recover_prediction_freeze(dest):
    """Finish only the seal step after an interruption at the end of predict()."""
    protocol = read(dest / "protocol_lock.json")
    cfg, baseline = protocol["config"], protocol["baseline"]
    unchanged(protocol["input_sha256"])
    unchanged(read(dest / "pre_call_freeze.json")["files_sha256"])
    records = read(dest / "prepared_trials.json")
    builds, deployments = read(dest / "build_benchmark.json"), read(dest / "deployment_benchmark.json")
    assert len(records) == 218 and len(builds) == 18 and len(deployments) == 218
    for event in EVENTS:
        cheap = archive(dest / event / "final_cheap_inputs.npz")
        reference = archive(dest / event / "full_expert_output.npz")["probabilities"]
        rt = Runtime(cfg, baseline, event, cheap["row_indices"])
        np.testing.assert_array_equal(rt.ids, cheap["sample_ids"])
        np.testing.assert_array_equal(rt.groups, cheap["groups"])
        event_records = [r for r in records if r["event"] == event]
        assert len(event_records) == 109
        for r in event_records:
            output = archive(Path(r["path"]) / "output.npz")
            plan = archive(Path(r["path"]) / "pre_call_plan.npz")
            np.testing.assert_array_equal(output["called"], plan["called"])
            np.testing.assert_array_equal(output["row_indices"], cheap["row_indices"])
            np.testing.assert_array_equal(output["final"][~output["called"]], cheap["student"][~output["called"]])
            np.testing.assert_allclose(output["selected_expert"], reference[output["called"]], atol=3e-6, rtol=2e-5)
            np.testing.assert_allclose(output["final"][output["called"]], reference[output["called"]], atol=3e-6, rtol=2e-5)
            assert np.isfinite(output["final"]).all()
        assert sum(r["event"] == event for r in builds) == 9
        assert sum(r["event"] == event for r in deployments) == 109
        rt.verify()
    unchanged(protocol["input_sha256"])
    unchanged(read(dest / "pre_call_freeze.json")["files_sha256"])
    seal(dest, "prediction_freeze.json", dict(status="all_final_probabilities_frozen_before_labels",
        trials=len(records), both_events_complete=True, final_labels_accessed=False,
        deployment_is_real_selected_only_inference=True, all_expert_outputs_used_only_as_frozen_comparator=True,
        recovered_after_process_interruption=True,
        recovery_scope="Verification and missing seal only; no prediction or model file replaced"))
    write_json(dest / "prediction_freeze_recovery.json", dict(completed_utc=utc_now(),
        status="verified_and_sealed", trials_checked=len(records), output_files_replaced=0,
        script_sha256=sha256_file(__file__)))
    print("Recovered prediction freeze without replacing outputs:", dest, flush=True)


def ensure_predictions(seed):
    split = OUT / f"split_{seed}"
    dest = split / "final"
    if not (dest / "protocol_lock.json").exists():
        run("build_repartition_gain_pool.py", "--seed", seed)
        run("repartition_final_gain.py", "--config", split / "final_config.json", "--stage", "prepare")
        run("repartition_final_gain.py", "--config", split / "final_config.json", "--stage", "predict")
    elif not (dest / "prediction_freeze.json").exists():
        recover_prediction_freeze(dest)
    if not (dest / "pre_score_verification.json").exists():
        run("verify_final_holdout_gain.py", "--output", dest, "--stage", "predictions")
    assert not (dest / "label_access.json").exists()


def main():
    receipt_path = OUT / "evaluation_receipt.json"
    receipt = read(receipt_path)
    receipt.update(status="resumed_prediction_phase", resumed_utc=utc_now(),
        resume_script_sha256=sha256_file(__file__), prior_process_interrupted=True)
    write_json(receipt_path, receipt)
    try:
        for seed in SEEDS:
            ensure_predictions(seed)
            receipt["prediction_stages_complete"] = sorted(set(receipt.get("prediction_stages_complete", [])) | {seed})
            write_json(receipt_path, receipt)
        freezes = {str(seed):sha256_file(OUT / f"split_{seed}/final/prediction_freeze.json") for seed in SEEDS}
        global_freeze = OUT / "all_splits_prediction_freeze.json"
        if not global_freeze.exists():
            write_json(global_freeze, dict(created_utc=utc_now(), split_prediction_sha256=freezes,
                all_six_base_models_retrained=True, all_six_final_predictions_frozen=True,
                no_final_scores_opened_in_this_run=True, protocol_sha256=sha256_file(OUT / "protocol_lock.json")))
        else:
            assert read(global_freeze)["split_prediction_sha256"] == freezes
        receipt.update(status="scoring", all_prediction_freezes_sha256=sha256_file(global_freeze))
        write_json(receipt_path, receipt)
        for seed in SEEDS:
            split = OUT / f"split_{seed}"
            dest = split / "final"
            assert sha256_file(dest / "prediction_freeze.json") == freezes[str(seed)]
            if not (dest / "score_receipt.json").exists():
                run("repartition_final_gain.py", "--config", split / "final_config.json", "--stage", "score")
            if not (dest / "metric_verification.json").exists():
                run("verify_final_holdout_gain.py", "--output", dest, "--stage", "scores")
            receipt["score_stages_complete"] = sorted(set(receipt.get("score_stages_complete", [])) | {seed})
            receipt["final_labels_scored"] = True
            write_json(receipt_path, receipt)
        receipt.update(status="complete", completed_utc=utc_now())
        write_json(receipt_path, receipt)
        run("report_repartition_transfer.py")
        write_json(OUT / "completion_driver.json", dict(started_utc=read(OUT / "completion_driver.json")["started_utc"],
            status="complete_after_safe_resume", completed_utc=utc_now(), resume_script_sha256=sha256_file(__file__)))
    except BaseException as exc:
        receipt.update(status="failed_after_resume", error=repr(exc), traceback=traceback.format_exc(), updated_utc=utc_now())
        write_json(receipt_path, receipt)
        raise


if __name__ == "__main__":
    main()
