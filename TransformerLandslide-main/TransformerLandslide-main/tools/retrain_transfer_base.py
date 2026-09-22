"""Rerun the original target inverse/expert/student training into a fresh tree.

Only original module output locations are rebound. Model code, seeds, splits,
epochs, and checkpoint selection rules are unchanged.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cross_event import utc_now, write_json
from src.dataset_bundle import sha256_file


class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, value):
        self.file.write(value)
        self.file.flush()
        return self.stream.write(value)

    def flush(self):
        self.file.flush()
        self.stream.flush()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True, choices=("noto", "Kaikōura"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    protocol_path = out/"protocol_lock.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    for path, digest in protocol["training_source_sha256"].items():
        assert sha256_file(path) == digest, f"Training source changed: {path}"
    event_log = out/"base_retraining"/args.event
    event_log.mkdir(parents=True, exist_ok=False)
    for arm in ("expert", "student"):
        if (out/f"base_{arm}"/"runs"/args.event).exists():
            raise FileExistsError("Rerun requires new target-training folders")
    log = (event_log/"training.log").open("w", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    started = time.perf_counter()
    audit = dict(event=args.event, started_utc=utc_now(), status="running",
                 protocol_sha256=sha256_file(protocol_path), wrapper_sha256=sha256_file(__file__),
                 source_nepal_training_resumed=False, target_inverse_retrained=True,
                 target_expert_adaptation_retrained=True, target_student_retrained=True,
                 harm_router_executed=False, structured_router_executed=False,
                 base_seed=420, final_holdout_access=False)
    write_json(event_log/"receipt.json", audit)
    try:
        expert = module("rerun_original_target_expert", ROOT/protocol["expert_training_script"])
        expert.OUT = out/"base_expert"
        before = time.perf_counter()
        expert.run(args.event, smoke=False)
        audit["expert_and_inverse_wall_seconds"] = time.perf_counter()-before
        write_json(event_log/"receipt.json", audit)
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        student = module("rerun_original_target_student", ROOT/protocol["student_training_script"])
        student.PAIRED, student.OUT = out/"base_expert", out/"base_student"
        before = time.perf_counter()
        student.run(args.event, smoke=False)
        audit["student_wall_seconds"] = time.perf_counter()-before
        for path, digest in protocol["training_source_sha256"].items():
            assert sha256_file(path) == digest, f"Training source changed: {path}"
        audit.update(status="complete", completed_utc=utc_now(),
                     elapsed_seconds=time.perf_counter()-started, original_training_code_unchanged=True)
        write_json(event_log/"receipt.json", audit)
    except BaseException as exc:
        audit.update(status="failed", error=repr(exc), traceback=traceback.format_exc(),
                     elapsed_seconds=time.perf_counter()-started)
        write_json(event_log/"receipt.json", audit)
        raise


if __name__ == "__main__":
    main()
