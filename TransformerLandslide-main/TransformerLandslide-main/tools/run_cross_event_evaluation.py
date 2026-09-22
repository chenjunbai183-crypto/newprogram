"""Freeze Nepal checkpoints and evaluate locked Noto/Kaikoura development areas."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))

import torch
from src.cross_event import lock_splits, run_evaluation, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "params/cross_event_frozen_20260915.json")
    parser.add_argument("--prepare-only", action="store_true", help="Lock label-free geographic partitions without inference.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (output / "worker.lock").open("a+b") as handle:
        # Keep concurrent invocations from replacing a partially written run.
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.prepare_only:
                result = lock_splits(ROOT / config["dataset_root"], output, config["regions"], config["spatial_split"])
                print(json.dumps(result["regions"], ensure_ascii=False, indent=2), flush=True)
            else:
                result = run_evaluation(config, ROOT, progress=lambda message: print(message, flush=True))
                print(json.dumps(result["metrics"], ensure_ascii=False, indent=2), flush=True)
        except BaseException as exc:
            write_json(output / "status.json", {"state": "failed", "updated_utc": utc_now(),
                                                "error_type": type(exc).__name__, "error": str(exc)})
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
