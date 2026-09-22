"""Twenty development-only trials per tree/input, followed by all-resource refit.

Training and scoring are separate commands. Previously inspected evaluation
regions are exploratory. Existing checkpoints and results are read-only.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "MLP-PINN")]
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits
from src.paper_experiments import (DATA, EVENTS, OUTPUT, SOURCE, SPLITS, archive,
    get_unit, now, quality, read, sha, timed, write)
from src.computation_gain import buffered_folds
warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)


def candidates(kind):
    rng = np.random.default_rng(20260922)
    result = []
    for index in range(20):
        source_weight = 0. if index < 10 else (.1 if index < 15 else 1.)
        common = dict(learning_rate=float(rng.choice([.02, .05, .1])))
        if kind == "LightGBM":
            depth = int(rng.choice([4, 6, 8, 10]))
            params = dict(**common, num_leaves=min(int(rng.choice([15, 31, 63])), 2**depth),
                          max_depth=depth, min_child_samples=int(rng.choice([20, 50, 100, 200])),
                          colsample_bytree=float(rng.choice([.7, .85, 1.])),
                          reg_lambda=float(rng.choice([.1, 1., 5., 10.])))
        else:
            params = dict(**common, depth=int(rng.choice([4, 5, 6, 7, 8])),
                          l2_leaf_reg=float(rng.choice([1., 3., 5., 10.])))
        result.append(dict(index=index, source_weight=source_weight, parameters=params))
    return result


def model_for(kind, params, iterations=800):
    if kind == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params, n_estimators=iterations, random_state=420,
                              n_jobs=2, verbosity=-1, deterministic=True, force_col_wise=True)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**params, iterations=iterations, random_seed=420,
                              thread_count=2, verbose=False, allow_writing_files=False,
                              loss_function="Logloss", eval_metric="BrierScore")


def predict_tree(model, x):
    if model.__class__.__module__.startswith("catboost"):
        return model.predict_proba(x, thread_count=2)[:, 1]
    return model.predict_proba(x)[:, 1]


def source_data(d):
    import torch
    from src.checkpoint import read_checkpoint
    from src.dataset_bundle import STATIC_FEATURES
    from mlp_pinn.inversion import load_inverse
    protocol = read(d["expert_dir"] / "protocol.json")
    payload = read_checkpoint(protocol["source_checkpoint"])
    metadata = payload["metadata"]
    if "train_indices" not in metadata:
        raise ValueError("Source training IDs must be verified, never silently use all Nepal labels")
    ids = np.asarray(metadata["train_indices"], int)
    x = np.asarray(np.load(DATA / "Nepal/covars_extended.npy", mmap_mode="r")[ids], np.float32)
    y = np.load(DATA / "Nepal/labels.npy", mmap_mode="r")[ids].reshape(-1)
    inverse, prep, _ = load_inverse(d["expert_dir"] / "inverse_parameters.pt", device="cpu")
    inverse.eval()
    physical = []
    with torch.inference_mode():
        for start in range(0, len(x), 1024):
            encoded = prep.transform(pd.DataFrame(x[start:start+1024], columns=STATIC_FEATURES))["encoded_features"]
            physical.append(inverse(torch.as_tensor(encoded, dtype=torch.float32)).numpy())
    return x, np.concatenate(physical), y, ids


def split_data(d):
    pool = d["pool"]
    tr, va = next(iter(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.)))
    rows = d["selected"]["row_indices"]
    train_rows = np.r_[d["rowsets"]["classifier_optimization"],
                       d["rowsets"]["classifier_selection"], pool["row_indices"][tr]]
    val_rows = pool["row_indices"][va]
    lookup = {int(r): i for i, r in enumerate(rows)}
    train = np.array([lookup[int(r)] for r in train_rows])
    val = np.array([lookup[int(r)] for r in val_rows])
    assert not np.intersect1d(train_rows, val_rows).size
    assert not np.intersect1d(rows, d["test"]["row_indices"]).size
    # DB is already separated from DG by the archived 1 km internal buffer.
    return train, val


def train_unit(split, event):
    import torch
    torch.set_num_threads(2)
    d = get_unit(split, event, load_expert_answers=False)
    dest = OUTPUT / "external" / f"split_{split}" / event
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / name / "receipt.json").exists()
           for name in ("LightGBM-12", "LightGBM-14", "CatBoost-12", "CatBoost-14")):
        return
    train, val = split_data(d)
    rows = d["selected"]["row_indices"]
    row_lookup = {int(r): i for i, r in enumerate(rows)}
    pool_positions = np.array([row_lookup[int(r)] for r in d["pool"]["row_indices"]])
    raw, y = np.asarray(d["raw"][rows]), d["selected"]["labels"].reshape(-1)
    src_raw, src_physical, src_y, src_ids = source_data(d)
    test_raw = np.asarray(d["raw"][d["test"]["row_indices"]])
    np.savez_compressed(dest / "tuning_split.npz", training_rows=rows[train], validation_rows=rows[val],
                        refit_rows=rows, source_training_rows=src_ids)
    inputs = [d["expert_dir"] / f for f in ("split_rows.npz", "selected_rows.npz", "physical_parameters.npz", "inverse_parameters.pt")]
    inputs += [d["final_dir"] / "final_cheap_inputs.npz", DATA/event/"covars_extended.npy",
               DATA/"Nepal/covars_extended.npy", DATA/"Nepal/labels.npy"]
    identity = {str(p): sha(p) for p in inputs}
    for kind in ("LightGBM", "CatBoost"):
        for width in (12, 14):
            folder = dest / f"{kind}-{width}"
            if (folder / "receipt.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            x = raw if width == 12 else np.column_stack([raw, d["physical"]])
            xs = src_raw if width == 12 else np.column_stack([src_raw, src_physical])
            xt = test_raw if width == 12 else np.column_stack([test_raw, d["test"]["physical_parameters"]])
            trials = candidates(kind)
            write(folder / "search_lock.json", dict(created_utc=now(), candidates=trials,
                validation="first buffered spatial fold of DG; no DB inverse fitting labels in validation",
                selection="minimum validation Brier then fewer trees then trial index", threshold=.5,
                final_refit="all DB+DV+DG labels, excluding original spatial buffers and final evaluation",
                early_stopping_rounds=50, max_iterations=800, feature_count=width,
                target_tune_training_n=len(train), target_validation_n=len(val), target_refit_n=len(rows),
                source_available_n=len(src_ids), source_use="target-only and weighted Nepal train_indices candidates",
                evaluation_status="exploratory existing overlapping spatial partitions", inputs_sha256=identity))
            scores = read(folder / "search_results.json") if (folder / "search_results.json").exists() else []
            started = time.perf_counter()
            for spec in trials:
                if any(r["index"] == spec["index"] for r in scores):
                    continue
                xtune, ytune, weights = x[train], y[train], np.ones(len(train))
                if spec["source_weight"]:
                    xtune, ytune = np.vstack([xtune, xs]), np.r_[ytune, src_y]
                    weights = np.r_[weights, np.full(len(src_y), spec["source_weight"])]
                model = model_for(kind, spec["parameters"])
                before = time.perf_counter()
                if kind == "LightGBM":
                    from lightgbm import early_stopping
                    def brier_eval(labels, predictions):
                        return "brier", float(np.mean((labels - predictions)**2)), False
                    model.set_params(metric="None")
                    model.fit(xtune, ytune, sample_weight=weights, eval_set=[(x[val], y[val])],
                              eval_metric=brier_eval, callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
                    iterations = int(model.best_iteration_ or 800)
                else:
                    model.fit(xtune, ytune, sample_weight=weights, eval_set=(x[val], y[val]),
                              early_stopping_rounds=50, use_best_model=True)
                    iterations = int(model.tree_count_)
                p = predict_tree(model, x[val])
                result = dict(**spec, iterations=iterations, seconds=time.perf_counter()-before,
                              validation_brier=float(brier_score_loss(y[val], p)))
                scores.append(result)
                write(folder / "search_results.json", scores)
                if (spec["index"]+1) % 5 == 0:
                    print(f"{split} {event} {kind}-{width} search {spec['index']+1}/20", flush=True)
            chosen = min(scores, key=lambda r: (r["validation_brier"], r["iterations"], r["index"]))
            xx, yy, weights = x, y, np.ones(len(y))
            if chosen["source_weight"]:
                xx, yy = np.vstack([x, xs]), np.r_[y, src_y]
                weights = np.r_[weights, np.full(len(src_y), chosen["source_weight"])]
            model = model_for(kind, chosen["parameters"], chosen["iterations"])
            before = time.perf_counter()
            model.fit(xx, yy, sample_weight=weights)
            refit_seconds = time.perf_counter()-before
            joblib.dump(model, folder / "model.joblib")
            p, timing = timed(lambda: predict_tree(model, xt))
            np.savez_compressed(folder / "frozen_predictions.npz", row_indices=d["test"]["row_indices"], probabilities=p)
            np.savez_compressed(folder / "frozen_pool_predictions.npz", row_indices=d["pool"]["row_indices"],
                                probabilities=predict_tree(model, x[pool_positions]))
            # Preserve independent validation predictions from the tuned (pre-refit) model for selection of a cheap path.
            write(folder / "receipt.json", dict(event=event, split=split, model=f"{kind}-{width}",
                chosen=chosen, search_trials=len(scores), refit_seconds=refit_seconds,
                total_training_seconds=sum(r["seconds"] for r in scores)+refit_seconds, inference_kernel=timing,
                predictions_sha256=sha(folder/"frozen_predictions.npz"), frozen_utc=now(),
                final_labels_accessed=False, threshold=.5,
                source_training_rows_used=len(src_ids) if chosen["source_weight"] else 0))
            print(f"FROZEN {split} {event} {kind}-{width}: dev Brier={chosen['validation_brier']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=SPLITS)
    parser.add_argument("--event", choices=EVENTS)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        for split in ([args.split] if args.split else SPLITS):
            for event in ([args.event] if args.event else EVENTS):
                train_unit(split, event)


if __name__ == "__main__":
    main()
