"""Auditable utilities for the GPET / SCGR / OSGP paper experiments.

No damage router, post-call arbitration, structured risk head, or iterative
acquisition controller is imported by this experiment path.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/repartition_transfer_20260922/run01"
CALIBRATED = ROOT / "results/cost_calibrated_gain_20260922/run01"
OUTPUT = ROOT / "results/paper_supplement_20260922/run01"
DATA = ROOT.parents[1] / "Dataset"
EVENTS = ("noto", "Kaikōura")
SPLITS = (42, 43, 44)
SEEDS = (42, 43, 44)
BUDGETS = (.2, .3, .4, .6, 1.)
ALPHAS = (0., .03125, .0625, .125, .25, .5, 1., 2., 4.)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def quality(y, p):
    y, p = np.asarray(y).reshape(-1), np.asarray(p, float).reshape(-1)
    if y.shape != p.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability output")
    return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                ap=float(average_precision_score(y, p)),
                f1=float(f1_score(y, p > .5, zero_division=0)),
                recall=float(recall_score(y, p > .5, zero_division=0)), n=len(y))


@dataclass(frozen=True)
class SharedCost:
    row_ms: float
    setup_ms: dict

    def __post_init__(self):
        if not np.isfinite(self.row_ms) or self.row_ms <= 0:
            raise ValueError("Positive finite row cost required")
        if any(not np.isfinite(v) or v < 0 for v in self.setup_ms.values()):
            raise ValueError("Finite nonnegative setup costs required")

    def total(self, rows, groups):
        rows = np.asarray(rows, int)
        groups = np.asarray(groups).astype(str)
        return float(len(rows) * self.row_ms + sum(self.setup_ms[g] for g in np.unique(groups[rows])))


def get_unit(split, event, load_expert_answers=True):
    """Only development labels; final inputs are explicitly label-free."""
    base = SOURCE / f"split_{split}"
    expert = base / "base_expert/runs" / event
    final = base / "final" / event
    selected = archive(expert / "selected_rows.npz")
    physical = archive(expert / "physical_parameters.npz")
    np.testing.assert_array_equal(selected["sample_ids"], physical["sample_ids"])
    rowsets = archive(expert / "split_rows.npz")
    pool = archive(final / "gain_pool.npz")
    test = archive(final / "final_cheap_inputs.npz")
    assert not np.intersect1d(selected["row_indices"], test["row_indices"]).size
    probs = {}
    for arm in ("student", "expert"):
        if arm == "expert" and not load_expert_answers:
            probs[arm] = None
            continue
        saved = archive(base / f"base_{arm}/runs" / event / "spatial_evaluation_predictions.npz")
        np.testing.assert_array_equal(saved["row_indices"], pool["row_indices"])
        probs[arm] = saved["probabilities"]
        if arm == "student":
            pool_y = saved["labels"]
        else:
            np.testing.assert_array_equal(pool_y, saved["labels"])
    all_raw = np.load(DATA / event / "covars_extended.npy", mmap_mode="r")
    return dict(base=base, expert_dir=expert, final_dir=final, selected=selected,
                rowsets=rowsets, physical=physical["parameters"], pool=pool,
                test=test, pool_y=pool_y, pool_student=probs["student"],
                pool_expert=probs["expert"], raw=all_raw,
                profile=read(final / "cost_policy.json")["profile"],
                config=read(base / "baseline_config.json"),
                selection=read(base / "final_config.json")["selection"])


def kcenter_profile(features, groups, cost, budget_ms, seed):
    """Exact farthest-first traversal with incremental shared-cost feasibility.

    Adaptation of k-center greedy: robust standardized pre-call features;
    seeded first point; repeatedly pick the farthest affordable point. No
    labels or expert answers. The cost cap is an adaptation, not the original
    equal-cost core-set algorithm or its approximation guarantee.
    """
    x = np.asarray(features, np.float64)
    groups = np.asarray(groups).astype(str)
    if x.ndim != 2 or not np.isfinite(x).all() or len(groups) != len(x) or budget_ms < 0:
        raise ValueError("Invalid k-center inputs")
    q25, center, q75 = np.quantile(x, [.25, .5, .75], axis=0)
    scale = np.where(q75 - q25 > 1e-12, q75 - q25, 1.)
    x = np.clip((x - center) / scale, -4., 4.).astype(np.float32)
    keys, gids = np.unique(groups, return_inverse=True)
    setup = np.array([cost.setup_ms[g] for g in keys])
    opened = np.zeros(len(keys), bool)
    used = np.zeros(len(x), bool)
    distances = np.full(len(x), np.inf, np.float64)
    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(len(x))
    selected, spent = [], 0.
    while True:
        prices = cost.row_ms + np.where(opened[gids], 0., setup[gids])
        eligible = (~used) & (spent + prices <= budget_ms + 1e-9)
        candidates = tie_order[eligible[tie_order]]
        if not len(candidates):
            break
        row = int(candidates[np.argmax(distances[candidates])])
        selected.append(row)
        spent += float(prices[row])
        opened[gids[row]], used[row] = True, True
        delta = x - x[row]
        d2 = np.einsum("ij,ij->i", delta, delta)
        np.minimum(distances, d2, out=distances)
    rows = np.sort(np.asarray(selected, int))
    assert cost.total(rows, groups) <= budget_ms + 1e-8
    return rows, dict(method="cost_feasible_kcenter", target_access=False,
                     exact_farthest_first=True, selected_rows=len(rows),
                     modeled_cost_ms=cost.total(rows, groups), seed=seed)


def plan_scores(scores, groups, profile, alpha, planner="shared", minimum=.01):
    from .calibrated_mean_routing import decoupled_mean_plan
    scores = np.asarray(scores, float)
    cost = SharedCost(profile["row_ms"], profile["setup_ms"])
    lam = float(alpha) * .01 / cost.row_ms
    if planner == "shared":
        plan = decoupled_mean_plan(scores, groups, profile, minimum_gain=minimum, cost_weight=lam)
        rows = plan.rows
    elif planner == "independent":
        # Calibrate one row's cost using the same full-map shared executor.
        average = cost.total(np.arange(len(scores)), groups) / len(scores)
        rows = np.flatnonzero((scores > minimum) & (scores > lam * average))
    else:
        raise ValueError(planner)
    called = np.zeros(len(scores), bool)
    called[rows] = True
    return called, cost.total(rows, groups)


def timed(function, repeats=3, warmup=1):
    measurements, value = [], None
    for i in range(warmup + repeats):
        start = time.perf_counter()
        value = function()
        elapsed = (time.perf_counter() - start) * 1000
        if i >= warmup:
            measurements.append(elapsed)
    return value, dict(median_ms=float(np.median(measurements)),
                       minimum_ms=float(np.min(measurements)),
                       maximum_ms=float(np.max(measurements)), samples_ms=measurements)
