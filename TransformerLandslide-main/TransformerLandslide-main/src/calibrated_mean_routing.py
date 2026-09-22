"""Small configuration layer for the existing shared-cost mean-gain planner.

The gain eligibility floor and time price are independent. Calibration uses
development predictions supplied by the caller; this module never loads data.
"""
import numpy as np

from .computation_gain import plan_calls


def decoupled_mean_plan(gains, groups, cost_profile, *, minimum_gain=.01,
                        cost_weight=0., warm_groups=()):
    gains = np.asarray(gains, dtype=float)
    if (gains.ndim != 1 or not np.isfinite(gains).all()
            or not np.isfinite(minimum_gain) or minimum_gain < 0):
        raise ValueError("Finite gain vector and nonnegative eligibility floor required")
    # Zero is never selected by plan_calls, including when lambda is zero.
    eligible_gain = np.where(gains > minimum_gain, gains, 0.)
    return plan_calls(eligible_gain, groups, cost_profile["row_ms"],
        cost_profile["setup_ms"], cost_weight=cost_weight, warm_groups=warm_groups)


def choose_operating_point(candidates, *, auc_tolerance=.002, brier_tolerance=.001):
    """Choose cheapest of the predeclared near-best development candidates.

    First stay within auc_tolerance of the best candidate AUC. Within that set,
    stay within brier_tolerance of its minimum Brier, then minimize real proxy
    cost. An explicit student candidate makes zero-call selection possible.
    """
    if (not candidates or not np.isfinite(auc_tolerance) or auc_tolerance < 0
            or not np.isfinite(brier_tolerance) or brier_tolerance < 0):
        raise ValueError("Nonempty candidates and nonnegative tolerances required")
    for r in candidates:
        if not all(np.isfinite(r[k]) for k in ("auc", "brier", "proxy_ms")) or r["proxy_ms"] < 0:
            raise ValueError("Finite candidate metrics and nonnegative cost required")
    best_auc = max(r["auc"] for r in candidates)
    auc_set = [r for r in candidates if r["auc"] >= best_auc - auc_tolerance - 1e-12]
    best_brier = min(r["brier"] for r in auc_set)
    feasible = [r for r in auc_set if r["brier"] <= best_brier + brier_tolerance + 1e-12]
    chosen = min(feasible, key=lambda r: (r["proxy_ms"], r["kind"] != "student", r["brier"], -r["auc"], r["id"]))
    return dict(chosen_id=chosen["id"], best_auc=best_auc, brier_reference=best_brier,
                auc_floor=best_auc-auc_tolerance, brier_ceiling=best_brier+brier_tolerance,
                feasible_ids=[r["id"] for r in feasible])
