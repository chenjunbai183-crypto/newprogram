"""Pre-call value-of-computation estimation and shared-cost routing.

Expert probabilities occur only in offline gain labels and in execute_plan's
callback. Neither cheap_features nor plan_calls accepts expert predictions.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold


def probabilities(values):
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a finite vector of probabilities in [0, 1].")
    return p


def point_loss(labels, prediction, loss="brier"):
    p, y = probabilities(prediction), np.asarray(labels)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned binary labels.")
    if loss == "brier":
        return (y - p) ** 2
    if loss == "log":
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p))
    raise ValueError("Only decomposable brier/log loss is supported; AUC is not a row label.")


def after_call(student, expert, expert_weight=1.0):
    """One fixed rule, shared by label generation and actual execution."""
    s, e = probabilities(student), probabilities(expert)
    if s.shape != e.shape or not np.isfinite(expert_weight) or not 0 <= expert_weight <= 1:
        raise ValueError("Invalid aligned probabilities or fixed blend weight.")
    return (1 - expert_weight) * s + expert_weight * e


def observed_gain(labels, student, expert, loss="brier", expert_weight=1.0):
    # Preserve negative gains: an expert can make a prediction worse.
    return point_loss(labels, student, loss) - point_loss(
        labels, after_call(student, expert, expert_weight), loss)


CHEAP_FEATURE_NAMES = tuple([f"static_asinh_{i}" for i in range(12)] + [
    "student_probability", "student_entropy", "student_margin",
    "source_abs_z_mean", "source_abs_z_max", "log_station_distance_km",
    "station_distance_missing", "shared_group_fraction", "neighbor_student_mean",
    "neighbor_student_std", "log_neighbor_radius_m"])


def cheap_features(static, student, xy, groups, station_distance_km, source_center,
                   source_scale, neighbors=16):
    """Label-free, expert-free map context; no waveform encoding or PINN outputs.

    Neighborhoods may span an unlabeled deployment map, including an evaluation
    partition. This is a declared transductive feature, never label propagation.
    """
    s, x = probabilities(student), np.asarray(static, dtype=np.float64)
    xy, groups = np.asarray(xy, dtype=np.float64), np.asarray(groups)
    center, scale = np.asarray(source_center), np.asarray(source_scale)
    distance = np.asarray(station_distance_km, dtype=np.float64)
    n = len(s)
    if (not n or x.shape != (n, 12) or xy.shape != (n, 2) or groups.shape != (n,)
            or distance.shape != (n,) or center.shape != (12,) or scale.shape != (12,)
            or not np.isfinite(x).all() or not np.isfinite(xy).all()
            or not np.isfinite(center).all() or not np.isfinite(scale).all()
            or (scale <= 0).any() or neighbors < 1
            or (distance[np.isfinite(distance)] < 0).any()):
        raise ValueError("Invalid cheap map inputs/source-only scaling.")
    z = (x - center) / scale
    clipped = np.clip(s, 1e-12, 1 - 1e-12)
    entropy = -(clipped * np.log(clipped) + (1 - clipped) * np.log1p(-clipped))
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    # Discard the row itself, including coincident-coordinate cases.
    radius, neighbor = cKDTree(xy).query(xy, k=min(n, neighbors + 1))
    if n == 1:
        mean, std, far = s.copy(), np.zeros(n), np.zeros(n)
    else:
        mask = neighbor != np.arange(n)[:, None]
        count = mask.sum(axis=1)
        values = s[neighbor]
        mean = (values * mask).sum(axis=1) / count
        std = np.sqrt(np.maximum(0, (values ** 2 * mask).sum(axis=1) / count - mean ** 2))
        far = radius[:, -1]
    missing = ~np.isfinite(distance)
    result = np.column_stack((np.arcsinh(z), s, entropy, np.abs(s - .5) * 2,
        np.abs(z).mean(axis=1), np.abs(z).max(axis=1),
        np.log1p(np.where(missing, 0, distance)), missing.astype(float), counts[inverse] / n,
        mean, std, np.log1p(far)))
    if result.shape != (n, len(CHEAP_FEATURE_NAMES)) or not np.isfinite(result).all():
        raise ValueError("Nonfinite cheap features.")
    return result


def buffered_folds(blocks, xy, n_splits=4, buffer_m=1000., block_size_m=10000.):
    """Group cross-fitting, excluding the whole held-out grid rectangles + buffer."""
    blocks, xy = np.asarray(blocks), np.asarray(xy, dtype=float)
    if (blocks.ndim != 1 or xy.shape != (len(blocks), 2) or not np.isfinite(xy).all()
            or buffer_m < 0 or block_size_m <= 0 or n_splits < 2):
        raise ValueError("Invalid spatial cross-fit inputs.")
    count = min(n_splits, len(np.unique(blocks)))
    if count < 2:
        raise ValueError("Spatial cross-fitting needs at least two blocks.")
    cells_all = np.floor(xy / block_size_m).astype(np.int64)
    block_cells = []
    for block in np.unique(blocks):
        cells = np.unique(cells_all[blocks == block], axis=0)
        if len(cells) != 1:
            raise ValueError("Each spatial block must identify exactly one projected grid cell.")
        block_cells.append(tuple(cells[0]))
    if len(set(block_cells)) != len(np.unique(blocks)):
        raise ValueError("Different block IDs cannot share one spatial cell.")
    for train, test in GroupKFold(count).split(xy, groups=blocks):
        distance = np.full(len(train), np.inf)
        cells = np.unique(np.floor(xy[test] / block_size_m).astype(np.int64), axis=0)
        for cell in cells:
            lo, hi = cell * block_size_m, (cell + 1) * block_size_m
            delta = np.maximum(np.maximum(lo - xy[train], xy[train] - hi), 0)
            distance = np.minimum(distance, np.linalg.norm(delta, axis=1))
        train = train[distance > buffer_m]
        if len(train) < 8:
            raise ValueError("Too few rows after spatial buffering; do not relax after seeing results.")
        yield train, test


class SparseGainRegressor:
    """Small signed-gain regressor with optional other-event residual shrinkage.

    The guard uses spatial OOF *block mean* overprediction and distance from
    labeled feature support. It is a conservative heuristic, not a coverage or
    safety guarantee under a new earthquake distribution.
    """
    def __init__(self, seed=42, trees=64, min_leaf=12, max_depth=6,
                 prior_blocks=4., guard_quantile=.8):
        self.seed, self.trees, self.min_leaf, self.max_depth = seed, trees, min_leaf, max_depth
        self.prior_blocks, self.guard_quantile = prior_blocks, guard_quantile

    def _forest(self):
        return ExtraTreesRegressor(n_estimators=self.trees, min_samples_leaf=self.min_leaf,
            max_depth=self.max_depth, random_state=self.seed, n_jobs=1)

    def _fit_part(self, x, gain, blocks, prior_prediction):
        weight = (len(np.unique(blocks)) / (len(np.unique(blocks)) + self.prior_blocks)
                  if prior_prediction is not None else 1.)
        target = gain if prior_prediction is None else gain - prior_prediction
        return self._forest().fit(x, target), weight

    def fit(self, x, gain, blocks, xy, prior=None, n_splits=4, buffer_m=1000.):
        x, gain, blocks = np.asarray(x, dtype=float), np.asarray(gain, dtype=float), np.asarray(blocks)
        if (x.ndim != 2 or not len(x) or gain.shape != (len(x),) or blocks.shape != gain.shape
                or not np.isfinite(x).all() or not np.isfinite(gain).all()
                or self.prior_blocks < 0 or not 0 < self.guard_quantile < 1):
            raise ValueError("Invalid gain training data/settings.")
        if prior is self:
            raise ValueError("A transfer prior must be a distinct other-event model.")
        self.prior_ = prior
        base = np.zeros(len(x)) if prior is None else prior.predict(x)
        self.oof_prediction_ = np.full(len(x), np.nan)
        self.fold_id_ = np.full(len(x), -1, dtype=int)
        self.fold_audit_ = []
        for fold, (train, test) in enumerate(buffered_folds(blocks, xy, n_splits, buffer_m)):
            model, weight = self._fit_part(x[train], gain[train], blocks[train],
                                          None if prior is None else base[train])
            self.oof_prediction_[test] = base[test] + weight * model.predict(x[test])
            self.fold_id_[test] = fold
            self.fold_audit_.append({"fold": fold, "train_rows": train.tolist(), "test_rows": test.tolist(),
                "train_blocks": sorted(np.unique(blocks[train]).tolist()),
                "test_blocks": sorted(np.unique(blocks[test]).tolist()), "buffer_m": buffer_m})
        error = self.oof_prediction_ - gain
        if not np.isfinite(error).all():
            raise ValueError("Incomplete spatial OOF predictions.")
        block_errors = [float(error[blocks == block].mean()) for block in np.unique(blocks)]
        self.guard_penalty_ = max(0., float(np.quantile(block_errors, self.guard_quantile)))
        self.model_, self.local_weight_ = self._fit_part(x, gain, blocks, None if prior is None else base)
        self.center_, self.scale_ = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        normalized = (x - self.center_) / self.scale_
        distances = np.empty(len(x))
        for block in np.unique(blocks):
            same = blocks == block
            distances[same] = cKDTree(normalized[~same]).query(normalized[same])[0]
        self.support_radius_ = max(1e-6, float(np.quantile(distances, .95)))
        self.support_tree_ = cKDTree(normalized)
        self.audit_ = {"fit_rows": len(x), "fit_blocks": len(np.unique(blocks)),
            "local_residual_weight": self.local_weight_, "guard_penalty": self.guard_penalty_,
            "guard_quantile": self.guard_quantile, "support_radius": self.support_radius_,
            "spatial_oof_rmse": float(np.sqrt(np.mean(error ** 2))),
            "spatial_oof_mean_bias": float(error.mean()), "buffer_m": buffer_m,
            "guard_is_distribution_free_bound": False}
        return self

    def predict(self, x, guarded=False):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.center_) or not np.isfinite(x).all():
            raise ValueError("Invalid cheap prediction features.")
        prediction = self.local_weight_ * self.model_.predict(x)
        if self.prior_ is not None:
            prediction += self.prior_.predict(x)
        if guarded:
            distance = self.support_tree_.query((x - self.center_) / self.scale_)[0]
            support = np.minimum(1., self.support_radius_ / np.maximum(distance, 1e-12))
            prediction = np.minimum(prediction, (prediction - self.guard_penalty_) * support)
        return prediction


@dataclass(frozen=True)
class CallPlan:
    rows: np.ndarray
    newly_opened_groups: tuple
    modeled_cost: float
    predicted_gain: float
    budget: float


def plan_calls(gain, groups, row_cost, setup_cost, *, budget=np.inf, cost_weight=0., warm_groups=()):
    """Joint positive-surplus group decisions; setup is paid once per bank record.

    With no binding budget this exactly maximizes the separable predicted
    gain - lambda * cost objective. Under a cap, group gain/cost greedy selection
    is a heuristic (not an optimal-knapsack claim). Only selected positions are
    replaced; cached encoding does not imply predictions at other positions.
    """
    gain, groups = np.asarray(gain, dtype=float), np.asarray(groups).astype(str)
    cost = np.broadcast_to(np.asarray(row_cost, dtype=float), gain.shape)
    if (gain.ndim != 1 or groups.shape != gain.shape or not np.isfinite(gain).all()
            or not np.isfinite(cost).all() or (cost <= 0).any()
            or np.isnan(budget) or budget < 0 or not np.isfinite(cost_weight) or cost_weight < 0):
        raise ValueError("Invalid gain, cost, or budget.")
    keys = np.unique(groups)
    setup = {str(k): float(setup_cost[str(k)]) for k in keys}
    if any(not np.isfinite(v) or v < 0 for v in setup.values()):
        raise ValueError("Setup costs must be finite and nonnegative.")
    opened, initial = set(map(str, warm_groups)), set(map(str, warm_groups))
    selected, spent = np.zeros(len(gain), dtype=bool), 0.
    while True:
        best = None
        for group in keys:
            fixed = 0. if group in opened else setup[group]
            candidates = np.flatnonzero((groups == group) & ~selected & (gain > cost_weight * cost))
            if not len(candidates) or fixed >= budget - spent:
                continue
            order = candidates[np.argsort(-gain[candidates] / cost[candidates], kind="stable")]
            cumulative = fixed + np.cumsum(cost[order])
            feasible = cumulative <= budget - spent + 1e-10
            order = order[feasible]
            if not len(order):
                continue
            added_cost = fixed + cost[order].sum()
            value = float(gain[order].sum())
            if value <= cost_weight * added_cost:
                continue
            score = (value - cost_weight * added_cost) / added_cost
            if best is None or score > best[0]:
                best = score, group, order, added_cost
        if best is None:
            break
        _, group, rows, added_cost = best
        selected[rows] = True
        spent += float(added_cost)
        opened.add(group)
    return CallPlan(np.flatnonzero(selected), tuple(sorted(opened - initial)),
                    spent, float(gain[selected].sum()), float(budget))


def execute_plan(student, plan, expert, expert_weight=1.):
    """Invoke a lazy expert ONLY after the plan is fixed, for exactly plan.rows."""
    output = probabilities(student).copy()
    rows = np.asarray(plan.rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows)
            or (rows < 0).any() or (rows >= len(output)).any()):
        raise ValueError("Invalid execution rows.")
    if len(rows):
        output[rows] = after_call(output[rows], expert(rows.copy()), expert_weight)
    return output
