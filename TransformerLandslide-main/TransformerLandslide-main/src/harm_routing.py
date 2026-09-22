"""Label/expert-free spatial harm planning and selected-only post arbitration.

The online types deliberately cannot carry labels or unexecuted expert outputs.
Offline preparation, evaluation and checkpoint adapters live in other modules.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .computation_gain import plan_calls, probabilities


def readonly(value, dtype=None):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def finite_features(value, width):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected finite [N,{width}] features.")
    return x


def identifiers(value, n, unique=False):
    raw = np.asarray(value)
    if n == 0 and raw.shape == (0,):
        return readonly([], dtype=str)
    if (raw.shape != (n,) or raw.dtype.kind not in "USiu"
            or (raw.dtype.kind in "iu" and (raw < 0).any())):
        raise ValueError("Invalid, missing or negative IDs.")
    ids = raw.astype(str)
    if np.isin(np.char.lower(ids), ["", "nan", "none", "null"]).any():
        raise ValueError("Missing IDs.")
    if unique and len(np.unique(ids)) != n:
        raise ValueError("Duplicate sample IDs.")
    return readonly(ids)


@dataclass(frozen=True, slots=True)
class PreCallBatch:
    sample_ids: np.ndarray
    features: np.ndarray
    student: np.ndarray
    shared_group_ids: np.ndarray
    protection_region_ids: np.ndarray

    def __post_init__(self):
        x, s = finite_features(self.features, 25), probabilities(self.student)
        if len(x) != len(s):
            raise ValueError("Student/features length mismatch.")
        for key, value in (("features", x), ("student", s)):
            object.__setattr__(self, key, readonly(value))
        for key in ("sample_ids", "shared_group_ids", "protection_region_ids"):
            object.__setattr__(self, key, identifiers(getattr(self, key), len(s), key == "sample_ids"))

    def take(self, rows):
        return PreCallBatch(*(getattr(self, name)[rows] for name in self.__slots__))


@dataclass(frozen=True, slots=True)
class SharedCost:
    row_ms: float
    setup_ms: dict
    kappa: float
    warm_groups: tuple = ()

    def __post_init__(self):
        setup = {str(k): float(v) for k, v in self.setup_ms.items()}
        if (not np.isfinite(self.row_ms) or self.row_ms <= 0
                or not np.isfinite(self.kappa) or self.kappa < 0
                or any(not np.isfinite(v) or v < 0 for v in setup.values())):
            raise ValueError("Invalid Brier/ms conversion or cost profile.")
        warm = tuple(sorted(set(map(str, self.warm_groups))))
        if not set(warm) <= set(setup):
            raise ValueError("Unknown warm group.")
        object.__setattr__(self, "setup_ms", MappingProxyType(setup))
        object.__setattr__(self, "warm_groups", warm)

    @classmethod
    def from_profile(cls, profile, minimum_gain=.01, warm_groups=()):
        weight = minimum_gain / float(profile["row_ms"])
        if not np.isclose(weight, profile["cost_weight_brier_per_ms"], rtol=1e-12, atol=0):
            raise ValueError("Baseline Brier/ms conversion changed.")
        if profile["units"] != "milliseconds" or profile["inverse_cost_included"]:
            raise ValueError("Expected incremental milliseconds excluding common inverse.")
        return cls(float(profile["row_ms"]), profile["setup_ms"], weight, tuple(warm_groups))

    def setup(self, group):
        if group not in self.setup_ms:
            raise ValueError(f"Missing setup cost for {group}.")
        return 0. if group in self.warm_groups else self.setup_ms[group]

    def total(self, mask, groups):
        return float(np.count_nonzero(mask) * self.row_ms
                     + sum(self.setup(g) for g in np.unique(groups[mask])))


@dataclass(frozen=True, slots=True)
class SolverSettings:
    minimum_brier_gain: float = .01
    dual_iterations: int = 32
    dual_step_size: float = 20.
    feasibility_tolerance: float = 1e-12
    numerical_tolerance: float = 1e-10

    def __post_init__(self):
        values = (self.minimum_brier_gain, self.dual_step_size,
                  self.feasibility_tolerance, self.numerical_tolerance)
        if (not np.isfinite(values).all() or min(values) < 0
                or not isinstance(self.dual_iterations, int) or self.dual_iterations < 1):
            raise ValueError("Invalid finite solver settings.")


@dataclass(frozen=True, slots=True)
class RoutingPlan:
    called: np.ndarray
    mu: np.ndarray
    harm: np.ndarray
    modeled_cost_ms: float
    trace: tuple
    region_checks: tuple

    def __post_init__(self):
        called = np.asarray(self.called)
        if called.ndim != 1 or called.dtype != bool:
            raise ValueError("Call plan requires a Boolean vector.")
        validate_predictions(self.mu, self.harm, len(called))
        if not np.isfinite(self.modeled_cost_ms) or self.modeled_cost_ms < 0:
            raise ValueError("Invalid plan cost.")
        for key in ("called", "mu", "harm"):
            object.__setattr__(self, key, readonly(getattr(self, key)))


def predict_pre(batch, gain_model, harm_model):
    if not len(batch.student):
        return np.empty(0), np.empty(0)
    return validate_predictions(gain_model.predict(batch.features),
                                harm_model.predict(batch.features), len(batch.student))


def validate_predictions(mu, harm, n):
    mu, harm = np.asarray(mu, dtype=float), np.asarray(harm, dtype=float)
    if (mu.shape != (n,) or harm.shape != (n,) or not np.isfinite(mu).all()
            or not np.isfinite(harm).all() or (np.abs(mu) > 1).any()
            or ((harm < 0) | (harm > 1)).any()):
        raise ValueError("Gain/harm predictions outside finite Brier support.")
    return mu, harm


def region_checks(mask, harm, regions, budget, tolerance):
    """Independent of dual penalties; denominator includes ALL deployment rows."""
    if isinstance(budget, dict) and not set(regions) <= set(budget):
        raise ValueError("Every deployment protection region needs a budget.")
    names = sorted(set(regions) | (set(budget) if isinstance(budget, dict) else set()))
    checks = []
    for name in names:
        in_region = regions == name
        count = int(in_region.sum())
        limit = budget[name] if isinstance(budget, dict) else budget
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError("Budget must be null or finite nonnegative.")
        mean = float(harm[mask & in_region].sum() / count) if count else None
        checks.append(dict(protection_region_id=name, n_region=count, epsilon=limit,
                           predicted_harm=mean, satisfied=bool(count == 0 or limit is None
                           or mean <= limit + tolerance)))
    return checks


def allocate(batch, mu, harm, cost, budget, settings=SolverSettings()):
    """Fixed dual ascent plus deletions only; never claims global optimality.

    kappa equals the OLD 0.01/row_ms. In the normalized formulation this means
    lambda_cost = kappa*C_ref/N, a batch-dependent conversion, not a new penalty.
    Infinite budgets dispatch to the actual old allocator, including its ties.
    """
    n = len(batch.student)
    mu, harm = validate_predictions(mu, harm, n)
    groups, regions = batch.shared_group_ids, batch.protection_region_ids
    for group in np.unique(groups):
        cost.setup(group)
    initial_checks = region_checks(np.zeros(n, bool), harm, regions, budget,
                                   settings.feasibility_tolerance)
    unbounded = all(row["epsilon"] is None for row in initial_checks)
    old = plan_calls(mu, groups, cost.row_ms, dict(cost.setup_ms),
                     cost_weight=cost.kappa, warm_groups=cost.warm_groups)
    original = np.zeros(n, bool)
    original[old.rows] = True
    # With the preserved conversion the old candidate test is exactly mu > .01.
    if abs(cost.kappa * cost.row_ms - settings.minimum_brier_gain) > settings.numerical_tolerance:
        raise ValueError("This version preserves the old local cost/candidate conversion.")
    if unbounded:
        if (original & (mu <= settings.minimum_brier_gain)).any():
            raise ValueError("Legacy floating-point cost boundary conflicts with strict candidate threshold.")
        checks = region_checks(original, harm, regions, budget, settings.feasibility_tolerance)
        return RoutingPlan(original, mu, harm, old.modeled_cost,
                           ({"stage": "infinite_budget_exact_legacy", "selected": old.rows.tolist()},), tuple(checks))
    if isinstance(budget, dict) and not set(regions) <= set(budget):
        raise ValueError("Every deployment protection region needs a budget.")
    beta = {row["protection_region_id"]: 0. for row in initial_checks}
    surplus = mu - cost.kappa * cost.row_ms
    trace, feasible = [], [(0., np.zeros(n, bool), "all_student_fallback")]
    mask = original.copy()
    for iteration in range(settings.dual_iterations):
        value = surplus - np.array([beta[b] for b in regions]) * harm
        mask = np.zeros(n, bool)
        for group in np.unique(groups):
            candidates = (groups == group) & (mu > settings.minimum_brier_gain) & (value > 0)
            if value[candidates].sum() > cost.kappa * cost.setup(group):
                mask |= candidates
        checks = region_checks(mask, harm, regions, budget, settings.feasibility_tolerance)
        objective = float(mu[mask].sum() - cost.kappa * cost.total(mask, groups))
        trace.append(dict(stage="dual", iteration=iteration, beta=dict(beta),
                          selected=np.flatnonzero(mask).tolist(), regions=checks, objective_sum=objective))
        if all(row["satisfied"] for row in checks):
            feasible.append((objective, mask.copy(), f"dual_{iteration}"))
        for row in checks:
            if row["n_region"] and row["epsilon"] is not None:
                b = row["protection_region_id"]
                beta[b] = max(0., beta[b] + settings.dual_step_size *
                              (row["predicted_harm"] - row["epsilon"]))
    # Stable removal: surplus per predicted harm, then lexicographic sample ID.
    # r=0 is never removed to repair a harm constraint.
    for check in region_checks(mask, harm, regions, budget, settings.feasibility_tolerance):
        if check["satisfied"]:
            continue
        b, count, epsilon = check["protection_region_id"], check["n_region"], check["epsilon"]
        candidates = np.flatnonzero(mask & (regions == b) & (harm > 0))
        order = sorted(candidates, key=lambda i: (surplus[i] / harm[i], batch.sample_ids[i]))
        mass = float(harm[mask & (regions == b)].sum())
        removed = []
        for i in order:
            if mass / count <= epsilon + settings.feasibility_tolerance:
                break
            mask[i] = False
            mass -= harm[i]
            removed.append(int(i))
        trace.append(dict(stage="repair_region", region=b, removed=removed))
    # Economics must be rechecked after removal, including groups spanning regions.
    cancelled = []
    for group in np.unique(groups[mask]):
        selected = mask & (groups == group)
        if surplus[selected].sum() <= cost.kappa * cost.setup(group):
            mask[selected] = False
            cancelled.append(group)
    trace.append(dict(stage="repair_group_economics", cancelled_groups=cancelled,
                      selected=np.flatnonzero(mask).tolist()))
    checks = region_checks(mask, harm, regions, budget, settings.feasibility_tolerance)
    if not all(row["satisfied"] for row in checks):
        raise RuntimeError("Deterministic repair failed independent regional feasibility check.")
    feasible.append((float(mu[mask].sum() - cost.kappa * cost.total(mask, groups)), mask, "repaired_last"))
    # Compare only predicted objectives. Stable first-wins ties include the fallback.
    _, mask, source = max(feasible, key=lambda item: item[0])
    trace.append(dict(stage="final", source=source, selected=np.flatnonzero(mask).tolist()))
    return RoutingPlan(mask, mu, harm, cost.total(mask, groups), tuple(trace),
                       tuple(region_checks(mask, harm, regions, budget, settings.feasibility_tolerance)))


@dataclass(frozen=True, slots=True)
class SealedPlan:
    path: Path
    digest: str

    def read(self, sample_ids):
        if sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise ValueError("Pre-call plan changed after sealing.")
        with np.load(self.path, allow_pickle=False) as data:
            if not np.array_equal(data["sample_ids"], sample_ids):
                raise ValueError("Plan/execution sample ID mismatch.")
            called = data["called"].copy()
            if called.dtype != bool or called.shape != (len(sample_ids),):
                raise ValueError("Invalid sealed call mask.")
            return called


def seal_plan(path, batch, plan):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, sample_ids=batch.sample_ids, called=plan.called,
                            mu_pre=plan.mu, harm_pre=plan.harm,
                            shared_group_id=batch.shared_group_ids,
                            protection_region_id=batch.protection_region_ids)
    return SealedPlan(path, sha256(path.read_bytes()).hexdigest())


@dataclass(frozen=True, slots=True)
class ExecutedBatch:
    sample_ids: np.ndarray
    called: np.ndarray
    expert: np.ndarray
    plan_digest: str

    def __post_init__(self):
        called, expert = np.asarray(self.called), np.asarray(self.expert)
        if (called.dtype != bool or called.shape != expert.shape or called.ndim != 1
                or len(self.sample_ids) != len(called) or not np.isnan(expert[~called]).all()):
            raise ValueError("Expert outputs must be NaN at every uncalled position.")
        probabilities(expert[called])
        for key in ("sample_ids", "called", "expert"):
            object.__setattr__(self, key, readonly(getattr(self, key)))


def execute_sealed(batch, sealed, expert_callback):
    called = sealed.read(batch.sample_ids)
    expert = np.full(len(called), np.nan)
    rows = np.flatnonzero(called)
    if len(rows):
        values = probabilities(expert_callback(rows.copy()))
        if len(values) != len(rows):
            raise ValueError("Executor returned wrong number of probabilities.")
        expert[rows] = values
    return ExecutedBatch(batch.sample_ids, called, expert, sealed.digest)


def entropy(p):
    p = np.clip(probabilities(p), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def post_features(features, student, expert):
    x, s, e = finite_features(features, 25), probabilities(student), probabilities(expert)
    if len(x) != len(s) or s.shape != e.shape:
        raise ValueError("Post features require aligned, already available paired predictions.")
    delta = e - s
    return np.column_stack((x, e, delta, np.abs(delta), entropy(e), entropy(e) - entropy(s),
                            ((s > .5) != (e > .5)).astype(float)))


@dataclass(frozen=True, slots=True)
class FrozenOutput:
    called: np.ndarray
    accepted: np.ndarray
    expert: np.ndarray
    post_gain: np.ndarray
    final: np.ndarray

    def __post_init__(self):
        n = len(self.final)
        if (any(np.asarray(getattr(self, key)).shape != (n,) for key in self.__slots__)
                or np.asarray(self.called).dtype != bool or np.asarray(self.accepted).dtype != bool
                or not np.isnan(self.expert[~self.called]).all()
                or not np.isnan(self.post_gain[~self.called]).all()):
            raise ValueError("Invalid frozen output shapes or uncalled outputs.")
        probabilities(self.expert[self.called])
        if np.any(self.accepted & ~self.called):
            raise ValueError("Accepted must be a subset of called.")
        probabilities(self.final)
        for key in self.__slots__:
            object.__setattr__(self, key, readonly(getattr(self, key)))


def arbitrate(batch, executed, model=None, threshold=0.):
    if not np.isfinite(threshold) or not np.array_equal(batch.sample_ids, executed.sample_ids):
        raise ValueError("Invalid post threshold or ID alignment.")
    called = executed.called
    predicted = np.full(len(called), np.nan)
    accepted = called.copy()
    if model is not None and called.any():
        # Only this selected subset ever enters the post model.
        predicted[called] = model.predict(post_features(batch.features[called],
                                                       batch.student[called], executed.expert[called]))
        if not np.isfinite(predicted[called]).all() or (np.abs(predicted[called]) > 1).any():
            raise ValueError("Invalid post Brier gain prediction.")
        accepted[called] = predicted[called] > threshold
    final = batch.student.copy()
    final[accepted] = executed.expert[accepted]
    return FrozenOutput(called, accepted, executed.expert, predicted, final)
