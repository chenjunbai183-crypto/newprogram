"""One-shot expert-free, shared-cost representative gain profiling.

Selection has no label, gain, expert, model, or callback argument. For a fixed
partition it maximizes a discrete diminishing-return coverage objective under
the measured group activation + constant per-row cost, by enumerating the few
waveform groups. It is not a continuous k-center or facility-location solver.
"""
from dataclasses import dataclass
import numpy as np

from .parameter_gain import PARAMETER_GAIN_FEATURE_NAMES


METHODS = ("random", "spatial_random", "representation_only", "state_spatial",
           "no_shared_optimization", "representative_shared")
P_INDEX = PARAMETER_GAIN_FEATURE_NAMES.index("student_probability")
OOD_INDEX = PARAMETER_GAIN_FEATURE_NAMES.index("student_reference_abs_z_mean")


@dataclass
class Selection:
    rows: np.ndarray
    audit: dict
    arrays: dict


def coverage_partition(features, groups, blocks, settings, method):
    n = len(features)
    keys, group_ids = np.unique(groups, return_inverse=True)
    _, block_ids = np.unique(blocks, return_inverse=True)
    representation = np.zeros(n, dtype=np.int64)
    state = np.zeros(n, dtype=np.int64)
    spatial = np.zeros(n, dtype=np.int64)
    metadata = {}
    if method != "state_spatial":
        q25, center, q75 = np.quantile(features, [.25, .5, .75], axis=0)
        scale = q75-q25
        scale = np.where(scale > 1e-12, scale, 1.)
        x = np.clip((features-center)/scale, -settings["robust_clip"], settings["robust_clip"])
        projection = np.random.default_rng(settings["projection_seed"]).normal(size=(25, settings["projection_bits"]))
        projection /= np.linalg.norm(projection, axis=0)
        projected = x @ projection
        cut = np.median(projected, axis=0)
        representation = ((projected > cut).astype(np.int64) * (1 << np.arange(settings["projection_bits"]))).sum(axis=1)
        metadata.update(center=center.tolist(), scale=scale.tolist(), projection_cut=cut.tolist(),
                        projection_seed=settings["projection_seed"])
    if method != "representation_only":
        pbin = np.searchsorted(np.array([.2, .4, .6, .8]), features[:, P_INDEX], side="right")
        ood_cut = np.quantile(features[:, OOD_INDEX], [1/3, 2/3])
        obin = np.searchsorted(ood_cut, features[:, OOD_INDEX], side="right")
        state, spatial = pbin*3+obin, block_ids
        metadata.update(ood_cut=ood_cut.tolist(), probability_cuts=[.2, .4, .6, .8])
    # Group identity is a coverage stratum and a fixed-cost activation key,
    # never an added deployment feature.
    columns = np.column_stack([group_ids, representation, state, spatial])
    cells, cell_ids, counts = np.unique(columns, axis=0, return_inverse=True, return_counts=True)
    return keys, group_ids, cell_ids, counts, dict(cell_keys=cells, representation=representation,
        state=state, spatial=spatial, cell_ids=cell_ids, cell_counts=counts), metadata


def marginal_order(cell_ids, counts, seed, coverage_power=.5):
    """Within each cheap cell, uniformly random identities with decreasing value.

    F(Q)=sum_h (n_h/N)*(1-exp(-q_h/n_h**power)). A virtual row's value is the
    next marginal increment in its cell. Equal values use seeded random ties.
    """
    n = len(cell_ids)
    rng = np.random.default_rng(seed)
    tie = rng.random(n)
    by_cell = np.lexsort((tie, cell_ids))
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    within = np.empty(n, dtype=int)
    within[by_cell] = np.arange(n)-np.repeat(starts, counts)
    tau = counts.astype(float)**coverage_power
    weights = counts/n
    marginal = weights[cell_ids]*(-np.expm1(-1/tau[cell_ids]))*np.exp(-within/tau[cell_ids])
    ranked = np.lexsort((tie, -marginal))
    return ranked, marginal, within


def coverage_score(rows, cell_ids, counts, power=.5):
    q = np.bincount(cell_ids[rows], minlength=len(counts))
    return float(np.sum((counts/counts.sum())*(-np.expm1(-q/(counts.astype(float)**power)))))


def subset_allocate(ranked, marginal, group_ids, setup, row_ms, budget_ms, keys):
    """Enumerate all nonempty group sets and solve their concave row allocation.

    At least one row per enumerated group is forced, so charged setup always
    equals actual setup. Best first marginal per group is safe; then take the
    best remaining marginal prefix. Group count is intentionally bounded.
    """
    ng = len(keys)
    heads = [ranked[np.flatnonzero(group_ids[ranked] == g)[0]] for g in range(ng)]
    best_rows, best_value, best_cost, trace = np.empty(0, int), -1., np.inf, []
    for mask in range(1, 1 << ng):
        active = np.flatnonzero((mask >> np.arange(ng)) & 1)
        fixed = float(setup[active].sum())
        capacity = int(np.floor((budget_ms-fixed+1e-10)/row_ms))
        if capacity < len(active):
            continue
        eligible = ranked[np.isin(group_ids[ranked], active)]
        k = min(capacity, len(eligible))
        forced = np.asarray([heads[g] for g in active], dtype=int)
        remaining = eligible[~np.isin(eligible, forced)]
        rows = np.r_[forced, remaining[:k-len(forced)]]
        value = float(marginal[rows].sum())
        price = fixed+k*row_ms
        trace.append(dict(groups=[str(keys[g]) for g in active], rows=k, cost_ms=price, coverage=value))
        if value > best_value+1e-14 or (abs(value-best_value) <= 1e-14 and price < best_cost):
            best_rows, best_value, best_cost = rows, value, price
    return np.sort(best_rows), trace


def affordable_order(order, group_ids, setup, row_ms, budget_ms):
    opened, selected, spent = set(), [], 0.
    for row in order:
        group = int(group_ids[row])
        price = row_ms+(0. if group in opened else setup[group])
        if spent+price <= budget_ms+1e-10:
            opened.add(group)
            selected.append(int(row))
            spent += price
    return np.sort(np.asarray(selected, dtype=int))


def select_profile(features, groups, blocks, cost, budget_ms, seed, method, settings):
    """Freeze Q from legal training-pool cheap inputs before ANY expert query."""
    x = np.asarray(features, dtype=float)
    groups, blocks = np.asarray(groups).astype(str), np.asarray(blocks).astype(str)
    n = len(x)
    if (x.shape != (n, 25) or not n or not np.isfinite(x).all()
            or groups.shape != (n,) or blocks.shape != (n,) or method not in (*METHODS, "full")
            or not np.isfinite(budget_ms) or budget_ms < 0):
        raise ValueError("Invalid cheap pool, method or budget")
    if ((x[:, P_INDEX] < 0) | (x[:, P_INDEX] > 1)).any():
        raise ValueError("Student probabilities must be in [0,1]")
    keys, group_ids = np.unique(groups, return_inverse=True)
    setup = np.array([cost.setup_ms[g] for g in keys])
    if len(keys) > settings["maximum_enumerated_groups"]:
        raise ValueError("This lightweight enumeration version supports only the configured small group count")
    audit = dict(method=method, seed=seed, target_access=False, warm_start_labels=0,
                 gain_models_fitted_for_selection=0, expert_query_batches=1, evaluated_group_subsets=[])
    arrays = {}
    if budget_ms+1e-10 < setup.min()+cost.row_ms:
        audit.update(status="infeasible_first_group_activation", expert_query_batches=0, modeled_cost_ms=0.)
        return Selection(np.empty(0, dtype=int), audit, arrays)
    if method == "full":
        rows = np.arange(n)
        if cost.total(rows, groups) > budget_ms+1e-8:
            raise ValueError("Full profiling exceeds the specified budget")
    elif method in ("random", "spatial_random"):
        rng = np.random.default_rng(seed)
        if method == "random":
            order = rng.permutation(n)
        else:
            lists = [rng.permutation(np.flatnonzero(blocks == b)) for b in rng.permutation(np.unique(blocks))]
            joined = np.concatenate(lists)
            rank = np.concatenate([np.arange(len(rows)) for rows in lists])
            order = joined[np.argsort(rank, kind="stable")]
        rows = affordable_order(order, group_ids, setup, cost.row_ms, budget_ms)
    else:
        keys, group_ids, cell_ids, counts, arrays, metadata = coverage_partition(x, groups, blocks, settings, method)
        ranked, marginal, within = marginal_order(cell_ids, counts, seed, settings["coverage_power"])
        if method == "no_shared_optimization":
            rows = affordable_order(ranked, group_ids, setup, cost.row_ms, budget_ms)
        else:
            rows, trace = subset_allocate(ranked, marginal, group_ids, setup, cost.row_ms, budget_ms, keys)
            audit["evaluated_group_subsets"] = trace
        arrays.update(within_cell_rank=within, marginal=marginal, priority_order=ranked, group_ids=group_ids)
        audit.update(partition=metadata, total_cells=len(counts), represented_cells=len(np.unique(cell_ids[rows])),
            coverage=coverage_score(rows, cell_ids, counts, settings["coverage_power"]),
            full_coverage=coverage_score(np.arange(n), cell_ids, counts, settings["coverage_power"]))
    price = cost.total(rows, groups)
    if price > budget_ms+1e-8 or len(np.unique(rows)) != len(rows):
        raise AssertionError("Invalid one-shot query plan")
    audit.update(status="ok", modeled_cost_ms=price, selected_rows=len(rows),
                 selected_groups=np.unique(groups[rows]).tolist())
    return Selection(rows, audit, arrays)
