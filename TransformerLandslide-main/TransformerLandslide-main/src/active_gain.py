"""Decision-focused acquisition of gain supervision; no deployment changes.

This module sees only cheap pool inputs and already revealed gain targets.
Unqueried expert probabilities and evaluation labels are not accepted here.
"""
from dataclasses import dataclass
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .parameter_gain import mean_gain_plan


METHODS = ("random", "spatial_random", "gain_uncertainty", "near_threshold",
           "uncertainty_cost", "decision_shared_spatial")


@dataclass(frozen=True)
class ProfilingCost:
    row_ms: float
    setup_ms: dict

    def __post_init__(self):
        if not np.isfinite(self.row_ms) or self.row_ms <= 0:
            raise ValueError("Positive finite row cost required")
        if any(not np.isfinite(v) or v < 0 for v in self.setup_ms.values()):
            raise ValueError("Nonnegative finite setup costs required")

    def total(self, selected, groups):
        groups = np.asarray(groups).astype(str)
        selected = np.asarray(selected)
        return float(len(groups[selected]) * self.row_ms +
                     sum(self.setup_ms[g] for g in np.unique(groups[selected])))

    def minimum(self, groups):
        return min(self.setup_ms[g] for g in np.unique(groups)) + self.row_ms


class FixedPredictions:
    """Adapter that lets every ensemble member use the ORIGINAL full planner."""
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, features):
        if len(features) != len(self.predictions):
            raise ValueError("Prediction scope changed")
        return self.predictions


def decision_statistics(predictions, features, groups, profile, minimum_gain=.01):
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or not np.isfinite(predictions).all():
        raise ValueError("Finite [members,pool_rows] predictions required")
    actions = np.zeros(predictions.shape, dtype=bool)
    for member, values in enumerate(predictions):
        _, plan = mean_gain_plan(FixedPredictions(values), features, groups, profile, minimum_gain)
        actions[member, plan.rows] = True
    q = actions.mean(axis=0)
    return dict(mean=predictions.mean(axis=0), std=predictions.std(axis=0, ddof=1),
                q=q, instability=4*q*(1-q), actions=actions)


def fit_ensemble(features, queried, observed, config, seed, round_id):
    """Bootstrap current Q only; eight small forests, not eight deployment models."""
    if not len(queried) or len(observed) != len(queried):
        raise ValueError("Ensemble needs aligned queried targets")
    predictions, fit_ms, prediction_ms = [], 0., 0.
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_id, 823]))
    for _ in range(config["ensemble_members"]):
        settings = dict(config["gain_model"])
        settings.update(n_estimators=config["ensemble_trees"], random_state=int(rng.integers(2**31-1)))
        boot = rng.integers(len(queried), size=len(queried))
        start = time.perf_counter()
        model = ExtraTreesRegressor(**settings).fit(features[queried[boot]], observed[boot])
        fit_ms += (time.perf_counter()-start)*1000
        start = time.perf_counter()
        predictions.append(model.predict(features))
        prediction_ms += (time.perf_counter()-start)*1000
    return np.asarray(predictions), fit_ms, prediction_ms


def spatial_order(candidates, blocks, rng):
    """Randomized round robin over occupied 10 km blocks, without labels."""
    keys = rng.permutation(np.unique(blocks[candidates]))
    lists = [rng.permutation(candidates[blocks[candidates] == b]) for b in keys]
    # Sorting by within-block index yields a round-robin order.
    rows = np.concatenate(lists) if lists else np.empty(0, dtype=int)
    ranks = np.concatenate([np.arange(len(a)) for a in lists]) if lists else rows
    return rows[np.argsort(ranks, kind="stable")]


def initial_queries(groups, blocks, cost, budget_ms, seed, seed_rows):
    """Common Q0: row-weighted random affordable group, spatially spread rows.

    All six methods receive exactly the same Q0 at the same budget and seed.
    The unavoidable first activation is charged, never given for free.
    """
    groups, blocks = np.asarray(groups), np.asarray(blocks)
    candidates = np.flatnonzero([cost.setup_ms[g] + cost.row_ms <= budget_ms+1e-10 for g in groups])
    if not len(candidates):
        return np.empty(0, dtype=int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 717]))
    group = groups[rng.choice(candidates)]
    rows = np.flatnonzero(groups == group)
    capacity = int(np.floor((budget_ms-cost.setup_ms[group]+1e-10)/cost.row_ms))
    return spatial_order(rows, blocks, rng)[:min(seed_rows, capacity)]


def _ordered_batch(order, queried, groups, blocks, cost, remaining, max_rows,
                   cap=None, utility=None, point_cost=False):
    opened = set(groups[queried])
    selected, counts = [], {}
    available = np.zeros(len(groups), bool)
    available[order] = True
    group_orders = {}
    if point_cost:
        for group in np.unique(groups[order]):
            rows = order[groups[order] == group]
            group_orders[group] = list(rows[::-1])
    while len(selected) < max_rows:
        if point_cost:
            choices = []
            for group, stack in group_orders.items():
                price = cost.row_ms + (0 if group in opened else cost.setup_ms[group])
                if stack and price <= remaining+1e-10:
                    row = stack[-1]
                    choices.append((utility[row]/price, -int(row), group))
            if not choices:
                break
            group = max(choices)[2]
            row = group_orders[group].pop()
        else:
            if not len(order):
                break
            row, order = order[0], order[1:]
        available[row] = False
        block, group = blocks[row], groups[row]
        if cap is not None and counts.get(block, 0) >= cap:
            continue
        price = cost.row_ms + (0 if group in opened else cost.setup_ms[group])
        if price > remaining+1e-10:
            continue
        selected.append(int(row))
        counts[block] = counts.get(block, 0)+1
        remaining -= price
        opened.add(group)
    return np.asarray(selected, dtype=int)


def group_bundle_batch(utility, tie, queried, groups, blocks, cost, remaining, max_rows, cap):
    """Greedy best prefix bundle, with once-per-new-group setup and block caps.

    At each step compare all feasible prefixes (up to max_rows) of each group's
    score-sorted rows. This is a heuristic, not an optimal design guarantee.
    """
    available = np.ones(len(groups), bool)
    available[queried] = False
    opened, chosen, counts = set(groups[queried]), [], {}
    while len(chosen) < max_rows:
        best = None
        for group in np.unique(groups[available]):
            fixed = 0. if group in opened else cost.setup_ms[group]
            capacity = min(max_rows-len(chosen), int(np.floor((remaining-fixed+1e-10)/cost.row_ms)))
            if capacity < 1:
                continue
            candidates = np.flatnonzero(available & (groups == group))
            order = candidates[np.lexsort((tie[candidates], -utility[candidates]))]
            local_counts, eligible = dict(counts), []
            for row in order:
                block = blocks[row]
                if local_counts.get(block, 0) < cap:
                    eligible.append(int(row))
                    local_counts[block] = local_counts.get(block, 0)+1
                    if len(eligible) == capacity:
                        break
            if not eligible:
                continue
            rows = np.asarray(eligible)
            prices = fixed + cost.row_ms*np.arange(1, len(rows)+1)
            density = np.cumsum(utility[rows])/prices
            # Prefer a larger bundle for ties: amortize round-level model fitting.
            top = np.flatnonzero(np.isclose(density, density.max(), rtol=1e-12, atol=1e-14))[-1]
            candidate = (float(density[top]), float(-tie[rows[0]]), rows[:top+1], float(prices[top]))
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            break
        _, _, rows, price = best
        chosen.extend(rows.tolist())
        available[rows] = False
        remaining -= price
        opened.update(groups[rows])
        for b in blocks[rows]:
            counts[b] = counts.get(b, 0)+1
    return np.asarray(chosen, dtype=int)


def acquire(method, queried, groups, blocks, cost, budget_ms, seed, round_id, config, statistics=None):
    """Select the next batch with NO expert callback or unrevealed target input."""
    if method not in METHODS:
        raise ValueError("Unknown acquisition method")
    groups, blocks, queried = np.asarray(groups), np.asarray(blocks), np.asarray(queried, dtype=int)
    available = np.ones(len(groups), bool)
    available[queried] = False
    remaining = budget_ms-cost.total(queried, groups)
    candidates = np.flatnonzero(available)
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_id, 911]))
    tie = rng.random(len(groups))
    fallback = False
    utility = np.zeros(len(groups))
    if method == "random":
        order = rng.permutation(candidates)
    elif method == "spatial_random":
        order = spatial_order(candidates, blocks, rng)
    else:
        if statistics is None:
            raise ValueError("Active acquisition needs predictions from queried-only models")
        if method in ("gain_uncertainty", "uncertainty_cost"):
            utility = statistics["std"].copy()
        elif method == "near_threshold":
            utility = 1/(np.abs(statistics["mean"]-config["minimum_brier_gain"])+1e-8)
        else:
            utility = statistics["instability"].copy()
        if not np.any(utility[candidates] > 1e-14):
            # Predeclared no-information fallback; queried labels are not inspected.
            utility[:] = 1.
            fallback = True
        order = candidates[np.lexsort((tie[candidates], -utility[candidates]))]
    if method == "decision_shared_spatial":
        selected = group_bundle_batch(utility, tie, queried, groups, blocks, cost, remaining,
                                      config["batch_rows"], config["spatial_cap"])
    else:
        selected = _ordered_batch(order, queried, groups, blocks, cost, remaining, config["batch_rows"],
            cap=config["spatial_cap"] if method == "spatial_random" else None,
            utility=utility, point_cost=method == "uncertainty_cost")
    return selected, dict(zero_information_fallback=fallback, selected_utility=utility[selected])
