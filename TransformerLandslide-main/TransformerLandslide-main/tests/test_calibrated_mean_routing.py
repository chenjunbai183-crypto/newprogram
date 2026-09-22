import itertools

import numpy as np
import pytest

from src.calibrated_mean_routing import choose_operating_point, decoupled_mean_plan
from src.computation_gain import plan_calls


def test_matches_bruteforce_eligible_shared_cost_objective():
    gains = np.array([.004, .027, .05, .012, .041, -.02])
    groups = np.array(["a", "a", "b", "b", "a", "b"])
    profile = dict(row_ms=.02, setup_ms={"a": .12, "b": .18})
    for lam in (0., .05, .1, .5):
        plan = decoupled_mean_plan(gains, groups, profile, cost_weight=lam)
        best = -np.inf
        for bits in itertools.product((False, True), repeat=len(gains)):
            mask = np.array(bits)
            if (mask & (gains <= .01)).any():
                continue
            cost = mask.sum()*.02 + sum(profile["setup_ms"][g] for g in np.unique(groups[mask]))
            best = max(best, gains[mask].sum() - lam*cost)
        assert np.isclose(plan.predicted_gain-lam*plan.modeled_cost, best)


def test_original_setting_is_identical():
    rng = np.random.default_rng(17)
    gains = rng.normal(.015, .045, 700)
    groups = (np.arange(700) % 3).astype(str)
    profile = dict(row_ms=.02, setup_ms={str(g): float(g+1) for g in range(3)})
    old = plan_calls(gains, groups, .02, profile["setup_ms"], cost_weight=.5)
    new = decoupled_mean_plan(gains, groups, profile, cost_weight=.5)
    np.testing.assert_array_equal(old.rows, new.rows)
    assert old.modeled_cost == new.modeled_cost


def test_zero_price_keeps_floor_and_physical_setup_charge():
    profile = dict(row_ms=1., setup_ms={"a": 100.})
    p = decoupled_mean_plan([-.2, .009, .01, .011], ["a"]*4, profile, cost_weight=0.)
    np.testing.assert_array_equal(p.rows, [3])
    assert p.modeled_cost == 101.


def test_explicit_warm_group_only_waives_its_real_setup():
    profile = dict(row_ms=1., setup_ms={"a": 100., "b": 100.})
    p = decoupled_mean_plan([.02, .02], ["a", "b"], profile, cost_weight=.01, warm_groups=["a"])
    np.testing.assert_array_equal(p.rows, [0])
    assert p.modeled_cost == 1.


def test_near_best_selection_does_not_automatically_choose_student():
    c = [dict(id="s", kind="student", auc=.80, brier=.20, proxy_ms=0.),
         dict(id="a", kind="router", auc=.83, brier=.18, proxy_ms=10.),
         dict(id="b", kind="router", auc=.831, brier=.1795, proxy_ms=20.)]
    assert choose_operating_point(c)["chosen_id"] == "a"
    c[0].update(auc=.830, brier=.180)
    assert choose_operating_point(c)["chosen_id"] == "s"


def test_nonfinite_gains_are_not_silently_masked():
    with pytest.raises(ValueError):
        decoupled_mean_plan([np.nan], ["a"], dict(row_ms=1., setup_ms={"a": 1.}))
