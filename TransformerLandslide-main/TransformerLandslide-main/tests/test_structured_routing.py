import inspect
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.harm_routing import PreCallBatch, SharedCost
from src.structured_routing import (PolicyNetwork, StratifiedPairs, StructuredRouter, cheap_set_inputs,
    execute_hard_plan, expected_objective, expected_shared_cost, seal_structured_plan, tensor_inputs, train_policy)


def make_batch(n=4, groups=None):
    rng = np.random.default_rng(10)
    return PreCallBatch(np.array([f"row{i}" for i in range(n)]), rng.normal(size=(n, 25)),
        np.linspace(.2, .8, n), np.array(groups if groups is not None else [str(i // 2) for i in range(n)]),
        np.array([f"block{i}" for i in range(n)]))


class StructuredTests(unittest.TestCase):
    def test_analytic_expectation_against_exhaustive_hard_routes(self):
        # Two same-group endpoints and a different-group endpoint; includes
        # unused/empty activated groups. Enumerate every U and every V outcome.
        q = torch.tensor([.3, .7], dtype=torch.float64, requires_grad=True)
        r = torch.tensor([.2, .8, .6], dtype=torch.float64, requires_grad=True)
        group = torch.tensor([0, 0, 1])
        setup, row = torch.tensor([2., 3.], dtype=torch.float64), torch.tensor([.1, .2, .3], dtype=torch.float64)
        y, s, e = [torch.tensor(x, dtype=torch.float64) for x in
                    ([1., 0., 0.], [.3, .7, .4], [.6, .5, .2])]
        pair = (torch.tensor([0, 0]), torch.tensor([1, 2]), torch.tensor([.5, .5], dtype=torch.float64))
        data = dict(index=group, setup=setup, row_cost=row)
        exact, values = expected_objective(q, r, data, y, s, e, pair, beta=.2, cost_weight=.03)
        enumerated = 0.
        expected_brier, expected_rank, expected_cost = 0., 0., 0.
        for ubits in itertools.product([0, 1], repeat=2):
            for vbits in itertools.product([0, 1], repeat=3):
                u, v = torch.tensor(ubits), torch.tensor(vbits)
                weight = torch.prod(torch.where(u.bool(), q, 1 - q)) * torch.prod(torch.where(v.bool(), r, 1 - r))
                mask = u[group] * v
                p = torch.where(mask.bool(), e, s)
                brier = (y - p).square().mean()
                rank = torch.logaddexp(torch.tensor(0.), (p[torch.tensor([1, 2])] - p[0]) / .1).mean()
                cost = (row * mask).sum() + sum(setup[g] for g in range(2) if torch.any(mask[group == g]))
                enumerated = enumerated + weight * (brier + .2 * rank + .03 * cost)
                expected_brier += weight * brier
                expected_rank += weight * rank
                expected_cost += weight * cost
        torch.testing.assert_close(exact, enumerated, atol=1e-12, rtol=1e-12)
        for key, value in zip(("brier", "rank", "cost_ms"), (expected_brier, expected_rank, expected_cost)):
            torch.testing.assert_close(values[key], value, atol=1e-12, rtol=1e-12)
        grad1 = torch.autograd.grad(exact, (q, r), retain_graph=True)
        grad2 = torch.autograd.grad(enumerated, (q, r))
        for a, b in zip(grad1, grad2):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_cost_boundaries_and_empty_groups(self):
        groups = torch.tensor([0, 0, 1])
        setup = torch.tensor([10., 20., 100.])
        rows = torch.tensor([1., 2., 3.])
        q = torch.ones(3)
        for r, expected in (([0., 0., 0.], 0.), ([1., 1., 0.], 13.), ([1., 1., 1.], 36.)):
            self.assertEqual(float(expected_shared_cost(q, torch.tensor(r), groups, setup, rows)), expected)

    def test_hard_expectation_differs_from_soft_ensemble(self):
        y, s, e, t = 1., .1, .9, .5
        self.assertNotAlmostEqual((y - ((1-t)*s+t*e))**2, (1-t)*(y-s)**2+t*(y-e)**2)

    def test_pairs_preserve_global_mass_and_include_both_strata(self):
        labels = np.array([1, 1, 0, 1, 0, 0, 0])
        groups = np.array([0, 0, 0, 1, 1, 1, 1])
        sampler = StratifiedPairs(labels, groups)
        p, n, weights = sampler.sample(2000, np.random.default_rng(9))
        self.assertTrue(np.all(labels[p] == 1) and np.all(labels[n] == 0))
        same = groups[p] == groups[n]
        self.assertAlmostEqual(float(weights[same].sum()), 5/12, places=6)
        self.assertAlmostEqual(float(weights[~same].sum()), 7/12, places=6)
        self.assertAlmostEqual(float(weights.sum()), 1., places=6)
        with self.assertRaises(ValueError):
            StratifiedPairs(np.ones(3), np.zeros(3))

    def router(self, batch, cost):
        mu = np.array([.03, -.02, .08, -.1])[:len(batch.student)]
        x = cheap_set_inputs(batch, mu, cost)["x"]
        model = PolicyNetwork(x.mean(0), np.maximum(x.std(0), .01))
        meta = dict(hidden=24, variant="structured", minimum_gain=.01, prior_scale=.05,
                    gate_temperature=.5, group_threshold=.5, row_threshold=.5)
        return StructuredRouter(model, meta), mu

    def test_label_free_signature_and_permutation_equivariance(self):
        self.assertEqual(list(inspect.signature(StructuredRouter.plan).parameters), ["self", "batch", "mean_gain", "cost"])
        batch, cost = make_batch(), SharedCost(.1, {"0": 1., "1": 2.}, .1)
        router, mu = self.router(batch, cost)
        plan = router.plan(batch, mu, cost)
        order = np.array([2, 0, 3, 1])
        permuted = router.plan(batch.take(order), mu[order], cost)
        np.testing.assert_array_equal(plan.called[order], permuted.called)
        np.testing.assert_allclose(plan.row_probability[order], permuted.row_probability, atol=1e-7)
        self.assertEqual(plan.modeled_cost_ms, permuted.modeled_cost_ms)

    def test_save_load_seal_only_selected_execution_and_tamper(self):
        batch, cost = make_batch(), SharedCost(.1, {"0": 1., "1": 2.}, .1)
        router, mu = self.router(batch, cost)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            router.save(directory / "router.pt")
            loaded = StructuredRouter.load(directory / "router.pt")
            plan = loaded.plan(batch, mu, cost)
            np.testing.assert_array_equal(plan.called, router.plan(batch, mu, cost).called)
            sealed = seal_structured_plan(directory / "plan.npz", batch, plan)
            observed = []
            def callback(rows):
                observed.extend(rows.tolist())
                return np.full(len(rows), .9)
            executed, final = execute_hard_plan(batch, sealed, callback)
            self.assertEqual(observed, np.flatnonzero(plan.called).tolist())
            np.testing.assert_array_equal(final[~plan.called], batch.student[~plan.called])
            np.testing.assert_array_equal(final[plan.called], executed.expert[plan.called])
            self.assertTrue(np.isnan(executed.expert[~plan.called]).all())
            with (directory / "plan.npz").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaises(ValueError):
                execute_hard_plan(batch, sealed, callback)

    def test_empty_online_batch_does_not_execute(self):
        batch, cost = make_batch(), SharedCost(.1, {"0": 1., "1": 2.}, .1)
        router, _ = self.router(batch, cost)
        empty = batch.take(np.array([], dtype=int))
        plan = router.plan(empty, np.empty(0), cost)
        self.assertFalse(plan.called.any())
        with tempfile.TemporaryDirectory() as folder:
            seal = seal_structured_plan(Path(folder) / "empty.npz", empty, plan)
            def forbidden(rows):
                raise AssertionError("No expert call allowed")
            _, final = execute_hard_plan(empty, seal, forbidden)
            self.assertEqual(len(final), 0)

    def test_small_training_keeps_base_arrays_and_reproducibility(self):
        batch = make_batch(4)
        cost = SharedCost(.1, {"0": 1., "1": 2.}, .1)
        y, e, mu = np.array([0, 1, 0, 1]), np.array([.1, .9, .1, .9]), np.zeros(4)
        settings = dict(seed=42, hidden=4, minimum_gain=.01, prior_scale=.05, learning_rate=.01,
            weight_decay=0., cost_multiplier=1., epochs=3, gate_temperature_start=1., gate_temperature_end=.5,
            pairs_per_epoch=16, validation_pairs=16, validation_every=1, rank_temperature=.1, beta=.1,
            threshold_grid=[.5])
        original = batch.student.copy(), e.copy()
        a, selection, trace = train_policy(batch, mu, y, e, cost, settings)
        b, _, _ = train_policy(batch, mu, y, e, cost, settings, fixed_selection=selection)
        np.testing.assert_array_equal(a.plan(batch, mu, cost).called, b.plan(batch, mu, cost).called)
        np.testing.assert_array_equal(original[0], batch.student)
        np.testing.assert_array_equal(original[1], e)
        self.assertEqual(len(trace), 3)


if __name__ == "__main__":
    unittest.main()
