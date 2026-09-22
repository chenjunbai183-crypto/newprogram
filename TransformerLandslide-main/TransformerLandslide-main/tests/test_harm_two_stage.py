"""Scientific boundary, feasibility, execution and Brier contracts."""
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from src.computation_gain import plan_calls
from src.harm_data import evaluation_reference, training_pairs
from src.harm_evaluation import quality, score_output
from src.harm_routing import (ExecutedBatch, PreCallBatch, SharedCost, SolverSettings,
    allocate, arbitrate, execute_sealed, post_features, predict_pre, region_checks, seal_plan)
from src.cross_event import frozen
from src.gain_expert import LazyWaveformExpert


def batch(n, groups=None, regions=None, student=None, ids=None):
    return PreCallBatch(np.array(ids if ids is not None else [f"row{i}" for i in range(n)]),
        np.zeros((n, 25)), np.full(n, .5) if student is None else student,
        np.array(["g"]*n if groups is None else groups, dtype=str),
        np.array(["b"]*n if regions is None else regions, dtype=str))


class CountingPost:
    def __init__(self, values):
        self.values, self.rows = np.asarray(values), []

    def predict(self, x):
        self.rows.append(len(x))
        if x.shape[1] != 31 or len(x) != len(self.values):
            raise AssertionError("Unexpected post input.")
        return self.values


class HarmRoutingTests(unittest.TestCase):
    def setUp(self):
        self.cost = SharedCost(1., {"g": 0.}, .01)

    def test_signed_gain_example(self):
        gain = np.array([.20, -.16] * 20)
        self.assertAlmostEqual(gain.mean(), .02)
        self.assertAlmostEqual(np.maximum(gain, 0).mean(), .10)
        self.assertAlmostEqual(np.maximum(-gain, 0).mean(), .08)

    def test_harm_expectation_is_not_negative_mean_gain(self):
        x = np.zeros((40, 25))
        gain = np.array([.20, -.16] * 20)
        params = dict(n_estimators=3, random_state=420, min_samples_leaf=1)
        mu = ExtraTreesRegressor(**params).fit(x, gain).predict(x)
        harm = ExtraTreesRegressor(**params).fit(x, np.maximum(-gain, 0)).predict(x)
        np.testing.assert_allclose(mu, .02)
        np.testing.assert_allclose(harm, .08)
        self.assertFalse(np.array_equal(harm, np.maximum(-mu, 0)))

    def test_legal_probabilities_and_all_brier_identities(self):
        b = batch(2)
        executed = ExecutedBatch(b.sample_ids, np.ones(2, bool), np.array([.7, .7]), "test")
        output = arbitrate(b, executed, CountingPost([.16, -.24]))
        result, oracle, gain = score_output(np.array([1, 0]), b.student, np.array([.7, .7]), output)
        np.testing.assert_allclose(gain, [.16, -.24])
        self.assertAlmostEqual(result["called_positive_gain_mass"], .08)
        self.assertAlmostEqual(result["called_harm_mass"], .12)
        self.assertAlmostEqual(.25 - result["brier"], .08)
        self.assertAlmostEqual(oracle["direct_brier"] - oracle["brier"], .12)
        self.assertAlmostEqual(oracle["direct_brier"] - result["brier"],
                               result["recovered_harm"] - result["forgone_positive_gain"])
        self.assertTrue(oracle["uses_test_labels"])
        self.assertFalse(oracle["deployable"])

    def test_post_can_reduce_harm_but_worsen_brier(self):
        b = batch(2)
        executed = ExecutedBatch(b.sample_ids, np.ones(2, bool), np.array([.7, .7]), "test")
        direct = arbitrate(b, executed)
        post = arbitrate(b, executed, CountingPost([-.1, -.1]))
        a, _, _ = score_output(np.ones(2), b.student, np.array([.7, .7]), direct)
        p, _, _ = score_output(np.ones(2), b.student, np.array([.7, .7]), post)
        self.assertGreater(p["brier"], a["brier"])
        self.assertEqual(p["called_n"], a["called_n"])
        self.assertEqual(p["accepted_n"], 0)
        self.assertLessEqual(p["accepted_harm_mass"], a["accepted_harm_mass"])

    def test_infinity_dispatches_to_exact_original_allocator(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            b = batch(30, groups=np.repeat(["a", "b", "c"], 10))
            cost = SharedCost(.3, {"a": 1.2, "b": 2., "c": .4}, .01/.3)
            mu, harm = rng.uniform(-.3, .4, 30), rng.uniform(0, .2, 30)
            plan = allocate(b, mu, harm, cost, None)
            old = plan_calls(mu, b.shared_group_ids, .3, dict(cost.setup_ms), cost_weight=.01/.3)
            np.testing.assert_array_equal(np.flatnonzero(plan.called), old.rows)
            self.assertEqual(plan.modeled_cost_ms, old.modeled_cost)

    def test_full_region_denominator(self):
        plan = allocate(batch(2), [.2, -.2], [.1, .3], self.cost, .05)
        np.testing.assert_array_equal(plan.called, [True, False])
        self.assertEqual(plan.region_checks[0]["predicted_harm"], .05)

    def test_zero_budget_retains_zero_harm(self):
        plan = allocate(batch(3), [.2, .3, .4], [0., .2, 0.], self.cost, 0.)
        np.testing.assert_array_equal(plan.called, [True, False, True])

    def test_no_calls_and_empty_regions(self):
        for n in (0, 3):
            plan = allocate(batch(n), np.full(n, -.2), np.zeros(n), self.cost, {"b": 0., "empty": 0.})
            self.assertFalse(plan.called.any())
            self.assertTrue(all(c["satisfied"] for c in plan.region_checks))
            empty = next(c for c in plan.region_checks if c["protection_region_id"] == "empty")
            self.assertIsNone(empty["predicted_harm"])

    def test_small_region_and_explicit_tolerance(self):
        plan = allocate(batch(1), [.1], [.01 + 5e-13], self.cost, .01,
                        SolverSettings(feasibility_tolerance=1e-12))
        self.assertTrue(plan.called[0])

    def test_candidate_threshold_remains_original_mu(self):
        plan = allocate(batch(3), [.009, .01, .011], [0, 0, 0], self.cost, 0.)
        np.testing.assert_array_equal(plan.called, [False, False, True])

    def test_group_economics_rechecked_after_deletion(self):
        cost = SharedCost(1., {"g": 20.}, .01)
        plan = allocate(batch(2), [.21, .11], [.1, .1], cost, .05, SolverSettings(dual_iterations=1))
        self.assertFalse(plan.called.any())
        self.assertIn("g", next(t for t in plan.trace if t["stage"] == "repair_group_economics")["cancelled_groups"])

    def test_shared_groups_can_cross_protection_regions(self):
        plan = allocate(batch(4, regions=["a", "a", "b", "b"]), [.2]*4, [.1]*4,
                        self.cost, {"a": 0., "b": .1}, SolverSettings(dual_iterations=1))
        np.testing.assert_array_equal(plan.called, [False, False, True, True])

    def test_deterministic_ties_use_sample_id(self):
        b = batch(2, ids=["z", "a"])
        settings = SolverSettings(dual_iterations=1)
        first = allocate(b, [.2, .2], [.1, .1], self.cost, .05, settings)
        second = allocate(b, [.2, .2], [.1, .1], self.cost, .05, settings)
        np.testing.assert_array_equal(first.called, [True, False])
        np.testing.assert_array_equal(first.called, second.called)

    def test_warm_setup_cost_state(self):
        cold = SharedCost(1., {"g": 30.}, .01)
        warm = SharedCost(1., {"g": 30.}, .01, ("g",))
        self.assertFalse(allocate(batch(1), [.2], [0], cold, None).called.any())
        result = allocate(batch(1), [.2], [0], warm, None)
        self.assertTrue(result.called.all())
        self.assertEqual(result.modeled_cost_ms, 1.)

    def test_nan_bounds_and_id_errors_are_explicit(self):
        for mu, harm in (([np.nan], [0]), ([0], [-.01]), ([1.1], [0]), ([0], [np.nan])):
            with self.assertRaises(ValueError):
                allocate(batch(1), mu, harm, self.cost, 0.)
        for s in ([np.nan], [1.1], [-.1]):
            with self.assertRaises(ValueError):
                batch(1, student=s)
        for ids in (["same", "same"], ["ok", "nan"]):
            with self.assertRaises(ValueError):
                batch(2, ids=ids)
        with self.assertRaises(ValueError):
            batch(1, groups=["nan"])
        with self.assertRaises(ValueError):
            allocate(batch(1), [.2], [.1], self.cost, -.01)
        with self.assertRaises(ValueError):
            allocate(batch(1), [.2], [.1], self.cost, {"wrong_region": .1})

    def test_online_types_and_planner_exclude_forbidden_fields(self):
        b = batch(2)
        for name in ("labels", "y", "expert", "pE", "gain", "harm"):
            self.assertFalse(hasattr(b, name))
            self.assertNotIn(name, inspect.signature(predict_pre).parameters)
        with self.assertRaises(TypeError):
            allocate(b, [.2, .2], [0, 0], self.cost, None, expert=np.ones(2))
        with self.assertRaises((AttributeError, TypeError)):
            b.y = np.ones(2)
        with self.assertRaises(ValueError):
            b.student[0] = .1

    def test_plan_must_be_saved_and_tamper_is_detected(self):
        b = batch(2)
        plan = allocate(b, [.2, -.2], [0, 0], self.cost, None)
        calls = []
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.npz"
            sealed = seal_plan(path, b, plan)
            def executor(rows):
                self.assertTrue(path.is_file())
                calls.append(rows.tolist())
                return [.7]
            executed = execute_sealed(b, sealed, executor)
            self.assertEqual(calls, [[0]])
            self.assertTrue(np.isnan(executed.expert[1]))
            with self.assertRaises(FileExistsError):
                seal_plan(path, b, plan)
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                execute_sealed(b, sealed, executor)

    def test_post_runs_only_called_rows_and_strict_flip(self):
        b = batch(3, student=[.5, .8, .1])
        executed = ExecutedBatch(b.sample_ids, np.array([True, False, True]), np.array([.7, np.nan, .5]), "test")
        model = CountingPost([0., .1])
        output = arbitrate(b, executed, model)
        self.assertEqual(model.rows, [2])
        np.testing.assert_array_equal(output.accepted, [False, False, True])
        self.assertTrue(np.isnan(output.post_gain[1]))
        features = post_features(b.features[[0, 2]], b.student[[0, 2]], [.7, .5])
        np.testing.assert_array_equal(features[:, -1], [1, 0])
        self.assertEqual(quality(np.array([0, 1]), np.array([.5, .5]))["predicted_positive_fraction"], 0)

    def test_empty_post_never_calls_model(self):
        b, model = batch(2), CountingPost([])
        output = arbitrate(b, ExecutedBatch(b.sample_ids, np.zeros(2, bool), np.full(2, np.nan), "test"), model)
        self.assertEqual(model.rows, [])
        record, _, _ = score_output(np.array([1, 0]), b.student, np.array([.7, .7]), output)
        self.assertIsNone(record["post_rejection_rate"])

    def test_unexecuted_expert_values_rejected(self):
        with self.assertRaises(ValueError):
            ExecutedBatch(np.array(["a"]), np.array([False]), np.array([.9]), "test")

    def test_test_label_perturbation_cannot_change_training_or_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "s").mkdir()
            (root / "e").mkdir()
            b = batch(4)
            data = SimpleNamespace(batch=b, student_folder=root / "s", expert_folder=root / "e",
                                   splits=[(np.array([0, 1]), np.array([2]), np.array([3]))])
            results, final_probabilities, observed_files = [], [], []
            original_load = np.load
            def guarded_load(path, **kwargs):
                observed_files.append(str(path))
                if Path(path).name == "labels.npy" or "final_holdout" in str(path):
                    raise AssertionError("Final holdout or raw labels accessed.")
                return original_load(path, **kwargs)
            for changed in (0, 1):
                for side in ("s", "e"):
                    np.savez(root / side / "spatial_evaluation_predictions.npz",
                        labels=[1, 0, changed, 1-changed], probabilities=[.7]*4)
                with patch("src.harm_data.np.load", side_effect=guarded_load):
                    train, y, e, gain, harm = training_pairs(data, 0)
                # Current V AND buffer labels are changed; allowed labels stay fixed.
                results.append((gain.copy(), harm.copy()))
                params = dict(n_estimators=3, random_state=420, min_samples_leaf=1)
                gain_forest = ExtraTreesRegressor(**params).fit(b.features[train], gain)
                harm_forest = ExtraTreesRegressor(**params).fit(b.features[train], harm)
                post_forest = ExtraTreesRegressor(**params).fit(post_features(b.features[train], b.student[train], e), gain)
                test_batch = b.take(np.array([2]))
                mu, risk = predict_pre(test_batch, gain_forest, harm_forest)
                plan = allocate(test_batch, mu, risk, self.cost, .2)
                executed = ExecutedBatch(test_batch.sample_ids, plan.called, np.where(plan.called, .7, np.nan), "test")
                final_probabilities.append(arbitrate(test_batch, executed, post_forest).final)
                with self.assertRaises(ValueError):
                    evaluation_reference(data, np.array([2]), [])
            for a, bvalue in zip(results[0], results[1]):
                np.testing.assert_array_equal(a, bvalue)
            np.testing.assert_array_equal(final_probabilities[0], final_probabilities[1])
            self.assertTrue(all(Path(p).name == "spatial_evaluation_predictions.npz" for p in observed_files))
        b = batch(1)
        plan = allocate(b, [.2], [.1], self.cost, None)
        executed = ExecutedBatch(b.sample_ids, plan.called, np.array([.7]), "test")
        before, after = arbitrate(b, executed), arbitrate(b, executed)
        np.testing.assert_array_equal(before.final, after.final)
        m0 = score_output(np.array([0]), b.student, np.array([.7]), before)[0]
        m1 = score_output(np.array([1]), b.student, np.array([.7]), after)[0]
        self.assertNotEqual(m0["brier"], m1["brier"])

    def test_caches_are_independent_and_encoding_occurs_once(self):
        class SpyExpert(LazyWaveformExpert):
            def encode(self, group):
                return torch.tensor([group], dtype=torch.float32)

            def row_probabilities(self, rows):
                return np.full(len(rows), .7)
        model = frozen(torch.nn.Linear(1, 1))
        def new_fold():
            return SpyExpert(model, np.zeros((2, 3, 9)), np.array([0, 0, 1]), np.zeros((3, 12)),
                             physical_parameters=np.ones((3, 2)))
        first, second = new_fold(), new_fold()
        first(np.array([0]))
        first(np.array([1]))
        self.assertEqual(first.encoded_groups, [0])
        self.assertEqual(second.cache, {})
        second(np.array([1]))
        self.assertEqual(second.encoded_groups, [0])
        self.assertIsNot(first.cache, second.cache)

    def test_replay_timings_missing_and_post_does_not_refund_calls(self):
        from tools.run_harm_two_stage import run_once
        b = batch(2)
        plan = allocate(b, [.2, .2], [.1, .1], self.cost, None)
        config = {"execution_mode": "replay", "post_threshold": 0., "benchmark": {"batch_size": 256}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "spatial_evaluation_predictions.npz", sample_ids=b.sample_ids, probabilities=[.7, .7])
            data = SimpleNamespace(batch=b, expert_folder=root, cost=self.cost)
            sealed = seal_plan(root / "plan.npz", b, plan)
            direct, direct_log = run_once(data, np.arange(2), b, sealed, plan, "mean_route", None, False,
                                         (None, None, CountingPost([-.1, -.1])), None, config)
            post, post_log = run_once(data, np.arange(2), b, sealed, plan, "mean_route", None, True,
                                     (None, None, CountingPost([-.1, -.1])), None, config)
            np.testing.assert_array_equal(direct.called, post.called)
            self.assertEqual(post_log["called_n"], 2)
            self.assertEqual(post_log["accepted_n"], 0)
            self.assertEqual(post_log["additional_expert_proxy_ms"], direct_log["additional_expert_proxy_ms"])
            for name in ("expert_execution_ms", "total_components_ms", "actual_encoding_count", "actual_local_forward_rows"):
                self.assertIsNone(post_log[name])

    def test_single_class_metric_conventions(self):
        zero, one = quality(np.zeros(2), np.array([.1, .2])), quality(np.ones(2), np.array([.1, .2]))
        self.assertIsNone(zero["auc"])
        self.assertIsNone(zero["ap"])
        self.assertIsNone(one["auc"])
        self.assertEqual(one["ap"], 1.)
        self.assertIsNone(one["fpr"])
        self.assertIn("no positive", zero["undefined_metric_reasons"])

    def test_no_positive_or_no_negative_gain(self):
        b = batch(2)
        executed = ExecutedBatch(b.sample_ids, np.ones(2, bool), np.array([.7, .7]), "test")
        output = arbitrate(b, executed)
        for y in (np.zeros(2), np.ones(2)):
            record, oracle, gain = score_output(y, b.student, np.array([.7, .7]), output)
            self.assertAlmostEqual(record["student_brier"]-record["brier"], gain.mean())
            self.assertAlmostEqual(oracle["direct_brier"]-oracle["brier"], np.maximum(-gain, 0).mean())


if __name__ == "__main__":
    unittest.main()
