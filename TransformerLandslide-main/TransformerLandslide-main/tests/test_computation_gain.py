"""Scientific contracts: loss differences, pre-call decisions, shared computation."""
import itertools
import unittest

import numpy as np
import torch

from src.computation_gain import (CallPlan, SparseGainRegressor, after_call, buffered_folds,
    cheap_features, execute_plan, observed_gain, plan_calls, point_loss)
from src.cross_event import frozen
from src.gain_expert import LazyWaveformExpert


class GainTests(unittest.TestCase):
    def test_actual_loss_difference_and_fixed_blend(self):
        y, s, e = np.array([1, 0]), np.array([.8, .8]), np.array([.1, .1])
        np.testing.assert_allclose(observed_gain(y, s, e), [-.77, .63])
        for loss in ('brier', 'log'):
            result = observed_gain(y, s, e, loss, .25)
            np.testing.assert_allclose(result, point_loss(y, s, loss) - point_loss(y, .75*s+.25*e, loss))
        with self.assertRaises(ValueError):
            point_loss(y, s, 'auc')

    def test_decision_precedes_expert_and_only_selected_rows_are_called(self):
        s = np.array([.2, .4, .6])
        calls = []
        plan = plan_calls([-.1, .1, -.1], ['a', 'a', 'b'], 1., {'a': 2., 'b': 3.}, budget=3.)
        def expert(rows):
            calls.append(rows.copy())
            return np.array([.9])
        actual = execute_plan(s, plan, expert, .5)
        np.testing.assert_array_equal(calls[0], [1])
        np.testing.assert_allclose(actual, [.2, .65, .6])
        zero = plan_calls([.9]*3, ['a']*3, 1., {'a': 2.}, budget=0.)
        np.testing.assert_array_equal(execute_plan(s, zero, expert), s)
        self.assertEqual(len(calls), 1)

    def test_shared_cost_can_make_joint_call_worthwhile(self):
        # Each row alone has .7 gain vs 1.2 cost; the pair has 1.4 vs 1.3.
        plan = plan_calls([.7, .7], ['a', 'a'], .1, {'a': 1.1}, cost_weight=1.)
        np.testing.assert_array_equal(plan.rows, [0, 1])
        self.assertAlmostEqual(plan.modeled_cost, 1.3)
        self.assertEqual(plan.newly_opened_groups, ('a',))
        warm = plan_calls([.7, .7], ['a', 'a'], .1, {'a': 1.1}, cost_weight=1., warm_groups=['a'])
        self.assertAlmostEqual(warm.modeled_cost, .2)

    def test_uncapped_objective_matches_bruteforce(self):
        rng = np.random.default_rng(8)
        for _ in range(12):
            gains = rng.uniform(-.4, 1., 6)
            costs = rng.uniform(.1, .8, 6)
            groups = np.array(['a', 'a', 'b', 'b', 'c', 'c'])
            setup = {'a': .5, 'b': .8, 'c': .2}
            weight = .4
            plan = plan_calls(gains, groups, costs, setup, cost_weight=weight)
            objective = plan.predicted_gain - weight * plan.modeled_cost
            optimum = max(sum(gains[list(rows)]) - weight * (sum(costs[list(rows)]) +
                sum(setup[g] for g in set(groups[list(rows)]))) for k in range(7)
                for rows in itertools.combinations(range(6), k))
            self.assertAlmostEqual(objective, optimum)

    def test_budget_cap_and_negative_gains(self):
        plan = plan_calls([.8, .3, -.9, .4], ['a','a','b','b'], [2.,1.,1.,1.],
                          {'a': 3., 'b': 1.}, budget=4.)
        self.assertLessEqual(plan.modeled_cost, 4.)
        self.assertNotIn(2, plan.rows)
        self.assertEqual(plan.modeled_cost, sum(np.array([2.,1.,1.,1.])[plan.rows]) +
                         sum({'a':3.,'b':1.}[g] for g in plan.newly_opened_groups))

    def test_cheap_features_are_label_and_expert_free(self):
        import inspect
        self.assertNotIn('expert', inspect.signature(cheap_features).parameters)
        self.assertNotIn('labels', inspect.signature(cheap_features).parameters)
        z = cheap_features(np.zeros((3,12)), [.2,.4,.8], [[0,0],[10,0],[20,0]],
                           ['a','a','b'], [1.,np.nan,3.], np.zeros(12), np.ones(12), neighbors=1)
        np.testing.assert_allclose(z[:, -3], [.4,.2,.4])
        self.assertTrue(np.isfinite(z).all())

    def test_spatial_crossfit_excludes_rectangles_and_buffer(self):
        xy = np.array([[i*10000 + dx, 5000.] for i in range(6) for dx in np.linspace(100,9900,12)])
        blocks = np.repeat([f'b{i}' for i in range(6)], 12)
        seen = []
        for train, test in buffered_folds(blocks, xy, 3, 1000.):
            self.assertFalse(set(blocks[train]) & set(blocks[test]))
            for cell in np.unique(np.floor(xy[test]/10000), axis=0):
                delta = np.maximum(np.maximum(cell*10000-xy[train], xy[train]-(cell+1)*10000), 0)
                self.assertTrue((np.linalg.norm(delta, axis=1)>1000).all())
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(xy))))

    def test_guard_is_conservative_and_serialization_preserves_predictions(self):
        import io
        import joblib
        rng = np.random.default_rng(19)
        x = rng.normal(size=(120,3))
        xy = np.array([[i*20000+5000.,5000.] for i in range(6) for _ in range(20)])
        blocks = np.repeat([f'b{i}' for i in range(6)], 20)
        gain = .2*np.tanh(x[:,0]) + rng.normal(0,.03,len(x))
        model = SparseGainRegressor(trees=8, min_leaf=4).fit(x,gain,blocks,xy)
        probe = np.r_[x, [[100.,100.,100.]]]
        self.assertTrue((model.predict(probe,True)<=model.predict(probe)+1e-15).all())
        stream = io.BytesIO()
        joblib.dump(model, stream)
        stream.seek(0)
        np.testing.assert_array_equal(joblib.load(stream).predict(probe),model.predict(probe))

    def test_lazy_adapter_does_not_encode_uncalled_groups(self):
        from src.parameter_features import ParameterAugmentedTransformer
        params = dict(timefeature=3,timewindow=9,headsize=4,numheads=1,ffdim=4,depth=1,
            trdropoutratio=0.,mlpdroupoutratio=0.,includeconst=True,infeatures=14,
            constdepth=1,constwidth=4,outfeatures=3,mlpunits=[4],pooling='legacy_features')
        # Use the project's complete defaults so this checks its real model.
        import json
        from pathlib import Path
        defaults = json.loads((Path(__file__).parents[1]/'params/paramsCombined.json').read_text())['modelparam']
        defaults.update(params)
        model = frozen(ParameterAugmentedTransformer(defaults))
        waves = np.random.default_rng(1).normal(size=(3,3,9)).astype(np.float32)
        raw = np.ones((4,12),dtype=np.float32)
        provider_rows = []
        def physical(x):
            provider_rows.append(len(x))
            return np.tile([.5,2.],(len(x),1)).astype(np.float32)
        expert = LazyWaveformExpert(model,waves,[0,1,1,2],raw,physical)
        result = expert(np.array([1,2]))
        self.assertEqual(expert.encoded_groups,[1])
        self.assertEqual(expert.predicted_rows,[1,2])
        self.assertEqual(provider_rows,[2])
        expert(np.array([1]))
        self.assertEqual(expert.encoded_groups,[1])
        with torch.inference_mode():
            expected = model(torch.tensor(np.stack([waves[1].T]*2)),torch.tensor(raw[[1,2]]),
                             torch.tensor([[.5,2.],[.5,2.]])).sigmoid().flatten().numpy()
        np.testing.assert_allclose(result,expected,rtol=2e-5,atol=2e-6)
        supplied = np.tile([.5, 2.], (4, 1)).astype(np.float32)
        reuse = LazyWaveformExpert(model, waves, [0,1,1,2], raw, physical_parameters=supplied)
        np.testing.assert_allclose(reuse(np.array([1,2])), expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(reuse.encoded_groups, [1])
        self.assertEqual(reuse.predicted_rows, [1,2])
        self.assertEqual(provider_rows, [2,1])  # Reuse never invokes the inverse provider.
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            LazyWaveformExpert(model, waves, [0,1,1,2], raw, physical, physical_parameters=supplied)

    def test_parameter_gain_uses_both_pre_call_parameters_and_shared_cost(self):
        import inspect
        from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES, parameter_gain_features, mean_gain_plan
        self.assertNotIn('expert', inspect.signature(parameter_gain_features).parameters)
        physical = np.array([[.2, 2.], [.4, 4.], [.6, 6.]])
        features = parameter_gain_features(np.zeros((3,12)), physical, [.2,.4,.8],
            [[0,0],[10,0],[20,0]], [0,0,1], [1.,2.,3.], np.zeros(12), np.ones(12),
            [.2,2.], [.2,2.])
        self.assertEqual(features.shape, (3,25))
        self.assertEqual(len(PARAMETER_GAIN_FEATURE_NAMES), 25)
        np.testing.assert_allclose(features[:,12:14], [[0,0],[1,1],[2,2]])
        class FixedMean:
            def predict(self, x):
                self.seen = x
                return np.array([.011,.03,.011])
        model = FixedMean()
        gains, plan = mean_gain_plan(model, features, [0,0,1],
            {'row_ms':1., 'setup_ms':{'0':1.,'1':1.}}, .01)
        # The first group collectively pays setup; the lone third row cannot.
        np.testing.assert_array_equal(plan.rows, [0,1])
        np.testing.assert_array_equal(model.seen[:,12:14], features[:,12:14])

    def test_router_subset_order_and_zero_budget_do_not_require_expert(self):
        from src.gain_router import GainRouter
        class FixedGain:
            def predict(self,features,guarded=False):
                return np.full(len(features),.2)
        student={'source_center':np.zeros(12),'source_scale':np.ones(12),
            'mean':np.zeros(12),'scale':np.ones(12),'coef':np.ones(12)*.1,'intercept':np.array([0.])}
        router=GainRouter(student,FixedGain(),{'row_ms':1.,'setup_ms':{'0':2.,'1':3.}})
        inputs=dict(static=np.arange(48).reshape(4,12),xy=np.array([[i*100.,0.] for i in range(4)]),
            groups=np.array([0,1,1,0]),station_distance_km=np.ones(4),positions=np.array([3,1]))
        prediction,gain,plan,_=router.plan(**inputs,budget_fraction=0.)
        self.assertEqual(len(plan.rows),0)
        self.assertEqual(prediction.shape,(2,))
        self.assertGreater(prediction[0],prediction[1])
        _,_,full,_=router.plan(**inputs,budget_fraction=1.)
        np.testing.assert_array_equal(full.rows,[0,1])
        self.assertEqual(full.modeled_cost,7.)

    def test_spatial_crossfit_rejects_two_names_for_the_same_cell(self):
        xy=np.tile([5000.,5000.],(24,1))
        blocks=np.repeat(['a','b','c'],8)
        with self.assertRaisesRegex(ValueError,'share one spatial cell'):
            list(buffered_folds(blocks,xy,n_splits=3))


if __name__ == '__main__':
    unittest.main()
