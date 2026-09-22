import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from src.active_gain import (ProfilingCost, acquire, decision_statistics, fit_ensemble,
                             initial_queries, group_bundle_batch)
from src.active_gain_oracle import HiddenGainOracle


class ActiveGainTests(unittest.TestCase):
    def setUp(self):
        self.groups = np.array(["a"]*6+["b"]*6)
        self.blocks = np.array(["x", "y"]*6)
        self.cost = ProfilingCost(1., {"a":5., "b":5.})
        self.config = dict(batch_rows=8, spatial_cap=2, minimum_brier_gain=.01,
            ensemble_members=8, ensemble_trees=3,
            gain_model=dict(n_estimators=64, max_depth=6, min_samples_leaf=2, random_state=420, n_jobs=1))

    def test_cold_first_group_is_never_free(self):
        self.assertEqual(len(initial_queries(self.groups,self.blocks,self.cost,5.99,42,128)),0)
        q = initial_queries(self.groups,self.blocks,self.cost,8.,42,128)
        self.assertEqual(len(q),3)
        self.assertEqual(self.cost.total(q,self.groups),8.)
        np.testing.assert_array_equal(q,initial_queries(self.groups,self.blocks,self.cost,8.,42,128))

    def test_full_planner_disagreement_includes_fixed_group_fee(self):
        groups = np.array(["a","a","b","b"])
        profile = dict(row_ms=1., setup_ms={"a":10.,"b":0.})
        predictions = np.array([[.04,.04,.02,.00],[.08,.08,.00,.02]])
        stats = decision_statistics(predictions,np.zeros((4,25)),groups,profile)
        # All a rows exceed .01, but first member cannot cover .1 setup penalty.
        np.testing.assert_array_equal(stats["q"],np.full(4,.5))
        np.testing.assert_array_equal(stats["instability"],np.ones(4))

    def test_group_bundle_can_amortize_fixed_cost(self):
        groups = np.array(["a"]+["b"]*6)
        blocks = np.array([str(i) for i in range(7)])
        cost = ProfilingCost(1.,{"a":0.,"b":2.})
        # Individually b=1/(2+1)<a=.4; six b rows jointly give 6/8>.4.
        chosen = group_bundle_batch(np.array([.4]+[1.]*6),np.arange(7),np.empty(0,int),
            groups,blocks,cost,8.,6,4)
        np.testing.assert_array_equal(chosen,np.arange(1,7))

    def test_all_acquisitions_obey_budget_and_no_duplicates(self):
        from src.active_gain import METHODS
        q=np.array([0,1])
        stats=dict(mean=np.linspace(-.1,.1,12),std=np.linspace(.01,.2,12),instability=np.ones(12))
        for method in METHODS:
            rows,_=acquire(method,q,self.groups,self.blocks,self.cost,15.,42,1,self.config,stats)
            self.assertFalse(np.intersect1d(q,rows).size)
            self.assertEqual(len(rows),len(np.unique(rows)))
            self.assertLessEqual(self.cost.total(np.r_[q,rows],self.groups),15.+1e-10)
            if method in ("spatial_random","decision_shared_spatial"):
                self.assertLessEqual(np.unique(self.blocks[rows],return_counts=True)[1].max(),2)

    def test_zero_disagreement_fallback_and_warm_cost(self):
        q=np.arange(6)
        stats=dict(instability=np.zeros(12))
        rows,audit=acquire("decision_shared_spatial",q,self.groups,self.blocks,self.cost,18.,42,1,self.config,stats)
        self.assertTrue(audit["zero_information_fallback"])
        self.assertEqual(len(rows),2)
        self.assertEqual(self.cost.total(np.r_[q,rows],self.groups),18.)

    def test_ensemble_only_trains_revealed_targets(self):
        x=np.random.default_rng(1).normal(size=(12,25))
        queried=np.arange(4)
        full=np.linspace(-.2,.2,12)
        before=fit_ensemble(x,queried,full[queried],self.config,42,1)[0]
        full[4:]=999
        after=fit_ensemble(x,queried,full[queried],self.config,42,1)[0]
        np.testing.assert_array_equal(before,after)

    def test_oracle_requires_receipt_legal_queries_and_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,p in (("s",[.2,.3,.4,.5]),("e",[.1,.7,.8,.6])):
                (root/name).mkdir()
                np.savez(root/name/"spatial_evaluation_predictions.npz",labels=[0,1,1,0],probabilities=p)
            data=SimpleNamespace(splits=[(np.array([0,2]),np.array([1]),np.array([3]))],
                cost=SimpleNamespace(row_ms=1.,setup_ms={"a":5.,"b":5.}),
                batch=SimpleNamespace(student=np.array([.2,.3,.4,.5]),shared_group_ids=np.array(["a","a","b","b"])),
                student_folder=root/"s",expert_folder=root/"e")
            oracle=HiddenGainOracle(data,0,6.)
            receipt=root/"q.npz"
            with self.assertRaises(ValueError):
                oracle.reveal(np.array([0]),receipt)
            np.savez(receipt,selected_local_positions=[0])
            np.testing.assert_allclose(oracle.reveal(np.array([0]),receipt),[.03])
            with self.assertRaises(ValueError):
                oracle.reveal(np.array([0]),receipt)
            np.savez(receipt,selected_local_positions=[1])
            with self.assertRaises(ValueError):
                oracle.reveal(np.array([1]),receipt)
            with self.assertRaises(ValueError):
                oracle.reveal(np.array([2]),receipt)
            self.assertEqual(oracle.revealed_n,1)


if __name__ == "__main__":
    unittest.main()
