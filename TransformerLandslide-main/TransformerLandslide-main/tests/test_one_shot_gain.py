import itertools
import inspect
import unittest
import numpy as np

from src.active_gain import ProfilingCost
from src.one_shot_gain import (METHODS, P_INDEX, OOD_INDEX, select_profile,
    marginal_order, subset_allocate, coverage_score)


class OneShotTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(projection_bits=6, projection_seed=420, robust_clip=4.,
                             coverage_power=.5, maximum_enumerated_groups=12)
        rng = np.random.default_rng(9)
        self.x = rng.normal(size=(40,25))
        self.x[:,P_INDEX] = rng.random(40)
        self.x[:,OOD_INDEX] = np.abs(self.x[:,OOD_INDEX])
        self.groups = np.array(["a"]*20+["b"]*20)
        self.blocks = np.array(["one","two","three","four"]*10)
        self.cost = ProfilingCost(1.,dict(a=5.,b=7.))

    def test_label_free_interface_and_deterministic_replay(self):
        parameters = set(inspect.signature(select_profile).parameters)
        self.assertTrue(parameters.isdisjoint({"labels","gain","expert","oracle","callback"}))
        for method in METHODS:
            a = select_profile(self.x,self.groups,self.blocks,self.cost,25.,42,method,self.settings)
            b = select_profile(self.x,self.groups,self.blocks,self.cost,25.,42,method,self.settings)
            np.testing.assert_array_equal(a.rows,b.rows)
            self.assertEqual(a.audit["gain_models_fitted_for_selection"],0)
            self.assertEqual(a.audit["warm_start_labels"],0)

    def test_budget_cold_start_and_single_batch(self):
        for budget in (0.,5.9,6.,10.,20.,30.,52.):
            for method in METHODS:
                result = select_profile(self.x,self.groups,self.blocks,self.cost,budget,43,method,self.settings)
                self.assertLessEqual(self.cost.total(result.rows,self.groups),budget+1e-8)
                self.assertEqual(len(result.rows),len(np.unique(result.rows)))
                self.assertEqual(result.audit["expert_query_batches"],int(len(result.rows)>0))
                if budget<6.:
                    self.assertEqual(result.audit["status"],"infeasible_first_group_activation")

    def test_discrete_coverage_optimizer_matches_exhaustive_search(self):
        cells=np.array([0,0,0,1,1,2,2,3])
        counts=np.bincount(cells)
        gids=np.array([0,0,0,0,0,1,1,1])
        ranked,values,_=marginal_order(cells,counts,44)
        for budget in (2.9,3.,4.,6.,9.,14.):
            chosen,_=subset_allocate(ranked,values,gids,np.array([2.,3.]),1.,budget,np.array(["a","b"]))
            best=0.
            for bits in itertools.product((False,True),repeat=len(cells)):
                rows=np.flatnonzero(bits)
                price=len(rows)+sum([2.,3.][g] for g in np.unique(gids[rows]))
                if price<=budget+1e-10:
                    best=max(best,coverage_score(rows,cells,counts))
            self.assertAlmostEqual(coverage_score(chosen,cells,counts),best,places=12)

    def test_partition_and_marginals_consistent(self):
        result=select_profile(self.x,self.groups,self.blocks,self.cost,30.,42,"representative_shared",self.settings)
        a=result.arrays
        self.assertAlmostEqual(a["marginal"][result.rows].sum(),result.audit["coverage"],places=12)
        for cell in np.unique(a["cell_ids"][result.rows]):
            ranks=a["within_cell_rank"][result.rows[a["cell_ids"][result.rows]==cell]]
            np.testing.assert_array_equal(np.sort(ranks),np.arange(len(ranks)))

    def test_full_and_degenerate_features(self):
        x=np.zeros((40,25))
        x[:,P_INDEX]=.5
        result=select_profile(x,self.groups,self.blocks,self.cost,52.,42,"full",self.settings)
        np.testing.assert_array_equal(result.rows,np.arange(40))
        result=select_profile(x,self.groups,self.blocks,self.cost,20.,42,"representative_shared",self.settings)
        self.assertTrue(np.isfinite(result.arrays["marginal"]).all())
        with self.assertRaises(ValueError):
            select_profile(x,self.groups,self.blocks,self.cost,20.,42,"full",self.settings)


if __name__=="__main__":
    unittest.main()
