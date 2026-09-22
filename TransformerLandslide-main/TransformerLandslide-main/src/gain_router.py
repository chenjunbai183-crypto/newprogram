"""Label-free inference front end for the saved static student and gain model."""
import time

import numpy as np
from scipy.special import expit

from .computation_gain import cheap_features, plan_calls
from .target_adaptation import linear_scores


class GainRouter:
    def __init__(self, student_state, gain_model, cost_profile, *, neighbors=16, guarded=True):
        self.student, self.gain = student_state, gain_model
        self.cost, self.neighbors, self.guarded = cost_profile, neighbors, guarded

    def plan(self, static, xy, groups, station_distance_km, *, positions=None,
             budget_fraction=.25, cost_weight=0., warm_groups=()):
        """Only cheap inputs enter this method. No labels, expert, or PINN provider.

        All static rows define the label-free neighborhood context; positions
        choose the deployment subset. CallPlan rows index this subset's output.
        The budget is a fraction of calling every subset row from current cache.
        """
        if not np.isfinite(budget_fraction) or not 0 <= budget_fraction <= 1:
            raise ValueError('budget_fraction must lie in [0,1].')
        x, groups = np.asarray(static), np.asarray(groups)
        positions = np.arange(len(x)) if positions is None else np.asarray(positions)
        if (positions.ndim != 1 or positions.dtype.kind not in 'iu' or not len(positions)
                or len(np.unique(positions)) != len(positions)
                or (positions<0).any() or (positions>=len(x)).any()):
            raise ValueError('Invalid deployment positions.')
        start = time.perf_counter()
        normalized = np.arcsinh((x-self.student['source_center'])/self.student['source_scale'])
        student = expit(linear_scores(normalized,self.student))
        student_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        features = cheap_features(x,student,xy,groups,station_distance_km,
            self.student['source_center'],self.student['source_scale'],self.neighbors)
        feature_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        gain = self.gain.predict(features[positions],guarded=self.guarded)
        gain_ms = (time.perf_counter()-start)*1000
        warm = set(map(str,warm_groups))
        full_cost = len(positions)*self.cost['row_ms'] + sum(self.cost['setup_ms'][str(group)]
            for group in np.unique(groups[positions]) if str(group) not in warm)
        start = time.perf_counter()
        plan = plan_calls(gain,groups[positions],self.cost['row_ms'],self.cost['setup_ms'],
            budget=full_cost*budget_fraction,cost_weight=cost_weight,warm_groups=warm)
        plan_ms = (time.perf_counter()-start)*1000
        return student[positions],gain,plan,{'student_ms':student_ms,'cheap_features_ms':feature_ms,
            'gain_prediction_ms':gain_ms,'allocation_ms':plan_ms,'full_expert_cost_proxy_ms':full_cost}
