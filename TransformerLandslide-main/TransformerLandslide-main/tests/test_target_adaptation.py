"""Scientific safeguards for the lightweight adaptation experiment."""
import unittest

import numpy as np
from scipy.special import expit

from src.target_adaptation import (fit_bias, fit_f1_threshold, fit_linear, fusion_rows,
                                   fusion_scores, linear_scores, score_metrics)


class TargetAdaptationTests(unittest.TestCase):
    def test_bias_bce_stationarity_and_ranking_preservation(self):
        logits = np.array([-9., -8., -8., -7., -6., -4.])
        labels = np.array([0, 0, 1, 0, 1, 1])
        bias = fit_bias(logits, labels)
        self.assertAlmostEqual(expit(logits+bias).mean(), labels.mean(), places=11)
        self.assertEqual(score_metrics(labels, logits)["auc"], score_metrics(labels, logits+bias)["auc"])
        self.assertEqual(score_metrics(labels, logits)["ap"], score_metrics(labels, logits+bias)["ap"])
        self.assertLess(score_metrics(labels, logits+bias)["bce"], score_metrics(labels, logits)["bce"])

    def test_strict_threshold_with_ties_is_globally_optimal_on_fit_rows(self):
        scores = np.array([3., 3., 1., 1., -2., -2.])
        labels = np.array([1, 0, 1, 1, 0, 0])
        threshold = fit_f1_threshold(scores, labels)
        candidates = [scores.max(), *[np.nextafter(x, -np.inf) for x in np.unique(scores)]]
        best = max(score_metrics(labels, scores, t)["f1"] for t in candidates)
        self.assertEqual(score_metrics(labels, scores, threshold)["f1"], best)
        self.assertEqual(int((scores>threshold).sum()), 4)
        self.assertEqual(score_metrics([0, 1], [0., 0.])["tp"], 0)

    def test_negative_scores_can_have_auc_one_and_f1_zero(self):
        record = score_metrics([0, 0, 1, 1], [-1003., -1002., -1001., -1000.])
        self.assertEqual(record["auc"], 1.)
        self.assertEqual(record["f1"], 0.)

    def test_scaling_and_linear_fit_use_only_provided_training_rows(self):
        x = np.array([[0., 4.], [1., 4.], [2., 4.], [3., 4.]])
        state = fit_linear(x, [0, 0, 1, 1])
        np.testing.assert_allclose(state["mean"], [1.5, 4.])
        np.testing.assert_allclose(state["scale"], [np.sqrt(1.25), 1.])
        before = state["mean"].copy()
        linear_scores(np.array([[1e6, -1e6]]), state)
        np.testing.assert_array_equal(before, state["mean"])

    def test_factorized_waveform_cache_exactly_preserves_linear_decisions(self):
        rng = np.random.default_rng(2)
        cache = {"waveform_features": rng.normal(size=(3, 7)).astype(np.float32),
                 "waveform_map": np.array([0, 2, 1, 0, 2, 1, 1, 2, 0]),
                 "static_features": rng.normal(size=(9, 5)).astype(np.float32)}
        train = np.array([0, 2, 3, 5, 7, 8])
        state = fit_linear(fusion_rows(cache, train), [0, 1, 1, 0, 1, 0])
        test = np.array([6, 1, 4])
        np.testing.assert_allclose(fusion_scores(cache, state, test), linear_scores(fusion_rows(cache, test), state), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
