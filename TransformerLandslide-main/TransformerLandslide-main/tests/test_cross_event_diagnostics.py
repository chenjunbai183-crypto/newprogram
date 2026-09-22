"""Tests for the scientific interpretation of pair AUC and a one-feature intervention."""
import sys
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.diagnose_cross_event import pair_wins
from tools.run_precipitation_sensitivity import replace_one_feature


class DiagnosticTests(unittest.TestCase):
    def test_pair_auc_counts_ties_as_half(self):
        wins, pairs = pair_wins([.5, .9], [.1, .5, .9])
        self.assertEqual(pairs, 6)
        self.assertEqual(wins, 4)
        self.assertAlmostEqual(wins / pairs, roc_auc_score([1, 1, 0, 0, 0], [.5, .9, .1, .5, .9]))

    def test_empty_class_has_no_pairs_not_zero_auc(self):
        self.assertEqual(pair_wins([], [.1, .2]), (0., 0))
        self.assertEqual(pair_wins([.9], []), (0., 0))

    def test_good_within_group_auc_can_coexist_with_bad_pooled_auc(self):
        positive = [np.repeat(.2, 10), np.array([.9])]
        negative = [np.array([.1]), np.repeat(.8, 10)]
        within_wins = within_pairs = between_wins = between_pairs = 0
        for i in range(2):
            for j in range(2):
                wins, pairs = pair_wins(positive[i], negative[j])
                if i == j:
                    within_wins += wins; within_pairs += pairs
                else:
                    between_wins += wins; between_pairs += pairs
        pooled = roc_auc_score(np.r_[np.ones(11), np.zeros(11)], np.r_[*positive, *negative])
        self.assertEqual(within_wins / within_pairs, 1.)
        self.assertLess(pooled, .5)
        self.assertAlmostEqual(pooled, (within_wins + between_wins) / (within_pairs + between_pairs))
        self.assertAlmostEqual(pooled, 21 / 121)

    def test_noncontiguous_development_rows_leave_holdout_and_other_features_unchanged(self):
        original = np.arange(120, dtype=np.float32).reshape(10, 12)
        backup = original.copy()
        result = replace_one_feature(original, [8, 1, 4], 5, 23.56775)
        np.testing.assert_array_equal(original, backup)
        changed = np.argwhere(result != original)
        np.testing.assert_array_equal(changed, [[1, 5], [4, 5], [8, 5]])
        np.testing.assert_array_equal(result[[0, 2, 3, 5, 6, 7, 9]], original[[0, 2, 3, 5, 6, 7, 9]])

    def test_intervention_rejects_invalid_row_selection_or_nonfinite_replacement(self):
        a = np.zeros((5, 12), dtype=np.float32)
        for rows, value in (([], 1), ([1, 1], 1), ([-1], 1), ([5], 1), ([1], np.nan)):
            with self.subTest(rows=rows, value=value), self.assertRaises(ValueError):
                replace_one_feature(a, rows, 5, value)


if __name__ == "__main__":
    unittest.main()
