import unittest

import numpy as np

from hybrid_fraud.public_cards import DAY, hourly_queue, split_days


class PublicCardTests(unittest.TestCase):
    def test_boundary_separates_training_from_replay(self):
        train, test = split_days(np.array([DAY - 1, DAY, DAY + 1]))
        self.assertEqual(train.tolist(), [True, False, False])
        self.assertEqual(test.tolist(), [False, True, True])

    def test_hourly_budget_does_not_carry_and_ties_follow_source_order(self):
        hours = np.array([24, 24, 24, 25])
        scores = np.array([1., 1., 1., 0.])
        labels = np.array([0, 1, 1, 1])
        rows = hourly_queue(hours, scores, labels, 2)
        self.assertEqual([r["reviewed"] for r in rows], [2, 1])
        self.assertEqual([r["caught"] for r in rows], [1, 1])
        flipped = hourly_queue(hours, scores, 1 - labels, 2)
        self.assertEqual([r["caught"] for r in flipped], [1, 0])
