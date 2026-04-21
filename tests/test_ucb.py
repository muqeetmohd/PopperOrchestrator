import unittest
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.ucb import UCB1


class TestUCB1Init(unittest.TestCase):
    def test_initial_counts_zero(self):
        ucb = UCB1(n_arms=6)
        np.testing.assert_array_equal(ucb.counts, np.zeros(6))

    def test_initial_values_zero(self):
        ucb = UCB1(n_arms=6)
        np.testing.assert_array_equal(ucb.values, np.zeros(6))

    def test_total_counts_zero(self):
        ucb = UCB1(n_arms=6)
        self.assertEqual(ucb.total_counts, 0)


class TestUCB1ForcedExploration(unittest.TestCase):
    def test_each_arm_tried_once_before_ucb(self):
        ucb = UCB1(n_arms=4)
        selected = set()
        for _ in range(4):
            arm = ucb.select_arm()
            ucb.update(arm, reward=1.0)
            selected.add(arm)
        self.assertEqual(selected, {0, 1, 2, 3})

    def test_untried_arm_returned_before_tried(self):
        ucb = UCB1(n_arms=3)
        ucb.update(0, reward=10.0)   # arm 0 tried with high reward
        ucb.update(1, reward=10.0)   # arm 1 tried with high reward
        # arm 2 not yet tried — must be selected next despite lower UCB
        self.assertEqual(ucb.select_arm(), 2)


class TestUCB1Update(unittest.TestCase):
    def test_count_increments(self):
        ucb = UCB1(n_arms=3)
        ucb.update(0, reward=5.0)
        ucb.update(0, reward=3.0)
        self.assertEqual(ucb.counts[0], 2)
        self.assertEqual(ucb.total_counts, 2)

    def test_incremental_mean(self):
        ucb = UCB1(n_arms=3)
        ucb.update(0, reward=4.0)
        self.assertAlmostEqual(ucb.values[0], 4.0)
        ucb.update(0, reward=2.0)
        self.assertAlmostEqual(ucb.values[0], 3.0)  # mean of [4, 2]
        ucb.update(0, reward=6.0)
        self.assertAlmostEqual(ucb.values[0], 4.0)  # mean of [4, 2, 6]

    def test_other_arms_unaffected(self):
        ucb = UCB1(n_arms=3)
        ucb.update(1, reward=9.0)
        self.assertEqual(ucb.counts[0], 0)
        self.assertEqual(ucb.counts[2], 0)


class TestUCB1Selection(unittest.TestCase):
    def test_high_reward_arm_preferred_after_exploration(self):
        ucb = UCB1(n_arms=3, c=0.01)   # low c → exploit heavily
        # Force exploration
        for i in range(3):
            ucb.update(i, reward=0.0)
        # Now give arm 1 a very high reward
        for _ in range(20):
            ucb.update(1, reward=100.0)
        # With low c, arm 1 should be selected
        selected = [ucb.select_arm() for _ in range(10)]
        self.assertTrue(all(s == 1 for s in selected))

    def test_high_uncertainty_arm_preferred(self):
        ucb = UCB1(n_arms=2, c=10.0)   # high c → explore heavily
        # Both arms tried once
        ucb.update(0, reward=5.0)
        ucb.update(1, reward=5.0)
        # Arm 0 tried many more times → lower uncertainty → arm 1 preferred
        for _ in range(50):
            ucb.update(0, reward=5.0)
        self.assertEqual(ucb.select_arm(), 1)


class TestUCB1Reset(unittest.TestCase):
    def test_reset_clears_state(self):
        ucb = UCB1(n_arms=4)
        for i in range(4):
            ucb.update(i, reward=float(i))
        ucb.reset()
        np.testing.assert_array_equal(ucb.counts, np.zeros(4))
        np.testing.assert_array_equal(ucb.values, np.zeros(4))
        self.assertEqual(ucb.total_counts, 0)

    def test_reset_then_forced_exploration_again(self):
        ucb = UCB1(n_arms=3)
        for i in range(3):
            ucb.update(i, reward=1.0)
        ucb.reset()
        # After reset, forced exploration should kick in again
        self.assertEqual(ucb.select_arm(), 0)


class TestUCB1Statistics(unittest.TestCase):
    def test_get_statistics_keys(self):
        ucb = UCB1(n_arms=3)
        stats = ucb.get_statistics()
        self.assertIn("counts", stats)
        self.assertIn("values", stats)
        self.assertIn("total_counts", stats)

    def test_statistics_values_match_state(self):
        ucb = UCB1(n_arms=3)
        ucb.update(2, reward=7.0)
        stats = ucb.get_statistics()
        self.assertEqual(stats["total_counts"], 1)
        self.assertAlmostEqual(stats["values"][2], 7.0)


if __name__ == "__main__":
    unittest.main()
