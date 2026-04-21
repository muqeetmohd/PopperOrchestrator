import unittest
import sys
import os
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.q_learning import QLearning


class TestQLearningInit(unittest.TestCase):
    def test_q_table_starts_empty(self):
        ql = QLearning(n_actions=6)
        self.assertEqual(len(ql.q_table), 0)

    def test_default_q_values_are_zeros(self):
        ql = QLearning(n_actions=6)
        state = (0, 3, 0, 3, 0, 2, 0, 3, 0, 2, 0, 3, 0)
        np.testing.assert_array_equal(ql.q_table[state], np.zeros(6))

    def test_epsilon_starts_at_one(self):
        ql = QLearning(n_actions=6)
        self.assertAlmostEqual(ql.epsilon, 1.0)


class TestQLearningStateKey(unittest.TestCase):
    def test_state_key_is_integer_tuple(self):
        ql = QLearning(n_actions=6)
        state = np.array([1, 2, 0, 3, 0, 2, 0, 3, 0, 2, 0, 3, 5])
        key = ql._key(state)
        self.assertIsInstance(key, tuple)
        for v in key:
            self.assertIsInstance(v, int)

    def test_equivalent_states_give_same_key(self):
        ql = QLearning(n_actions=6)
        s1 = (1, 2, 0, 3, 0, 2, 0, 3, 0, 2, 0, 3, 5)
        s2 = np.array([1, 2, 0, 3, 0, 2, 0, 3, 0, 2, 0, 3, 5])
        self.assertEqual(ql._key(s1), ql._key(s2))


class TestQLearningSelectAction(unittest.TestCase):
    def test_epsilon_one_is_random(self):
        ql = QLearning(n_actions=6, epsilon=1.0, seed=42)
        state = (0,) * 13
        actions = {ql.select_action(state) for _ in range(60)}
        # With 60 samples and 6 actions, should see all 6
        self.assertEqual(len(actions), 6)

    def test_epsilon_zero_is_greedy(self):
        ql = QLearning(n_actions=6, epsilon=0.0)
        state = (0,) * 13
        # Set one Q-value higher
        ql.q_table[state][3] = 10.0
        for _ in range(20):
            self.assertEqual(ql.select_action(state), 3)

    def test_greedy_picks_highest_q(self):
        ql = QLearning(n_actions=4, epsilon=0.0)
        state = (1, 2, 3, 4)
        ql.q_table[state] = np.array([1.0, 5.0, 3.0, 2.0])
        self.assertEqual(ql.select_action(state), 1)


class TestQLearningUpdate(unittest.TestCase):
    def test_update_modifies_q_table(self):
        ql = QLearning(n_actions=4, alpha=1.0, gamma=0.0)
        s = (0, 1, 2, 3)
        ql.update(s, action=2, reward=10.0, next_state=s, done=True)
        self.assertAlmostEqual(ql.q_table[ql._key(s)][2], 10.0)

    def test_bellman_update_without_done(self):
        ql = QLearning(n_actions=3, alpha=0.5, gamma=1.0, epsilon=0.0)
        s  = (0, 0, 0)
        s2 = (1, 0, 0)
        # Set up next-state Q-values
        ql.q_table[ql._key(s2)] = np.array([0.0, 8.0, 4.0])
        # Q(s,0) starts at 0 → target = r + gamma * max_Q(s') = 2 + 1.0 * 8.0 = 10
        ql.update(s, action=0, reward=2.0, next_state=s2, done=False)
        expected = 0.0 + 0.5 * (10.0 - 0.0)   # α * (target - current)
        self.assertAlmostEqual(ql.q_table[ql._key(s)][0], expected)

    def test_done_flag_drops_future_term(self):
        ql = QLearning(n_actions=3, alpha=1.0, gamma=0.95)
        s  = (0, 0, 0)
        s2 = (1, 0, 0)
        ql.q_table[ql._key(s2)] = np.array([0.0, 100.0, 0.0])  # large future value
        ql.update(s, action=0, reward=5.0, next_state=s2, done=True)
        # done=True → target = reward only (no future term)
        self.assertAlmostEqual(ql.q_table[ql._key(s)][0], 5.0)

    def test_q_table_grows_organically(self):
        ql = QLearning(n_actions=3)
        states = [(i, j) for i in range(3) for j in range(3)]
        for s in states:
            ql.update(s, action=0, reward=1.0, next_state=s, done=True)
        self.assertEqual(len(ql.q_table), len(states))

    def test_other_actions_not_updated(self):
        ql = QLearning(n_actions=4, alpha=1.0, gamma=0.0)
        s = (0, 0)
        ql.update(s, action=1, reward=7.0, next_state=s, done=True)
        key = ql._key(s)
        self.assertAlmostEqual(ql.q_table[key][0], 0.0)
        self.assertAlmostEqual(ql.q_table[key][2], 0.0)
        self.assertAlmostEqual(ql.q_table[key][3], 0.0)


class TestQLearningEpsilonDecay(unittest.TestCase):
    def test_epsilon_decays_per_episode(self):
        ql = QLearning(n_actions=6, epsilon=1.0, epsilon_decay=0.9, epsilon_min=0.05)
        ql.decay_epsilon()
        self.assertAlmostEqual(ql.epsilon, 0.9)
        ql.decay_epsilon()
        self.assertAlmostEqual(ql.epsilon, 0.81)

    def test_epsilon_floor(self):
        ql = QLearning(n_actions=6, epsilon=0.06, epsilon_decay=0.5, epsilon_min=0.05)
        ql.decay_epsilon()
        self.assertAlmostEqual(ql.epsilon, 0.05)

    def test_episode_count_increments(self):
        ql = QLearning(n_actions=6)
        ql.decay_epsilon()
        ql.decay_epsilon()
        self.assertEqual(ql._episode_count, 2)


class TestQLearningStatistics(unittest.TestCase):
    def test_get_statistics_keys(self):
        ql = QLearning(n_actions=6)
        stats = ql.get_statistics()
        for key in ("epsilon", "q_table_size", "episode_count", "alpha", "gamma"):
            self.assertIn(key, stats)

    def test_get_policy_returns_greedy_actions(self):
        ql = QLearning(n_actions=3, epsilon=0.0)
        s = (0, 1)
        ql.q_table[s] = np.array([1.0, 5.0, 3.0])
        policy = ql.get_policy()
        self.assertEqual(policy[s], 1)


if __name__ == "__main__":
    unittest.main()
