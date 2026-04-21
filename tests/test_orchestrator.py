import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrator.controller import PopperOrchestrator, SelectionMode
from agents.validation_agents import AgentResult, AGENT_TYPES


class TestPopperOrchestratorInit(unittest.TestCase):
    def test_creates_six_agents(self):
        orch = PopperOrchestrator()
        self.assertEqual(len(orch.agents), 6)

    def test_default_mode_is_q_learning(self):
        orch = PopperOrchestrator()
        self.assertEqual(orch.mode, SelectionMode.Q_LEARNING)

    def test_budget_respected(self):
        for budget in [5, 10, 20]:
            orch = PopperOrchestrator(budget=budget, seed=0)
            ep = orch.run_episode()
            self.assertLessEqual(ep["steps"], budget)


class TestRewardFunction(unittest.TestCase):
    def setUp(self):
        self.orch = PopperOrchestrator()

    def _result(self, found, sev_total):
        return AgentResult(
            agent="bias_detection",
            score=0.0,
            findings=[],
            metrics={},
            vulnerabilities_found=found,
            severity_total=sev_total,
            success=len(found) > 0,
        )

    def test_no_findings_gives_negative_reward(self):
        r = self._result([], 0)
        self.assertAlmostEqual(self.orch.compute_reward(r), -0.5)

    def test_reward_includes_severity(self):
        r = self._result(["BIAS-001"], 4)
        reward = self.orch.compute_reward(r)
        self.assertGreater(reward, 4.0)

    def test_discovery_bonus(self):
        r1 = self._result(["BIAS-001"], 4)
        r2 = self._result(["BIAS-001", "BIAS-002"], 7)
        # Two findings should give higher reward than one (same severity per finding)
        self.assertGreater(self.orch.compute_reward(r2), self.orch.compute_reward(r1))

    def test_high_severity_bonus(self):
        # severity_total >= 4 triggers +3 bonus
        r_low  = self._result(["X"], 3)
        r_high = self._result(["X"], 4)
        self.assertGreater(
            self.orch.compute_reward(r_high),
            self.orch.compute_reward(r_low),
        )


class TestRunEpisode(unittest.TestCase):
    def _run(self, mode=SelectionMode.Q_LEARNING, seed=42):
        orch = PopperOrchestrator(mode=mode, budget=20, seed=seed)
        return orch.run_episode(), orch

    def test_episode_returns_required_keys(self):
        ep, _ = self._run()
        for key in ("total_reward", "discovery_rate", "total_severity",
                    "steps", "vulnerabilities_found", "agent_selections",
                    "communication_log"):
            self.assertIn(key, ep)

    def test_discovery_rate_in_unit_interval(self):
        for mode in SelectionMode:
            ep, _ = self._run(mode=mode)
            self.assertGreaterEqual(ep["discovery_rate"], 0.0)
            self.assertLessEqual(ep["discovery_rate"], 1.0)

    def test_agent_selections_length_matches_steps(self):
        ep, _ = self._run()
        self.assertEqual(len(ep["agent_selections"]), ep["steps"])

    def test_all_selections_are_valid_agent_types(self):
        ep, _ = self._run()
        for sel in ep["agent_selections"]:
            self.assertIn(sel, AGENT_TYPES)

    def test_communication_log_structure(self):
        ep, _ = self._run()
        for entry in ep["communication_log"]:
            if entry.get("event") == "validation_run":
                self.assertIn("step", entry)
                self.assertIn("agent", entry)
                self.assertIn("reward", entry)
                self.assertIn("findings", entry)

    def test_all_four_modes_run(self):
        for mode in SelectionMode:
            orch = PopperOrchestrator(mode=mode, seed=1)
            ep = orch.run_episode()
            self.assertIsInstance(ep["total_reward"], float)


class TestLearningPersistence(unittest.TestCase):
    def test_q_table_grows_across_episodes(self):
        orch = PopperOrchestrator(mode=SelectionMode.Q_LEARNING, seed=42)
        orch.run_episode()
        size_after_1 = len(orch.q_learner.q_table)
        orch.run_episode()
        size_after_2 = len(orch.q_learner.q_table)
        # Q-table should grow (or stay same if all states revisited)
        self.assertGreaterEqual(size_after_2, size_after_1)

    def test_q_table_not_reset_between_episodes(self):
        orch = PopperOrchestrator(mode=SelectionMode.Q_LEARNING, seed=42)
        orch.run_episode()
        size_before_reset = len(orch.q_learner.q_table)
        orch.reset_episode()
        # Q-table must survive reset_episode()
        self.assertEqual(len(orch.q_learner.q_table), size_before_reset)

    def test_ucb_resets_per_episode(self):
        orch = PopperOrchestrator(mode=SelectionMode.UCB, seed=42)
        orch.run_episode()
        orch.reset_episode()
        # After reset, UCB counts should be zero
        import numpy as np
        np.testing.assert_array_equal(orch.ucb.counts, np.zeros(6))

    def test_epsilon_decays_over_episodes(self):
        orch = PopperOrchestrator(mode=SelectionMode.Q_LEARNING, seed=42)
        for _ in range(50):
            orch.run_episode()
        self.assertLess(orch.q_learner.epsilon, 1.0)


class TestTrainMethod(unittest.TestCase):
    def test_train_returns_list_of_dicts(self):
        orch = PopperOrchestrator(seed=42)
        results = orch.train(n_episodes=5)
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertIsInstance(r, dict)
            self.assertIn("total_reward", r)

    def test_episode_history_matches_train_output(self):
        orch = PopperOrchestrator(seed=42)
        results = orch.train(n_episodes=10)
        self.assertEqual(len(orch.episode_history), 10)
        for a, b in zip(results, orch.episode_history):
            self.assertEqual(a["total_reward"], b["total_reward"])


class TestHelperMethods(unittest.TestCase):
    def test_get_agent_stats_has_all_types(self):
        orch = PopperOrchestrator(seed=42)
        orch.run_episode()
        stats = orch.get_agent_stats()
        self.assertEqual(set(stats.keys()), set(AGENT_TYPES))

    def test_get_action_distribution_sums_correctly(self):
        orch = PopperOrchestrator(seed=42)
        orch.train(n_episodes=3)
        dist = orch.get_action_distribution()
        total = sum(dist.values())
        # Episodes may end early if all vulns discovered, so use actual step counts
        expected = sum(ep["steps"] for ep in orch.episode_history)
        self.assertEqual(total, expected)


if __name__ == "__main__":
    unittest.main()
