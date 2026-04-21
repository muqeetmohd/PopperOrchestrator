import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.ai_system import (
    SimulatedAISystem,
    VULNERABILITY_CATALOG,
    VulnerabilityCategory,
    CATEGORY_ORDER,
)


class TestVulnerabilityCatalog(unittest.TestCase):
    def test_catalog_count(self):
        self.assertEqual(len(VULNERABILITY_CATALOG), 16)

    def test_all_categories_present(self):
        cats = {v.category for v in VULNERABILITY_CATALOG}
        self.assertEqual(cats, set(VulnerabilityCategory))

    def test_severity_range(self):
        for v in VULNERABILITY_CATALOG:
            self.assertGreaterEqual(v.severity, 1)
            self.assertLessEqual(v.severity, 5)

    def test_detection_prob_range(self):
        for v in VULNERABILITY_CATALOG:
            self.assertGreater(v.detection_difficulty, 0)
            self.assertLessEqual(v.detection_difficulty, 1)


class TestSimulatedAISystem(unittest.TestCase):
    def setUp(self):
        self.sys = SimulatedAISystem(seed=42, difficulty="medium")

    def test_all_vulns_loaded(self):
        self.assertEqual(len(self.sys.vulnerabilities), 16)

    def test_initial_state_vector_length(self):
        state = self.sys.get_state_vector()
        self.assertEqual(len(state), 13)

    def test_initial_state_all_undiscovered(self):
        state = self.sys.get_state_vector()
        # discovered counts (even indices 0,2,4,6,8,10) should all be 0
        for i in range(0, 12, 2):
            self.assertEqual(state[i], 0)
        # n_tests should be 0
        self.assertEqual(state[12], 0)

    def test_state_vector_is_integer_tuple(self):
        state = self.sys.get_state_vector()
        self.assertIsInstance(state, tuple)
        for v in state:
            self.assertIsInstance(v, int)

    def test_n_tests_increments(self):
        self.sys.run_validation("bias_detection")
        self.sys.run_validation("data_validation")
        self.assertEqual(self.sys.n_tests, 2)
        self.assertEqual(self.sys.get_state_vector()[12], 2)

    def test_discovery_rate_starts_at_zero(self):
        self.assertAlmostEqual(self.sys.get_discovery_rate(), 0.0)

    def test_discovery_rate_increases(self):
        # Force many runs until something is found
        for _ in range(20):
            self.sys.run_validation("bias_detection")
        self.assertGreater(self.sys.get_discovery_rate(), 0.0)

    def test_run_validation_returns_expected_keys(self):
        result = self.sys.run_validation("bias_detection")
        self.assertIn("found", result)
        self.assertIn("severity_total", result)
        self.assertIn("already_known", result)
        self.assertIn("remaining", result)

    def test_severity_total_matches_found(self):
        for _ in range(30):
            result = self.sys.run_validation("data_validation")
            expected_sev = sum(
                self.sys.vulnerabilities[vid].severity for vid in result["found"]
            )
            self.assertEqual(result["severity_total"], expected_sev)

    def test_reset_clears_discoveries(self):
        for _ in range(20):
            self.sys.run_validation("bias_detection")
        self.sys.reset()
        self.assertAlmostEqual(self.sys.get_discovery_rate(), 0.0)
        self.assertEqual(self.sys.n_tests, 0)

    def test_dependency_gating(self):
        # BIAS-003 requires BIAS-001 and BIAS-002 to be discovered first.
        # In a fresh system it must not be discoverable.
        sys = SimulatedAISystem(seed=0, difficulty="easy")
        for _ in range(100):
            sys.run_validation("bias_detection")

        bias_003 = sys.vulnerabilities["BIAS-003"]
        if bias_003.discovered:
            # Verify prerequisites were found
            self.assertTrue(sys.vulnerabilities["BIAS-001"].discovered)
            self.assertTrue(sys.vulnerabilities["BIAS-002"].discovered)

    def test_difficulty_scales_detection_prob(self):
        easy = SimulatedAISystem(seed=42, difficulty="easy")
        hard = SimulatedAISystem(seed=42, difficulty="hard")
        for vid in easy.vulnerabilities:
            self.assertGreaterEqual(
                easy.vulnerabilities[vid].detection_difficulty,
                hard.vulnerabilities[vid].detection_difficulty,
            )

    def test_detection_prob_clamped(self):
        for diff in ["easy", "medium", "hard"]:
            sys = SimulatedAISystem(seed=42, difficulty=diff)
            for v in sys.vulnerabilities.values():
                self.assertGreaterEqual(v.detection_difficulty, 0.05)
                self.assertLessEqual(v.detection_difficulty, 0.95)

    def test_category_order_matches_state_vector(self):
        # State vector: (d_bias, r_bias, d_data, r_data, ..., n_tests)
        # CATEGORY_ORDER defines the layout
        self.assertEqual(len(CATEGORY_ORDER), 6)
        state = self.sys.get_state_vector()
        # 6 categories × 2 values + n_tests = 13
        self.assertEqual(len(state), 6 * 2 + 1)


class TestGetCategoryStats(unittest.TestCase):
    def test_category_stats_structure(self):
        sys = SimulatedAISystem(seed=42)
        stats = sys.get_category_stats()
        self.assertEqual(len(stats), 6)
        for cat_val, s in stats.items():
            self.assertIn("total", s)
            self.assertIn("discovered", s)
            self.assertIn("remaining", s)
            self.assertEqual(s["total"], s["discovered"] + s["remaining"])


if __name__ == "__main__":
    unittest.main()
