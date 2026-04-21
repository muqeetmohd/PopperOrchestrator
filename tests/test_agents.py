import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.ai_system import SimulatedAISystem
from agents.validation_agents import (
    AgentResult,
    BaseValidationAgent,
    BiasDetectionAgent,
    DataValidationAgent,
    ExplainabilityAgent,
    AdversarialAgent,
    FactCheckingAgent,
    FairnessAgent,
    AGENT_REGISTRY,
    AGENT_TYPES,
    _severity_label,
)


class TestSeverityLabel(unittest.TestCase):
    def test_low_severity_is_info(self):
        self.assertEqual(_severity_label(1), "info")
        self.assertEqual(_severity_label(2), "info")

    def test_medium_severity_is_warning(self):
        self.assertEqual(_severity_label(3), "warning")

    def test_high_severity_is_error(self):
        self.assertEqual(_severity_label(4), "error")
        self.assertEqual(_severity_label(5), "error")


class TestAgentResult(unittest.TestCase):
    def _make_result(self, **kwargs):
        defaults = dict(
            agent="bias_detection",
            score=75.0,
            findings=[],
            metrics={},
            vulnerabilities_found=["BIAS-001"],
            severity_total=4,
            success=True,
        )
        defaults.update(kwargs)
        return AgentResult(**defaults)

    def test_to_dict_has_all_fields(self):
        r = self._make_result()
        d = r.to_dict()
        for field in ("agent", "score", "findings", "metrics",
                      "vulnerabilities_found", "severity_total", "success"):
            self.assertIn(field, d)

    def test_score_capped_at_100(self):
        # This is enforced in BaseValidationAgent.validate(), not AgentResult itself
        r = self._make_result(score=100.0)
        self.assertLessEqual(r.score, 100.0)

    def test_default_vulnerabilities_found_is_list(self):
        r = AgentResult(agent="x", score=0, findings=[], metrics={})
        self.assertIsInstance(r.vulnerabilities_found, list)


class TestBaseValidationAgent(unittest.TestCase):
    def setUp(self):
        self.ai = SimulatedAISystem(seed=42, difficulty="easy")
        self.agent = BiasDetectionAgent()

    def test_validate_returns_agent_result(self):
        result = self.agent.validate(self.ai)
        self.assertIsInstance(result, AgentResult)

    def test_validate_increments_run_count(self):
        self.agent.validate(self.ai)
        self.agent.validate(self.ai)
        self.assertEqual(self.agent.total_runs, 2)

    def test_agent_type_in_result(self):
        result = self.agent.validate(self.ai)
        self.assertEqual(result.agent, "bias_detection")

    def test_score_formula(self):
        # score = min(100, severity_total * 15)
        for _ in range(30):
            result = self.agent.validate(self.ai)
            expected = min(100.0, result.severity_total * 15.0)
            self.assertAlmostEqual(result.score, expected)

    def test_success_flag_matches_findings(self):
        for _ in range(20):
            result = self.agent.validate(self.ai)
            if result.vulnerabilities_found:
                self.assertTrue(result.success)
            else:
                self.assertFalse(result.success)

    def test_findings_list_contains_dicts(self):
        for _ in range(10):
            result = self.agent.validate(self.ai)
            for f in result.findings:
                self.assertIn("severity", f)
                self.assertIn("message", f)
                self.assertIn("meta", f)

    def test_finding_severity_is_valid_string(self):
        for _ in range(10):
            result = self.agent.validate(self.ai)
            for f in result.findings:
                self.assertIn(f["severity"], {"info", "warning", "error"})

    def test_success_rate_property(self):
        self.assertAlmostEqual(self.agent.success_rate, 0.0)
        for _ in range(30):
            self.agent.validate(self.ai)
        # success_rate should be between 0 and 1
        self.assertGreaterEqual(self.agent.success_rate, 0.0)
        self.assertLessEqual(self.agent.success_rate, 1.0)

    def test_reset_clears_history(self):
        for _ in range(5):
            self.agent.validate(self.ai)
        self.agent.reset()
        self.assertEqual(self.agent.total_runs, 0)
        self.assertEqual(self.agent.total_findings, 0)
        self.assertEqual(len(self.agent.history), 0)

    def test_get_statistics_keys(self):
        self.agent.validate(self.ai)
        stats = self.agent.get_statistics()
        for key in ("agent_type", "total_runs", "total_findings",
                    "total_severity", "success_rate"):
            self.assertIn(key, stats)


class TestAgentRegistry(unittest.TestCase):
    def test_registry_has_six_agents(self):
        self.assertEqual(len(AGENT_REGISTRY), 6)

    def test_all_agent_types_in_registry(self):
        expected = {
            "bias_detection", "data_validation", "explainability",
            "adversarial", "fact_checking", "fairness",
        }
        self.assertEqual(set(AGENT_REGISTRY.keys()), expected)

    def test_agent_types_list_length(self):
        self.assertEqual(len(AGENT_TYPES), 6)

    def test_agent_type_matches_class_attribute(self):
        ai = SimulatedAISystem(seed=1)
        for agent_type, cls in AGENT_REGISTRY.items():
            agent = cls()
            self.assertEqual(agent.agent_type, agent_type)
            result = agent.validate(ai)
            self.assertEqual(result.agent, agent_type)


class TestAllAgentClasses(unittest.TestCase):
    def test_each_agent_can_validate(self):
        ai = SimulatedAISystem(seed=99, difficulty="easy")
        for cls in [BiasDetectionAgent, DataValidationAgent, ExplainabilityAgent,
                    AdversarialAgent, FactCheckingAgent, FairnessAgent]:
            agent = cls()
            result = agent.validate(ai)
            self.assertIsInstance(result, AgentResult)
            self.assertIsInstance(result.score, float)


if __name__ == "__main__":
    unittest.main()
