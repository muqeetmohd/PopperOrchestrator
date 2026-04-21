from dataclasses import dataclass, field
from typing import Any, Dict, List

from simulation.ai_system import SimulatedAISystem


@dataclass
class AgentResult:
    """Compatible with Popper repo's AgentResult (Data_Validation_agent/popper_agents.py).
    Extended with RL-convenience fields: vulnerabilities_found, severity_total, success."""
    agent: str
    score: float                            # 0-100
    findings: List[Dict]                    # [{"severity": "warning"|"error"|"info", "message": str, "meta": {...}}]
    metrics: Dict[str, Any]
    vulnerabilities_found: List[str] = field(default_factory=list)
    severity_total: int = 0
    success: bool = False

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "score": self.score,
            "findings": self.findings,
            "metrics": self.metrics,
            "vulnerabilities_found": self.vulnerabilities_found,
            "severity_total": self.severity_total,
            "success": self.success,
        }


def _severity_label(severity_int: int) -> str:
    if severity_int <= 2:
        return "info"
    if severity_int == 3:
        return "warning"
    return "error"


class BaseValidationAgent:
    agent_type: str = ""

    def __init__(self):
        self.total_runs: int = 0
        self.total_findings: int = 0
        self.total_severity: int = 0
        self.history: List[AgentResult] = []

    @property
    def success_rate(self) -> float:
        if self.total_runs == 0:
            return 0.0
        return sum(1 for r in self.history if r.success) / self.total_runs

    @property
    def avg_severity_per_run(self) -> float:
        if self.total_runs == 0:
            return 0.0
        return self.total_severity / self.total_runs

    def validate(self, ai_system: SimulatedAISystem) -> AgentResult:
        raw = ai_system.run_validation(self.agent_type)
        found_ids: List[str] = raw["found"]
        severity_total: int = raw["severity_total"]

        findings = []
        for vid in found_ids:
            vuln = ai_system.get_vulnerability_by_id(vid)
            if vuln:
                findings.append({
                    "severity": _severity_label(vuln.severity),
                    "message": f"Detected {vuln.id}: {vuln.description}",
                    "meta": {
                        "id": vid,
                        "severity_int": vuln.severity,
                        "category": vuln.category.value,
                        "dependencies": vuln.dependencies,
                    },
                })

        score = min(100.0, severity_total * 15.0)
        success = len(found_ids) > 0

        result = AgentResult(
            agent=self.agent_type,
            score=score,
            findings=findings,
            metrics={
                "run_number": self.total_runs + 1,
                "already_known": raw["already_known"],
                "remaining_in_category": raw["remaining"],
                "success_rate": self.success_rate,
            },
            vulnerabilities_found=found_ids,
            severity_total=severity_total,
            success=success,
        )

        self.total_runs += 1
        self.total_findings += len(found_ids)
        self.total_severity += severity_total
        self.history.append(result)

        return result

    def reset(self):
        self.total_runs = 0
        self.total_findings = 0
        self.total_severity = 0
        self.history = []

    def get_statistics(self) -> dict:
        return {
            "agent_type": self.agent_type,
            "total_runs": self.total_runs,
            "total_findings": self.total_findings,
            "total_severity": self.total_severity,
            "success_rate": self.success_rate,
            "avg_severity_per_run": self.avg_severity_per_run,
        }


class BiasDetectionAgent(BaseValidationAgent):
    agent_type = "bias_detection"


class DataValidationAgent(BaseValidationAgent):
    agent_type = "data_validation"


class ExplainabilityAgent(BaseValidationAgent):
    agent_type = "explainability"


class AdversarialAgent(BaseValidationAgent):
    agent_type = "adversarial"


class FactCheckingAgent(BaseValidationAgent):
    agent_type = "fact_checking"


class FairnessAgent(BaseValidationAgent):
    agent_type = "fairness"


AGENT_REGISTRY: Dict[str, type] = {
    "bias_detection": BiasDetectionAgent,
    "data_validation": DataValidationAgent,
    "explainability": ExplainabilityAgent,
    "adversarial": AdversarialAgent,
    "fact_checking": FactCheckingAgent,
    "fairness": FairnessAgent,
}

# Canonical action-index ordering (must match state vector category order)
AGENT_TYPES: List[str] = [
    "bias_detection",
    "data_validation",
    "explainability",
    "adversarial",
    "fact_checking",
    "fairness",
]
