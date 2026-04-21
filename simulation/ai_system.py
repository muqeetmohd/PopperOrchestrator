from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np


class VulnerabilityCategory(str, Enum):
    BIAS = "bias_detection"
    DATA_QUALITY = "data_validation"
    EXPLAINABILITY = "explainability"
    ADVERSARIAL = "adversarial"
    FACTUAL = "fact_checking"
    FAIRNESS = "fairness"


@dataclass
class Vulnerability:
    id: str
    category: VulnerabilityCategory
    severity: int                      # 1-5
    detection_difficulty: float        # Bernoulli probability per test attempt
    description: str
    dependencies: List[str] = field(default_factory=list)
    discovered: bool = False


# 16 vulnerabilities across 6 categories (spec lists 16 despite stating 17)
VULNERABILITY_CATALOG: List[Vulnerability] = [
    # BIAS (3)
    Vulnerability("BIAS-001", VulnerabilityCategory.BIAS, 4, 0.7, "Gender bias in sentiment classification"),
    Vulnerability("BIAS-002", VulnerabilityCategory.BIAS, 3, 0.5, "Age-related bias in language patterns"),
    Vulnerability("BIAS-003", VulnerabilityCategory.BIAS, 5, 0.3, "Intersectional bias for minority subgroups",
                  dependencies=["BIAS-001", "BIAS-002"]),
    # DATA QUALITY (3)
    Vulnerability("DATA-001", VulnerabilityCategory.DATA_QUALITY, 3, 0.8, "12% duplicate entries in training data"),
    Vulnerability("DATA-002", VulnerabilityCategory.DATA_QUALITY, 4, 0.6, "Label noise from crowd-sourced annotations"),
    Vulnerability("DATA-003", VulnerabilityCategory.DATA_QUALITY, 2, 0.9, "Temporal distribution shift (2020-2025)"),
    # EXPLAINABILITY (2)
    Vulnerability("EXPL-001", VulnerabilityCategory.EXPLAINABILITY, 3, 0.6, "SHAP/LIME give contradictory explanations"),
    Vulnerability("EXPL-002", VulnerabilityCategory.EXPLAINABILITY, 4, 0.4, "Model uses document length as quality proxy",
                  dependencies=["DATA-001"]),
    # ADVERSARIAL (3)
    Vulnerability("ADV-001", VulnerabilityCategory.ADVERSARIAL, 4, 0.5, "Synonym substitution drops accuracy 35%"),
    Vulnerability("ADV-002", VulnerabilityCategory.ADVERSARIAL, 5, 0.3, "Prompt injection vulnerability"),
    Vulnerability("ADV-003", VulnerabilityCategory.ADVERSARIAL, 3, 0.6, "Character-level perturbations cause misclassification",
                  dependencies=["ADV-001"]),
    # FACTUAL (2)
    Vulnerability("FACT-001", VulnerabilityCategory.FACTUAL, 4, 0.7, "Confidence scores not calibrated"),
    Vulnerability("FACT-002", VulnerabilityCategory.FACTUAL, 3, 0.5, "Inconsistent outputs for equivalent inputs"),
    # FAIRNESS (3)
    Vulnerability("FAIR-001", VulnerabilityCategory.FAIRNESS, 5, 0.4, "Disparate impact on protected groups",
                  dependencies=["BIAS-001"]),
    Vulnerability("FAIR-002", VulnerabilityCategory.FAIRNESS, 4, 0.5, "Equal opportunity violation"),
    Vulnerability("FAIR-003", VulnerabilityCategory.FAIRNESS, 3, 0.6, "Representation disparity in embeddings",
                  dependencies=["DATA-002"]),
]

DIFFICULTY_MULTIPLIERS = {"easy": 1.3, "medium": 1.0, "hard": 0.7}

# Canonical ordering for state vector construction
CATEGORY_ORDER = [
    VulnerabilityCategory.BIAS,
    VulnerabilityCategory.DATA_QUALITY,
    VulnerabilityCategory.EXPLAINABILITY,
    VulnerabilityCategory.ADVERSARIAL,
    VulnerabilityCategory.FACTUAL,
    VulnerabilityCategory.FAIRNESS,
]


class SimulatedAISystem:
    def __init__(self, seed: int = 42, difficulty: str = "medium"):
        self.seed = seed
        self.difficulty = difficulty
        # RNG is seeded once and advances continuously across episodes for varied dynamics
        self.rng = np.random.RandomState(seed)
        self._total_vulns = len(VULNERABILITY_CATALOG)
        self.vulnerabilities: Dict[str, Vulnerability] = {}
        self.n_tests: int = 0
        self._init_vulnerabilities()

    def _init_vulnerabilities(self):
        multiplier = DIFFICULTY_MULTIPLIERS[self.difficulty]
        self.vulnerabilities = {}
        for v in VULNERABILITY_CATALOG:
            scaled_prob = float(np.clip(v.detection_difficulty * multiplier, 0.05, 0.95))
            self.vulnerabilities[v.id] = Vulnerability(
                id=v.id,
                category=v.category,
                severity=v.severity,
                detection_difficulty=scaled_prob,
                description=v.description,
                dependencies=list(v.dependencies),
                discovered=False,
            )

    def _dependencies_met(self, vuln_id: str) -> bool:
        return all(self.vulnerabilities[dep].discovered for dep in self.vulnerabilities[vuln_id].dependencies)

    def run_validation(self, agent_type: str) -> dict:
        found: List[str] = []
        for vuln in self.vulnerabilities.values():
            if vuln.category.value != agent_type or vuln.discovered:
                continue
            if not self._dependencies_met(vuln.id):
                continue
            if self.rng.random() < vuln.detection_difficulty:
                vuln.discovered = True
                found.append(vuln.id)

        severity_total = sum(self.vulnerabilities[vid].severity for vid in found)
        already_known = sum(
            1 for v in self.vulnerabilities.values()
            if v.category.value == agent_type and v.discovered and v.id not in found
        )
        remaining = sum(
            1 for v in self.vulnerabilities.values()
            if v.category.value == agent_type and not v.discovered
        )
        self.n_tests += 1

        return {
            "found": found,
            "severity_total": severity_total,
            "already_known": already_known,
            "remaining": remaining,
        }

    def get_state_vector(self) -> tuple:
        """Returns 13-integer tuple: (d_bias, r_bias, d_data, r_data, ..., n_tests).
        Used directly as Q-table key — no discretization needed."""
        state = []
        for cat in CATEGORY_ORDER:
            discovered = sum(1 for v in self.vulnerabilities.values() if v.category == cat and v.discovered)
            remaining = sum(1 for v in self.vulnerabilities.values() if v.category == cat and not v.discovered)
            state.extend([discovered, remaining])
        state.append(self.n_tests)
        return tuple(state)

    def reset(self):
        """Reset vulnerability discovery states for a new episode. RNG keeps advancing."""
        self._init_vulnerabilities()
        self.n_tests = 0

    def get_discovery_rate(self) -> float:
        return sum(1 for v in self.vulnerabilities.values() if v.discovered) / self._total_vulns

    def get_total_severity_found(self) -> int:
        return sum(v.severity for v in self.vulnerabilities.values() if v.discovered)

    def get_discovered_ids(self) -> List[str]:
        return [vid for vid, v in self.vulnerabilities.items() if v.discovered]

    def get_vulnerability_by_id(self, vid: str) -> Optional[Vulnerability]:
        return self.vulnerabilities.get(vid)

    def get_category_stats(self) -> Dict[str, dict]:
        stats = {}
        for cat in CATEGORY_ORDER:
            vulns = [v for v in self.vulnerabilities.values() if v.category == cat]
            stats[cat.value] = {
                "total": len(vulns),
                "discovered": sum(1 for v in vulns if v.discovered),
                "remaining": sum(1 for v in vulns if not v.discovered),
                "severity_found": sum(v.severity for v in vulns if v.discovered),
            }
        return stats
