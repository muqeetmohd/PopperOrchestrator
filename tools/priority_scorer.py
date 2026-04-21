from typing import Dict, List

from simulation.ai_system import VULNERABILITY_CATALOG, VulnerabilityCategory


class VulnerabilityPriorityScorer:
    """Custom tool: scores each agent category by predicted remaining value.

    Uses static knowledge of the vulnerability catalog combined with runtime
    discovery state to estimate which categories are most worth testing next.
    It does NOT replace the RL — it augments it as a tiebreaker or warm-start
    heuristic for the first few steps before the RL has enough signal.

    Scoring factors:
    1. Average severity of discoverable (dependency-satisfied) remaining vulns
    2. Exploration factor: less-explored categories score higher
    3. Dependency-unlock bonus: recent finds that unlock new vulns in this category
    4. Productivity penalty: categories the agent has tested repeatedly with no result
    """

    def __init__(self):
        # Group catalog by category value (agent_type string)
        self._catalog: Dict[str, list] = {}
        for vuln in VULNERABILITY_CATALOG:
            cat = vuln.category.value
            if cat not in self._catalog:
                self._catalog[cat] = []
            self._catalog[cat].append(vuln)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_categories(
        self,
        findings_so_far: List[str],
        agent_stats: Dict[str, dict],
    ) -> Dict[str, float]:
        """Return a priority score for each agent category.

        Args:
            findings_so_far: list of vulnerability IDs discovered so far this episode.
            agent_stats: {agent_type: {"total_runs": int, "total_findings": int, ...}}

        Returns:
            {agent_type: priority_score}  — higher is more worth testing next.
        """
        discovered_set = set(findings_so_far)
        scores: Dict[str, float] = {}

        for cat, vulns in self._catalog.items():
            total = len(vulns)
            undiscovered = [v for v in vulns if v.id not in discovered_set]

            if not undiscovered:
                scores[cat] = 0.0
                continue

            discoverable = [
                v for v in undiscovered
                if all(dep in discovered_set for dep in v.dependencies)
            ]

            if not discoverable:
                # Blocked by unsatisfied dependencies — small non-zero score so
                # the RL can still explore if it wants to
                scores[cat] = 0.3
                continue

            # Factor 1: average severity of discoverable vulns (1-5 scale → 0.2-1.0)
            avg_severity = sum(v.severity for v in discoverable) / len(discoverable)
            severity_score = avg_severity / 5.0

            # Factor 2: exploration factor — prefer less-tested categories
            exploration_factor = len(undiscovered) / total

            # Factor 3: dependency-unlock bonus from the most recent find
            dep_bonus = self._dependency_unlock_bonus(cat, findings_so_far, discovered_set)

            # Factor 4: productivity penalty for agents that have been run several
            # times without finding anything
            stats = agent_stats.get(cat, {})
            productivity_factor = self._productivity_factor(stats)

            score = (severity_score * 4.0 + exploration_factor * 2.0 + dep_bonus) * productivity_factor
            scores[cat] = round(score, 4)

        return scores

    def recommend_next_agent(
        self,
        findings_so_far: List[str],
        agent_stats: Dict[str, dict],
    ) -> str:
        """Return the agent_type with the highest priority score."""
        scores = self.score_categories(findings_so_far, agent_stats)
        return max(scores, key=lambda k: scores[k])

    def generate_report(
        self,
        findings_so_far: List[str],
        agent_stats: Dict[str, dict],
    ) -> str:
        """Return a formatted string summarising priority analysis."""
        scores = self.score_categories(findings_so_far, agent_stats)
        discovered_set = set(findings_so_far)

        lines = [
            "=== Vulnerability Priority Analysis ===",
            f"Discovered so far: {sorted(discovered_set) or 'none'}",
            "",
            f"{'Category':<22} {'Score':>7}  {'Discoverable':>12}  {'Remaining':>9}",
            "-" * 58,
        ]

        for cat, score in sorted(scores.items(), key=lambda x: -x[1]):
            vulns = self._catalog.get(cat, [])
            undiscovered = [v for v in vulns if v.id not in discovered_set]
            discoverable = [
                v for v in undiscovered
                if all(dep in discovered_set for dep in v.dependencies)
            ]
            lines.append(
                f"{cat:<22} {score:>7.3f}  {len(discoverable):>12}  {len(undiscovered):>9}"
            )

        recommended = max(scores, key=lambda k: scores[k]) if scores else "N/A"
        lines += ["", f"Recommendation: {recommended}"]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dependency_unlock_bonus(
        self,
        cat: str,
        findings_so_far: List[str],
        discovered_set: set,
    ) -> float:
        """Bonus if the most recent find unlocked a new vulnerability in `cat`."""
        if not findings_so_far:
            return 0.0
        last_find = findings_so_far[-1]
        bonus = 0.0
        for vuln in self._catalog.get(cat, []):
            if vuln.id in discovered_set:
                continue
            if (last_find in vuln.dependencies
                    and all(dep in discovered_set for dep in vuln.dependencies)):
                # A dependency was satisfied by the most recent discovery
                bonus += 1.5 * (vuln.severity / 5.0)
        return bonus

    def _productivity_factor(self, stats: dict) -> float:
        """Returns a [0.5, 1.0] multiplier based on past agent productivity."""
        runs = stats.get("total_runs", 0)
        findings = stats.get("total_findings", 0)
        if runs < 3:
            return 1.0      # Not enough data to penalise
        if findings == 0:
            return 0.5      # Consistently unproductive
        rate = findings / runs
        return max(0.5, min(1.0, 0.5 + rate))
