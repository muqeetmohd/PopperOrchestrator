from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from agents.validation_agents import AgentResult, AGENT_REGISTRY, AGENT_TYPES
from rl.q_learning import QLearning
from rl.ucb import UCB1
from simulation.ai_system import SimulatedAISystem


class SelectionMode(Enum):
    UCB = "ucb"
    Q_LEARNING = "q_learning"
    RANDOM = "random"
    ROUND_ROBIN = "round_robin"
    ORACLE = "oracle"


class PopperOrchestrator:
    """Central coordination layer for Popper RL.

    Selects validation agents via one of four strategies, manages the episode
    loop, computes rewards, and maintains per-episode memory and communication logs.

    Q-table persists across episodes (learning accumulates).
    UCB1 resets each episode (fresh exploration per validation run).
    """

    def __init__(
        self,
        mode: SelectionMode = SelectionMode.Q_LEARNING,
        budget: int = 20,
        difficulty: str = "medium",
        seed: int = 42,
    ):
        self.mode = mode
        self.budget = budget
        self.difficulty = difficulty
        self.seed = seed

        self.ai_system = SimulatedAISystem(seed=seed, difficulty=difficulty)
        self.agents = {t: cls() for t, cls in AGENT_REGISTRY.items()}
        self.ucb = UCB1(n_arms=len(AGENT_TYPES), c=2.0)
        self.q_learner = QLearning(n_actions=len(AGENT_TYPES), seed=seed)

        # Orchestrator-level RNG for RANDOM mode (independent from AI system RNG)
        self._rng = np.random.RandomState(seed + 9999)
        self._round_robin_idx: int = 0

        # Episode state (reset each episode)
        self.current_step: int = 0
        self.memory: dict = {}
        self.communication_log: List[dict] = []

        # Persistent across episodes
        self.episode_history: List[dict] = []

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def reset_episode(self):
        """Reset per-episode state. Q-table is intentionally NOT reset."""
        self.ai_system.reset()
        for agent in self.agents.values():
            agent.reset()
        self.ucb.reset()          # UCB1 re-explores within every episode
        self.current_step = 0
        self._round_robin_idx = 0
        self.memory = {
            "findings": [],
            "severity_by_category": {t: 0 for t in AGENT_TYPES},
            "agent_selections": [],
        }
        self.communication_log = []

    def run_episode(self) -> dict:
        """Run one full validation episode and return a summary dict."""
        self.reset_episode()
        done = False

        while not done and self.current_step < self.budget:
            state = self.ai_system.get_state_vector()
            agent_idx, agent_type = self.select_agent()

            agent_result = self._run_agent_safely(agent_type)

            next_state = self.ai_system.get_state_vector()
            reward = self.compute_reward(agent_result)

            # Done if budget exhausted on this step or all vulns discovered
            done = (
                self.current_step >= self.budget - 1
                or self.ai_system.get_discovery_rate() >= 1.0
            )

            # Update both RL algorithms every step regardless of mode
            self.ucb.update(agent_idx, reward)
            self.q_learner.update(state, agent_idx, reward, next_state, done)

            # Update memory
            self.memory["findings"].extend(agent_result.vulnerabilities_found)
            self.memory["severity_by_category"][agent_type] += agent_result.severity_total
            self.memory["agent_selections"].append(agent_type)

            self.communication_log.append({
                "step": self.current_step,
                "event": "validation_run",
                "agent": agent_type,
                "findings": list(agent_result.vulnerabilities_found),
                "severity": agent_result.severity_total,
                "reward": reward,
                "state": state,
                "next_state": next_state,
            })

            self.current_step += 1

        # Decay ε once per episode (Q-Learning convergence)
        self.q_learner.decay_epsilon()

        summary = self._build_episode_summary()
        self.episode_history.append(summary)
        return summary

    def train(self, n_episodes: int, verbose: bool = False) -> List[dict]:
        """Run n_episodes of training and return all episode summaries."""
        results = []
        for ep in range(n_episodes):
            summary = self.run_episode()
            results.append(summary)
            if verbose and (ep + 1) % 50 == 0:
                print(
                    f"  Episode {ep+1:4d}/{n_episodes} | "
                    f"reward={summary['total_reward']:6.2f} | "
                    f"disc={summary['discovery_rate']:.3f} | "
                    f"ε={self.q_learner.epsilon:.3f}"
                )
        return results

    # ------------------------------------------------------------------
    # Agent selection
    # ------------------------------------------------------------------

    def select_agent(self) -> Tuple[int, str]:
        if self.mode == SelectionMode.UCB:
            idx = self.ucb.select_arm()
        elif self.mode == SelectionMode.Q_LEARNING:
            state = self.ai_system.get_state_vector()
            idx = self.q_learner.select_action(state)
        elif self.mode == SelectionMode.RANDOM:
            idx = int(self._rng.randint(0, len(AGENT_TYPES)))
        elif self.mode == SelectionMode.ROUND_ROBIN:
            idx = self._round_robin_idx % len(AGENT_TYPES)
            self._round_robin_idx += 1
        elif self.mode == SelectionMode.ORACLE:
            idx = self._oracle_select()
        else:
            raise ValueError(f"Unknown selection mode: {self.mode}")
        return idx, AGENT_TYPES[idx]

    def _oracle_select(self) -> int:
        """Greedy oracle: knows the full vulnerability model and picks the agent
        with the highest expected immediate reward given the current discovery state.

        Expected reward for agent a = Σ p_v * (s_v + 2 + 3·I(s_v≥4))
        over all discoverable (dependency-satisfied, undiscovered) vulns v in category a.
        Falls back to -0.5 (the no-find penalty) when a category is exhausted.
        """
        discovered = set(self.ai_system.get_discovered_ids())
        best_idx, best_score = 0, -float("inf")

        for i, agent_type in enumerate(AGENT_TYPES):
            expected = 0.0
            for vuln in self.ai_system.vulnerabilities.values():
                if vuln.category.value != agent_type or vuln.discovered:
                    continue
                if not all(dep in discovered for dep in vuln.dependencies):
                    continue
                p = vuln.detection_difficulty
                s = vuln.severity
                expected += p * (s + 2.0 + (3.0 if s >= 4 else 0.0))

            score = expected if expected > 0.0 else -0.5
            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx

    # ------------------------------------------------------------------
    # Reward function
    # ------------------------------------------------------------------

    def compute_reward(self, agent_result: AgentResult) -> float:
        if agent_result.success:
            reward = float(agent_result.severity_total)
            reward += len(agent_result.vulnerabilities_found) * 2.0
            if agent_result.severity_total >= 4:
                reward += 3.0
        else:
            reward = -0.5
        return reward

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _run_agent_safely(self, agent_type: str) -> AgentResult:
        agent = self.agents[agent_type]
        try:
            return agent.validate(self.ai_system)
        except Exception as e:
            self.communication_log.append({
                "step": self.current_step,
                "event": "agent_error",
                "agent": agent_type,
                "error": str(e),
            })
            try:
                return agent.validate(self.ai_system)
            except Exception:
                return AgentResult(
                    agent=agent_type,
                    score=0.0,
                    findings=[],
                    metrics={"error": "agent failed after retry"},
                    vulnerabilities_found=[],
                    severity_total=0,
                    success=False,
                )

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------

    def _build_episode_summary(self) -> dict:
        log = self.communication_log
        return {
            "total_reward": sum(e["reward"] for e in log if e.get("event") == "validation_run"),
            "discovery_rate": self.ai_system.get_discovery_rate(),
            "total_severity": self.ai_system.get_total_severity_found(),
            "steps": self.current_step,
            "vulnerabilities_found": list(self.memory["findings"]),
            "n_unique_found": len(set(self.memory["findings"])),
            "agent_selections": list(self.memory["agent_selections"]),
            "severity_by_category": dict(self.memory["severity_by_category"]),
            "communication_log": list(log),
            "q_table_size": self.q_learner.get_statistics()["q_table_size"],
            "epsilon": self.q_learner.epsilon,
        }

    def get_agent_stats(self) -> dict:
        return {t: agent.get_statistics() for t, agent in self.agents.items()}

    def get_rl_statistics(self) -> dict:
        return {
            "q_learning": self.q_learner.get_statistics(),
            "ucb": self.ucb.get_statistics(),
        }

    def get_action_distribution(self, last_n: Optional[int] = None) -> Dict[str, int]:
        """Count how many times each agent was selected over recent episodes."""
        episodes = self.episode_history[-last_n:] if last_n else self.episode_history
        counts: Dict[str, int] = {t: 0 for t in AGENT_TYPES}
        for ep in episodes:
            for agent_type in ep.get("agent_selections", []):
                counts[agent_type] = counts.get(agent_type, 0) + 1
        return counts
