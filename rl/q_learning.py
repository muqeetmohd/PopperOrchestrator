from collections import defaultdict
from typing import Dict

import numpy as np


class QLearning:
    """Tabular Q-Learning with ε-greedy exploration.

    Q-table persists across episodes — this is how value estimates accumulate.
    Only ε decays per episode. State keys are raw integer tuples (no discretization).

    Bellman update: Q(s,a) += α * [r + γ * max_a' Q(s',a') - Q(s,a)]
    """

    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        seed: int = 0,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = np.random.RandomState(seed)
        self.q_table: Dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(n_actions))
        self._episode_count: int = 0

    @staticmethod
    def _key(state_vector) -> tuple:
        return tuple(int(x) for x in state_vector)

    def select_action(self, state_vector) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.randint(0, self.n_actions))
        return int(np.argmax(self.q_table[self._key(state_vector)]))

    def update(self, state, action: int, reward: float, next_state, done: bool):
        s = self._key(state)
        s_next = self._key(next_state)
        current_q = self.q_table[s][action]
        future = 0.0 if done else float(np.max(self.q_table[s_next]))
        target = reward + self.gamma * future
        self.q_table[s][action] += self.alpha * (target - current_q)

    def decay_epsilon(self):
        """Call once at the end of each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._episode_count += 1

    def get_policy(self) -> dict:
        """Returns greedy action for every visited state."""
        return {state: int(np.argmax(values)) for state, values in self.q_table.items()}

    def get_statistics(self) -> dict:
        return {
            "epsilon": round(self.epsilon, 4),
            "q_table_size": len(self.q_table),
            "episode_count": self._episode_count,
            "alpha": self.alpha,
            "gamma": self.gamma,
        }
