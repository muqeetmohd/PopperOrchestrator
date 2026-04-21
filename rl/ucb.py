import numpy as np


class UCB1:
    """Upper Confidence Bound (UCB1) bandit algorithm.

    Resets per episode — each 20-step episode is an independent exploration problem
    against a fresh AI system, so cross-episode statistics would be misleading.

    Formula: a = argmax_a [ Q_a + c * sqrt(ln(N) / N_a) ]
    Update:  Q_a += (1/N_a) * (r - Q_a)  [incremental mean]
    """

    def __init__(self, n_arms: int, c: float = 2.0):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=float)
        self.values = np.zeros(n_arms, dtype=float)
        self.total_counts: int = 0

    def select_arm(self) -> int:
        # Force exploration: try each arm at least once before using UCB scores
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        ucb_scores = self.values + self.c * np.sqrt(np.log(self.total_counts) / self.counts)
        return int(np.argmax(ucb_scores))

    def update(self, arm: int, reward: float):
        self.counts[arm] += 1
        self.total_counts += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def reset(self):
        self.counts[:] = 0.0
        self.values[:] = 0.0
        self.total_counts = 0

    def get_statistics(self) -> dict:
        return {
            "counts": self.counts.tolist(),
            "values": self.values.tolist(),
            "total_counts": self.total_counts,
        }
