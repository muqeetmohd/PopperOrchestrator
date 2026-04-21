# Popper RL — Reinforcement Learning Orchestrator for AI Validation

An RL-driven orchestrator that learns the optimal sequencing strategy for six specialized AI validation agents. Built as a contribution to the [Popper framework](https://github.com/Humanitariansai/Popper) — an open-source AI validation toolkit led by Professor Nik Bear Brown at Northeastern University.

## Overview

Given a budget of validation tests and six specialized agents (Bias Detection, Data Validation, Explainability, Adversarial, Fact Checking, Fairness), which agent should you deploy at each step? The optimal answer depends on what has already been found — some vulnerabilities are only discoverable after prerequisite vulnerabilities are identified. This creates a sequential decision problem under uncertainty, which we solve with Reinforcement Learning.

**Two RL algorithms are implemented and compared:**

- **Q-Learning** — Tabular, state-dependent. Learns *which agent to deploy given what has been found so far*. The Q-table maps (state, action) pairs to expected future reward. Outperforms UCB1 by +10.8% on dependency-gated vulnerability discovery.
- **UCB1** — Stateless bandit. Learns *which agent is generally most productive* using the Upper Confidence Bound formula. Resets per episode to re-explore in each fresh validation run.

Both are compared against Random and Round-Robin baselines across 500 episodes × 5 seeds.

---

## Installation

```bash
git clone <repo-url>
cd PopperOrchestrator
pip install -r requirements.txt
# Optional: install as a package
pip install -e .
```

**Requirements:** Python 3.8+, numpy, matplotlib, scipy (no PyTorch, no external APIs)

---

## Usage

### Run all experiments and generate plots

```bash
python experiments/run_experiments.py
```

This runs ~10,800 total episodes and takes ~12 seconds. Outputs to `results/`.

### Run verification tests

```bash
python experiments/verify_learning.py
```

Trains Q-Learning then runs 4 verification tests confirming the learned policy is non-trivial.

### Quick demo — single training run

```python
from orchestrator.controller import PopperOrchestrator, SelectionMode

orch = PopperOrchestrator(mode=SelectionMode.Q_LEARNING, budget=20, seed=42)
results = orch.train(n_episodes=200, verbose=True)

print(f"Final discovery rate: {results[-1]['discovery_rate']*100:.1f}%")
print(f"Q-table size: {orch.q_learner.get_statistics()['q_table_size']} states")
```

### Compare all four strategies

```python
from orchestrator.controller import PopperOrchestrator, SelectionMode

for mode in SelectionMode:
    orch = PopperOrchestrator(mode=mode, seed=42)
    eps = orch.train(n_episodes=100)
    tail = eps[-20:]
    avg_disc = sum(e['discovery_rate'] for e in tail) / len(tail)
    print(f"{mode.value:<12} avg discovery rate (last 20 eps): {avg_disc*100:.1f}%")
```

### Use the custom Priority Scorer tool

```python
from tools.priority_scorer import VulnerabilityPriorityScorer

scorer = VulnerabilityPriorityScorer()
# After finding BIAS-001 and DATA-001, which category is most valuable next?
print(scorer.generate_report(
    findings_so_far=["BIAS-001", "DATA-001"],
    agent_stats={}
))
```

### Run unit tests

```bash
python -m pytest tests/ -v       # requires: pip install pytest
# or without pytest:
python -m unittest discover tests/
```

---

## Architecture

```
PopperOrchestrator
├── SelectionMode (UCB | Q_LEARNING | RANDOM | ROUND_ROBIN)
├── SimulatedAISystem          ← 16 vulnerabilities, stochastic Bernoulli detection
│   └── Vulnerability          ← severity, detection_prob, dependency graph
├── 6 × BaseValidationAgent    ← each wraps ai_system.run_validation()
│   └── AgentResult            ← score, findings, vulnerabilities_found, severity_total
├── UCB1                       ← resets per episode
├── QLearning                  ← persists across episodes, ε-greedy
└── Tools
    ├── VulnerabilityPriorityScorer  ← custom tool: augments RL with heuristic signal
    ├── TestCaseGenerator            ← generates structured test scenarios
    ├── ReportGenerator              ← formats episode and summary reports
    └── MetricsTracker               ← moving averages, convergence detection
```

---

## RL Formulation

### MDP

| Component | Definition |
|---|---|
| **State** | 13-integer tuple: `(d_bias, r_bias, d_data, r_data, d_expl, r_expl, d_adv, r_adv, d_fact, r_fact, d_fair, r_fair, n_tests)` |
| **Actions** | 6 agent types (one per vulnerability category) |
| **Reward** | `severity_total + 2×num_found + 3×(severity≥4)` if found; `−0.5` if nothing found |
| **Discount** | γ = 0.95 |
| **Horizon** | T = 20 steps per episode |

### Q-Learning

```
Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]

α = 0.1    γ = 0.95    ε: 1.0 → 0.05 (decay 0.995/episode)
Q-table: defaultdict(zeros), key = tuple of 13 integers (no discretization)
```

### UCB1

```
a = argmax_a [ Q_a + c · √(ln(N) / N_a) ]    c = 2.0
Update: Q_a += (1/N_a) · (r − Q_a)            [incremental mean]
Reset per episode.
```

---

## Vulnerability Dependency Graph

Five of the 16 vulnerabilities are only discoverable after their prerequisites are found. This is what makes Q-Learning's state-awareness valuable over stateless UCB1.

```
BIAS-001 ──┬──► BIAS-003 (intersectional bias)
BIAS-002 ──┘
BIAS-001 ──────► FAIR-001 (disparate impact)
DATA-001 ──────► EXPL-002 (document length proxy)
DATA-002 ──────► FAIR-003 (representation disparity)
ADV-001  ──────► ADV-003  (character perturbations)
```

---

## Key Results

| Strategy | Reward (last 50 eps) | Discovery Rate | Dep-Gated Rate |
|---|---|---|---|
| Q-Learning | 85.7 ± 17.8 | 79.2% | 68.8% |
| UCB1 | 72.9 ± 19.2 | 69.8% | 53.4% |
| Random | 83.0 ± 13.8 | 77.7% | 58.6% |
| Round-Robin | 93.3 ± 11.9 | 85.9% | 71.9% |

**Q-Learning vs UCB1:** t = 7.73, p < 0.001 (significant). Q-Learning's state-based policy outperforms the stateless bandit by +10.8% on dependency-gated vulnerabilities.

**Note on Round-Robin:** With a budget of 20 steps across 6 agents, systematic cycling naturally provides ~3–4 attempts per agent — effective coverage without learning. Q-Learning is expected to exceed Round-Robin under tighter budgets (≤12 steps) where selective allocation becomes critical.

**Verification (Test 1):** The learned policy visits 3,464 unique states and uses all 6 agent types with policy entropy 1.48, confirming it is state-dependent and non-trivial.

**Dominant opening:** After 300 training episodes, the greedy policy selects `adversarial` as the first action in 20/20 evaluation episodes — consistent with ADV-002 (prompt injection, severity 5) being the highest-priority undiscovered vulnerability in the initial state.

---

## File Structure

```
PopperOrchestrator/
├── simulation/ai_system.py          # SimulatedAISystem, Vulnerability, VulnerabilityCategory
├── agents/validation_agents.py      # AgentResult, 6 agent classes, AGENT_REGISTRY
├── rl/ucb.py                        # UCB1 algorithm
├── rl/q_learning.py                 # Tabular Q-Learning
├── orchestrator/controller.py       # PopperOrchestrator, SelectionMode
├── tools/priority_scorer.py         # VulnerabilityPriorityScorer (custom tool)
├── tools/builtin_tools.py           # TestCaseGenerator, ReportGenerator, MetricsTracker
├── experiments/run_experiments.py   # Main experiment runner + all plots
├── experiments/verify_learning.py   # 4 verification tests
├── tests/                           # 93 unit tests (pytest)
├── results/                         # Generated plots and summary_table.txt
└── requirements.txt                 # numpy, matplotlib, scipy
```

---

## Connection to Popper Framework

This project contributes the missing orchestration layer to the [Popper repo](https://github.com/Humanitariansai/Popper). The `AgentResult` interface is adopted from `Data_Validation_agent/popper_agents.py` and extended with RL-convenience fields (`vulnerabilities_found`, `severity_total`, `success`). The simulation environment replaces real API calls for reproducible offline training; the orchestrator is designed to swap in real Popper agents by implementing the `validate(ai_system)` interface.
