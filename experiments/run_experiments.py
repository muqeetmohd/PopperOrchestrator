"""
Main experiment runner for Popper RL.

Experiment 1: Five-way strategy comparison (Q-Learning, UCB1, Random, Round-Robin, Oracle)
             500 episodes × 5 seeds × medium difficulty

Experiment 2: Difficulty generalization (Q-Learning on easy / medium / hard)
             300 episodes × 3 seeds

Generates all result plots and summary_table.txt.
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.validation_agents import AGENT_TYPES
from orchestrator.controller import PopperOrchestrator, SelectionMode
from tools.builtin_tools import ReportGenerator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

MODES = {
    "Q-Learning":  SelectionMode.Q_LEARNING,
    "UCB1":        SelectionMode.UCB,
    "Random":      SelectionMode.RANDOM,
    "Round-Robin": SelectionMode.ROUND_ROBIN,
    "Oracle":      SelectionMode.ORACLE,
}
COLORS = {
    "Q-Learning":  "#2196F3",
    "UCB1":        "#FF9800",
    "Random":      "#4CAF50",
    "Round-Robin": "#F44336",
    "Oracle":      "#9C27B0",   # purple — upper bound
}
DIFF_COLORS = {"easy": "#66BB6A", "medium": "#42A5F5", "hard": "#EF5350"}

# The 5 dependency-gated vulnerabilities
DEP_GATED = {"BIAS-003", "EXPL-002", "ADV-003", "FAIR-001", "FAIR-003"}

SMOOTH_WINDOW = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def dep_gated_rate(episode: dict) -> float:
    found = set(episode.get("vulnerabilities_found", []))
    return len(found & DEP_GATED) / len(DEP_GATED)


def smooth(arr: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def extract(episodes, key, transform=None):
    vals = np.array([ep[key] for ep in episodes], dtype=float)
    return transform(vals) if transform else vals


def mean_std_across_seeds(seed_results, key, transform=None):
    """Returns (mean[n_eps], std[n_eps]) averaged across seeds."""
    rows = np.array([extract(eps, key, transform) for eps in seed_results])
    return rows.mean(axis=0), rows.std(axis=0)


def smoothed_mean_std(seed_results, key, transform=None, window=SMOOTH_WINDOW):
    mean, std = mean_std_across_seeds(seed_results, key, transform)
    return smooth(mean, window), smooth(std, window)


def run_one(mode, n_episodes, seed, difficulty="medium"):
    orch = PopperOrchestrator(mode=mode, budget=20, difficulty=difficulty, seed=seed)
    episodes = orch.train(n_episodes=n_episodes)
    return episodes, orch


# ---------------------------------------------------------------------------
# Experiment 1: Four-Way Strategy Comparison
# ---------------------------------------------------------------------------

def run_four_way(n_episodes: int = 500, n_seeds: int = 5) -> dict:
    print(f"\nExperiment 1: Four-Way Comparison  "
          f"({n_episodes} eps × {n_seeds} seeds × medium)")
    t0 = time.time()

    # all_data[mode_name] = list of episode-lists (one per seed)
    all_data = {name: [] for name in MODES}

    for si in range(n_seeds):
        seed = 42 + si * 100
        print(f"  Seed {si+1}/{n_seeds}  (seed={seed})")
        for name, mode in MODES.items():
            eps, _ = run_one(mode, n_episodes, seed)
            all_data[name].append(eps)
            tail = eps[-50:]
            print(f"    {name:<12} disc={np.mean([e['discovery_rate'] for e in tail])*100:.1f}%  "
                  f"rew={np.mean([e['total_reward'] for e in tail]):.1f}")

    print(f"  Done in {time.time()-t0:.1f}s")
    return all_data


# ---------------------------------------------------------------------------
# Experiment 2: Difficulty Generalization
# ---------------------------------------------------------------------------

def run_difficulty(n_episodes: int = 300, n_seeds: int = 3) -> dict:
    print(f"\nExperiment 2: Difficulty Generalization  "
          f"({n_episodes} eps × {n_seeds} seeds × Q-Learning)")
    t0 = time.time()

    all_data = {"easy": [], "medium": [], "hard": []}
    for si in range(n_seeds):
        seed = 42 + si * 100
        print(f"  Seed {si+1}/{n_seeds}  (seed={seed})")
        for diff in ["easy", "medium", "hard"]:
            eps, _ = run_one(SelectionMode.Q_LEARNING, n_episodes, seed, diff)
            all_data[diff].append(eps)
            tail = eps[-50:]
            print(f"    {diff:<6} disc={np.mean([e['discovery_rate'] for e in tail])*100:.1f}%  "
                  f"rew={np.mean([e['total_reward'] for e in tail]):.1f}")

    print(f"  Done in {time.time()-t0:.1f}s")
    return all_data


# ---------------------------------------------------------------------------
# Plot 1: Learning Curves
# ---------------------------------------------------------------------------

def plot_learning_curves(four_way: dict, n_episodes: int):
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle("Popper RL — Learning Curves (4-Strategy Comparison)", fontsize=14, fontweight="bold")

    panels = [
        ("total_reward",    "Episode Reward",       None),
        ("discovery_rate",  "Discovery Rate (%)",   lambda v: v * 100),
        ("total_severity",  "Total Severity Found", None),
    ]

    for ax, (key, ylabel, tf) in zip(axes[:3], panels):
        for name in MODES:
            m, s = smoothed_mean_std(four_way[name], key, tf)
            x = np.arange(SMOOTH_WINDOW - 1, n_episodes)
            ax.plot(x, m, color=COLORS[name], label=name, linewidth=2)
            ax.fill_between(x, m - s, m + s, color=COLORS[name], alpha=0.15)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Panel 4: final performance bar chart (last 50 episodes)
    ax = axes[3]
    metrics_bar = [
        ("Discovery Rate (%)", "discovery_rate",   lambda v: v * 100),
        ("Reward / 10",        "total_reward",     lambda v: v / 10),
    ]
    x_pos = np.arange(len(MODES))
    width = 0.35
    names = list(MODES.keys())

    for mi, (label, key, tf) in enumerate(metrics_bar):
        means, errs = [], []
        for name in names:
            tail_vals = np.concatenate([
                extract(eps[-50:], key, tf) for eps in four_way[name]
            ])
            means.append(tail_vals.mean())
            errs.append(tail_vals.std())
        offset = (mi - 0.5) * width
        bars = ax.bar(x_pos + offset, means, width, yerr=errs,
                      label=label, capsize=4, alpha=0.85)
        for bar, name in zip(bars, names):
            bar.set_color(COLORS[name])
            bar.set_alpha(0.7 if mi == 0 else 0.95)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=15, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Converged Performance\n(last 50 episodes ± σ)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: learning_curves.png")


# ---------------------------------------------------------------------------
# Plot 2: Agent Selection Patterns (stacked area)
# ---------------------------------------------------------------------------

def plot_agent_selection(four_way: dict, n_episodes: int):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Agent Selection Patterns Over Training", fontsize=13, fontweight="bold")

    agent_colors = plt.cm.tab10(np.linspace(0, 1, len(AGENT_TYPES)))

    for ax, mode_name in zip(axes, ["Q-Learning", "UCB1"]):
        # Average proportions across seeds using rolling window
        all_props = {t: [] for t in AGENT_TYPES}

        for seed_eps in four_way[mode_name]:
            # Per-episode proportions
            ep_props = {t: [] for t in AGENT_TYPES}
            for ep in seed_eps:
                sels = ep.get("agent_selections", [])
                total = max(len(sels), 1)
                for t in AGENT_TYPES:
                    ep_props[t].append(sels.count(t) / total)
            for t in AGENT_TYPES:
                all_props[t].append(smooth(np.array(ep_props[t]), SMOOTH_WINDOW))

        x = np.arange(SMOOTH_WINDOW - 1, n_episodes)
        stacked = np.zeros(len(x))
        for t, color in zip(AGENT_TYPES, agent_colors):
            arr = np.array(all_props[t])          # [n_seeds, len(x)]
            mean_prop = arr.mean(axis=0)
            ax.fill_between(x, stacked, stacked + mean_prop,
                            color=color, alpha=0.75, label=t)
            stacked = stacked + mean_prop

        ax.set_xlim(0, n_episodes)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Proportion of Selections")
        ax.set_title(f"{mode_name} — Agent Selection")
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "agent_selection.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: agent_selection.png")


# ---------------------------------------------------------------------------
# Plot 3: Epsilon Decay
# ---------------------------------------------------------------------------

def plot_epsilon_decay(n_episodes: int = 500):
    eps_vals = []
    eps = 1.0
    for _ in range(n_episodes):
        eps = max(0.05, eps * 0.995)
        eps_vals.append(eps)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(eps_vals, color=COLORS["Q-Learning"], linewidth=2)
    ax.axhline(0.05, color="gray", linestyle="--", alpha=0.6, label="ε floor (0.05)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("ε (Exploration Rate)")
    ax.set_title("Q-Learning ε Decay Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "epsilon_decay.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: epsilon_decay.png")


# ---------------------------------------------------------------------------
# Plot 4: Difficulty Comparison
# ---------------------------------------------------------------------------

def plot_difficulty_comparison(diff_data: dict, n_episodes: int):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Q-Learning — Difficulty Generalization", fontsize=13, fontweight="bold")

    panels = [
        ("total_reward",   "Episode Reward",     None),
        ("discovery_rate", "Discovery Rate (%)", lambda v: v * 100),
    ]
    for ax, (key, ylabel, tf) in zip(axes, panels):
        for diff in ["easy", "medium", "hard"]:
            m, s = smoothed_mean_std(diff_data[diff], key, tf)
            x = np.arange(SMOOTH_WINDOW - 1, n_episodes)
            ax.plot(x, m, color=DIFF_COLORS[diff], label=diff.capitalize(), linewidth=2)
            ax.fill_between(x, m - s, m + s, color=DIFF_COLORS[diff], alpha=0.15)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "difficulty_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: difficulty_comparison.png")


# ---------------------------------------------------------------------------
# Plot 5: Q-Value Heatmap
# ---------------------------------------------------------------------------

def plot_q_value_heatmap():
    # Train a fresh Q-Learning agent for heatmap analysis
    orch = PopperOrchestrator(mode=SelectionMode.Q_LEARNING, budget=20, seed=42)
    orch.train(n_episodes=500)
    q_table = orch.q_learner.q_table

    # Select states with highest Q-value variance (most "decided" policy states)
    candidates = [
        (state, vals) for state, vals in q_table.items()
        if vals.std() > 0.5 and vals.max() > 1.0
    ]
    if not candidates:
        candidates = list(q_table.items())

    # Sort by descending variance and pick top 8
    candidates.sort(key=lambda x: -x[1].std())
    selected = candidates[:8]

    # Format state labels
    cat_abbrevs = ["BIAS", "DATA", "EXPL", "ADV", "FACT", "FAIR"]
    def fmt_state(s):
        parts = []
        for i, abbr in enumerate(cat_abbrevs):
            d, r = s[i*2], s[i*2+1]
            parts.append(f"{abbr}:{d}/{d+r}")
        return " | ".join(parts) + f" | t={s[12]}"

    state_labels = [fmt_state(s) for s, _ in selected]
    q_matrix = np.array([v for _, v in selected])     # [n_states, 6]

    action_labels = [t.replace("_", "\n") for t in AGENT_TYPES]

    fig, ax = plt.subplots(figsize=(12, max(4, len(selected) * 0.75)))
    im = ax.imshow(q_matrix, aspect="auto", cmap="RdYlGn")
    plt.colorbar(im, ax=ax, label="Q-Value")

    ax.set_xticks(range(len(AGENT_TYPES)))
    ax.set_xticklabels(action_labels, fontsize=8)
    ax.set_yticks(range(len(state_labels)))
    ax.set_yticklabels(state_labels, fontsize=7)
    ax.set_title("Q-Value Heatmap — Top States by Policy Confidence\n"
                 "(green = preferred action, red = discouraged)", fontsize=11)

    # Annotate cells
    for i in range(len(selected)):
        for j in range(len(AGENT_TYPES)):
            ax.text(j, i, f"{q_matrix[i,j]:.1f}", ha="center", va="center",
                    fontsize=7, color="black")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "q_value_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: q_value_heatmap.png")


# ---------------------------------------------------------------------------
# Summary Table
# ---------------------------------------------------------------------------

def save_summary_table(four_way: dict, n_episodes: int):
    lines = [
        "POPPER RL — EXPERIMENT RESULTS SUMMARY",
        "=" * 72,
        f"Experiment 1: Five-Way Comparison  ({n_episodes} episodes, 5 seeds, medium difficulty)",
        f"Metrics averaged over last 50 episodes across all seeds",
        f"Oracle = greedy upper bound (knows full vulnerability model)",
        "",
        f"{'Strategy':<14} {'Reward':>14} {'Disc Rate':>14} {'Severity':>12} {'Dep-Gated':>12}",
        "-" * 72,
    ]

    strategy_stats = {}
    for name in MODES:
        reward_vals  = np.concatenate([extract(eps[-50:], "total_reward")    for eps in four_way[name]])
        disc_vals    = np.concatenate([extract(eps[-50:], "discovery_rate",
                                               lambda v: v*100)              for eps in four_way[name]])
        sev_vals     = np.concatenate([extract(eps[-50:], "total_severity")  for eps in four_way[name]])
        dep_vals     = np.array([dep_gated_rate(ep)
                                 for eps in four_way[name] for ep in eps[-50:]]) * 100
        strategy_stats[name] = {
            "reward":   (reward_vals.mean(), reward_vals.std()),
            "disc":     (disc_vals.mean(),   disc_vals.std()),
            "severity": (sev_vals.mean(),    sev_vals.std()),
            "dep":      (dep_vals.mean(),    dep_vals.std()),
        }
        r, s = strategy_stats[name]["reward"]
        d, ds = strategy_stats[name]["disc"]
        sv, svs = strategy_stats[name]["severity"]
        dp, dps = strategy_stats[name]["dep"]
        lines.append(
            f"{name:<14} {r:>6.1f}±{s:>5.1f}  {d:>5.1f}%±{ds:>4.1f}%  "
            f"{sv:>5.1f}±{svs:>4.1f}  {dp:>5.1f}%±{dps:>4.1f}%"
        )

    lines += ["", "Statistical Significance (t-test, Q-Learning vs others):"]

    ql_rewards = np.concatenate([extract(eps[-50:], "total_reward") for eps in four_way["Q-Learning"]])
    for name in ["UCB1", "Random", "Round-Robin", "Oracle"]:
        other_rewards = np.concatenate([extract(eps[-50:], "total_reward") for eps in four_way[name]])
        t_stat, p_val = stats.ttest_ind(ql_rewards, other_rewards)
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        gap = ql_rewards.mean() - other_rewards.mean()
        direction = f"QL {'above' if gap > 0 else 'below'} by {abs(gap):.1f}"
        lines.append(f"  Q-Learning vs {name:<12} t={t_stat:>6.3f}  p={p_val:.4f}  {sig}  ({direction})")

    # Oracle gap: how close does Q-Learning get to the upper bound?
    oracle_mean = np.concatenate([extract(eps[-50:], "total_reward") for eps in four_way["Oracle"]]).mean()
    ql_mean     = ql_rewards.mean()
    lines += [
        "",
        f"Oracle upper bound:  {oracle_mean:.1f}",
        f"Q-Learning achieved: {ql_mean:.1f}  ({ql_mean/oracle_mean*100:.1f}% of oracle)",
        "",
        "=" * 72,
        "Dependency-gated vulnerabilities: BIAS-003, EXPL-002, ADV-003, FAIR-001, FAIR-003",
        "Oracle knows detection probabilities and dependency graph; greedy expected-reward policy.",
        "* p<0.05   ** p<0.01   *** p<0.001   ns = not significant",
    ]

    table_str = "\n".join(lines)
    path = os.path.join(RESULTS_DIR, "summary_table.txt")
    with open(path, "w") as f:
        f.write(table_str)
    print(f"  Saved: summary_table.txt")
    print()
    print(table_str)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_start = time.time()

    print("=" * 60)
    print("  POPPER RL — EXPERIMENT RUNNER")
    print("=" * 60)

    # Experiments
    four_way = run_four_way(n_episodes=5000, n_seeds=5)
    diff_data = run_difficulty(n_episodes=300, n_seeds=3)

    # Plots
    print("\nGenerating plots...")
    plot_learning_curves(four_way, n_episodes=5000)
    plot_agent_selection(four_way, n_episodes=5000)
    plot_epsilon_decay(n_episodes=5000)
    plot_difficulty_comparison(diff_data, n_episodes=300)
    plot_q_value_heatmap()

    # Summary table
    print("\nComputing summary statistics...")
    save_summary_table(four_way, n_episodes=500)

    print(f"\nAll done in {time.time()-t_start:.1f}s")
    print(f"Results saved to: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
