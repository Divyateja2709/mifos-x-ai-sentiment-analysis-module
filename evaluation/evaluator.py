"""
evaluator.py
------------
Evaluate RL agents on the loan pricing environment.
Computes profit, fairness, repayment, and robustness metrics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Dict, Any
from pathlib import Path

from env.loan_env import MicroLoanEnv, INTEREST_RATES
from env.client_model import GROUPS
from fairness.fairness_layer import FairnessMonitor, compute_fairness_metrics_from_df


def _action_to_int(action) -> int:
    """Normalize agent outputs (scalar/array/list) to a discrete action index."""
    action_arr = np.asarray(action)
    if action_arr.ndim == 0:
        return int(action_arr)
    return int(action_arr.reshape(-1)[0])


def evaluate_agent(
    agent,
    env: MicroLoanEnv,
    n_episodes: int = 200,
    deterministic: bool = True,
    use_fairness_constraint: bool = False,
) -> Dict[str, Any]:
    """
    Run the agent for n_episodes and collect performance metrics.

    Returns dict with:
        mean_reward, std_reward, repayment_rate, mean_rate,
        profit_total, group_metrics, fairness_violations
    """
    fairness_monitor = FairnessMonitor()
    all_rewards = []
    all_records = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action, _ = agent.predict(obs, deterministic=deterministic)
            action = _action_to_int(action)

            # Optionally apply fairness constraint
            if use_fairness_constraint:
                group = info.get("group", "unknown")
                action = fairness_monitor.constrain_action(action, group)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward

            # Record step
            all_records.append({
                "episode": ep,
                "interest_rate": info["interest_rate"],
                "repaid": int(info["repaid"]),
                "profit": info["profit"],
                "demographic_group": info["group"],
                "reward": reward,
                "fairness_penalty": info["fairness_penalty"],
            })

            fairness_monitor.record(
                info["group"], info["interest_rate"], info["repaid"]
            )

        all_rewards.append(ep_reward)

    df = pd.DataFrame(all_records)

    # Group-level metrics
    group_metrics = {}
    for g in GROUPS:
        sub = df[df["demographic_group"] == g]
        if len(sub) > 0:
            group_metrics[g] = {
                "mean_rate": sub["interest_rate"].mean(),
                "repayment_rate": sub["repaid"].mean(),
                "mean_profit": sub["profit"].mean(),
                "count": len(sub),
            }

    is_fair, violations = fairness_monitor.is_fair()

    return {
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward": float(np.std(all_rewards)),
        "repayment_rate": float(df["repaid"].mean()),
        "mean_rate": float(df["interest_rate"].mean()),
        "total_profit": float(df["profit"].sum()),
        "group_metrics": group_metrics,
        "is_fair": is_fair,
        "fairness_violations": violations,
        "records": df,
    }


def baseline_fixed_rate(
    env: MicroLoanEnv,
    fixed_rate: float = 0.15,
    n_episodes: int = 200,
) -> Dict[str, Any]:
    """
    Baseline policy: always assign the same fixed interest rate.
    Used as comparison for the RL agent.
    """
    # Find nearest action
    action = int(np.argmin(np.abs(INTEREST_RATES - fixed_rate)))

    class FixedRateAgent:
        def predict(self, obs, deterministic=True):
            return np.array([action]), None

    return evaluate_agent(FixedRateAgent(), env, n_episodes=n_episodes)


def baseline_random(env: MicroLoanEnv, n_episodes: int = 200) -> Dict[str, Any]:
    """Baseline: random interest rate selection."""

    class RandomAgent:
        def predict(self, obs, deterministic=True):
            return np.array([env.action_space.sample()]), None

    return evaluate_agent(RandomAgent(), env, n_episodes=n_episodes)


def plot_results(
    rl_results: Dict,
    baseline_results: Dict,
    save_dir: str = "plots",
):
    """Generate evaluation plots."""
    Path(save_dir).mkdir(exist_ok=True)

    rl_df = rl_results["records"]
    bl_df = baseline_results["records"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("RL Loan Pricing Agent — Evaluation", fontsize=14, fontweight="bold")

    # ── 1. Rate distribution by group ────────────────────────────────────────
    ax = axes[0, 0]
    ax.set_title("Interest Rate Distribution by Group")
    for i, g in enumerate(GROUPS):
        rates = rl_df[rl_df["demographic_group"] == g]["interest_rate"]
        ax.hist(rates * 100, bins=13, alpha=0.6, label=g.replace("_", " ").title())
    ax.set_xlabel("Interest Rate (%)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)

    # ── 2. Repayment rate comparison ─────────────────────────────────────────
    ax = axes[0, 1]
    ax.set_title("Repayment Rate by Group: RL vs Baseline")
    x = np.arange(len(GROUPS))
    rl_repay = [rl_results["group_metrics"].get(g, {}).get("repayment_rate", 0) for g in GROUPS]
    bl_repay = [baseline_results["group_metrics"].get(g, {}).get("repayment_rate", 0) for g in GROUPS]
    w = 0.35
    ax.bar(x - w/2, rl_repay, w, label="RL Agent", color="steelblue")
    ax.bar(x + w/2, bl_repay, w, label="Baseline (15%)", color="orange")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", "\n") for g in GROUPS], fontsize=8)
    ax.set_ylabel("Repayment Rate")
    ax.legend()
    ax.axhline(0.80, color="red", linestyle="--", alpha=0.5, label="80% target")

    # ── 3. Mean rate by group (fairness view) ─────────────────────────────────
    ax = axes[1, 0]
    ax.set_title("Mean Interest Rate by Group (Fairness Check)")
    rl_rates = [rl_results["group_metrics"].get(g, {}).get("mean_rate", 0) * 100 for g in GROUPS]
    bl_rates = [baseline_results["group_metrics"].get(g, {}).get("mean_rate", 0) * 100 for g in GROUPS]
    ax.bar(x - w/2, rl_rates, w, label="RL Agent", color="steelblue")
    ax.bar(x + w/2, bl_rates, w, label="Baseline", color="orange")
    ax.axhline(np.mean(rl_rates), color="steelblue", linestyle="--", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", "\n") for g in GROUPS], fontsize=8)
    ax.set_ylabel("Mean Rate (%)")
    ax.legend()

    # ── 4. Cumulative reward over episodes ────────────────────────────────────
    ax = axes[1, 1]
    ax.set_title("Cumulative Episode Reward")
    episodes = rl_df["episode"].unique()
    rl_ep_rewards = rl_df.groupby("episode")["reward"].sum().values
    bl_ep_rewards = bl_df.groupby("episode")["reward"].sum().values
    ax.plot(np.cumsum(rl_ep_rewards), label="RL Agent", color="steelblue")
    ax.plot(np.cumsum(bl_ep_rewards), label="Baseline", color="orange")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Reward")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "evaluation_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {path}")


import os
