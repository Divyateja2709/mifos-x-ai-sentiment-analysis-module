"""
train.py
--------
Main training script. Supports DQN and PPO agents.
Logs metrics and saves checkpoints.

Usage:
    python -m training.train --agent ppo --steps 200000
    python -m training.train --agent dqn --steps 100000 --fairness 0.5
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from env.loan_env import MicroLoanEnv, INTEREST_RATES
from env.client_model import GROUPS
from fairness.fairness_layer import FairnessMonitor
from evaluation.evaluator import evaluate_agent, baseline_fixed_rate


def parse_args():
    parser = argparse.ArgumentParser(description="Train RL loan pricing agent")
    parser.add_argument("--agent", choices=["dqn", "ppo"], default="ppo")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--fairness", type=float, default=0.3,
                        help="Fairness penalty weight (0=none, 1=max)")
    parser.add_argument("--shock", type=float, default=0.05,
                        help="Economic shock probability")
    parser.add_argument("--n-envs", type=int, default=4,
                        help="Parallel environments (PPO only)")
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--eval-episodes", type=int, default=200)
    return parser.parse_args()


def train(args):
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    save_path = os.path.join(args.save_dir, f"{args.agent}_loan_pricing")

    print("=" * 60)
    print(f"Training {args.agent.upper()} Agent")
    print(f"  Timesteps:      {args.steps:,}")
    print(f"  Fairness lambda: {args.fairness}")
    print(f"  Shock prob:     {args.shock}")
    print(f"  Save path:      {save_path}")
    print("=" * 60)

    start = time.time()

    if args.agent == "ppo":
        from agents.ppo_agent import train_ppo
        agent = train_ppo(
            total_timesteps=args.steps,
            fairness_lambda=args.fairness,
            n_envs=args.n_envs,
            save_path=save_path,
        )
    else:
        from agents.dqn_agent import train_dqn
        agent = train_dqn(
            total_timesteps=args.steps,
            fairness_lambda=args.fairness,
            save_path=save_path,
        )

    elapsed = time.time() - start
    print(f"\nTraining completed in {elapsed:.1f}s")

    # ── Evaluate trained agent ───────────────────────────────────────────────
    print("\nEvaluating trained agent...")
    eval_env = MicroLoanEnv(
        n_clients_per_episode=100,
        fairness_lambda=args.fairness,
        economic_shock_prob=args.shock,
    )

    results = evaluate_agent(agent, eval_env, n_episodes=args.eval_episodes)
    baseline = baseline_fixed_rate(eval_env, fixed_rate=0.15, n_episodes=args.eval_episodes)

    print("\n=== Evaluation Results ===")
    print(f"RL Agent   - Reward: {results['mean_reward']:.3f} +/- {results['std_reward']:.3f}")
    print(f"Baseline   - Reward: {baseline['mean_reward']:.3f} +/- {baseline['std_reward']:.3f}")
    print(f"\nRL Agent repayment rate:  {results['repayment_rate']:.1%}")
    print(f"Baseline repayment rate:  {baseline['repayment_rate']:.1%}")
    print(f"\nRL Agent mean rate:  {results['mean_rate']:.1%}")
    print(f"Baseline mean rate:  {baseline['mean_rate']:.1%}")

    # Save results
    # `results` contains a pandas DataFrame under `records`, which is not JSON-serializable.
    results_for_json = {k: v for k, v in results.items() if k != "records"}
    baseline_for_json = {k: v for k, v in baseline.items() if k != "records"}

    summary = {
        "agent": args.agent,
        "timesteps": args.steps,
        "fairness_lambda": args.fairness,
        "training_time_seconds": round(elapsed, 1),
        "rl_results": results_for_json,
        "baseline_results": baseline_for_json,
    }
    results_path = os.path.join(args.save_dir, f"{args.agent}_results.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return agent, results


if __name__ == "__main__":
    args = parse_args()
    train(args)
