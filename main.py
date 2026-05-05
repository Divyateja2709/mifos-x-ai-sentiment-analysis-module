"""
main.py
-------
Entry point for the Dynamic Loan Pricing RL module.

Usage:
    python main.py --mode data                          # Generate dataset
    python main.py --mode train --agent ppo             # Train PPO agent
    python main.py --mode train --agent dqn             # Train DQN agent
    python main.py --mode evaluate --model models/ppo_loan_pricing
    python main.py --mode demo                          # Quick demo (no training)
    python main.py --mode api --model models/ppo_loan_pricing
"""

import argparse
import numpy as np
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dynamic Loan Pricing — Mifos X AI Module"
    )
    parser.add_argument(
        "--mode",
        choices=["data", "train", "evaluate", "demo", "api", "test"],
        default="demo",
        help="Operation mode"
    )
    parser.add_argument("--agent", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--fairness", type=float, default=0.3)
    parser.add_argument("--shock", type=float, default=0.05)
    parser.add_argument("--model", type=str, default="models/ppo_loan_pricing")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--eval-episodes", type=int, default=200)
    return parser.parse_args()


def run_demo():
    """Run a quick demo without training — shows how the environment works."""
    from env.loan_env import MicroLoanEnv, INTEREST_RATES
    from env.client_model import GROUPS
    from fairness.fairness_layer import FairnessMonitor

    print("=" * 65)
    print("  DEMO: Random Agent on MicroLoanEnv")
    print("=" * 65)

    env = MicroLoanEnv(
        n_clients_per_episode=20,
        fairness_lambda=0.3,
        economic_shock_prob=0.10,
        render_mode="human",
    )
    fairness = FairnessMonitor()

    total_reward = 0.0
    obs, info = env.reset(seed=42)

    done = False
    while not done:
        action = env.action_space.sample()  # random policy
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        fairness.record(info["group"], info["interest_rate"], info["repaid"])

    print(f"\nEpisode total reward: {total_reward:.3f}")
    print("\n" + fairness.summary_report())


def run_data_generation():
    from data.data_generator import generate_loan_dataset, get_dataset_stats
    print("Generating synthetic loan dataset...")
    df = generate_loan_dataset(n_samples=10_000, save_path="data/historical_loans.csv")
    stats = get_dataset_stats(df)
    print(f"\nGenerated {len(df):,} loan records")
    print(f"Overall repayment rate: {stats['overall_repayment_rate']:.1%}")
    print("Group repayment rates:")
    for g, r in stats["group_repayment_rates"].items():
        print(f"  {g:22s}: {r:.1%}")


def run_evaluate(model_path: str):
    from env.loan_env import MicroLoanEnv
    from evaluation.evaluator import evaluate_agent, baseline_fixed_rate, baseline_random

    print(f"Loading model from {model_path}...")

    if not os.path.exists(model_path + ".zip"):
        print(f"ERROR: Model not found at {model_path}.zip")
        print("Train a model first: python main.py --mode train --agent ppo")
        sys.exit(1)

    from stable_baselines3 import PPO
    agent = PPO.load(model_path)

    env = MicroLoanEnv(n_clients_per_episode=100, fairness_lambda=0.3)
    print("Evaluating RL agent (200 episodes)...")
    rl = evaluate_agent(agent, env, n_episodes=200)
    bl = baseline_fixed_rate(env, fixed_rate=0.15, n_episodes=200)
    rnd = baseline_random(env, n_episodes=200)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"{'':25s} {'Mean Reward':>12} {'Repay Rate':>12} {'Mean Rate':>10}")
    print(f"{'RL Agent':25s} {rl['mean_reward']:>12.3f} {rl['repayment_rate']:>12.1%} {rl['mean_rate']:>10.1%}")
    print(f"{'Fixed 15% Baseline':25s} {bl['mean_reward']:>12.3f} {bl['repayment_rate']:>12.1%} {bl['mean_rate']:>10.1%}")
    print(f"{'Random Baseline':25s} {rnd['mean_reward']:>12.3f} {rnd['repayment_rate']:>12.1%} {rnd['mean_rate']:>10.1%}")

    print(f"\nFairness: {'FAIR' if rl['is_fair'] else 'UNFAIR'}")
    if rl["fairness_violations"]:
        for v in rl["fairness_violations"]:
            print(f"  - {v}")

    try:
        from evaluation.evaluator import plot_results
        plot_results(rl, bl, save_dir="plots")
    except Exception as e:
        print(f"Could not generate plots: {e}")


def run_api(model_path: str, port: int):
    from api.app import app, load_agent
    load_agent(model_path)
    print(f"API starting on http://localhost:{port}")
    print("Endpoints:")
    print("  POST /api/v1/pricing/recommend")
    print("  POST /api/v1/pricing/batch")
    print("  GET  /api/v1/fairness/report")
    print("  GET  /api/v1/health")
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "demo":
        run_demo()

    elif args.mode == "data":
        run_data_generation()

    elif args.mode == "train":
        from training.train import train
        train(args)

    elif args.mode == "evaluate":
        run_evaluate(args.model)

    elif args.mode == "api":
        run_api(args.model, args.port)

    elif args.mode == "test":
        import subprocess
        result = subprocess.run(
            ["python", "-m", "pytest", "tests/", "-v"],
            capture_output=False
        )
        sys.exit(result.returncode)
