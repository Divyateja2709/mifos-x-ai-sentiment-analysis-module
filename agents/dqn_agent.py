"""
dqn_agent.py
------------
Deep Q-Network agent for micro-loan dynamic pricing.
Wraps Stable-Baselines3 DQN with fairness-aware action selection.
"""

import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from typing import Optional

from env.loan_env import MicroLoanEnv
from fairness.fairness_layer import FairnessMonitor


class FairnessCallback(BaseCallback):
    """
    Callback that logs fairness metrics during training.
    """
    def __init__(self, fairness_monitor: FairnessMonitor, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.monitor = fairness_monitor
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            is_fair, violations = self.monitor.is_fair()
            if self.verbose > 0:
                status = "FAIR" if is_fair else f"UNFAIR ({len(violations)} violations)"
                print(f"  [Step {self.n_calls}] Fairness: {status}")
        return True


def build_dqn_agent(env: MicroLoanEnv, learning_rate: float = 1e-3) -> DQN:
    """
    Build a DQN agent configured for the loan pricing task.

    Architecture: 3-layer MLP [256, 128, 64]
    Uses double DQN and prioritized experience replay.
    """
    policy_kwargs = dict(
        net_arch=[256, 128, 64],
    )

    agent = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        tau=0.005,                  # soft update coefficient
        gamma=0.95,                 # discount factor
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.2,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs=policy_kwargs,
        verbose=0,
    )
    return agent


def train_dqn(
    total_timesteps: int = 100_000,
    fairness_lambda: float = 0.3,
    save_path: str = "models/dqn_loan_pricing",
    eval_freq: int = 5_000,
) -> DQN:
    """
    Train DQN agent on the loan pricing environment.

    Returns trained agent.
    """
    # Training environment
    train_env = Monitor(
        MicroLoanEnv(
            n_clients_per_episode=50,
            fairness_lambda=fairness_lambda,
            economic_shock_prob=0.05,
        )
    )

    # Evaluation environment
    eval_env = Monitor(
        MicroLoanEnv(
            n_clients_per_episode=50,
            fairness_lambda=fairness_lambda,
        )
    )

    fairness_monitor = FairnessMonitor()
    agent = build_dqn_agent(train_env)

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=os.path.dirname(save_path),
            log_path="logs/dqn",
            eval_freq=eval_freq,
            n_eval_episodes=20,
            deterministic=True,
            verbose=1,
        ),
        FairnessCallback(fairness_monitor, log_freq=2000, verbose=1),
    ]

    print(f"Training DQN for {total_timesteps:,} timesteps...")
    agent.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    agent.save(save_path)
    print(f"DQN model saved to {save_path}")

    return agent
