"""
ppo_agent.py
------------
Proximal Policy Optimization agent for micro-loan dynamic pricing.
PPO is generally more stable than DQN for this task due to on-policy updates.
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from typing import Optional

from env.loan_env import MicroLoanEnv


def make_env(fairness_lambda: float = 0.3, seed: int = 0):
    """Factory for creating vectorized environments."""
    def _init():
        env = Monitor(
            MicroLoanEnv(
                n_clients_per_episode=50,
                fairness_lambda=fairness_lambda,
                economic_shock_prob=0.05,
            )
        )
        env.reset(seed=seed)
        return env
    return _init


def build_ppo_agent(env, learning_rate: float = 3e-4) -> PPO:
    """
    Build PPO agent with tuned hyperparameters for loan pricing.

    Architecture: 2-layer MLP [256, 256] for both actor and critic.
    """
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    agent = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=512,            # steps per env per update
        batch_size=64,
        n_epochs=10,
        gamma=0.95,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=0.01,          # entropy bonus for exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=0,
    )
    return agent


def train_ppo(
    total_timesteps: int = 200_000,
    fairness_lambda: float = 0.3,
    n_envs: int = 4,
    save_path: str = "models/ppo_loan_pricing",
    eval_freq: int = 10_000,
) -> PPO:
    """
    Train PPO agent using parallel environments.

    Args:
        total_timesteps: Total env steps for training
        fairness_lambda:  Fairness penalty weight in reward
        n_envs:          Number of parallel environments
        save_path:       Where to save the trained model
        eval_freq:       Evaluation frequency (in steps)

    Returns:
        Trained PPO agent
    """
    # Parallel training envs
    train_env = SubprocVecEnv([make_env(fairness_lambda, seed=i) for i in range(n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Single eval env (no normalization for interpretable metrics)
    eval_env = Monitor(
        MicroLoanEnv(n_clients_per_episode=100, fairness_lambda=fairness_lambda)
    )

    agent = build_ppo_agent(train_env)

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=os.path.dirname(save_path) or ".",
            log_path="logs/ppo",
            eval_freq=max(eval_freq // n_envs, 1),
            n_eval_episodes=20,
            deterministic=True,
            verbose=1,
        ),
    ]

    print(f"Training PPO with {n_envs} parallel envs for {total_timesteps:,} timesteps...")
    agent.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)

    # Save agent and normalization stats together
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    agent.save(save_path)
    train_env.save(save_path + "_vecnorm.pkl")
    print(f"PPO model saved to {save_path}")

    return agent


def load_ppo(
    model_path: str = "models/ppo_loan_pricing",
    vecnorm_path: Optional[str] = None,
) -> tuple:
    """Load a saved PPO model (and optional VecNormalize stats)."""
    agent = PPO.load(model_path)
    vecnorm = None
    if vecnorm_path and os.path.exists(vecnorm_path):
        vecnorm = VecNormalize.load(vecnorm_path, venv=None)
    return agent, vecnorm
