"""
loan_env.py
-----------
Gymnasium environment for dynamic micro-loan pricing.

State:   Client financial characteristics (9-dim vector)
Action:  Discrete interest rate bucket (0–12 → 5% to 35% in 2.5% steps)
Reward:  Multi-objective: institutional profit + repayment incentive − fairness penalty
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
import json
from pathlib import Path

from env.client_model import (
    ClientProfile,
    generate_client,
    compute_repayment_probability,
    compute_institutional_profit,
    client_to_observation,
    GROUPS,
)


# Interest rate action space: 5% to 35% in 2.5% steps = 13 actions
INTEREST_RATES = np.linspace(0.05, 0.35, 13)


class MicroLoanEnv(gym.Env):
    """
    Gymnasium environment simulating dynamic pricing of micro-loans.

    Each episode = one loan application.
    The agent observes client features and chooses an interest rate.
    Reward encodes profit, repayment success, and fairness.

    Args:
        n_clients_per_episode: How many loan decisions per episode (default 1)
        fairness_lambda: Weight on fairness penalty in reward (0 = no fairness)
        economic_shock: Probability of macro shock reducing repayment rates
        seed: Random seed
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        n_clients_per_episode: int = 1,
        fairness_lambda: float = 0.3,
        economic_shock_prob: float = 0.05,
        render_mode: Optional[str] = None,
        repayment_params_path: Optional[str] = None,
    ):
        super().__init__()

        self.n_clients_per_episode = n_clients_per_episode
        self.fairness_lambda = fairness_lambda
        self.economic_shock_prob = economic_shock_prob
        self.render_mode = render_mode
        self.repayment_params = self._maybe_load_repayment_params(repayment_params_path)

        # ── Spaces ──────────────────────────────────────────────────────────
        # Observation: 9-dim continuous client features
        self.observation_space = spaces.Box(
            low=np.zeros(9, dtype=np.float32),
            high=np.ones(9, dtype=np.float32),
            dtype=np.float32,
        )

        # Action: discrete interest rate index
        self.action_space = spaces.Discrete(len(INTEREST_RATES))

        # ── Internal state ───────────────────────────────────────────────────
        self._rng = np.random.default_rng()
        self._current_client: Optional[ClientProfile] = None
        self._client_id_counter = 0
        self._episode_step = 0

        # Rolling fairness tracker: mean rate offered per group
        self._group_rate_history: Dict[str, list] = {g: [] for g in GROUPS}

        # Episode log
        self._episode_log: list = []

    # ── Gym Interface ────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._episode_step = 0
        self._episode_log = []
        self._current_client = self._sample_client()

        obs = client_to_observation(self._current_client)
        info = {"client_id": self._current_client.client_id,
                "group": self._current_client.demographic_group}
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        assert self._current_client is not None, "Call reset() before step()"
        assert self.action_space.contains(action), f"Invalid action {action}"

        client = self._current_client
        interest_rate = float(INTEREST_RATES[action])

        # ── Economic shock ───────────────────────────────────────────────────
        shock_factor = 1.0
        if self._rng.random() < self.economic_shock_prob:
            shock_factor = self._rng.uniform(0.5, 0.8)  # reduce repayment prob

        # ── Simulate repayment ───────────────────────────────────────────────
        repay_prob = (
            compute_repayment_probability(client, interest_rate, params=self.repayment_params)
            * shock_factor
        )
        repaid = bool(self._rng.random() < repay_prob)

        # ── Compute reward components ────────────────────────────────────────
        profit = compute_institutional_profit(
            client.loan_amount_requested, interest_rate, repaid
        )
        profit_norm = np.clip(profit / 500.0, -1.0, 1.0)  # normalize to [-1, 1]

        repayment_bonus = 0.5 if repaid else -0.2

        fairness_penalty = self._compute_fairness_penalty(
            client.demographic_group, interest_rate
        )

        reward = (
            0.5 * profit_norm
            + 0.3 * repayment_bonus
            - self.fairness_lambda * fairness_penalty
        )

        # ── Update history ───────────────────────────────────────────────────
        self._group_rate_history[client.demographic_group].append(interest_rate)
        self._episode_log.append({
            "client_id": client.client_id,
            "group": client.demographic_group,
            "interest_rate": interest_rate,
            "repaid": repaid,
            "profit": profit,
            "reward": reward,
            "repay_prob": repay_prob,
        })

        # ── Advance ──────────────────────────────────────────────────────────
        self._episode_step += 1
        terminated = self._episode_step >= self.n_clients_per_episode
        truncated = False

        if not terminated:
            self._current_client = self._sample_client()
            obs = client_to_observation(self._current_client)
        else:
            obs = client_to_observation(client)  # terminal obs

        info = {
            "interest_rate": interest_rate,
            "repaid": repaid,
            "profit": profit,
            "repay_prob": repay_prob,
            "group": client.demographic_group,
            "fairness_penalty": fairness_penalty,
            "economic_shock": shock_factor < 1.0,
        }

        if self.render_mode == "human":
            self._render_step(client, interest_rate, repaid, profit, reward)

        return obs, float(reward), terminated, truncated, info

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _sample_client(self) -> ClientProfile:
        self._client_id_counter += 1
        return generate_client(self._client_id_counter, self._rng)

    def _maybe_load_repayment_params(self, path: Optional[str]) -> Optional[Dict[str, Any]]:
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Repayment params not found: {path}")
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Repayment params JSON must be an object/dict")
        return data

    def _compute_fairness_penalty(self, group: str, rate: float) -> float:
        """
        Fairness penalty based on demographic parity:
        penalize if this group is being charged significantly more than average.
        """
        all_rates = []
        for g, rates in self._group_rate_history.items():
            all_rates.extend(rates[-50:])  # use recent history

        if len(all_rates) < 10:
            return 0.0  # not enough data yet

        overall_mean = np.mean(all_rates)
        group_rates = self._group_rate_history[group][-20:]

        if len(group_rates) < 3:
            return 0.0

        group_mean = np.mean(group_rates)
        disparity = group_mean - overall_mean

        # Penalize if this group is being charged MORE than average
        penalty = max(0.0, disparity / 0.10)  # normalize by 10% rate difference
        return float(np.clip(penalty, 0.0, 2.0))

    def get_episode_log(self) -> list:
        return self._episode_log.copy()

    def render(self):
        if self.render_mode == "ansi":
            if self._current_client:
                c = self._current_client
                print(f"[Client {c.client_id}] Group={c.demographic_group} "
                      f"Income=${c.income_monthly:.0f} Credit={c.credit_score:.2f} "
                      f"Loan=${c.loan_amount_requested:.0f}")

    def _render_step(self, client, rate, repaid, profit, reward):
        status = "REPAID" if repaid else "DEFAULT"
        print(f"Client {client.client_id:4d} | {client.demographic_group:20s} | "
              f"Rate={rate*100:.1f}% | {status} | "
              f"Profit=${profit:+.2f} | Reward={reward:+.3f}")

    def close(self):
        pass
