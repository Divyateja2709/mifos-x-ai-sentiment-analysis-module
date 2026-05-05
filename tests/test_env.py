"""
test_env.py
-----------
Unit tests for the MicroLoanEnv Gymnasium environment.
Run with: python -m pytest tests/ -v
"""

import pytest
import numpy as np
import gymnasium as gym

from env.loan_env import MicroLoanEnv, INTEREST_RATES
from env.client_model import (
    generate_client, client_to_observation, compute_repayment_probability,
    compute_institutional_profit, GROUPS
)
from fairness.fairness_layer import FairnessMonitor


# ── Client Model Tests ────────────────────────────────────────────────────────

class TestClientModel:

    def test_generate_client_fields(self):
        client = generate_client(1)
        assert 0 < client.income_monthly < 5000
        assert 0 <= client.credit_score <= 1
        assert client.demographic_group in GROUPS
        assert 18 <= client.age <= 70

    def test_repayment_prob_range(self):
        client = generate_client(1)
        for rate in INTEREST_RATES:
            p = compute_repayment_probability(client, rate)
            assert 0.0 <= p <= 1.0, f"Probability out of range: {p}"

    def test_higher_rate_lower_repayment(self):
        """Higher interest rates should generally reduce repayment probability."""
        client = generate_client(42)
        p_low = compute_repayment_probability(client, 0.05)
        p_high = compute_repayment_probability(client, 0.35)
        assert p_low > p_high, "Expected higher rate to reduce repayment probability"

    def test_observation_shape(self):
        client = generate_client(1)
        obs = client_to_observation(client)
        assert obs.shape == (9,)
        assert obs.dtype == np.float32
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0 + 1e-6)  # allow tiny float error

    def test_profit_repaid(self):
        profit = compute_institutional_profit(1000, 0.20, repaid=True)
        assert profit > 0

    def test_profit_defaulted(self):
        profit = compute_institutional_profit(1000, 0.20, repaid=False)
        assert profit < 0


# ── Environment Tests ─────────────────────────────────────────────────────────

class TestMicroLoanEnv:

    def setup_method(self):
        self.env = MicroLoanEnv(n_clients_per_episode=10, fairness_lambda=0.3)

    def test_reset_returns_correct_shape(self):
        obs, info = self.env.reset(seed=42)
        assert obs.shape == (9,)
        assert isinstance(info, dict)
        assert "group" in info

    def test_step_returns_correct_types(self):
        self.env.reset(seed=0)
        action = self.env.action_space.sample()
        obs, reward, terminated, truncated, info = self.env.step(action)

        assert obs.shape == (9,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_terminates(self):
        obs, _ = self.env.reset(seed=1)
        done = False
        steps = 0
        while not done:
            action = self.env.action_space.sample()
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            steps += 1
            assert steps <= 100, "Episode did not terminate"

        assert steps == 10  # n_clients_per_episode

    def test_valid_actions_only(self):
        self.env.reset()
        for action in range(len(INTEREST_RATES)):
            self.env.reset(seed=action)
            obs, reward, _, _, info = self.env.step(action)
            rate = info["interest_rate"]
            assert abs(rate - INTEREST_RATES[action]) < 1e-6

    def test_episode_log(self):
        obs, _ = self.env.reset(seed=5)
        done = False
        while not done:
            action = self.env.action_space.sample()
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

        log = self.env.get_episode_log()
        assert len(log) == 10
        assert all("interest_rate" in r for r in log)
        assert all("repaid" in r for r in log)

    def test_gym_compatibility(self):
        """Test that environment passes Gymnasium's check."""
        from gymnasium.utils.env_checker import check_env
        env = MicroLoanEnv(n_clients_per_episode=1)
        check_env(env, warn=True)


# ── Fairness Layer Tests ──────────────────────────────────────────────────────

class TestFairnessMonitor:

    def setup_method(self):
        self.monitor = FairnessMonitor()

    def test_no_data_is_fair(self):
        is_fair, violations = self.monitor.is_fair()
        assert is_fair

    def test_records_history(self):
        self.monitor.record("urban_salaried", 0.15, True)
        self.monitor.record("urban_salaried", 0.16, True)
        mean = self.monitor.get_group_mean_rate("urban_salaried")
        assert abs(mean - 0.155) < 1e-6

    def test_detects_overcharging(self):
        """Charging one group much more than others should flag a violation."""
        # Give most groups a fair rate
        for g in GROUPS[:-1]:
            for _ in range(20):
                self.monitor.record(g, 0.15, True)

        # Overcharge one group significantly
        for _ in range(20):
            self.monitor.record(GROUPS[-1], 0.30, True)

        is_fair, violations = self.monitor.is_fair()
        assert not is_fair
        assert len(violations) > 0

    def test_constrain_action_lowers_rate(self):
        """If a group is overcharged, constrain_action should lower the rate."""
        # Overcharge rural_agricultural
        for _ in range(30):
            self.monitor.record("rural_agricultural", 0.32, True)
        for g in GROUPS[:-1]:
            for _ in range(30):
                self.monitor.record(g, 0.12, True)

        # Action 12 = 35% rate — should be constrained
        constrained = self.monitor.constrain_action(12, "rural_agricultural")
        assert constrained < 12


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
