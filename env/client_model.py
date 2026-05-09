"""
client_model.py
---------------
Simulates client characteristics and loan repayment behavior.
Calibrated to match realistic micro-loan dynamics from Mifos X data.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


# ── Demographic groups (for fairness analysis) ──────────────────────────────
GROUPS = ["urban_salaried", "rural_agricultural", "small_business", "informal_worker"]


@dataclass
class ClientProfile:
    """
    Represents a single loan applicant with their financial characteristics.
    These features form the RL state space.
    """
    client_id: int
    income_monthly: float        # USD equivalent
    credit_score: float          # 0–1 normalized
    loan_history_count: int      # number of past loans
    past_repayment_rate: float   # 0–1, historical repayment success
    loan_amount_requested: float # USD
    employment_stability: float  # 0–1 (1 = very stable)
    demographic_group: str       # one of GROUPS
    age: int                     # 18–70
    dependents: int              # number of dependents


def generate_client(client_id: int, rng: Optional[np.random.Generator] = None) -> ClientProfile:
    """
    Generate a synthetic client with realistic micro-finance characteristics.
    Distributions are loosely calibrated to South/Southeast Asian micro-loan data.
    """
    if rng is None:
        rng = np.random.default_rng()

    group = rng.choice(GROUPS, p=[0.30, 0.35, 0.20, 0.15])

    # Income varies by group
    income_params = {
        "urban_salaried":    (450, 120),
        "rural_agricultural":(180, 80),
        "small_business":    (320, 150),
        "informal_worker":   (200, 90),
    }
    mu, sigma = income_params[group]
    income = float(np.clip(rng.normal(mu, sigma), 50, 2000))

    # Credit score correlated with income + group
    base_credit = (income - 50) / 1950  # normalize to 0-1
    credit_noise = rng.normal(0, 0.1)
    credit_score = float(np.clip(base_credit + credit_noise, 0.05, 0.99))

    # Loan history
    loan_history = int(rng.poisson(3))
    past_repayment = float(np.clip(rng.beta(credit_score * 8 + 1, 2), 0.1, 1.0))

    # Loan amount: 1–6× monthly income
    multiplier = rng.uniform(1, 6)
    loan_amount = float(round(income * multiplier, 2))

    employment = float(np.clip(rng.beta(3, 2) if group == "urban_salaried" else rng.beta(2, 3), 0.1, 1.0))

    age = int(rng.integers(20, 65))
    dependents = int(rng.poisson(2.5))

    return ClientProfile(
        client_id=client_id,
        income_monthly=income,
        credit_score=credit_score,
        loan_history_count=loan_history,
        past_repayment_rate=past_repayment,
        loan_amount_requested=loan_amount,
        employment_stability=employment,
        demographic_group=group,
        age=age,
        dependents=dependents,
    )


def compute_repayment_probability(
    client: ClientProfile,
    interest_rate: float,
    params: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Compute the probability that a client repays their loan given an interest rate.

    Model:
        P(repay) = sigmoid(α·credit + β·income_norm + γ·repay_hist − δ·rate_penalty − ε·burden)

    Where burden = (loan_amount × rate) / (income × 12)
    """
    # Normalize features
    income_norm = np.clip(client.income_monthly / 500, 0, 1)
    burden = (client.loan_amount_requested * interest_rate) / (client.income_monthly * 12 + 1e-6)
    burden = np.clip(burden, 0, 1)

    # Default coefficients (can be overridden via `params`)
    score = repayment_logit_score(
        credit_score=client.credit_score,
        income_norm=income_norm,
        past_repayment_rate=client.past_repayment_rate,
        employment_stability=client.employment_stability,
        burden=burden,
        interest_rate=interest_rate,
        params=params,
    )

    prob = 1.0 / (1.0 + np.exp(-score))  # sigmoid
    return float(np.clip(prob, 0.01, 0.99))


def repayment_logit_score(
    *,
    credit_score: float,
    income_norm: float,
    past_repayment_rate: float,
    employment_stability: float,
    burden: float,
    interest_rate: float,
    params: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Compute the raw logit score for repayment.

    `params` format (all optional; defaults used if missing):
      - intercept
      - w_credit_score
      - w_income_norm
      - w_past_repayment_rate
      - w_employment_stability
      - w_burden
      - w_interest_rate
      - interest_rate_center
    """
    p = params or {}

    intercept = float(p.get("intercept", -0.5))
    w_credit = float(p.get("w_credit_score", 2.5))
    w_income = float(p.get("w_income_norm", 1.2))
    w_hist = float(p.get("w_past_repayment_rate", 1.8))
    w_emp = float(p.get("w_employment_stability", 0.8))
    w_burden = float(p.get("w_burden", -3.0))
    w_rate = float(p.get("w_interest_rate", -2.5))
    rate_center = float(p.get("interest_rate_center", 0.10))

    return (
        intercept
        + w_credit * float(credit_score)
        + w_income * float(income_norm)
        + w_hist * float(past_repayment_rate)
        + w_emp * float(employment_stability)
        + w_burden * float(burden)
        + w_rate * float(interest_rate - rate_center)
    )

def compute_institutional_profit(
    loan_amount: float,
    interest_rate: float,
    repaid: bool,
    cost_of_funds: float = 0.06,
) -> float:
    """
    Compute the institution's profit/loss for a single loan.

    Profit if repaid  = loan × (rate − cost_of_funds)
    Loss if defaulted = −loan × recovery_rate_penalty
    """
    if repaid:
        return loan_amount * (interest_rate - cost_of_funds)
    else:
        return -loan_amount * 0.40  # assume 40% loss on default


def client_to_observation(client: ClientProfile) -> np.ndarray:
    """
    Convert a ClientProfile to a flat numpy observation vector for the RL env.

    Returns shape (9,) float32 array.
    """
    group_encoding = {g: i for i, g in enumerate(GROUPS)}
    return np.array([
        client.income_monthly / 2000.0,          # normalized income
        client.credit_score,                      # already 0–1
        min(client.loan_history_count / 10.0, 1.0),
        client.past_repayment_rate,
        client.loan_amount_requested / 10000.0,  # normalized loan
        client.employment_stability,
        client.age / 70.0,
        client.dependents / 10.0,
        group_encoding[client.demographic_group] / len(GROUPS),
    ], dtype=np.float32)
