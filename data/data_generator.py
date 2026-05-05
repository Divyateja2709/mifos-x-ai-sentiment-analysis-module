"""
data_generator.py
-----------------
Generates synthetic micro-loan datasets calibrated to Mifos X data structure.
Used for environment calibration, pre-training, and evaluation baselines.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from env.client_model import generate_client, compute_repayment_probability, GROUPS


def generate_loan_dataset(
    n_samples: int = 10_000,
    interest_rate_range: tuple = (0.05, 0.35),
    seed: int = 42,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a synthetic historical loan dataset mimicking Mifos X records.

    Each row = one loan with client features + assigned rate + outcome.

    Args:
        n_samples: Number of loan records to generate
        interest_rate_range: (min_rate, max_rate) for random historical rates
        seed: Random seed for reproducibility
        save_path: If provided, saves CSV to this path

    Returns:
        DataFrame with columns matching Mifos X loan schema
    """
    rng = np.random.default_rng(seed)
    records = []

    for i in range(n_samples):
        client = generate_client(i, rng)

        # Historical rate: randomly assigned (simulates old fixed-rate policy)
        rate = rng.uniform(*interest_rate_range)

        # Simulate outcome
        repay_prob = compute_repayment_probability(client, rate)
        repaid = bool(rng.random() < repay_prob)

        records.append({
            # Client features
            "client_id": client.client_id,
            "demographic_group": client.demographic_group,
            "income_monthly": round(client.income_monthly, 2),
            "credit_score": round(client.credit_score, 4),
            "loan_history_count": client.loan_history_count,
            "past_repayment_rate": round(client.past_repayment_rate, 4),
            "loan_amount_requested": round(client.loan_amount_requested, 2),
            "employment_stability": round(client.employment_stability, 4),
            "age": client.age,
            "dependents": client.dependents,

            # Loan details
            "interest_rate_assigned": round(rate, 4),
            "interest_rate_pct": round(rate * 100, 2),

            # Outcome
            "repaid": int(repaid),
            "repayment_probability_true": round(repay_prob, 4),

            # Derived
            "annual_interest_income": round(client.loan_amount_requested * rate * int(repaid), 2),
            "debt_to_income": round(client.loan_amount_requested / (client.income_monthly * 12), 4),
        })

    df = pd.DataFrame(records)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Dataset saved to {save_path} ({len(df)} records)")

    return df


def load_or_generate(path: str = "data/historical_loans.csv", n_samples: int = 10_000) -> pd.DataFrame:
    """Load existing dataset or generate a new one."""
    p = Path(path)
    if p.exists():
        print(f"Loading existing dataset from {path}")
        return pd.read_csv(path)
    else:
        print(f"Generating new dataset ({n_samples} samples)...")
        return generate_loan_dataset(n_samples=n_samples, save_path=path)


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for the dataset."""
    stats = {
        "total_loans": len(df),
        "overall_repayment_rate": df["repaid"].mean(),
        "mean_interest_rate": df["interest_rate_assigned"].mean(),
        "mean_loan_amount": df["loan_amount_requested"].mean(),
        "group_repayment_rates": df.groupby("demographic_group")["repaid"].mean().to_dict(),
        "group_mean_rates": df.groupby("demographic_group")["interest_rate_assigned"].mean().to_dict(),
        "group_counts": df["demographic_group"].value_counts().to_dict(),
    }
    return stats


if __name__ == "__main__":
    df = generate_loan_dataset(n_samples=10_000, save_path="data/historical_loans.csv")
    stats = get_dataset_stats(df)
    print("\n=== Dataset Statistics ===")
    print(f"Total loans:        {stats['total_loans']:,}")
    print(f"Repayment rate:     {stats['overall_repayment_rate']:.1%}")
    print(f"Mean interest rate: {stats['mean_interest_rate']:.1%}")
    print(f"Mean loan amount:   ${stats['mean_loan_amount']:.2f}")
    print("\nRepayment rate by group:")
    for g, r in stats["group_repayment_rates"].items():
        print(f"  {g:22s}: {r:.1%}")
    print("\nMean rate by group:")
    for g, r in stats["group_mean_rates"].items():
        print(f"  {g:22s}: {r:.1%}")
