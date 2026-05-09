"""
calibrate.py
------------
Fit a simple repayment model from historical loan outcomes and export parameters
that can be plugged into `MicroLoanEnv(repayment_params_path=...)`.

This supports:
- The repo's synthetic dataset (`data/historical_loans.csv`)
- Any CSV that can provide the required columns (see `--help`)

Usage:
  python -m calibration.calibrate --input data/historical_loans.csv --output calibration/repayment_params.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss


REQUIRED_COLUMNS = {
    "income_monthly",
    "credit_score",
    "past_repayment_rate",
    "employment_stability",
    "loan_amount_requested",
    "interest_rate_assigned",
    "repaid",
}


def _build_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Feature engineering aligned with `env.client_model.repayment_logit_score`.
    """
    income_norm = np.clip(df["income_monthly"].to_numpy(dtype=float) / 500.0, 0.0, 1.0)
    interest_rate = df["interest_rate_assigned"].to_numpy(dtype=float)
    burden = (df["loan_amount_requested"].to_numpy(dtype=float) * interest_rate) / (
        df["income_monthly"].to_numpy(dtype=float) * 12.0 + 1e-6
    )
    burden = np.clip(burden, 0.0, 1.0)

    X = np.column_stack(
        [
            df["credit_score"].to_numpy(dtype=float),
            income_norm,
            df["past_repayment_rate"].to_numpy(dtype=float),
            df["employment_stability"].to_numpy(dtype=float),
            burden,
            (interest_rate - 0.10),
        ]
    )
    y = df["repaid"].to_numpy(dtype=int)
    return X, y


def fit_params(df: pd.DataFrame, seed: int = 42) -> Dict[str, Any]:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    X, y = _build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    # Keep it simple + interpretable. We want coefficients to map 1:1 into the simulator.
    model = LogisticRegression(max_iter=2000, solver="lbfgs")
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, p_test))
    ll = float(log_loss(y_test, p_test))

    coef = model.coef_.reshape(-1).tolist()
    intercept = float(model.intercept_[0])

    params = {
        "intercept": intercept,
        "w_credit_score": float(coef[0]),
        "w_income_norm": float(coef[1]),
        "w_past_repayment_rate": float(coef[2]),
        "w_employment_stability": float(coef[3]),
        "w_burden": float(coef[4]),
        "w_interest_rate": float(coef[5]),
        "interest_rate_center": 0.10,
        "fit_report": {
            "n_rows": int(len(df)),
            "repayment_rate": float(np.mean(y)),
            "test_auc": auc,
            "test_log_loss": ll,
        },
    }
    return params


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate simulator repayment model from historical CSV data.")
    p.add_argument("--input", required=True, help="Path to CSV with historical loans.")
    p.add_argument("--output", default="calibration/repayment_params.json", help="Where to write params JSON.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    params = fit_params(df, seed=args.seed)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(params, indent=2), encoding="utf-8")

    rep = params["fit_report"]
    print("Saved calibrated repayment parameters.")
    print(f"  Output:        {out}")
    print(f"  Rows:          {rep['n_rows']}")
    print(f"  Repay rate:    {rep['repayment_rate']:.1%}")
    print(f"  Test AUC:      {rep['test_auc']:.3f}")
    print(f"  Test log-loss: {rep['test_log_loss']:.3f}")


if __name__ == "__main__":
    main()

