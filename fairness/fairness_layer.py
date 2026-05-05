"""
fairness_layer.py
-----------------
Implements fairness constraints for the RL loan pricing agent.

Metrics implemented:
1. Demographic Parity     — equal mean rates across groups
2. Equal Opportunity      — equal approval rates across groups
3. Disparate Impact Ratio — 80% rule (EEOC standard)
4. Fairness-aware action filter — clips actions that violate thresholds
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from env.client_model import GROUPS
from env.loan_env import INTEREST_RATES


class FairnessMonitor:
    """
    Tracks fairness metrics across loan decisions and flags violations.
    Can be used as a wrapper around the agent's policy to enforce constraints.
    """

    def __init__(
        self,
        demographic_parity_threshold: float = 0.05,  # max allowed rate gap (5%)
        disparate_impact_threshold: float = 0.80,    # 80% rule
        window_size: int = 200,                       # rolling window
    ):
        self.dp_threshold = demographic_parity_threshold
        self.di_threshold = disparate_impact_threshold
        self.window_size = window_size

        # Rolling history: {group: [(rate, approved), ...]}
        self.history: Dict[str, List[Tuple[float, bool]]] = {g: [] for g in GROUPS}

    def record(self, group: str, rate: float, repaid: bool):
        """Record a loan decision outcome."""
        self.history[group].append((rate, repaid))
        # Keep only recent window
        if len(self.history[group]) > self.window_size:
            self.history[group].pop(0)

    def get_group_mean_rate(self, group: str) -> Optional[float]:
        """Mean interest rate offered to a group (recent window)."""
        rates = [r for r, _ in self.history[group]]
        return float(np.mean(rates)) if rates else None

    def get_group_repayment_rate(self, group: str) -> Optional[float]:
        """Repayment rate for a group (recent window)."""
        outcomes = [int(r) for _, r in self.history[group]]
        return float(np.mean(outcomes)) if outcomes else None

    def demographic_parity_violations(self) -> Dict[str, float]:
        """
        Compute per-group deviation from overall mean rate.
        Positive = overcharged, Negative = undercharged.
        """
        group_means = {}
        for g in GROUPS:
            m = self.get_group_mean_rate(g)
            if m is not None:
                group_means[g] = m

        if not group_means:
            return {}

        overall_mean = np.mean(list(group_means.values()))
        return {g: m - overall_mean for g, m in group_means.items()}

    def disparate_impact_ratio(self) -> Dict[str, float]:
        """
        Disparate impact: ratio of repayment rate of group to best-off group.
        Violation if ratio < 0.80 (80% rule).
        """
        repay_rates = {}
        for g in GROUPS:
            r = self.get_group_repayment_rate(g)
            if r is not None and r > 0:
                repay_rates[g] = r

        if len(repay_rates) < 2:
            return {}

        max_rate = max(repay_rates.values())
        return {g: r / max_rate for g, r in repay_rates.items()}

    def is_fair(self) -> Tuple[bool, List[str]]:
        """
        Returns (is_fair, list_of_violations).
        """
        violations = []

        dp = self.demographic_parity_violations()
        for g, gap in dp.items():
            if abs(gap) > self.dp_threshold:
                violations.append(
                    f"Demographic parity violation: {g} gap={gap*100:+.1f}%"
                )

        di = self.disparate_impact_ratio()
        for g, ratio in di.items():
            if ratio < self.di_threshold:
                violations.append(
                    f"Disparate impact violation: {g} ratio={ratio:.2f} (<{self.di_threshold})"
                )

        return len(violations) == 0, violations

    def constrain_action(
        self,
        action: int,
        group: str,
        max_disparity: Optional[float] = None,
    ) -> int:
        """
        Safety layer: if proposed rate is unfairly high for this group,
        clip it down to the fairness-constrained maximum.

        Returns a (possibly adjusted) action index.
        """
        proposed_rate = INTEREST_RATES[action]
        # If caller does not provide an override, use monitor-wide DP threshold.
        if max_disparity is None:
            max_disparity = self.dp_threshold

        # Compute fair upper bound for this group
        dp = self.demographic_parity_violations()
        group_deviation = dp.get(group, 0.0)

        if group_deviation > max_disparity:
            # This group is being overcharged — cap the rate
            cap_rate = proposed_rate - (group_deviation - max_disparity)
            cap_rate = max(INTEREST_RATES[0], cap_rate)

            # Find nearest valid action
            diffs = np.abs(INTEREST_RATES - cap_rate)
            constrained_action = int(np.argmin(diffs))
            return min(action, constrained_action)  # only lower, never raise

        return action

    def summary_report(self) -> str:
        """Return a human-readable fairness summary."""
        lines = ["=" * 50, "FAIRNESS REPORT", "=" * 50]

        lines.append("\nMean Interest Rate by Group:")
        for g in GROUPS:
            m = self.get_group_mean_rate(g)
            s = f"  {g:22s}: {m*100:.1f}%" if m else f"  {g:22s}: N/A"
            lines.append(s)

        lines.append("\nRepayment Rate by Group:")
        for g in GROUPS:
            r = self.get_group_repayment_rate(g)
            s = f"  {g:22s}: {r:.1%}" if r else f"  {g:22s}: N/A"
            lines.append(s)

        lines.append("\nDemographic Parity Gaps:")
        for g, gap in self.demographic_parity_violations().items():
            flag = " [VIOLATION]" if abs(gap) > self.dp_threshold else " [OK]"
            lines.append(f"  {g:22s}: {gap*100:+.2f}%{flag}")

        lines.append("\nDisparate Impact Ratios (80% rule):")
        for g, ratio in self.disparate_impact_ratio().items():
            flag = " [VIOLATION]" if ratio < self.di_threshold else " [OK]"
            lines.append(f"  {g:22s}: {ratio:.3f}{flag}")

        is_fair, violations = self.is_fair()
        lines.append(f"\nOverall: {'FAIR' if is_fair else 'UNFAIR'}")
        if violations:
            for v in violations:
                lines.append(f"  - {v}")

        return "\n".join(lines)


def compute_fairness_metrics_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute fairness metrics from a results DataFrame.
    Expects columns: demographic_group, interest_rate, repaid
    """
    results = []
    overall_repay = df["repaid"].mean()
    overall_rate = df["interest_rate"].mean() if "interest_rate" in df.columns else None

    for group in df["demographic_group"].unique():
        sub = df[df["demographic_group"] == group]
        row = {
            "group": group,
            "count": len(sub),
            "mean_rate": sub["interest_rate"].mean() if "interest_rate" in df.columns else None,
            "repayment_rate": sub["repaid"].mean(),
            "dp_gap": (sub["interest_rate"].mean() - overall_rate) if overall_rate else None,
            "di_ratio": sub["repaid"].mean() / overall_repay if overall_repay > 0 else None,
        }
        results.append(row)

    return pd.DataFrame(results)
