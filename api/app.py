"""
app.py
------
Flask REST API for the Dynamic Loan Pricing module.
Exposes endpoints to get interest rate recommendations and fairness reports.

Endpoints:
    POST /api/v1/pricing/recommend   — Get recommended rate for a client
    POST /api/v1/pricing/batch       — Batch rate recommendations
    GET  /api/v1/fairness/report     — Current fairness metrics
    GET  /api/v1/health              — Health check
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from env.client_model import ClientProfile, client_to_observation, GROUPS
from env.loan_env import INTEREST_RATES
from fairness.fairness_layer import FairnessMonitor

app = Flask(__name__)
CORS(app)

# ── Global state ──────────────────────────────────────────────────────────────
_agent = None
_fairness_monitor = FairnessMonitor()
_decision_log = []


def load_agent(model_path: str = None, agent_type: str = "ppo"):
    """Load RL agent from saved model."""
    global _agent
    if model_path and os.path.exists(model_path + ".zip"):
        if agent_type == "ppo":
            from stable_baselines3 import PPO
            _agent = PPO.load(model_path)
        else:
            from stable_baselines3 import DQN
            _agent = DQN.load(model_path)
        print(f"Agent loaded from {model_path}")
    else:
        print("No model found, using heuristic policy")
        _agent = None


def heuristic_rate(profile: ClientProfile) -> float:
    """
    Fallback heuristic policy when no RL model is loaded.
    Based on credit score and debt-to-income ratio.
    """
    dti = profile.loan_amount_requested / (profile.income_monthly * 12)
    base_rate = 0.20  # 20% base
    credit_discount = (profile.credit_score - 0.5) * 0.10  # ±5%
    dti_surcharge = min(dti * 0.15, 0.10)  # up to +10%
    rate = base_rate - credit_discount + dti_surcharge
    return float(np.clip(rate, INTEREST_RATES[0], INTEREST_RATES[-1]))


def dict_to_profile(data: dict, client_id: int = 0) -> ClientProfile:
    """Convert API request dict to ClientProfile."""
    return ClientProfile(
        client_id=client_id,
        income_monthly=float(data.get("income_monthly", 300)),
        credit_score=float(data.get("credit_score", 0.5)),
        loan_history_count=int(data.get("loan_history_count", 0)),
        past_repayment_rate=float(data.get("past_repayment_rate", 0.7)),
        loan_amount_requested=float(data.get("loan_amount_requested", 500)),
        employment_stability=float(data.get("employment_stability", 0.6)),
        demographic_group=data.get("demographic_group", GROUPS[0]),
        age=int(data.get("age", 35)),
        dependents=int(data.get("dependents", 2)),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/v1/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "agent_loaded": _agent is not None,
        "total_decisions": len(_decision_log),
    })


@app.route("/api/v1/pricing/recommend", methods=["POST"])
def recommend():
    """
    Recommend an interest rate for a single client.

    Request body:
    {
        "client_id": 123,
        "income_monthly": 350,
        "credit_score": 0.65,
        "loan_history_count": 2,
        "past_repayment_rate": 0.85,
        "loan_amount_requested": 800,
        "employment_stability": 0.7,
        "demographic_group": "rural_agricultural",
        "age": 32,
        "dependents": 3
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        client_id = data.get("client_id", len(_decision_log))
        profile = dict_to_profile(data, client_id=client_id)

        # Get rate recommendation
        obs = client_to_observation(profile).reshape(1, -1)

        if _agent is not None:
            action, _ = _agent.predict(obs, deterministic=True)
            action = int(action[0])
            rate = float(INTEREST_RATES[action])
            source = "rl_model"
        else:
            rate = heuristic_rate(profile)
            action = int(np.argmin(np.abs(INTEREST_RATES - rate)))
            source = "heuristic"

        # Apply fairness constraint
        constrained_action = _fairness_monitor.constrain_action(action, profile.demographic_group)
        constrained_rate = float(INTEREST_RATES[constrained_action])

        # Log decision
        decision = {
            "client_id": client_id,
            "group": profile.demographic_group,
            "recommended_rate": constrained_rate,
            "raw_rate": rate,
            "fairness_adjusted": constrained_action != action,
            "source": source,
        }
        _decision_log.append(decision)

        return jsonify({
            "client_id": client_id,
            "recommended_interest_rate": round(constrained_rate, 4),
            "recommended_interest_rate_pct": round(constrained_rate * 100, 2),
            "fairness_adjusted": constrained_action != action,
            "source": source,
            "action_index": constrained_action,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/pricing/batch", methods=["POST"])
def batch_recommend():
    """Batch rate recommendations for multiple clients."""
    try:
        data = request.get_json()
        clients = data.get("clients", [])

        if not clients:
            return jsonify({"error": "No clients provided"}), 400

        results = []
        for i, client_data in enumerate(clients):
            client_data["client_id"] = client_data.get("client_id", i)
            profile = dict_to_profile(client_data)
            obs = client_to_observation(profile).reshape(1, -1)

            if _agent is not None:
                action, _ = _agent.predict(obs, deterministic=True)
                action = int(action[0])
            else:
                rate = heuristic_rate(profile)
                action = int(np.argmin(np.abs(INTEREST_RATES - rate)))

            constrained_action = _fairness_monitor.constrain_action(action, profile.demographic_group)
            rate = float(INTEREST_RATES[constrained_action])

            results.append({
                "client_id": client_data["client_id"],
                "recommended_interest_rate": round(rate, 4),
                "recommended_interest_rate_pct": round(rate * 100, 2),
                "fairness_adjusted": constrained_action != action,
            })

        return jsonify({"recommendations": results, "count": len(results)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/fairness/report", methods=["GET"])
def fairness_report():
    """Return current fairness metrics."""
    report_text = _fairness_monitor.summary_report()
    is_fair, violations = _fairness_monitor.is_fair()

    return jsonify({
        "is_fair": is_fair,
        "violations": violations,
        "group_metrics": {
            g: {
                "mean_rate": _fairness_monitor.get_group_mean_rate(g),
                "repayment_rate": _fairness_monitor.get_group_repayment_rate(g),
            }
            for g in GROUPS
        },
        "report": report_text,
    })


@app.route("/api/v1/feedback", methods=["POST"])
def record_feedback():
    """
    Record actual loan outcome to update fairness monitor.

    Body: {"client_id": 123, "group": "rural_agricultural",
           "interest_rate": 0.175, "repaid": true}
    """
    data = request.get_json()
    try:
        _fairness_monitor.record(
            group=data["group"],
            rate=float(data["interest_rate"]),
            repaid=bool(data["repaid"]),
        )
        return jsonify({"status": "recorded"})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/ppo_loan_pricing")
    parser.add_argument("--agent-type", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    load_agent(args.model, args.agent_type)
    print(f"Starting API server on port {args.port}...")
    app.run(host="0.0.0.0", port=args.port, debug=args.debug)
