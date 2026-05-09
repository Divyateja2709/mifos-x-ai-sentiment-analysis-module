# Dynamic Loan Pricing with Reinforcement Learning
### Mifos X AI Module — DMP 2026

A Gymnasium-based RL environment that learns personalized interest rate policies for micro-loans, balancing institutional sustainability with client welfare and fairness.

---

## Project Structure

```
dynamic-loan-pricing-rl/
├── env/                    # Gymnasium environment
│   ├── loan_env.py         # Core RL environment
│   └── client_model.py     # Client behavior simulation
├── agents/                 # RL agents
│   ├── dqn_agent.py        # Deep Q-Network
│   └── ppo_agent.py        # Proximal Policy Optimization
├── data/                   # Data generation & loading
│   └── data_generator.py   # Synthetic Mifos-calibrated data
├── training/               # Training scripts
│   └── train.py            # Main training loop
├── evaluation/             # Metrics & evaluation
│   └── evaluator.py        # Performance evaluation
├── fairness/               # Fairness constraints
│   └── fairness_layer.py   # Disparate impact checks
├── api/                    # REST API (Flask)
│   └── app.py              # API endpoints
├── tests/                  # Unit tests
│   └── test_env.py
├── requirements.txt
└── main.py                 # Entry point
```

---

## Setup

```bash
pip install -r requirements.txt
python main.py --mode train --agent ppo --episodes 5000
python main.py --mode evaluate
python main.py --mode api
```

## Calibration (Historical Mifos-like Data)

The environment can optionally use **calibrated repayment dynamics** fit from a historical loan outcomes CSV.

1) Generate (or provide) a historical dataset:

```bash
python main.py --mode data
```

2) Fit repayment parameters (logistic model) and export JSON:

```bash
python -m calibration.calibrate --input data/historical_loans.csv --output calibration/repayment_params.json
```

3) Use the calibrated parameters in the environment (training/evaluation code can pass `repayment_params_path`):

```bash
python main.py --mode demo
```

## Tech Stack
- **Python 3.10+**
- **Gymnasium** — RL environment
- **Stable-Baselines3** — DQN, PPO agents
- **PyTorch** — Neural networks
- **Pandas / NumPy** — Data handling
- **Flask** — API layer
- **Matplotlib / Seaborn** — Visualizations

## Key Concepts
- **State space**: Client income, credit score, loan history, repayment rate, demographic group
- **Action space**: Discrete interest rate buckets (5% to 35%, step 2.5%)
- **Reward**: Multi-objective — profit + repayment rate − fairness penalty
- **Fairness**: Demographic parity and equalized odds constraints
