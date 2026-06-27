# Machine Learning Derivatives Risk Analytics Engine

A quantitative derivatives risk analytics platform that combines classical option pricing theory with machine learning to improve portfolio P&L approximation, explainability, model validation, and risk monitoring.

The platform integrates **Black-Scholes Greeks**, **Gradient Boosting**, **SHAP Explainability**, **Model Validation**, **Regime Drift Detection**, **Anomaly Detection**, and **SR 11-7 Model Governance** into a unified derivatives risk analytics framework.

---

# Project Highlights

✔ Black-Scholes Greeks Engine

✔ Nonlinear P&L Approximation

✔ Machine Learning Risk Model

✔ SHAP Explainable AI

✔ Greeks-Based P&L Attribution

✔ Taylor Expansion Benchmark

✔ Residual Learning

✔ Unexplained P&L Detection

✔ Volatility Regime Analysis

✔ PSI Drift Detection

✔ KS Stability Testing

✔ Model Validation Dashboard

✔ SR 11-7 Documentation

---

# System Architecture

```
Market Scenarios
        │
        ▼
Portfolio Simulation
        │
        ▼
Black-Scholes Greeks
        │
        ▼
Feature Engineering
──────────────────────────────
Greeks
Market Variables
Taylor Signals
Residual Signals
──────────────────────────────
        │
        ▼
Machine Learning Model
(HistGradientBoosting)

        │
        ├──────────────┐
        ▼              ▼
P&L Prediction     SHAP Attribution

        │
        ▼
Model Validation
──────────────────────────────
Benchmark Comparison
Residual Analysis
Anomaly Detection
──────────────────────────────

        │
        ▼
Risk Monitoring
──────────────────────────────
PSI Drift Detection
KS Stability Test
Volatility Regimes
──────────────────────────────

        │
        ▼
Validation Dashboard
SR 11-7 Documentation
```

---

# Core Components

## Option Pricing

- Black-Scholes Model
- Full Greeks Calculation
- Delta
- Gamma
- Vega
- Theta
- Rho
- Vanna
- Volga
- Charm

---

## Feature Engineering

The model combines

- Greeks Exposure
- Market Moves
- Taylor Approximation
- Cross-Greeks
- Nonlinear Interaction Features

to construct machine learning inputs for nonlinear portfolio P&L prediction.

---

## Machine Learning

Gradient Boosting model for nonlinear derivatives risk approximation.

Features include

- Higher-order Greeks Interaction
- Residual Learning
- Nonlinear Risk Approximation

---

## Explainable AI

Model explainability is provided using SHAP.

Includes

- Global Feature Importance
- Local Feature Attribution
- Risk Bucket Attribution
- Marginal Contribution Analysis

---

## Model Validation

Performance evaluation includes

- R²
- RMSE
- MAE
- Maximum Error
- Benchmark Comparison
- Tail Scenario Evaluation

Taylor Expansion serves as the benchmark model.

---

## Anomaly Detection

Residual monitoring identifies

- Gain Anomalies
- Loss Anomalies
- Unexplained P&L

using statistical threshold analysis.

---

## Drift Detection

Production-style monitoring includes

- Population Stability Index (PSI)

- Kolmogorov-Smirnov Test

- Volatility Regime Stability

---

## Visualization

Automatic validation dashboard including

- Prediction vs Actual

- SHAP Feature Importance

- Risk Attribution

- Benchmark Comparison

- Residual Distribution

- Drift Detection

- Volatility Regime Analysis

---

## Model Governance

SR 11-7 style documentation includes

- Model Purpose

- Assumptions

- Limitations

- Failure Modes

- Monitoring Controls

- Validation Summary

---

# Technologies

Python

NumPy

Pandas

SciPy

Scikit-learn

SHAP

Matplotlib

---

# Repository Structure

```
Machine-Learning-Derivatives-Risk-Analytics-Engine/

│

├── Machine Learning Derivatives Risk Analytics Engine.py

├── README.md

├── requirements.txt

├── outputs/

│      xgb_greeks_model_validation.png

│

├── reports/

│      SR11-7_Model_Documentation.pdf

│

└── screenshots/

       dashboard.png

       shap_importance.png

       benchmark.png

       drift_detection.png
```

---

# Key Capabilities

- Machine Learning P&L Approximation

- Greeks-Based Risk Attribution

- Explainable AI

- Model Validation

- Tail Risk Benchmarking

- Volatility Regime Analysis

- Statistical Drift Monitoring

- Quantitative Model Governance

---

# Screenshots

## Validation Dashboard

*(Add screenshot here)*

---

## SHAP Feature Importance

*(Add screenshot here)*

---

## P&L Attribution

*(Add screenshot here)*

---

## Benchmark Comparison

*(Add screenshot here)*

---

## Drift Detection

*(Add screenshot here)*

---

# Applications

This project demonstrates practical experience in

- Quantitative Risk Management

- Derivatives Risk Analytics

- Market Risk

- P&L Attribution

- Explainable Machine Learning

- Model Validation

- Risk Monitoring

- Model Governance

---

# Future Enhancements

- Heston Stochastic Volatility Integration

- Deep Learning P&L Proxy Models

- Multi-Asset Portfolio Support

- American Option Approximation

- Real-Time Risk Dashboard

- GPU-Accelerated Monte Carlo

---

# Author

**Kevin Kuang**

MBA (STEM)

Quantitative Risk Management

Python | Machine Learning | Derivatives | Market Risk | Model Validation