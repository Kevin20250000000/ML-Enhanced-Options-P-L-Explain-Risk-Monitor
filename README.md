# Derivatives Pricing & Volatility Surface Risk Monitor 

A quantitative derivatives risk analytics engine integrating Black-Scholes option pricing with gradient-boosted decision trees (GBDT) and Taylor residual learning to enhance portfolio P&L approximation, explainability, model validation, and risk monitoring.

The framework combines **Black-Scholes Greeks**, **GBDT-Based P&L Proxy Modeling**, **Taylor Expansion Benchmarking**, **SHAP-Based Risk Attribution**, **Stress Testing**, **Three-Layer Drift Detection (KS/PSI/Regime)**, **P&L Anomaly Detection**, and **SR 11-7-Aligned Model Documentation**. 

## Validation Dashboard 





## Project Highlights 

✔ Black-Scholes Pricing & Greeks Engine

✔ GBDT-Based P&L Proxy & Residual Learning

✔ Nonlinear P&L Approximation

✔ SHAP Explainability & Greeks-Based Risk Attribution

✔ Taylor Expansion & Tail RMSE Benchmarking

✔ Fat-Tailed Market Simulation & Stress Scenarios

✔ Unexplained P&L & Anomaly Detection

✔ Volatility Regime Analysis

✔ Three-Layer Drift Monitoring (Feature KS, Prediction PSI, Regime KS)
 
✔ Out-of-Sample Model Validation

✔ Model Risk Validation Dashboard

✔ SR 11-7-Aligned Model Documentation 

*<img width="3697" height="4424" alt="xgb_greeks_model_validation_light" src="https://github.com/user-attachments/assets/abe6d708-ec1a-40a5-8439-d0910bdd1fc8" />*

---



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


## Actual vs Predicted P&L


*<img width="1276" height="1145" alt="1_actual_vs_predicted" src="https://github.com/user-attachments/assets/cab360c4-15ce-4735-81bb-afeab242e90f" />*



---

## Residual Distribution & Anomalies 

*<img width="1272" height="1006" alt="2_residual_distribution" src="https://github.com/user-attachments/assets/92743342-4f62-4516-8b91-210de21ba6d0" />*

---

## Shap Feature Importance 


*<img width="1288" height="1145" alt="3_shap_feature_importance" src="https://github.com/user-attachments/assets/b80bdc10-07cd-44e0-9cdd-895003f744d2" />*

---

## Shap Bucket Attribution


*<img width="1302" height="1006" alt="4_shap_bucket_attribution" src="https://github.com/user-attachments/assets/0edd9963-e2f7-47f8-989c-cdc36aa0241e" />* 




---

## Benchmark Table 


*<img width="1570" height="659" alt="5_benchmark_table" src="https://github.com/user-attachments/assets/bde9d047-df31-4990-9913-0b77bb787d76" />*

---

## Drift Report 

*<img width="1012" height="785" alt="6_drift_report" src="https://github.com/user-attachments/assets/31e6c698-35b4-49a9-b3b1-2abaa1fa66a7" />* 

---

## Anomaly Timeline 

*<img width="2127" height="868" alt="7_anomaly_timeline" src="https://github.com/user-attachments/assets/fdb56e62-5f05-4fc3-b2a1-5d8fa2cfd7aa" />*

---

## SR11-7 Summary

*<img width="1012" height="924" alt="8_sr117_summary" src="https://github.com/user-attachments/assets/8f267748-f236-4ef9-a536-38fa32952f7e" />*

---

## Regime Drift Detection 

*<img width="564" height="885" alt="08_RegimeDrift_Detection" src="https://github.com/user-attachments/assets/3a84bf77-c1ef-45cc-bf59-ee00c217f279" />*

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

