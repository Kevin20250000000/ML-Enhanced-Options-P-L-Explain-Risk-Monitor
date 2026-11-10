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


*<img width="1069" height="885" alt="01_ActualVsPredicted" src="https://github.com/user-attachments/assets/ec71f29e-767c-49a9-9564-7335d930a54b" />*

---

## Residual Distribution & Anomalies 

*<img width="1065" height="885" alt="02_ResidualDistribution" src="https://github.com/user-attachments/assets/2b490021-3d58-4279-81e6-a5df02b18032" />*

---

## GBDT Feature Importance 


*<img width="1100" height="885" alt="03_GBDT_FeatureImportance" src="https://github.com/user-attachments/assets/6a6dd1db-acdd-462f-843d-4db3a8d636a0" />*

---

## Unexplained P&L Timeline 


*<img width="2364" height="885" alt="07_UnexplainedPnL_Timeline" src="https://github.com/user-attachments/assets/0f531db7-4041-47ef-b68c-239dd66327f6" />*


---

## Mean SHAP P&L Attribution 


*<img width="1078" height="894" alt="04_SHAP_PnL_Attribution" src="https://github.com/user-attachments/assets/4a395179-b8ee-4416-8ac2-c28b23421031" />*

---

## P&L Distribution by Vol Regime 

*<img width="1078" height="895" alt="09_PnL_Distribution_VolRegime" src="https://github.com/user-attachments/assets/20101d5e-89b2-4b22-83d4-1e5001b81edc" />*

---

## Benchmark Comparison

*<img width="985" height="894" alt="06_Benchmark_Table" src="https://github.com/user-attachments/assets/3bd9e621-7f9e-4f8d-8674-2b8c04d19ce0" />*

---

## SHAP Vanna Effect vs dS x dVol 

*<img width="1020" height="895" alt="10_SHAP_Vanna_Effect" src="https://github.com/user-attachments/assets/97336da5-b3b8-414d-b9f7-0bb1b8600f6e" />*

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

