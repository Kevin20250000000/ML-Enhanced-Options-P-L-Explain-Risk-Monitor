# Derivatives Pricing & Volatility Surface Risk Monitor 

A quantitative derivatives risk analytics engine integrating Black-Scholes option pricing with gradient-boosted decision trees (GBDT) and Taylor residual learning to enhance portfolio P&L approximation, explainability, model validation, and risk monitoring.

The framework combines **Black-Scholes Greeks**, **GBDT-Based P&L Proxy Modeling**, **Taylor Expansion Benchmarking**, **SHAP-Based Risk Attribution**, **Stress Testing**, **Three-Layer Drift Detection (KS/PSI/Regime)**, **P&L Anomaly Detection**, and **SR 11-7-Aligned Model Documentation**. 

## Validation Dashboard 





## Project Highlights 

✔ Black-Scholes Pricing Engine with Higher-Order Greeks (Vanna, Volga, Charm, Speed)

✔ XGBoost Residual Model on Top of a Second-Order Taylor Expansion for Nonlinear P&L Approximation

✔ Out-of-Sample Benchmarking vs. Taylor Expansion (Full Sample & Tail Scenarios)

✔ SHAP Explainability & Greeks-Based Risk-Bucket Attribution

✔ Fat-Tailed Market Simulation (Student-t) with Stress Scenarios

✔ Unexplained P&L Monitoring with 3σ Residual Flagging

✔ Three-Layer Drift Monitoring (Feature KS, Prediction PSI, Volatility-Regime KS)

✔ Model Validation Charts & SR 11-7-Aligned Documentation


---



---

## System Architecture 




```
Market Scenarios (Student-t moves + Stress Shocks)
        │
        ▼
Options Portfolio Simulation
        │
        ├─────────────────────────┐
        ▼                         ▼
Full Revaluation            Black-Scholes Greeks
(Actual P&L)                (incl. Vanna, Volga, Charm, Speed)
        │                         │
        │                         ▼
        │                 Taylor Expansion (2nd order)
        │                         │
        └────────────┬────────────┘
                     ▼
Feature Engineering
──────────────────────────────
Greeks
Market Variables
Taylor Attribution Terms
Higher-Order & Cross Terms
──────────────────────────────
                     │
                     ▼
XGBoost Residual Model
(target = Actual P&L − Taylor P&L)
                     │
                     ▼
Final Prediction = Taylor + XGBoost Correction
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
P&L Prediction             SHAP Risk-Bucket Attribution
        │
        ▼
Model Validation (Out-of-Sample)
──────────────────────────────
Benchmark vs. Taylor (Full & Tail)
Residual Analysis
3σ Unexplained P&L Flagging
──────────────────────────────
        │
        ▼
Risk Monitoring
──────────────────────────────
Feature KS Drift
Prediction PSI
Volatility-Regime KS
──────────────────────────────
        │
        ▼
Validation Charts
SR 11-7 Documentation

```

---

##  Core Components 

### Option Pricing
- Black-Scholes pricing for European calls and puts
- First-order Greeks: Delta, Vega, Theta, Rho
- Higher-order Greeks: Gamma, Vanna, Volga, Charm, Speed

### Feature Engineering
Combines Greeks exposures, market moves, Taylor attribution terms, and higher-order / cross terms (e.g. dS², dS·dVol, dS³) as model inputs.

### Machine Learning
XGBoost residual model built on top of a second-order Taylor expansion:
- Target = Actual P&L (full revaluation) − Taylor P&L
- Final prediction = Taylor P&L + XGBoost correction
- Captures nonlinear effects the Taylor expansion misses, especially in tail scenarios

### Explainable AI
SHAP (TreeExplainer) provides:
- Global feature importance
- Greeks-based risk-bucket attribution (Delta, Gamma, Vega, Vanna, Volga, Theta, Rho)

### Model Validation
Out-of-sample benchmarking against the Taylor expansion, on the full test set and on tail scenarios (top 10% Taylor error):
- R², RMSE, MAE, Maximum Error, Unexplained Ratio

### Unexplained P&L Monitoring
Residuals beyond ±3σ are flagged as gain or loss anomalies for review.

### Drift Monitoring
- Feature-level Kolmogorov-Smirnov tests
- Prediction-level Population Stability Index (PSI)
- Volatility-regime KS tests (low / mid / high vol)

### Visualization
Eight validation charts saved to `charts/`:
- Actual vs. predicted P&L
- Residual distribution with 3σ flags
- SHAP feature importance
- SHAP risk-bucket attribution
- Benchmark table (XGBoost vs. Taylor)
- Drift detection report
- Unexplained P&L timeline
- SR 11-7 risk summary

### Model Governance
SR 11-7-style documentation covering purpose, methodology, assumptions, limitations, failure modes, and governance / escalation triggers.

---

## Technologies
Python · NumPy · Pandas · SciPy · Scikit-learn · XGBoost · SHAP · Matplotlib

---



```
## Repository Structure

ml-derivatives-risk-engine/
├── ml_derivatives_engine.py
├── README.md
├── requirements.txt
└── charts/
    ├── 01_actual_vs_predicted.png
    ├── 02_residual_distribution.png
    ├── 03_shap_feature_importance.png
    ├── 04_shap_bucket_attribution.png
    ├── 05_benchmark_table.png
    ├── 06_drift_report.png
    ├── 07_anomaly_timeline.png
    └── 08_sr117_summary.png
```

---

## Screenshots


### Actual vs Predicted P&L


*<img width="1276" height="1145" alt="1_actual_vs_predicted" src="https://github.com/user-attachments/assets/cab360c4-15ce-4735-81bb-afeab242e90f" />* 






### Residual Distribution & Anomalies 

*<img width="1272" height="1006" alt="2_residual_distribution" src="https://github.com/user-attachments/assets/92743342-4f62-4516-8b91-210de21ba6d0" />*


### Shap Feature Importance 


*<img width="1288" height="1145" alt="3_shap_feature_importance" src="https://github.com/user-attachments/assets/b80bdc10-07cd-44e0-9cdd-895003f744d2" />*



### Shap Bucket Attribution


*<img width="1302" height="1006" alt="4_shap_bucket_attribution" src="https://github.com/user-attachments/assets/0edd9963-e2f7-47f8-989c-cdc36aa0241e" />* 




### Benchmark Table 


*<img width="1570" height="659" alt="5_benchmark_table" src="https://github.com/user-attachments/assets/bde9d047-df31-4990-9913-0b77bb787d76" />*



### Drift Report 

*<img width="1012" height="785" alt="6_drift_report" src="https://github.com/user-attachments/assets/31e6c698-35b4-49a9-b3b1-2abaa1fa66a7" />* 



### Anomaly Timeline 

*<img width="2127" height="868" alt="7_anomaly_timeline" src="https://github.com/user-attachments/assets/fdb56e62-5f05-4fc3-b2a1-5d8fa2cfd7aa" />*



### SR11-7 Summary

*<img width="1012" height="924" alt="8_sr117_summary" src="https://github.com/user-attachments/assets/8f267748-f236-4ef9-a536-38fa32952f7e" />*

---



---

## Applications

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

## Future Enhancements

- Heston Stochastic Volatility Integration

- Deep Learning P&L Proxy Models

- Multi-Asset Portfolio Support

- American Option Approximation

- Real-Time Risk Dashboard

- GPU-Accelerated Monte Carlo

---

