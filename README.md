# Derivatives Pricing & Volatility Surface Risk Monitor 

A quantitative derivatives risk analytics engine that combines Black-Scholes option pricing with an XGBoost residual model built on a second-order Greeks Taylor expansion, improving portfolio P&L approximation, explainability, model validation, and risk monitoring.

The framework combines Black-Scholes Pricing with Higher-Order Greeks, XGBoost Residual Learning on Taylor P&L, Taylor Expansion Benchmarking, SHAP-Based Risk Attribution, Fat-Tailed Stress Scenario Simulation, Three-Layer Drift Detection (KS/PSI/Regime), 3σ Unexplained P&L Flagging, and SR 11-7-Aligned Model Documentation. 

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

*<img width="1063" height="832" alt="01_actual_vs_predicted" src="https://github.com/user-attachments/assets/1e7f736a-74c7-4bf5-876b-1348d28c0a82" />*








### Residual Distribution & Anomalies 

*<img width="1059" height="832" alt="02_residual_distribution" src="https://github.com/user-attachments/assets/b8b620f0-8f49-4bf3-b599-3d3c0ce677cc" />*


### Shap Feature Importance 

*<img width="1085" height="832" alt="03_shap_feature_importance" src="https://github.com/user-attachments/assets/eac9be2d-cfc8-4123-8303-35829139fc51" />*




### Shap Bucket Attribution


*<img width="1085" height="832" alt="04_shap_bucket_attribution" src="https://github.com/user-attachments/assets/892f0cb2-76d8-45ee-af7c-678cdcdd3ffe" />*






### Benchmark Table 

*<img width="1308" height="415" alt="05_benchmark_table" src="https://github.com/user-attachments/assets/cb09c20b-ba7b-401e-812d-2a23609c375a" />*





### Drift Report 

*<img width="611" height="346" alt="06_drift_report" src="https://github.com/user-attachments/assets/69b2223d-a14d-43f0-aac6-c2696dd7d8bc" />*




### Anomaly Timeline 

*<img width="1772" height="717" alt="07_anomaly_timeline" src="https://github.com/user-attachments/assets/42207eb5-3e85-4443-b377-e09c566e6919" />*




### SR11-7 Summary

*<img width="611" height="600" alt="08_sr117_summary" src="https://github.com/user-attachments/assets/9786b8e4-030a-4b58-8b91-6634f87cccc4" />*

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

