"""
Derivatives Pricing & Volatility Surface Risk Monitor
SR 11-7 Model Risk Management Documentation
============================================================
Version : 2.0  |  Date: 2026-11-09  |  Status: Validated
Owner   : Quantitative Risk Management  |  Tier-2 Model
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import ks_2samp, norm as sci_norm, t as sci_t
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor
import shap, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec

np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════
# §1  BLACK-SCHOLES GREEKS
# ═══════════════════════════════════════════════════════════════════
def bs_greeks(S, K, T, r, sigma, flag="C"):
    T = max(T, 1e-6)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    nd1, Nd1, Nd2 = sci_norm.pdf(d1), sci_norm.cdf(d1), sci_norm.cdf(d2)

    if flag == "C":
        price = S*Nd1 - K*np.exp(-r*T)*Nd2
        delta, rho_ = Nd1, K*T*np.exp(-r*T)*Nd2
    else:
        price = K*np.exp(-r*T)*sci_norm.cdf(-d2) - S*sci_norm.cdf(-d1)
        delta, rho_ = Nd1 - 1.0, -K*T*np.exp(-r*T)*sci_norm.cdf(-d2)

    gamma = nd1 / (S*sigma*np.sqrt(T))
    vega  = S*nd1*np.sqrt(T)
    theta = -(S*nd1*sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*(Nd2 if flag=="C" else sci_norm.cdf(-d2))
    vanna = -nd1*d2/sigma
    volga = vega*d1*d2/sigma
    charm = -nd1*(2*r*T - d2*sigma*np.sqrt(T)) / (2*T*sigma*np.sqrt(T))
    speed = -gamma/S * (d1/(sigma*np.sqrt(T)) + 1)  # third-order
    return dict(price=price, delta=delta, gamma=gamma, vega=vega,
                theta=theta, rho=rho_, vanna=vanna, volga=volga, charm=charm, speed=speed)


# ═══════════════════════════════════════════════════════════════════
# §2  PORTFOLIO SIMULATION  (fat-tailed moves + genuine nonlinearity)
# ═══════════════════════════════════════════════════════════════════
GREEK_KEYS = ["delta","gamma","vega","theta","rho","vanna","volga","charm","speed"]

def simulate_portfolio(n_days=12000, n_pos=30):
    rows = []
    for i in range(n_days):
        S0   = np.random.uniform(80, 120)
        vol0 = np.random.uniform(0.10, 0.60)
        r    = 0.04

        # Fat-tailed daily moves (Student-t, df=5)
        daily_vol = S0 * vol0 / np.sqrt(252)
        dS   = sci_t.rvs(df=5) * daily_vol * 0.8
        dVol = sci_t.rvs(df=6) * 0.03

        # 12% stress scenarios (amplified moves)
        if np.random.rand() < 0.12:
            dS   *= np.random.uniform(1.8, 2.5)
            dVol *= np.random.uniform(1.5, 2.5)

        dt = 1/252
        regime = 0 if vol0 < 0.20 else (1 if vol0 < 0.35 else 2)

        agg = {k: 0.0 for k in GREEK_KEYS}
        pnl_rv = 0.0

        for _ in range(n_pos):
            K   = S0 * np.random.uniform(0.75, 1.25)   # wider strikes
            T   = np.random.uniform(0.02, 1.5)
            qty = np.random.choice([-1,1]) * np.random.randint(1, 60)
            flg = np.random.choice(["C","P"])
            g0  = bs_greeks(S0, K, T, r, vol0, flg)
            g1  = bs_greeks(S0+dS, K, T-dt, r, max(vol0+dVol, 0.01), flg)
            pnl_rv += qty * (g1["price"] - g0["price"])
            for k in GREEK_KEYS:
                agg[k] += qty * g0[k]

        # Taylor expansion (2nd order — the benchmark)
        pnl_taylor = (agg["delta"]*dS + 0.5*agg["gamma"]*dS**2
                       + agg["vega"]*dVol + agg["theta"]*dt
                       + agg["vanna"]*dS*dVol + 0.5*agg["volga"]*dVol**2)

        rows.append({**agg, "dS": dS, "dVol": dVol, "dt": dt,
                     "vol0": vol0, "S0": S0, "regime": regime,
                     "pnl_rv": pnl_rv, "pnl_taylor": pnl_taylor})

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════
# §3  FEATURE ENGINEERING  (Taylor terms + residual signals + Taylor baseline)
# ═══════════════════════════════════════════════════════════════════
BASE_GREEKS = ["delta","gamma","vega","theta","rho","vanna","volga","charm","speed"]
MARKET_VARS = ["dS","dVol","dt","vol0","S0"]

def engineer_features(df):
    f = df.copy()
    # Taylor attribution terms
    f["delta_dS"]    = f["delta"]*f["dS"]
    f["gamma_dS2"]   = 0.5*f["gamma"]*f["dS"]**2
    f["vega_dVol"]   = f["vega"]*f["dVol"]
    f["theta_dt"]    = f["theta"]*f["dt"]
    f["vanna_cross"] = f["vanna"]*f["dS"]*f["dVol"]
    f["volga_dVol2"] = 0.5*f["volga"]*f["dVol"]**2
    # Higher-order & residual signals
    f["speed_dS3"]   = (1/6)*f["speed"]*f["dS"]**3         # third-order
    f["dS3"]         = f["dS"]**3
    f["dVol3"]       = f["dVol"]**3
    f["dS2"]         = f["dS"]**2
    f["dVol2"]       = f["dVol"]**2
    f["dS_x_dVol"]   = f["dS"]*f["dVol"]
    f["dS2_dVol"]    = f["dS"]**2 * f["dVol"]              # cross-gamma-vanna
    f["dS_dVol2"]    = f["dS"] * f["dVol"]**2              # cross-vanna-volga
    f["dS_norm"]     = f["dS"]/(f["vol0"]*f["S0"]/np.sqrt(252) + 1e-8)
    f["gamma_delta_r"] = f["gamma"]/(f["delta"].abs()+1e-6)
    f["vega_delta_r"]  = f["vega"]/(f["delta"].abs()+1e-6)
    # KEY: Taylor P&L as baseline feature (residual learning)
    f["taylor_pnl"]  = f["pnl_taylor"]
    return f

FEAT_COLS = (BASE_GREEKS + MARKET_VARS
             + ["delta_dS","gamma_dS2","vega_dVol","theta_dt",
                "vanna_cross","volga_dVol2","speed_dS3",
                "dS3","dVol3","dS2","dVol2","dS_x_dVol",
                "dS2_dVol","dS_dVol2","dS_norm",
                "gamma_delta_r","vega_delta_r","taylor_pnl"])

BUCKET_FEATS = {
    "Delta": {"delta","delta_dS","dS_norm"},
    "Gamma": {"gamma","gamma_dS2","dS2","gamma_delta_r","speed","speed_dS3","dS3"},
    "Vega":  {"vega","vega_dVol","vega_delta_r"},
    "Vanna": {"vanna","vanna_cross","dS_x_dVol","dS2_dVol"},
    "Volga": {"volga","volga_dVol2","dVol2","dVol3","dS_dVol2"},
    "Theta": {"theta","theta_dt","dt","charm"},
    "Rho":   {"rho"},
}


# ═══════════════════════════════════════════════════════════════════
# §4  XGBOOST P&L MODEL  (Taylor + residual learning)
# ═══════════════════════════════════════════════════════════════════
class XGBPnLModel:
    """
    Histogram GBDT for Greeks-interaction P&L approximation.
    Residual learning: trains on (pnl_rv - pnl_taylor), predicts
    correction term. Final output = Taylor + correction.
    SR 11-7 Tier-2 | Vanilla European equity options
    """
    PARAMS = dict(max_iter=1000, max_depth=6, learning_rate=0.03,
                  l2_regularization=1.5, min_samples_leaf=20, random_state=42)

    def fit(self, X_tr, y_tr, X_val, y_val, taylor_tr=None, taylor_val=None):
        self.feats_ = list(X_tr.columns)
        # Train on RESIDUAL: what Taylor misses
        self.taylor_col_ = "taylor_pnl" if "taylor_pnl" in self.feats_ else None
        resid_tr = y_tr - taylor_tr if taylor_tr is not None else y_tr
        self.model_ = HistGradientBoostingRegressor(**self.PARAMS)
        self.model_.fit(X_tr, resid_tr)
        self.explainer_ = shap.TreeExplainer(self.model_)
        return self

    def predict_residual(self, X):
        return self.model_.predict(X[self.feats_])

    def predict(self, X, taylor=None):
        """Final prediction = Taylor baseline + learned correction."""
        correction = self.predict_residual(X)
        if taylor is not None:
            return taylor + correction
        elif self.taylor_col_ and self.taylor_col_ in X.columns:
            return X[self.taylor_col_].values + correction
        return correction

    def shap_values(self, X): return self.explainer_.shap_values(X[self.feats_])

    def residuals(self, X, y, taylor=None):
        return np.asarray(y) - self.predict(X, taylor)

    @property
    def expected_value(self):
        ev = self.explainer_.expected_value
        return float(ev[0]) if hasattr(ev, "__len__") else float(ev)


# ═══════════════════════════════════════════════════════════════════
# §5  ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════
def detect_anomalies(residuals, sigma_thr=3.0):
    r = np.asarray(residuals)
    mu, sig = r.mean(), r.std()
    z = (r - mu)/(sig + 1e-10)
    direction = np.where(z > sigma_thr, "GAIN_ANOMALY",
                np.where(z < -sigma_thr, "LOSS_ANOMALY", "NORMAL"))
    return pd.DataFrame({"residual": r, "z": z,
                         "flagged": np.abs(z) > sigma_thr, "direction": direction})


# ═══════════════════════════════════════════════════════════════════
# §6  SHAP P&L ATTRIBUTION
# ═══════════════════════════════════════════════════════════════════
def pnl_attribution(model, X):
    sv   = model.shap_values(X)
    cols = model.feats_
    shdf = pd.DataFrame(sv, columns=cols, index=X.index)
    assigned, attr = set(), {}
    for bucket, feats in BUCKET_FEATS.items():
        bc = [c for c in cols if c in feats]
        attr[f"{bucket}_PnL"] = shdf[bc].sum(axis=1).values if bc else np.zeros(len(shdf))
        assigned.update(bc)
    other = [c for c in cols if c not in assigned]
    attr["Other_PnL"] = shdf[other].sum(axis=1).values if other else np.zeros(len(shdf))
    return pd.DataFrame(attr, index=X.index), shdf


# ═══════════════════════════════════════════════════════════════════
# §7  DRIFT DETECTION  (3-layer: feature KS / prediction PSI / regime KS)
# ═══════════════════════════════════════════════════════════════════
def _psi(p_ref, p_cur, n_bins=10):
    bins = np.percentile(p_ref, np.linspace(0, 100, n_bins+1))
    bins[0] -= 1e-6; bins[-1] += 1e-6
    pr = np.histogram(p_ref, bins)[0]/len(p_ref) + 1e-8
    pc = np.histogram(p_cur, bins)[0]/len(p_cur) + 1e-8
    return float(np.sum((pc - pr)*np.log(pc/pr)))

def drift_detection(model, X_ref, X_cur, reg_ref, reg_cur):
    ks_rows = []
    for feat in model.feats_:
        stat, pval = ks_2samp(X_ref[feat].dropna(), X_cur[feat].dropna())
        ks_rows.append({"feature": feat, "ks_stat": round(stat,4),
                        "p_value": round(pval,4), "drift": pval < 0.05})
    ks_df = pd.DataFrame(ks_rows).set_index("feature")

    p_ref, p_cur = model.predict(X_ref), model.predict(X_cur)
    psi_val = _psi(p_ref, p_cur)
    psi_status = "STABLE" if psi_val < 0.10 else ("MONITOR" if psi_val < 0.25 else "RECALIBRATE")

    labels = {0: "Low-Vol (<20%)", 1: "Mid-Vol (20-35%)", 2: "High-Vol (>35%)"}
    regime_rows = []
    for r in [0,1,2]:
        mr, mc = reg_ref == r, reg_cur == r
        if mr.sum() >= 10 and mc.sum() >= 10:
            s, p = ks_2samp(p_ref[mr], p_cur[mc])
            regime_rows.append({"regime": labels[r], "ks_stat": round(s,4),
                                "p_value": round(p,4), "n_ref": int(mr.sum()), "n_cur": int(mc.sum())})
    regime_df = pd.DataFrame(regime_rows).set_index("regime")
    return {"ks": ks_df, "psi": psi_val, "psi_status": psi_status, "regime_ks": regime_df}


# ═══════════════════════════════════════════════════════════════════
# §8  BENCHMARK COMPARISON
# ═══════════════════════════════════════════════════════════════════
def benchmark_compare(y_true, y_xgb, y_taylor, label="Full"):
    rows = []
    for yp, name in [(y_taylor, f"Taylor ({label})"), (y_xgb, f"XGBoost ({label})")]:
        r2   = r2_score(y_true, yp)
        rmse = np.sqrt(mean_squared_error(y_true, yp))
        mae  = np.mean(np.abs(y_true - yp))
        me   = np.max(np.abs(y_true - yp))
        rows.append({"Model": name, "R²": round(r2,6), "RMSE": round(rmse,2),
                     "MAE": round(mae,2), "MaxErr": round(me,2),
                     "UnexplRatio": round(rmse/(np.std(y_true)+1e-8), 4)})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════
# §9  DASHBOARD
# ═══════════════════════════════════════════════════════════════════
C = {"bg":"#0d1117","panel":"#161b22","border":"#30363d",
     "cyan":"#58a6ff","red":"#f85149","green":"#3fb950",
     "gold":"#e3b341","grey":"#8b949e","white":"#f0f6fc",
     "teal":"#39d353","purple":"#bc8cff"}

def _ax(ax, title=""):
    ax.set_facecolor(C["panel"])
    ax.tick_params(colors=C["grey"], labelsize=8)
    ax.xaxis.label.set_color(C["grey"]); ax.yaxis.label.set_color(C["grey"])
    for sp in ax.spines.values(): sp.set_edgecolor(C["border"])
    ax.grid(color=C["border"], linewidth=0.4, alpha=0.7)
    if title: ax.set_title(title, color=C["white"], fontsize=9, pad=6)

def plot_dashboard(raw, eng, model, X_te, y_te, taylor_te, anom_df, attr_df,
                   drift, bench_full, bench_tail):
    y_true_te = y_te.values
    y_xgb_te  = model.predict(X_te, taylor=taylor_te)
    y_tayl_te = taylor_te
    regime_te = raw.loc[y_te.index, "regime"].values

    fig = plt.figure(figsize=(26, 22), facecolor=C["bg"])
    fig.suptitle("XGBoost Greeks P&L Proxy  ·  SR 11-7 Validation Dashboard  ·  v2.0",
                 color=C["white"], fontsize=13, fontweight="bold", y=0.995)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                           left=0.06, right=0.97, top=0.975, bottom=0.04)

    # 1 — Actual vs Predicted
    ax = fig.add_subplot(gs[0,0]); _ax(ax, "Actual vs Predicted P&L")
    lim = np.quantile(np.abs(y_true_te), 0.99)*1.15
    ax.scatter(y_true_te, y_tayl_te, s=5, alpha=0.20, c=C["red"], label="Taylor")
    ax.scatter(y_true_te, y_xgb_te, s=5, alpha=0.35, c=C["cyan"], label="XGBoost")
    ax.plot([-lim,lim],[-lim,lim],"--",color=C["white"],lw=1,alpha=0.35)
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    ax.set_xlabel("Actual P&L"); ax.set_ylabel("Predicted P&L")
    ax.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])

    # 2 — Residual Distribution
    ax = fig.add_subplot(gs[0,1]); _ax(ax, "Residual Distribution & Anomalies")
    r = anom_df["residual"]
    ax.hist(r, bins=80, color=C["cyan"], alpha=0.55, density=True, label="Residuals")
    xs = np.linspace(r.min(), r.max(), 300)
    ax.plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color=C["gold"], lw=2, label="N(μ,σ)")
    anom_r = r[anom_df["flagged"]]
    ax.scatter(anom_r, np.zeros(len(anom_r))+5e-5, c=C["red"], s=28, zorder=6,
               marker="|", label=f"Anomalies ({len(anom_r)})")
    ax.set_xlabel("Residual P&L"); ax.set_ylabel("Density")
    ax.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])

    # 3 — SHAP Feature Importance
    ax = fig.add_subplot(gs[0,2]); _ax(ax, "Feature Importance (mean |SHAP|)")
    sv_imp = pd.DataFrame(model.shap_values(X_te), columns=model.feats_)
    fi = sv_imp.abs().mean().sort_values().tail(14)
    ax.barh(fi.index, fi.values, color=C["teal"], alpha=0.85, height=0.7)
    ax.set_xlabel("Mean |SHAP|")

    # 4 — SHAP Bucket Attribution
    ax = fig.add_subplot(gs[1,0]); _ax(ax, "Mean SHAP P&L Attribution (Risk Buckets)")
    mu = attr_df.mean().sort_values()
    bar_c = [C["green"] if v >= 0 else C["red"] for v in mu]
    ax.barh(mu.index, mu.values, color=bar_c, alpha=0.85)
    ax.axvline(0, color=C["white"], lw=0.8, alpha=0.45)
    ax.set_xlabel("Mean SHAP (P&L units)")

    # 5 — Benchmark Table
    ax = fig.add_subplot(gs[1,1]); ax.axis("off")
    tbl = pd.concat([bench_full, bench_tail], ignore_index=True)
    t = ax.table(cellText=tbl.values, colLabels=tbl.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 2.0)
    for (row,col), cell in t.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1f3a5f"); cell.set_text_props(color="white", weight="bold")
        elif row > 0 and "XGBoost" in str(tbl.iloc[row-1, 0]):
            cell.set_facecolor("#1a3a2a"); cell.set_text_props(color=C["green"])
        else:
            cell.set_facecolor(C["panel"]); cell.set_text_props(color=C["white"])
        cell.set_edgecolor(C["border"])
    ax.set_title("Benchmark: XGBoost vs Taylor", color=C["white"], fontsize=9, pad=10)

    # 6 — Drift Report
    ax = fig.add_subplot(gs[1,2]); ax.axis("off")
    fc = {"STABLE":C["green"],"MONITOR":C["gold"],"RECALIBRATE":C["red"]}[drift["psi_status"]]
    n_dr, n_tot = int(drift["ks"]["drift"].sum()), len(drift["ks"])
    lines = ["  DRIFT DETECTION REPORT", f"  {'─'*30}", "",
             f"  PSI = {drift['psi']:.4f}  →  {drift['psi_status']}", "",
             f"  Feature KS: {n_dr}/{n_tot} drifted", "",
             "  Regime KS (ref vs current)"]
    for rname, row in drift["regime_ks"].iterrows():
        lines.append(f"   {rname}: ks={row['ks_stat']:.3f}")
    ax.text(0.05, 0.97, "\n".join(lines), transform=ax.transAxes, va="top",
            fontsize=9, fontfamily="monospace", color=fc,
            bbox=dict(boxstyle="round", fc=C["panel"], ec=fc, alpha=0.92))

    # 7 — Anomaly Timeline
    ax = fig.add_subplot(gs[2,:2]); _ax(ax, "Unexplained P&L Timeline  ·  3σ Anomaly Flags")
    idx = np.arange(len(anom_df))
    nm = ~anom_df["flagged"]
    ax.scatter(idx[nm], anom_df["residual"][nm], s=3, alpha=0.30, c=C["grey"], label="Normal")
    gm = anom_df["direction"]=="GAIN_ANOMALY"; lm = anom_df["direction"]=="LOSS_ANOMALY"
    ax.scatter(idx[gm], anom_df["residual"][gm], s=38, c=C["green"], marker="^", zorder=6,
               label=f"Gain ({gm.sum()})")
    ax.scatter(idx[lm], anom_df["residual"][lm], s=38, c=C["red"], marker="v", zorder=6,
               label=f"Loss ({lm.sum()})")
    s3 = anom_df["residual"].std()*3
    ax.axhline(s3, color=C["green"], lw=1, ls="--", alpha=0.65)
    ax.axhline(-s3, color=C["red"], lw=1, ls="--", alpha=0.65)
    ax.set_xlabel("Observation"); ax.set_ylabel("Residual P&L")
    ax.legend(fontsize=8, facecolor=C["panel"], labelcolor=C["white"])

    # 8 — SR 11-7 Summary
    ax = fig.add_subplot(gs[2,2]); ax.axis("off")
    sr = ["  SR 11-7 RISK SUMMARY", "  ══════════════════════", "",
          "  ASSUMPTIONS", "  A1  Greeks stable ≤ 1 trading day",
          "  A2  dS, dVol, dt fully capture P&L", "  A3  IV surface liquid",
          "  A4  Training set representative", "",
          "  LIMITATIONS", "  L1  Put-Call parity NOT enforced",
          "  L2  Non-neg value not guaranteed", "  L3  Gamma sign unconstrained", "",
          "  CONTROLS", "  Recalibrate: monthly mandatory",
          "  Escalate: PSI>0.25 | >5 flags/day"]
    ax.text(0.04, 0.98, "\n".join(sr), transform=ax.transAxes, va="top",
            fontsize=8, fontfamily="monospace", color=C["white"],
            bbox=dict(boxstyle="round", fc=C["panel"], ec=C["cyan"], alpha=0.93))

    out = "xgb_greeks_model_validation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=C["bg"])
    print(f"\n  [✓] Dashboard → {out}"); plt.close()


# ═══════════════════════════════════════════════════════════════════
# §10  SR 11-7 DOCUMENTATION
# ═══════════════════════════════════════════════════════════════════
SR117_DOC = """
╔══════════════════════════════════════════════════════════════════╗
║  SR 11-7 MODEL DOCUMENTATION  ·  XGBoost Greeks P&L Proxy      ║
║  Version 2.0  ·  Tier-2  ·  Market Risk (Equity Options)       ║
╚══════════════════════════════════════════════════════════════════╝

1. PURPOSE: Intraday P&L attribution & anomaly detection for vanilla
   equity options. Captures higher-order Greeks interactions (Vanna,
   Volga, Speed) that Taylor expansion systematically misses.

2. METHODOLOGY
   A. GBDT regressor on Greeks + market moves + Taylor attribution
      terms + Taylor P&L baseline (residual learning architecture).
   B. Anomaly detection: |z_residual| > 3σ → escalation.
   C. SHAP attribution into risk buckets (Delta/Gamma/Vega/Vanna/
      Volga/Theta/Rho).
   D. Three-layer drift: feature KS / prediction PSI / regime KS.

3. ASSUMPTIONS
   [A1] Greeks stable ≤ 1 trading day
   [A2] P&L fully explained by dS, dVol, dt
   [A3] IV surface liquid & observable
   [A4] Training data representative of future regimes

4. LIMITATIONS
   [L1] Put-Call parity not enforced
   [L2] Non-negative option value not guaranteed in extrapolation
   [L3] Gamma sign constraint not enforced outside training support

5. FAILURE MODES
   [F1] Vol spike >3× → PSI drift, Vega underestimation
   [F2] Spot-vol correlation flip → Vanna misattribution
   [F3] Overnight gap → Gamma spike outside training distribution

6. GOVERNANCE
   Recalibration: Monthly | Ad-hoc if PSI>0.25 or |dS/S|>5%
   Independent review: Model Validation Group (quarterly)
   Escalation: PSI>0.25 | anomaly rate>2%/day | R²<0.90
"""


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def main():
    SEP = "═"*66
    print(SEP)
    print("  XGBoost Greeks P&L Proxy  ·  SR 11-7 Validation  ·  v2.0")
    print(SEP)

    # 1 — Simulate
    print("\n[1/7] Simulating options portfolio (fat-tailed moves) …")
    raw = simulate_portfolio(n_days=12000, n_pos=30)
    eng = engineer_features(raw)
    print(f"      {len(eng):,} scenarios  |  P&L range [{eng.pnl_rv.min():.1f}, {eng.pnl_rv.max():.1f}]")

    # 2 — Split
    X, y = eng[FEAT_COLS], eng["pnl_rv"]
    taylor_all = eng["pnl_taylor"].values
    idx_tv, idx_te = train_test_split(np.arange(len(X)), test_size=0.20, random_state=42)
    idx_tr, idx_vl = train_test_split(idx_tv, test_size=0.15, random_state=42)
    X_tr, X_vl, X_te = X.iloc[idx_tr], X.iloc[idx_vl], X.iloc[idx_te]
    y_tr, y_vl, y_te = y.iloc[idx_tr], y.iloc[idx_vl], y.iloc[idx_te]
    t_tr, t_vl, t_te = taylor_all[idx_tr], taylor_all[idx_vl], taylor_all[idx_te]

    # 3 — Train (residual learning: target = pnl_rv - pnl_taylor)
    print("[2/7] Training XGBoost P&L proxy (residual learning) …")
    mdl = XGBPnLModel().fit(X_tr, y_tr, X_vl, y_vl, taylor_tr=t_tr, taylor_val=t_vl)
    r2_tr = r2_score(y_tr, mdl.predict(X_tr, taylor=t_tr))
    r2_te = r2_score(y_te, mdl.predict(X_te, taylor=t_te))
    print(f"      Train R²: {r2_tr:.4f}  |  Test R²: {r2_te:.4f}")

    # 4 — Anomalies
    print("[3/7] Anomaly detection …")
    resid_te = mdl.residuals(X_te, y_te, taylor=t_te)
    anom_df  = detect_anomalies(resid_te)
    n_flag   = anom_df["flagged"].sum()
    print(f"      Flagged: {n_flag} ({n_flag/len(anom_df):.2%})")

    # 5 — SHAP
    print("[4/7] SHAP attribution …")
    attr_df, _ = pnl_attribution(mdl, X_te)
    print(f"      Top bucket: {attr_df.abs().mean().idxmax()}")

    # 6 — Drift
    print("[5/7] Drift detection …")
    split = int(0.6*len(eng))
    drift = drift_detection(mdl,
        eng[FEAT_COLS].iloc[:split], eng[FEAT_COLS].iloc[split:],
        raw["regime"].iloc[:split].values, raw["regime"].iloc[split:].values)
    print(f"      PSI = {drift['psi']:.4f} → {drift['psi_status']}")

    # 7 — Benchmark (test set only — out-of-sample)
    print("[6/7] Benchmark comparison (out-of-sample) …")
    y_xgb_te  = mdl.predict(X_te, taylor=t_te)
    y_true_te = y_te.values
    y_tayl_te = t_te

    # Tail = scenarios where Taylor error is worst (top 10%) — where ML matters most
    taylor_err = np.abs(y_true_te - y_tayl_te)
    tail_mask  = taylor_err > np.quantile(taylor_err, 0.90)

    bench_full = benchmark_compare(y_true_te, y_xgb_te, y_tayl_te, "Test")
    bench_tail = benchmark_compare(y_true_te[tail_mask], y_xgb_te[tail_mask],
                                   y_tayl_te[tail_mask], "Tail-Err P90+")
    print(bench_full.to_string(index=False))
    print("\n  Tail (Taylor worst-error P90+):")
    print(bench_tail.to_string(index=False))

    # Tail RMSE improvement
    rmse_taylor_tail = bench_tail[bench_tail["Model"].str.contains("Taylor")]["RMSE"].values[0]
    rmse_xgb_tail    = bench_tail[bench_tail["Model"].str.contains("XGBoost")]["RMSE"].values[0]
    improvement = (rmse_taylor_tail - rmse_xgb_tail) / rmse_taylor_tail * 100
    print(f"\n  ► Tail RMSE improvement: {improvement:.1f}%")
    print(f"  ► Out-of-sample R²: {r2_te:.4f}")

    # 8 — Dashboard
    print("\n[7/7] Dashboard …")
    plot_dashboard(raw, eng, mdl, X_te, y_te, t_te, anom_df, attr_df,
                   drift, bench_full, bench_tail)

    print(SR117_DOC)
    print(SEP)
    print("  Validation complete.  Output: xgb_greeks_model_validation.png")
    print(SEP)


if __name__ == "__main__":
    main()
