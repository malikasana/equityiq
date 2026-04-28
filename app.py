# ============================================================
# app.py - Market Cap Intelligence
# Unified Gradio App for Project 1 + Project 2
# ============================================================

import gradio as gr
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ── LOAD MODELS ──────────────────────────────────────────────

P1 = "models/Market Cap Intelligence"
P2 = "models/Market Cap Forecaster"

with open(f"{P1}/random_forest_model.pkl", "rb") as f:
    rf_model = pickle.load(f)
with open(f"{P1}/kmeans_model.pkl", "rb") as f:
    km_model = pickle.load(f)
with open(f"{P1}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open(f"{P1}/label_encoder.pkl", "rb") as f:
    le_tier = pickle.load(f)
with open(f"{P2}/xgb_regression.pkl", "rb") as f:
    xgb_reg = pickle.load(f)
with open(f"{P2}/xgb_classification.pkl", "rb") as f:
    xgb_clf = pickle.load(f)
with open(f"{P2}/label_encoder_country.pkl", "rb") as f:
    le_country = pickle.load(f)

# ── CONSTANTS ────────────────────────────────────────────────

CLUSTER_NAMES = {
    0: "Lean Profitable",
    1: "Struggling",
    2: "Established Giants",
    3: "Speculative",
    4: "Cash Hoarders"
}

TIER_COLORS = {
    "Mega Cap":  "#FFD700",
    "Large Cap": "#C0C0C0",
    "Mid Cap":   "#CD7F32",
    "Small Cap": "#4CAF50",
    "Micro Cap": "#2196F3"
}

TIER_DEFINITIONS = {
    "Mega Cap":  "$200B+",
    "Large Cap": "$10B - $200B",
    "Mid Cap":   "$2B - $10B",
    "Small Cap": "$300M - $2B",
    "Micro Cap": "Under $300M"
}

# ── PROJECT 1: CAP TIER PREDICTOR ────────────────────────────

def predict_tier(earnings, revenue, pe_ratio, operating_margin,
                 total_assets, total_debt, cash_on_hand):

    log_earn   = np.log1p(max(earnings * 1e9, 0))
    log_rev    = np.log1p(max(revenue * 1e9, 0))
    log_assets = np.log1p(max(total_assets * 1e9, 0))
    log_debt   = np.log1p(max(total_debt * 1e9, 0))
    log_cash   = np.log1p(max(cash_on_hand * 1e9, 0))

    debt_to_assets  = (total_debt / total_assets
                       if total_assets > 0 else 0)
    cash_to_debt    = min(cash_on_hand / total_debt
                          if total_debt > 0 else 0, 513.01)
    earnings_margin = np.clip(earnings / revenue
                              if revenue > 0 else 0, -63.38, 1.27)
    op_margin       = np.clip(operating_margin, -100, 100)

    feature_vector = np.array([[
        log_earn, log_rev, pe_ratio, op_margin,
        log_assets, log_debt, log_cash,
        debt_to_assets, cash_to_debt, earnings_margin
    ]])

    scaled          = scaler.transform(feature_vector)
    cluster         = int(km_model.predict(scaled)[0])
    final_vector    = np.append(scaled[0], cluster).reshape(1, -1)

    pred_encoded    = rf_model.predict(final_vector)[0]
    pred_proba      = rf_model.predict_proba(final_vector)[0]
    pred_tier       = le_tier.inverse_transform([pred_encoded])[0]
    confidence      = pred_proba.max() * 100

    # Build probability bar chart
    fig, ax = plt.subplots(figsize=(7, 3))
    classes = le_tier.classes_
    probs   = pred_proba * 100
    colors  = [TIER_COLORS.get(c, "#888") for c in classes]
    bars    = ax.barh(classes, probs, color=colors)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Prediction Confidence by Tier")
    ax.set_xlim(0, 100)
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{prob:.1f}%", va='center', fontsize=9)
    plt.tight_layout()

    result = f"""
## Predicted Tier: {pred_tier}
**Confidence:** {confidence:.1f}%
**Definition:** {TIER_DEFINITIONS.get(pred_tier, '')}

**Financial Cluster:** {cluster} — {CLUSTER_NAMES.get(cluster, '')}

### Probability Breakdown
"""
    for cls, prob in sorted(zip(classes, proba_pct := pred_proba * 100),
                            key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob / 5)
        result += f"- **{cls}**: {bar} {prob:.1f}%\n"

    return result, fig


# ── PROJECT 2: GROWTH FORECASTER ─────────────────────────────

COUNTRIES = sorted(le_country.classes_.tolist())

def predict_growth(marketcap, revenue, earnings,
                   marketcap_last_year, revenue_last_year,
                   earnings_last_year, country, year):

    mc  = marketcap * 1e9
    rev = revenue * 1e9
    ear = earnings * 1e9
    mc1 = marketcap_last_year * 1e9
    rv1 = revenue_last_year * 1e9
    ea1 = earnings_last_year * 1e9

    def safe_yoy(curr, prev):
        if prev == 0:
            return 0
        val = (curr - prev) / abs(prev) * 100
        return np.clip(val, -500, 500)

    mc_yoy  = safe_yoy(mc, mc1)
    rev_yoy = safe_yoy(rev, rv1)
    ear_yoy = safe_yoy(ear, ea1)

    try:
        country_enc = le_country.transform([country])[0]
    except:
        country_enc = 0

    features = np.array([[
        mc, rev, ear,
        mc_yoy, rev_yoy, ear_yoy,
        mc1, mc1,        # lag1, lag2 (use same for simplicity)
        rv1, ea1,
        int(year),
        country_enc
    ]], dtype=float)

    features = np.nan_to_num(features, nan=0, posinf=0, neginf=0)

    pred_log    = xgb_reg.predict(features)[0]
    pred_mc     = np.expm1(pred_log) / 1e9
    pred_grew   = int(xgb_clf.predict(features)[0])
    pred_proba  = float(xgb_clf.predict_proba(features)[0][1]) * 100

    # Growth gauge chart
    fig, ax = plt.subplots(figsize=(6, 3))
    colors  = ['#E74C3C', '#F39C12', '#2ECC71']
    ranges  = [33, 33, 34]
    ax.barh([0], [33], color='#E74C3C', height=0.3)
    ax.barh([0], [33], left=33, color='#F39C12', height=0.3)
    ax.barh([0], [34], left=66, color='#2ECC71', height=0.3)
    ax.barh([0], [pred_proba], color='navy',
            height=0.15, alpha=0.8)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("Growth Probability (%)")
    ax.set_title(f"Growth >20% Probability: {pred_proba:.1f}%")
    ax.axvline(x=pred_proba, color='navy',
               linestyle='--', linewidth=2)
    plt.tight_layout()

    signal = "🟢 BUY SIGNAL" if pred_proba > 60 else \
             "🟡 NEUTRAL"   if pred_proba > 40 else \
             "🔴 CAUTION"

    result = f"""
## Forecast Results

**Predicted Market Cap (Next Year):** ${pred_mc:,.1f}B
**Current Market Cap:** ${marketcap:,.1f}B
**Implied Change:** {((pred_mc - marketcap) / marketcap * 100):+.1f}%

---

**Growth >20% Probability:** {pred_proba:.1f}%
**Signal:** {signal}

**Based on:**
- YoY Revenue Growth: {rev_yoy:+.1f}%
- YoY Earnings Growth: {ear_yoy:+.1f}%
- YoY Market Cap Change: {mc_yoy:+.1f}%
"""
    return result, fig


# ── GRADIO UI ────────────────────────────────────────────────

with gr.Blocks(title="Market Cap Intelligence",
               theme=gr.themes.Soft()) as app:

    gr.Markdown("""
# 📈 Market Cap Intelligence
**Two ML models. One app. Built on 10,765 companies across 81 countries.**

| Project | Model | Data |
|---------|-------|------|
| Cap Tier Classifier | Random Forest + K-Means | Snapshot of 10,765 companies |
| Growth Forecaster | XGBoost | 30 years historical data, 500 companies |
    """)

    with gr.Tabs():

        # ── TAB 1: CAP TIER PREDICTOR ────────────────────────
        with gr.Tab("🏷️ Cap Tier Classifier"):
            gr.Markdown("""
### Predict Market Cap Tier
Enter a company's financial metrics to classify it as
Mega Cap, Large Cap, Mid Cap, Small Cap, or Micro Cap.
*All values in USD Billions*
            """)

            with gr.Row():
                with gr.Column():
                    t1_earnings  = gr.Number(label="Earnings (TTM, $B)",
                                             value=5.0)
                    t1_revenue   = gr.Number(label="Revenue (TTM, $B)",
                                             value=20.0)
                    t1_pe        = gr.Number(label="P/E Ratio",
                                             value=25.0)
                    t1_op_margin = gr.Number(label="Operating Margin (%)",
                                             value=20.0)
                    t1_assets    = gr.Number(label="Total Assets ($B)",
                                             value=50.0)
                    t1_debt      = gr.Number(label="Total Debt ($B)",
                                             value=10.0)
                    t1_cash      = gr.Number(label="Cash on Hand ($B)",
                                             value=8.0)
                    t1_btn       = gr.Button("Predict Tier",
                                             variant="primary")

                with gr.Column():
                    t1_output = gr.Markdown()
                    t1_plot   = gr.Plot()

            gr.Examples(
                examples=[
                    [72.9, 130.5, 37.2, 62.1, 111.6, 8.5,  34.8],
                    [1.8,  15.7,  56.0, 11.2, 13.2,  1.8,  5.9],
                    [0.05, 0.38,  18.0, 12.0, 0.52,  0.18, 0.06],
                ],
                inputs=[t1_earnings, t1_revenue, t1_pe,
                        t1_op_margin, t1_assets, t1_debt, t1_cash],
                label="Example Companies (NVIDIA, Spotify, Small Cap)"
            )

            t1_btn.click(
                fn=predict_tier,
                inputs=[t1_earnings, t1_revenue, t1_pe,
                        t1_op_margin, t1_assets, t1_debt, t1_cash],
                outputs=[t1_output, t1_plot]
            )

        # ── TAB 2: GROWTH FORECASTER ─────────────────────────
        with gr.Tab("📊 Growth Forecaster"):
            gr.Markdown("""
### Predict Next Year Growth
Enter this year AND last year's financials to forecast
next year's market cap and probability of >20% growth.
*All values in USD Billions*
            """)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**This Year**")
                    t2_mc      = gr.Number(label="Market Cap ($B)",
                                           value=100.0)
                    t2_rev     = gr.Number(label="Revenue ($B)",
                                           value=20.0)
                    t2_ear     = gr.Number(label="Earnings ($B)",
                                           value=5.0)
                    gr.Markdown("**Last Year**")
                    t2_mc1     = gr.Number(label="Market Cap last year ($B)",
                                           value=80.0)
                    t2_rev1    = gr.Number(label="Revenue last year ($B)",
                                           value=16.0)
                    t2_ear1    = gr.Number(label="Earnings last year ($B)",
                                           value=4.0)
                    t2_country = gr.Dropdown(label="Country",
                                             choices=COUNTRIES,
                                             value="USA")
                    t2_year    = gr.Slider(label="Current Year",
                                           minimum=2000,
                                           maximum=2026,
                                           value=2024, step=1)
                    t2_btn     = gr.Button("Forecast Growth",
                                           variant="primary")

                with gr.Column():
                    t2_output = gr.Markdown()
                    t2_plot   = gr.Plot()

            gr.Examples(
                examples=[
                    [364.18, 26.97, 4.44, 735.27, 26.91,
                     10.17, "USA", 2022],
                    [1200.0, 134.24, 49.85, 780.36,
                     118.45, 39.92, "USA", 2019],
                ],
                inputs=[t2_mc, t2_rev, t2_ear, t2_mc1,
                        t2_rev1, t2_ear1, t2_country, t2_year],
                label="Examples (NVIDIA 2022, Microsoft 2019)"
            )

            t2_btn.click(
                fn=predict_growth,
                inputs=[t2_mc, t2_rev, t2_ear, t2_mc1,
                        t2_rev1, t2_ear1, t2_country, t2_year],
                outputs=[t2_output, t2_plot]
            )

        # ── TAB 3: ABOUT ─────────────────────────────────────
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
## About This App

### Project 1 — Cap Tier Classifier
- **Data:** 10,765 public companies across 81 countries
- **Features:** 11 engineered financial features
- **Models:** K-Means clustering (k=5) + Random Forest (200 trees)
- **Accuracy:** 77% | Macro F1: 0.79
- **Mega Cap Precision:** 0.93

### Project 2 — Growth Forecaster
- **Data:** 30 years historical data, 500 companies (1996-2026)
- **Features:** YoY growth rates, lag features, country encoding
- **Models:** XGBoost Regression + XGBoost Classification
- **Regression MAPE:** 29.6%
- **Classification Accuracy:** 57% (vs 50% random baseline)
- **Backtest:** 9/10 top AI boom companies correctly identified

### Data Source
[CompaniesMarketCap.com](https://companiesmarketcap.com)

### Built By
Muhammad Ali — Software Engineer & AI Engineer in Training
[GitHub](https://github.com/malikasana)
            """)

app.launch()