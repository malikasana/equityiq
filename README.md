# 📈 EquityIQ — Market Cap Intelligence with ML

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![Gradio](https://img.shields.io/badge/Gradio-Live_Demo-yellow)
![Kaggle](https://img.shields.io/badge/Kaggle-3_Notebooks-20BEFF)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> Two end-to-end ML projects. One unified app. Built on 10,765 companies across 81 countries and 30 years of financial history.

**[🚀 Live Demo](https://huggingface.co/spaces/malikasana/equityiq)** | **[📓 Project 1 Notebook](https://www.kaggle.com/code/malikasana/market-cap-analysis)** | **[📓 Project 2 Scraper](https://www.kaggle.com/code/malikasana/market-cap-forecaster-scraper)** | **[📓 Project 2 ML](https://www.kaggle.com/code/malikasana/market-cap-forecaster-ml)**

---

## 🧩 What Is This?

EquityIQ is a two-part financial ML system built from scratch — from raw data collection to live deployment:

| | Project 1 — Cap Tier Classifier | Project 2 — Growth Forecaster |
|---|---|---|
| **Question** | What size is this company? | Will it grow >20% next year? |
| **Data** | Snapshot of 10,765 companies today | 30 years of history, 500 companies |
| **ML Type** | Clustering + Classification | Regression + Classification |
| **Models** | K-Means + Random Forest | XGBoost (x2) |
| **Accuracy** | 77%, Macro F1 = 0.79 | MAPE 29.6%, 9/10 AI boom predicted |

---

## 🏗️ Project 1 — Cap Tier Classifier

### The Problem
Given a company's financial fundamentals today — can we classify it as Mega Cap, Large Cap, Mid Cap, Small Cap, or Micro Cap?

### Data
- **Source:** CompaniesMarketCap.com (April 28, 2026 snapshot)
- **Companies:** 10,765 across 81 countries
- **Files merged:** 8 CSVs (market cap, earnings, revenue, P/E ratio, operating margin, total assets, total debt, cash on hand)

### Pipeline
```
8 CSV Files
    ↓
Merge on Symbol (left join, keep all 10,765)
    ↓
Clean: fix HTML encoding, drop bad rows
    ↓
Feature Engineering: log transforms + derived ratios
    ↓
Outlier Treatment: winsorization + hard capping
    ↓
Phase 2: K-Means Clustering (k=5, unsupervised)
    ↓
Phase 3: Random Forest Classification (supervised)
    ↓
Inference: predict any company from 7 inputs
```

### Features
| Feature | Type | Why |
|---------|------|-----|
| log_earnings_ttm | Log transform | Reduces skew from 4.7 to -0.85 |
| log_revenue_ttm | Log transform | Reduces skew from 4.7 to -2.58 |
| log_total_assets | Log transform | Most correlated with market cap (0.74) |
| log_total_debt | Log transform | Risk signal |
| log_cash_on_hand | Log transform | Financial health signal |
| pe_ratio_ttm | Raw | Valuation multiple |
| operating_margin_ttm | Raw (capped) | Efficiency signal |
| debt_to_assets | Derived ratio | Leverage measure |
| cash_to_debt | Derived ratio | Safety measure |
| earnings_margin | Derived ratio | Profitability ratio |
| cluster | From Phase 2 | Archetype label |

### Clustering Results (K-Means, k=5)
Silhouette Score: **0.257**

| Cluster | Name | Size | Profile |
|---------|------|------|---------|
| 0 | Lean Profitable | 3,780 | Good margins, low debt |
| 1 | Struggling | 2,827 | Negative margins, loss-making |
| 2 | Established Giants | 3,815 | High revenue, assets, earnings |
| 3 | Speculative | 144 | PE ratio of 8,211 — hype stocks |
| 4 | Cash Hoarders | 199 | cash_to_debt = 432, near-zero debt |

### Classification Results
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Baseline (always predict most frequent) | 31% | 0.09 |
| Random Forest | 77% | 0.78 |
| Tuned Random Forest (GridSearchCV) | **77%** | **0.79** |

Per-class performance (tuned model):
| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Mega Cap | **0.93** | 0.76 | **0.84** |
| Large Cap | 0.88 | 0.80 | 0.84 |
| Micro Cap | 0.81 | 0.85 | 0.83 |
| Mid Cap | 0.73 | 0.75 | 0.74 |
| Small Cap | 0.73 | 0.72 | 0.72 |

### Feature Importance
| Rank | Feature | Importance |
|------|---------|------------|
| 1 | log_earnings_ttm | 22.25% |
| 2 | log_total_assets | 14.01% |
| 3 | log_cash_on_hand | 13.45% |
| 4 | log_revenue_ttm | 12.67% |
| 5 | pe_ratio_ttm | 11.62% |
| 11 | operating_margin_ttm | 1.36% (least useful) |

---

## 📊 Project 2 — Growth Forecaster

### The Problem
Using 30 years of historical market cap, revenue, and earnings data — can we predict next year's market cap and whether a company will grow >20%?

### Data Collection
500 companies scraped from CompaniesMarketCap.com individual pages using Python `requests` + `BeautifulSoup`. Each company page embeds historical data as a JavaScript array in the HTML — no Selenium needed.

```
500 companies x 3 metrics x ~20 years = 285,599 records
Scraping time: 62 minutes
Success rate: 99.6% (only 6 failed out of 1,500 requests)
```

### Features
| Feature | Description |
|---------|-------------|
| marketcap, revenue, earnings | Current year values |
| marketcap_yoy, revenue_yoy, earnings_yoy | Year-over-year growth % |
| marketcap_lag1/2, revenue_lag1, earnings_lag1 | Previous year values |
| year | Captures macro trends |
| country_enc | Country as encoded feature |

### Validation Strategy
```
Train: 1997-2019 (7,458 rows)
Test:  2020-2025 (2,743 rows)

Why this split?
  2020-2025 = COVID crash + AI boom
  The hardest possible test for any model
  If it works here, it works anywhere
```

### Results
| Model | Metric | Score |
|-------|--------|-------|
| XGBoost Regression | MAPE | 29.6% |
| XGBoost Classification | Accuracy | 57% (vs 50% baseline) |
| XGBoost Classification | Macro F1 | 0.55 |

### Backtest — Did We See the AI Boom Coming?
Using only 2022 data to predict which companies would grow >20% in 2023:

| Company | Predicted Probability | Actually Grew? |
|---------|----------------------|----------------|
| Coinbase | 98.2% | YES |
| Adobe | 98.1% | YES |
| MicroStrategy | 97.8% | YES |
| Lam Research | 96.9% | YES |
| AppLovin | 94.2% | YES |
| Vertiv Holdings | 93.6% | YES |
| Bloom Energy | 95.6% | NO |

**9 out of 10 correct.** The model — trained entirely on pre-2020 data — correctly identified semiconductor and AI-adjacent companies as the top growth candidates for 2023.

---

## 💡 Key Engineering Lessons

### 1. Training/Serving Skew is Real and Dangerous
K-Means needed **scaled** features. Random Forest needed **unscaled** features. Using the same pipeline for both caused every company to predict Micro Cap. The fix: scale only for K-Means cluster assignment, pass raw log-transformed features to Random Forest. Always validate your inference pipeline against known samples.

### 2. Never Generate URL Slugs from Company Names
`JPMorgan Chase -> jp-morgan-chase` (not jpmorgan-chase)
`RTX -> raytheon-technologies` (completely different name)
`Hermes -> hermes-international` (extra word added)
Solution: scrape slugs directly from the site HTML.

### 3. Log Transforms Are Non-Negotiable for Financial Data
Market cap raw skewness: **32.8 -> -0.65 after log transform**. Raw financial values completely break distance-based algorithms.

### 4. The Fundamentals vs Sentiment Gap Is a Feature
NVIDIA: model predicts Large Cap (52%) vs actual Mega Cap. The $5.2T valuation includes an AI premium no balance sheet metric can capture. When a model is "wrong" in an interesting way, that IS an insight.

---

## 🚀 Live Demo

Try both models at: **[huggingface.co/spaces/malikasana/equityiq](https://huggingface.co/spaces/malikasana/equityiq)**

**Tab 1 - Cap Tier Classifier:** Enter 7 financial metrics and get a tier prediction with confidence scores and cluster archetype.

**Tab 2 - Growth Forecaster:** Enter this year and last year financials and get a predicted market cap and probability of >20% growth.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| pandas, numpy | Data processing |
| scikit-learn | K-Means, Random Forest, GridSearchCV |
| XGBoost | Time series forecasting models |
| matplotlib, seaborn | Visualization |
| requests, BeautifulSoup | Web scraping |
| Gradio | Live demo app |
| Kaggle Notebooks | Training environment |
| HuggingFace Spaces | Model deployment |

---

## 📁 Repository Structure

```
equityiq/
|
|-- app.py
|-- requirements.txt
|-- README.md
|
|-- notebooks/
|   |-- market_cap_analysis.ipynb
|   |-- market_cap_forecaster_scraper.ipynb
|   |-- market_cap_forecaster_ml.ipynb
|
|-- models/
|   |-- Market Cap Intelligence/
|   |   |-- random_forest_model.pkl
|   |   |-- kmeans_model.pkl
|   |   |-- scaler.pkl
|   |   |-- label_encoder.pkl
|   |-- Market Cap Forecaster/
|       |-- xgb_regression.pkl
|       |-- xgb_classification.pkl
|       |-- label_encoder_country.pkl
|
|-- data/
    |-- master_dataset.csv
    |-- ml_ready.csv
```

---

## 🔗 Links

| Resource | Link |
|----------|------|
| Live Demo | [huggingface.co/spaces/malikasana/equityiq](https://huggingface.co/spaces/malikasana/equityiq) |
| Project 1 Notebook | [kaggle.com/code/malikasana/market-cap-analysis](https://www.kaggle.com/code/malikasana/market-cap-analysis) |
| Project 2 Scraper | [kaggle.com/code/malikasana/market-cap-forecaster-scraper](https://www.kaggle.com/code/malikasana/market-cap-forecaster-scraper) |
| Project 2 ML | [kaggle.com/code/malikasana/market-cap-forecaster-ml](https://www.kaggle.com/code/malikasana/market-cap-forecaster-ml) |

---

## 👤 Author

**Muhammad Ali** — Software Engineer & AI Engineer

Built as part of an AI Engineering learning journey.
Data source: [CompaniesMarketCap.com](https://companiesmarketcap.com) | April 28, 2026
