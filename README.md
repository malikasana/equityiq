# 📈 Market Cap Intelligence — Company Financial Profiling with ML

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A full end-to-end machine learning pipeline that analyzes **10,765 public companies** across **81 countries**, discovers hidden financial archetypes through unsupervised clustering, and predicts market cap tier from fundamental financial metrics with **77% accuracy**.

---

## 🧩 The Problem

Given a company's financial fundamentals — earnings, revenue, assets, debt, cash — can we:
1. **Predict** how large it is by market capitalization?
2. **Discover** natural groupings of companies based on their financial DNA — without any labels?

---

## 📦 Dataset

- **Source:** [CompaniesMarketCap.com](https://companiesmarketcap.com) (April 28, 2026 snapshot)
- **Companies:** 10,765 public companies
- **Countries:** 81
- **Files merged:** 8 separate CSVs

| File | Metric |
|------|--------|
| Market Cap | Target variable |
| Earnings TTM | Core profitability |
| Revenue TTM | Business size |
| P/E Ratio | Market valuation |
| Operating Margin | Operational efficiency |
| Total Assets | Balance sheet size |
| Total Debt | Leverage and risk |
| Cash on Hand | Financial health |

---

## 🏗️ Pipeline Overview

```
8 CSV Files
     |
     v
Data Merging (Symbol as key)
     |
     v
Cleaning + Imputation
(median per country for missing values)
     |
     v
Feature Engineering
(log transforms + derived ratios)
     |
     v
Outlier Treatment
(winsorization + hard capping)
     |
     v
Phase 2: K-Means Clustering (k=5)
(unsupervised -- no labels used)
     |
     v
Phase 3: Random Forest Classification
(supervised -- predicts cap tier)
     |
     v
Inference Function
(predict any company from its financials)
```

---

## ⚙️ Features Engineered

| Feature | Description | Type |
|---------|-------------|------|
| log_earnings_ttm | Log of trailing 12m earnings | Log transform |
| log_revenue_ttm | Log of trailing 12m revenue | Log transform |
| log_total_assets | Log of total assets | Log transform |
| log_total_debt | Log of total debt | Log transform |
| log_cash_on_hand | Log of cash position | Log transform |
| pe_ratio_ttm | Price to earnings ratio | Raw |
| operating_margin_ttm | Operating margin % | Raw (capped) |
| debt_to_assets | Debt / Assets | Derived ratio |
| cash_to_debt | Cash / Debt | Derived ratio |
| earnings_margin | Earnings / Revenue | Derived ratio |
| cluster | K-Means cluster label | From Phase 2 |

> **Why log transforms?** Financial data spans trillions to thousands. Raw values completely break distance-based ML algorithms. Log transforms reduced market cap skewness from **32.8 → -0.65**.

---

## 🔵 Phase 2 — Unsupervised Clustering

- **Algorithm:** K-Means (k=5)
- **Silhouette Score:** 0.257

5 financial archetypes discovered **WITHOUT using any labels**:

| Cluster | Name | Size | Key Profile |
|---------|------|------|-------------|
| 0 | Lean Profitable | 3,780 | Good margins, low debt, smaller size |
| 1 | Struggling | 2,827 | Negative margins, loss-making |
| 2 | Established Giants | 3,815 | High revenue, assets, earnings |
| 3 | Speculative | 144 | PE ratio of 8,211 — hype stocks |
| 4 | Cash Hoarders | 199 | cash_to_debt = 432, near zero debt |

---

## 🌲 Phase 3 — Classification Results

- **Algorithm:** Random Forest (200 trees, `class_weight='balanced'`)
- **Tuning:** GridSearchCV (72 fits, 3-fold cross validation)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Baseline (Dummy Classifier) | 31% | 0.09 |
| Random Forest | 77% | 0.78 |
| Tuned Random Forest | 77% | **0.79** |

**Per-class performance (tuned model):**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Large Cap | 0.88 | 0.80 | 0.84 | 387 |
| Mega Cap | 0.93 | 0.76 | **0.84** | 17 |
| Micro Cap | 0.81 | 0.85 | 0.83 | 533 |
| Mid Cap | 0.73 | 0.75 | 0.74 | 559 |
| Small Cap | 0.73 | 0.72 | 0.72 | 657 |

> **Notable:** Mega Cap precision = **0.93** despite only 85 total samples (0.8% of dataset). The financial fingerprint of giants like NVIDIA and Apple is almost unmistakable.

---

## 📊 Feature Importance

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | log_earnings_ttm | 22.25% |
| 2 | log_total_assets | 14.01% |
| 3 | log_cash_on_hand | 13.45% |
| 4 | log_revenue_ttm | 12.67% |
| 5 | pe_ratio_ttm | 11.62% |
| 6 | log_total_debt | 6.89% |
| 7 | earnings_margin | 6.39% |
| 8 | debt_to_assets | 4.34% |
| 9 | cash_to_debt | 4.26% |
| 10 | cluster | 2.74% |
| 11 | operating_margin_ttm | 1.36% |

> **Key insight:** Earnings is the single strongest predictor (22.25%). What a company **owns** (assets, cash) matters more than how **efficiently** it operates (operating margin = only 1.36%).

---

## 🚀 Inference Demo

```python
from predict import predict_cap_tier

predict_cap_tier(
    earnings         = 72.9e9,    # $72.9B
    revenue          = 130.5e9,   # $130.5B
    pe_ratio         = 37.2,
    operating_margin = 62.1,      # 62.1%
    total_assets     = 111.6e9,   # $111.6B
    total_debt       = 8.5e9,     # $8.5B
    cash_on_hand     = 34.8e9     # $34.8B
)

# Output:
# PREDICTED TIER : Large Cap
# CONFIDENCE     : 52.2%
# Mega Cap       : 46.8%
# Cluster        : 2 -- Established Giants
```

> **Note on NVIDIA:** Model predicts Large Cap (52%) vs Mega Cap (47%) — almost a coin flip. This is intentional. The model reads **fundamentals**, not market sentiment. NVIDIA's $5.2T valuation includes a massive AI premium that no balance sheet metric can capture. When a model is "wrong" in an interesting way, **that IS an insight**.

---

## 💡 Key Lessons Learned

### 1. Training/Serving Skew is Real
K-Means needed **scaled** features. Random Forest needed **unscaled** features.
Using the same scaling for both broke inference completely — everything predicted Micro Cap.
Fix: scale for K-Means cluster assignment only, pass raw log-transformed features to Random Forest.
Always verify your prediction pipeline against known samples before declaring it done.

### 2. Class Imbalance Requires Explicit Handling
Mega Cap = 0.8% of data. Without `class_weight='balanced'`, the model ignores it entirely.
With it, Mega Cap F1 = **0.84**.

### 3. Log Transforms Are Non-Negotiable for Financial Data
Market cap skewness: **32.8 raw → -0.65 after log transform**.
Raw financial values completely break ML algorithms.

### 4. Fundamentals vs Sentiment Gap is a Feature, Not a Bug
Our model sees balance sheets. The market sees the future.
The gap between them = the story of modern AI valuations.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| pandas, numpy | Data processing |
| scikit-learn | ML (KMeans, RandomForest, GridSearchCV) |
| matplotlib, seaborn | Visualization |
| pickle | Model serialization |

---

## 📁 Project Structure

```
market-cap-intelligence/
│
├── README.md
│
├── notebooks/
│   └── market_cap_analysis.ipynb
│
├── models/
│   ├── random_forest_model.pkl
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── data/
│   └── master_dataset.csv
│
└── plots/
    ├── eda_overview.png
    ├── elbow_silhouette.png
    ├── pca_clusters.png
    ├── cluster_profiles.png
    ├── confusion_matrices.png
    └── feature_importance.png
```

---

## 👤 Author

Built as part of an AI Engineering learning journey.

- **Dataset:** [CompaniesMarketCap.com](https://companiesmarketcap.com)
- **Date:** April 28, 2026
- **Platform:** Kaggle Notebooks
