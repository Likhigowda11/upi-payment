# 💳 UPI Payments Intelligence Platform

A beginner-friendly, end-to-end **FinTech analytics dashboard** inspired by PhonePe's internal analytics capabilities. Built with Python, Streamlit, and scikit-learn.

---

## 📁 Project Structure

```
upi_platform/
├── generate_data.py      # Synthetic dataset generator (~50K transactions)
├── preprocess.py         # Data cleaning & feature engineering
├── fraud_detection.py    # Rule-based + Isolation Forest fraud detection
├── analytics.py          # All analytics computations (growth, merchants, etc.)
├── app.py                # Streamlit dashboard (main entry point)
├── requirements.txt      # Python dependencies
└── data/
    └── transactions.csv  # Auto-generated on first run
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the dashboard
```bash
streamlit run app.py
```

The app will:
1. Auto-generate `data/transactions.csv` (50,000 synthetic UPI transactions)
2. Clean & preprocess the data
3. Run fraud detection
4. Launch the interactive dashboard in your browser

---

## 🧩 Module Explanations

### `generate_data.py`
Generates a **realistic synthetic dataset** with:
- 50,000 transactions across 5,000 users
- Indian states with realistic population-weighted distribution
- 20 real merchants (Swiggy, Amazon, IRCTC, etc.)
- 5 UPI apps (PhonePe, GPay, Paytm, BHIM, Amazon Pay)
- ~3% injected fraud (odd-hour, high-amount, round-amount patterns)

### `preprocess.py`
- Parses timestamps → extracts year, month, hour, day_of_week
- Removes duplicates, coerces types
- Adds derived columns: `month_label`, `month_period`

### `fraud_detection.py`
**Two-layer detection:**
1. **Rule-based flags** (fast & interpretable):
   - Transactions between midnight–4 AM
   - Amount > ₹45,000
   - Round amounts (multiples of ₹5,000)
   - Status = "Flagged"
   - High-velocity users (>30 transactions)
2. **Isolation Forest** (unsupervised ML):
   - Features: amount, hour, user transaction count
   - Contamination = 0.03 (matches injected fraud rate)
   - Outputs anomaly score per transaction

Combined: a transaction is `high` risk if flagged by ≥2 rules OR flagged by the ML model.

### `analytics.py`
Pure computation functions, each returning a clean DataFrame:
- `growth_monthly` / `growth_yearly` — transaction count & volume over time
- `state_distribution` — per-state aggregates
- `top_merchants` / `merchant_adoption` — merchant revenue & reach
- `user_behavior` — per-user avg spend, peak hour, preferred app
- `hourly_heatmap` — day × hour pivot for heatmap visualization
- `app_share` / `category_breakdown` — market & spend splits

### `app.py`
5-tab Streamlit dashboard:
| Tab | Contents |
|-----|----------|
| 📊 Overview | KPI cards, monthly growth line chart, yearly bar, status pie |
| 🗺️ State Analysis | Horizontal bar charts, avg ticket by state, data table |
| 🏪 Merchants | Top 10 by revenue, category pie, adoption rates, detail table |
| 🔍 Fraud Detection | Risk KPIs, flag breakdown, anomaly score histogram, flagged table |
| 👤 User Behaviour | Hourly activity, UPI app share, day×hour heatmap, spend distribution |

---

## 📊 Sample Dataset Fields

| Field | Description |
|-------|-------------|
| `transaction_id` | Unique TXN ID |
| `user_id` | Anonymised user |
| `amount` | Transaction amount (₹) |
| `timestamp` | DateTime (2022–2024) |
| `state` | Indian state |
| `merchant` | Merchant name |
| `category` | Merchant category |
| `status` | Success / Failed / Pending / Flagged |
| `upi_app` | PhonePe / GPay / Paytm / BHIM / Amazon Pay |
| `device_type` | Android / iOS / Feature Phone |
| `is_fraud` | Ground-truth label (injected) |

---

## 🔧 Extending the Platform

- **Real data**: Replace `generate_data.py` with your own CSV loader
- **Better fraud ML**: Swap Isolation Forest for XGBoost with the `is_fraud` labels
- **More geography**: Add a choropleth map using `plotly` or `folium`
- **Alerts**: Add Streamlit `st.metric` delta comparisons for anomaly spikes
- **Export**: Add `st.download_button` to export filtered data as CSV
