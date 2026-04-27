"""
Module: generate_data.py
Purpose: Generates a realistic synthetic UPI transaction dataset for analysis.
Produces ~50,000 rows with fields: transaction_id, user_id, amount, timestamp,
location (Indian state), merchant, category, status, device_type, upi_app.
Injects ~3% fraud transactions using rule-based anomalies.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# ── Seed for reproducibility ──────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────────
N_TRANSACTIONS = 50_000
N_USERS        = 5_000

INDIAN_STATES = [
    "Maharashtra", "Uttar Pradesh", "Karnataka", "Tamil Nadu", "Delhi",
    "Gujarat", "Rajasthan", "West Bengal", "Telangana", "Andhra Pradesh",
    "Kerala", "Madhya Pradesh", "Bihar", "Punjab", "Haryana",
    "Odisha", "Jharkhand", "Assam", "Uttarakhand", "Himachal Pradesh",
]

# Weighted so metro states get more transactions
STATE_WEIGHTS = [
    0.13, 0.10, 0.09, 0.08, 0.07,
    0.07, 0.06, 0.06, 0.05, 0.05,
    0.04, 0.04, 0.03, 0.03, 0.03,
    0.02, 0.02, 0.01, 0.01, 0.01,
]

MERCHANTS = {
    "Swiggy":         ("Food & Dining",  0.12),
    "Zomato":         ("Food & Dining",  0.10),
    "Amazon":         ("E-Commerce",     0.09),
    "Flipkart":       ("E-Commerce",     0.08),
    "BigBasket":      ("Groceries",      0.07),
    "Reliance JIO":   ("Telecom",        0.06),
    "Airtel":         ("Telecom",        0.05),
    "IRCTC":          ("Travel",         0.05),
    "MakeMyTrip":     ("Travel",         0.04),
    "Ola":            ("Transport",      0.04),
    "Uber":           ("Transport",      0.04),
    "Netflix":        ("Entertainment",  0.03),
    "Hotstar":        ("Entertainment",  0.03),
    "PhonePe Store":  ("Retail",         0.03),
    "DMart":          ("Groceries",      0.03),
    "Petrol Pump":    ("Fuel",           0.03),
    "Apollo Pharmacy":("Healthcare",     0.03),
    "BookMyShow":     ("Entertainment",  0.02),
    "Nykaa":          ("Beauty",         0.02),
    "Meesho":         ("E-Commerce",     0.04),
}

MERCHANT_NAMES   = list(MERCHANTS.keys())
MERCHANT_WEIGHTS = [v[1] for v in MERCHANTS.values()]
MERCHANT_CATS    = {k: v[0] for k, v in MERCHANTS.items()}

UPI_APPS   = ["PhonePe", "Google Pay", "Paytm", "BHIM", "Amazon Pay"]
APP_WEIGHTS = [0.35, 0.30, 0.20, 0.08, 0.07]

DEVICE_TYPES = ["Android", "iOS", "Feature Phone"]
DEVICE_W     = [0.70, 0.25, 0.05]

# ── Timestamp generation (Jan 2022 – Dec 2024) ────────────────────────────────
START_DATE = datetime(2022, 1, 1)
END_DATE   = datetime(2024, 12, 31)
DATE_RANGE_SECONDS = int((END_DATE - START_DATE).total_seconds())


def _random_timestamp() -> datetime:
    """Return a random timestamp, biased toward peak hours (8-22)."""
    base  = START_DATE + timedelta(seconds=random.randint(0, DATE_RANGE_SECONDS))
    # Skew toward daytime
    hour  = int(np.clip(np.random.normal(14, 4), 0, 23))
    return base.replace(hour=hour, minute=random.randint(0, 59),
                        second=random.randint(0, 59))


# ── Amount distribution ───────────────────────────────────────────────────────
def _random_amount(is_fraud: bool = False) -> float:
    if is_fraud:
        # Fraud = very high amounts or suspiciously round numbers
        return round(random.choice([
            random.uniform(49_000, 1_00_000),    # Near UPI limit
            round(random.uniform(1_000, 50_000), -3),  # Round thousands
        ]), 2)
    # Normal log-normal distribution centred ~₹500
    amount = np.random.lognormal(mean=6.2, sigma=1.1)
    return round(np.clip(amount, 1, 49_999), 2)


# ── Main generation ───────────────────────────────────────────────────────────
def generate_dataset(n: int = N_TRANSACTIONS, save_path: str = "data/transactions.csv"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fraud_indices = set(np.random.choice(n, size=int(n * 0.03), replace=False))

    records = []
    for i in range(n):
        is_fraud = i in fraud_indices
        merchant = np.random.choice(MERCHANT_NAMES, p=MERCHANT_WEIGHTS)
        ts       = _random_timestamp()

        # Fraud heuristics: odd hours, high amounts, specific status
        if is_fraud:
            ts = ts.replace(hour=random.choice([0, 1, 2, 3, 23]))
            status = random.choice(["Failed", "Flagged"])
        else:
            status = np.random.choice(["Success", "Failed", "Pending"],
                                      p=[0.92, 0.05, 0.03])

        records.append({
            "transaction_id": f"TXN{1_000_000 + i}",
            "user_id":        f"USR{random.randint(1, N_USERS):05d}",
            "amount":         _random_amount(is_fraud),
            "timestamp":      ts.strftime("%Y-%m-%d %H:%M:%S"),
            "state":          np.random.choice(INDIAN_STATES, p=STATE_WEIGHTS),
            "merchant":       merchant,
            "category":       MERCHANT_CATS[merchant],
            "status":         status,
            "upi_app":        np.random.choice(UPI_APPS, p=APP_WEIGHTS),
            "device_type":    np.random.choice(DEVICE_TYPES, p=DEVICE_W),
            "is_fraud":       int(is_fraud),
        })

    df = pd.DataFrame(records)
    df.to_csv(save_path, index=False)
    print(f"✅  Dataset saved → {save_path}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    generate_dataset()
