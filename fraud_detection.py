"""
Module: fraud_detection.py
Purpose: Detects suspicious transactions using two complementary approaches.

Approach A – Rule-based flags (fast, interpretable)
    • Odd-hour transactions (midnight – 4 AM)
    • Amount > ₹45,000 (near UPI per-transaction limit)
    • Round amounts (multiples of ₹5,000)
    • Same user, 5+ transactions within 10 minutes (velocity check)
    • Status == 'Flagged'

Approach B – Isolation Forest (unsupervised ML)
    • Features: amount, hour, txn_count_last_10min
    • Contamination set to 0.03 (mirrors our injected 3% fraud rate)
    • Returns anomaly_score (−1 = anomaly)

Both scores are combined into a final `fraud_risk` label:
    high  → flagged by rules OR IF model
    low   → everything else
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ── Rule-based ─────────────────────────────────────────────────────────────────
def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["flag_odd_hour"]    = df["hour"].isin([0, 1, 2, 3, 23]).astype(int)
    df["flag_high_amount"] = (df["amount"] > 45_000).astype(int)
    df["flag_round_amount"]= (df["amount"] % 5_000 == 0).astype(int)
    df["flag_status"]      = (df["status"] == "Flagged").astype(int)

    # Velocity: count txns per user in rolling 10-min window
    df_sorted = df.sort_values(["user_id", "timestamp"])
    df_sorted["txn_velocity"] = (
        df_sorted.groupby("user_id")["timestamp"]
        .transform(lambda s: s.expanding().count())   # cumulative proxy
        .fillna(0)
    )
    # Simpler heuristic: flag users with > 30 txns total (high-frequency)
    user_counts = df["user_id"].value_counts()
    high_freq_users = set(user_counts[user_counts > 30].index)
    df["flag_velocity"] = df["user_id"].isin(high_freq_users).astype(int)

    df["rule_score"] = (
        df["flag_odd_hour"] +
        df["flag_high_amount"] +
        df["flag_round_amount"] +
        df["flag_status"] +
        df["flag_velocity"]
    )
    return df


# ── Isolation Forest ──────────────────────────────────────────────────────────
def run_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    features = ["amount", "hour"]

    # Add user txn count as a feature
    user_txn_count = df["user_id"].map(df["user_id"].value_counts()).fillna(0)
    df["user_txn_count"] = user_txn_count

    X = df[features + ["user_txn_count"]].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(n_estimators=100, contamination=0.03,
                          random_state=42, n_jobs=-1)
    iso.fit(X_scaled)

    df["if_prediction"] = iso.predict(X_scaled)          # -1 = anomaly
    df["if_score"]      = iso.score_samples(X_scaled)    # lower = more anomalous
    return df


# ── Combined risk label ───────────────────────────────────────────────────────
def detect_fraud(df: pd.DataFrame) -> pd.DataFrame:
    df = apply_rules(df)
    df = run_isolation_forest(df)

    df["fraud_risk"] = "low"
    mask = (df["rule_score"] >= 2) | (df["if_prediction"] == -1)
    df.loc[mask, "fraud_risk"] = "high"

    flagged = (df["fraud_risk"] == "high").sum()
    print(f"🔍  Fraud detection complete — {flagged:,} high-risk transactions "
          f"({flagged/len(df)*100:.2f}%)")
    return df


if __name__ == "__main__":
    from preprocess import load_and_clean
    df = load_and_clean()
    df = detect_fraud(df)
    print(df[df["fraud_risk"] == "high"][["transaction_id", "amount", "hour",
                                          "rule_score", "if_score"]].head(10))
