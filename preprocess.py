"""
Module: preprocess.py
Purpose: Loads the raw CSV, cleans it, and engineers time-based features used
         by every other module.  Returns a single "clean" DataFrame.

Key steps
---------
1. Parse timestamps → derive year, month, day_of_week, hour
2. Drop exact duplicates
3. Coerce amount to float, clip negatives to zero
4. Add `month_label` (e.g. "Jan-2023") for chart axes
"""

import pandas as pd
import numpy as np


def load_and_clean(path: str = "data/transactions.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])

    # ── 1. Remove exact duplicates ─────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(subset="transaction_id", inplace=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    # ── 2. Clean amounts ───────────────────────────────────────────────────
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0).clip(lower=0)

    # ── 3. Time features ───────────────────────────────────────────────────
    df["year"]        = df["timestamp"].dt.year
    df["month"]       = df["timestamp"].dt.month
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["hour"]        = df["timestamp"].dt.hour
    df["month_label"] = df["timestamp"].dt.strftime("%b-%Y")
    df["month_period"] = df["timestamp"].dt.to_period("M")

    # ── 4. Fill missing categoricals ──────────────────────────────────────
    for col in ["state", "merchant", "category", "upi_app", "device_type"]:
        df[col] = df[col].fillna("Unknown")

    df["status"] = df["status"].fillna("Unknown")

    print(f"Clean dataset: {len(df):,} rows × {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    df = load_and_clean()
    print(df.dtypes)
    print(df.head(3))
