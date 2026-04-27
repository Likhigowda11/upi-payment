"""
Module: analytics.py
Purpose: Provides pre-computed analytics DataFrames consumed by the dashboard.

Functions
─────────
growth_monthly(df)       → monthly txn count & volume
growth_yearly(df)        → yearly aggregates
state_distribution(df)   → per-state txn count & volume
top_merchants(df, n)     → top-N merchants by revenue & frequency
merchant_adoption(df)    → adoption_rate & avg_ticket per merchant
user_behavior(df)        → per-user avg spend, peak hour, preferred app
hourly_heatmap(df)       → pivot: day_of_week × hour, values = txn count
app_share(df)            → UPI app market share
category_breakdown(df)   → spend by merchant category
"""

import pandas as pd
import numpy as np


# ── Growth ────────────────────────────────────────────────────────────────────
def growth_monthly(df: pd.DataFrame) -> pd.DataFrame:
    g = (df[df["status"] == "Success"]
         .groupby("month_period")
         .agg(txn_count=("transaction_id", "count"),
              total_volume=("amount", "sum"))
         .reset_index())
    g["month_period"] = g["month_period"].dt.to_timestamp()
    g.sort_values("month_period", inplace=True)
    g["mom_growth"] = g["txn_count"].pct_change().mul(100).round(2)
    return g


def growth_yearly(df: pd.DataFrame) -> pd.DataFrame:
    return (df[df["status"] == "Success"]
            .groupby("year")
            .agg(txn_count=("transaction_id", "count"),
                 total_volume=("amount", "sum"),
                 unique_users=("user_id", "nunique"))
            .reset_index())


# ── Geography ─────────────────────────────────────────────────────────────────
def state_distribution(df: pd.DataFrame) -> pd.DataFrame:
    return (df[df["status"] == "Success"]
            .groupby("state")
            .agg(txn_count=("transaction_id", "count"),
                 total_volume=("amount", "sum"),
                 avg_amount=("amount", "mean"))
            .reset_index()
            .sort_values("txn_count", ascending=False))


# ── Merchants ─────────────────────────────────────────────────────────────────
def top_merchants(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (df[df["status"] == "Success"]
            .groupby(["merchant", "category"])
            .agg(txn_count=("transaction_id", "count"),
                 total_revenue=("amount", "sum"),
                 unique_users=("user_id", "nunique"),
                 avg_ticket=("amount", "mean"))
            .reset_index()
            .sort_values("total_revenue", ascending=False)
            .head(n))


def merchant_adoption(df: pd.DataFrame) -> pd.DataFrame:
    total_users = df["user_id"].nunique()
    m = (df.groupby("merchant")
         .agg(unique_users=("user_id", "nunique"),
              txn_count=("transaction_id", "count"),
              total_volume=("amount", "sum"),
              avg_ticket=("amount", "mean"))
         .reset_index())
    m["adoption_rate"] = (m["unique_users"] / total_users * 100).round(2)
    m["txn_per_user"]  = (m["txn_count"] / m["unique_users"]).round(2)
    return m.sort_values("adoption_rate", ascending=False)


# ── User behaviour ────────────────────────────────────────────────────────────
def user_behavior(df: pd.DataFrame) -> pd.DataFrame:
    success = df[df["status"] == "Success"]

    peak_hour = (success.groupby(["user_id", "hour"])
                 .size().reset_index(name="cnt")
                 .sort_values("cnt", ascending=False)
                 .drop_duplicates("user_id")[["user_id", "hour"]]
                 .rename(columns={"hour": "peak_hour"}))

    pref_app = (success.groupby(["user_id", "upi_app"])
                .size().reset_index(name="cnt")
                .sort_values("cnt", ascending=False)
                .drop_duplicates("user_id")[["user_id", "upi_app"]]
                .rename(columns={"upi_app": "preferred_app"}))

    agg = (success.groupby("user_id")
           .agg(total_spent=("amount", "sum"),
                txn_count=("transaction_id", "count"),
                avg_txn=("amount", "mean"),
                max_txn=("amount", "max"))
           .reset_index())

    result = agg.merge(peak_hour, on="user_id", how="left")
    result = result.merge(pref_app, on="user_id", how="left")
    return result


def hourly_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    DOW_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = (df[df["status"] == "Success"]
             .groupby(["day_of_week", "hour"])
             .size()
             .unstack(fill_value=0))
    # Reindex rows
    pivot = pivot.reindex([d for d in DOW_ORDER if d in pivot.index])
    return pivot


# ── App & Category ────────────────────────────────────────────────────────────
def app_share(df: pd.DataFrame) -> pd.DataFrame:
    return (df[df["status"] == "Success"]
            .groupby("upi_app")
            .agg(txn_count=("transaction_id", "count"),
                 total_volume=("amount", "sum"))
            .reset_index()
            .sort_values("txn_count", ascending=False))


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    return (df[df["status"] == "Success"]
            .groupby("category")
            .agg(txn_count=("transaction_id", "count"),
                 total_spend=("amount", "sum"))
            .reset_index()
            .sort_values("total_spend", ascending=False))


if __name__ == "__main__":
    from preprocess import load_and_clean
    df = load_and_clean()
    print(growth_yearly(df))
    print(top_merchants(df))
