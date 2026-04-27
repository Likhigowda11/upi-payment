"""
Module: app.py  (Streamlit Dashboard)
Purpose: Interactive web dashboard that wires all modules together.

Tabs
────
1. 📊 Overview          – KPI cards + monthly/yearly growth
2. 🗺️  State Analysis    – state-wise bar chart + table
3. 🏪 Merchants          – top merchants, adoption rate, category split
4. 🔍 Fraud Detection    – risk summary, flag breakdown, scatter plot
5. 👤 User Behaviour     – avg spend, peak-hour bar, heatmap, app share

Run:  streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UPI Payments Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

/* Deep indigo + electric violet theme */
:root {
    --bg:        #0d0f1a;
    --surface:   #151829;
    --accent:    #7c3aed;
    --accent2:   #06b6d4;
    --success:   #10b981;
    --warning:   #f59e0b;
    --danger:    #ef4444;
    --text:      #e2e8f0;
    --muted:     #94a3b8;
}

.stApp { background: var(--bg); color: var(--text); }

/* KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #1e2040 100%);
    border: 1px solid #312e81;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    box-shadow: 0 4px 24px rgba(124,58,237,0.15);
    transition: transform .2s;
}
.kpi-card:hover { transform: translateY(-3px); }
.kpi-value { font-size: 2rem; font-weight: 700; color: #a78bfa; font-family: 'JetBrains Mono', monospace; }
.kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.kpi-delta { font-size: 0.85rem; margin-top: 6px; }

/* Section headers */
.section-header {
    font-size: 1.15rem; font-weight: 700;
    color: #c4b5fd;
    border-left: 4px solid #7c3aed;
    padding-left: 12px;
    margin: 1.5rem 0 1rem;
}

/* Fraud badge */
.badge-high  { background:#fee2e2; color:#991b1b; padding:2px 10px; border-radius:99px; font-size:.78rem; font-weight:600; }
.badge-low   { background:#d1fae5; color:#065f46; padding:2px 10px; border-radius:99px; font-size:.78rem; font-weight:600; }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--surface) !important; }
</style>
""", unsafe_allow_html=True)

# ── Colour palette for charts ─────────────────────────────────────────────────
PALETTE  = ["#7c3aed","#06b6d4","#10b981","#f59e0b","#ef4444",
            "#8b5cf6","#0ea5e9","#34d399","#fbbf24","#f87171"]
DARK_BG  = "#0d0f1a"
SURFACE  = "#151829"

def _fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors="#94a3b8")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#2d3748")
    return fig, ax

# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_data(show_spinner="⚙️  Loading & analysing data …")
def load_all():
    from generate_data import generate_dataset
    from preprocess    import load_and_clean
    from fraud_detection import detect_fraud
    import analytics as an

    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        generate_dataset(save_path=data_path)

    df = load_and_clean(data_path)
    df = detect_fraud(df)

    return {
        "df":          df,
        "monthly":     an.growth_monthly(df),
        "yearly":      an.growth_yearly(df),
        "states":      an.state_distribution(df),
        "top_merch":   an.top_merchants(df, 10),
        "adoption":    an.merchant_adoption(df),
        "user_beh":    an.user_behavior(df),
        "heatmap":     an.hourly_heatmap(df),
        "app_share":   an.app_share(df),
        "category":    an.category_breakdown(df),
    }

data = load_all()
df   = data["df"]

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.markdown("## 🎛️ Filters")
years = sorted(df["year"].unique())
sel_years = st.sidebar.multiselect("Year", years, default=years)
sel_status = st.sidebar.multiselect("Status", df["status"].unique(),
                                    default=["Success"])
sel_apps = st.sidebar.multiselect("UPI App", df["upi_app"].unique(),
                                   default=list(df["upi_app"].unique()))

mask = (df["year"].isin(sel_years) &
        df["status"].isin(sel_status) &
        df["upi_app"].isin(sel_apps))
dff = df[mask]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Showing:** {len(dff):,} transactions")
st.sidebar.markdown("Built with ❤️ using Streamlit")

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex;align-items:center;gap:14px;padding:1rem 0 0.5rem'>
  <span style='font-size:2.4rem'>💳</span>
  <div>
    <h1 style='margin:0;font-size:1.9rem;font-weight:700;
               background:linear-gradient(90deg,#a78bfa,#38bdf8);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
      UPI Payments Intelligence Platform
    </h1>
    <p style='margin:0;color:#64748b;font-size:.9rem'>
      PhonePe-style analytics · India · 2022-2024
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["📊 Overview", "🗺️ State Analysis",
                "🏪 Merchants", "🔍 Fraud Detection", "👤 User Behaviour"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    success = dff[dff["status"] == "Success"]

    # KPI row
    total_vol   = success["amount"].sum()
    total_txns  = len(success)
    avg_txn     = success["amount"].mean()
    unique_users= success["user_id"].nunique()
    fraud_rate  = (df["fraud_risk"] == "high").mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (c1, f"₹{total_vol/1e7:.1f}Cr",  "Total Volume"),
        (c2, f"{total_txns/1e3:.1f}K",    "Transactions"),
        (c3, f"₹{avg_txn:,.0f}",          "Avg Ticket Size"),
        (c4, f"{unique_users:,}",          "Active Users"),
        (c5, f"{fraud_rate:.1f}%",         "Fraud Rate"),
    ]
    for col, val, lbl in kpis:
        col.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value'>{val}</div>
          <div class='kpi-label'>{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Monthly Transaction Growth</div>",
                unsafe_allow_html=True)

    monthly = data["monthly"]
    fig, ax = _fig(12, 4)
    ax.fill_between(monthly["month_period"], monthly["txn_count"],
                    alpha=0.25, color=PALETTE[0])
    ax.plot(monthly["month_period"], monthly["txn_count"],
            color=PALETTE[0], linewidth=2.5, marker="o", markersize=4)
    ax.set_ylabel("Transactions", color="#94a3b8")
    ax.set_xlabel("")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e3:.0f}K"))
    plt.xticks(rotation=45, ha="right", fontsize=8)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("<div class='section-header'>Yearly Volume (₹ Cr)</div>",
                    unsafe_allow_html=True)
        yearly = data["yearly"]
        fig, ax = _fig(5, 3.5)
        bars = ax.bar(yearly["year"].astype(str), yearly["total_volume"]/1e7,
                      color=PALETTE[:len(yearly)], edgecolor="none", width=0.5)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                    f"₹{b.get_height():.0f}Cr", ha="center", va="bottom",
                    fontsize=9, color="#c4b5fd")
        ax.set_ylabel("₹ Crore", color="#94a3b8")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_r:
        st.markdown("<div class='section-header'>Transaction Status Split</div>",
                    unsafe_allow_html=True)
        status_counts = dff["status"].value_counts()
        fig, ax = _fig(5, 3.5)
        wedges, texts, autotexts = ax.pie(
            status_counts.values,
            labels=status_counts.index,
            autopct="%1.1f%%",
            colors=PALETTE[:len(status_counts)],
            startangle=140,
            pctdistance=0.8,
            wedgeprops=dict(edgecolor=SURFACE, linewidth=2))
        for t in texts + autotexts:
            t.set_color("#e2e8f0")
            t.set_fontsize(9)
        st.pyplot(fig, use_container_width=True)
        plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – STATE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    states = data["states"]

    st.markdown("<div class='section-header'>Top States by Transaction Volume</div>",
                unsafe_allow_html=True)
    top_states = states.head(15)
    fig, ax = _fig(12, 5)
    bars = ax.barh(top_states["state"][::-1], top_states["txn_count"][::-1],
                   color=PALETTE[1], edgecolor="none")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e3:.0f}K"))
    ax.set_xlabel("Transactions", color="#94a3b8")
    # Value labels
    for b in bars:
        ax.text(b.get_width() + 50, b.get_y() + b.get_height()/2,
                f"{b.get_width()/1e3:.1f}K", va="center", fontsize=8,
                color="#94a3b8")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-header'>Avg Ticket Size by State</div>",
                    unsafe_allow_html=True)
        top_avg = states.nlargest(12, "avg_amount")
        fig, ax = _fig(6, 4)
        ax.barh(top_avg["state"][::-1], top_avg["avg_amount"][::-1],
                color=PALETTE[2], edgecolor="none")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"₹{x:,.0f}"))
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>State Data Table</div>",
                    unsafe_allow_html=True)
        display_states = states.copy()
        display_states["total_volume"] = display_states["total_volume"].apply(
            lambda x: f"₹{x/1e5:.1f}L")
        display_states["avg_amount"] = display_states["avg_amount"].apply(
            lambda x: f"₹{x:,.0f}")
        st.dataframe(display_states.rename(columns={
            "state":"State","txn_count":"Txns",
            "total_volume":"Volume","avg_amount":"Avg ₹"
        }), use_container_width=True, height=350)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – MERCHANTS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    top_m = data["top_merch"]

    st.markdown("<div class='section-header'>Top 10 Merchants by Revenue</div>",
                unsafe_allow_html=True)
    fig, ax = _fig(12, 4.5)
    colors_ = [PALETTE[i % len(PALETTE)] for i in range(len(top_m))]
    bars = ax.bar(top_m["merchant"], top_m["total_revenue"]/1e5,
                  color=colors_, edgecolor="none", width=0.6)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
                f"₹{b.get_height():.0f}L", ha="center", va="bottom",
                fontsize=8, color="#94a3b8")
    ax.set_ylabel("₹ Lakh", color="#94a3b8")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-header'>Category Spend Breakdown</div>",
                    unsafe_allow_html=True)
        cat = data["category"]
        fig, ax = _fig(6, 4)
        wedges, texts, autotexts = ax.pie(
            cat["total_spend"], labels=cat["category"],
            autopct="%1.1f%%", colors=PALETTE[:len(cat)],
            startangle=140, pctdistance=0.82,
            wedgeprops=dict(edgecolor=SURFACE, linewidth=1.5))
        for t in texts + autotexts:
            t.set_color("#e2e8f0"); t.set_fontsize(8)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>Merchant Adoption Rate (%)</div>",
                    unsafe_allow_html=True)
        adp = data["adoption"].head(12)
        fig, ax = _fig(6, 4)
        ax.barh(adp["merchant"][::-1], adp["adoption_rate"][::-1],
                color=PALETTE[3], edgecolor="none")
        ax.set_xlabel("% of Users", color="#94a3b8")
        for i, (rate, merch) in enumerate(zip(adp["adoption_rate"][::-1],
                                              adp["merchant"][::-1])):
            ax.text(rate + 0.2, i, f"{rate:.1f}%", va="center",
                    fontsize=8, color="#94a3b8")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("<div class='section-header'>Top Merchant Details</div>",
                unsafe_allow_html=True)
    display_m = top_m.copy()
    display_m["total_revenue"] = display_m["total_revenue"].apply(
        lambda x: f"₹{x/1e5:.2f}L")
    display_m["avg_ticket"] = display_m["avg_ticket"].apply(
        lambda x: f"₹{x:,.0f}")
    st.dataframe(display_m.rename(columns={
        "merchant":"Merchant","category":"Category",
        "txn_count":"Transactions","total_revenue":"Revenue",
        "unique_users":"Unique Users","avg_ticket":"Avg Ticket"
    }), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – FRAUD DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    fraud_df = df  # full dataset for fraud

    total_high = (fraud_df["fraud_risk"] == "high").sum()
    total_low  = (fraud_df["fraud_risk"] == "low").sum()
    fraud_pct  = total_high / len(fraud_df) * 100

    c1, c2, c3, c4 = st.columns(4)
    kpis2 = [
        (c1, f"{total_high:,}",  "High-Risk Txns"),
        (c2, f"{fraud_pct:.2f}%","Fraud Rate"),
        (c3, f"₹{fraud_df[fraud_df['fraud_risk']=='high']['amount'].sum()/1e5:.1f}L",
             "At-Risk Volume"),
        (c4, f"{fraud_df['flag_odd_hour'].sum():,}", "Odd-Hour Txns"),
    ]
    for col, val, lbl in kpis2:
        col.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value'>{val}</div>
          <div class='kpi-label'>{lbl}</div>
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-header'>Rule-Based Flag Breakdown</div>",
                    unsafe_allow_html=True)
        flags = {
            "Odd Hour":     fraud_df["flag_odd_hour"].sum(),
            "High Amount":  fraud_df["flag_high_amount"].sum(),
            "Round Amount": fraud_df["flag_round_amount"].sum(),
            "Status Flag":  fraud_df["flag_status"].sum(),
            "High Velocity":fraud_df["flag_velocity"].sum(),
        }
        fig, ax = _fig(6, 3.5)
        ax.barh(list(flags.keys())[::-1], list(flags.values())[::-1],
                color=[PALETTE[4]]*5, edgecolor="none")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x/1e3:.0f}K"))
        for i, v in enumerate(list(flags.values())[::-1]):
            ax.text(v+20, i, f"{v:,}", va="center", fontsize=8, color="#94a3b8")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>Anomaly Score Distribution</div>",
                    unsafe_allow_html=True)
        fig, ax = _fig(6, 3.5)
        ax.hist(fraud_df[fraud_df["fraud_risk"]=="low"]["if_score"],
                bins=60, alpha=0.7, color=PALETTE[1], label="Low Risk",
                density=True)
        ax.hist(fraud_df[fraud_df["fraud_risk"]=="high"]["if_score"],
                bins=60, alpha=0.7, color=PALETTE[4], label="High Risk",
                density=True)
        ax.legend(facecolor=SURFACE, edgecolor="#2d3748",
                  labelcolor="#e2e8f0", fontsize=8)
        ax.set_xlabel("Isolation Forest Score", color="#94a3b8")
        ax.set_ylabel("Density", color="#94a3b8")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("<div class='section-header'>High-Risk Transactions (Sample)</div>",
                unsafe_allow_html=True)
    high_risk = (fraud_df[fraud_df["fraud_risk"]=="high"]
                 [["transaction_id","user_id","amount","timestamp",
                    "state","merchant","hour","rule_score","if_score"]]
                 .sort_values("rule_score", ascending=False)
                 .head(100))
    high_risk["amount"] = high_risk["amount"].apply(lambda x: f"₹{x:,.2f}")
    high_risk["if_score"] = high_risk["if_score"].round(4)
    st.dataframe(high_risk, use_container_width=True, height=300)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – USER BEHAVIOUR
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    ub = data["user_beh"]

    c1, c2, c3, c4 = st.columns(4)
    kpis3 = [
        (c1, f"₹{ub['avg_txn'].mean():,.0f}", "Avg Txn Size"),
        (c2, f"₹{ub['total_spent'].mean()/1e3:.1f}K", "Avg User Spend"),
        (c3, f"{ub['txn_count'].mean():.1f}", "Avg Txns/User"),
        (c4, f"{int(ub['peak_hour'].mode()[0])}:00", "Peak Hour"),
    ]
    for col, val, lbl in kpis3:
        col.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value'>{val}</div>
          <div class='kpi-label'>{lbl}</div>
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-header'>Hourly Transaction Activity</div>",
                    unsafe_allow_html=True)
        hourly = dff.groupby("hour").size().reset_index(name="count")
        fig, ax = _fig(6, 3.5)
        ax.fill_between(hourly["hour"], hourly["count"],
                        alpha=0.3, color=PALETTE[0])
        ax.plot(hourly["hour"], hourly["count"],
                color=PALETTE[0], linewidth=2, marker="o", markersize=4)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of Day", color="#94a3b8")
        ax.set_ylabel("Transactions", color="#94a3b8")
        # highlight peak
        peak = hourly.loc[hourly["count"].idxmax(), "hour"]
        ax.axvline(peak, color=PALETTE[3], linestyle="--", alpha=0.6)
        ax.text(peak + 0.3, hourly["count"].max()*0.95,
                f"Peak: {peak}:00", color=PALETTE[3], fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>UPI App Market Share</div>",
                    unsafe_allow_html=True)
        apps = data["app_share"]
        fig, ax = _fig(6, 3.5)
        wedges, texts, autotexts = ax.pie(
            apps["txn_count"], labels=apps["upi_app"],
            autopct="%1.1f%%", colors=PALETTE[:len(apps)],
            startangle=90, pctdistance=0.78,
            wedgeprops=dict(edgecolor=SURFACE, linewidth=2))
        for t in texts + autotexts:
            t.set_color("#e2e8f0"); t.set_fontsize(9)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("<div class='section-header'>Hourly × Day-of-Week Heatmap</div>",
                unsafe_allow_html=True)
    hm = data["heatmap"]
    fig, ax = plt.subplots(figsize=(14, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    sns.heatmap(hm, ax=ax, cmap="RdPu", linewidths=0.3,
                linecolor=SURFACE, annot=False, fmt=".0f",
                cbar_kws={"label": "Txns"})
    ax.set_xlabel("Hour of Day", color="#94a3b8")
    ax.set_ylabel("")
    ax.tick_params(colors="#94a3b8")
    plt.xticks(rotation=0)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("<div class='section-header'>User Spend Distribution</div>",
                unsafe_allow_html=True)
    fig, ax = _fig(12, 3)
    spend_clip = ub["total_spent"].clip(upper=ub["total_spent"].quantile(0.99))
    ax.hist(spend_clip, bins=80, color=PALETTE[1], edgecolor="none", alpha=0.8)
    ax.set_xlabel("Total Spend per User (₹)", color="#94a3b8")
    ax.set_ylabel("Users", color="#94a3b8")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"₹{x/1e3:.0f}K"))
    st.pyplot(fig, use_container_width=True)
    plt.close()
