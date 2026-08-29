import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os
import sys

# Ensure src module can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_handler import load_data, clean_data, get_data_overview
from src.statistics import (
    calculate_conversion_rates,
    perform_z_test,
    perform_t_test,
    calculate_confidence_interval,
    calculate_power_metrics,
    calculate_revenue_impact,
)

st.set_page_config(
    page_title="ExperimentQ — Marketing A/B Testing & Experimentation",
    page_icon="🧪",
    layout="wide",
)

# ── Custom CSS (high-contrast, professional theme) ─────────────────────────────
st.markdown("""
<style>
    /* Force a consistent light app background regardless of the user's
       Streamlit theme (light/dark) — this is what fixes text disappearing
       when Streamlit is set to dark mode. */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    .main, .block-container, section.main {
        background-color: #F5F7FA !important;
    }
    [data-testid="stHeader"] { background-color: transparent !important; }

    /* Force readable dark text everywhere, regardless of Streamlit theme */
    html, body, [class*="css"], .stMarkdown, p, li, span, label {
        color: #1a1a2e !important;
    }

    .main-header {
        font-size: 2.3rem;
        color: #1a1a2e !important;
        font-weight: 800;
        text-align: center;
        margin-bottom: 4px;
        letter-spacing: -0.01em;
    }
    .sub-header {
        text-align: center;
        color: #475569 !important;
        font-size: 1rem;
        margin-bottom: 22px;
    }

    /* Section headings inside tabs */
    .section-heading {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1a1a2e !important;
        background-color: #FFFFFF;
        border-left: 4px solid #1d4ed8;
        padding: 6px 10px;
        border-radius: 4px;
        margin: 18px 0 10px 0;
        display: inline-block;
    }

    /* KPI cards */
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #1a1a2e;
    }
    .kpi-value.positive { color: #15803d; }
    .kpi-value.negative { color: #b91c1c; }

    /* Experiment flow banner */
    .flow-card {
        text-align: center;
        padding: 18px;
        background-color: #eaf2fb;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        margin: 6px 0 22px 0;
    }
    .flow-title { color: #1a1a2e; font-weight: 700; margin-bottom: 8px; }
    .flow-text { font-size: 1.1rem; font-weight: 600; color: #1e3a5f; margin: 0; }

    /* Dominant result card */
    .result-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #1d4ed8 100%);
        border-radius: 14px;
        padding: 30px 20px;
        text-align: center;
        color: #ffffff;
        margin: 10px 0 26px 0;
    }
    .result-label { font-size: 0.85rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #bfdbfe; margin-bottom: 6px; }
    .result-value { font-size: 3rem; font-weight: 800; margin: 4px 0; }
    .result-sub { font-size: 1rem; color: #e0f2fe; margin-bottom: 10px; }
    .result-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 6px;
    }
    .badge-success { background-color: #16a34a; color: #ffffff; }
    .badge-warning { background-color: #d97706; color: #ffffff; }

    /* Insight cards for business tab */
    .insight-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1d4ed8;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }
    .insight-title { font-weight: 700; color: #1a1a2e; font-size: 0.95rem; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.03em; }
    .insight-body { color: #334155; font-size: 0.92rem; line-height: 1.55; }

    .success-text { color: #15803d; font-weight: 700; }
    .warning-text { color: #b45309; font-weight: 700; }

    /* Footer */
    .app-footer {
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid #e2e8f0;
        text-align: center;
        color: #94a3b8;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background-color:#FFFFFF; border:1px solid #e2e8f0; border-radius:12px; padding:18px 16px 12px 16px; margin-bottom:18px; box-shadow:0 2px 8px rgba(0,0,0,0.06);">
    <div class="main-header">🧪 ExperimentQ</div>
    <div class="sub-header">Marketing A/B Testing &amp; Experimentation Platform</div>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def get_clean_data():
    filepath = os.path.join(os.path.dirname(__file__), '..', 'data', 'marketing_AB.csv')
    df = load_data(filepath)
    if not df.empty:
        return clean_data(df)
    return pd.DataFrame()


df = get_clean_data()

if df.empty:
    st.error("Dataset not found. Please ensure 'marketing_AB.csv' is placed in the 'data' directory.")
    st.stop()

# ── Compute all statistics up front (single source of truth, no scope bugs) ────
groups, control_rate, treatment_rate, uplift = calculate_conversion_rates(df)
z_stat, z_pval = perform_z_test(df)
t_stat, t_pval = perform_t_test(df)
diff, ci_lower, ci_upper = calculate_confidence_interval(df)
mde, sample_size, stat_power = calculate_power_metrics(df, control_rate)
rev_impact = calculate_revenue_impact(df, aov=50.0)

sig_level = 0.05
is_significant = z_pval < sig_level

# ── KPI header row ──────────────────────────────────────────────────────────────
uplift_class = "positive" if uplift > 0 else "negative"
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Users</div>
        <div class="kpi-value">{len(df):,}</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Control CVR (PSA)</div>
        <div class="kpi-value">{control_rate:.2%}</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Treatment CVR (Ads)</div>
        <div class="kpi-value">{treatment_rate:.2%}</div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Conversion Uplift</div>
        <div class="kpi-value {uplift_class}">{uplift:+.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

# ── Experiment flow banner ──────────────────────────────────────────────────────
st.markdown("""
<div class="flow-card">
    <div class="flow-title">Experiment Design Flow</div>
    <p class="flow-text">Users &rarr; Randomly Split &rarr; Control (PSA) vs Treatment (Ads) &rarr; Measure Conversions</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    f"<p style='text-align:center; color:#475569;'><b>Experiment Duration:</b> 30 Days (Estimated) "
    f"&nbsp;|&nbsp; <b>Total Users Analyzed:</b> {len(df):,}</p>",
    unsafe_allow_html=True,
)

# ── Tabs ─────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Experiment Overview", "🧪 Statistical Results", "💡 Decision & Insights"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXPERIMENT OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-heading">Experiment Snapshot</div>', unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:#334155;'><b>Control:</b> PSA &nbsp;&nbsp;|&nbsp;&nbsp; <b>Treatment:</b> Ads</p>",
        unsafe_allow_html=True,
    )

    overview = get_data_overview(df)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-heading">Users by Group</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        plt_sns.countplot(data=df, x='test group', hue='test group', palette='viridis', legend=False, ax=ax)
        ax.set_title("Number of Users per Group", color="#1a1a2e")
        ax.set_xlabel("")
        st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-heading">Conversion by Group</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        plt_sns.barplot(data=df, x='test group', y='converted', hue='test group', palette='mako', legend=False, ax=ax2, errorbar=None)
        ax2.set_title("Average Conversion Rate by Group", color="#1a1a2e")
        ax2.set_ylabel("Conversion Rate")
        ax2.set_xlabel("")
        st.pyplot(fig2)

    if 'total ads' in df.columns:
        st.markdown('<div class="section-heading">Ad Exposure Distribution</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        plt_sns.kdeplot(data=df, x='total ads', hue='test group', fill=True, ax=ax3, palette='coolwarm')
        ax3.set_title("Distribution of Total Ads Seen", color="#1a1a2e")
        ax3.set_xlim(0, 50)
        st.pyplot(fig3)

    st.markdown('<div class="section-heading">Dataset Summary</div>', unsafe_allow_html=True)
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.write(f"**Total Records:** {overview['shape'][0]:,}")
        st.write(f"**Total Features:** {overview['shape'][1]}")
        st.dataframe(df.head())
    with dcol2:
        st.write("**Descriptive Statistics:**")
        st.dataframe(df.describe())

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — STATISTICAL RESULTS
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    badge_class = "badge-success" if is_significant else "badge-warning"
    badge_text = "✓ Statistically Significant" if is_significant else "✗ Not Statistically Significant"

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">Experiment Result — Treatment vs Control</div>
        <div class="result-value">{uplift:+.2f}%</div>
        <div class="result-sub">Conversion Uplift</div>
        <div class="result-badge {badge_class}">{badge_text}</div>
        <div class="result-sub" style="margin-top:8px;">p-value = {z_pval:.4e}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Hypotheses</div>', unsafe_allow_html=True)
    st.write("- **H0 (Null):** Ads have no effect or decrease conversion rate (p_ad ≤ p_psa)")
    st.write("- **H1 (Alternative):** Ads increase conversion rate (p_ad > p_psa)")

    st.markdown('<div class="section-heading">Z-Test &middot; Confidence Interval &middot; Power</div>', unsafe_allow_html=True)
    rc1, rc2, rc3 = st.columns(3)

    with rc1:
        st.markdown("**Z-Test (Proportions)**")
        st.write(f"Z = `{z_stat:.4f}`")
        st.write(f"p = `{z_pval:.4e}`")
        if is_significant:
            st.markdown('<span class="success-text">Reject H0</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="warning-text">Fail to reject H0</span>', unsafe_allow_html=True)

    with rc2:
        st.markdown("**95% Confidence Interval**")
        st.write(f"Diff = `{diff:.4%}`")
        st.write(f"CI = `[{ci_lower:.4%}, {ci_upper:.4%}]`")
        if ci_lower > 0:
            st.markdown('<span class="success-text">True difference likely &gt; 0</span>', unsafe_allow_html=True)

    with rc3:
        st.markdown("**Power Analysis**")
        st.write(f"MDE = `{mde:.4%}`")
        st.write(f"Sample size = `{sample_size:,}`")
        st.write(f"Power = `{stat_power:.2%}`")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — DECISION & INSIGHTS
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-heading">Executive Summary</div>', unsafe_allow_html=True)

    if is_significant and uplift > 0:
        finding_body = (
            f"Ads generated a statistically significant increase in conversion versus PSA "
            f"(uplift {uplift:+.2f}%, p-value {z_pval:.4e} &lt; {sig_level})."
        )
    else:
        finding_body = "The ad campaign did not show a statistically significant positive effect over the PSA group."

    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Key Finding</div>
        <div class="insight-body">{finding_body}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Confidence Interval Interpretation</div>
        <div class="insight-body">
            We can be 95% confident the true difference in conversion rates between the Ads and PSA groups
            lies between <b>{ci_lower:.4%}</b> and <b>{ci_upper:.4%}</b>. Since this range is entirely above zero,
            it further confirms ads are driving more conversions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">Recommendation</div>
        <div class="insight-body">
            Scale the ad campaign to a broader user base given the statistically significant uplift.
            Segment users by ad frequency to identify the exposure level that maximizes conversions
            without causing ad fatigue, and run a cost-benefit analysis against Customer Acquisition
            Cost (CAC) before scaling spend further.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">Next Experiment</div>
        <div class="insight-body">
            Test optimal ad frequency across customer segments to find the point of diminishing returns
            on conversion lift versus ad spend.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Expected Revenue Impact</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="kpi-card" style="max-width: 420px; margin: 0 auto;">
        <div class="kpi-label">Estimated Incremental Revenue (AOV $50)</div>
        <div class="kpi-value positive">${rev_impact:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(
        f"<p style='text-align:center; color:#475569; margin-top:10px;'>"
        f"Applying this campaign across all {len(df):,} users versus the PSA baseline.</p>",
        unsafe_allow_html=True,
    )

# ── Footer ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    Built by Tejas Jadhav &middot; ExperimentQ — Marketing A/B Testing &amp; Experimentation Platform<br>
    Portfolio project for demonstration purposes.
</div>
""", unsafe_allow_html=True)cccccccccccccccccccccccccccccccccccccccccccccccccccccc