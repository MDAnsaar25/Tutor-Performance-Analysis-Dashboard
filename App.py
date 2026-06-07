# ════════════════════════════════════════════════════════════
# app.py — Main Home Page
# Teaching Quality Analysis — Full Streamlit App
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# ── Page Config ──
st.set_page_config(
    page_title="Teaching Quality App",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* Dark background */
.stApp { background-color: #08090d; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0f1117;
    border-right: 1px solid #1e2230;
}

/* Hide default header */
#MainMenu, footer, header { visibility: hidden; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #161922;
    border: 1px solid #1e2230;
    border-radius: 14px;
    padding: 16px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #a855f7);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 24px;
    transition: all 0.2s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px #6c63ff44;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════
@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "data" / "Teaching_Quality_Evaluation_CEMP.csv"
    df = pd.read_csv(csv_path)

    df['Performance_Score'] = (
        (df['Teacher_Evaluation_Score'] / 10 * 100 * 0.40) +
        (df['Attendance_Rate'] * 0.30) +
        (df['Interactive_Sessions_Percent'] * 0.20) +
        (df['Tech_Integration_Score'] / 10 * 100 * 0.10)
    ).round(2)

    df['Stress_Score'] = (
        ((10 - df['Teacher_Evaluation_Score']) / 10 * 100 * 0.40) +
        ((100 - df['Student_Avg_Score']) / 100 * 100 * 0.25) +
        ((100 - df['Attendance_Rate']) / 100 * 100 * 0.15) +
        ((5 - df['Student_Feedback_Rating']) / 5 * 100 * 0.10) +
        (df['Research_Publications'] / df['Research_Publications'].max() * 100 * 0.10)
    ).round(2)

    df['Enjoyability_Index'] = (
        (df['Interactive_Sessions_Percent'] * 0.40) +
        (df['Student_Feedback_Rating'] / 5 * 100 * 0.35) +
        (df['Course_Completion_Rate'] * 0.25)
    ).round(2)

    df['Burnout_Risk'] = df['Stress_Score'].apply(
        lambda s: '🔴 High Risk' if s >= 60 else '🟡 Medium Risk' if s >= 40 else '🟢 Low Risk'
    )
    return df


df = load_data()

# ════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎓 Teaching Quality")
    st.markdown("**CEMP Analytics Platform**")
    st.markdown("---")

    st.markdown("### 📌 Navigation")
    st.markdown("""
    - 🏠 **Home** ← You are here
    - 📊 **EDA** — Exploratory Analysis
    - 🔥 **Heatmap** — Correlations
    - 🧠 **Mental Health** — Stress & Burnout
    - 🤖 **ML Results** — Model Comparison
    - 🎯 **Predict** — Quality Predictor
    """)
    st.markdown("---")

    # Quick filters
    st.markdown("### 🔽 Quick Filter")
    sem_filter = st.selectbox("Semester", ["All"] + sorted(df['Semester'].unique().tolist()))
    qual_filter = st.selectbox("Quality", ["All"] + sorted(df['Teaching_Quality'].unique().tolist()))

    if sem_filter != "All":
        df = df[df['Semester'] == sem_filter]
    if qual_filter != "All":
        df = df[df['Teaching_Quality'] == qual_filter]

    st.markdown(f"**Showing:** `{len(df)}` records")
    st.markdown("---")
    st.markdown("*Built with Python + Streamlit*")


# ════════════════════════════════════════
# HERO SECTION
# ════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding: 40px 0 20px'>
    <div style='font-size:56px'>🎓</div>
    <h1 style='font-size:42px; font-weight:800; color:#e2e4ef; margin:10px 0 6px;
               background: linear-gradient(135deg, #00f5a0, #0ea5e9, #a855f7);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
        Teaching Quality Analytics
    </h1>
    <p style='color:#6b7290; font-size:16px; margin:0'>
        CEMP Dataset · 1000 Records · ML-Powered Insights
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ════════════════════════════════════════
# KPI METRICS
# ════════════════════════════════════════
st.markdown("### 📊 Overview Metrics")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("📋 Total Records", f"{len(df):,}")
with col2:
    exc = len(df[df['Teaching_Quality'] == 'Excellent'])
    st.metric("🏆 Excellent", exc, f"{exc/len(df)*100:.1f}%" if len(df) else "0%")
with col3:
    good = len(df[df['Teaching_Quality'] == 'Good'])
    st.metric("✅ Good", good, f"{good/len(df)*100:.1f}%" if len(df) else "0%")
with col4:
    avg = len(df[df['Teaching_Quality'] == 'Average'])
    st.metric("⚠️ Average", avg, f"{avg/len(df)*100:.1f}%" if len(df) else "0%")
with col5:
    high_risk = len(df[df['Burnout_Risk'] == '🔴 High Risk'])
    st.metric("🔴 High Burnout Risk", high_risk)

st.markdown("---")

# ════════════════════════════════════════
# STATS ROW
# ════════════════════════════════════════
st.markdown("### 📈 Key Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 🎯 Performance")
    st.metric("Avg Student Score",     f"{df['Student_Avg_Score'].mean():.1f}")
    st.metric("Avg Eval Score",        f"{df['Teacher_Evaluation_Score'].mean():.2f} / 10")
    st.metric("Avg Performance Score", f"{df['Performance_Score'].mean():.1f}")

with col2:
    st.markdown("#### 📅 Engagement")
    st.metric("Avg Attendance Rate",      f"{df['Attendance_Rate'].mean():.1f}%")
    st.metric("Avg Interactive Sessions", f"{df['Interactive_Sessions_Percent'].mean():.1f}%")
    st.metric("Avg Course Completion",    f"{df['Course_Completion_Rate'].mean():.1f}%")

with col3:
    st.markdown("#### 🧠 Wellbeing")
    st.metric("Avg Stress Score",      f"{df['Stress_Score'].mean():.1f} / 100")
    st.metric("Avg Enjoyability",      f"{df['Enjoyability_Index'].mean():.1f} / 100")
    st.metric("Avg Tech Integration",  f"{df['Tech_Integration_Score'].mean():.2f} / 10")

st.markdown("---")

# ════════════════════════════════════════
# SEMESTER BREAKDOWN
# ════════════════════════════════════════
st.markdown("### 📆 Semester Breakdown")

sem_stats = df.groupby('Semester').agg(
    Records        = ('Teacher_ID', 'count'),
    Avg_Score      = ('Student_Avg_Score', 'mean'),
    Avg_Attendance = ('Attendance_Rate', 'mean'),
    Avg_Eval       = ('Teacher_Evaluation_Score', 'mean'),
    Avg_Stress     = ('Stress_Score', 'mean'),
    Excellent_Count= ('Teaching_Quality', lambda x: (x == 'Excellent').sum()),
).round(2).reset_index()

st.dataframe(
    sem_stats,
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# ════════════════════════════════════════
# RAW DATA PREVIEW
# ════════════════════════════════════════
st.markdown("### 🗂️ Raw Data Preview")
st.dataframe(df.head(50), use_container_width=True, hide_index=True)

st.markdown("---")

# ════════════════════════════════════════
# EXTRA STYLING
# ════════════════════════════════════════
st.markdown("""
<style>
/* Sidebar always visible */
[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    min-width: 260px !important;
    background-color: #0f1117 !important;
    border-right: 1px solid #1e2230 !important;
}

/* Hide sidebar toggle button */
[data-testid="collapsedControl"] {
    display: none !important;
}

/* Font fix */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"],
.stMarkdown, h1, h2, h3, p {
    font-family: 'Syne', sans-serif !important;
}
</style>
""", unsafe_allow_html=True)