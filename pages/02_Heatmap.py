# ════════════════════════════════════════════════════════════
# pages/02_Heatmap.py — Correlation Heatmap
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Heatmap", page_icon="🔥", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #08090d; }
[data-testid="stSidebar"] { background-color: #0f1117; border-right: 1px solid #1e2230; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv('Teaching_Quality_Evaluation_CEMP.csv')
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
    df['Quality_Encoded'] = df['Teaching_Quality'].map(
        {'Excellent': 3, 'Good': 2, 'Average': 1}
    )
    return df

df = load_data()

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 🔥 Heatmap Options")
    include_stress = st.checkbox("Include Stress Score", value=True)
    include_enjoy  = st.checkbox("Include Enjoyability Index", value=True)
    cmap_option    = st.selectbox("Color Map", ['coolwarm', 'RdBu_r', 'viridis', 'plasma'])

# ── Header ──
st.markdown("# 🔥 Correlation Heatmap")
st.markdown("**Target:** `Teaching_Quality` (Encoded: Excellent=3, Good=2, Average=1)")
st.markdown("---")

# ── Feature Selection ──
base_cols = [
    'Student_Avg_Score', 'Teacher_Evaluation_Score', 'Attendance_Rate',
    'Student_Feedback_Rating', 'Course_Completion_Rate',
    'Interactive_Sessions_Percent', 'Assignments_On_Time_Percent',
    'Teaching_Experience_Years', 'Research_Publications',
    'Tech_Integration_Score'
]
if include_stress:  base_cols.append('Stress_Score')
if include_enjoy:   base_cols.append('Enjoyability_Index')
base_cols.append('Quality_Encoded')

corr_matrix = df[base_cols].corr()

# ── Full Heatmap ──
st.markdown("### 🗺️ Full Correlation Matrix")
fig, ax = plt.subplots(figsize=(14, 10), facecolor='#161922')
ax.set_facecolor('#161922')

mask = np.zeros_like(corr_matrix, dtype=bool)  # No mask — show full matrix

sns.heatmap(
    corr_matrix,
    annot=True, fmt='.2f',
    cmap=cmap_option,
    center=0,
    linewidths=0.5,
    linecolor='#08090d',
    annot_kws={'size': 9, 'color': '#e2e4ef'},
    square=True,
    ax=ax,
    cbar_kws={'shrink': 0.8}
)
ax.set_title('Feature Correlation Matrix — Teaching Quality Target',
             color='#e2e4ef', fontweight='bold', pad=20, fontsize=14)
ax.tick_params(colors='#9ca3c0', labelsize=9)
plt.xticks(rotation=45, ha='right', color='#9ca3c0')
plt.yticks(rotation=0, color='#9ca3c0')
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── Correlation with Quality ──
st.markdown("### 🎯 Correlation with Teaching Quality")
quality_corr = corr_matrix['Quality_Encoded'].drop('Quality_Encoded').sort_values(ascending=False)

col1, col2 = st.columns([2, 1])

with col1:
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#161922')
    ax.set_facecolor('#161922')
    colors = ['#00f5a0' if v > 0.2 else '#0ea5e9' if v > 0.1 else
              '#f43f5e' if v < -0.1 else '#6b7290'
              for v in quality_corr.values]
    bars = ax.barh(quality_corr.index, quality_corr.values,
                   color=colors, edgecolor='#08090d', linewidth=0.5)
    ax.axvline(x=0, color='#6b7290', linewidth=1)
    ax.axvline(x=0.2,  color='#00f5a0', linestyle='--', alpha=0.5, label='Strong +')
    ax.axvline(x=-0.1, color='#f43f5e', linestyle='--', alpha=0.5, label='Negative')
    for bar, val in zip(bars, quality_corr.values):
        ax.text(val + 0.005 if val >= 0 else val - 0.005,
                bar.get_y() + bar.get_height()/2,
                f'{val:+.3f}', va='center',
                ha='left' if val >= 0 else 'right',
                color='#e2e4ef', fontsize=9, fontweight='bold')
    ax.set_title('Feature Correlation with Teaching Quality',
                 color='#e2e4ef', fontweight='bold')
    ax.set_xlabel('Pearson r', color='#6b7290')
    ax.tick_params(colors='#9ca3c0')
    ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef', fontsize=9)
    for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    st.markdown("#### 📊 Correlation Table")
    corr_df = pd.DataFrame({
        'Feature': quality_corr.index,
        'r Score': quality_corr.values.round(3),
        'Strength': ['🟢 Strong' if abs(v) > 0.2 else
                     '🟡 Moderate' if abs(v) > 0.1 else
                     '⚪ Weak' for v in quality_corr.values]
    })
    st.dataframe(corr_df, use_container_width=True, hide_index=True)

st.markdown("---")

# ── Insights ──
st.markdown("### 💡 Key Insights")
col1, col2, col3 = st.columns(3)

with col1:
    st.success(f"**🥇 Top Predictor**\n\n`Student_Avg_Score` — r = {quality_corr['Student_Avg_Score']:+.3f}\n\nHighest correlation with Teaching Quality!")

with col2:
    st.info(f"**📊 Eval Score**\n\n`Teacher_Evaluation_Score` — r = {quality_corr['Teacher_Evaluation_Score']:+.3f}\n\nStrong predictor of teaching quality.")

with col3:
    st.warning(f"**📚 Research**\n\n`Research_Publications` — r = {quality_corr['Research_Publications']:+.3f}\n\nMore research = slightly lower quality!")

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

/* Sidebar toggle button hide பண்றோம் */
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