# ════════════════════════════════════════════════════════════
# pages/01_EDA.py — Exploratory Data Analysis
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #08090d; }
[data-testid="stSidebar"] { background-color: #0f1117; border-right: 1px solid #1e2230; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="metric-container"] {
    background: #161922; border: 1px solid #1e2230; border-radius: 14px; padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Load Data ──
@st.cache_data
def load_data():
    csv_path = Path(__file__).parent.parent / "data" / "Teaching_Quality_Evaluation_CEMP.csv"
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
    return df

df = load_data()

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 📊 EDA Filters")
    sem = st.multiselect("Semester", df['Semester'].unique(), default=list(df['Semester'].unique()))
    qual = st.multiselect("Quality", df['Teaching_Quality'].unique(), default=list(df['Teaching_Quality'].unique()))

filtered = df[df['Semester'].isin(sem) & df['Teaching_Quality'].isin(qual)]

# ── Header ──
st.markdown("# 📊 Exploratory Data Analysis")
st.markdown(f"**Dataset:** {len(filtered)} records · {filtered['Teacher_ID'].nunique()} teachers · {filtered['Semester'].nunique()} semesters")
st.markdown("---")

# ── Basic Stats ──
st.markdown("### 📋 Basic Statistics")
numeric_cols = ['Student_Avg_Score', 'Teacher_Evaluation_Score', 'Attendance_Rate',
                'Student_Feedback_Rating', 'Course_Completion_Rate',
                'Interactive_Sessions_Percent', 'Assignments_On_Time_Percent',
                'Teaching_Experience_Years', 'Research_Publications',
                'Tech_Integration_Score', 'Performance_Score', 'Stress_Score']
st.dataframe(filtered[numeric_cols].describe().round(2), use_container_width=True)
st.markdown("---")

# ── Quality Distribution ──
st.markdown("### 🍩 Teaching Quality Distribution")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='#161922')
    ax.set_facecolor('#161922')
    counts = filtered['Teaching_Quality'].value_counts()
    colors = ['#00f5a0', '#0ea5e9', '#fb923c']
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90,
        wedgeprops={'edgecolor': '#08090d', 'linewidth': 2}
    )
    for text in texts: text.set_color('#e2e4ef')
    for autotext in autotexts: autotext.set_color('#08090d'); autotext.set_fontweight('bold')
    ax.set_title('Quality Distribution', color='#e2e4ef', fontweight='bold', pad=15)
    st.pyplot(fig)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='#161922')
    ax.set_facecolor('#161922')
    sem_qual = filtered.groupby(['Semester', 'Teaching_Quality']).size().unstack(fill_value=0)
    sem_qual.plot(kind='bar', ax=ax, color=['#fb923c', '#00f5a0', '#0ea5e9'],
                  edgecolor='#08090d', linewidth=0.5)
    ax.set_title('Quality by Semester', color='#e2e4ef', fontweight='bold')
    ax.set_facecolor('#161922')
    ax.tick_params(colors='#6b7290')
    ax.set_xlabel('Semester', color='#6b7290')
    ax.set_ylabel('Count', color='#6b7290')
    ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
    plt.xticks(rotation=30)
    for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# ── Performance Score Bar ──
st.markdown("### 🏆 Top 20 Teachers by Performance Score")
top20 = filtered.sort_values('Performance_Score', ascending=False).head(20)
bar_colors = ['gold' if s >= 85 else '#0ea5e9' if s >= 75 else '#fb923c'
              for s in top20['Performance_Score']]

fig, ax = plt.subplots(figsize=(14, 5), facecolor='#161922')
ax.set_facecolor('#161922')
bars = ax.bar(top20['Teacher_ID'], top20['Performance_Score'],
              color=bar_colors, edgecolor='#08090d', linewidth=0.5)
for bar, score in zip(bars, top20['Performance_Score']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{score:.1f}', ha='center', va='bottom', fontsize=8,
            color='#e2e4ef', fontweight='bold')
ax.axhline(y=85, color='gold',    linestyle='--', alpha=0.6, label='Top (85+)')
ax.axhline(y=75, color='#0ea5e9', linestyle='--', alpha=0.6, label='Good (75+)')
ax.set_title('Top 20 Teacher Performance Scores', color='#e2e4ef', fontweight='bold', pad=15)
ax.set_xlabel('Teacher ID', color='#6b7290')
ax.set_ylabel('Performance Score', color='#6b7290')
ax.tick_params(colors='#6b7290')
ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── Distribution Plots ──
st.markdown("### 📈 Feature Distributions")
selected_col = st.selectbox("Select Feature", numeric_cols)

fig, axes = plt.subplots(1, 2, figsize=(14, 4), facecolor='#161922')
for ax in axes: ax.set_facecolor('#161922')

# Histogram
axes[0].hist(filtered[selected_col].dropna(), bins=30,
             color='#6c63ff', edgecolor='#08090d', alpha=0.85)
axes[0].set_title(f'{selected_col} — Distribution', color='#e2e4ef', fontweight='bold')
axes[0].set_xlabel(selected_col, color='#6b7290')
axes[0].set_ylabel('Count', color='#6b7290')
axes[0].tick_params(colors='#6b7290')
for spine in axes[0].spines.values(): spine.set_edgecolor('#1e2230')

# Boxplot by Quality
qual_order = ['Excellent', 'Good', 'Average']
data_by_qual = [filtered[filtered['Teaching_Quality'] == q][selected_col].dropna()
                for q in qual_order]
bp = axes[1].boxplot(data_by_qual, labels=qual_order, patch_artist=True,
                     medianprops={'color': '#08090d', 'linewidth': 2})
colors_bp = ['#00f5a0', '#0ea5e9', '#fb923c']
for patch, color in zip(bp['boxes'], colors_bp):
    patch.set_facecolor(color); patch.set_alpha(0.7)
for whisker in bp['whiskers']: whisker.set_color('#6b7290')
for cap in bp['caps']: cap.set_color('#6b7290')
axes[1].set_title(f'{selected_col} — By Teaching Quality', color='#e2e4ef', fontweight='bold')
axes[1].set_xlabel('Teaching Quality', color='#6b7290')
axes[1].set_ylabel(selected_col, color='#6b7290')
axes[1].tick_params(colors='#6b7290')
for spine in axes[1].spines.values(): spine.set_edgecolor('#1e2230')

plt.tight_layout()
st.pyplot(fig)
plt.close()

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

/* Sidebar toggle button hide */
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