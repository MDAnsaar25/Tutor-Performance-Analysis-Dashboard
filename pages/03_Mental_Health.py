# ════════════════════════════════════════════════════════════
# pages/03_Mental_Health.py — Stress & Burnout Dashboard
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Mental Health", page_icon="🧠", layout="wide")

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

@st.cache_data
def load_data():
    df = pd.read_csv('Teaching_Quality_Evaluation_CEMP.csv')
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

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 🧠 Mental Health Filters")
    sem = st.multiselect("Semester", df['Semester'].unique(), default=list(df['Semester'].unique()))
    risk = st.multiselect("Burnout Risk", ['🔴 High Risk', '🟡 Medium Risk', '🟢 Low Risk'],
                          default=['🔴 High Risk', '🟡 Medium Risk', '🟢 Low Risk'])
    stress_thresh = st.slider("Stress Score Threshold", 0, 100, 40)

filtered = df[df['Semester'].isin(sem) & df['Burnout_Risk'].isin(risk)]

# ── Header ──
st.markdown("# 🧠 Teacher Mental Health Dashboard")
st.markdown("**Monitoring Stress, Burnout Risk & Class Enjoyability**")
st.markdown("---")

# ── KPIs ──
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("😰 Avg Stress Score", f"{filtered['Stress_Score'].mean():.1f} / 100")
with col2:
    high = len(filtered[filtered['Burnout_Risk'] == '🔴 High Risk'])
    st.metric("🔴 High Burnout Risk", high, f"{high/len(filtered)*100:.1f}%")
with col3:
    med = len(filtered[filtered['Burnout_Risk'] == '🟡 Medium Risk'])
    st.metric("🟡 Medium Risk", med, f"{med/len(filtered)*100:.1f}%")
with col4:
    low = len(filtered[filtered['Burnout_Risk'] == '🟢 Low Risk'])
    st.metric("🟢 Low Risk", low, f"{low/len(filtered)*100:.1f}%")

st.markdown("---")

# ── Stress Distribution + Burnout Pie ──
st.markdown("### 📊 Stress & Burnout Overview")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(7, 4), facecolor='#161922')
    ax.set_facecolor('#161922')
    ax.hist(filtered['Stress_Score'], bins=30, color='#f43f5e',
            edgecolor='#08090d', alpha=0.85)
    ax.axvline(x=60, color='#ff0000', linestyle='--', label='High Risk (60+)')
    ax.axvline(x=40, color='#fbbf24', linestyle='--', label='Medium Risk (40+)')
    ax.axvline(x=stress_thresh, color='#00f5a0', linestyle='-',
               linewidth=2, label=f'Threshold ({stress_thresh})')
    ax.set_title('Stress Score Distribution', color='#e2e4ef', fontweight='bold')
    ax.set_xlabel('Stress Score', color='#6b7290')
    ax.set_ylabel('Count', color='#6b7290')
    ax.tick_params(colors='#6b7290')
    ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef', fontsize=9)
    for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(7, 4), facecolor='#161922')
    ax.set_facecolor('#161922')
    risk_counts = filtered['Burnout_Risk'].value_counts()
    colors_risk = {'🔴 High Risk': '#f43f5e', '🟡 Medium Risk': '#fbbf24', '🟢 Low Risk': '#00f5a0'}
    pie_colors  = [colors_risk[r] for r in risk_counts.index]
    wedges, texts, autotexts = ax.pie(
        risk_counts.values, labels=risk_counts.index,
        autopct='%1.1f%%', colors=pie_colors,
        startangle=90, wedgeprops={'edgecolor': '#08090d', 'linewidth': 2}
    )
    for t in texts: t.set_color('#e2e4ef')
    for at in autotexts: at.set_color('#08090d'); at.set_fontweight('bold')
    ax.set_title('Burnout Risk Distribution', color='#e2e4ef', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# ── Stress vs Enjoyability Scatter ──
st.markdown("### 🔵 Stress vs Enjoyability")
fig, ax = plt.subplots(figsize=(12, 5), facecolor='#161922')
ax.set_facecolor('#161922')

risk_colors = {'🔴 High Risk': '#f43f5e', '🟡 Medium Risk': '#fbbf24', '🟢 Low Risk': '#00f5a0'}
for risk_level, group in filtered.groupby('Burnout_Risk'):
    ax.scatter(group['Enjoyability_Index'], group['Stress_Score'],
               c=risk_colors[risk_level], label=risk_level,
               alpha=0.6, s=40, edgecolors='#08090d', linewidth=0.3)

ax.axhline(y=60, color='#f43f5e', linestyle='--', alpha=0.5)
ax.axhline(y=40, color='#fbbf24', linestyle='--', alpha=0.5)
ax.set_xlabel('Enjoyability Index', color='#6b7290')
ax.set_ylabel('Stress Score', color='#6b7290')
ax.set_title('Stress Score vs Class Enjoyability', color='#e2e4ef', fontweight='bold')
ax.tick_params(colors='#6b7290')
ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── Semester Stress Trend ──
st.markdown("### 📆 Semester-wise Stress Trend")
sem_stress = df.groupby('Semester').agg(
    Avg_Stress       = ('Stress_Score', 'mean'),
    Avg_Enjoyability = ('Enjoyability_Index', 'mean'),
    High_Risk_Count  = ('Burnout_Risk', lambda x: (x == '🔴 High Risk').sum())
).round(2).reset_index()

fig, ax = plt.subplots(figsize=(10, 4), facecolor='#161922')
ax.set_facecolor('#161922')
x = range(len(sem_stress))
ax.bar([i - 0.2 for i in x], sem_stress['Avg_Stress'],
       width=0.35, label='Avg Stress', color='#f43f5e', alpha=0.85,
       edgecolor='#08090d')
ax.bar([i + 0.2 for i in x], sem_stress['Avg_Enjoyability'],
       width=0.35, label='Avg Enjoyability', color='#00f5a0', alpha=0.85,
       edgecolor='#08090d')
ax.set_xticks(list(x))
ax.set_xticklabels(sem_stress['Semester'], color='#9ca3c0')
ax.set_ylabel('Score', color='#6b7290')
ax.set_title('Stress vs Enjoyability by Semester', color='#e2e4ef', fontweight='bold')
ax.tick_params(colors='#6b7290')
ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── High Risk Teachers Table ──
st.markdown("### 🚨 High Risk Teachers — Need Support!")
high_risk_df = filtered[filtered['Burnout_Risk'] == '🔴 High Risk'][[
    'Teacher_ID', 'Course_ID', 'Semester',
    'Stress_Score', 'Enjoyability_Index',
    'Teacher_Evaluation_Score', 'Student_Avg_Score', 'Burnout_Risk'
]].sort_values('Stress_Score', ascending=False)

if len(high_risk_df) > 0:
    st.dataframe(high_risk_df, use_container_width=True, hide_index=True)
    st.warning(f"⚠️ **{len(high_risk_df)} sessions** have High Burnout Risk — Intervention needed!")
else:
    st.success("✅ No High Risk teachers in selected filters!")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');


html, body, [class*="css"], 
.stMarkdown, .stMetric, 
.stSelectbox, .stDataFrame,
h1, h2, h3, h4, p {
    font-family: 'Syne', sans-serif !important;
}

/* Mono font — code, metrics values */
[data-testid="metric-container"] [data-testid="metric-value"],
code, pre {
    font-family: 'JetBrains Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)