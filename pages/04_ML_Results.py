# ════════════════════════════════════════════════════════════
# pages/04_ML_Results.py — ML Model Comparison
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from xgboost import XGBClassifier

st.set_page_config(page_title="ML Results", page_icon="🤖", layout="wide")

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
def load_and_train():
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

    features = [
        'Student_Avg_Score', 'Teacher_Evaluation_Score', 'Attendance_Rate',
        'Student_Feedback_Rating', 'Course_Completion_Rate',
        'Interactive_Sessions_Percent', 'Assignments_On_Time_Percent',
        'Teaching_Experience_Years', 'Research_Publications',
        'Tech_Integration_Score', 'Stress_Score', 'Enjoyability_Index'
    ]

    X = df[features]
    y = df['Teaching_Quality']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    models = {
        'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree'       : DecisionTreeClassifier(random_state=42),
        'Random Forest'       : RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost'             : XGBClassifier(random_state=42, eval_metric='mlogloss'),
        'Gradient Boosting'   : GradientBoostingClassifier(random_state=42),
        'AdaBoost'            : AdaBoostClassifier(random_state=42),
        'SVM'                 : SVC(random_state=42, probability=True),
        'KNN'                 : KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes'         : GaussianNB(),
    }
    SCALED = ['Logistic Regression', 'SVM', 'KNN']
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    for name, model in models.items():
        Xtr = X_train_scaled if name in SCALED else X_train
        Xte = X_test_scaled  if name in SCALED else X_test
        if name == 'XGBoost':
            model.fit(Xtr, y_train_enc)
            y_pred = le.inverse_transform(model.predict(Xte))
            cv_sc  = cross_val_score(model, Xtr, y_train_enc, cv=cv, scoring='accuracy')
        else:
            model.fit(Xtr, y_train)
            y_pred = model.predict(Xte)
            cv_sc  = cross_val_score(model, Xtr, y_train, cv=cv, scoring='accuracy')

        results[name] = {
            'model'    : model,
            'accuracy' : accuracy_score(y_test, y_pred),
            'cv_score' : cv_sc.mean(),
            'y_pred'   : y_pred,
        }

    return results, y_test, features, scaler, le

# ── Header ──
st.markdown("# 🤖 ML Model Results")
st.markdown("**9 Models Trained & Compared · Target: Teaching Quality**")
st.markdown("---")

with st.spinner("🔄 Training all models... (first load takes ~30 sec)"):
    results, y_test, features, scaler, le = load_and_train()

# ── Best Model ──
best_name = max(results, key=lambda k: results[k]['cv_score'])
best      = results[best_name]

col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("🏆 Best Model",    best_name)
with col2: st.metric("📈 Test Accuracy", f"{best['accuracy']*100:.2f}%")
with col3: st.metric("📊 CV Score",      f"{best['cv_score']*100:.2f}%")
with col4: st.metric("🎯 Models Tested", len(results))

st.markdown("---")

# ── Model Comparison Table ──
st.markdown("### 📋 Model Comparison")
comp_df = pd.DataFrame([{
    'Model'        : name,
    'Test Accuracy': f"{v['accuracy']*100:.2f}%",
    'CV Score'     : f"{v['cv_score']*100:.2f}%",
    'Rank'         : '🏆 Best' if name == best_name else ''
} for name, v in sorted(results.items(), key=lambda x: x[1]['cv_score'], reverse=True)])

st.dataframe(comp_df, use_container_width=True, hide_index=True)
st.markdown("---")

# ── Charts ──
st.markdown("### 📊 Visual Comparison")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(8, 5), facecolor='#161922')
    ax.set_facecolor('#161922')
    names = list(results.keys())
    accs  = [results[n]['accuracy'] * 100 for n in names]
    cvs   = [results[n]['cv_score']  * 100 for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w/2, accs, w, label='Test Acc',
           color=['gold' if n == best_name else '#6c63ff' for n in names],
           edgecolor='#08090d', alpha=0.9)
    ax.bar(x + w/2, cvs, w, label='CV Score',
           color='#f43f5e', edgecolor='#08090d', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8, color='#9ca3c0')
    ax.set_ylabel('Accuracy (%)', color='#6b7290')
    ax.set_ylim(0, 115)
    ax.set_title('Model Accuracy Comparison', color='#e2e4ef', fontweight='bold')
    ax.tick_params(colors='#6b7290')
    ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
    for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
    for i, a in enumerate(accs):
        ax.text(i - w/2, a + 0.5, f'{a:.1f}',
                ha='center', fontsize=7, color='#e2e4ef', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(8, 5), facecolor='#161922')
    ax.set_facecolor('#161922')
    cm = confusion_matrix(y_test, best['y_pred'],
                          labels=['Excellent', 'Good', 'Average'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=['Excellent', 'Good', 'Average'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Confusion Matrix — {best_name}',
                 color='#e2e4ef', fontweight='bold')
    ax.tick_params(colors='#9ca3c0')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# ── Feature Importance ──
st.markdown("### 🌲 Feature Importance")
tree_models = ['Random Forest', 'XGBoost', 'Gradient Boosting']
fi_name     = best_name if best_name in tree_models else 'Random Forest'
fi_model    = results[fi_name]['model']

importance_df = pd.DataFrame({
    'Feature'   : features,
    'Importance': fi_model.feature_importances_
}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6), facecolor='#161922')
ax.set_facecolor('#161922')
fi_colors = ['#00f5a0' if v > 0.10 else '#0ea5e9' if v > 0.05 else '#6b7280'
             for v in importance_df['Importance']]
ax.barh(importance_df['Feature'], importance_df['Importance'],
        color=fi_colors, edgecolor='#08090d')
ax.axvline(x=0.10, color='gold',      linestyle='--', alpha=0.7, label='High (>0.10)')
ax.axvline(x=0.05, color='#0ea5e9',   linestyle='--', alpha=0.7, label='Medium (>0.05)')
ax.set_xlabel('Importance Score', color='#6b7290')
ax.set_title(f'Feature Importance — {fi_name}', color='#e2e4ef', fontweight='bold')
ax.tick_params(colors='#9ca3c0')
ax.legend(facecolor='#1e2230', labelcolor='#e2e4ef')
for spine in ax.spines.values(): spine.set_edgecolor('#1e2230')
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── Classification Report ──
st.markdown(f"### 📋 Classification Report — {best_name}")
report = classification_report(y_test, best['y_pred'], output_dict=True)
report_df = pd.DataFrame(report).transpose().round(3)
st.dataframe(report_df, use_container_width=True)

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