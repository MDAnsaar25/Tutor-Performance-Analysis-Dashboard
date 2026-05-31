# ════════════════════════════════════════════════════════════
# pages/05_Predict.py — Teaching Quality Predictor
# ════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Predict", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #08090d; }
[data-testid="stSidebar"] { background-color: #0f1117; border-right: 1px solid #1e2230; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="metric-container"] {
    background: #161922; border: 1px solid #1e2230; border-radius: 14px; padding: 16px;
}
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #a855f7);
    color: white; border: none; border-radius: 10px;
    font-weight: 700; font-size: 16px;
    padding: 14px 32px; width: 100%;
    transition: all 0.2s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px #6c63ff44;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ──
@st.cache_resource
def load_model():
    if os.path.exists('models/best_model.pkl'):
        model   = joblib.load('models/best_model.pkl')
        scaler  = joblib.load('models/scaler.pkl')
        le      = joblib.load('models/label_encoder.pkl')
        return model, scaler, le
    return None, None, None

model, scaler, le = load_model()

# ── Header ──
st.markdown("# 🎯 Teaching Quality Predictor")
st.markdown("**Enter teacher data below to predict Teaching Quality!**")
st.markdown("---")

if model is None:
    st.error("⚠️ Model not found! Please run `07_ml_pipeline.py` first to generate `models/best_model.pkl`")
    st.stop()

st.success("✅ Model loaded successfully!")
st.markdown("---")

# ════════════════════════════════════════
# INPUT FORM
# ════════════════════════════════════════
st.markdown("### 📝 Enter Teacher Data")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 📊 Academic Performance")
    student_avg_score     = st.slider("Student Avg Score",          0.0, 100.0, 75.0, 0.1)
    teacher_eval_score    = st.slider("Teacher Evaluation Score",    0.0,  10.0,  7.5, 0.1)
    student_feedback      = st.slider("Student Feedback Rating",     1.0,   5.0,  4.0, 0.1)
    attendance_rate       = st.slider("Attendance Rate (%)",         0.0, 100.0, 85.0, 0.1)

with col2:
    st.markdown("#### 📅 Engagement Metrics")
    course_completion     = st.slider("Course Completion Rate (%)",  0.0, 100.0, 90.0, 0.1)
    interactive_sessions  = st.slider("Interactive Sessions (%)",    0.0, 100.0, 70.0, 0.1)
    assignments_on_time   = st.slider("Assignments On Time (%)",     0.0, 100.0, 85.0, 0.1)
    tech_integration      = st.slider("Tech Integration Score",      0.0,  10.0,  7.0, 0.1)

with col3:
    st.markdown("#### 👤 Teacher Profile")
    experience_years      = st.number_input("Teaching Experience (Years)", 0, 40, 5)
    research_pubs         = st.number_input("Research Publications",       0, 20, 2)

    st.markdown("---")
    st.markdown("#### 🧮 Auto-Calculated")

    # Stress Score
    stress = (
        ((10 - teacher_eval_score) / 10 * 100 * 0.40) +
        ((100 - student_avg_score) / 100 * 100 * 0.25) +
        ((100 - attendance_rate)   / 100 * 100 * 0.15) +
        ((5 - student_feedback)    / 5   * 100 * 0.10) +
        (research_pubs / 10        * 100 * 0.10)
    )
    enjoyability = (
        (interactive_sessions * 0.40) +
        (student_feedback / 5 * 100 * 0.35) +
        (course_completion * 0.25)
    )

    burnout = '🔴 High Risk' if stress >= 60 else '🟡 Medium Risk' if stress >= 40 else '🟢 Low Risk'

    st.metric("Stress Score",      f"{stress:.1f} / 100")
    st.metric("Enjoyability Index",f"{enjoyability:.1f} / 100")
    st.metric("Burnout Risk",      burnout)

st.markdown("---")

# ════════════════════════════════════════
# PREDICT BUTTON
# ════════════════════════════════════════
if st.button("🎯 Predict Teaching Quality"):

    input_data = np.array([[
        student_avg_score, teacher_eval_score, attendance_rate,
        student_feedback, course_completion, interactive_sessions,
        assignments_on_time, experience_years, research_pubs,
        tech_integration, stress, enjoyability
    ]])

    # Scale if needed (check if model is Logistic/SVM/KNN)
    try:
        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        proba        = model.predict_proba(input_scaled)[0]
    except:
        prediction   = model.predict(input_data)[0]
        proba        = model.predict_proba(input_data)[0]

    # ── Result Display ──
    st.markdown("---")
    st.markdown("### 🏆 Prediction Result")

    qual_emoji = {'Excellent': '🌟', 'Good': '✅', 'Average': '⚠️'}
    qual_color = {'Excellent': '#00f5a0', 'Good': '#0ea5e9', 'Average': '#fb923c'}

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        <div style='
            background: #161922;
            border: 2px solid {qual_color.get(prediction, "#6b7290")};
            border-radius: 20px;
            padding: 30px;
            text-align: center;
        '>
            <div style='font-size: 64px'>{qual_emoji.get(prediction, "❓")}</div>
            <div style='font-size: 28px; font-weight: 800;
                        color: {qual_color.get(prediction, "#e2e4ef")};
                        margin: 10px 0'>
                {prediction}
            </div>
            <div style='color: #6b7290; font-size: 13px'>
                Predicted Teaching Quality
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("#### 📊 Confidence Scores")
        try:
            classes = model.classes_
        except:
            classes = le.classes_

        for cls, prob in zip(classes, proba):
            color = qual_color.get(cls, '#6b7290')
            st.markdown(f"""
            <div style='margin-bottom: 10px'>
                <div style='display:flex; justify-content:space-between;
                            color:#e2e4ef; margin-bottom:4px'>
                    <span>{qual_emoji.get(cls, '')} {cls}</span>
                    <span style='color:{color}; font-weight:700'>{prob*100:.1f}%</span>
                </div>
                <div style='background:#1e2230; border-radius:4px; height:8px'>
                    <div style='background:{color}; width:{prob*100:.1f}%;
                                height:8px; border-radius:4px;'></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Mental Health Alert ──
        if burnout == '🔴 High Risk':
            st.error(f"🚨 **High Burnout Risk Detected!** Stress Score: {stress:.1f}/100\n\n"
                     "**Recommendation:** Reduce workload, peer support, counseling session suggested.")
        elif burnout == '🟡 Medium Risk':
            st.warning(f"⚠️ **Medium Burnout Risk.** Stress Score: {stress:.1f}/100\n\n"
                       "**Recommendation:** Monitor workload & encourage interactive teaching methods.")
        else:
            st.success(f"✅ **Low Burnout Risk!** Stress Score: {stress:.1f}/100\n\n"
                       "**Keep it up!** Great work-life balance.")

st.markdown("---")

# ── Sample Data ──
with st.expander("📌 Try Sample Data"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🌟 Excellent Teacher**")
        st.code("""
Student Score: 92
Eval Score: 9.5
Attendance: 95%
Feedback: 4.8
Interactive: 85%
Tech Score: 9.0
        """)
    with col2:
        st.markdown("**✅ Good Teacher**")
        st.code("""
Student Score: 76
Eval Score: 7.5
Attendance: 84%
Feedback: 4.0
Interactive: 70%
Tech Score: 7.0
        """)
    with col3:
        st.markdown("**⚠️ Average Teacher**")
        st.code("""
Student Score: 61
Eval Score: 5.5
Attendance: 75%
Feedback: 3.5
Interactive: 55%
Tech Score: 5.0
        """)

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