import streamlit as st

# Page config
st.set_page_config(
    page_title="EDA Correlation Dashboard",
    page_icon="📊",
    layout="wide"
)

# HTML file read பண்றோம்
with open("eda_correlation_dashboard.html", "r", encoding="utf-8") as f:
    html_content = f.read()

# Streamlit-ல render பண்றோம்
st.components.v1.html(html_content, height=3000, scrolling=True)