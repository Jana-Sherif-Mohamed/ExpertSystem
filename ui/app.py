# Streamlit web application for heart disease risk prediction.
# Integrates both the Expert System and the Decision Tree model
# to provide a side-by-side risk assessment for a given patient.

import os
import sys
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# Add the rule-based system directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rule_based_system'))
from ExprtSystem import run_expert_system

# ── Page Configuration ────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    layout="wide"
)

# ── Custom CSS Styling ────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }

    .header-box {
        background: linear-gradient(135deg, #c1121f, #780000);
        padding: 30px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
    }

    .risk-card {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
        margin: 8px 0;
    }
    .high   { background:#ffd6d6; color:#780000; border:2px solid #c1121f; }
    .medium { background:#fff3cd; color:#7d5a00; border:2px solid #ffc107; }
    .low    { background:#d4edda; color:#155724; border:2px solid #28a745; }

    .rule-item {
        background: white;
        border-left: 4px solid #c1121f;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 14px;
        color: #333;
    }

    .stButton>button {
        background-color: #c1121f;
        color: white;
        border-radius: 10px;
        height: 3.2em;
        width: 100%;
        font-size: 17px;
        font-weight: bold;
        border: none;
        margin-top: 10px;
    }
    .stButton>button:hover { background-color: #780000; }

    .section-title {
        font-size: 20px;
        font-weight: 700;
        color: #c1121f;
        margin: 18px 0 10px;
        border-bottom: 2px solid #f0f0f0;
        padding-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Trained Decision Tree Model ─────────────────────────
model = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'ml_model', 'model.pkl'))

# ── Page Header ───────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>Heart Disease Risk Predictor</h1>
</div>
""", unsafe_allow_html=True)

# ── Patient Input Section ─────────────────────────────────────
st.markdown('<div class="section-title">Patient Data Input</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    age      = st.slider("Age",                    20,  80, 50)
    trestbps = st.slider("Resting Blood Pressure", 80, 200, 120, help="mmHg")

with col2:
    chol    = st.slider("Cholesterol (mg/dL)",     100, 400, 200)
    thalach = st.slider("Max Heart Rate",            70, 210, 150)

with col3:
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0, step=0.1)
    exang   = st.radio("Exercise Induced Angina", ["No", "Yes"],
                       help="Chest pain during exercise?")

# Encode categorical inputs into binary columns
cp_0    = 1; cp_1 = 0; cp_2 = 0
exang_0 = 1 if exang == "No"  else 0
exang_1 = 1 if exang == "Yes" else 0
slope_1 = 0; slope_2 = 0
ca_0    = 1; ca_1 = 0; ca_2 = 0; ca_3 = 0
thal_2  = 0; thal_3 = 1

predict_btn = st.button("Predict Risk")

# ── Prediction Logic ──────────────────────────────────────────
if predict_btn:

    # Helper to normalize raw values to [0, 1]
    def normalize(val, mn, mx):
        return (val - mn) / (mx - mn)

    age_n      = normalize(age,      20,  80)
    trestbps_n = normalize(trestbps, 80, 200)
    chol_n     = normalize(chol,    100, 400)
    thalach_n  = normalize(thalach,  70, 210)
    oldpeak_n  = normalize(oldpeak,   0,   6)

    # Run the Expert System with normalized inputs
    es_result = run_expert_system(
        age      = age_n,
        trestbps = trestbps_n,
        chol     = chol_n,
        thalach  = thalach_n,
        oldpeak  = oldpeak_n,
        exang_1  = bool(exang_1)
    )

    # Build input row for the Decision Tree (raw values, one-hot encoded)
    input_row = pd.DataFrame([{
        'age'         : age,
        'trestbps'    : trestbps,
        'thalach'     : thalach,
        'oldpeak'     : oldpeak,
        'sex_0'       : 0,
        'sex_1'       : 1,
        'cp_0'        : cp_0,
        'cp_1'        : cp_1,
        'cp_2'        : cp_2,
        'exang_0'     : exang_0,
        'exang_1'     : exang_1,
        'restecg_0.0' : 1,
        'restecg_1.0' : 0,
        'slope_1'     : slope_1,
        'slope_2'     : slope_2,
        'ca_0'        : ca_0,
        'ca_1'        : ca_1,
        'ca_2'        : ca_2,
        'ca_3'        : ca_3,
        'thal_2'      : thal_2,
        'thal_3'      : thal_3,
    }])

    # Get Decision Tree prediction and probability
    dt_pred  = model.predict(input_row)[0]
    dt_prob  = model.predict_proba(input_row)[0][1]
    dt_label = "High" if dt_pred == 1 else "Low"
    dt_pct   = round(dt_prob * 100, 1)

    # ── Display Results ───────────────────────────────────────
    st.markdown('<div class="section-title">Results & Comparison</div>', unsafe_allow_html=True)

    res_col1, res_col2 = st.columns(2)

    # Expert System result card
    with res_col1:
        st.markdown("**Expert System**")
        es_risk = es_result["final_risk"]
        css_cls = "high" if es_risk == "High" else ("medium" if es_risk == "Medium" else "low")
        st.markdown(f'<div class="risk-card {css_cls}">{es_risk} Risk</div>', unsafe_allow_html=True)

    # Decision Tree result card
    with res_col2:
        st.markdown("**Decision Tree**")
        dt_css = "high" if dt_label == "High" else "low"
        st.markdown(f'<div class="risk-card {dt_css}">{dt_label} Risk</div>', unsafe_allow_html=True)

    # Gauge chart showing the Decision Tree's disease probability
    fig_gauge = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = dt_pct,
        title = {"text": "Disease Probability (%)"},
        gauge = {
            "axis" : {"range": [0, 100]},
            "bar"  : {"color": "#c1121f"},
            "steps": [
                {"range": [0,   40],  "color": "#d4edda"},
                {"range": [40,  65],  "color": "#fff3cd"},
                {"range": [65, 100],  "color": "#ffd6d6"},
            ],
        }
    ))
    fig_gauge.update_layout(height=250, margin=dict(t=40, b=0, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Show how many rules fired per category in the Expert System
    counts = es_result["counts"]
    c1, c2, c3 = st.columns(3)
    c1.metric("High Risk Rules",   counts.get("High",   0))
    c2.metric("Medium Risk Rules", counts.get("Medium", 0))
    c3.metric("Low Risk Rules",    counts.get("Low",    0))