import json
import os
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL_PATH = os.path.join(ROOT, "models", "churn_pipeline.joblib")
META_PATH = os.path.join(ROOT, "models", "model_meta.json")

st.set_page_config(page_title="Subscription Churn Risk Scorer", layout="centered")
st.title("Subscription Churn Risk Scorer")
st.caption("Scores individual accounts with the trained HistGradientBoosting pipeline and checks whether retention outreach is ROI-positive.")

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run `python scripts/make_dataset.py` and `python src/train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
default_thr = 0.275
if os.path.exists(META_PATH):
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
        default_thr = float(meta["threshold_eval_test"]["optimal_threshold_oof"])

with st.sidebar:
    st.subheader("Retention Unit Economics")
    offer_cost = st.number_input("Offer + outreach cost ($)", min_value=5.0, max_value=300.0, value=40.0, step=5.0)
    save_rate = st.slider("Expected save rate on true churners", min_value=0.10, max_value=0.70, value=0.35, step=0.05)
    retained_ltv = st.number_input("Retained 6-month LTV ($)", min_value=100.0, max_value=2000.0, value=420.0, step=20.0)
    breakeven = offer_cost / (save_rate * retained_ltv)
    st.metric("Break-even probability", f"{breakeven:.1%}")
    st.caption(f"OOF validated threshold (default economics): {default_thr:.1%}")

col1, col2 = st.columns(2)
with col1:
    plan_tier = st.selectbox("Plan tier", ["Basic", "Standard", "Pro"], index=1)
    contract_type = st.selectbox("Contract type", ["Month-to-Month", "Annual", "Two-Year"], index=0)
    payment_method = st.selectbox("Payment method", ["Credit Card", "Auto-Debit", "Invoice", "UPI / Wallet"], index=0)
    acquisition_channel = st.selectbox("Acquisition channel", ["Organic", "Paid Search", "Referral", "Partner"], index=0)
    tenure_months = st.slider("Tenure (months)", 1, 60, 6)
    monthly_charges = st.number_input("Monthly charges ($)", min_value=15.0, max_value=250.0, value=79.0, step=5.0)
    features_used = st.slider("Distinct product features used", 1, 10, 4)

with col2:
    logins_prev_30d = st.number_input("Logins (prior 30 days)", min_value=0, max_value=100, value=18)
    logins_last_30d = st.number_input("Logins (last 30 days)", min_value=0, max_value=100, value=8)
    avg_session_min = st.number_input("Avg session duration (min)", min_value=1.0, max_value=90.0, value=12.0, step=1.0)
    days_since_last_login = st.slider("Days since last login", 0, 60, 16)
    support_tickets_90d = st.slider("Support tickets (last 90 days)", 0, 10, 2)
    failed_payments_6m = st.slider("Failed payments (last 6 months)", 0, 5, 1)
    nps_known = st.checkbox("NPS survey response available", value=True)
    nps_score = float(st.slider("Latest NPS score", 0, 10, 6)) if nps_known else None

record = pd.DataFrame([{
    "plan_tier": plan_tier,
    "contract_type": contract_type,
    "payment_method": payment_method,
    "acquisition_channel": acquisition_channel,
    "tenure_months": tenure_months,
    "monthly_charges": monthly_charges,
    "logins_prev_30d": logins_prev_30d,
    "logins_last_30d": logins_last_30d,
    "avg_session_min": avg_session_min,
    "features_used": features_used,
    "support_tickets_90d": support_tickets_90d,
    "days_since_last_login": days_since_last_login,
    "failed_payments_6m": failed_payments_6m,
    "nps_score": nps_score,
}])

prob = float(model.predict_proba(record)[0, 1])
expected_net_value = prob * save_rate * retained_ltv - offer_cost

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Churn probability", f"{prob:.1%}")
m2.metric("Expected net value of offer", f"${expected_net_value:,.2f}")
m3.metric("Recommendation", "Send offer" if prob >= breakeven else "Do not target")
