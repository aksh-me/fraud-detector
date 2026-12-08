"""Streamlit demo: type a transaction, get a fraud risk score and the reasons behind it.

Run with:  streamlit run app.py
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# The code lives in src/fraud; Streamlit runs this file directly, so tell Python where to find it.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from fraud.predict import PRESETS, load_model, load_ranges, predict_one  # noqa: E402

MODELS_DIR = os.environ.get("FRAUD_MODELS_DIR", str(Path(__file__).parent / "models"))


@st.cache_resource
def get_model(models_dir: str):
    return (*load_model(Path(models_dir)), load_ranges(Path(models_dir)))


def use_preset(name: str, categories: list[str]) -> None:
    preset = PRESETS[name]
    st.session_state.amount = preset["amount"]
    st.session_state.date = preset["when"].date()
    st.session_state.time = preset["when"].time()
    st.session_state.age = preset["age"]
    st.session_state.distance_km = preset["distance_km"]
    st.session_state.usual_amount = preset["usual_amount"]
    st.session_state.txns_last_24h = preset["txns_last_24h"]
    if preset["category"] in categories:
        st.session_state.category = preset["category"]


st.set_page_config(page_title="Fraud Detector", page_icon="🔎")
st.title("🔎 Credit-card fraud detector")
st.caption(
    "Demo only: the model was trained on synthetic (made-up) transactions. "
    "It scores how risky a purchase looks and explains why."
)

try:
    model, threshold, ranges = get_model(MODELS_DIR)
except FileNotFoundError:
    st.error(f"No trained model found in `{MODELS_DIR}`. Run `python -m fraud.train` first.")
    st.stop()

categories = list(model.named_steps["prep"].named_transformers_["cat"].categories_[0])
if "amount" not in st.session_state:
    use_preset("Typical purchase", categories)

st.write("Try an example:")
left, right = st.columns(2)
for column, name in zip((left, right), PRESETS):
    column.button(name, key=f"preset_{name}", on_click=use_preset, args=(name, categories))

with st.form("transaction"):
    st.number_input("Amount ($)", min_value=0.0, step=1.0, key="amount")
    st.selectbox("Merchant category", categories, key="category")
    date_col, time_col = st.columns(2)
    date_col.date_input("Date", key="date")
    time_col.time_input("Time", key="time")
    st.number_input("Customer age", min_value=18, max_value=100, step=1, key="age")
    st.number_input("Distance from customer's home (km)", min_value=0.0, step=1.0, key="distance_km")
    st.number_input(
        "Customer's usual purchase amount ($)", min_value=0.01, step=1.0, key="usual_amount"
    )
    st.number_input(
        "Purchases on this card in the last 24 hours", min_value=0, step=1, key="txns_last_24h"
    )
    submitted = st.form_submit_button("Score this transaction")

if submitted:
    inputs = {
        "amount": st.session_state.amount,
        "category": st.session_state.category,
        "when": datetime.combine(st.session_state.date, st.session_state.time),
        "age": st.session_state.age,
        "distance_km": st.session_state.distance_km,
        "usual_amount": st.session_state.usual_amount,
        "txns_last_24h": st.session_state.txns_last_24h,
    }
    try:
        result = predict_one(model, threshold, inputs, ranges)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    st.metric("Fraud risk", f"{result['score']:.1%}")
    if result["flagged"]:
        st.error("🚩 Would be flagged for review (in the riskiest 1% of transactions).")
    else:
        st.success("✅ Not flagged.")
    for warning in result["warnings"]:
        st.warning(f"⚠️ {warning}")
    st.subheader("What moved this score most")
    for reason in result["reasons"]:
        st.markdown(f"- {reason}")
