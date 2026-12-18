"""Streamlit monitoring dashboard for the local fraud-simulation API."""

import os
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


st.set_page_config(
    page_title="UPI Fraud Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp { background: #f4f7fb; }
    [data-testid="stMetric"] {
        background: #ffffff; padding: 18px; border: 1px solid #e6ebf2;
        border-radius: 12px; box-shadow: 0 2px 8px rgba(16, 36, 64, .04);
    }
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_json(base_url: str, endpoint: str) -> Any:
    response = requests.get(f"{base_url.rstrip('/')}{endpoint}", timeout=10)
    response.raise_for_status()
    return response.json()


def _format_currency(value: float | None) -> str:
    return f"₹{value:,.0f}" if value is not None else "—"


st.sidebar.title("🛡️ UPI Fraud Monitor")
api_url = st.sidebar.text_input(
    "API base URL",
    value=os.getenv("UPI_API_URL", "http://127.0.0.1:8000"),
)
st.sidebar.caption("Synthetic-data demonstration · no payment-rail integration")
refresh = st.sidebar.button("Refresh dashboard", use_container_width=True)
if refresh:
    st.rerun()

try:
    health = _get_json(api_url, "/health")
    stats = _get_json(api_url, "/stats")
    recent = _get_json(api_url, "/transactions?limit=250")
    alerts = _get_json(api_url, "/alerts?limit=100")
except requests.RequestException as error:
    st.error(f"Could not reach the fraud API at {api_url}: {error}")
    st.info("Start the API with `uvicorn api.main:app --reload` after training the model.")
    st.stop()

st.title("Real-Time UPI Fraud Monitoring")
st.caption("Risk analytics for synthetic transactions — recommendations are for demonstration only.")
if health["status"] != "ok":
    st.warning("The API is running, but no trained model is loaded. Prediction controls may be unavailable.")

total_transactions = stats["total_transactions"]
fraud_count = stats["fraudulent_transactions"]
fraud_rate = stats["fraud_detection_rate"]
st.subheader("Overview")
metric_columns = st.columns(5)
metric_columns[0].metric("Total transactions", f"{total_transactions:,}")
metric_columns[1].metric("Labeled fraudulent", f"{fraud_count:,}")
metric_columns[2].metric(
    "Fraud detection rate (validation recall)",
    f"{fraud_rate:.2%}" if fraud_rate is not None else "Train model to calculate",
    help="Recall on the held-out validation split at the configured approve threshold.",
)
metric_columns[3].metric(
    "Labeled suspicious amount",
    _format_currency(stats["total_suspicious_transaction_amount"]),
)
average_score = stats["average_risk_score"]
metric_columns[4].metric(
    "Average model risk score",
    f"{average_score:.1%}" if average_score is not None else "Awaiting predictions",
)

st.subheader("Fraud analytics")
left, right = st.columns(2)
with left:
    fraud_pie = pd.DataFrame(
        {
            "Class": ["Legitimate", "Fraud"],
            "Transactions": [total_transactions - fraud_count, fraud_count],
        }
    )
    st.plotly_chart(
        px.pie(fraud_pie, names="Class", values="Transactions", hole=0.58, title="Fraud vs legitimate"),
        use_container_width=True,
    )
with right:
    trends = pd.DataFrame(stats["fraud_trends"])
    if not trends.empty:
        trends["date"] = pd.to_datetime(trends["date"])
        st.plotly_chart(
            px.line(trends, x="date", y="fraud_count", title="Labeled fraud trend"),
            use_container_width=True,
        )
    else:
        st.info("No transaction history is available.")

category_column, provider_column = st.columns(2)
category_frame = pd.DataFrame(stats["fraud_by_category"])
provider_frame = pd.DataFrame(stats["fraud_by_provider"])
if not category_frame.empty:
    category_column.plotly_chart(
        px.bar(category_frame, x="category", y="fraud_count", title="Fraud by merchant category"),
        use_container_width=True,
    )
if not provider_frame.empty:
    provider_column.plotly_chart(
        px.bar(provider_frame, x="provider", y="fraud_count", title="Fraud by UPI provider"),
        use_container_width=True,
    )

amount_frame = pd.DataFrame(stats["amount_distribution"])
if not amount_frame.empty:
    st.plotly_chart(
        px.bar(
            amount_frame,
            x="amount_band",
            y="transaction_count",
            color="fraud_count",
            title="Transaction amount distribution",
            labels={"amount_band": "Amount", "transaction_count": "Transactions"},
        ),
        use_container_width=True,
    )

st.subheader("Live transaction monitoring")
recent_frame = pd.DataFrame(recent)
if not recent_frame.empty:
    display_columns = [
        column
        for column in (
            "transaction_id",
            "timestamp",
            "sender_id",
            "receiver_id",
            "amount",
            "merchant_category",
            "risk_probability",
            "risk_category",
            "recommended_action",
            "is_fraud",
        )
        if column in recent_frame.columns
    ]
    st.dataframe(
        recent_frame[display_columns],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No transactions have been loaded into the database yet.")

st.subheader("Suspicious transaction alerts")
alert_frame = pd.DataFrame(alerts)
if not alert_frame.empty:
    st.dataframe(
        alert_frame[
            [
                column
                for column in (
                    "transaction_id",
                    "timestamp",
                    "amount",
                    "risk_probability",
                    "risk_category",
                    "recommended_action",
                    "is_fraud",
                    "explanation",
                )
                if column in alert_frame.columns
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("There are no suspicious transactions in the current view.")

with st.expander("Score a simulated transaction"):
    with st.form("transaction_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            sender_id = st.text_input("Sender ID", value="demo_sender")
            receiver_id = st.text_input("Receiver ID", value="demo_receiver")
            amount = st.number_input("Amount (₹)", min_value=1.0, value=850.0, step=50.0)
            merchant = st.selectbox(
                "Merchant category",
                ["groceries", "food", "shopping", "utilities", "travel", "peer_to_peer"],
            )
        with col_b:
            provider = st.selectbox(
                "UPI provider", ["Provider_A", "Provider_B", "Provider_C", "Provider_D"]
            )
            device = st.text_input("Device ID", value="demo_device")
            sender_location = st.selectbox(
                "Sender location",
                ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"],
            )
            receiver_location = st.selectbox(
                "Receiver location",
                ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"],
            )
        with col_c:
            ip_address = st.text_input("IP address", value="198.51.100.10")
            distance = st.number_input("Sender-to-recipient distance (km)", min_value=0.0, value=10.0)
            new_device = st.checkbox("Unfamiliar device")
            new_receiver = st.checkbox("First-time recipient")
        submitted = st.form_submit_button("Evaluate simulated transaction")
    if submitted:
        if health["status"] != "ok":
            st.error("Train and load a model before scoring transactions.")
        else:
            payload = {
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "amount": amount,
                "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
                "merchant_category": merchant,
                "upi_provider": provider,
                "device_id": device,
                "sender_location": sender_location,
                "receiver_location": receiver_location,
                "ip_address": ip_address,
                "location_distance": distance,
                "is_new_device": new_device,
                "is_new_receiver": new_receiver,
            }
            try:
                response = requests.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=30)
                response.raise_for_status()
                prediction = response.json()
                st.metric("Estimated fraud probability", f"{prediction['fraud_probability']:.1%}")
                st.write(
                    f"**Risk:** {prediction['risk_category']}  \n"
                    f"**Recommendation:** {prediction['recommended_action']}"
                )
                st.caption(prediction["explanation_caveat"])
                st.dataframe(pd.DataFrame(prediction["explanation"]), hide_index=True)
            except requests.RequestException as error:
                st.error(f"Prediction request failed: {error}")
