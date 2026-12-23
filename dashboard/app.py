"""Streamlit dashboard for the FraudGuard scoring API.

A thin client over the FastAPI service (fraudguard.serving.app): lets a
user fill in a PaySim-style transaction, POST it to /score, and see the
GNN's fraud probability plus graph-context (known accounts, dest type).
Talks to the API over HTTP rather than importing FraudScorer directly,
so this stays deployable as a separate service pointed at any API URL.

Run locally (with the API already running on :8000):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.environ.get("FRAUDGUARD_API_URL", "http://localhost:8000")
STYLE = Path(__file__).with_name("style.css")
TXN_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

PRESETS = {
    "Fraud-like TRANSFER": {
        "step": 10,
        "type": "TRANSFER",
        "amount": 850_000.0,
        "nameOrig": "C000000001",
        "oldbalanceOrg": 850_000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C000000002",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
    "Benign PAYMENT": {
        "step": 10,
        "type": "PAYMENT",
        "amount": 1_500.0,
        "nameOrig": "C000000003",
        "oldbalanceOrg": 40_000.0,
        "newbalanceOrig": 38_500.0,
        "nameDest": "M000000004",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
}

st.set_page_config(page_title="FraudGuard", page_icon="\U0001f6e1\ufe0f", layout="wide")
st.html(STYLE)

if "history" not in st.session_state:
    st.session_state.history = []
if "preset" not in st.session_state:
    st.session_state.preset = "Benign PAYMENT"


def choose_preset(name: str) -> None:
    st.session_state.preset = name


def show_service_status() -> None:
    with st.container(key="service"):
        try:
            health = httpx.get(f"{API_URL}/health", timeout=5.0).json()
        except httpx.HTTPError as exc:
            st.error(f"Service unreachable at {API_URL}: {exc}")
            return
        status, metric = st.columns(2, vertical_alignment="center")
        status.success(f"Service up at {API_URL.split('//')[-1]}")
        metric.metric("Deployed val PR-AUC", f"{health['val_pr_auc']:.4f}")


def transaction_form() -> dict | None:
    """Render the form; return the /score payload once submitted."""
    preset = PRESETS[st.session_state.preset]
    with st.form("score_form"):
        a, b, c = st.columns(3)
        step = a.number_input("Step (hour)", min_value=1, value=preset["step"])
        txn_type = b.selectbox("Type", TXN_TYPES, index=TXN_TYPES.index(preset["type"]))
        amount = c.number_input("Amount", min_value=0.0, value=preset["amount"])

        a, b, c = st.columns(3)
        name_orig = a.text_input("Sender (C...)", value=preset["nameOrig"])
        old_bal_orig = b.number_input("Sender balance before", value=preset["oldbalanceOrg"])
        new_bal_orig = c.number_input("Sender balance after", value=preset["newbalanceOrig"])

        a, b, c = st.columns(3)
        name_dest = a.text_input("Receiver (C... or M...)", value=preset["nameDest"])
        old_bal_dest = b.number_input("Receiver balance before", value=preset["oldbalanceDest"])
        new_bal_dest = c.number_input("Receiver balance after", value=preset["newbalanceDest"])

        if not st.form_submit_button("Score transaction", type="primary", width="stretch"):
            return None
    return {
        "step": int(step),
        "type": txn_type,
        "amount": amount,
        "nameOrig": name_orig,
        "oldbalanceOrg": old_bal_orig,
        "newbalanceOrig": new_bal_orig,
        "nameDest": name_dest,
        "oldbalanceDest": old_bal_dest,
        "newbalanceDest": new_bal_dest,
    }


def request_score(payload: dict) -> dict | None:
    try:
        resp = httpx.post(f"{API_URL}/score", json=payload, timeout=15.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"Rejected ({exc.response.status_code}): {exc.response.json().get('detail')}")
    except httpx.HTTPError as exc:
        st.error(f"Request failed: {exc}")
    return None


def show_verdict(payload: dict | None, result: dict | None) -> None:
    if not result:
        with st.container(key="verdict_idle"):
            st.html(
                '<p class="verdict-context">No transaction scored yet</p>'
                '<div class="verdict-word">Ready</div>'
            )
        return

    prob = result["fraud_probability"]
    verdict = "FRAUD" if prob >= 0.5 else "legitimate"
    word_class = "verdict-word" if verdict == "FRAUD" else "verdict-word long"
    with st.container(key=f"verdict_{verdict.lower()}"):
        st.html(
            f'<p class="verdict-context">{payload["type"]} of {payload["amount"]:,.2f}</p>'
            f'<div class="{word_class}">{verdict.capitalize()}</div>'
        )
        with st.container(key="probability"):
            st.metric("Fraud probability", f"{prob:.4f}", delta=verdict, delta_color="inverse")
            st.html(f'<div class="verdict-bar"><i style="width:{prob:.2%}"></i></div>')
            sender, receiver, receiver_type = st.columns(3)
            sender.metric("Known sender", "yes" if result["known_orig"] else "new")
            receiver.metric("Known receiver", "yes" if result["known_dest"] else "new")
            receiver_type.metric("Receiver type", result["dest_node_type"])


with st.container(key="page"):
    left, right = st.columns([5, 7])

with left, st.container(key="panel"):
    st.title("FraudGuard")
    st.caption(
        "Fraud scoring with a graph attention network over the PaySim transaction graph. Pick an "
        "example, change the numbers and score it. Demo on simulated data, not for real payments."
    )
    show_service_status()

    for col, name in zip(st.columns(len(PRESETS)), PRESETS):
        col.button(
            name,
            type="primary" if name == st.session_state.preset else "secondary",
            on_click=choose_preset,
            args=(name,),
            width="stretch",
        )

    payload = transaction_form()
    result = request_score(payload) if payload else None
    if result:
        prob = result["fraud_probability"]
        st.session_state.history.insert(
            0,
            {
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "type": payload["type"],
                "amount": payload["amount"],
                "fraud_probability": prob,
                "verdict": "FRAUD" if prob >= 0.5 else "legitimate",
            },
        )

    if st.session_state.history:
        st.subheader("Session history")
        st.dataframe(
            st.session_state.history,
            width="stretch",
            hide_index=True,
            column_config={
                "time": "Time (UTC)",
                "type": "Type",
                "amount": st.column_config.NumberColumn("Amount", format="localized"),
                "fraud_probability": st.column_config.NumberColumn("Probability", format="%.4f"),
                "verdict": "Verdict",
            },
        )

with right:
    show_verdict(payload, result)
