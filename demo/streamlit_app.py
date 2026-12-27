"""Streamlit demo: pick or edit a made-up transaction and score it with the FastAPI service.

Two ways to run (from the repo root):
  * One process (used on Streamlit Community Cloud): the page runs the FastAPI app in-process.
        .venv\\Scripts\\streamlit run demo/streamlit_app.py
  * Two processes (used in Docker): set API_URL and the page calls the API over HTTP.
        .venv\\Scripts\\uvicorn app.main:app --port 8000
        $env:API_URL="http://127.0.0.1:8000"; .venv\\Scripts\\streamlit run demo/streamlit_app.py
"""
import json
import os
import sys
from pathlib import Path

import requests
import streamlit as st

# Let `import app` and `import src` work when Streamlit runs this file from demo/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

API_URL = (os.environ.get("API_URL") or "").rstrip("/")  # empty = run the API in-process
REPO_URL = "https://github.com/SaloniShahi336/Fraud_Detection"

st.set_page_config(page_title="Fraud Risk Scoring Demo", page_icon="🛡️", layout="wide")

# Field help text. The dataset masks the real meaning of C, D, M and V columns,
# so the descriptions stay at the level the dataset documentation gives.
FIELDS = {
    "TransactionAmt": "Transaction amount in USD",
    "ProductCD": "Product code (dataset category)",
    "card4": "Card network",
    "card6": "Card type",
    "P_emaildomain": "Purchaser email domain",
    "C1": "Count feature C1 (masked meaning, e.g. addresses linked to the card)",
    "C2": "Count feature C2 (masked meaning)",
    "C4": "Count feature C4 (masked meaning)",
    "C8": "Count feature C8 (masked meaning)",
    "C11": "Count feature C11 (masked meaning)",
    "C14": "Count feature C14 (masked meaning)",
    "D2": "Time gap D2 in days (masked meaning, e.g. days since a previous event)",
    "D3": "Time gap D3 in days (masked meaning)",
    "D15": "Time gap D15 in days (masked meaning)",
    "M4": "Match feature M4 (masked meaning)",
    "M5": "Match feature M5 (T/F, masked meaning)",
    "M6": "Match feature M6 (T/F, masked meaning)",
}
CHOICES = {
    "ProductCD": ["W", "C", "R", "H", "S"],
    "card4": ["visa", "mastercard", "american express", "discover"],
    "card6": ["debit", "credit"],
    "M4": ["M0", "M1", "M2"],
    "M5": ["T", "F"],
    "M6": ["T", "F"],
}
NOT_GIVEN = "(not provided)"


@st.cache_resource
def in_process_api():
    """Start the real FastAPI app inside this process (loads the model once)."""
    from fastapi.testclient import TestClient

    from app.main import app as api_app
    client = TestClient(api_app)
    client.__enter__()  # runs the app's startup, which loads the model
    return client


def call(method: str, path: str, body: dict | None = None):
    if API_URL:
        return requests.request(method, f"{API_URL}{path}", json=body, timeout=15)
    return in_process_api().request(method, path, json=body)


@st.cache_data(ttl=600)
def get_json(path: str) -> dict:
    r = call("GET", path)
    r.raise_for_status()
    return r.json()


def predict(body: dict) -> tuple[int, dict]:
    r = call("POST", "/predict", body)
    return r.status_code, r.json()


# ---------- load samples and model info ----------
try:
    samples = get_json("/samples")["transactions"]
    info = get_json("/model-info")
except requests.RequestException as e:
    st.error(f"The prediction API is not reachable at {API_URL}. ({e.__class__.__name__})")
    st.stop()

# ---------- sidebar ----------
with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"XGBoost trained on the public IEEE-CIS Fraud Detection dataset "
        f"(590,540 transactions, about 3.5% fraud), with class weighting "
        f"(`scale_pos_weight`) for the imbalance."
    )
    st.subheader("Held-out test results")
    st.caption(f"Split: **{info['split']}** (trained on older transactions, tested on the newest "
               f"{info['test_rows']:,})" if info["split"] == "time" else f"Split: {info['split']}")
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{info['test_roc_auc']:.3f}")
    c2.metric("PR-AUC", f"{info['test_pr_auc']:.3f}")
    c1.metric("Precision", f"{info['test_precision']:.1%}")
    c2.metric("Recall", f"{info['test_recall']:.1%}")
    st.caption(f"At the flag threshold of {info['threshold']:.3f}, chosen on a separate validation set.")
    if info["recall_by_tier"]:
        st.markdown("**Recall by amount tier**")
        st.table({"Tier": list(info["recall_by_tier"]),
                  "Recall": [f"{v:.1%}" for v in info["recall_by_tier"].values()]})
    st.divider()
    st.caption("API mode: " + ("separate FastAPI server" if API_URL else "FastAPI app running in-process"))
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    st.caption("Sample transactions are made up. No rows from the Kaggle dataset are shown.")

# ---------- main ----------
st.title("🛡️ Card Fraud Risk Scoring")
st.write(
    "Pick a made-up transaction or edit the fields, then score it. "
    "The page sends your input to a FastAPI service, which runs the model and returns a risk score."
)

labels = {f"{s['id']}: {s['label']}": s for s in samples}
choice = st.selectbox("Start from a sample transaction", list(labels))
sample = labels[choice]
req = sample["request"]
sid = sample["id"]  # widget keys include the id, so switching samples refills the form

with st.form("txn"):
    st.subheader("Transaction")
    a, b, c = st.columns(3)
    values = {}
    values["TransactionAmt"] = a.number_input(
        FIELDS["TransactionAmt"], min_value=0.01, max_value=1_000_000.0,
        value=float(req.get("TransactionAmt", 50.0)), step=1.0, key=f"{sid}_amt")
    for col, field in zip([b, c, a, b], ["ProductCD", "card4", "card6", "M4"]):
        opts = [NOT_GIVEN] + CHOICES[field]
        cur = req.get(field)
        values[field] = col.selectbox(FIELDS[field], opts,
                                      index=opts.index(cur) if cur in opts else 0, key=f"{sid}_{field}")
    values["P_emaildomain"] = c.text_input(FIELDS["P_emaildomain"], value=req.get("P_emaildomain") or "",
                                           key=f"{sid}_email")

    st.subheader("Behaviour signals")
    cols = st.columns(3)
    for i, field in enumerate(["C1", "C2", "C4", "C8", "C11", "C14", "D2", "D3", "D15"]):
        v = req.get(field)
        values[field] = cols[i % 3].number_input(
            FIELDS[field], min_value=0.0, max_value=100_000.0,
            value=None if v is None else float(v), step=1.0, key=f"{sid}_{field}",
            placeholder="not provided")
    for col, field in zip(cols, ["M5", "M6"]):
        opts = [NOT_GIVEN] + CHOICES[field]
        cur = req.get(field)
        values[field] = col.selectbox(FIELDS[field], opts,
                                      index=opts.index(cur) if cur in opts else 0, key=f"{sid}_{field}")

    with st.expander("Advanced: other model columns (JSON)"):
        st.caption("Any other dataset column by name, for example the masked V columns. "
                   "Columns left out are filled with training medians.")
        other_text = st.text_area("other_features", value=json.dumps(req.get("other_features", {}), indent=1),
                                  height=180, key=f"{sid}_other", label_visibility="collapsed")

    submitted = st.form_submit_button("Score this transaction", type="primary")

if submitted:
    body = {k: (None if v in (NOT_GIVEN, "") else v) for k, v in values.items()}
    body = {k: v for k, v in body.items() if v is not None}
    try:
        body["other_features"] = json.loads(other_text or "{}")
    except json.JSONDecodeError:
        st.error("The advanced JSON box is not valid JSON.")
        st.stop()

    try:
        status, out = predict(body)
    except requests.RequestException as e:
        st.error(f"Could not reach the API ({e.__class__.__name__}).")
        st.stop()

    if status != 200:
        st.error("The API rejected this input:")
        detail = out.get("detail")
        if isinstance(detail, list):
            for d in detail:
                st.write(f"- `{'.'.join(str(x) for x in d.get('loc', [])[1:])}`: {d.get('msg')}")
        else:
            st.write(detail)
    else:
        st.subheader("Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud risk score", f"{out['fraud_score']:.3f}")
        m2.metric("Flag threshold", f"{out['threshold']:.3f}")
        m3.metric("Amount tier", out["severity_tier"])
        st.progress(min(max(out["fraud_score"], 0.0), 1.0))
        if out["is_fraud"]:
            st.error("**Flagged as likely fraud.** The score is at or above the threshold.")
        else:
            st.success("**Not flagged.** The score is below the threshold.")
        st.caption("The score ranks risk; it is not a calibrated probability. "
                   "Class weighting during training pushes scores upward, which is why the "
                   "threshold is high.")
        with st.expander("See the API request and response"):
            st.code(json.dumps(body, indent=2), language="json")
            st.code(json.dumps(out, indent=2), language="json")
