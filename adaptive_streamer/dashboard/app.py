import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Adaptive Streamer", layout="wide")

try:
    API_BASE_URL = st.secrets.get("API_BASE_URL", "http://127.0.0.1:8000")
except FileNotFoundError:
    API_BASE_URL = "http://127.0.0.1:8000"

st.title("Adaptive Streamer Dashboard")
st.caption("Live inference, drift, and RL decisions from the running pipeline")

if "history" not in st.session_state:
    st.session_state.history = []

value = st.number_input("Incoming sensor value", value=0.0, step=0.1)
source = st.text_input("Source", value="sensor")

if st.button("Process value"):
    response = requests.post(
        f"{API_BASE_URL}/predict",
        json={"value": float(value), "source": source},
        timeout=10,
    )
    response.raise_for_status()
    result = response.json()
    st.session_state.history.append(result)

if st.button("Refresh state"):
    response = requests.get(f"{API_BASE_URL}/state", timeout=10)
    if response.ok:
        latest = response.json()
        st.session_state.history.append(latest)

try:
    state_response = requests.get(f"{API_BASE_URL}/state", timeout=5)
    if state_response.ok:
        latest = state_response.json()
    else:
        latest = None
except requests.RequestException:
    latest = None

if latest:
    st.subheader("Latest inference")
    st.metric("Ensemble probability", f"{latest['ensemble_probability']:.3f}")
    st.metric("Confidence", f"{latest['confidence']:.3f}")
    st.metric("Drift detected", latest['drift_detected'])
    st.metric("RL action", latest['rl_action'])
    st.metric("Replay buffer size", latest['replay_buffer_size'])
    st.metric("F1 score", f"{latest['metrics']['f1_score']:.3f}")
    st.metric("Anomaly count", latest['metrics']['anomaly_count'])
    st.metric("Detection delay", f"{latest['metrics']['detection_delay']:.3f}")

    st.subheader("Probabilities")
    prob_df = pd.DataFrame([latest['probabilities']]).T.rename(columns={0: "value"})
    st.bar_chart(prob_df)

    st.subheader("Recent history")
    hist_df = pd.DataFrame(st.session_state.history)
    if not hist_df.empty:
        hist_df = hist_df[["ensemble_probability", "confidence", "drift_magnitude", "rl_action", "replay_buffer_size"]]
        st.line_chart(hist_df)

    st.subheader("Drift and retraining")
    st.write(latest['metrics'])
    st.write(latest['retraining_history'])
else:
    st.info("Submit a value to start the live pipeline")
