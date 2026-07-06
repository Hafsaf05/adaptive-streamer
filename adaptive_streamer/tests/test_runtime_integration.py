from fastapi.testclient import TestClient

from adaptive_streamer.api.main import app
from adaptive_streamer.runtime.engine import AdaptiveStreamerRuntime


def test_runtime_process_value_updates_state() -> None:
    runtime = AdaptiveStreamerRuntime()
    state = runtime.process_value(0.5, source="test")
    assert state["ensemble_probability"] >= 0.0
    assert state["drift_detected"] in {True, False}
    assert state["metrics"]["anomaly_count"] >= 0


def test_state_endpoint_exposes_runtime_snapshot() -> None:
    with TestClient(app) as client:
        response = client.get("/state")

    assert response.status_code == 200
    payload = response.json()
    assert "latest_value" in payload
    assert "metrics" in payload
    assert payload["metrics"]["anomaly_count"] >= 0
