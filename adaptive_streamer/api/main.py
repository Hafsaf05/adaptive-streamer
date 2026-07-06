import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_streamer.runtime.engine import AdaptiveStreamerRuntime

app = FastAPI(title="Adaptive Streamer API")
runtime = AdaptiveStreamerRuntime()


class InferenceRequest(BaseModel):
    value: float
    source: str = "sensor"


class DriftRequest(BaseModel):
    value: float
    source: str = "sensor"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: InferenceRequest) -> dict[str, object]:
    return runtime.process_value(request.value, request.source)


@app.post("/detect_drift")
def detect_drift(request: DriftRequest) -> dict[str, object]:
    return runtime.process_value(request.value, request.source)


@app.post("/rl/action")
def rl_action(request: InferenceRequest) -> dict[str, object]:
    return runtime.process_value(request.value, request.source)


@app.get("/metrics")
def metrics() -> dict[str, object]:
    return runtime.state.metrics


@app.get("/state")
def state() -> dict[str, object]:
    return {
        "latest_value": runtime.state.latest_value,
        "features": runtime.state.features,
        "probabilities": runtime.state.probabilities,
        "ensemble_probability": runtime.state.ensemble_probability,
        "confidence": runtime.state.confidence,
        "drift_detected": runtime.state.drift_detected,
        "drift_magnitude": runtime.state.drift_magnitude,
        "rl_action": runtime.state.rl_action,
        "replay_buffer_size": runtime.state.replay_buffer_size,
        "metrics": runtime.state.metrics,
        "retraining_history": runtime.state.retraining_history,
    }
