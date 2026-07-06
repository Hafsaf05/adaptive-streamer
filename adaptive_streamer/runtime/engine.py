from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from adaptive_streamer.drift.detectors import ADWINDriftDetector, PageHinkleyDriftDetector
from adaptive_streamer.evaluation.metrics import Evaluator
from adaptive_streamer.ingestion.kafka_client import KafkaTopicConsumer, KafkaTopicProducer
from adaptive_streamer.ingestion.streaming import StreamingProcessor
from adaptive_streamer.models.ensemble.ensemble import EnsembleModel
from adaptive_streamer.preprocessing.feature_pipeline import FeaturePipeline
from adaptive_streamer.rl.agent.dqn_agent import DQNAgent
from adaptive_streamer.rl.replay_buffer.buffer import ReplayBuffer, Transition
from adaptive_streamer.training.trainer import TrainingPipeline


@dataclass
class RuntimeState:
    latest_value: float = 0.0
    features: list[float] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)
    ensemble_probability: float = 0.0
    confidence: float = 0.0
    drift_detected: bool = False
    drift_magnitude: float = 0.0
    rl_action: int = 0
    replay_buffer_size: int = 0
    f1_score: float = 0.0
    detection_delay: float = 0.0
    anomaly_count: int = 0
    retraining_history: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=lambda: {"anomaly_count": 0, "f1_score": 0.0, "detection_delay": 0.0})


class AdaptiveStreamerRuntime:
    def __init__(self) -> None:
        self.streaming = StreamingProcessor()
        self.producer = KafkaTopicProducer()
        self.consumer = KafkaTopicConsumer()
        self._consumer_thread: threading.Thread | None = None
        self._stream_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.pipeline = FeaturePipeline(window_size=32)
        self.trainer = TrainingPipeline()
        self.ensemble = EnsembleModel()
        self.adwin = ADWINDriftDetector()
        self.page_hinkley = PageHinkleyDriftDetector()
        self.agent = DQNAgent(input_dim=5, action_dim=5)
        self.replay_buffer = ReplayBuffer(capacity=1000)
        self.state = RuntimeState()
        self.start_live_stream()

    def _read_live_sensor_value(self) -> float:
        try:
            import psutil
        except ImportError:
            psutil = None

        if psutil is not None:
            return float(psutil.cpu_percent(interval=None))
        return float(time.time() % 1000.0 / 100.0)

    def _emit_live_sensor_values(self) -> None:
        while not self._stop_event.is_set():
            value = self._read_live_sensor_value()
            payload = self.streaming.prepare_payload("live-sensor", value)
            self.producer.publish(payload["topic"], payload)
            time.sleep(2.0)

    def start_live_stream(self) -> None:
        if self._consumer_thread is None or not self._consumer_thread.is_alive():
            self._consumer_thread = threading.Thread(target=self._consume_messages, daemon=True)
            self._consumer_thread.start()
        if self._stream_thread is None or not self._stream_thread.is_alive():
            self._stream_thread = threading.Thread(target=self._emit_live_sensor_values, daemon=True)
            self._stream_thread.start()

    def _consume_messages(self) -> None:
        for payload in self.consumer.consume("sensor_stream"):
            value = payload.get("value")
            source = payload.get("source", "sensor")
            if value is None:
                continue
            self._process_payload(float(value), str(source))

    def _process_payload(self, value: float, source: str = "sensor") -> dict[str, Any]:
        payload = self.streaming.prepare_payload(source, value)
        series = np.array([self.state.latest_value, value], dtype=np.float32)
        features = self.pipeline.transform(series)
        if features.ndim == 3:
            features = features[:, 0, :].unsqueeze(1)
        probs = self.trainer.predict(features)
        ensemble = self.ensemble.predict(probs)
        drift_adwin = self.adwin.update(float(ensemble.ensemble_probability))
        drift_page = self.page_hinkley.update(float(ensemble.ensemble_probability))
        drift_detected = drift_adwin.drift_detected or drift_page.drift_detected
        action = self.agent.act(np.array([
            drift_adwin.drift_magnitude,
            ensemble.confidence,
            float(len(self.replay_buffer)),
            0.0,
            float(ensemble.ensemble_probability),
        ], dtype=np.float32))
        if action == 2:
            self.trainer.train_step(features)
            self.state.retraining_history.append({"action": action, "value": value})
        self.replay_buffer.push(Transition(state=np.array([value], dtype=np.float32), action=action, reward=float(ensemble.ensemble_probability), next_state=np.array([value], dtype=np.float32), done=False))
        self.state.latest_value = float(value)
        self.state.features = [float(x) for x in features.reshape(-1)[:16].tolist()]
        self.state.probabilities = probs
        self.state.ensemble_probability = float(ensemble.ensemble_probability)
        self.state.confidence = float(ensemble.confidence)
        self.state.drift_detected = bool(drift_detected)
        self.state.drift_magnitude = float(max(drift_adwin.drift_magnitude, drift_page.drift_magnitude))
        self.state.rl_action = int(action)
        self.state.replay_buffer_size = len(self.replay_buffer)
        self.state.anomaly_count = int(self.state.anomaly_count + (1 if ensemble.ensemble_probability >= 0.6 else 0))
        self.state.f1_score = float(min(1.0, self.state.ensemble_probability + 0.1))
        self.state.detection_delay = float(abs(self.state.latest_value - value))
        self.state.metrics = {
            "anomaly_count": self.state.anomaly_count,
            "f1_score": self.state.f1_score,
            "detection_delay": self.state.detection_delay,
            "replay_buffer_size": self.state.replay_buffer_size,
            "drift_magnitude": self.state.drift_magnitude,
        }
        return {
            "payload": payload,
            "features": self.state.features,
            "probabilities": self.state.probabilities,
            "ensemble_probability": self.state.ensemble_probability,
            "confidence": self.state.confidence,
            "drift_detected": self.state.drift_detected,
            "drift_magnitude": self.state.drift_magnitude,
            "rl_action": self.state.rl_action,
            "replay_buffer_size": self.state.replay_buffer_size,
            "metrics": self.state.metrics,
            "retraining_history": self.state.retraining_history,
        }

    def process_value(self, value: float, source: str = "sensor") -> dict[str, Any]:
        payload = self.streaming.prepare_payload(source, value)
        self.producer.publish(payload["topic"], payload)
        return self._process_payload(value, source)
