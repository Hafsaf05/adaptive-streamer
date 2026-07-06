import numpy as np
import torch

from adaptive_streamer.models.cnn.cnn_model import CNNAnomalyModel
from adaptive_streamer.models.lstm.lstm_model import LSTMAnomalyModel
from adaptive_streamer.models.tcn.tcn_model import TCNAnomalyModel
from adaptive_streamer.models.ensemble.ensemble import EnsembleModel
from adaptive_streamer.preprocessing.windowing import SlidingWindowBuilder, FeatureNormalizer
from adaptive_streamer.drift.detectors import ADWINDriftDetector, PageHinkleyDriftDetector
from adaptive_streamer.rl.agent.dqn_agent import DQNAgent
from adaptive_streamer.evaluation.metrics import Evaluator


def test_window_builder_outputs_tensor() -> None:
    builder = SlidingWindowBuilder(window_size=8)
    values = np.arange(20, dtype=np.float32)
    windows = builder.build(values)
    assert windows.shape[0] > 0
    assert windows.ndim == 3


def test_normalizer_fits_and_transforms() -> None:
    normalizer = FeatureNormalizer()
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    transformed = normalizer.fit_transform(values)
    assert transformed.shape == values.shape


def test_models_produce_probabilities() -> None:
    x = torch.randn(2, 1, 32)
    cnn = CNNAnomalyModel()
    lstm = LSTMAnomalyModel(input_size=1)
    tcn = TCNAnomalyModel(input_channels=1)
    cnn_probs, _ = cnn(x)
    lstm_probs, _ = lstm(x.transpose(1, 2))
    tcn_probs = tcn(x)
    assert cnn_probs.shape[0] == 2
    assert lstm_probs.shape[0] == 2
    assert tcn_probs.shape[0] == 2


def test_ensemble_predicts() -> None:
    ensemble = EnsembleModel()
    result = ensemble.predict({"cnn": 0.9, "lstm": 0.8, "tcn": 0.7})
    assert 0.0 <= result.ensemble_probability <= 1.0
    assert result.confidence >= 0.0


def test_drift_detectors_report() -> None:
    adwin = ADWINDriftDetector()
    page = PageHinkleyDriftDetector()
    assert adwin.update(0.2).drift_detected is False
    assert page.update(0.2).drift_detected is False


def test_dqn_agent_updates() -> None:
    agent = DQNAgent(input_dim=5, action_dim=5)
    transitions = []
    for _ in range(4):
        transitions.append(type("T", (), {"state": [0.1, 0.2, 0.3, 0.4, 0.5], "action": 1, "reward": 1.0, "next_state": [0.2, 0.3, 0.4, 0.5, 0.6], "done": False})())
    loss = agent.update(transitions)
    assert loss >= 0.0


def test_evaluator_computes_metrics() -> None:
    eval_report = Evaluator([1, 0, 1], [0.9, 0.2, 0.6]).compute()
    assert eval_report.f1 >= 0.0
