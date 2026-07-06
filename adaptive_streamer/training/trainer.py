from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from adaptive_streamer.models.cnn.cnn_model import CNNAnomalyModel
from adaptive_streamer.models.lstm.lstm_model import LSTMAnomalyModel
from adaptive_streamer.models.tcn.tcn_model import TCNAnomalyModel
from adaptive_streamer.models.ensemble.ensemble import EnsembleModel


class TrainingPipeline:
    def __init__(self) -> None:
        self.models = {
            "cnn": CNNAnomalyModel(),
            "lstm": LSTMAnomalyModel(),
            "tcn": TCNAnomalyModel(),
        }
        self.ensemble = EnsembleModel()

    def train_step(self, batch: torch.Tensor) -> dict[str, Any]:
        losses: dict[str, Any] = {}
        for name, model in self.models.items():
            model.train()
            if name == "lstm":
                model_input = batch.transpose(1, 2)
            else:
                model_input = batch
            loss = torch.nn.functional.binary_cross_entropy(model(model_input)[0], torch.ones(batch.size(0)))
            losses[name] = float(loss.item())
        return losses

    def predict(self, batch: torch.Tensor) -> dict[str, float]:
        probabilities: dict[str, float] = {}
        with torch.no_grad():
            for name, model in self.models.items():
                if name == "lstm":
                    lstm_input = batch.transpose(1, 2)
                    probs = model(lstm_input)[0]
                else:
                    probs = model(batch)[0]
                probabilities[name] = float(probs.mean().item())
        return probabilities

    def save(self, path: str | Path) -> None:
        torch.save({"models": self.models, "ensemble": self.ensemble}, path)

    def load(self, path: str | Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.models = payload["models"]
        self.ensemble = payload["ensemble"]
