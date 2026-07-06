from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import torch


@dataclass
class EnsembleResult:
    ensemble_probability: float
    model_probabilities: Dict[str, float]
    confidence: float


@dataclass
class EnsembleModel:
    weights: Dict[str, float] = field(default_factory=lambda: {"cnn": 0.35, "lstm": 0.35, "tcn": 0.30})

    def predict(self, probabilities: Dict[str, float]) -> EnsembleResult:
        total_weight = sum(self.weights[name] for name in probabilities)
        weighted = sum(self.weights[name] * probabilities[name] for name in probabilities)
        ensemble_probability = weighted / total_weight if total_weight else 0.0
        model_probabilities = {name: float(probabilities[name]) for name in probabilities}
        confidence = float(abs(ensemble_probability - 0.5) * 2.0)
        return EnsembleResult(
            ensemble_probability=ensemble_probability,
            model_probabilities=model_probabilities,
            confidence=confidence,
        )

    def update_weights(self, performance: Dict[str, float]) -> None:
        for name, score in performance.items():
            self.weights[name] = self.weights.get(name, 0.3) * 0.8 + score * 0.2
            self.weights[name] = max(0.05, min(0.6, self.weights[name]))
