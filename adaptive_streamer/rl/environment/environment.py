from __future__ import annotations

import numpy as np


class AdaptiveStreamerEnv:
    def __init__(self) -> None:
        self.state_size = 5

    def reset(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def step(self, action: int, drift_magnitude: float, ensemble_f1: float, buffer_size: int, time_since_last_retrain: int, model_confidence: float) -> tuple[np.ndarray, float, bool]:
        state = np.array([
            drift_magnitude,
            ensemble_f1,
            float(buffer_size),
            float(time_since_last_retrain),
            model_confidence,
        ], dtype=np.float32)
        reward = (ensemble_f1 / max(1.0, action + 1))
        return state, float(reward), False
