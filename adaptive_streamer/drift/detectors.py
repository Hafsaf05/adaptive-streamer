from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DriftResult:
    drift_detected: bool
    drift_magnitude: float
    window_size: int


class ADWINDriftDetector:
    def __init__(self, delta: float = 0.002) -> None:
        self.delta = delta
        self.window: list[float] = []

    def update(self, value: float) -> DriftResult:
        self.window.append(value)
        if len(self.window) < 2:
            return DriftResult(False, 0.0, len(self.window))
        mean = float(np.mean(self.window))
        std = float(np.std(self.window))
        magnitude = abs(mean) + std
        return DriftResult(magnitude > self.delta, magnitude, len(self.window))


class PageHinkleyDriftDetector:
    def __init__(self, delta: float = 0.005, threshold: float = 10.0) -> None:
        self.delta = delta
        self.threshold = threshold
        self.mean = 0.0
        self.accumulative_sum = 0.0
        self.minimum = 0.0

    def update(self, value: float) -> DriftResult:
        self.mean = (self.mean * 0.9) + value * 0.1
        self.accumulative_sum += value - self.mean
        self.minimum = min(self.minimum, self.accumulative_sum)
        magnitude = abs(self.accumulative_sum - self.minimum)
        detected = magnitude > self.threshold
        return DriftResult(detected, magnitude, 1)
