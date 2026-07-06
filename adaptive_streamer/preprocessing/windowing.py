from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch


@dataclass
class WindowConfig:
    window_size: int = 256
    stride: int = 1


class SlidingWindowBuilder:
    def __init__(self, config: Optional[WindowConfig] = None, window_size: int | None = None) -> None:
        self.config = config or WindowConfig(window_size=window_size or 256)
        if window_size is not None:
            self.config.window_size = window_size

    def build(self, values: np.ndarray) -> torch.Tensor:
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 1:
            raise ValueError("Expected a 1D series")
        if len(values) < self.config.window_size:
            padding = self.config.window_size - len(values)
            values = np.pad(values, (0, padding), mode="constant")
        windows: List[np.ndarray] = []
        for start in range(0, len(values) - self.config.window_size + 1, self.config.stride):
            windows.append(values[start:start + self.config.window_size])
        return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(1)


class FeatureNormalizer:
    def __init__(self) -> None:
        self.mean_: Optional[float] = None
        self.std_: Optional[float] = None

    def fit_transform(self, values: torch.Tensor) -> torch.Tensor:
        flat = values.float().reshape(-1)
        self.mean_ = float(flat.mean())
        self.std_ = float(flat.std() + 1e-6)
        return (values - self.mean_) / self.std_

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer has not been fitted")
        return (values - self.mean_) / self.std_
