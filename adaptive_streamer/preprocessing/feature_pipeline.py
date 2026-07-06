from __future__ import annotations

import numpy as np
import torch

from adaptive_streamer.preprocessing.windowing import FeatureNormalizer, SlidingWindowBuilder, WindowConfig


class FeaturePipeline:
    def __init__(self, window_size: int = 256) -> None:
        self.builder = SlidingWindowBuilder(WindowConfig(window_size=window_size))
        self.normalizer = FeatureNormalizer()

    def transform(self, values: np.ndarray) -> torch.Tensor:
        windows = self.builder.build(values)
        normalized = self.normalizer.fit_transform(windows)
        return normalized
