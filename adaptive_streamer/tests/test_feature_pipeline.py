import numpy as np
import torch

from adaptive_streamer.preprocessing.feature_pipeline import FeaturePipeline
from adaptive_streamer.ingestion.streaming import StreamingProcessor


def test_feature_pipeline_returns_tensor() -> None:
    pipeline = FeaturePipeline(window_size=8)
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float32)
    tensor = pipeline.transform(series)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.ndim == 3
    assert tensor.shape[0] > 0


def test_streaming_processor_uses_topics() -> None:
    processor = StreamingProcessor()
    payload = processor.prepare_payload("sensor", 0.42)
    assert payload["topic"] == "sensor_stream"
    assert payload["value"] == 0.42
