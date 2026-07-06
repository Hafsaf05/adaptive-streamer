from pathlib import Path

from adaptive_streamer.evaluation.baselines import ExperimentRunner, StaticThresholdBaseline
from adaptive_streamer.observability.logging import StructuredLogger
from adaptive_streamer.observability.tracing import TraceContext


def test_structured_logger_emits_event(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = StructuredLogger(log_file=log_path)
    logger.emit("test_event", {"value": 1})
    assert log_path.exists()


def test_trace_context_records_span() -> None:
    with TraceContext("demo") as span:
        assert span.name == "demo"


def test_experiment_runner_evaluates_baselines() -> None:
    runner = ExperimentRunner()
    baseline = StaticThresholdBaseline(threshold=0.5)
    predictions = baseline.predict([0.1, 0.8, 0.2, 0.9])
    report = runner.evaluate([0, 1, 0, 1], predictions)
    assert report.f1 >= 0.0
