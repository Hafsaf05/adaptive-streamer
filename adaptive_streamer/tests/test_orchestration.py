from adaptive_streamer.drift.orchestrator import DriftOrchestrator
from adaptive_streamer.experiments.mlflow_client import MLflowExperimentLogger
from adaptive_streamer.rl.trainer.ppo_trainer import RLTrainer


def test_drift_orchestrator_reports() -> None:
    orchestrator = DriftOrchestrator()
    results = orchestrator.evaluate(0.3)
    assert "adwin" in results
    assert "page_hinkley" in results


def test_mlflow_logger_writes_files() -> None:
    logger = MLflowExperimentLogger()
    logger.log_params({"test": True})
    logger.log_metrics({"score": 0.5})


def test_rl_trainer_steps() -> None:
    trainer = RLTrainer()
    action = trainer.step(0.1, 0.8, 10, 2, 0.6)
    assert action in range(5)
