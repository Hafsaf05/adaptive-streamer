from __future__ import annotations

import numpy as np

from adaptive_streamer.drift.orchestrator import DriftOrchestrator
from adaptive_streamer.experiments.mlflow_client import MLflowExperimentLogger
from adaptive_streamer.preprocessing.feature_pipeline import FeaturePipeline
from adaptive_streamer.rl.trainer.ppo_trainer import RLTrainer
from adaptive_streamer.training.trainer import TrainingPipeline


def main() -> None:
    series = np.random.randn(512).astype(np.float32)
    pipeline = FeaturePipeline(window_size=64)
    features = pipeline.transform(series)
    trainer = TrainingPipeline()
    trainer.train_step(features)
    drift = DriftOrchestrator().evaluate(float(features.mean().item()))
    rl = RLTrainer()
    action = rl.step(float(features.mean().item()), 0.8, len(features), 3, 0.7)
    logger = MLflowExperimentLogger()
    logger.log_params({"window_size": 64, "action": action})
    logger.log_metrics({"drift_detected": float(any(result.drift_detected for result in drift.values())), "rl_action": float(action)})
    print({"action": action, "drift": drift})


if __name__ == "__main__":
    main()
