from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from adaptive_streamer.evaluation.metrics import EvaluationReport, Evaluator


class StaticThresholdBaseline:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def predict(self, scores: Sequence[float]) -> list[int]:
        return [1 if score >= self.threshold else 0 for score in scores]


@dataclass
class BaselineEvaluationReport(EvaluationReport):
    pass


class ExperimentRunner:
    def __init__(self) -> None:
        self.reports: list[EvaluationReport] = []

    def evaluate(self, y_true: Sequence[int], y_score: Sequence[float]) -> EvaluationReport:
        report = Evaluator(y_true, y_score).compute()
        self.reports.append(report)
        return report
