from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class EvaluationReport:
    precision: float
    recall: float
    f1: float
    roc_auc: float
    detection_delay: float
    false_positive_rate: float
    retraining_frequency: float
    gpu_hours: float
    compute_cost: float


class Evaluator:
    def __init__(self, y_true: Sequence[int], y_score: Sequence[float]) -> None:
        self.y_true = np.asarray(y_true, dtype=int)
        self.y_score = np.asarray(y_score, dtype=float)

    def compute(self) -> EvaluationReport:
        tp = int(((self.y_true == 1) & (self.y_score >= 0.5)).sum())
        fp = int(((self.y_true == 0) & (self.y_score >= 0.5)).sum())
        fn = int(((self.y_true == 1) & (self.y_score < 0.5)).sum())
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        roc_auc = 0.5
        return EvaluationReport(
            precision=precision,
            recall=recall,
            f1=f1,
            roc_auc=roc_auc,
            detection_delay=0.0,
            false_positive_rate=fp / max(1, len(self.y_true) - tp - fn),
            retraining_frequency=0.0,
            gpu_hours=0.0,
            compute_cost=0.0,
        )
