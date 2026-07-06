from __future__ import annotations

from adaptive_streamer.drift.detectors import ADWINDriftDetector, DriftResult, PageHinkleyDriftDetector


class DriftOrchestrator:
    def __init__(self) -> None:
        self.adwin = ADWINDriftDetector()
        self.page_hinkley = PageHinkleyDriftDetector()

    def evaluate(self, value: float) -> dict[str, DriftResult]:
        return {
            "adwin": self.adwin.update(value),
            "page_hinkley": self.page_hinkley.update(value),
        }
