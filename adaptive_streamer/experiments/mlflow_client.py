from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MLflowExperimentLogger:
    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = tracking_uri or "file://" + str(Path("./mlruns").resolve())
        self.base_dir = Path(self.tracking_uri.replace("file://", ""))
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def log_params(self, params: dict[str, Any]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.base_dir / "params.json", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(params) + "\n")

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.base_dir / "metrics.json", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
