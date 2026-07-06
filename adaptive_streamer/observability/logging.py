from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class StructuredLogger:
    def __init__(self, log_file: str | Path | None = None) -> None:
        self.log_file = Path(log_file or "adaptive_streamer/logs/events.jsonl")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_name: str, payload: dict[str, Any]) -> None:
        record = {"event": event_name, **payload}
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
