from __future__ import annotations

from typing import Any


class StreamingProcessor:
    def __init__(self, bootstrap_servers: str = "localhost:9092") -> None:
        self.bootstrap_servers = bootstrap_servers

    def prepare_payload(self, source: str, value: float) -> dict[str, Any]:
        return {
            "topic": "sensor_stream",
            "source": source,
            "value": value,
        }
