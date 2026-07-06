from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TraceSpan:
    name: str


class TraceContext:
    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> TraceSpan:
        return TraceSpan(self.name)

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False
