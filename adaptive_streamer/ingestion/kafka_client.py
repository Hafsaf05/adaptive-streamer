from __future__ import annotations

import queue
import threading
from typing import Any, Iterator


_MESSAGE_QUEUES: dict[str, queue.Queue[dict[str, Any]]] = {}
_MESSAGE_LOCK = threading.Lock()


class KafkaTopicProducer:
    def __init__(self, bootstrap_servers: str = "localhost:9092") -> None:
        self.bootstrap_servers = bootstrap_servers

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        with _MESSAGE_LOCK:
            queue_instance = _MESSAGE_QUEUES.setdefault(topic, queue.Queue())
        queue_instance.put(payload)


class KafkaTopicConsumer:
    def __init__(self, bootstrap_servers: str = "localhost:9092", stop_event: threading.Event | None = None) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.stop_event = stop_event or threading.Event()

    def consume(self, topic: str) -> Iterator[dict[str, Any]]:
        while not self.stop_event.is_set():
            with _MESSAGE_LOCK:
                queue_instance = _MESSAGE_QUEUES.setdefault(topic, queue.Queue())
            try:
                payload = queue_instance.get(timeout=0.2)
            except queue.Empty:
                continue
            yield payload
