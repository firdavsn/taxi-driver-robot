"""client_queue.py: per-WS-client per-topic throttle gate.

Originally designed with an internal asyncio.Queue, but the push loop in
ws_protocol.py already batches via WsClient._pending, so the queue was dead
weight that filled up + blocked all further sends. Now purely a "should I
send this topic again yet?" gate.
"""
from typing import Any


class ClientQueue:
    def __init__(self, maxsize: int = 100) -> None:
        # maxsize kept for API compat; no longer used.
        self._last_sent_at: dict[str, float] = {}
        self._min_interval: dict[str, float] = {}

    def set_rate(self, topic: str, max_hz: float) -> None:
        if max_hz <= 0:
            self._min_interval.pop(topic, None)
        else:
            self._min_interval[topic] = 1.0 / max_hz

    def try_push(self, topic: str, payload: Any, now: float) -> bool:
        """True iff topic's throttle interval has elapsed since last send."""
        interval = self._min_interval.get(topic)
        last = self._last_sent_at.get(topic)
        if interval is not None and last is not None and (now - last) < interval:
            return False
        self._last_sent_at[topic] = now
        return True
