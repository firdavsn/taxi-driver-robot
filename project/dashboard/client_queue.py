"""client_queue.py: per-WS-client outbound queue w/ per-topic throttle + drop."""
import asyncio
from typing import Any


class ClientQueue:
    def __init__(self, maxsize: int = 100) -> None:
        self._q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._last_sent_at: dict[str, float] = {}
        self._min_interval: dict[str, float] = {}

    def set_rate(self, topic: str, max_hz: float) -> None:
        if max_hz <= 0:
            self._min_interval.pop(topic, None)
        else:
            self._min_interval[topic] = 1.0 / max_hz

    def try_push(self, topic: str, payload: Any, now: float) -> bool:
        interval = self._min_interval.get(topic)
        last = self._last_sent_at.get(topic)
        if interval is not None and last is not None and (now - last) < interval:
            return False
        try:
            self._q.put_nowait(payload)
        except asyncio.QueueFull:
            return False
        self._last_sent_at[topic] = now
        return True

    async def get(self) -> Any:
        return await self._q.get()

    def empty(self) -> bool:
        return self._q.empty()
