"""history_store.py: per-topic ring buffer w/ rate-aware cap."""
import threading
from collections import deque
from typing import Any


_HARD_CAP = 1024
_WINDOW_S = 60.0


def _cap_for(rate_hz: float) -> int:
    """rate_hz_hint=0 clamps to 1.0 Hz baseline to avoid maxlen-0 silent drops."""
    rate = max(rate_hz, 1.0)
    return max(1, min(int(rate * _WINDOW_S), _HARD_CAP))


class HistoryStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._buf: dict[str, deque[dict]] = {}
        self._cap: dict[str, int] = {}

    def append(self, topic: str, cursor: int, msg: Any, rate_hz_hint: float) -> None:
        with self._lock:
            cap = _cap_for(rate_hz_hint)
            if topic not in self._buf or self._cap[topic] != cap:
                old = list(self._buf.get(topic, []))
                self._buf[topic] = deque(old[-cap:], maxlen=cap)
                self._cap[topic] = cap
            self._buf[topic].append({'cursor': cursor, 'msg': msg})

    def last_n(self, topic: str, n: int) -> list[dict]:
        with self._lock:
            buf = self._buf.get(topic)
            if not buf: return []
            return list(buf)[-n:]

    def since(self, topic: str, after_cursor: int) -> list[dict]:
        with self._lock:
            buf = self._buf.get(topic)
            if not buf: return []
            return [p for p in buf if p['cursor'] > after_cursor]
