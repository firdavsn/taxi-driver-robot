"""topic_registry.py: thread-safe per-topic state w/ freshness, lag, cursor.

Dual-clock design (rev 1):
  - monotonic clock drives age_s / freshness color (robust to wall-clock jumps)
  - wall clock drives lag_s = wall_recv - header.stamp (both in seconds-since-epoch)
"""
import threading
import time
from collections import deque
from typing import Any


_RATE_WINDOW = 1.0


def freshness_color(age_s: float) -> str:
    if age_s <= 0.2: return 'green'
    if age_s <= 2.0: return 'yellow'
    return 'red'


class TopicRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._last_msg: dict[str, Any] = {}
        self._msg_type: dict[str, str] = {}
        self._last_recv_mono: dict[str, float] = {}
        self._last_recv_wall: dict[str, float] = {}
        self._cursor: dict[str, int] = {}
        self._recent_recv: dict[str, deque[float]] = {}    # monotonic timestamps
        self._lag: dict[str, float | None] = {}

    def record(self, topic: str, msg_type: str, msg_dict: Any,
               recv_mono: float | None = None,
               recv_wall: float | None = None) -> int:
        if recv_mono is None: recv_mono = time.monotonic()
        if recv_wall is None: recv_wall = time.time()
        # extract lag from header.stamp (epoch seconds) - wall_recv (epoch seconds)
        lag = None
        try:
            stamp = msg_dict.get('header', {}).get('stamp', None) if isinstance(msg_dict, dict) else None
            if stamp and 'sec' in stamp:
                stamp_s = stamp['sec'] + stamp.get('nanosec', 0) * 1e-9
                lag = recv_wall - stamp_s
        except Exception:
            pass
        with self._lock:
            self._msg_type[topic] = msg_type
            self._last_msg[topic] = msg_dict
            self._last_recv_mono[topic] = recv_mono
            self._last_recv_wall[topic] = recv_wall
            self._cursor[topic] = self._cursor.get(topic, 0) + 1
            self._lag[topic] = lag
            buf = self._recent_recv.setdefault(topic, deque(maxlen=512))
            buf.append(recv_mono)
            cutoff = recv_mono - _RATE_WINDOW
            while buf and buf[0] < cutoff:
                buf.popleft()
            return self._cursor[topic]

    def snapshot(self, now_mono: float | None = None) -> dict:
        if now_mono is None: now_mono = time.monotonic()
        with self._lock:
            out = {}
            for topic in self._last_msg:
                buf = self._recent_recv.get(topic)
                rate = 0.0
                if buf:
                    cutoff = now_mono - _RATE_WINDOW
                    n_in_win = sum(1 for t in buf if t >= cutoff)
                    rate = n_in_win / _RATE_WINDOW
                out[topic] = {
                    'type': self._msg_type[topic],
                    'last_msg': self._last_msg[topic],
                    'last_seen': self._last_recv_mono[topic],
                    'age_s': now_mono - self._last_recv_mono[topic],
                    'cursor': self._cursor[topic],
                    'rate_hz': rate,
                    'lag_s': self._lag[topic],
                }
            return out

    def entry(self, topic: str) -> dict | None:
        return self.snapshot().get(topic)

    def known_topics(self) -> list[str]:
        with self._lock:
            return sorted(self._last_msg.keys())
