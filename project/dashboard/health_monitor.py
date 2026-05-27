"""health_monitor.py: track node alive/dead from live ROS graph."""
import threading


class HealthMonitor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._alive: set[str] = set()
        self._first_seen: dict[str, float] = {}
        self._ever_seen: set[str] = set()

    def update(self, node_names: list[str], now: float) -> list[str]:
        """Set live node list. Returns nodes that were alive but no longer are."""
        with self._lock:
            new_set = set(node_names)
            for n in new_set - self._alive:
                self._first_seen.setdefault(n, now)
            self._ever_seen |= new_set
            dropped = sorted(self._alive - new_set)
            self._alive = new_set
            return dropped

    def snapshot(self, now: float) -> dict:
        with self._lock:
            out = {}
            for n in self._ever_seen:
                alive = n in self._alive
                out[n] = {
                    'alive': alive,
                    'age_s': now - self._first_seen.get(n, now) if alive else 0.0,
                }
            return out
