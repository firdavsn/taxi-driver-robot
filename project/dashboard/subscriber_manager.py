"""subscriber_manager.py: ref-counted lazy sub/unsub w/ QoS auto-match + bridge queue.

Rev 1: msg classes resolved via importlib (not strings); real QoSProfile in prod;
       msg_type cache populated at sub-time (no per-message graph walk);
       retry_pending_attach() picks up subs whose publisher arrived after sub().
"""
import importlib
import queue
import threading
import time
from typing import Any, Callable, Optional


def _load_msg_class(type_str: str):
    """'std_msgs/msg/Bool' -> std_msgs.msg.Bool. Returns None on import failure."""
    parts = type_str.split('/')
    if len(parts) == 3:
        pkg, sub, cls = parts                   # 'std_msgs/msg/Bool'
    elif len(parts) == 2:
        pkg, cls = parts; sub = 'msg'           # 'std_msgs/Bool' (older fmt)
    else:
        return None
    try:
        return getattr(importlib.import_module(f'{pkg}.{sub}'), cls)
    except (ImportError, AttributeError):
        return None


class _Pending:
    __slots__ = ['op', 'client_id', 'topic']
    def __init__(self, op, client_id, topic):
        self.op, self.client_id, self.topic = op, client_id, topic


class SubscriberManager:
    def __init__(self, node, on_msg: Callable, grace_s: float = 30.0,
                 test_mode: bool = False) -> None:
        self._node = node
        self._on_msg = on_msg
        self._grace_s = grace_s
        self._test_mode = test_mode             # bypasses real-rclpy class/QoS construction
        self._q: queue.Queue[_Pending] = queue.Queue()
        self._lock = threading.RLock()
        self._refcount: dict[str, set[str]] = {}
        self._sub: dict[str, Any] = {}
        # relative clock: deadlines stored as (monotonic - t0 + grace_s) so
        # cleanup_grace(now=...) can use small absolute values in tests.
        self._t0 = time.monotonic()
        self._teardown_at: dict[str, float] = {}
        self._msg_type_cache: dict[str, str] = {}     # topic -> 'pkg/msg/Cls'
        self._pending_attach: set[str] = set()        # topics waiting for publisher

    # called from any thread (uvicorn handlers)
    def sub(self, client_id: str, topic: str) -> None:
        self._q.put_nowait(_Pending('sub', client_id, topic))

    def unsub(self, client_id: str, topic: str) -> None:
        self._q.put_nowait(_Pending('unsub', client_id, topic))

    def msg_type_for(self, topic: str) -> Optional[str]:
        """Cached lookup; never queries the graph. Used by callback path."""
        with self._lock:
            return self._msg_type_cache.get(topic)

    def elapsed(self) -> float:
        """Sec since SubscriberManager init; matches cleanup_grace(now=...) clock."""
        return time.monotonic() - self._t0

    # called by spin-thread timer (50 Hz)
    def process_pending(self) -> None:
        while True:
            try:
                p = self._q.get_nowait()
            except queue.Empty:
                return
            with self._lock:
                if p.op == 'sub':
                    self._do_sub(p.client_id, p.topic)
                else:
                    self._do_unsub(p.client_id, p.topic)

    # called by spin-thread timer (1 Hz) -- both grace teardown AND late-publisher retry
    def cleanup_grace(self, now: float) -> None:
        with self._lock:
            for topic, deadline in list(self._teardown_at.items()):
                if now < deadline: continue
                sub = self._sub.pop(topic, None)
                if sub is not None:
                    try: sub.destroy()
                    except Exception: pass
                self._teardown_at.pop(topic, None)

    def retry_pending_attach(self) -> None:
        """Attach any sub whose publisher has now appeared."""
        with self._lock:
            for topic in list(self._pending_attach):
                if self._refcount.get(topic):
                    self._attach(topic)

    # ---- internal, lock held ----
    def _do_sub(self, client_id: str, topic: str) -> None:
        refs = self._refcount.setdefault(topic, set())
        refs.add(client_id)
        self._teardown_at.pop(topic, None)
        if topic in self._sub:
            return
        self._attach(topic)

    def _attach(self, topic: str) -> None:
        """Try to create the rclpy subscription. Stash in _pending_attach if not ready."""
        type_str = self._resolve_type(topic)
        if type_str is None:
            self._pending_attach.add(topic)
            return
        self._msg_type_cache[topic] = type_str
        if self._test_mode:
            msg_class = type_str          # FakeNode ignores anyway
        else:
            msg_class = _load_msg_class(type_str)
            if msg_class is None:
                self._pending_attach.add(topic)
                return
        qos = self._match_qos(topic)
        sub = self._node.create_subscription(
            msg_class, topic, lambda m, _t=topic: self._on_msg(_t, m), qos)
        self._sub[topic] = sub
        self._pending_attach.discard(topic)

    def _do_unsub(self, client_id: str, topic: str) -> None:
        refs = self._refcount.get(topic)
        if not refs: return
        refs.discard(client_id)
        if refs: return
        # relative clock: same baseline as cleanup_grace(now=...) param.
        self._teardown_at[topic] = (time.monotonic() - self._t0) + self._grace_s
        self._pending_attach.discard(topic)

    def _resolve_type(self, topic) -> Optional[str]:
        for name, types in self._node.get_topic_names_and_types():
            if name == topic and types:
                return types[0]
        return None

    def _match_qos(self, topic):
        infos = self._node.get_publishers_info_by_topic(topic)
        if not infos:
            return self._default_qos()
        qos = infos[0].qos_profile     # real rclpy QoSProfile when prod
        
        # Guard and sanitize production profiles to prevent C-layer crashes
        if not self._test_mode:
            from rclpy.qos import HistoryPolicy
            if qos.history in (HistoryPolicy.UNKNOWN, HistoryPolicy.SYSTEM_DEFAULT):
                qos.history = HistoryPolicy.KEEP_LAST
                if qos.depth <= 0:
                    qos.depth = 10  # Provide a safe fallback queue depth
                    
        return qos
    
    def _default_qos(self):
        if self._test_mode:
            class _Q: durability = 'VOLATILE'; reliability = 'RELIABLE'
            return _Q()
        # production: real rclpy QoSProfile
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
