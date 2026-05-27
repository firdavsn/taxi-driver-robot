import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from project.dashboard.history_store import HistoryStore


def test_append_and_last_n():
    h = HistoryStore()
    for i in range(5):
        h.append('/odom', cursor=i, msg={'x': i}, rate_hz_hint=50.0)
    pts = h.last_n('/odom', 3)
    assert [p['msg']['x'] for p in pts] == [2, 3, 4]


def test_since_cursor():
    h = HistoryStore()
    for i in range(10):
        h.append('/t', cursor=i, msg={'i': i}, rate_hz_hint=10.0)
    pts = h.since('/t', 5)
    assert [p['cursor'] for p in pts] == [6, 7, 8, 9]


def test_cap_high_rate_topic():
    h = HistoryStore()
    for i in range(20_000):
        h.append('/wheel_state', cursor=i, msg=i, rate_hz_hint=200.0)
    # 60s * 200Hz = 12000, capped at 1024
    pts = h.last_n('/wheel_state', 10_000)
    assert len(pts) == 1024


def test_cap_low_rate_topic():
    h = HistoryStore()
    for i in range(200):
        h.append('/slow', cursor=i, msg=i, rate_hz_hint=1.0)
    # 60s * 1Hz = 60
    pts = h.last_n('/slow', 1000)
    assert len(pts) == 60


def test_unknown_topic_returns_empty():
    h = HistoryStore()
    assert h.last_n('/never', 10) == []
    assert h.since('/never', 0) == []


# --- rev 1 additions ---

def test_cap_grows_preserves_old_entries():
    """Rate spike from slow->fast must keep prior entries."""
    h = HistoryStore()
    for i in range(30):  # cap=60 at 1Hz
        h.append('/x', cursor=i, msg={'i': i}, rate_hz_hint=1.0)
    # rate jumps to 200Hz; cap becomes min(60*200, 1024)=1024. Existing 30 preserved.
    h.append('/x', cursor=30, msg={'i': 30}, rate_hz_hint=200.0)
    pts = h.last_n('/x', 1000)
    assert len(pts) == 31
    assert pts[0]['msg']['i'] == 0
    assert pts[-1]['msg']['i'] == 30


def test_cap_shrinks_keeps_tail():
    """Rate drop trims to new cap, keeping most-recent entries."""
    h = HistoryStore()
    for i in range(500):
        h.append('/y', cursor=i, msg={'i': i}, rate_hz_hint=200.0)  # cap=1024, full
    h.append('/y', cursor=500, msg={'i': 500}, rate_hz_hint=1.0)    # cap=60
    pts = h.last_n('/y', 1000)
    assert len(pts) == 60
    assert pts[-1]['msg']['i'] == 500
    assert pts[0]['msg']['i'] == 441   # tail of 500 = last 60


def test_rate_zero_clamped_to_one_hz():
    """rate_hz_hint=0 must not produce a maxlen=0 deque (silent data loss)."""
    h = HistoryStore()
    for i in range(5):
        h.append('/z', cursor=i, msg={'i': i}, rate_hz_hint=0.0)
    pts = h.last_n('/z', 10)
    assert len(pts) >= 1   # i.e., something is retained


def test_concurrent_writes_under_snapshot():
    import threading
    h = HistoryStore()
    stop = threading.Event()
    def writer():
        i = 0
        while not stop.is_set():
            h.append('/c', cursor=i, msg=i, rate_hz_hint=50.0); i += 1
    t = threading.Thread(target=writer); t.start()
    try:
        for _ in range(100):
            pts = h.last_n('/c', 1024)  # must not raise
            for j in range(1, len(pts)):
                assert pts[j]['cursor'] >= pts[j-1]['cursor']
    finally:
        stop.set(); t.join()
