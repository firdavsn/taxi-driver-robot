"""Tests for ClientQueue throttle-gate (post-revision: queue removed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.dashboard.client_queue import ClientQueue


def test_throttle_skips_below_min_interval():
    cq = ClientQueue()
    cq.set_rate('/scan', max_hz=2.0)  # min interval 0.5s
    assert cq.try_push('/scan', {'i': 0}, now=0.0) is True
    assert cq.try_push('/scan', {'i': 1}, now=0.1) is False   # too soon
    assert cq.try_push('/scan', {'i': 2}, now=0.6) is True    # past interval


def test_no_throttle_when_rate_unset():
    cq = ClientQueue()
    for i in range(50):
        assert cq.try_push('/odom', {'i': i}, now=i*0.001) is True


def test_set_rate_zero_clears_throttle():
    cq = ClientQueue()
    cq.set_rate('/scan', max_hz=2.0)
    cq.set_rate('/scan', max_hz=0)
    # no throttle now
    assert cq.try_push('/scan', {'i': 0}, now=0.0) is True
    assert cq.try_push('/scan', {'i': 1}, now=0.01) is True


def test_throttle_per_topic_independent():
    cq = ClientQueue()
    cq.set_rate('/a', max_hz=2.0)   # 0.5s interval
    cq.set_rate('/b', max_hz=10.0)  # 0.1s interval
    assert cq.try_push('/a', {}, now=0.0) is True
    assert cq.try_push('/b', {}, now=0.0) is True
    assert cq.try_push('/a', {}, now=0.2) is False
    assert cq.try_push('/b', {}, now=0.2) is True   # /b's interval elapsed
