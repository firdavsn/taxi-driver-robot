import sys, asyncio, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from project.dashboard.client_queue import ClientQueue


def test_throttle_skips_below_min_interval():
    cq = ClientQueue(maxsize=10)
    cq.set_rate('/scan', max_hz=2.0)  # min interval 0.5s
    assert cq.try_push('/scan', {'i': 0}, now=0.0) is True
    assert cq.try_push('/scan', {'i': 1}, now=0.1) is False  # too soon
    assert cq.try_push('/scan', {'i': 2}, now=0.6) is True   # past interval


def test_no_throttle_when_rate_unset():
    cq = ClientQueue(maxsize=10)
    for i in range(5):
        assert cq.try_push('/odom', {'i': i}, now=i*0.001) is True


def test_drop_on_full():
    cq = ClientQueue(maxsize=2)
    cq.try_push('/odom', {'i': 0}, now=0.0)
    cq.try_push('/odom', {'i': 1}, now=0.01)
    # queue full; next push drops
    assert cq.try_push('/odom', {'i': 2}, now=0.02) is False


def test_async_get_drains():
    cq = ClientQueue(maxsize=5)
    cq.try_push('/odom', {'i': 0}, now=0.0)
    cq.try_push('/odom', {'i': 1}, now=0.01)
    async def _run():
        a = await cq.get()
        b = await cq.get()
        return a, b
    a, b = asyncio.run(_run())
    assert a == {'i': 0} and b == {'i': 1}
