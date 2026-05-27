import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from project.dashboard.topic_registry import TopicRegistry, freshness_color


def test_record_advances_cursor():
    r = TopicRegistry()
    r.record('/odom', 'nav_msgs/Odometry', {'x': 1})
    r.record('/odom', 'nav_msgs/Odometry', {'x': 2})
    entry = r.snapshot()['/odom']
    assert entry['cursor'] == 2
    assert entry['last_msg'] == {'x': 2}


def test_freshness_colors_boundary():
    # spec: <=0.2 green, <=2.0 yellow, >2.0 red. Boundaries pinned.
    assert freshness_color(0.0)    == 'green'
    assert freshness_color(0.2)    == 'green'
    assert freshness_color(0.2001) == 'yellow'
    assert freshness_color(2.0)    == 'yellow'
    assert freshness_color(2.0001) == 'red'
    assert freshness_color(100.0)  == 'red'


def test_rate_window_1s():
    r = TopicRegistry()
    now_mono = time.monotonic()
    for i in range(10):
        # 10 msgs spread across 0.5s; all fall in the last-1s window
        r.record('/t', 'std_msgs/Bool', i,
                 recv_mono=now_mono - 0.5 + i*0.05,
                 recv_wall=0.0)
    entry = r.snapshot(now_mono=now_mono)['/t']
    # 10 msgs in 1s sliding window => 10 Hz
    assert 9 <= entry['rate_hz'] <= 11


def test_lag_uses_wall_clock_not_monotonic():
    """Bug from rev 0: mixing monotonic recv with wall-clock header.stamp gives garbage.
    Rev 1: lag is wall_recv - header.stamp, both in seconds-since-epoch."""
    r = TopicRegistry()
    # simulate: monotonic clock at 1500.0 (uptime), wall clock at epoch 1700000000.8
    msg = {'header': {'stamp': {'sec': 1700000000, 'nanosec': 600_000_000}}}
    r.record('/p', 'geometry_msgs/PoseStamped', msg,
             recv_mono=1500.0, recv_wall=1700000000.8)
    entry = r.snapshot(now_mono=1500.0)['/p']
    assert abs(entry['lag_s'] - 0.2) < 1e-6
    # age uses monotonic
    assert abs(entry['age_s']) < 1e-6


def test_no_header_no_lag():
    r = TopicRegistry()
    r.record('/b', 'std_msgs/Bool', {'data': True}, recv_mono=1.0, recv_wall=2.0)
    entry = r.snapshot()['/b']
    assert entry['lag_s'] is None


def test_age_color_transitions_over_time():
    """Same msg, snapshot at different now_mono values, color transitions."""
    r = TopicRegistry()
    r.record('/t', 'std_msgs/Bool', {'data': True}, recv_mono=100.0, recv_wall=0.0)
    assert freshness_color(r.snapshot(now_mono=100.1)['/t']['age_s']) == 'green'
    assert freshness_color(r.snapshot(now_mono=100.5)['/t']['age_s']) == 'yellow'
    assert freshness_color(r.snapshot(now_mono=103.0)['/t']['age_s']) == 'red'


def test_thread_safe_concurrent_record_and_snapshot():
    import threading
    r = TopicRegistry()
    stop = threading.Event()
    def writer():
        i = 0
        while not stop.is_set():
            r.record('/t', 'std_msgs/Int32', i, recv_mono=time.monotonic(), recv_wall=time.time())
            i += 1
    t = threading.Thread(target=writer); t.start()
    try:
        for _ in range(100):
            snap = r.snapshot()  # must not raise
            assert '/t' in snap
    finally:
        stop.set(); t.join()
