import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from project.dashboard.health_monitor import HealthMonitor


def test_new_node_becomes_alive():
    h = HealthMonitor()
    h.update(['planner', 'wheelcontrol'], now=100.0)
    snap = h.snapshot(now=100.0)
    assert snap['planner']['alive'] is True
    assert snap['wheelcontrol']['alive'] is True


def test_dropped_node_marked_dead():
    h = HealthMonitor()
    h.update(['a', 'b'], now=10.0)
    h.update(['a'], now=11.0)
    snap = h.snapshot(now=11.0)
    assert snap['a']['alive'] is True
    assert snap['b']['alive'] is False


def test_age_tracks_first_seen():
    h = HealthMonitor()
    h.update(['x'], now=100.0)
    h.update(['x'], now=105.0)
    snap = h.snapshot(now=105.0)
    assert snap['x']['age_s'] == pytest.approx(5.0)


def test_dropped_nodes_diff():
    h = HealthMonitor()
    h.update(['a', 'b', 'c'], now=1.0)
    dropped = h.update(['a'], now=2.0)
    assert set(dropped) == {'b', 'c'}
