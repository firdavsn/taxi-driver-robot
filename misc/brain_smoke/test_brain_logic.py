#!/usr/bin/env python3
"""Smoke tests for project.lowlevel.brain_logic (pure-python brain core).

ROS-free; runnable on a laptop. From the repo root:

    PYTHONPATH=. python misc/brain_smoke/test_brain_logic.py

Exits nonzero if any test fails.
"""
import ast
import math
import os
import subprocess
import sys

from project.lowlevel.brain_logic import (
    BrainLogic, Ride, WorldSnapshot, Events, build_wire_payload)
from project.config import BrainLogicConfig


# --- fixtures ---------------------------------------------------------------

def make_prm(collision: bool = False):
    """Default 5-node connected fixture; collision=True returns 3-node
    geometry where two ride endpoints snap to the same node (test 8)."""
    if collision:
        nodes = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]
    else:
        nodes = [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (1.0, 1.0), (0.5, 1.5)]
    adj = {n: [] for n in nodes}
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            w = math.hypot(a[0] - b[0], a[1] - b[1])
            adj[a].append((b, w))
            adj[b].append((a, w))
    return nodes, adj


def make_ride(sx, sy, ex, ey, price=10.0, ttl=120.0) -> Ride:
    return Ride(key=(sx, sy, ex, ey), start_point=(sx, sy),
                end_point=(ex, ey), price=price, time_left_s=ttl)


def make_snapshot(pose=(0.0, 0.0), prm=None, game_rides=(), cab_rides=(),
                  initialpose_received=True, now_s=0.0) -> WorldSnapshot:
    nodes, adj = prm if prm is not None else make_prm()
    return WorldSnapshot(
        now_s=now_s, pose=pose, world=None,
        prm_nodes=nodes, prm_adj=adj,
        game_rides=list(game_rides), cab_rides=list(cab_rides),
        initialpose_received=initialpose_received)


def make_events(new_initialpose=False, last_pickup_t_s=None,
                last_pickup_id=None) -> Events:
    return Events(new_initialpose=new_initialpose,
                  last_pickup_t_s=last_pickup_t_s,
                  last_pickup_id=last_pickup_id)


def make_idle_logic_post_ready(prm=None) -> BrainLogic:
    """BrainLogic in stable post-/ready IDLE state. The PRM is used only
    during setup; tests supply their own PRM in later snapshots."""
    if prm is None:
        prm = make_prm()
    logic = BrainLogic(BrainLogicConfig())
    action = logic.step(make_snapshot(prm=prm), make_events(new_initialpose=True))
    assert action.kind == 'publish_ready', \
        f'helper setup expected publish_ready, got {action.kind}'
    return logic


# --- tests ------------------------------------------------------------------

def test_init_blocked_no_initialpose():
    logic = BrainLogic(BrainLogicConfig())
    action = logic.step(make_snapshot(initialpose_received=False), make_events())
    assert action.kind == 'noop', action.kind
    assert logic.fsm == 'INIT', logic.fsm


def test_initialpose_with_prm_publishes_ready_same_tick():
    logic = BrainLogic(BrainLogicConfig())
    action = logic.step(make_snapshot(), make_events(new_initialpose=True))
    assert action.kind == 'publish_ready', action.kind
    assert logic.fsm == 'IDLE', logic.fsm


def test_re_initialpose_does_not_re_publish_ready():
    logic = BrainLogic(BrainLogicConfig())
    logic.step(make_snapshot(), make_events(new_initialpose=True))
    action = logic.step(make_snapshot(), make_events(new_initialpose=True))
    assert action.kind == 'noop', action.kind


def test_idle_with_rides_but_empty_prm_is_noop():
    logic = make_idle_logic_post_ready()
    snap = make_snapshot(prm=([], {}),
                         game_rides=[make_ride(0.4, 0.4, 0.95, 0.05)])
    action = logic.step(snap, make_events())
    assert action.kind == 'noop', action.kind
    assert logic.fsm == 'IDLE', logic.fsm


def test_idle_with_no_rides_is_noop():
    logic = make_idle_logic_post_ready()
    action = logic.step(make_snapshot(), make_events())
    assert action.kind == 'noop', action.kind
    assert action.log == 'no rides', action.log


def test_idle_with_rides_emits_send_goal():
    logic = make_idle_logic_post_ready()
    snap = make_snapshot(game_rides=[make_ride(0.4, 0.4, 0.95, 0.05)])
    action = logic.step(snap, make_events())
    assert action.kind == 'send_goal', action.kind
    assert (action.goal_x, action.goal_y) == (0.5, 0.5), \
        (action.goal_x, action.goal_y)
    expected_theta = math.atan2(0.4 - 0.5, 0.4 - 0.5)
    assert abs(action.goal_theta - expected_theta) < 1e-9, action.goal_theta
    assert logic.fsm == 'DRIVING', logic.fsm


def test_driving_pickup_before_goal_does_not_advance():
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    cursor_before = logic.plan_cursor
    action = logic.step(
        make_snapshot(game_rides=[ride], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s - 0.01))
    assert action.kind == 'noop', action.kind
    assert logic.plan_cursor == cursor_before, logic.plan_cursor
    assert logic.fsm == 'DRIVING', logic.fsm


def test_driving_pickup_after_goal_advances():
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    cursor_before = logic.plan_cursor
    logic.step(make_snapshot(game_rides=[ride], now_s=2.0),
               make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.plan_cursor == cursor_before + 1, logic.plan_cursor
    assert logic.fsm == 'IDLE', logic.fsm


def test_advance_then_same_snap_node_republishes():
    prm = make_prm(collision=True)
    logic = make_idle_logic_post_ready(prm=prm)
    ride = make_ride(0.95, 1.0, 1.05, 1.0)   # both snap to (1, 1)
    a1 = logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=1.0),
                    make_events())
    assert a1.kind == 'send_goal', a1.kind
    assert (a1.goal_x, a1.goal_y) == (1.0, 1.0), (a1.goal_x, a1.goal_y)
    a2 = logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=2.0),
                    make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert a2.kind == 'noop', a2.kind
    assert logic.fsm == 'IDLE', logic.fsm
    a3 = logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=3.0),
                    make_events())
    assert a3.kind == 'send_goal', a3.kind
    assert (a3.goal_x, a3.goal_y) == (1.0, 1.0), (a3.goal_x, a3.goal_y)


def test_solver_carry_aware():
    logic = make_idle_logic_post_ready()
    carried = make_ride(0.5, 0.5, 1.0, 1.0)
    pending = make_ride(1.0, 0.0, 0.5, 1.5)
    logic.step(make_snapshot(game_rides=[pending], cab_rides=[carried]),
               make_events())
    seq = logic.plan_seq
    assert seq is not None and seq[0] == ('start', -1, (0.0, 0.0)), seq
    carried_idx, pending_idx = 0, 1   # all_rides = carried + pending
    assert not any(s[0] == 'pickup' and s[1] == carried_idx for s in seq), seq
    dropoffs_carried = [i for i, s in enumerate(seq)
                        if s[0] == 'dropoff' and s[1] == carried_idx]
    assert len(dropoffs_carried) == 1, dropoffs_carried
    pu = next(i for i, s in enumerate(seq)
              if s[0] == 'pickup' and s[1] == pending_idx)
    do = next(i for i, s in enumerate(seq)
              if s[0] == 'dropoff' and s[1] == pending_idx)
    assert pu < do, (pu, do)


def test_dedup_same_goal_doesnt_republish():
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    action = logic.step(make_snapshot(game_rides=[ride], now_s=2.0),
                        make_events())
    assert action.kind == 'noop', action.kind


def test_logic_telemetry_keyset():
    logic = BrainLogic(BrainLogicConfig())
    keys = set(logic.telemetry().keys())
    assert keys == {'leg_state', 'leg_state_since_ns', 'current_target',
                    'plan', 'graph', 'ride_labels'}, keys
    assert 'fsm' not in keys
    assert 'fsm_since_s' not in keys
    assert 'goal_sent_s' not in keys


def test_no_ros_imports():
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    module_path = os.path.join(repo_root, 'project', 'lowlevel', 'brain_logic.py')
    blacklist = {'rclpy', 'geometry_msgs', 'nav_msgs', 'std_msgs',
                 'visualization_msgs', 'game_msgs'}
    tree = ast.parse(open(module_path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                assert root not in blacklist \
                    and not alias.name.startswith('project.nodes.'), \
                    f'forbidden import: {alias.name}'
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            root = node.module.split('.')[0]
            assert root not in blacklist \
                and not node.module.startswith('project.nodes.'), \
                f'forbidden from-import: {node.module}'
    result = subprocess.run(
        [sys.executable, '-c',
         "import sys; import project.lowlevel.brain_logic; "
         "assert 'rclpy' not in sys.modules; "
         "assert 'geometry_msgs' not in sys.modules; "
         "assert 'std_msgs' not in sys.modules"],
        env={**os.environ, 'PYTHONPATH': repo_root},
        cwd=repo_root, check=False, capture_output=True, text=True)
    assert result.returncode == 0, f'subprocess import failed: {result.stderr}'


def test_wire_payload_schema_byte_compatible():
    logic = BrainLogic(BrainLogicConfig())
    logic_tel = logic.telemetry()
    brain_state = {
        'play_game':            True,
        'initialpose_received': False,
        'goal_sent_s':          0.0,
        'game':                 None,
        'recent_pickups':       [],
        'prm_node_count':       0,
        'prm_edge_count':       0,
    }
    payload = build_wire_payload(logic_tel, brain_state, now_ns=1_000_000_000)
    expected_keys = {
        'leg_state', 'leg_state_since_ns', 't_ns', 'play_game',
        'initialpose_received', 'goal_sent_age_s', 'game',
        'recent_pickups', 'graph', 'current_target', 'plan', 'ride_labels'}
    assert set(payload.keys()) == expected_keys, \
        f'wire schema drift: got {set(payload.keys()) ^ expected_keys}'


TESTS = [
    test_init_blocked_no_initialpose,
    test_initialpose_with_prm_publishes_ready_same_tick,
    test_re_initialpose_does_not_re_publish_ready,
    test_idle_with_rides_but_empty_prm_is_noop,
    test_idle_with_no_rides_is_noop,
    test_idle_with_rides_emits_send_goal,
    test_driving_pickup_before_goal_does_not_advance,
    test_driving_pickup_after_goal_advances,
    test_advance_then_same_snap_node_republishes,
    test_solver_carry_aware,
    test_dedup_same_goal_doesnt_republish,
    test_logic_telemetry_keyset,
    test_no_ros_imports,
    test_wire_payload_schema_byte_compatible,
]


def main():
    ok, fail = 0, []
    for t in TESTS:
        try:
            t()
            ok += 1
            print(f'  OK   {t.__name__}')
        except AssertionError as e:
            fail.append(t.__name__)
            print(f'  FAIL {t.__name__}: {e}')
    print(f'\n{ok}/{len(TESTS)} passed')
    sys.exit(0 if not fail else 1)


if __name__ == '__main__':
    main()
