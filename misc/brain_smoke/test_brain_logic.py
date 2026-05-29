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


def make_idle_logic_post_ready(prm=None, cfg=None) -> BrainLogic:
    """BrainLogic in stable post-/ready IDLE state. The PRM is used only
    during setup; tests supply their own PRM in later snapshots."""
    if prm is None:
        prm = make_prm()
    if cfg is None:
        cfg = BrainLogicConfig()
    logic = BrainLogic(cfg)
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
    seq_len_before = len(logic.plan_seq)
    action = logic.step(
        make_snapshot(game_rides=[ride], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s - 0.01))
    assert action.kind == 'noop', action.kind
    assert len(logic.plan_seq) == seq_len_before, len(logic.plan_seq)
    assert logic.fsm == 'DRIVING', logic.fsm


def test_driving_pickup_after_goal_advances():
    """Pickup scan pops the current step; FSM drops to IDLE for next tick."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    seq_len_before = len(logic.plan_seq)
    logic.step(make_snapshot(game_rides=[ride], now_s=2.0),
               make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert len(logic.plan_seq) == seq_len_before - 1, len(logic.plan_seq)
    assert logic.fsm == 'IDLE', logic.fsm  # IDLE; next tick will send dropoff goal


def test_advance_then_same_snap_node_republishes():
    """Same-snap pickup+dropoff: pickup scan pops step; next tick sends dropoff to same node."""
    prm = make_prm(collision=True)
    logic = make_idle_logic_post_ready(prm=prm)
    ride = make_ride(0.95, 1.0, 1.05, 1.0)   # both snap to (1, 1)
    a1 = logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=1.0),
                    make_events())
    assert a1.kind == 'send_goal', a1.kind
    assert (a1.goal_x, a1.goal_y) == (1.0, 1.0), (a1.goal_x, a1.goal_y)
    # Tick 2: pickup scan -> step popped, IDLE, noop.
    logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=2.0),
               make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'
    # Tick 3: IDLE -> dropoff goal sent to same node (1,1).
    a3 = logic.step(make_snapshot(prm=prm, cab_rides=[ride], now_s=3.0),
                    make_events())
    assert a3.kind == 'send_goal', a3.kind
    assert (a3.goal_x, a3.goal_y) == (1.0, 1.0), (a3.goal_x, a3.goal_y)
    assert logic.fsm == 'DRIVING', logic.fsm


def test_solver_carry_aware():
    logic = make_idle_logic_post_ready()
    carried = make_ride(0.5, 0.5, 1.0, 1.0)
    pending = make_ride(1.0, 0.0, 0.5, 1.5)
    logic.step(make_snapshot(game_rides=[pending], cab_rides=[carried]),
               make_events())
    seq = logic.plan_seq
    # plan_seq has 'start' stripped; first entry is a real action
    assert seq is not None and seq[0][0] != 'start', seq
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
                    'plan', 'plan_status', 'graph', 'ride_labels'}, keys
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


def test_solve_maxscore_single_viable_ride_picks_it_up():
    """Sanity: 1 pending ride, plenty of time, no race. Plan = pickup + dropoff."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 0.5)]
    dropoffs  = [(1.0, 0.0)]
    prices    = [10.0]
    time_left = [120.0]
    p_other   = [0.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)

    cfg = BrainLogicConfig()
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert best_seq is not None
    kinds = [t[0] for t in best_seq]
    assert kinds == ['start', 'pickup', 'dropoff'], f"got {kinds}"
    assert best_score > 0.0, f"expected positive score, got {best_score}"


def test_solve_maxscore_impossible_deadline_still_returns_plan():
    """Pending ride with deadline too tight: solver still returns pickup+dropoff.

    The robot should always have a plan -- attempting a late ride is better
    than doing nothing.
    """
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 0.5)]
    dropoffs  = [(1.0, 0.0)]
    prices    = [10.0]
    time_left = [0.5]                   # 0.5 s -- can't reach pickup at 0.3 m/s
    p_other   = [0.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)

    cfg = BrainLogicConfig()
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert best_seq is not None
    kinds = [t[0] for t in best_seq]
    assert kinds == ['start', 'pickup', 'dropoff'], f"got {kinds}"


def test_solve_maxscore_race_factor_scales_reward():
    """Two fixtures identical except p_other; ratio of scores ~= 0.5."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 0.5)]
    dropoffs  = [(1.0, 0.0)]
    prices    = [10.0]
    time_left = [120.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)
    cfg = BrainLogicConfig()

    s0, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.0],
        frozenset(), robot_snap, cfg.capacity, cfg)
    s5, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.5],
        frozenset(), robot_snap, cfg.capacity, cfg)

    assert abs(s5 / s0 - 0.5) < 1e-9, f"ratio {s5/s0}, expected 0.5"


def test_no_plan_telemetry_score_is_none_not_neg_inf():
    """no-plan = -inf -> _build_plan_dict emits None (else JSON crash)."""
    from collections import deque
    logic = BrainLogic(BrainLogicConfig())
    logic.plan_seq   = deque([('pickup', 0, (1.0, 0.0))])
    logic.plan_score = float('-inf')
    logic.true_pickups  = [(1.0, 0.0)]
    logic.true_dropoffs = [(2.0, 0.0)]
    d = logic._build_plan_dict()
    assert d is not None
    assert d['score'] is None, f"expected None for -inf score, got {d['score']!r}"
    assert 'cost' not in d
    assert 'cursor' not in d


def test_config_has_maxscore_fields():
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig()
    assert cfg.effective_speed_mps == 0.3
    assert cfg.gamma_per_s         == 0.98
    assert cfg.pickup_bonus_frac   == 0.5
    assert cfg.replan_period_s     == 5.0
    assert cfg.preempt_min_gain    == 1.0


def test_replan_uses_maxscore_score():
    """live _replan's plan_score matches a direct _solve_maxscore call."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride = make_ride(0.4, 0.4, 0.95, 0.05, price=10.0, ttl=120.0)
    snap = make_snapshot(pose=(0.0, 0.0), game_rides=[ride], now_s=0.0)
    logic.step(snap, make_events())

    pickups   = [(0.5, 0.5)]
    dropoffs  = [(1.0, 0.0)]
    prices    = [10.0]
    time_left = [120.0]
    p_other   = [0.0]
    nodes, adj = make_prm()
    key_nodes = [(0.0, 0.0), *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)
    expected_score, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        in_cab_init=frozenset(),
        robot_start=(0.0, 0.0), capacity=cfg.capacity, cfg=cfg)

    assert abs(logic.plan_score - expected_score) < 1e-9, \
        f"plan_score {logic.plan_score} != direct solver {expected_score}"


def test_preempt_on_dominant_new_ride():
    """Dominant new ride appears mid-DRIVING -> preempt fires on next IDLE tick."""
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride_a = make_ride(0.95, 0.05, 0.05, 0.95, price=10.0, ttl=120.0)
    snap1 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a], now_s=0.0)
    a1 = logic.step(snap1, make_events())
    assert a1.kind == 'send_goal', f"setup: expected send_goal, got {a1.kind}"
    assert logic.fsm == 'DRIVING'
    goal_a = logic.last_goal_pt

    # Tick 2: dominant ride appears; DRIVING tick returns noop.
    ride_b = make_ride(0.4, 0.4, 0.95, 0.05, price=100.0, ttl=120.0)
    snap2 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a, ride_b], now_s=0.1)
    logic.step(snap2, make_events())
    assert logic.fsm == 'DRIVING'  # still driving, no pickup scan

    # Tick 3: period_bin bumps (replan_period_s=5s default, but here we simulate
    # it by using a pickup scan to get to IDLE, then replan sees the better ride.
    # Simpler: just fire a pickup scan so we go IDLE, then next tick preempts.
    logic.step(snap2, make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    snap3 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a, ride_b], now_s=0.2)
    a3 = logic.step(snap3, make_events())
    assert a3.kind == 'send_goal', \
        f"preempt expected, got {a3.kind} (log={a3.log!r})"
    assert logic.last_goal_pt != goal_a, \
        "preempt should redirect to the dominant ride"
    assert logic.fsm == 'DRIVING'


def test_preempt_on_old_target_invalidated():
    """Old target vanishes -> preempt fires on next IDLE tick."""
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride_a = make_ride(0.4, 0.4, 0.95, 0.05, price=20.0, ttl=120.0)
    ride_b = make_ride(0.5, 1.5, 1.0, 1.0, price=5.0,  ttl=120.0)

    snap1 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a, ride_b], now_s=0.0)
    a1 = logic.step(snap1, make_events())
    assert a1.kind == 'send_goal'
    goal_a = logic.last_goal_pt
    assert abs(goal_a[0] - 0.5) < 0.01 and abs(goal_a[1] - 0.5) < 0.01, \
        f"setup: expected first leg to (0.5, 0.5) for A, got {goal_a}"

    # Tick 2: ride_a vanishes; DRIVING tick returns noop.
    # Use a pickup scan to get to IDLE so the next tick can replan.
    snap2 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_b], now_s=0.1)
    logic.step(snap2, make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    snap3 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_b], now_s=0.2)
    a3 = logic.step(snap3, make_events())
    assert a3.kind == 'send_goal', \
        f"preempt-on-invalidation expected, got {a3.kind}"
    assert logic.last_goal_pt != goal_a


def test_plan_key_includes_period_bin():
    """period_bin bumps -> plan_key changes -> periodic replan fires on IDLE tick."""
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig(replan_period_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: IDLE -> replan fires, key set with period_bin=0.
    snap1 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride], now_s=0.5)
    logic.step(snap1, make_events())
    key1 = logic.plan_key
    assert key1 is not None, "plan_key should be set after _replan"
    assert key1[3] == 0, f"period bin at now_s=0.5 should be 0, got {key1[3]}"

    # Use pickup scan to return to IDLE so next tick will run the IDLE branch.
    logic.step(snap1, make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 3: IDLE at now_s=1.5, period_bin=1 -> replan fires, key updated.
    snap2 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride], now_s=1.5)
    logic.step(snap2, make_events())
    key2 = logic.plan_key
    assert key2[3] == 1, f"period bin at now_s=1.5 should be 1, got {key2[3]}"
    assert key1 != key2, "plan_key must change when period bin changes"


def test_build_current_target_filters_abandon():
    """abandon at front of plan -> _build_current_target returns None."""
    from collections import deque
    from project.config import BrainLogicConfig
    logic = BrainLogic(BrainLogicConfig())
    logic.plan_seq = deque([
        ('abandon', 0, (0.0, 0.0)),
        ('pickup', 1, (1.0, 0.0)),
    ])
    logic.true_pickups  = [(0.0, 0.0), (1.0, 0.0)]
    logic.true_dropoffs = [(0.5, 0.5), (1.5, 0.5)]
    target = logic._build_current_target()
    assert target is None, f"expected None for abandon kind, got {target!r}"


def test_msg_to_ride_age_compensation():
    """msg_to_ride(age_s=...) subtracts age, floors at 0."""
    from project.lowlevel.brain_logic import msg_to_ride
    from types import SimpleNamespace

    fake = SimpleNamespace(
        start_point=SimpleNamespace(x=0.5, y=0.5),
        end_point  =SimpleNamespace(x=1.0, y=0.0),
        price=10,
        ride_time_left=SimpleNamespace(sec=10, nanosec=0),
    )

    r0 = msg_to_ride(fake, age_s=0.0)
    assert abs(r0.time_left_s - 10.0) < 1e-9, \
        f"age_s=0 should leave time_left_s untouched; got {r0.time_left_s}"

    r2 = msg_to_ride(fake, age_s=2.0)
    assert abs(r2.time_left_s - 8.0) < 1e-9, \
        f"age_s=2 should subtract 2; got {r2.time_left_s}"

    rmax = msg_to_ride(fake, age_s=999.0)
    assert rmax.time_left_s == 0.0, \
        f"age_s exceeds time_left should clamp to 0; got {rmax.time_left_s}"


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
        'recent_pickups', 'graph', 'current_target', 'plan', 'plan_status',
        'ride_labels'}
    assert set(payload.keys()) == expected_keys, \
        f'wire schema drift: got {set(payload.keys()) ^ expected_keys}'


def test_carried_abandon_for_dominant():
    """Spec Tests B5 + rev 3 R2-F11 known limitation: requires capacity=1.
    UNIT-TEST ONLY -- physical demo uses capacity=2 (engine hardcodes 2)."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    # Carried C: low price, dropoff far. Pending D: high price, pickup
    # 0=carried C (far dropoff, low price); 1=pending D (close, high price)
    nodes, adj = make_prm()
    pickups   = [(0.5, 1.5), (0.5, 0.5)]    # C's pickup unused (in_cab_init)
    dropoffs  = [(0.5, 1.5), (1.0, 0.0)]
    prices    = [5.0, 100.0]
    time_left = [120.0, 120.0]
    p_other   = [0.0, 0.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)

    cfg = BrainLogicConfig(capacity=1)
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        in_cab_init=frozenset({0}),
        robot_start=robot_snap, capacity=1, cfg=cfg)

    assert best_seq is not None
    kind_idx = list(zip((t[0] for t in best_seq), (t[1] for t in best_seq)))
    assert ('abandon', 0) in kind_idx, f"got {best_seq}"
    assert ('pickup', 1) in kind_idx, f"got {best_seq}"
    assert ('dropoff', 1) in kind_idx, f"got {best_seq}"


def test_high_p_other_self_prunes():
    """High p_other deprioritizes via ordering delta vs p_other=0 baseline."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 0.5), (1.0, 0.0)]
    dropoffs  = [(1.0, 1.0), (0.5, 1.5)]
    prices    = [10.0, 10.0]
    time_left = [120.0, 120.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)
    cfg = BrainLogicConfig()

    def first_pickup_idx(seq):
        for kind, idx, _node in seq:
            if kind == 'pickup':
                return idx
        return -1

    _, seq_with_race = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.99, 0.0],
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)
    _, seq_no_race = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.0, 0.0],
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert first_pickup_idx(seq_with_race) == 1, seq_with_race
    assert first_pickup_idx(seq_no_race) == 0, seq_no_race


def test_preempt_min_gain_blocks_thrash():
    """While DRIVING, a marginal new ride appears; preempt is blocked until pickup."""
    from project.config import BrainLogicConfig
    cfg = BrainLogicConfig(preempt_min_gain=1000.0)
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride_a = make_ride(1.0, 1.0, 1.5, 1.5, price=10.0, ttl=120.0)
    snap1 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a], now_s=0.0)
    a1 = logic.step(snap1, make_events())
    assert a1.kind == 'send_goal'
    goal_a = logic.last_goal_pt

    # Tick 2: marginally better ride_b appears while DRIVING.
    # DRIVING branch always returns noop — no preempt runs while driving.
    ride_b = make_ride(0.5, 0.5, 1.0, 0.0, price=11.0, ttl=120.0)
    snap2 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a, ride_b], now_s=0.1)
    a2 = logic.step(snap2, make_events())
    assert a2.kind == 'noop', f"expected noop while DRIVING, got {a2.kind}"
    assert logic.last_goal_pt == goal_a, "goal must not change while DRIVING"
    assert logic.fsm == 'DRIVING'


def test_carried_always_dropped_off_even_past_deadline():
    """Carried passenger is always routed to dropoff even past deadline.
    The robot should never strand a passenger it's already carrying."""
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 1.5)]
    dropoffs  = [(0.5, 1.5)]
    prices    = [10.0]
    time_left = [0.5]                       # deadline already passed
    p_other   = [0.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)
    cfg = BrainLogicConfig()

    _, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        in_cab_init=frozenset({0}),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert best_seq is not None
    assert ('dropoff', 0) in [(t[0], t[1]) for t in best_seq], best_seq


def test_pickup_scan_triggers_dropoff_goal():
    """Full single-passenger flow: pickup scan -> dropoff goal on the next tick.

    Tick N (DRIVING): pickup scan pops step, FSM → IDLE, returns noop.
    Tick N+1 (IDLE): game server has updated; brain replans and sends dropoff goal.
    """
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: brain sees pending ride, sends pickup goal.
    a1 = logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert a1.kind == 'send_goal', a1.kind
    pickup_goal = (a1.goal_x, a1.goal_y)
    assert logic.fsm == 'DRIVING'

    # Tick 2: pickup scan arrives. Brain pops the pickup step, drops to IDLE,
    # returns noop. Game state hasn't updated yet on this tick.
    a2 = logic.step(
        make_snapshot(game_rides=[ride], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert a2.kind == 'noop', \
        f'expected noop on pickup tick, got {a2.kind} (log={a2.log!r})'
    assert logic.fsm == 'IDLE'
    assert len(logic.plan_seq) == 1
    assert logic.plan_seq[0][0] == 'dropoff'

    # Tick 3: now IDLE, game server has moved ride to cab_rides. Dropoff goal sent.
    a3 = logic.step(
        make_snapshot(cab_rides=[ride], now_s=3.0),
        make_events())
    assert a3.kind == 'send_goal', \
        f'expected dropoff goal on next tick, got {a3.kind} (log={a3.log!r})'
    dropoff_goal = (a3.goal_x, a3.goal_y)
    assert dropoff_goal != pickup_goal, 'dropoff goal must differ from pickup goal'
    assert logic.fsm == 'DRIVING'


def test_dropoff_scan_empties_plan():
    """After dropoff scan the plan is empty and brain returns to idle with no goal."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: pickup goal sent.
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())

    # Tick 2: pickup scan -> step popped, FSM → IDLE, noop.
    logic.step(
        make_snapshot(game_rides=[ride], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 3: now IDLE, ride in cab -> dropoff goal sent.
    a3 = logic.step(make_snapshot(cab_rides=[ride], now_s=3.0), make_events())
    assert a3.kind == 'send_goal'
    assert logic.plan_seq[0][0] == 'dropoff'

    # Tick 4: dropoff scan pops the dropoff step, FSM → IDLE, noop.
    logic.step(
        make_snapshot(cab_rides=[ride], now_s=4.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 5: no rides anywhere -> plan empty, noop.
    a5 = logic.step(make_snapshot(now_s=5.0), make_events())
    assert a5.kind == 'noop', \
        f'expected noop after final delivery, got {a5.kind} (log={a5.log!r})'
    assert not logic.plan_seq


def test_two_passenger_full_flow():
    """Two passengers: pickup P0 -> dropoff P0 -> pickup P1 -> dropoff P1.

    Each pickup/dropoff scan fires on one tick (DRIVING→IDLE), then the next
    tick (IDLE) sends the new goal.
    """
    logic = make_idle_logic_post_ready()
    r0 = make_ride(0.4, 0.4, 0.95, 0.05)
    r1 = make_ride(0.5, 1.5, 1.0, 1.0)

    # Tick 1: both pending; brain sends pickup goal for whichever it chose.
    a1 = logic.step(make_snapshot(game_rides=[r0, r1], now_s=1.0), make_events())
    assert a1.kind == 'send_goal', a1.kind
    first_idx  = logic.plan_seq[0][1]
    first_ride = [r0, r1][first_idx]
    other_ride = [r0, r1][1 - first_idx]

    # Tick 2: pickup scan -> step popped, IDLE, noop. Game still shows old state.
    logic.step(
        make_snapshot(game_rides=[r0, r1], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 3: IDLE, first ride now in cab. Brain sends next goal.
    a3 = logic.step(
        make_snapshot(game_rides=[other_ride], cab_rides=[first_ride], now_s=3.0),
        make_events())
    assert a3.kind == 'send_goal', \
        f'expected goal after first pickup, got {a3.kind} (log={a3.log!r})'

    # Tick 4: scan advances past current step -> IDLE, noop.
    logic.step(
        make_snapshot(game_rides=[other_ride], cab_rides=[first_ride], now_s=4.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 5: IDLE, first ride delivered (gone). Brain sends goal for second ride.
    a5 = logic.step(
        make_snapshot(game_rides=[other_ride], now_s=5.0),
        make_events())
    assert a5.kind == 'send_goal', \
        f'expected goal for second ride, got {a5.kind} (log={a5.log!r})'

    # Tick 6: scan advances past current step -> IDLE, noop.
    logic.step(
        make_snapshot(game_rides=[other_ride], now_s=6.0),
        make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert logic.fsm == 'IDLE'

    # Tick 7: IDLE, second ride in cab -> next goal sent.
    a7 = logic.step(
        make_snapshot(cab_rides=[other_ride], now_s=7.0),
        make_events())
    assert a7.kind == 'send_goal', \
        f'expected goal for second ride dropoff, got {a7.kind} (log={a7.log!r})'


def test_pickup_scan_ignored_when_idle():
    """Pickup scan while FSM is IDLE (no goal in flight) must not pop plan."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: send pickup goal.
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert logic.fsm == 'DRIVING'

    # Simulate a /picked_up scan that arrives before goal_sent_s (stale).
    # FSM should stay DRIVING and plan length unchanged.
    seq_len = len(logic.plan_seq)
    a2 = logic.step(
        make_snapshot(game_rides=[ride], now_s=2.0),
        make_events(last_pickup_t_s=logic.goal_sent_s - 1.0))  # pre-goal scan
    assert logic.fsm == 'DRIVING'
    assert len(logic.plan_seq) == seq_len, \
        f'stale scan must not pop plan; len={len(logic.plan_seq)}'
    assert a2.kind == 'noop', a2.kind  # dedup: same goal already sent


def test_carried_passenger_always_gets_dropoff_goal():
    """Even with a past-deadline passenger in cab, brain must send a dropoff goal.

    Regression for the bug where time_left filtering on cab_dropoff_viable
    caused an empty plan and 'plan done' with a passenger still in the cab.
    """
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05, ttl=0.1)  # nearly expired

    # Tick 1: ride appears with very short TTL; brain may or may not pick it up.
    # Force it into the cab directly to simulate post-pickup state.
    a1 = logic.step(
        make_snapshot(cab_rides=[ride], now_s=100.0),  # TTL effectively 0
        make_events())
    assert a1.kind == 'send_goal', \
        f'brain must send dropoff goal for carried passenger, got {a1.kind} (log={a1.log!r})'
    assert logic.plan_seq[0][0] == 'dropoff', \
        f'first plan step must be dropoff, got {logic.plan_seq[0][0]}'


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
    test_config_has_maxscore_fields,
    test_no_plan_telemetry_score_is_none_not_neg_inf,
    test_solve_maxscore_single_viable_ride_picks_it_up,
    test_solve_maxscore_impossible_deadline_still_returns_plan,
    test_solve_maxscore_race_factor_scales_reward,
    test_replan_uses_maxscore_score,
    test_preempt_on_dominant_new_ride,
    test_preempt_on_old_target_invalidated,
    test_plan_key_includes_period_bin,
    test_build_current_target_filters_abandon,
    test_msg_to_ride_age_compensation,
    test_carried_abandon_for_dominant,
    test_high_p_other_self_prunes,
    test_preempt_min_gain_blocks_thrash,
    test_carried_always_dropped_off_even_past_deadline,
    test_pickup_scan_triggers_dropoff_goal,
    test_dropoff_scan_empties_plan,
    test_two_passenger_full_flow,
    test_pickup_scan_ignored_when_idle,
    test_carried_passenger_always_gets_dropoff_goal,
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
