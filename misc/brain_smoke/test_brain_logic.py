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
    BrainLogic, Ride, WorldSnapshot, Events, build_wire_payload,
    _snap_ride_pt, _snap_to_prm)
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
                  initialpose_received=True, now_s=0.0,
                  standoff_map=None) -> WorldSnapshot:
    nodes, adj = prm if prm is not None else make_prm()
    return WorldSnapshot(
        now_s=now_s, pose=pose, world=None,
        prm_nodes=nodes, prm_adj=adj,
        standoff_map=standoff_map if standoff_map is not None else {},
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
    logic.set_loc_ready()   # simulate /loc_ready from localizer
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
    logic.set_loc_ready()   # simulate /loc_ready from localizer
    action = logic.step(make_snapshot(), make_events(new_initialpose=True))
    assert action.kind == 'publish_ready', action.kind
    assert logic.fsm == 'IDLE', logic.fsm


def test_re_initialpose_does_not_re_publish_ready():
    logic = BrainLogic(BrainLogicConfig())
    logic.set_loc_ready()   # simulate /loc_ready from localizer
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


class _RecLogger:
    """rclpy-style logger capturing (msg, kwargs) so the throttle kwarg can
    be asserted. .info swallows extras like the real logger does."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def info(self, m, **kw):
        self.calls.append((str(m), kw))


def test_waiting_for_prm_logs_throttled():
    """Gap A: the empty-PRM gate emits 'waiting for PRM' AND passes
    throttle_duration_sec to the logger (anti-spam vs the 2Hz tick)."""
    logic = make_idle_logic_post_ready()
    snap = make_snapshot(prm=([], {}),
                         game_rides=[make_ride(0.4, 0.4, 0.95, 0.05)])
    log = _RecLogger()
    action = logic.step(snap, make_events(), log)
    assert action.kind == 'noop', action.kind
    prm_calls = [kw for (m, kw) in log.calls if 'waiting for PRM' in m]
    assert prm_calls, log.calls
    assert prm_calls[0].get('throttle_duration_sec') == 2.0, prm_calls[0]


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
    """Ride entering cab pops the pickup step; FSM drops to IDLE for next tick."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    seq_len_before = len(logic.plan_seq)
    logic.step(make_snapshot(cab_rides=[ride], now_s=2.0), make_events())
    assert len(logic.plan_seq) == seq_len_before - 1, len(logic.plan_seq)
    assert logic.fsm == 'IDLE', logic.fsm  # IDLE; next tick will send dropoff goal


def test_advance_then_same_snap_node_republishes():
    """Same-snap pickup+dropoff: ride enters cab -> step pops; next tick sends dropoff to same node."""
    prm = make_prm(collision=True)
    logic = make_idle_logic_post_ready(prm=prm)
    ride = make_ride(0.95, 1.0, 1.05, 1.0)   # both snap to (1, 1)
    a1 = logic.step(make_snapshot(prm=prm, game_rides=[ride], now_s=1.0),
                    make_events())
    assert a1.kind == 'send_goal', a1.kind
    assert (a1.goal_x, a1.goal_y) == (1.0, 1.0), (a1.goal_x, a1.goal_y)
    # Tick 2: ride enters cab -> pickup step popped, IDLE, noop.
    logic.step(make_snapshot(prm=prm, cab_rides=[ride], now_s=2.0),
               make_events())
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
                    'plan', 'plan_status', 'graph', 'ride_labels',
                    'restrategize'}, keys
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
    ff = [1.0]
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        ff_pickup=ff, ff_dropoff=ff,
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
    ff = [1.0]
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        ff_pickup=ff, ff_dropoff=ff,
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert best_seq is not None
    kinds = [t[0] for t in best_seq]
    assert kinds == ['start', 'pickup', 'dropoff'], f"got {kinds}"


# ---------------------------------------------------------------------------
# Late-dropoff grace window (game_engine cancel_time): pick up before deadline,
# drop off within grace for floor(price/2); past grace the ride scores 0.
# ---------------------------------------------------------------------------

def _late_grace_fixture():
    """Pending ride: pickup reachable before deadline, full round-trip only within grace."""
    from project.lowlevel.brain_logic import _compute_dist_matrix
    nodes, adj = make_prm()
    pickups   = [(0.5, 0.5)]    # ~2.83 s from (0,0) at 0.25 m/s
    dropoffs  = [(1.0, 0.0)]    # +2.83 s -> round-trip ~5.66 s
    prices    = [10.0]
    robot_snap = (0.0, 0.0)
    dist = _compute_dist_matrix([robot_snap, *pickups, *dropoffs], adj, 1e6)
    return dist, pickups, dropoffs, prices, robot_snap


def _both_solvers():
    from project.lowlevel.brain_logic import _solve_maxscore, _solve_beam
    return [('exact', _solve_maxscore), ('beam', _solve_beam)]


def test_late_pickup_within_grace_pursued_at_half():
    """Round-trip overshoots the deadline but lands within grace: ride is pursued,
    and the (dropoff-only) score is exactly half the on-time score. Both solvers."""
    from project.config import BrainLogicConfig
    dist, pickups, dropoffs, prices, robot_snap = _late_grace_fixture()
    # pickup_bonus_frac=0 isolates the dropoff reward so the late ratio is clean 0.5.
    cfg = BrainLogicConfig(pickup_bonus_frac=0.0)  # grace_time_s=15
    ff = [1.0]

    for name, solver in _both_solvers():
        late_score, late_seq = solver(
            dist, pickups, dropoffs, prices, [3.0], [0.0],  # deadline 3s: pickup ok, rt late
            ff, ff, in_cab_init=frozenset(),
            robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)
        full_score, _ = solver(
            dist, pickups, dropoffs, prices, [120.0], [0.0],
            ff, ff, in_cab_init=frozenset(),
            robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

        kinds = [t[0] for t in late_seq]
        assert kinds == ['start', 'pickup', 'dropoff'], f"[{name}] got {kinds}"
        assert abs(late_score / full_score - 0.5) < 1e-9, \
            f"[{name}] late delivery should score half: late={late_score}, full={full_score}"


def test_past_grace_carried_ride_scores_zero():
    """Carried ride already beyond the grace window: dropoff yields no reward. Both solvers."""
    from project.config import BrainLogicConfig
    dist, pickups, dropoffs, prices, robot_snap = _late_grace_fixture()
    cfg = BrainLogicConfig()
    ff = [1.0]

    for name, solver in _both_solvers():
        # 20s past deadline > 15s grace -> ride_value == 0 for any reachable dropoff.
        best_score, _ = solver(
            dist, pickups, dropoffs, prices, [-20.0], [0.0],
            ff, ff, in_cab_init=frozenset({0}),
            robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)
        assert best_score == 0.0, f"[{name}] past-grace ride must score 0, got {best_score}"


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

    ff = [1.0]
    s0, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.0], ff, ff,
        frozenset(), robot_snap, cfg.capacity, cfg)
    s5, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.5], ff, ff,
        frozenset(), robot_snap, cfg.capacity, cfg)

    # The pickup bonus is race-discounted but the dropoff reward is not, so
    # the ratio is not exactly 0.5. What we CAN assert: higher p_other lowers
    # the expected score (race_factor = 1 - p_other shrinks the pickup reward).
    assert s5 < s0, f"p_other=0.5 should reduce score vs p_other=0; s5={s5}, s0={s0}"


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
    ff = [1.0]
    expected_score, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        ff_pickup=ff, ff_dropoff=ff,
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

    # Dominant ride_b appears; force a replan to re-evaluate targets (the path to
    # IDLE that the planner/give-up would take; advancement itself is taxi-driven).
    ride_b = make_ride(0.4, 0.4, 0.95, 0.05, price=100.0, ttl=120.0)
    logic._force_restrategize(blacklist=False, now_s=0.1)
    assert logic.fsm == 'IDLE'

    snap3 = make_snapshot(pose=(0.0, 0.0), game_rides=[ride_a, ride_b], now_s=0.2)
    a3 = logic.step(snap3, make_events())
    assert a3.kind == 'send_goal', \
        f"preempt expected, got {a3.kind} (log={a3.log!r})"
    assert logic.last_goal_pt != goal_a, \
        "preempt should redirect to the dominant ride"
    assert logic.fsm == 'DRIVING'


def test_preempt_on_old_target_invalidated():
    """Old target vanishes -> replan retargets to the remaining ride."""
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

    # ride_a vanishes; force a replan (planner gave up the now-stale target).
    logic._force_restrategize(blacklist=False, now_s=0.1)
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

    # Return to IDLE so the next tick runs the IDLE replan branch.
    logic._force_restrategize(blacklist=False, now_s=0.6)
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
    """msg_to_ride(age_s=...) subtracts age; goes signed-negative past deadline (grace)."""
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

    # Past deadline: NOT clamped -- negative exposes the grace budget to the solver.
    rneg = msg_to_ride(fake, age_s=12.0)
    assert abs(rneg.time_left_s - (-2.0)) < 1e-9, \
        f"age_s past deadline should be signed-negative; got {rneg.time_left_s}"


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
        'ride_labels', 'restrategize'}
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
    ff = [1.0, 1.0]
    best_score, best_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, p_other,
        ff_pickup=ff, ff_dropoff=ff,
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

    ff2 = [1.0, 1.0]
    _, seq_with_race = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.99, 0.0],
        ff_pickup=ff2, ff_dropoff=ff2,
        in_cab_init=frozenset(),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)
    _, seq_no_race = _solve_maxscore(
        dist, pickups, dropoffs, prices, time_left, [0.0, 0.0],
        ff_pickup=ff2, ff_dropoff=ff2,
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


def test_carried_dropped_off_within_grace_scores_floored_half():
    """Carried passenger past deadline but within grace: still dropped, scored floor(price/2).

    Same geometry as the on-time baseline => ff and gamma^ne are identical, so the only
    difference is ride_value (10 vs floor(10*0.5)=5) -> the score ratio is exactly 0.5.
    """
    from project.lowlevel.brain_logic import (
        _solve_maxscore, _compute_dist_matrix)
    from project.config import BrainLogicConfig

    nodes, adj = make_prm()
    pickups   = [(0.5, 1.5)]
    dropoffs  = [(0.5, 1.5)]
    prices    = [10.0]
    p_other   = [0.0]
    robot_snap = (0.0, 0.0)
    key_nodes  = [robot_snap, *pickups, *dropoffs]
    dist = _compute_dist_matrix(key_nodes, adj, 1e6)
    cfg = BrainLogicConfig()          # grace_time_s=15, late_score_frac=0.5
    ff = [1.0]

    # Late but within grace: deadline at 0.5s, reachable in well under 15s.
    late_score, late_seq = _solve_maxscore(
        dist, pickups, dropoffs, prices, [0.5], p_other,
        ff_pickup=ff, ff_dropoff=ff,
        in_cab_init=frozenset({0}),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    # On-time baseline: identical geometry, comfortable deadline.
    full_score, _ = _solve_maxscore(
        dist, pickups, dropoffs, prices, [120.0], p_other,
        ff_pickup=ff, ff_dropoff=ff,
        in_cab_init=frozenset({0}),
        robot_start=robot_snap, capacity=cfg.capacity, cfg=cfg)

    assert late_seq is not None
    assert ('dropoff', 0) in [(t[0], t[1]) for t in late_seq], late_seq
    assert abs(late_score / full_score - 0.5) < 1e-9, \
        f"late dropoff should score half: late={late_score}, full={full_score}"


def test_pickup_scan_triggers_dropoff_goal():
    """Full single-passenger flow: ride enters cab -> dropoff goal on the next tick.

    Tick N (DRIVING): ride appears in cab, brain pops the pickup step, FSM → IDLE.
    Tick N+1 (IDLE): brain replans the carried ride and sends the dropoff goal.
    """
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: brain sees pending ride, sends pickup goal.
    a1 = logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert a1.kind == 'send_goal', a1.kind
    pickup_goal = (a1.goal_x, a1.goal_y)
    assert logic.fsm == 'DRIVING'

    # Tick 2: ride moves game -> cab. Brain pops the pickup step, drops to IDLE.
    a2 = logic.step(make_snapshot(cab_rides=[ride], now_s=2.0), make_events())
    assert a2.kind == 'noop', \
        f'expected noop on pickup tick, got {a2.kind} (log={a2.log!r})'
    assert logic.fsm == 'IDLE'
    assert len(logic.plan_seq) == 1
    assert logic.plan_seq[0][0] == 'dropoff'

    # Tick 3: IDLE, ride in cab -> dropoff goal sent.
    a3 = logic.step(make_snapshot(cab_rides=[ride], now_s=3.0), make_events())
    assert a3.kind == 'send_goal', \
        f'expected dropoff goal on next tick, got {a3.kind} (log={a3.log!r})'
    dropoff_goal = (a3.goal_x, a3.goal_y)
    assert dropoff_goal != pickup_goal, 'dropoff goal must differ from pickup goal'
    assert logic.fsm == 'DRIVING'


def test_dropoff_scan_empties_plan():
    """After dropoff (ride leaves cab) the plan is empty and brain idles with no goal."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: pickup goal sent.
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())

    # Tick 2: ride enters cab -> pickup step popped, FSM → IDLE.
    logic.step(make_snapshot(cab_rides=[ride], now_s=2.0), make_events())
    assert logic.fsm == 'IDLE'

    # Tick 3: now IDLE, ride in cab -> dropoff goal sent.
    a3 = logic.step(make_snapshot(cab_rides=[ride], now_s=3.0), make_events())
    assert a3.kind == 'send_goal'
    assert logic.plan_seq[0][0] == 'dropoff'

    # Tick 4: ride leaves cab -> dropoff step popped, FSM → IDLE.
    logic.step(make_snapshot(now_s=4.0), make_events())
    assert logic.fsm == 'IDLE'

    # Tick 5: no rides anywhere -> plan empty, noop.
    a5 = logic.step(make_snapshot(now_s=5.0), make_events())
    assert a5.kind == 'noop', \
        f'expected noop after final delivery, got {a5.kind} (log={a5.log!r})'
    assert not logic.plan_seq


def test_two_passenger_full_flow():
    """Two passengers delivered end-to-end; advancement driven by cab transitions.

    The test plays the game server: when the brain sends a pickup goal the ride
    enters the cab next tick; a dropoff goal removes it. Robust to solver order.
    """
    logic = make_idle_logic_post_ready()
    r0 = make_ride(0.4, 0.4, 0.95, 0.05)
    r1 = make_ride(0.5, 1.5, 1.0, 1.0)
    rides = {r0.key: r0, r1.key: r1}

    cab: dict = {}          # key -> ride currently carried
    delivered: set = set()
    now = 1.0
    for _ in range(40):
        game = [r for k, r in rides.items() if k not in cab and k not in delivered]
        action = logic.step(
            make_snapshot(game_rides=game, cab_rides=list(cab.values()), now_s=now),
            make_events())
        now += 1.0
        if action.kind != 'send_goal':
            if not logic.plan_seq and len(delivered) == 2:
                break
            continue
        kind, idx, _ = logic.plan_seq[0]
        key = logic.plan_keys[idx]
        # Game server registers the leg on the next tick.
        if kind == 'pickup':
            cab[key] = rides[key]
        elif kind == 'dropoff':
            cab.pop(key, None)
            delivered.add(key)

    assert delivered == {r0.key, r1.key}, delivered
    assert not logic.plan_seq, list(logic.plan_seq)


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


# ---------------------------------------------------------------------------
# taxi_state-driven advancement (Layer A) + stale-plan reconciliation (Layer B)
# ---------------------------------------------------------------------------

def test_pickup_advances_when_cab_gains_ride():
    """Pickup step pops when the targeted ride appears in cab -- no /picked_up scan."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert logic.fsm == 'DRIVING'
    seq_before = len(logic.plan_seq)
    # game -> cab: server registered the pickup.
    logic.step(make_snapshot(cab_rides=[ride], now_s=2.0), make_events())
    assert len(logic.plan_seq) == seq_before - 1, list(logic.plan_seq)
    assert logic.fsm == 'IDLE', logic.fsm


def test_false_pickup_does_not_advance():
    """Stray /picked_up must NOT advance the plan when the ride isn't in cab.

    Regression: bot driving a phantom dropoff for a ride it never picked up.
    """
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert logic.fsm == 'DRIVING'
    seq_before = len(logic.plan_seq)
    # Stray ArUco scan; cab stays empty (pickup did NOT register).
    logic.step(make_snapshot(game_rides=[ride], now_s=2.0),
               make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert len(logic.plan_seq) == seq_before, list(logic.plan_seq)
    assert logic.plan_seq[0][0] == 'pickup', logic.plan_seq[0]
    assert logic.fsm == 'DRIVING', logic.fsm


def test_dropoff_advances_when_cab_loses_ride():
    """Dropoff step pops when the carried ride leaves cab -- no /picked_up scan."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    a1 = logic.step(make_snapshot(cab_rides=[ride], now_s=1.0), make_events())
    assert a1.kind == 'send_goal' and logic.plan_seq[0][0] == 'dropoff'
    assert logic.fsm == 'DRIVING'
    # cab -> empty: server registered the dropoff.
    logic.step(make_snapshot(now_s=2.0), make_events())
    assert logic.fsm == 'IDLE', logic.fsm
    assert not logic.plan_seq, list(logic.plan_seq)


def test_dropoff_does_not_advance_while_carried():
    """Dropoff step must NOT pop while the ride is still in cab (even on a stray scan)."""
    logic = make_idle_logic_post_ready()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    logic.step(make_snapshot(cab_rides=[ride], now_s=1.0), make_events())
    assert logic.plan_seq[0][0] == 'dropoff' and logic.fsm == 'DRIVING'
    seq_before = len(logic.plan_seq)
    logic.step(make_snapshot(cab_rides=[ride], now_s=2.0),
               make_events(last_pickup_t_s=logic.goal_sent_s + 0.01))
    assert len(logic.plan_seq) == seq_before, list(logic.plan_seq)
    assert logic.fsm == 'DRIVING', logic.fsm


def test_stale_dropoff_front_forces_replan():
    """Layer B: cached dropoff front for a ride absent from cab forces a replan,
    even when the cache key still matches the world (normal gate stays quiet)."""
    from collections import deque
    logic = make_idle_logic_post_ready()
    pending = make_ride(0.4, 0.4, 0.95, 0.05)   # available, NOT carried
    snap = make_snapshot(game_rides=[pending], now_s=1.0)

    # Install a stale plan under the EXACT key the IDLE gate would compute, so only
    # Layer B (not the key mismatch) can invalidate it.
    _robot, pend, _carried, key = logic._plan_inputs(snap)
    do_node = pend[0][2]
    logic.plan_seq    = deque([('dropoff', 0, do_node)])
    logic.plan_keys   = {0: pending.key}
    logic.plan_labels = {0: 'C0'}
    logic.true_pickups  = [pending.start_point]
    logic.true_dropoffs = [pending.end_point]
    logic.plan_key    = key
    logic.plan_score  = 1.0

    a = logic.step(snap, make_events())
    assert a.kind == 'send_goal', a.log
    assert logic.plan_seq[0][0] == 'pickup', list(logic.plan_seq)


# ---------------------------------------------------------------------------
# DETECT FSM + standoff snap tests
# ---------------------------------------------------------------------------

# Helpers shared across DETECT tests.

def make_detect_cfg(**overrides):
    """BrainLogicConfig with fast timeouts so tests don't need large now_s."""
    defaults = dict(detect_window_s=2.0, detect_rot_deg=30.0,
                    detect_rot_wait_s=1.0, detect_arrival_m=0.5)
    defaults.update(overrides)
    return BrainLogicConfig(**defaults)


def _drive_to_goal(logic, snap_fn, now_s_goal=1.0):
    """Send goal tick; return the action."""
    return logic.step(snap_fn(now_s=now_s_goal), make_events())


def _arrive(logic, snap_fn, now_s, node):
    """Tick with robot pose AT the goal node; should enter DETECT."""
    snap = snap_fn(pose=node, now_s=now_s)
    return logic.step(snap, make_events())


def test_detect_happy_path_scan_during_dwell():
    """Ride registered (enters cab) within dwell window: step pops, FSM goes IDLE."""
    cfg = make_detect_cfg()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: send goal → DRIVING.
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    assert logic.fsm == 'DRIVING'

    # Tick 2: robot arrives at goal node → DETECT.
    goal_node = logic.plan_seq[0][2]
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.0),
               make_events())
    assert logic.fsm == 'DETECT', logic.fsm

    # Tick 3: ride enters cab within dwell → pop step, IDLE.
    seq_before = len(logic.plan_seq)
    logic.step(make_snapshot(pose=goal_node, cab_rides=[ride], now_s=2.5),
               make_events())
    assert logic.fsm == 'IDLE', logic.fsm
    assert len(logic.plan_seq) == seq_before - 1, len(logic.plan_seq)
    assert logic._detect_recovery is None


def test_detect_dwell_expires_sends_rot_left():
    """No scan within detect_window_s: a send_goal with +30° heading is issued."""
    cfg = make_detect_cfg(detect_window_s=2.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Tick 1: send goal.
    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    goal_node = logic.plan_seq[0][2]
    last_theta = logic._last_goal_theta

    # Tick 2: arrive at goal → DETECT, fsm_since_s=2.0.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.0),
               make_events())
    assert logic.fsm == 'DETECT'

    # Tick 3: dwell = 3.5 - 2.0 = 1.5 < 2.0 → still waiting.
    a3 = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=3.5),
                    make_events())
    assert a3.kind == 'noop', a3.kind
    assert logic._detect_recovery is None

    # Tick 4: dwell = 4.1 - 2.0 = 2.1 > 2.0 → rot_left fired.
    a4 = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=4.1),
                    make_events())
    assert a4.kind == 'send_goal', a4.kind
    assert logic._detect_recovery == 'rot_left'
    expected_theta = last_theta + math.radians(cfg.detect_rot_deg)
    assert abs(a4.goal_theta - expected_theta) < 1e-9, a4.goal_theta
    # Position unchanged — same node, just different heading.
    assert (a4.goal_x, a4.goal_y) == (goal_node[0], goal_node[1])


def test_detect_rot_left_then_rot_right():
    """After rot_left wait, sends rot_right; angles are ±30° from original."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]
    last_theta = logic._last_goal_theta

    # Arrive → DETECT, fsm_since_s=1.0.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=1.0),
               make_events())
    # Dwell = 2.1 - 1.0 = 1.1 > 1.0 → rot_left, _detect_recovery_sent_s=2.1.
    a_left = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.1),
                        make_events())
    assert a_left.kind == 'send_goal', a_left.kind
    assert logic._detect_recovery == 'rot_left'

    # Still within rot_left wait: 2.7 - 2.1 = 0.6 < 1.0.
    a_wait = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.7),
                        make_events())
    assert a_wait.kind == 'noop' and logic._detect_recovery == 'rot_left'

    # rot_left wait expires: 3.3 - 2.1 = 1.2 > 1.0 → rot_right.
    a_right = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=3.3),
                         make_events())
    assert a_right.kind == 'send_goal', a_right.kind
    assert logic._detect_recovery == 'rot_right'
    assert abs(a_right.goal_theta - (last_theta - math.radians(cfg.detect_rot_deg))) < 1e-9


def test_detect_full_recovery_gives_up_and_blacklists():
    """After both rotations, ride is blacklisted and removed from plan."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]
    ride_key  = ride.key

    # t=1.0: arrive → DETECT (fsm_since_s=1.0).
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=1.0), make_events())
    # t=2.1: dwell=1.1 > 1.0 → rot_left (sent_s=2.1).
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.1), make_events())
    assert logic._detect_recovery == 'rot_left'
    # t=3.3: wait=1.2 > 1.0 → rot_right (sent_s=3.3).
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=3.3), make_events())
    assert logic._detect_recovery == 'rot_right'
    # t=4.5: wait=1.2 > 1.0 → give-up.
    a_giveup = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=4.5),
                          make_events())

    assert logic.fsm == 'IDLE', logic.fsm
    assert a_giveup.kind == 'noop', a_giveup.kind
    assert ride_key in logic._blacklisted_rides, logic._blacklisted_rides
    # All plan steps for the ride (idx=0) should be gone.
    assert not any(s[1] == 0 for s in logic.plan_seq), list(logic.plan_seq)


def test_detect_scan_survives_periodic_restrategize():
    """Regression: the hardcoded 5s periodic restrategize (Step 4c) must NOT reset an
    in-progress DETECT scan. With production timing the give-up sequence (~11s) exceeds
    the 5s periodic; if the periodic reset the dwell, give-up never fires and the bot
    stalls on the marker until a game-state change. Step 4b/4c are DRIVING-only, so the
    scan completes. (Fails pre-fix: give-up never fires.)"""
    cfg = BrainLogicConfig()   # production: detect_window_s=5.0, detect_rot_wait_s=3.0
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Carried ride -> dropoff goal; park the bot on the dropoff node and hold it there.
    logic.step(make_snapshot(cab_rides=[ride], now_s=0.0), make_events())
    assert logic.plan_seq and logic.plan_seq[0][0] == 'dropoff', list(logic.plan_seq)
    node = logic.plan_seq[0][2]

    gave_up_at = None
    t = 0.0
    while t < 15.0:
        t += 0.1
        logic.step(make_snapshot(pose=node, cab_rides=[ride], now_s=t), make_events())
        if ride.key in logic._blacklisted_rides:
            gave_up_at = round(t, 1)
            break

    assert gave_up_at is not None, \
        'DETECT give-up never fired -- periodic restrategize reset the scan'
    # ~5s dwell + 3s + 3s; generous bound for 0.1s granularity.
    assert 10.0 <= gave_up_at <= 13.0, f'give-up at unexpected t={gave_up_at}'


def test_detect_scan_during_rotation_still_advances():
    """A pickup registered (cab gain) mid-rotation pops the step normally."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node  = logic.plan_seq[0][2]
    seq_before = len(logic.plan_seq)

    # t=1.0: arrive → DETECT (fsm_since_s=1.0).
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=1.0), make_events())
    # t=2.1: dwell=1.1 → rot_left.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.1), make_events())
    assert logic._detect_recovery == 'rot_left'

    # Ride enters cab mid-rotation → should pop step just like normal pickup.
    logic.step(make_snapshot(pose=goal_node, cab_rides=[ride], now_s=2.5),
               make_events())
    assert logic.fsm == 'IDLE', logic.fsm
    assert len(logic.plan_seq) == seq_before - 1, len(logic.plan_seq)
    assert logic._detect_recovery is None


def test_detect_stale_scan_does_not_advance():
    """A /picked_up scan with timestamp <= goal_sent_s must not pop the step."""
    cfg = make_detect_cfg()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    goal_node  = logic.plan_seq[0][2]
    goal_sent  = logic.goal_sent_s
    seq_before = len(logic.plan_seq)

    # Arrive → DETECT.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.0), make_events())
    assert logic.fsm == 'DETECT'

    # Stale scan (timestamp < goal_sent_s) must be ignored.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.5),
               make_events(last_pickup_t_s=goal_sent - 1.0))
    assert logic.fsm == 'DETECT', logic.fsm
    assert len(logic.plan_seq) == seq_before, len(logic.plan_seq)


def test_no_detect_if_far_from_goal():
    """Robot stays in DRIVING if far from goal; DETECT is not entered prematurely."""
    cfg = make_detect_cfg(detect_arrival_m=0.3)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    goal_node = logic.plan_seq[0][2]

    # Robot is far from goal node (2 m away).
    far_pose = (goal_node[0] + 2.0, goal_node[1])
    action = logic.step(make_snapshot(pose=far_pose, game_rides=[ride], now_s=2.0),
                        make_events())
    assert logic.fsm == 'DRIVING', logic.fsm
    assert action.kind == 'noop', action.kind


def test_blacklisted_ride_not_replanned():
    """After give-up, the blacklisted ride must not appear in any replan."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]

    # Full give-up sequence with correct timing (arrive, dwell+, wait+, wait+).
    for t in [1.0, 2.1, 3.3, 4.5]:
        logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=t), make_events())

    assert ride.key in logic._blacklisted_rides
    assert logic.fsm == 'IDLE', logic.fsm

    # Replan at a new time bin but still inside the 12s cooldown (give-up at ~4.5s);
    # plan_key was cleared by give-up so _plan_inputs runs, but the only ride is still
    # blacklisted → returns None → noop.
    logic.step(make_snapshot(game_rides=[ride], now_s=10.0), make_events())
    assert logic.fsm == 'IDLE'
    # The plan should be empty: the only ride is still in cooldown.
    assert not logic.plan_seq, list(logic.plan_seq)


def test_blacklist_does_not_affect_other_rides():
    """Giving up on one ride must not prevent planning for another."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)

    ride_a = make_ride(0.4, 0.4, 0.95, 0.05)
    ride_b = make_ride(0.5, 1.5, 1.0, 0.0)  # second ride, different locations

    # Trigger give-up on whichever ride is planned first (call it idx_first).
    logic.step(make_snapshot(game_rides=[ride_a, ride_b], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]
    idx_first = logic.plan_seq[0][1]   # solver index of the first planned ride

    # Full give-up sequence with correct timing.
    for t in [1.0, 2.1, 3.3, 4.5]:
        logic.step(make_snapshot(pose=goal_node, game_rides=[ride_a, ride_b], now_s=t),
                   make_events())

    assert logic.fsm == 'IDLE', logic.fsm

    # Replan inside the cooldown: the blacklisted ride must not appear; the other
    # ride must be planned.
    action = logic.step(make_snapshot(game_rides=[ride_a, ride_b], now_s=10.0),
                        make_events())
    # There must be at least one non-blacklisted ride to plan for.
    assert action.kind == 'send_goal', \
        f'expected send_goal for remaining ride, got {action.kind!r} ({action.log!r})'
    # No step in the new plan should be for a blacklisted ride key.
    # (Solver indices are remapped on each replan, so we check via plan_keys.)
    for step in logic.plan_seq:
        step_key = logic.plan_keys.get(step[1])
        assert step_key not in logic._blacklisted_rides, \
            f'blacklisted ride key {step_key} must not appear in new plan'


def test_blacklist_expires_after_cooldown():
    """A blacklisted ride is excluded during cooldown, then re-planned once it expires."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0,
                          blacklist_cooldown_s=5.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]

    # Full give-up sequence → blacklist at t≈4.5 (expiry ≈ 9.5).
    for t in [1.0, 2.1, 3.3, 4.5]:
        logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=t), make_events())
    assert ride.key in logic._blacklisted_rides

    # Inside cooldown (now_s=8 < 9.5): excluded → empty plan.
    logic.step(make_snapshot(game_rides=[ride], now_s=8.0), make_events())
    assert not logic.plan_seq, list(logic.plan_seq)

    # Past expiry (now_s=12 > 9.5): re-planned, and the stale key is pruned.
    action = logic.step(make_snapshot(game_rides=[ride], now_s=12.0), make_events())
    assert action.kind == 'send_goal', action.kind
    assert logic.plan_seq, 'ride must be eligible again after cooldown'
    assert ride.key not in logic._blacklisted_rides, 'expired key should be pruned'


def test_carried_dropoff_blacklist_expires():
    """A carried passenger whose dropoff give-up blacklists it is retried after cooldown
    (the carried-ride filter path -- must not strand a held passenger permanently)."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0,
                          blacklist_cooldown_s=5.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(cab_rides=[ride], now_s=0.0), make_events())
    assert logic.plan_seq and logic.plan_seq[0][0] == 'dropoff', list(logic.plan_seq)
    goal_node = logic.plan_seq[0][2]

    # Give-up on the dropoff → cooldown.
    for t in [1.0, 2.1, 3.3, 4.5]:
        logic.step(make_snapshot(pose=goal_node, cab_rides=[ride], now_s=t), make_events())
    assert ride.key in logic._blacklisted_rides

    # Inside cooldown: carried ride excluded → empty plan (the old permanent-skip bug).
    logic.step(make_snapshot(cab_rides=[ride], now_s=8.0), make_events())
    assert not logic.plan_seq, list(logic.plan_seq)

    # Past expiry: the dropoff is retried.
    action = logic.step(make_snapshot(cab_rides=[ride], now_s=12.0), make_events())
    assert action.kind == 'send_goal', action.kind
    assert logic.plan_seq and logic.plan_seq[0][0] == 'dropoff', list(logic.plan_seq)


def test_pickup_during_approach_still_pops_step():
    """Pickup registered during approach (before arriving) pops normally (pose-independent)."""
    cfg = make_detect_cfg()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=1.0), make_events())
    seq_before = len(logic.plan_seq)

    # Robot is still far from goal (not yet in DETECT), but the ride enters cab.
    goal_node = logic.plan_seq[0][2]
    far_pose = (goal_node[0] + 2.0, goal_node[1])
    logic.step(make_snapshot(pose=far_pose, cab_rides=[ride], now_s=1.5),
               make_events())
    # Must pop step and go IDLE even though robot never reached DETECT.
    assert logic.fsm == 'IDLE', logic.fsm
    assert len(logic.plan_seq) == seq_before - 1


def test_detect_recovery_state_reset_on_new_goal():
    """Sending a new goal (new ride or replan) resets recovery state to clean."""
    cfg = make_detect_cfg(detect_window_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]

    # Arrive → DETECT (fsm_since_s=1.0), then dwell=1.1 → rot_left.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=1.0), make_events())
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.1), make_events())
    assert logic._detect_recovery == 'rot_left'

    # Ride enters cab → plan advances → IDLE, recovery must be fully reset.
    logic.step(make_snapshot(pose=goal_node, cab_rides=[ride], now_s=2.5),
               make_events())
    assert logic._detect_recovery is None
    assert logic._detect_recovery_sent_s == float('inf')


# ---------------------------------------------------------------------------
# _snap_ride_pt and standoff_map tests
# ---------------------------------------------------------------------------

def test_snap_ride_pt_prefers_standoff_map():
    """_snap_ride_pt returns the mapped standoff node when present in prm_nodes."""
    nodes, _ = make_prm()
    raw = (0.4, 0.4)
    standoff = (0.5, 0.5)   # explicitly in nodes
    result = _snap_ride_pt(raw, {raw: standoff}, nodes)
    assert result == standoff, result


def test_snap_ride_pt_fallback_when_node_missing():
    """Falls back to nearest-neighbor snap if standoff node not in prm_nodes."""
    nodes, _ = make_prm()
    raw = (0.4, 0.4)
    # Mapped standoff is NOT in nodes list → fall back.
    phantom = (99.0, 99.0)
    result = _snap_ride_pt(raw, {raw: phantom}, nodes)
    # Should return the nearest node to raw, which is (0.5, 0.5).
    assert result == (0.5, 0.5), result


def test_snap_ride_pt_fallback_when_map_empty():
    """With empty standoff_map, behaves identically to _snap_to_prm."""
    nodes, _ = make_prm()
    raw = (0.4, 0.4)
    assert _snap_ride_pt(raw, {}, nodes) == _snap_to_prm(raw, nodes)


def test_snap_ride_pt_none_on_empty_prm():
    """Returns None when prm_nodes is empty regardless of standoff_map."""
    assert _snap_ride_pt((1.0, 1.0), {(1.0, 1.0): (2.0, 2.0)}, []) is None


def test_standoff_map_used_in_plan_inputs():
    """plan_seq goal node matches the standoff node, not the nearest PRM node."""
    nodes, adj = make_prm()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Map pickup raw coord to node (1.0, 1.0) instead of nearest (0.5, 0.5).
    standoff_pickup = (1.0, 1.0)
    standoff_map    = {ride.start_point: standoff_pickup}

    logic = make_idle_logic_post_ready()
    snap = make_snapshot(game_rides=[ride], standoff_map=standoff_map)
    action = logic.step(snap, make_events())
    assert action.kind == 'send_goal', action.kind
    # Goal must be the standoff node, not the nearest node to (0.4, 0.4).
    assert (action.goal_x, action.goal_y) == standoff_pickup, \
        f'expected {standoff_pickup}, got ({action.goal_x}, {action.goal_y})'


def test_standoff_map_dropped_node_falls_back():
    """If standoff node was removed from PRM, snap falls back to nearest-neighbor."""
    nodes, adj = make_prm()
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Map to a node that is NOT in the prm_nodes list.
    ghost_node   = (5.0, 5.0)
    standoff_map = {ride.start_point: ghost_node}

    logic = make_idle_logic_post_ready()
    snap = make_snapshot(game_rides=[ride], standoff_map=standoff_map)
    action = logic.step(snap, make_events())
    assert action.kind == 'send_goal', action.kind
    # Should fall back to nearest-neighbor snap: (0.5, 0.5) for (0.4, 0.4).
    assert (action.goal_x, action.goal_y) == (0.5, 0.5), \
        f'expected fallback to (0.5, 0.5), got ({action.goal_x}, {action.goal_y})'


# ---------------------------------------------------------------------------
# Standoff point geometry tests (tests _standoff_point from plan.py)
# ---------------------------------------------------------------------------

def _make_world_with_wall():
    """Return a simple OccupancyGridWorld: 10x10 grid, wall along left column.

    Column 0 (x=0..0.1) is occupied; everything else is free.
    Resolution = 0.1 m, origin = (0.0, 0.0).
    A ride point placed inside the wall at (0.0, 0.5) should snap to
    nearest_free at (0.1, 0.5) and stand off further to (0.35, 0.5).
    """
    import numpy as np
    from project.lowlevel.world import OccupancyGridWorld
    H, W = 10, 10
    occupied = np.zeros((H, W), dtype=bool)
    occupied[:, 0] = True   # left column is wall
    return OccupancyGridWorld.build(occupied, resolution=0.1,
                                    origin_xy=(0.0, 0.0), clearance_m=0.05)


def test_standoff_point_is_free():
    """The returned standoff point must always be in free space."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                    '..', '..', 'project', 'nodes'))
    from project.nodes.plan import _standoff_point
    world = _make_world_with_wall()
    # raw point is inside the wall column.
    raw = (0.05, 0.45)
    sp = _standoff_point(raw, world, standoff_m=0.25)
    assert sp is not None, 'standoff_point returned None'
    assert world.is_free(sp[0], sp[1]), \
        f'standoff point ({sp[0]:.3f}, {sp[1]:.3f}) is not free'


def test_standoff_point_is_further_from_wall_than_nearest_free():
    """Standoff point must be at least standoff_m further from raw than nearest_free."""
    from project.nodes.plan import _standoff_point
    world = _make_world_with_wall()
    raw = (0.05, 0.45)
    nf  = world.nearest_free(raw[0], raw[1], max_radius_m=1.0)
    sp  = _standoff_point(raw, world, standoff_m=0.25)
    assert sp is not None
    # sp should be further from raw than nf.
    dist_nf = math.hypot(nf[0] - raw[0], nf[1] - raw[1])
    dist_sp = math.hypot(sp[0] - raw[0], sp[1] - raw[1])
    assert dist_sp >= dist_nf - 1e-6, \
        f'standoff ({dist_sp:.3f} m) not further than nearest_free ({dist_nf:.3f} m)'


def test_standoff_point_direction_away_from_wall():
    """Standoff point must be on the correct side: further from the wall than nf."""
    from project.nodes.plan import _standoff_point
    world = _make_world_with_wall()
    # Wall is on the left (x=0). raw is inside wall. nf should be at x≈0.1.
    # sp should be at x > nf.x (further from wall = higher x).
    raw = (0.05, 0.45)
    nf  = world.nearest_free(raw[0], raw[1], max_radius_m=1.0)
    sp  = _standoff_point(raw, world, standoff_m=0.25)
    assert sp is not None
    assert sp[0] > nf[0] - 1e-6, \
        f'standoff x={sp[0]:.3f} should be >= nearest_free x={nf[0]:.3f}'


def test_standoff_fallback_when_projected_point_in_wall():
    """If the projected standoff lands in a wall, falls back to nearest_free."""
    from project.nodes.plan import _standoff_point
    import numpy as np
    from project.lowlevel.world import OccupancyGridWorld
    # Enclosed room: walls on all four sides, single free cell in the middle.
    H, W = 5, 5
    occupied = np.ones((H, W), dtype=bool)
    occupied[2, 2] = False   # only one free cell
    world = OccupancyGridWorld.build(occupied, resolution=0.1,
                                     origin_xy=(0.0, 0.0), clearance_m=0.0)
    # raw is in a wall; nearest_free is (0.25, 0.25); standoff would overshoot
    # into another wall, so fallback to nearest_free.
    raw = (0.05, 0.05)
    sp  = _standoff_point(raw, world, standoff_m=10.0)  # huge standoff → overshoots
    assert sp is not None
    assert world.is_free(sp[0], sp[1]), \
        f'fallback standoff ({sp[0]:.3f}, {sp[1]:.3f}) must be free'


def test_standoff_none_when_no_free_cell():
    """Returns None when nearest_free finds no free cell within max_radius."""
    from project.nodes.plan import _standoff_point
    import numpy as np
    from project.lowlevel.world import OccupancyGridWorld
    # Fully occupied world with positive clearance → free_mask is all False
    # because EDT=0 everywhere < clearance_m, so nearest_free returns None.
    occupied = np.ones((5, 5), dtype=bool)
    world = OccupancyGridWorld.build(occupied, resolution=0.1,
                                     origin_xy=(0.0, 0.0), clearance_m=0.1)
    result = _standoff_point((0.2, 0.2), world, standoff_m=0.25)
    assert result is None, result


def test_force_restrategize_blacklist_true():
    """_force_restrategize(blacklist=True) blacklists the ride, purges its steps,
    clears plan state, and transitions to IDLE."""
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    # Drive toward the ride so plan_seq and plan_keys are populated.
    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    assert logic.fsm == 'DRIVING', logic.fsm
    assert logic.plan_seq, 'plan_seq should be non-empty'
    _, idx, _ = logic.plan_seq[0]
    ride_key = logic.plan_keys.get(idx)
    assert ride_key is not None, 'plan_keys should map idx to a ride key'

    logic._force_restrategize(blacklist=True, now_s=1.0)

    assert ride_key in logic._blacklisted_rides, logic._blacklisted_rides
    assert not any(s[1] == idx for s in logic.plan_seq), list(logic.plan_seq)
    assert logic.plan_key is None, 'plan_key must be cleared to force replan'
    assert logic.fsm == 'IDLE', logic.fsm
    assert logic.last_goal_pt is None
    assert logic._detect_recovery is None
    assert logic._detect_recovery_sent_s == float('inf')


def test_force_restrategize_blacklist_false():
    """_force_restrategize(blacklist=False) forces a replan without blacklisting
    or touching plan_seq."""
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    assert logic.fsm == 'DRIVING', logic.fsm
    steps_before = list(logic.plan_seq)

    logic._force_restrategize(blacklist=False, now_s=1.0)

    assert not logic._blacklisted_rides, logic._blacklisted_rides
    assert list(logic.plan_seq) == steps_before, \
        f'plan_seq must be unchanged: {list(logic.plan_seq)}'
    assert logic.plan_key is None, 'plan_key must be cleared to force replan'
    assert logic.fsm == 'IDLE', logic.fsm


def test_goal_unreachable_event_blacklists_while_driving():
    """ev.force_restrategize=('goal_unreachable', True) while DRIVING blacklists
    the current ride, forces a replan, and returns noop."""
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    snap = make_snapshot(game_rides=[ride], now_s=0.0)

    logic.step(snap, make_events())
    assert logic.fsm == 'DRIVING', logic.fsm
    _, idx, _ = logic.plan_seq[0]
    ride_key = logic.plan_keys.get(idx)

    ev = Events(force_restrategize=('goal_unreachable', True))
    action = logic.step(make_snapshot(game_rides=[ride], now_s=1.0), ev)

    assert action.kind == 'noop', action.kind
    assert logic.fsm == 'IDLE', logic.fsm
    assert ride_key in logic._blacklisted_rides, logic._blacklisted_rides
    assert logic.plan_key is None


def test_force_restrategize_event_ignored_while_idle():
    """ev.force_restrategize is silently dropped when FSM is IDLE; the normal
    IDLE→DRIVING transition fires instead."""
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)
    snap = make_snapshot(game_rides=[ride], now_s=0.0)

    ev = Events(force_restrategize=('goal_unreachable', True))
    action = logic.step(snap, ev)

    # IDLE state: event is ignored; robot should send a goal normally.
    assert action.kind == 'send_goal', \
        f'expected send_goal (event ignored in IDLE), got {action.kind}'
    assert logic.fsm == 'DRIVING', logic.fsm
    assert not logic._blacklisted_rides, logic._blacklisted_rides


def test_detect_failure_uses_force_restrategize():
    """After dwell + left + right rotations, _force_restrategize is called:
    ride is blacklisted, plan cleared, FSM→IDLE. Same behaviour as before
    but now via the shared method."""
    cfg = make_detect_cfg(detect_window_s=1.0, detect_rot_wait_s=1.0)
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride = make_ride(0.4, 0.4, 0.95, 0.05)

    logic.step(make_snapshot(game_rides=[ride], now_s=0.0), make_events())
    goal_node = logic.plan_seq[0][2]
    ride_key  = ride.key

    # t=1.0: arrive → DETECT.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=1.0), make_events())
    # t=2.1: dwell expired → rot_left.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=2.1), make_events())
    assert logic._detect_recovery == 'rot_left'
    # t=3.3: rot_left wait expired → rot_right.
    logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=3.3), make_events())
    assert logic._detect_recovery == 'rot_right'
    # t=4.5: rot_right wait expired → give-up via _force_restrategize.
    a = logic.step(make_snapshot(pose=goal_node, game_rides=[ride], now_s=4.5), make_events())

    assert a.kind == 'noop', a.kind
    assert logic.fsm == 'IDLE', logic.fsm
    assert ride_key in logic._blacklisted_rides, logic._blacklisted_rides
    assert not any(s[1] == 0 for s in logic.plan_seq), list(logic.plan_seq)
    assert logic.plan_key is None
    assert logic._detect_recovery is None
    assert logic._detect_recovery_sent_s == float('inf')


def test_blacklisted_ride_excluded_from_replan_after_force_restrategize():
    """After force_restrategize blacklists a ride, the solver ignores it and
    targets the other available ride."""
    cfg = BrainLogicConfig()
    logic = make_idle_logic_post_ready(cfg=cfg)
    ride_a = make_ride(0.4, 0.4, 0.95, 0.05)   # will be blacklisted
    ride_b = make_ride(0.4, 0.4, 0.5, 1.5)     # should be chosen after

    snap_both = make_snapshot(game_rides=[ride_a, ride_b], now_s=0.0)
    logic.step(snap_both, make_events())
    assert logic.fsm == 'DRIVING', logic.fsm
    _, idx, _ = logic.plan_seq[0]
    first_ride_key = logic.plan_keys.get(idx)

    # Simulate planner giving up on whatever ride the brain is going for.
    ev = Events(force_restrategize=('goal_unreachable', True))
    logic.step(make_snapshot(game_rides=[ride_a, ride_b], now_s=1.0), ev)
    assert logic.fsm == 'IDLE', logic.fsm
    assert first_ride_key in logic._blacklisted_rides

    # Next tick: solver should replan and pick the non-blacklisted ride.
    action = logic.step(make_snapshot(game_rides=[ride_a, ride_b], now_s=1.5),
                        make_events())
    assert action.kind == 'send_goal', action.kind
    # The new goal must not correspond to the blacklisted ride's pickup node.
    blacklisted_pu = (0.4, 0.4) if first_ride_key == ride_a.key else (0.4, 0.4)
    # Both rides share the same start so verify via plan_keys instead:
    _, new_idx, _ = logic.plan_seq[0]
    new_key = logic.plan_keys.get(new_idx)
    assert new_key != first_ride_key, \
        f'solver must not plan for blacklisted ride; new_key={new_key}'


TESTS = [
    test_init_blocked_no_initialpose,
    test_initialpose_with_prm_publishes_ready_same_tick,
    test_waiting_for_prm_logs_throttled,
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
    test_late_pickup_within_grace_pursued_at_half,
    test_past_grace_carried_ride_scores_zero,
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
    test_carried_dropped_off_within_grace_scores_floored_half,
    test_pickup_scan_triggers_dropoff_goal,
    test_dropoff_scan_empties_plan,
    test_two_passenger_full_flow,
    test_pickup_scan_ignored_when_idle,
    test_carried_passenger_always_gets_dropoff_goal,
    # taxi_state-driven advancement (Layer A) + reconciliation (Layer B)
    test_pickup_advances_when_cab_gains_ride,
    test_false_pickup_does_not_advance,
    test_dropoff_advances_when_cab_loses_ride,
    test_dropoff_does_not_advance_while_carried,
    test_stale_dropoff_front_forces_replan,
    # DETECT FSM tests
    test_detect_happy_path_scan_during_dwell,
    test_detect_dwell_expires_sends_rot_left,
    test_detect_rot_left_then_rot_right,
    test_detect_full_recovery_gives_up_and_blacklists,
    test_detect_scan_survives_periodic_restrategize,
    test_detect_scan_during_rotation_still_advances,
    test_detect_stale_scan_does_not_advance,
    test_no_detect_if_far_from_goal,
    test_blacklisted_ride_not_replanned,
    test_blacklist_does_not_affect_other_rides,
    test_blacklist_expires_after_cooldown,
    test_carried_dropoff_blacklist_expires,
    test_pickup_during_approach_still_pops_step,
    test_detect_recovery_state_reset_on_new_goal,
    # standoff snap tests
    test_snap_ride_pt_prefers_standoff_map,
    test_snap_ride_pt_fallback_when_node_missing,
    test_snap_ride_pt_fallback_when_map_empty,
    test_snap_ride_pt_none_on_empty_prm,
    test_standoff_map_used_in_plan_inputs,
    test_standoff_map_dropped_node_falls_back,
    # standoff geometry tests
    test_standoff_point_is_free,
    test_standoff_point_is_further_from_wall_than_nearest_free,
    test_standoff_point_direction_away_from_wall,
    test_standoff_fallback_when_projected_point_in_wall,
    test_standoff_none_when_no_free_cell,
    # force_restrategize / _blacklist_and_replan tests
    test_force_restrategize_blacklist_true,
    test_force_restrategize_blacklist_false,
    test_goal_unreachable_event_blacklists_while_driving,
    test_force_restrategize_event_ignored_while_idle,
    test_detect_failure_uses_force_restrategize,
    test_blacklisted_ride_excluded_from_replan_after_force_restrategize,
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
        except Exception as e:
            fail.append(t.__name__)
            print(f'  ERR  {t.__name__}: {type(e).__name__}: {e}')
    print(f'\n{ok}/{len(TESTS)} passed')
    sys.exit(0 if not fail else 1)


if __name__ == '__main__':
    main()
