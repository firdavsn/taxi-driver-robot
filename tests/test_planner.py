"""Tests for project/lowlevel/planner.py (lazy-PRM)."""
import random
from math import inf, pi

import numpy as np
import pytest

import project.lowlevel.planner as planner_mod
from factories import RecordingLogger, empty_world
from project.lowlevel.planner import (
    MedialAxisSampler, Node, Planner, PlannerConfig, UniformSampler,
    _make_sampler, wrap,
)
from project.lowlevel.world import OccupancyGridWorld


class _NoBatchGrid:
    """Grid world exposing scalar is_free + EDT attrs but no *_batch fns."""

    def __init__(self, w: OccupancyGridWorld) -> None:
        self._w = w
        self.dist = w.dist
        self.res = w.res
        self.ox = w.ox
        self.oy = w.oy
        self.clearance_m = w.clearance_m

    def is_free(self, x: float, y: float) -> bool:
        return self._w.is_free(x, y)

    def bounds(self) -> tuple[float, float, float, float]:
        return self._w.bounds()


def alley_world() -> OccupancyGridWorld:
    """Solid map with a single narrow vertical free corridor (cols 18-21)."""
    occ = np.ones((40, 40), dtype=bool)
    occ[2:38, 18:22] = False
    return OccupancyGridWorld.build(occ, 0.1, (0.0, 0.0), 0.04)


def full_world() -> OccupancyGridWorld:
    """Fully occupied (no free cell)."""
    return OccupancyGridWorld.build(np.ones((10, 10), dtype=bool),
                                    0.1, (0.0, 0.0), 0.04)


# ---- helpers ------------------------------------------------------------
def block_world() -> OccupancyGridWorld:
    """100x100 @ 0.05m, a solid block in the middle (detour required)."""
    occ = np.zeros((100, 100), dtype=bool)
    occ[40:60, 30:70] = True
    return OccupancyGridWorld.build(occ, 0.05, (0.0, 0.0), 0.10)


def split_world() -> OccupancyGridWorld:
    """Two free regions separated by a full-height wall column (no path)."""
    occ = np.zeros((20, 21), dtype=bool)
    occ[:, 10] = True
    return OccupancyGridWorld.build(occ, 0.10, (0.0, 0.0), 0.04)


def segments_free(world: OccupancyGridWorld, path: list[Node]) -> bool:
    pl = Planner(world, RecordingLogger(), PlannerConfig(connect_step=0.02))
    return all(pl._check_segment(path[i], path[i + 1])[0]
               for i in range(len(path) - 1))


# ---- wrap / Node --------------------------------------------------------
def test_wrap_range() -> None:
    assert wrap(0.0) == pytest.approx(0.0)
    assert wrap(2 * pi) == pytest.approx(0.0)
    assert wrap(3 * pi / 2) == pytest.approx(-pi / 2)
    assert -pi - 1e-9 <= wrap(10.0) <= pi


def test_node_distance() -> None:
    assert Node(0, 0, 0).distance(Node(3, 4, 1.0)) == pytest.approx(5.0)


# ---- samplers -----------------------------------------------------------
def test_uniform_sampler_free_and_in_bounds() -> None:
    w = empty_world(30, 30, res=0.1)
    s = UniformSampler(w, random.Random(0))
    nodes = s.sample_n(60)
    assert len(nodes) > 0
    xmin, xmax, ymin, ymax = w.bounds()
    for n in nodes:
        assert w.is_free(n.x, n.y)
        assert xmin <= n.x <= xmax and ymin <= n.y <= ymax
        assert -pi <= n.theta <= pi


def test_medial_axis_sampler_free() -> None:
    w = empty_world(30, 30, res=0.1)
    s = MedialAxisSampler(w, np.random.default_rng(0), noise_m=0.05)
    nodes = s.sample_n(60)
    assert len(nodes) > 0
    assert all(w.is_free(n.x, n.y) for n in nodes)


# ---- plan: success / failure -------------------------------------------
def test_plan_direct_open_map() -> None:
    w = empty_world(40, 40, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(seed=0))
    s, g = Node(0.5, 0.5, 0.0), Node(3.0, 3.0, 0.0)
    path = pl.plan(s, g)
    assert path is not None
    assert (path[0].x, path[0].y) == pytest.approx((s.x, s.y))
    assert (path[-1].x, path[-1].y) == pytest.approx((g.x, g.y))
    assert segments_free(w, path)


def test_plan_detour_around_block() -> None:
    w = block_world()
    cfg = PlannerConfig(seed=0, prm_n_samples=300, prm_k_neighbors=12,
                        clearance_m=0.10)
    pl = Planner(w, RecordingLogger(), cfg)
    s, g = Node(0.5, 0.5, 0.0), Node(4.5, 4.5, 0.0)
    path = pl.plan(s, g)
    assert path is not None
    assert (path[-1].x, path[-1].y) == pytest.approx((g.x, g.y))
    assert segments_free(w, path)


def test_plan_no_path_returns_none() -> None:
    w = split_world()
    pl = Planner(w, RecordingLogger(), PlannerConfig(seed=0, prm_n_samples=200))
    # both free, opposite sides of a solid wall.
    s, g = Node(0.5, 1.0, 0.0), Node(1.5, 1.0, 0.0)
    assert w.is_free(s.x, s.y) and w.is_free(g.x, g.y)
    assert pl.plan(s, g) is None


def test_plan_goal_occupied_returns_none() -> None:
    w = empty_world(20, 20, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(seed=0))
    assert pl.plan(Node(1.0, 1.0, 0.0), Node(0.0, 0.0, 0.0)) is None  # corner wall


def test_plan_unknown_algorithm_raises() -> None:
    w = empty_world(10, 10, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig())
    with pytest.raises(ValueError):
        pl.plan(Node(0.5, 0.5, 0.0), Node(0.6, 0.6, 0.0), algorithm="rrt")


def test_plan_deterministic_under_seed() -> None:
    w = block_world()
    cfg = lambda: PlannerConfig(seed=7, prm_n_samples=300, prm_k_neighbors=12,
                                clearance_m=0.10)
    s, g = Node(0.5, 0.5, 0.0), Node(4.5, 4.5, 0.0)
    p1 = Planner(w, RecordingLogger(), cfg()).plan(s, g)
    p2 = Planner(w, RecordingLogger(), cfg()).plan(s, g)
    assert p1 is not None and p2 is not None
    assert len(p1) == len(p2)
    for a, b in zip(p1, p2):
        assert (a.x, a.y) == pytest.approx((b.x, b.y))


# ---- _resolve_start -----------------------------------------------------
def test_resolve_start_free_passthrough() -> None:
    w = empty_world(20, 20, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig())
    s = Node(1.0, 1.0, 0.3)
    eff, true_s = pl._resolve_start(s)
    assert eff is s and true_s is None


def test_resolve_start_escape_when_stuck() -> None:
    w = empty_world(40, 40, res=0.1)
    cfg = PlannerConfig(escape_when_stuck=True, clearance_m=0.15,
                        escape_safety_dist_m=0.25)
    pl = Planner(w, RecordingLogger(), cfg)
    stuck = Node(0.05, 2.0, 0.0)            # on the left border wall
    assert not w.is_free(stuck.x, stuck.y)
    eff, true_s = pl._resolve_start(stuck)
    assert true_s is stuck                   # original kept
    assert w.is_free(eff.x, eff.y)
    d = w.dist_at_batch(np.array([eff.x]), np.array([eff.y]))[0]
    assert d >= 0.25


def test_resolve_start_snap_when_escape_disabled() -> None:
    w = empty_world(40, 40, res=0.1)
    cfg = PlannerConfig(escape_when_stuck=False, clearance_m=0.15)
    pl = Planner(w, RecordingLogger(), cfg)
    stuck = Node(0.05, 2.0, 0.7)
    eff, true_s = pl._resolve_start(stuck)
    assert true_s is None                    # snap drops the true start
    assert w.is_free(eff.x, eff.y)
    assert eff.theta == pytest.approx(0.7)   # snap preserves heading


# ---- _check_segment / corridor -----------------------------------------
def test_check_segment_free_and_blocked() -> None:
    w = empty_world(40, 40, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(connect_step=0.02))
    free, dmin = pl._check_segment(Node(1.0, 1.0, 0), Node(2.0, 1.0, 0))
    assert free and dmin > 0.0
    # segment that runs into the bottom wall.
    blocked, dmin2 = pl._check_segment(Node(1.0, 1.0, 0), Node(1.0, -1.0, 0))
    assert not blocked and dmin2 == inf


def test_corridor_check_disabled_is_true() -> None:
    w = empty_world(20, 20, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(check_arrival_corridor=False))
    assert pl._check_corridor_at_node(Node(1.0, 1.0, 0), 0.0)


def test_corridor_check_blocks_facing_wall() -> None:
    occ = np.zeros((10, 30), dtype=bool)
    occ[:, 20:] = True                       # wall at x >= 2.0
    w = OccupancyGridWorld.build(occ, 0.10, (0.0, 0.0), 0.04)
    cfg = PlannerConfig(check_arrival_corridor=True, corridor_halfwidth_m=0.15,
                        corridor_stop_dist_m=0.4, connect_step=0.05)
    pl = Planner(w, RecordingLogger(), cfg)
    node = Node(1.85, 0.5, 0.0)
    assert w.is_free(node.x, node.y)
    assert not pl._check_corridor_at_node(node, 0.0)     # facing into wall
    assert pl._check_corridor_at_node(node, pi)          # facing away


# ---- _cost_factor -------------------------------------------------------
def test_cost_factor_alpha_zero() -> None:
    pl = Planner(empty_world(5, 5), RecordingLogger(),
                 PlannerConfig(clearance_bias_alpha=0.0))
    assert pl._cost_factor(0.1) == 1.0


def test_cost_factor_hugs_wall_vs_open() -> None:
    cfg = PlannerConfig(clearance_m=0.15, clearance_bias_alpha=1.5,
                        clearance_bias_scale=0.10)
    pl = Planner(empty_world(5, 5), RecordingLogger(), cfg)
    assert pl._cost_factor(0.15) == pytest.approx(1.0 + 1.5)   # at clearance
    assert pl._cost_factor(inf) == pytest.approx(1.0)          # wide open


# ---- _shortcut / _resample_uniform -------------------------------------
def test_shortcut_collapses_collinear() -> None:
    w = empty_world(40, 40, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(connect_step=0.02))
    path = [Node(0.5, 1.0, 0), Node(1.5, 1.0, 0), Node(2.5, 1.0, 0)]
    out = pl._shortcut(path)
    assert len(out) == 2
    assert (out[0].x, out[-1].x) == pytest.approx((0.5, 2.5))


def test_shortcut_short_path_passthrough() -> None:
    pl = Planner(empty_world(5, 5), RecordingLogger(), PlannerConfig())
    path = [Node(0.5, 0.5, 0), Node(0.6, 0.6, 0)]
    assert pl._shortcut(path) is path


def test_resample_uniform_spacing() -> None:
    pl = Planner(empty_world(5, 5), RecordingLogger(), PlannerConfig())
    out = pl._resample_uniform([Node(0.0, 0.0, 0), Node(1.5, 0.0, 0)], 0.3)
    assert len(out) == 6
    segs = [out[i].distance(out[i + 1]) for i in range(len(out) - 1)]
    assert max(segs) == pytest.approx(0.3)
    assert (out[0].x, out[-1].x) == pytest.approx((0.0, 1.5))


def test_resample_disabled_and_short_path() -> None:
    pl = Planner(empty_world(5, 5), RecordingLogger(), PlannerConfig())
    p = [Node(0.0, 0.0, 0), Node(1.0, 0.0, 0)]
    assert pl._resample_uniform(p, 0.0) is p          # spacing <= 0 -> passthrough
    assert pl._resample_uniform(p, 5.0) is p          # total < spacing -> passthrough


# ---- misc surface -------------------------------------------------------
def test_node_repr() -> None:
    assert "x=" in repr(Node(1.0, 2.0, 0.5))


def test_make_sampler_variants() -> None:
    w = empty_world(10, 10, res=0.1)
    py_rng, np_rng = random.Random(0), np.random.default_rng(0)
    assert isinstance(_make_sampler(PlannerConfig(sampler_kind="uniform"),
                                    w, py_rng, np_rng), UniformSampler)
    assert isinstance(_make_sampler(PlannerConfig(sampler_kind="medial_axis"),
                                    w, py_rng, np_rng), MedialAxisSampler)
    with pytest.raises(ValueError):
        _make_sampler(PlannerConfig(sampler_kind="bogus"), w, py_rng, np_rng)


def test_medial_axis_sample_zero() -> None:
    s = MedialAxisSampler(empty_world(10, 10, res=0.1),
                          np.random.default_rng(0))
    assert s.sample_n(0) == []


# ---- non-batch world fallbacks -----------------------------------------
def test_medial_axis_without_is_free_batch() -> None:
    w = _NoBatchGrid(empty_world(30, 30, res=0.1))
    nodes = MedialAxisSampler(w, np.random.default_rng(0)).sample_n(30)
    assert all(w.is_free(n.x, n.y) for n in nodes)


def test_check_segment_scalar_fallback() -> None:
    w = _NoBatchGrid(empty_world(40, 40, res=0.1))
    pl = Planner(w, RecordingLogger(), PlannerConfig(connect_step=0.05))
    free, dmin = pl._check_segment(Node(1.0, 1.0, 0), Node(1.5, 1.0, 0))
    assert free and dmin == inf            # no dist_at_batch -> inf


def test_corridor_check_scalar_fallback() -> None:
    w = _NoBatchGrid(empty_world(20, 20, res=0.1))
    cfg = PlannerConfig(check_arrival_corridor=True, corridor_halfwidth_m=0.15,
                        corridor_stop_dist_m=0.3, connect_step=0.05)
    pl = Planner(w, RecordingLogger(), cfg)
    assert pl._check_corridor_at_node(Node(1.0, 1.0, 0), 0.0)


def test_corridor_check_zero_halfwidth() -> None:
    cfg = PlannerConfig(check_arrival_corridor=True, corridor_halfwidth_m=0.0)
    pl = Planner(empty_world(10, 10), RecordingLogger(), cfg)
    assert pl._check_corridor_at_node(Node(1.0, 1.0, 0), 0.0)


def test_check_segment_corridor_rejects_wall_arrival() -> None:
    occ = np.zeros((10, 30), dtype=bool)
    occ[:, 20:] = True
    w = OccupancyGridWorld.build(occ, 0.10, (0.0, 0.0), 0.04)
    cfg = PlannerConfig(check_arrival_corridor=True, corridor_halfwidth_m=0.15,
                        corridor_stop_dist_m=0.4, connect_step=0.05)
    pl = Planner(w, RecordingLogger(), cfg)
    free, dmin = pl._check_segment(Node(1.0, 0.5, 0), Node(1.85, 0.5, 0))
    assert not free and dmin == inf        # arrival corridor clips the wall


# ---- stuck-start branches ----------------------------------------------
def test_plan_stuck_no_escape_returns_none() -> None:
    pl = Planner(full_world(), RecordingLogger(),
                 PlannerConfig(escape_when_stuck=True, clearance_m=0.1))
    assert pl.plan(Node(0.5, 0.5, 0), Node(0.4, 0.4, 0)) is None


def test_plan_stuck_no_snap_returns_none() -> None:
    pl = Planner(full_world(), RecordingLogger(),
                 PlannerConfig(escape_when_stuck=False, clearance_m=0.1))
    assert pl.plan(Node(0.5, 0.5, 0), Node(0.4, 0.4, 0)) is None


def test_plan_with_escape_prepends_true_start() -> None:
    w = empty_world(40, 40, res=0.1)
    cfg = PlannerConfig(seed=0, escape_when_stuck=True, clearance_m=0.15,
                        escape_safety_dist_m=0.2)
    pl = Planner(w, RecordingLogger(), cfg)
    stuck = Node(0.05, 2.0, 0.0)           # on the wall
    path = pl.plan(stuck, Node(2.0, 2.0, 0.0))
    assert path is not None
    assert (path[0].x, path[0].y) == pytest.approx((stuck.x, stuck.y))


# ---- shortcut no-edge guard --------------------------------------------
def test_shortcut_returns_original_when_unconnectable() -> None:
    w = split_world()                       # solid wall between the two pts
    pl = Planner(w, RecordingLogger(), PlannerConfig(connect_step=0.05))
    path = [Node(0.5, 1.0, 0), Node(1.5, 1.0, 0), Node(1.6, 1.0, 0)]
    out = pl._shortcut(path)
    assert out == path                      # connectivity invariant violated


# ---- alley-dense sampling ----------------------------------------------
def test_sample_alley_nodes_returns_free_nodes() -> None:
    w = alley_world()
    cfg = PlannerConfig(seed=0, alley_dense_sampling=True,
                        alley_density_radius_m=0.3, alley_density_thresh=0.3,
                        alley_extra_samples=40, alley_jitter_m=0.05)
    pl = Planner(w, RecordingLogger(), cfg)
    nodes = pl._sample_alley_nodes(40)
    assert len(nodes) > 0
    assert all(w.is_free(n.x, n.y) for n in nodes)


def test_sample_alley_nodes_no_grid_world() -> None:
    class _Bare:
        def is_free(self, x: float, y: float) -> bool: return True
        def bounds(self) -> tuple: return (0.0, 1.0, 0.0, 1.0)
    pl = Planner(_Bare(), RecordingLogger(),
                 PlannerConfig(alley_dense_sampling=True))
    assert pl._sample_alley_nodes(10) == []


def test_sample_alley_nodes_threshold_too_high() -> None:
    w = alley_world()
    cfg = PlannerConfig(alley_dense_sampling=True, alley_density_thresh=2.0)
    pl = Planner(w, RecordingLogger(), cfg)
    assert pl._sample_alley_nodes(10) == []   # no cell exceeds threshold


def test_prm_build_appends_alley_nodes() -> None:
    w = alley_world()
    log = RecordingLogger()
    cfg = PlannerConfig(seed=0, prm_n_samples=50, prm_k_neighbors=8,
                        clearance_m=0.04, alley_dense_sampling=True,
                        alley_density_radius_m=0.3, alley_density_thresh=0.3,
                        alley_extra_samples=60)
    pl = Planner(w, log, cfg)
    pl._prm_build()
    assert pl._prm_nodes
    assert any("Alley-dense" in m for m in log.info_msgs)


# ---- PRM internals -----------------------------------------------------
def test_plan_prm_occupied_start() -> None:
    w = empty_world(20, 20, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(seed=0))
    assert pl.plan_prm(Node(0.0, 0.0, 0), Node(1.0, 1.0, 0)) is None  # corner wall


def test_prm_build_empty_then_query_none() -> None:
    pl = Planner(full_world(), RecordingLogger(), PlannerConfig(seed=0))
    pl._prm_build()
    assert pl._prm_nodes == []
    assert pl._prm_kdtree is None
    assert pl._prm_query(Node(0.5, 0.5, 0), Node(0.6, 0.6, 0)) is None


def test_prm_direct_fallback_edge() -> None:
    w = empty_world(40, 40, res=0.1)
    pl = Planner(w, RecordingLogger(), PlannerConfig(seed=0))
    # plan_prm directly with directly-connectable endpoints -> direct edge used.
    path = pl.plan_prm(Node(1.0, 1.0, 0), Node(1.5, 1.0, 0))
    assert path is not None
    assert (path[0].x, path[-1].x) == pytest.approx((1.0, 1.5))


def test_prm_query_versions_and_caches() -> None:
    w = block_world()                       # detour forces a PRM build
    cfg = PlannerConfig(seed=0, prm_n_samples=300, prm_k_neighbors=12,
                        clearance_m=0.10)
    pl = Planner(w, RecordingLogger(), cfg)
    s, g = Node(0.5, 0.5, 0), Node(4.5, 4.5, 0)
    assert pl.plan(s, g) is not None
    assert pl.prm_nodes() is not None
    edges = pl.prm_edges()
    assert edges is not None
    # sticky-edge cache hits.
    if pl._edge_factor:
        i, j = next(iter(pl._edge_factor))
        assert pl._prm_edge_free(i, j)[0]
    if pl._edge_blocked:
        i, j = next(iter(pl._edge_blocked))
        assert pl._prm_edge_free(i, j)[0] is False
    # world mutation -> version bump clears edge validities, topology stays.
    w.set_dynamic_from_detections([(0.8, 0.8)], 0.15)
    assert pl.plan(s, g) is not None


def test_prm_accessors_none_before_build() -> None:
    pl = Planner(empty_world(5, 5), RecordingLogger(), PlannerConfig())
    assert pl.prm_nodes() is None
    assert pl.prm_edges() is None


def test_planner_main_smoke() -> None:
    planner_mod.main()                      # toy-world PRM over both samplers


# ============================================================================
#  Replan-logic tests (PlannerNode in src/project/project/nodes/plan.py)
#
#  Covers:
#    cb_autodrive_status decision gates  -- fresh_path / enough_new_info /
#      stale path_id / allow_replan / state filter / terminal ack
#    _do_replan execution path           -- success, fail, exception,
#      give-up, log-odds commit ordering, re-seed across attempts
#    cb_goal + cb_initial_plan_retry     -- new-vs-same goal, retry obstacle
#      clear, terminal-ack-vs-pending-retry interaction
#    cb_scan counter                     -- accumulation + reset semantics
#
#  Bug-revealing tests are marked w/ `# BUG <A-E>:` per the audit synthesis.
#  They are intended to FAIL on current code and PASS after the fix lands.
# ============================================================================
import importlib
from unittest.mock import patch

from factories import make_planner_node, make_goal_msg, make_status_msg


def _import_plan():
    """Lazy import so ROS stubs are installed before plan.py loads."""
    return importlib.import_module("project.nodes.plan")


# ---- fixtures -----------------------------------------------------------
@pytest.fixture
def node():
    return make_planner_node()


@pytest.fixture
def replan_const():
    """The S_* state codes from plan.py."""
    pm = _import_plan()
    return pm.S_IDLE, pm.S_DRIVING, pm.S_BLOCKED, pm.S_DONE, pm.S_GAVE_UP


# ---- harness sanity -----------------------------------------------------
def test_harness_builds_planner_node(node) -> None:
    assert node._replan_attempts == 0
    assert node._responded_blocked_path_id == -1
    assert node._pub_path_id == 0
    assert node.world is not None and node.planner is not None
    assert node.last_goal_msg is None


# ---- cb_autodrive_status: filter / guard branches ----------------------
def test_status_short_msg_ignored(node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 0))   # data len 2 OK
    short = make_status_msg(S_BLOCKED, 0); short.data = [S_BLOCKED]
    node.cb_autodrive_status(short)
    assert node._replan_attempts <= 1                # only the first counted


def test_status_blocked_w_no_goal_does_nothing(node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    # last_goal_msg is None; even with matching path_id we must not replan.
    node._pub_path_id = 5
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 5))
    assert node._replan_attempts == 0
    assert node.publish_calls == []


def test_status_non_blocked_state_does_nothing(node, replan_const) -> None:
    S_IDLE, S_DRIVING, _, _, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 3
    for st in (S_IDLE, S_DRIVING):
        node.cb_autodrive_status(make_status_msg(st, 3))
    assert node._replan_attempts == 0


def test_status_stale_path_id_ignored(node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 7
    # BLOCKED for an OLD path the planner already moved past.
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 5))
    assert node._replan_attempts == 0
    # but _status_path_id is still tracked
    assert node._status_path_id == 5


def test_status_allow_replan_off_disables_replan(node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    pm = _import_plan()
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 1
    with patch.object(pm.PLANNER_CONFIG, "allow_replan", False):
        node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert node._replan_attempts == 0


# ---- cb_autodrive_status: fresh_path branch ----------------------------
def test_fresh_path_resets_attempts_and_triggers_replan(
        node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 1
    node._replan_attempts = 0                        # fresh budget
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    # _do_replan ran (attempts bumped to 1 on entry, then maybe back to 0
    # on plan success), and a Path was published.
    assert node.publish_calls, "expected a publish from _do_replan"
    assert node._responded_blocked_path_id == 1      # dedup tracks status id


def test_same_path_blocked_without_fresh_scans_does_not_replan(
        node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 1
    # First BLOCKED: fresh_path branch.
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    pre_publish_count = len(node.publish_calls)
    node._scans_since_last_replan = 0                # no fresh scans
    # Second BLOCKED on SAME path_id: enough_new_info gate -> no replan.
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert len(node.publish_calls) == pre_publish_count


def test_enough_new_info_retries_after_scan_count(
        node, replan_const) -> None:
    _, _, S_BLOCKED, _, _ = replan_const
    pm = _import_plan()
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 1
    # Force same-path branch by pre-setting dedup so fresh_path is False.
    node._responded_blocked_path_id = 1
    node._replan_attempts = 1
    node._scans_since_last_replan = pm.PLANNER_CONFIG.obstacle.scan_count
    pre = len(node.publish_calls)
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert len(node.publish_calls) == pre + 1        # one replan fired


# ---- cb_autodrive_status: terminal ack --------------------------------
def test_terminal_done_drops_goal_and_resets_attempts(
        node, replan_const) -> None:
    _, _, _, S_DONE, _ = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 5
    node._replan_attempts = 2
    node.cb_autodrive_status(make_status_msg(S_DONE, 5))
    assert node.last_goal_msg is None
    assert node._replan_attempts == 0


def test_terminal_gave_up_drops_goal(node, replan_const) -> None:
    _, _, _, _, S_GAVE_UP = replan_const
    node.last_goal_msg = make_goal_msg()
    node._pub_path_id = 5
    node.cb_autodrive_status(make_status_msg(S_GAVE_UP, 5))
    assert node.last_goal_msg is None


def test_terminal_stale_path_id_ignored(node, replan_const) -> None:
    """Terminal ack for an OLD path_id must NOT clear the current goal."""
    _, _, _, S_DONE, _ = replan_const
    g = make_goal_msg()
    node.last_goal_msg = g
    node._pub_path_id = 7
    node.cb_autodrive_status(make_status_msg(S_DONE, 5))     # stale
    assert node.last_goal_msg is g


# ---- cb_scan: counter accumulation ------------------------------------
def test_cb_scan_increments_counter(node) -> None:
    pm = _import_plan()
    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", False):
        # use_logodds=False short-circuits before accumulate_scan() is called
        # (which would need a real LaserScan); the counter still bumps.
        from types import SimpleNamespace as NS
        for _ in range(7):
            node.cb_scan(NS(ranges=[], angle_min=0.0, angle_increment=0.0,
                            range_min=0.0, range_max=10.0))
    assert node._scans_since_last_replan == 7


# ---- _do_replan: happy path -------------------------------------------
def test_do_replan_success_resets_attempts_and_publishes(node) -> None:
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._status_path_id = 4
    node._do_replan()
    assert node._replan_attempts == 0
    assert node._responded_blocked_path_id == 4
    assert any(c[0] == 'full' for c in node.publish_calls)


def test_do_replan_no_goal_msg_is_noop(node) -> None:
    node.last_goal_msg = None
    node._do_replan()
    assert node.publish_calls == []
    assert node._replan_attempts == 0


def test_do_replan_tf_failure_bumps_dedup_but_not_attempts(
        node) -> None:
    """If goal frame isn't 'map' and TF lookup fails, attempts must not bump
    (TF flakes shouldn't burn the replan budget). Dedup IS bumped to avoid
    50-Hz spinning on a TF outage."""
    node.last_goal_msg = make_goal_msg(frame='odom')
    node._status_path_id = 9
    pre_attempts = node._replan_attempts
    node._do_replan()
    assert node._replan_attempts == pre_attempts
    assert node._responded_blocked_path_id == 9
    assert node.publish_calls == []


# ---- _do_replan: failure / give-up paths ------------------------------
def test_do_replan_plan_failure_increments_attempts(node) -> None:
    """Unreachable goal (outside world bounds) -> _try_plan returns None
    -> attempts bumps, no publish, dedup bumps."""
    node.last_goal_msg = make_goal_msg(x=999.0, y=999.0)     # OOB
    node._status_path_id = 2
    node._do_replan()
    assert node._replan_attempts == 1
    assert node.publish_calls == []
    assert node._responded_blocked_path_id == 2


def test_do_replan_give_up_after_max_attempts(node) -> None:
    """K-th failure publishes empty path, clears goal, resets attempts."""
    pm = _import_plan()
    k = pm.PLANNER_CONFIG.replan_max_attempts
    node.last_goal_msg = make_goal_msg(x=999.0, y=999.0)
    node._replan_attempts = k - 1
    node._do_replan()
    assert node._replan_attempts == 0                         # reset on give-up
    assert node.last_goal_msg is None
    assert any(c[0] == 'empty' for c in node.publish_calls)


# ---- BUG A: exception in _do_replan leaks _replan_attempts ------------
def test_BUG_A_exception_in_replan_does_not_lock_budget(node) -> None:
    """An exception inside _do_replan body must NOT leak _replan_attempts.

    Current code bumps attempts at plan.py:355 BEFORE the body that can
    raise; the except handler only writes _responded_blocked_path_id. After
    K exceptions on the same path_id, `enough_new_info` gates out forever
    (attempts >= max). fresh_path can still rescue via NEW path_id, but
    same-path replan is permanently locked.
    """
    pm = _import_plan()
    from project.lowlevel.world import OccupancyGridWorld
    k = pm.PLANNER_CONFIG.replan_max_attempts
    node.last_goal_msg = make_goal_msg()
    node._status_path_id = 3

    def _boom(self, *_a, **_kw):
        raise RuntimeError("simulated transient world failure")

    # commit_obstacles is called from _do_replan when use_logodds is on.
    # Patch on the class (OccupancyGridWorld uses __slots__, blocking
    # per-instance patching of methods).
    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", True), \
         patch.object(OccupancyGridWorld, "commit_obstacles", _boom):
        for _ in range(k):
            node._do_replan()

    # K-th exception triggers full give-up: all three post-conditions must
    # hold (AND, not OR -- a partial fix that only publishes empty without
    # resetting state would silently pass an OR-assertion).
    assert node._replan_attempts == 0, (
        f"K-th exception give-up must reset attempts; got {node._replan_attempts}")
    assert node.last_goal_msg is None, "K-th exception give-up must drop goal"
    assert any(c[0] == 'empty' for c in node.publish_calls), (
        "K-th exception give-up must publish empty Path")


# ---- BUG A stamp-cache: K-th-exception give-up uses the cached stamp ---
def test_BUG_A_giveup_publishes_with_goal_stamp(node) -> None:
    """The K-th-exception give-up branch publishes empty Path with the
    stamp cached at the TOP of _do_replan (`stamp = self.last_goal_msg.
    header.stamp`), not a fresh read at except-time. Sentinel header.stamp
    on the goal -> assert the published stamp is that sentinel object."""
    pm = _import_plan()
    from project.lowlevel.world import OccupancyGridWorld
    from types import SimpleNamespace as NS
    k = pm.PLANNER_CONFIG.replan_max_attempts

    g = make_goal_msg()
    sentinel_stamp = NS(sec=12345, nanosec=67890)
    g.header.stamp = sentinel_stamp
    node.last_goal_msg = g
    node._status_path_id = 1

    def _boom(self, *_a, **_kw):
        raise RuntimeError("simulated transient world failure")

    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", True), \
         patch.object(OccupancyGridWorld, "commit_obstacles", _boom):
        for _ in range(k):
            node._do_replan()

    empty_pubs = [c for c in node.publish_calls if c[0] == 'empty']
    assert empty_pubs, "K-th-exception give-up must publish empty"
    # publish_calls format from harness: ('empty', stamp)
    assert empty_pubs[-1][1] is sentinel_stamp, (
        "empty publish must use the cached goal stamp; a re-read at "
        "except-time would risk dereferencing a mid-flight-cleared "
        "last_goal_msg (today's mutex prevents this, but defensive cache "
        "should not regress)")


# ---- Re-seed contract: each successful replan must use a fresh seed ---
def test_reseed_advances_across_consecutive_replans(node) -> None:
    """`set_seed` must produce a different PRM sample set on EACH replan.

    Subtle: `_replan_attempts` resets to 0 on success, so naively
    `seed + attempts = seed + 1` on every replan. BUT `Planner.set_seed`
    (planner.py:241) mutates `cfg.seed` IN PLACE, so the read of
    `base_seed = self.cfg.seed` (plan.py:379) picks up the previous
    successful replan's seed value -- giving monotonic advance.

    Pinning this fragile contract: if planner.set_seed ever stops mutating
    cfg.seed (e.g. accepts a kwarg without mutating state), or plan.py
    snapshots base_seed once at init, replans collapse to identical PRMs.
    """
    seeds_used: list[int] = []
    real_set_seed = node.planner.set_seed

    def _capture(s):
        seeds_used.append(int(s))
        return real_set_seed(s)

    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    with patch.object(node.planner, "set_seed", side_effect=_capture):
        # Three consecutive same-path BLOCKED replans, each succeeds.
        for path_id in (1, 2, 3):
            node._pub_path_id = path_id
            node._status_path_id = path_id
            node._do_replan()

    # Each replan should diverge in seed. Currently they don't.
    assert len(set(seeds_used)) == len(seeds_used), (
        f"set_seed reused values across replans: {seeds_used}")


# ---- BUG D: cb_initial_plan_retry never clears obstacle map -----------
def test_BUG_D_initial_plan_retry_clears_obstacle_map(node) -> None:
    """`cb_initial_plan_retry` re-passes the SAME msg object to cb_goal.
    `_is_new_goal` compares against `last_goal_msg` which IS that object ->
    returns False -> obstacle map NOT cleared on retry. If the initial plan
    failed because of polluted log-odds, every 1Hz retry inherits it."""
    pm = _import_plan()
    msg = make_goal_msg()
    node.last_goal_msg = msg
    node._pending_initial_plan = True
    # Pollute the obstacle map BEFORE the retry.
    node.world._dyn_mask[5:8, 5:8] = True
    pre_dyn = int(node.world._dyn_mask.sum())
    assert pre_dyn > 0

    with patch.object(pm.PLANNER_CONFIG, "allow_replan", True):
        node.cb_initial_plan_retry()

    post_dyn = int(node.world._dyn_mask.sum())
    assert post_dyn == 0, (
        f"initial-plan retry left {post_dyn} dyn cells (was {pre_dyn}); "
        f"obstacle map must clear on each retry since the bot has no "
        f"way to know the prior failure wasn't dyn-map-induced")


# ---- BUG E: empty Path on initial-plan failure -> GAVE_UP nukes retry  -
def test_BUG_E_initial_plan_pending_survives_terminal_ack(
        node, replan_const) -> None:
    """When the initial plan fails, the node publishes an empty Path and
    sets `_pending_initial_plan = True`. Autodrive will see the empty Path,
    call ctrl.giveup(), and publish S_GAVE_UP. cb_autodrive_status then
    nukes `last_goal_msg = None`, after which cb_initial_plan_retry guards
    on `last_goal_msg is None` and never retries. The 1Hz retry never fires."""
    _, _, _, _, S_GAVE_UP = replan_const
    # Simulate the sequence: cb_goal fails -> _publish_empty_path was called
    # -> _pending_initial_plan = True -> autodrive sends GAVE_UP for that id.
    g = make_goal_msg()
    node.last_goal_msg = g
    node._pub_path_id = 1                                    # was bumped by empty pub
    node._replan_attempts = 0
    node._pending_initial_plan = True
    pre_pubs = len(node.publish_calls)

    node.cb_autodrive_status(make_status_msg(S_GAVE_UP, 1))

    # Tight assertions: GAVE_UP ack MUST early-return before mutating state.
    # An OR with the retry's success would mask a partial fix that nukes
    # last_goal_msg and relies on the retry to immediately re-plan.
    assert node.last_goal_msg is g, (
        "BUG E fix must preserve last_goal_msg on terminal ack while pending")
    assert node._pending_initial_plan is True, (
        "BUG E fix must preserve _pending_initial_plan flag")
    assert node._replan_attempts == 0, (
        "_replan_attempts should not change on guarded terminal ack")
    assert len(node.publish_calls) == pre_pubs, (
        "terminal-ack early-return must not trigger any publish")

    # Now the retry timer fires -- because last_goal_msg survived, the retry
    # actually runs and (in the test harness's empty world) succeeds.
    node.cb_initial_plan_retry()
    assert len(node.publish_calls) > pre_pubs


# ---- cb_goal: new vs same-goal reset semantics ------------------------
def test_cb_goal_new_goal_resets_replan_state(node) -> None:
    g1 = make_goal_msg(x=2.0, y=2.0)
    g2 = make_goal_msg(x=3.0, y=3.0)
    node.last_goal_msg = g1
    node._replan_attempts = 2
    node._responded_blocked_path_id = 4
    node._scans_since_last_replan = 9
    node.cb_goal(g2)
    assert node._replan_attempts == 0
    assert node._responded_blocked_path_id == -1
    assert node._scans_since_last_replan == 0


def test_cb_goal_same_pose_preserves_replan_state(node) -> None:
    """_is_new_goal compares pose-content: identical pose -> NO reset.
    cb_goal does NOT call _do_replan; it calls _try_plan + publish directly.
    So `_replan_attempts` is PRESERVED across same-pose re-issue. This is
    documented behavior (retry-without-reset); pinning so a future refactor
    doesn't silently zero state on every same-pose click."""
    g1 = make_goal_msg(x=2.0, y=2.0)
    g2 = make_goal_msg(x=2.0, y=2.0)                          # SAME pose, fresh msg
    node.last_goal_msg = g1
    node._replan_attempts = 2
    node._responded_blocked_path_id = 4
    node._scans_since_last_replan = 9
    node.cb_goal(g2)
    assert node._replan_attempts == 2                # NOT reset on same-pose
    assert node._responded_blocked_path_id == 4
    assert node._scans_since_last_replan == 9


def test_is_new_goal_xy_tolerance() -> None:
    """1e-3 tolerance on x/y matches the implementation."""
    node = make_planner_node()
    g1 = make_goal_msg(x=2.0, y=2.0)
    node.last_goal_msg = g1
    assert node._is_new_goal(make_goal_msg(x=2.0, y=2.0)) is False
    assert node._is_new_goal(make_goal_msg(x=2.0005, y=2.0)) is False
    assert node._is_new_goal(make_goal_msg(x=2.01,   y=2.0)) is True
    assert node._is_new_goal(make_goal_msg(x=2.0,    y=2.01)) is True


# ---- F4: reset_dyn_mask method + cb_goal retry uses it (preserves log-odds)
def test_F4_reset_dyn_mask_preserves_logodds() -> None:
    """`reset_dyn_mask` must clear `_dyn_mask` only -- `_logodds` survives.
    Contrast with `clear_obstacle_map` which zeros both."""
    w = empty_world(20, 20, res=0.1)
    w._dyn_mask[5:8, 5:8] = True
    w._logodds[10, 10] = 2.5                         # above default threshold
    w.reset_dyn_mask()
    assert int(w._dyn_mask.sum()) == 0
    assert float(w._logodds[10, 10]) == 2.5


def test_F4_cb_goal_retry_preserves_logodds(node) -> None:
    """cb_goal retry path (pending_initial_plan branch) must call
    `reset_dyn_mask` (preserves `_logodds`), NOT `clear_obstacle_map`
    (which zeros log-odds). 1Hz retries that wipe log-odds defeat the
    bot's ability to use scan evidence accumulated between attempts.

    This distinguishes the post-hostile-review fix from the rev-1 spec's
    `clear_obstacle_map`: replacing the call with `clear_obstacle_map`
    breaks this test."""
    g = make_goal_msg()
    node.last_goal_msg = g
    node._pending_initial_plan = True
    # Pre-load both layers: log-odds (must survive) AND dyn_mask (must clear).
    node.world._logodds[10:13, 10:13] = 3.0          # well above threshold
    node.world._dyn_mask[5:8, 5:8] = True             # stale, must go
    pre_logodds_sum = float(node.world._logodds.sum())

    node.cb_initial_plan_retry()

    # dyn_mask cleared
    assert int(node.world._dyn_mask[5:8, 5:8].sum()) == 0, (
        "stale dyn_mask cells must be cleared on retry")
    # log-odds preserved (the whole point of reset_dyn_mask vs clear_obstacle_map)
    assert float(node.world._logodds.sum()) == pytest.approx(pre_logodds_sum), (
        "log-odds must survive retry -- accumulating evidence between 1Hz "
        "retries is the bot's only source of lidar-derived obstacles")


def test_F4_cb_goal_new_goal_does_full_clear(node) -> None:
    """Symmetric pin: on a NEW goal (vs retry), cb_goal MUST do a full
    clear_obstacle_map (both layers) -- a fresh user goal should not
    inherit lidar evidence from a previous mission."""
    g_old = make_goal_msg(x=2.0, y=2.0)
    g_new = make_goal_msg(x=3.5, y=3.5)
    node.last_goal_msg = g_old
    node.world._logodds[10:13, 10:13] = 3.0
    node.world._dyn_mask[5:8, 5:8] = True

    node.cb_goal(g_new)

    assert float(node.world._logodds.sum()) == 0.0, (
        "new goal must zero log-odds (clear_obstacle_map)")
    assert int(node.world._dyn_mask.sum()) == 0


# ---- F1: cb_map mid-replan world swap is safe ------------------------
def test_F1_cb_map_swap_mid_replan_is_safe(node) -> None:
    """`cb_map` is on `_cg_io`; `_do_replan` on `_cg_plan` -- no mutex. A
    `/map` republish can swap `self.world`/`self.planner` between two reads
    inside `_do_replan`. The fix snapshots both to locals at entry (and
    `_try_plan` accepts an explicit planner arg) so the replan completes
    against a consistent pair.

    Discriminator: the SWAPPED world is fully occupied (no path possible).
    With the snapshot fix, planning runs against the ORIGINAL empty world
    and succeeds. Without the fix, _try_plan reads self.planner (swapped),
    which plans against the swapped fully-occupied world and returns None
    -> no 'full' publish.
    """
    import numpy as np
    from project.lowlevel.planner import Planner, PlannerConfig
    from project.lowlevel.world import OccupancyGridWorld

    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    original_planner = node.planner

    # Discriminator world: fully occupied -> no path possible.
    blocked_occ = np.ones((40, 40), dtype=bool)
    swapped_world = OccupancyGridWorld.build(blocked_occ, 0.1, (0.0, 0.0), 0.04)
    swapped_planner = Planner(swapped_world, node._test_logger,
                              PlannerConfig(seed=99))

    real_invalidate = original_planner.invalidate_prm

    def swap_and_invalidate():
        node.world = swapped_world
        node.planner = swapped_planner
        return real_invalidate()

    with patch.object(original_planner, "invalidate_prm",
                      side_effect=swap_and_invalidate):
        node._status_path_id = 1
        node._do_replan()                            # must not crash

    # Replan ran against the SNAPSHOTTED original world+planner -> 'full'.
    # If the snapshot fix were reverted, planning would route through the
    # swapped fully-occupied world via self.planner reads inside _try_plan,
    # return None, and produce zero 'full' publishes.
    assert any(c[0] == 'full' for c in node.publish_calls), (
        "snapshot fix incomplete: _try_plan re-read self.planner and got "
        "the swapped (unreachable) world")


# ---- Integration: BLOCKED -> replan -> BLOCKED -> give-up sequence -----
def test_integration_blocked_to_giveup_sequence(
        node, replan_const) -> None:
    """Drive a full give-up sequence and assert state at each step."""
    _, _, S_BLOCKED, _, _ = replan_const
    pm = _import_plan()
    k = pm.PLANNER_CONFIG.replan_max_attempts
    # Make the planner fail by aiming at an unreachable goal.
    node.last_goal_msg = make_goal_msg(x=999.0, y=999.0)
    node._pub_path_id = 1

    # K BLOCKEDs at same path_id; gate via fresh_path on the FIRST, then
    # via enough_new_info on subsequent.
    for _ in range(k):
        node._scans_since_last_replan = pm.PLANNER_CONFIG.obstacle.scan_count
        node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))

    # Eventually give-up: empty path published, goal cleared, attempts=0.
    assert node.last_goal_msg is None
    assert node._replan_attempts == 0
    assert any(c[0] == 'empty' for c in node.publish_calls)


# ---- path_id echo contract (planner -> autodrive -> planner) ---------
def test_pathid_echo_set_path_adopts_planner_id() -> None:
    """ctrl.set_path(path_id=N) adopts N instead of incrementing locally.
    Lets autodrive echo the planner's _pub_path_id back via /autodrive_status
    so the gate `new_path_id == _pub_path_id` survives restart/late-join."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform
    log = RecordingLogger()
    ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    ctrl.set_path([PlanarTransform.basic(1.0, 0.0, 0.0)],
                  PlanarTransform.identity(), path_id=42)
    assert ctrl.path_id == 42
    ctrl.set_path([PlanarTransform.basic(2.0, 0.0, 0.0)],
                  PlanarTransform.identity(), path_id=99)
    assert ctrl.path_id == 99


def test_pathid_echo_giveup_adopts_planner_id() -> None:
    """ctrl.giveup(path_id=N) adopts N. Empty Path from planner stamps
    the same path_id N as the corresponding full-path bump."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    log = RecordingLogger()
    ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    ctrl.giveup(path_id=17)
    assert ctrl.path_id == 17


def test_pathid_echo_legacy_fallback_increments() -> None:
    """No path_id arg => legacy local +=1 behavior (back-compat)."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform
    log = RecordingLogger()
    ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    assert ctrl.path_id == 0
    ctrl.set_path([PlanarTransform.basic(1.0, 0.0, 0.0)],
                  PlanarTransform.identity())
    assert ctrl.path_id == 1
    ctrl.giveup()
    assert ctrl.path_id == 2


def test_pathid_planner_stamps_frame_id_suffix() -> None:
    """Planner's /path frame_id must be 'map#N' so autodrive can parse N.
    Verify via the harness's publish recorder + a peek at the real msg."""
    # The harness recorder doesn't construct a real Path msg -- instead,
    # exercise the contract by checking that _pub_path_id is monotone and
    # the recorded entries carry the path nodes in order. Real frame_id
    # is exercised when the real publisher runs; here we pin the planner-
    # side counter behavior.
    n = make_planner_node()
    n.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    pre = n._pub_path_id
    n._status_path_id = 1
    n._do_replan()
    assert n._pub_path_id == pre + 1, "successful replan must bump _pub_path_id"


def test_pathid_desync_recovery_via_adopted_id() -> None:
    """Simulate autodrive restart: ctrl.path_id was advanced beyond
    planner._pub_path_id (e.g. restart of the WRONG node). After the next
    planner /path, ctrl.path_id ADOPTS the planner's id, re-aligning the
    gate. Without echo, ctrl.path_id would just +=1 and stay desynced."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform
    log = RecordingLogger()
    ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    # Pre-existing skew: ctrl thinks it's at 47, planner is at 5.
    ctrl.path_id = 47
    ctrl.set_path([PlanarTransform.basic(1.0, 0.0, 0.0)],
                  PlanarTransform.identity(), path_id=5)
    assert ctrl.path_id == 5, "echo must overwrite local counter on adoption"


def test_pathid_autodrive_parses_frame_id_suffix() -> None:
    """Autodrive cb_path parses 'map#N' frame_id and calls ctrl.set_path
    with path_id=N. Sole entrypoint where the echo contract is established."""
    from types import SimpleNamespace as NS
    import tf2_ros
    from project.nodes.autodrive import AutoDriveNode
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG

    n = object.__new__(AutoDriveNode)
    log = RecordingLogger()
    n.ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    n._path_frame = 'map'
    n._dets_frame = 'map'
    from shared169.planartransform import PlanarTransform
    n._tf_op = PlanarTransform.identity()
    n._tf_od = PlanarTransform.identity()
    n.tfBuffer = tf2_ros.Buffer()
    n.get_logger = lambda: log
    n.pub_status = NS(publish=lambda msg: None)

    # Construct a Path msg with frame_id "map#7" and one waypt.
    path_msg = NS(
        header=NS(frame_id='map#7', stamp=NS(sec=0, nanosec=0)),
        poses=[NS(pose=NS(
            position=NS(x=1.0, y=0.0, z=0.0),
            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))])
    n.cb_path(path_msg)
    assert n.ctrl.path_id == 7, "autodrive must adopt the planner-stamped id"
    assert n._path_frame == 'map', "frame stripped of '#N' suffix for TF"


def test_pathid_autodrive_giveup_parses_suffix() -> None:
    """Empty Path with 'map#N' frame_id -> ctrl.giveup adopts N."""
    from types import SimpleNamespace as NS
    import tf2_ros
    from project.nodes.autodrive import AutoDriveNode
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG

    n = object.__new__(AutoDriveNode)
    log = RecordingLogger()
    n.ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    n.tfBuffer = tf2_ros.Buffer()
    n.get_logger = lambda: log
    n.pub_status = NS(publish=lambda msg: None)

    empty = NS(header=NS(frame_id='map#11', stamp=NS(sec=0, nanosec=0)), poses=[])
    n.cb_path(empty)
    assert n.ctrl.path_id == 11


def test_pathid_autodrive_legacy_no_suffix_falls_back() -> None:
    """frame_id='map' (no '#') -> legacy +=1 behavior preserved."""
    from types import SimpleNamespace as NS
    import tf2_ros
    from project.nodes.autodrive import AutoDriveNode
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform

    n = object.__new__(AutoDriveNode)
    log = RecordingLogger()
    n.ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    n._path_frame = 'map'
    n._tf_op = PlanarTransform.identity()
    n.tfBuffer = tf2_ros.Buffer()
    n.get_logger = lambda: log
    n.pub_status = NS(publish=lambda msg: None)

    n.ctrl.path_id = 3
    path_msg = NS(
        header=NS(frame_id='map', stamp=NS(sec=0, nanosec=0)),
        poses=[NS(pose=NS(
            position=NS(x=1.0, y=0.0, z=0.0),
            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))])
    n.cb_path(path_msg)
    assert n.ctrl.path_id == 4, "no suffix -> +=1 (legacy)"


def test_pathid_autodrive_discards_stale_trajopt() -> None:
    """cb_traj_states with frame_id 'map#N' where N != ctrl.path_id MUST
    discard the msg. This is the fix for the race where MPC publishes
    /trajopt/* for an OLD path RIGHT AFTER autodrive received the new
    /path and bumped ctrl.path_id."""
    from types import SimpleNamespace as NS
    import tf2_ros
    from project.nodes.autodrive import AutoDriveNode
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG

    n = object.__new__(AutoDriveNode)
    log = RecordingLogger()
    n.ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    n.tfBuffer = tf2_ros.Buffer()
    n.get_logger = lambda: log
    n.get_clock = lambda: NS(now=lambda: NS(nanoseconds=0))

    n.ctrl.path_id = 5
    # Stamp the traj as belonging to a DIFFERENT path_id (3) -- stale.
    stale_traj = NS(
        header=NS(frame_id='map#3', stamp=NS(sec=0, nanosec=0)),
        poses=[NS(pose=NS(
            position=NS(x=1.0, y=0.0, z=0.0),
            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
            header=NS(stamp=NS(sec=0, nanosec=0)))])
    n.cb_traj_states(stale_traj)
    assert n.ctrl.traj_states is None, "stale trajopt for prior path must be dropped"

    # Matching path_id must be accepted.
    fresh_traj = NS(
        header=NS(frame_id='map#5', stamp=NS(sec=0, nanosec=0)),
        poses=[NS(pose=NS(
            position=NS(x=1.0, y=0.0, z=0.0),
            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
            header=NS(stamp=NS(sec=0, nanosec=0)))])
    n.cb_traj_states(fresh_traj)
    assert n.ctrl.traj_states is not None
    assert len(n.ctrl.traj_states) == 1


# ---- Empty Path (halt) latched on /path with stamped path_id ---------
def test_empty_path_published_on_pubpath_with_stamped_id() -> None:
    """_publish_empty_path publishes an empty Path on /path (TRANSIENT_LOCAL
    latched) so a late-joining autodrive parks in GAVE_UP rather than
    auto-driving a stale prior path. frame_id="map#N" carries the planner's
    path_id for echo. Order: mpc.set_path([]) BEFORE pubpath.publish."""
    import importlib
    pm = importlib.import_module("project.nodes.plan")
    n = object.__new__(pm.PlannerNode)
    log = RecordingLogger()
    n._test_logger = log
    n.get_logger = lambda: log

    order: list = []
    pubpath_msgs: list = []
    n.pubpath = type('P', (), {
        'publish': lambda self, m: (order.append('pub'), pubpath_msgs.append(m))
    })()
    n.mpc = type('M', (), {
        'set_path': lambda self, lst: order.append(f'mpc:{len(lst)}')
    })()
    n._pub_path_id = 9

    pm.PlannerNode._publish_empty_path(n, "stamp_sentinel")

    assert n._pub_path_id == 10, "give-up must bump _pub_path_id"
    assert len(pubpath_msgs) == 1, "empty Path must publish to /path"
    msg = pubpath_msgs[0]
    # `poses` is never explicitly set in _publish_empty_path -> in production
    # ROS msgs default to []; in our stub, the attribute is the lazy default.
    poses_attr = msg.__dict__.get('poses', None)
    assert poses_attr in ([], None), (
        f"empty Path must have no poses; got {poses_attr!r}")
    assert msg.header.frame_id == 'map#10', (
        f"frame_id must carry stamped path_id; got {msg.header.frame_id!r}")
    assert order == ['mpc:0', 'pub'], (
        f"mpc.set_path([]) must run BEFORE pubpath.publish; got {order}")


# ---- Missing fix-revert tests (post-hostile-review) -------------------
def test_T1_1_publish_path_calls_mpc_before_pubpath() -> None:
    """Tier 1.1: in _publish_path, mpc.set_path MUST run BEFORE
    pubpath.publish. Reverse order opens a 1-tick stale-/trajopt/* window
    where an in-flight cb_mpc_solve emits a trajectory tagged with the
    new path_id but computed against the OLD waypts."""
    import importlib
    pm = importlib.import_module("project.nodes.plan")
    from project.lowlevel.planner import Node as PNode
    n = object.__new__(pm.PlannerNode)
    log = RecordingLogger()
    n._test_logger = log
    n.get_logger = lambda: log
    order: list = []
    n.pubpath = type('P', (), {'publish': lambda self, m: order.append('pub')})()
    n.mpc = type('M', (), {
        'set_path': lambda self, lst: order.append(f'mpc:{len(lst)}')
    })()
    # Stub _publish_path_markers to avoid Marker.* enum stubs.
    n._publish_path_markers = lambda path, stamp: None
    n._pub_path_id = 4

    pm.PlannerNode._publish_path(n, [PNode(0.0, 0.0, 0.0),
                                       PNode(1.0, 0.0, 0.0)], "stamp")

    assert order[0].startswith('mpc:'), (
        f"mpc.set_path must run first; got {order}")
    assert order[1] == 'pub', f"pubpath.publish must run second; got {order}"


def test_T1_2_set_path_does_not_null_traj_last_t() -> None:
    """Tier 1.2 (post-hostile-review): set_path must NOT null _traj_last_t.
    Nulling would short-circuit the watchdog into immediate fallback on
    the next /odom tick after every new /path."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform
    c = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, RecordingLogger())
    c._traj_last_t = 5.0                              # simulate fresh traj
    c.set_path([PlanarTransform.basic(1.0, 0.0, 0.0)],
               PlanarTransform.identity())
    assert c._traj_last_t == 5.0, (
        "set_path must preserve _traj_last_t -- the prior value (5.0) "
        "was recent and should not be nulled")


def test_T1_2b_exit_fallback_now_zero_preserves_traj_last_t() -> None:
    """Tier 1.2b (post-hostile-review): _exit_fallback with now_s=0.0
    (force-exit from set_path) must NOT null _traj_last_t. Old code's
    `now_s if > 0 else None` guard inverted the bug it was supposed to fix."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    c = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, RecordingLogger())
    c._traj_last_t = 7.0
    c.qp_infeasible = True
    c._fallback_until = 3.0
    c._exit_fallback("test", now_s=0.0, force=True)
    assert c._traj_last_t == 7.0, (
        "force-exit with no now_s must leave _traj_last_t intact")
    assert c.qp_infeasible is False


def test_T1_3_set_traj_states_drops_stale_controls_on_shape_change() -> None:
    """Tier 1.3 (symmetric len check): if traj_controls is already loaded
    and incoming states-1 != len(traj_controls), drop the stale controls.
    Closes the out-of-order delivery race where new states arrive with a
    different horizon size than the still-buffered controls."""
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    c = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, RecordingLogger())
    # Load 3 states + 2 controls (valid, len-2 = len-states-1).
    c.set_traj_states([(0.0, 0.0, 0.0, 0.0)] * 3, 1.0)
    c.set_traj_controls([(0.1, 0.0)] * 2)
    assert c.traj_controls is not None and len(c.traj_controls) == 2
    # Now states grow to 5 (controls would need to be len-4); old controls
    # of len-2 must be dropped.
    c.set_traj_states([(0.0, 0.0, 0.0, 0.0)] * 5, 2.0)
    assert c.traj_controls is None, (
        "stale controls (len 2) must be dropped when states-1 (4) shifts")


def test_T2_1_cb_mpc_solve_publishes_empty_traj_when_idle() -> None:
    """Tier 2.1: when MPC returns sol=None (idle / all waypts reached),
    cb_mpc_solve must publish an empty /trajopt/traj_states with the
    current planner path_id stamped in frame_id. Otherwise autodrive
    replays the last (N+1)-step plan and overshoots the goal."""
    import importlib
    pm = importlib.import_module("project.nodes.plan")
    n = object.__new__(pm.PlannerNode)
    log = RecordingLogger()
    n._test_logger = log
    n.get_logger = lambda: log
    n._mpc_last_tick = None
    n._mpc_dt_window = __import__('collections').deque(maxlen=100)
    n._mpc_solve_window = __import__('collections').deque(maxlen=100)
    n._mpc_skip_count = 0
    n._mpc_tick_count = 0
    # World + start_pt set, MPC returns None (idle).
    n.world = empty_world(20, 20, res=0.1)
    from shared169.planartransform import PlanarTransform
    n.start_pt = PlanarTransform.basic(1.0, 1.0, 0.0)
    n.v_cur = 0.0
    n.w_cur = 0.0
    n._pub_path_id = 7
    n.mpc = type('M', (), {'solve': lambda self, *a, **k: None})()
    # Recorders for the 3 trajopt publishers + ref markers.
    traj_states_pubs: list = []
    n.pub_traj_states = type('P', (), {
        'publish': lambda self, m: traj_states_pubs.append(m)})()
    traj_controls_pubs: list = []
    n.pub_traj_controls = type('P', (), {
        'publish': lambda self, m: traj_controls_pubs.append(m)})()
    n.pub_qp_infeasible = type('P', (), {'publish': lambda self, m: None})()
    n.pub_traj_markers  = type('P', (), {'publish': lambda self, m: None})()
    n.pub_ref_markers   = type('P', (), {'publish': lambda self, m: None})()
    # Clock stub
    n.get_clock = lambda: type('C', (), {
        'now': lambda self: type('T', (), {'nanoseconds': 0,
                                            'to_msg': lambda self: None})()})()

    pm.PlannerNode.cb_mpc_solve(n)

    assert len(traj_states_pubs) == 1, (
        "MPC-idle must publish exactly one empty /trajopt/traj_states")
    assert traj_states_pubs[0].header.frame_id == 'map#7', (
        "empty traj must carry the current _pub_path_id stamp")


def test_pathid_negative_suffix_rejected() -> None:
    """Defensive: 'map#-3' (negative path_id) -> autodrive treats as
    malformed and falls back to legacy +=1 instead of adopting -3."""
    from types import SimpleNamespace as NS
    import tf2_ros
    from project.nodes.autodrive import AutoDriveNode
    from project.lowlevel.controls import DriveController
    from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
    from shared169.planartransform import PlanarTransform
    n = object.__new__(AutoDriveNode)
    log = RecordingLogger()
    n.ctrl = DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, log)
    n._path_frame = 'map'
    n._tf_op = PlanarTransform.identity()
    n.tfBuffer = tf2_ros.Buffer()
    n.get_logger = lambda: log
    n.pub_status = NS(publish=lambda msg: None)
    n.ctrl.path_id = 4
    msg = NS(header=NS(frame_id='map#-3', stamp=NS(sec=0, nanosec=0)),
             poses=[NS(pose=NS(
                 position=NS(x=1.0, y=0.0, z=0.0),
                 orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))])
    n.cb_path(msg)
    # Negative path_id must be rejected -> legacy +=1 from 4 -> 5
    assert n.ctrl.path_id == 5, (
        f"negative suffix must be rejected; got {n.ctrl.path_id}")
