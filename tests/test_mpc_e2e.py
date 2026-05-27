"""End-to-end tests for MpcController orchestration logic.

Spec: docs interface-mpc-controller.md. Covers warm-start invalidation,
greedy waypt advance, idle-vs-infeasible return values, lock semantics,
set_path state reset. NOTE: these tests drive the real OSQP/SQP loop;
expect ~10-50 ms / solve.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

import project.lowlevel.mpc as mpc_mod
from factories import RecordingLogger, empty_world
from project.config import AUTODRIVE_CONFIG, TRAJOPT_CONFIG
from project.lowlevel.mpc import MpcController, MpcSolution


# ---- helpers -----------------------------------------------------------
def make_mpc(log: RecordingLogger) -> MpcController:
    """Build an MpcController w/ project defaults (mirrors plan.py)."""
    return MpcController(
        TRAJOPT_CONFIG.trajopt,
        AUTODRIVE_CONFIG.v_max_auto,
        AUTODRIVE_CONFIG.wz_max_auto,
        AUTODRIVE_CONFIG.t_drive_s,
        log)


def big_world():
    """80x80 cell free world (8m x 8m, res=0.1) -- horizon fits w/o walls."""
    return empty_world(80, 80, res=0.1)


# ========================================================================
# 1-2. Idle returns None
# ========================================================================
def test_idle_no_waypoints_returns_none() -> None:
    """Invariant 1: solve returns None when waypoints deque is empty."""
    m = make_mpc(RecordingLogger())
    out = m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None)
    assert out is None
    assert not isinstance(out, MpcSolution)


def test_set_path_empty_clears() -> None:
    """Invariant 1: set_path([]) is the halt sentinel; next solve None."""
    m = make_mpc(RecordingLogger())
    m.set_path([])
    out = m.solve(1.0, 1.0, 0.0, 0.0, 0.0, big_world())
    assert out is None
    assert len(m.waypoints) == 0


# ========================================================================
# 3. Single reachable waypt returns MpcSolution
# ========================================================================
def test_single_waypoint_feasible_returns_solution() -> None:
    """Invariant: reachable waypt -> MpcSolution(infeasible=False)."""
    m = make_mpc(RecordingLogger())
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None
    assert isinstance(sol, MpcSolution)
    assert sol.infeasible is False


# ========================================================================
# 4. Shapes on success
# ========================================================================
def test_solution_shapes_on_success() -> None:
    """Spec: x_opt (N+1, 3), u_opt (N, 2), x_refs (N+1, 3)."""
    m = make_mpc(RecordingLogger())
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None and not sol.infeasible
    n = TRAJOPT_CONFIG.trajopt.horizon_n
    assert sol.x_opt.shape == (n + 1, 3)
    assert sol.u_opt.shape == (n, 2)
    assert sol.x_refs.shape == (n + 1, 3)


# ========================================================================
# 5. Greedy advance pops waypts at d_accept
# ========================================================================
def test_greedy_advance_pops_one_within_d_accept() -> None:
    """Spec flow step 4: waypt within d_accept_m popped before solve."""
    m = make_mpc(RecordingLogger())
    d = TRAJOPT_CONFIG.trajopt.d_accept_m
    # First wp within d_accept of robot, second farther out.
    m.set_path([(1.0 + d * 0.5, 3.0, 0.0), (3.0, 3.0, 0.0)])
    assert len(m.waypoints) == 2
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None
    assert len(m.waypoints) == 1


# ========================================================================
# 6. Greedy advance cap at 3
# ========================================================================
def test_greedy_advance_capped_at_three() -> None:
    """Invariant 4: at most 3 waypts popped per solve."""
    m = make_mpc(RecordingLogger())
    d = TRAJOPT_CONFIG.trajopt.d_accept_m
    # Five waypts all within d_accept of (1, 3); only 3 should be popped.
    eps = d * 0.3
    m.set_path([
        (1.0 + 0 * eps, 3.0, 0.0),
        (1.0 + 1 * eps, 3.0, 0.0),
        (1.0 - 1 * eps, 3.0, 0.0),
        (1.0, 3.0 + eps, 0.0),
        (1.0, 3.0 - eps, 0.0),
    ])
    assert len(m.waypoints) == 5
    m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert len(m.waypoints) == 2


# ========================================================================
# 7. All reached -> None, sticky idle
# ========================================================================
def test_all_waypoints_reached_returns_none_and_stays_idle() -> None:
    """Invariant 1 + flow 5: empty-after-advance -> None; next solve None too."""
    m = make_mpc(RecordingLogger())
    m.set_path([(1.0, 3.0, 0.0)])
    first = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert first is None
    assert len(m.waypoints) == 0
    second = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert second is None


# ========================================================================
# 8. Warm-start reset on set_path
# ========================================================================
def test_set_path_clears_warm_start() -> None:
    """Invariant 2: set_path nukes x_nom and u_nom."""
    m = make_mpc(RecordingLogger())
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    assert sol is not None and not sol.infeasible
    assert m.x_nom is not None
    assert m.u_nom is not None
    m.set_path([(4.0, 3.0, 0.0)])
    assert m.x_nom is None
    assert m.u_nom is None


# ========================================================================
# 9. _reached_logged edge resets across cycles
# ========================================================================
def test_reached_log_fires_per_cycle() -> None:
    """Invariant 8 + 2: edge-log resets on set_path so 2 cycles -> 2 logs."""
    log = RecordingLogger()
    m = make_mpc(log)

    def count_reached() -> int:
        return sum("All trajopt waypoints reached" in s for s in log.all_msgs)

    m.set_path([(1.0, 3.0, 0.0)])              # within d_accept of (1,3)
    m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert count_reached() == 1
    # Second cycle.
    m.set_path([(2.0, 3.0, 0.0)])
    m.solve(2.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert count_reached() == 2


# ========================================================================
# 11. Pose discontinuity invalidates warm start
# ========================================================================
def test_pose_jump_invalidates_warm_start() -> None:
    """Invariant 3: > 0.10 m jump bumps _warm_invalidations by 1."""
    m = make_mpc(RecordingLogger())
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])
    m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    n0 = m._warm_invalidations
    # Jump well beyond 0.10 m -> invalidate.
    m.solve(1.6, 3.0, 0.0, 0.0, 0.0, w)
    assert m._warm_invalidations == n0 + 1


# ========================================================================
# 12. Small pose delta preserves warm start
# ========================================================================
def test_small_pose_delta_keeps_warm_start() -> None:
    """Invariant 3: deltas under 0.10 m / 0.30 rad do NOT invalidate."""
    m = make_mpc(RecordingLogger())
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])
    m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    n0 = m._warm_invalidations
    m.solve(1.05, 3.0, 0.0, 0.05, 0.0, w)        # 5 cm step << 10 cm
    assert m._warm_invalidations == n0


# ========================================================================
# 13. Lock exists and is an RLock-ish object
# ========================================================================
def test_lock_attribute_exists() -> None:
    """Invariant 7: _lock attribute used to serialize set_path/solve."""
    m = make_mpc(RecordingLogger())
    assert hasattr(m, "_lock")
    # Should at minimum support context-manager use.
    with m._lock:
        pass


def test_lock_serializes_set_path_during_solve() -> None:
    """Invariant 7: while solve holds _lock, set_path waits."""
    log = RecordingLogger()
    m = make_mpc(log)
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])

    events: list[str] = []

    def grab() -> None:
        # Hold the lock to simulate an in-flight solve.
        with m._lock:
            events.append("acquired")
            # Give the other thread time to try set_path.
            import time as _t
            _t.sleep(0.05)
            events.append("releasing")

    t = threading.Thread(target=grab)
    t.start()
    # Wait until the worker has the lock.
    import time as _t
    while "acquired" not in events:
        _t.sleep(0.001)
    # This must block until the worker releases.
    m.set_path([(4.0, 3.0, 0.0)])
    events.append("set_path_done")
    t.join()
    # set_path must observe "releasing" before completing.
    assert events.index("releasing") < events.index("set_path_done")


# ========================================================================
# 14. Warm start carries across consecutive feasible solves
# ========================================================================
def test_warm_start_persists_between_solves() -> None:
    """Spec flow 7: feasible solve writes x_nom; next solve shifts it."""
    m = make_mpc(RecordingLogger())
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])
    s1 = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    assert s1 is not None and not s1.infeasible
    x_nom_1 = m.x_nom.copy()
    # Tiny pose step preserves warm start.
    s2 = m.solve(1.02, 3.0, 0.0, 0.05, 0.0, w)
    assert s2 is not None and not s2.infeasible
    assert m.x_nom is not None
    # x_nom shifted forward; must differ from prior nominal.
    assert not np.allclose(m.x_nom, x_nom_1)


# ========================================================================
# 15. After idle, set_path resumes driving
# ========================================================================
def test_idle_then_set_path_initializes_warm_start() -> None:
    """Idle -> set_path -> feasible solve seeds warm start."""
    m = make_mpc(RecordingLogger())
    assert m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None) is None
    assert m.x_nom is None
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None and not sol.infeasible
    assert m.x_nom is not None


# ========================================================================
# 16. set_path mid-driving switches to new path
# ========================================================================
def test_set_path_swaps_active_path() -> None:
    """Spec invariant 2: set_path replaces the deque entirely."""
    m = make_mpc(RecordingLogger())
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])
    s1 = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    assert s1 is not None
    # Swap in a totally different target.
    new_wp = (1.0, 5.0, 0.0)
    m.set_path([new_wp])
    assert len(m.waypoints) == 1
    assert m.waypoints[0] == new_wp
    # Warm start was cleared by set_path.
    assert m.x_nom is None
    s2 = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    assert s2 is not None and not s2.infeasible


# ========================================================================
# 17. world=None: solve proceeds, warn fires once
# ========================================================================
def test_world_none_warn_once() -> None:
    """Spec: world=None -> one-shot 'Obstacle constraints DISABLED' warn."""
    log = RecordingLogger()
    m = make_mpc(log)
    m.set_path([(3.0, 3.0, 0.0)])

    def n_warns() -> int:
        return sum("Obstacle constraints DISABLED" in s for s in log.warn_msgs)

    sol1 = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, None)
    assert sol1 is not None
    assert n_warns() == 1
    # Second solve, still world=None -> warn must NOT re-fire.
    m.solve(1.02, 3.0, 0.0, 0.05, 0.0, None)
    assert n_warns() == 1


# ========================================================================
# 18. x_refs populated when MpcSolution returned (feasible + infeasible)
# ========================================================================
def test_x_refs_populated_on_feasible() -> None:
    """Spec: x_refs always present on any returned MpcSolution."""
    m = make_mpc(RecordingLogger())
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None
    assert sol.x_refs is not None
    n = TRAJOPT_CONFIG.trajopt.horizon_n
    assert sol.x_refs.shape == (n + 1, 3)
    assert np.all(np.isfinite(sol.x_refs))


def test_x_refs_populated_on_infeasible(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec contract: infeasible MpcSolution still carries x_refs."""
    monkeypatch.setattr(mpc_mod, "solve_sqp", lambda *a, **k: (None, None))
    m = make_mpc(RecordingLogger())
    m.set_path([(3.0, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None
    assert sol.infeasible is True
    assert sol.x_opt is None and sol.u_opt is None
    n = TRAJOPT_CONFIG.trajopt.horizon_n
    assert sol.x_refs is not None
    assert sol.x_refs.shape == (n + 1, 3)


# ========================================================================
# 19. Long-range coverage: end of polyline farther than horizon reach
# ========================================================================
def test_waypoints_beyond_horizon_still_feasible() -> None:
    """Spec flow 6: _path_arc_states extrapolates + holds; QP feasible."""
    cfg = TRAJOPT_CONFIG.trajopt
    horizon_reach = cfg.horizon_n * AUTODRIVE_CONFIG.v_max_auto * cfg.dt_s
    m = make_mpc(RecordingLogger())
    # Target much farther than horizon_reach.
    dx = horizon_reach * 3.0
    m.set_path([(1.0 + dx, 3.0, 0.0)])
    sol = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert sol is not None
    assert not sol.infeasible
    n = cfg.horizon_n
    assert sol.x_opt.shape == (n + 1, 3)


# ========================================================================
# 6b. _was_infeasible edge log on transition (best-effort)
# ========================================================================
def test_infeasible_then_feasible_logs_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant 8: 'QP feasible again' fires on infeasible->feasible edge."""
    log = RecordingLogger()
    m = make_mpc(log)
    w = big_world()
    m.set_path([(3.0, 3.0, 0.0)])

    # First solve: force infeasible.
    monkeypatch.setattr(mpc_mod, "solve_sqp", lambda *a, **k: (None, None))
    s1 = m.solve(1.0, 3.0, 0.0, 0.0, 0.0, w)
    assert s1 is not None and s1.infeasible

    # Second solve: restore real solver. (Use the original via importlib.)
    monkeypatch.undo()
    s2 = m.solve(1.02, 3.0, 0.0, 0.05, 0.0, w)
    assert s2 is not None and not s2.infeasible
    assert any("QP feasible again" in s for s in log.info_msgs + log.warn_msgs)


# ========================================================================
# Extra: set_path resets _was_infeasible too
# ========================================================================
def test_set_path_resets_infeasible_edge_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant 2: set_path clears _was_infeasible."""
    log = RecordingLogger()
    m = make_mpc(log)
    monkeypatch.setattr(mpc_mod, "solve_sqp", lambda *a, **k: (None, None))
    m.set_path([(3.0, 3.0, 0.0)])
    m.solve(1.0, 3.0, 0.0, 0.0, 0.0, big_world())
    assert m._was_infeasible is True
    m.set_path([(2.0, 3.0, 0.0)])
    assert m._was_infeasible is False


# ========================================================================
# Extra: waypoints deque shape after set_path (preserves order)
# ========================================================================
def test_set_path_preserves_waypoint_order() -> None:
    """Spec: set_path replaces deque with provided order."""
    m = make_mpc(RecordingLogger())
    wps = [(2.0, 3.0, 0.0), (3.0, 3.0, 0.1), (4.0, 3.0, 0.2)]
    m.set_path(wps)
    assert len(m.waypoints) == 3
    for got, want in zip(list(m.waypoints), wps):
        assert tuple(got) == want
