"""Tests for project/lowlevel/mpc.py (MpcController orchestration)."""
from math import pi

import numpy as np
import pytest

import project.lowlevel.mpc as mpc_mod
from factories import RecordingLogger, empty_world
from project.config import AUTODRIVE_CONFIG, TRAJOPT_CONFIG
from project.lowlevel.mpc import (
    MpcController, MpcSolution, _dummy_rollout, _path_arc_states, _sat, _wrap,
)


def make_mpc(logger: RecordingLogger) -> MpcController:
    """Mirror plan.py's construction with the real config."""
    return MpcController(
        TRAJOPT_CONFIG.trajopt, AUTODRIVE_CONFIG.v_max_auto,
        AUTODRIVE_CONFIG.wz_max_auto, AUTODRIVE_CONFIG.t_drive_s, logger)


# ---- module helpers -----------------------------------------------------
def test_wrap_and_sat() -> None:
    assert _wrap(2 * pi) == pytest.approx(0.0)
    assert _wrap(3 * pi / 2) == pytest.approx(-pi / 2)
    assert _sat(5.0, 2.0) == 2.0
    assert _sat(-5.0, 2.0) == -2.0
    assert _sat(1.0, 2.0) == 1.0


def test_path_arc_states_straight() -> None:
    x_init = np.array([0.0, 0.0, 0.0])
    wps = [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    N, dt, v_max = 8, 0.25, 0.3
    x_nom = _path_arc_states(x_init, wps, N, dt, v_max)
    assert x_nom.shape == (N + 1, 3)
    assert x_nom[0] == pytest.approx(x_init)
    assert np.all(np.diff(x_nom[:, 0]) >= -1e-9)        # monotone forward
    assert x_nom[:, 2] == pytest.approx(np.zeros(N + 1), abs=1e-9)
    assert x_nom[-1, 0] == pytest.approx(min(N * v_max * dt, 2.0))


def test_dummy_rollout_drives_toward_waypoint() -> None:
    x_init = np.array([0.0, 0.0, 0.0])
    wps = [(1.0, 0.0, 0.0)]
    x_refs, u_refs = _dummy_rollout(x_init, wps, 8, 0.25,
                                    v_max=0.3, wz_max=2.5,
                                    d_accept=0.1, t_drive=1.0)
    assert x_refs.shape == (9, 3)
    assert u_refs.shape == (8, 2)
    assert x_refs[0] == pytest.approx(x_init)
    assert u_refs[0, 0] > 0.0                            # drives forward
    assert x_refs[-1, 0] > 0.0


def test_dummy_rollout_waypoint_behind_rotates_in_place() -> None:
    # Arc-length rollout rotates 180 in place vs old back-up shortcut.
    x_refs, u_refs = _dummy_rollout(np.array([0.0, 0.0, 0.0]),
                                    [(-1.0, 0.0, 0.0)], 5, 0.25,
                                    v_max=0.3, wz_max=2.5,
                                    d_accept=0.1, t_drive=1.0)
    assert u_refs[0, 0] == 0.0       # no fwd motion while rotating
    assert abs(u_refs[0, 1]) > 0.0   # wz active


def test_dummy_rollout_no_waypoints_holds_still() -> None:
    x_init = np.array([0.5, 0.5, 0.3])
    x_refs, u_refs = _dummy_rollout(x_init, [], 5, 0.25,
                                    v_max=0.3, wz_max=2.5,
                                    d_accept=0.1, t_drive=1.0)
    assert np.all(u_refs == 0.0)
    for k in range(x_refs.shape[0]):
        assert x_refs[k] == pytest.approx(x_init)


# ---- MpcController.solve -------------------------------------------------
def test_solve_no_path_returns_none(logger: RecordingLogger) -> None:
    m = make_mpc(logger)
    m.set_path([])
    assert m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None) is None


def test_solve_feasible_straight_path(logger: RecordingLogger) -> None:
    # Open center of an 8x8 m world so the horizon stays clear of walls.
    w = empty_world(80, 80, res=0.1)
    m = make_mpc(logger)
    m.set_path([(2.0, 4.0, 0.0), (3.0, 4.0, 0.0)])
    sol = m.solve(1.0, 4.0, 0.0, 0.0, 0.0, w)
    assert isinstance(sol, MpcSolution)
    assert not sol.infeasible
    n = TRAJOPT_CONFIG.trajopt.horizon_n
    assert sol.x_opt.shape == (n + 1, 3)
    assert sol.u_opt.shape == (n, 2)
    assert sol.x_refs.shape == (n + 1, 3)
    # warm start cached for next solve.
    assert m.x_nom is not None and m.u_nom is not None


def test_solve_no_world_is_feasible(logger: RecordingLogger) -> None:
    # world=None (map not yet arrived) must produce a solution, not raise.
    m = make_mpc(logger)
    m.set_path([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    sol = m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None)
    assert isinstance(sol, MpcSolution)
    assert not sol.infeasible
    assert sol.x_opt is not None


def test_solve_waypoint_already_reached_returns_none(logger: RecordingLogger) -> None:
    m = make_mpc(logger)
    # waypoint sits within d_accept_m of the pose -> popped, nothing left.
    m.set_path([(0.0, 0.0, 0.0)])
    assert m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None) is None


def test_solve_infeasible_flags(monkeypatch: pytest.MonkeyPatch,
                                logger: RecordingLogger) -> None:
    monkeypatch.setattr(mpc_mod, "solve_sqp", lambda *a, **k: (None, None))
    m = make_mpc(logger)
    m.set_path([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    sol = m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None)
    assert isinstance(sol, MpcSolution)
    assert sol.infeasible
    assert sol.x_opt is None and sol.u_opt is None


def test_solve_warm_start_reused(logger: RecordingLogger) -> None:
    w = empty_world(80, 80, res=0.1)
    m = make_mpc(logger)
    m.set_path([(2.0, 4.0, 0.0), (3.0, 4.0, 0.0)])
    s1 = m.solve(1.0, 4.0, 0.0, 0.0, 0.0, w)
    assert s1 is not None and not s1.infeasible
    # tiny step: no pose discontinuity -> warm-start shift path taken.
    s2 = m.solve(1.05, 4.0, 0.0, 0.05, 0.0, w)
    assert s2 is not None and not s2.infeasible


def test_solve_warm_start_invalidated_on_jump(logger: RecordingLogger) -> None:
    w = empty_world(80, 80, res=0.1)
    m = make_mpc(logger)
    m.set_path([(2.0, 4.0, 0.0), (3.0, 4.0, 0.0)])
    m.solve(1.0, 4.0, 0.0, 0.0, 0.0, w)
    m.solve(1.6, 4.0, 0.0, 0.0, 0.0, w)        # > 0.10 m jump
    assert any("discontinuity" in msg for msg in logger.warn_msgs)


def test_solve_exception_returns_none(monkeypatch: pytest.MonkeyPatch,
                                      logger: RecordingLogger) -> None:
    def boom(*a: object, **k: object) -> tuple:
        raise RuntimeError("boom")

    monkeypatch.setattr(mpc_mod, "solve_sqp", boom)
    m = make_mpc(logger)
    m.set_path([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    assert m.solve(0.0, 0.0, 0.0, 0.0, 0.0, None) is None
    assert any("SQP solve error" in msg for msg in logger.error_msgs)
