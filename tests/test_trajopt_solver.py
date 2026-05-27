"""Tests for project/lowlevel/trajopt_solver.py (MPC QP math)."""
from math import pi

import numpy as np
import pytest

import project.lowlevel.trajopt_solver as ts
from factories import RecordingLogger, empty_world
from project.lowlevel.trajopt_solver import (
    _dsinc_unnorm, _sinc_unnorm, kinematics_jacobians, obstacle_constraint,
    robot_kinematics, solve_sqp,
)
from project.lowlevel.world import OccupancyGridWorld


# ---- sinc helpers -------------------------------------------------------
def test_sinc_unnorm() -> None:
    assert _sinc_unnorm(0.0) == pytest.approx(1.0)
    assert _sinc_unnorm(pi) == pytest.approx(0.0, abs=1e-12)
    assert _sinc_unnorm(pi / 2) == pytest.approx(2.0 / pi)


def test_dsinc_unnorm() -> None:
    assert _dsinc_unnorm(0.0) == pytest.approx(0.0)
    assert _dsinc_unnorm(1e-4) == pytest.approx(-1e-4 / 3.0, rel=1e-3)
    assert _dsinc_unnorm(pi) == pytest.approx(-1.0 / pi, rel=1e-9)


# ---- kinematics ---------------------------------------------------------
def test_kinematics_zero_control_is_identity() -> None:
    x = np.array([1.0, 2.0, 0.5])
    out = robot_kinematics(x, np.array([0.0, 0.0]), 0.25)
    assert out == pytest.approx(x)


def test_kinematics_straight() -> None:
    out = robot_kinematics(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0]), 1.0)
    assert out == pytest.approx([1.0, 0.0, 0.0])


def test_kinematics_pure_spin() -> None:
    out = robot_kinematics(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0]), 1.0)
    assert out == pytest.approx([0.0, 0.0, 1.0])


def test_kinematics_arc_updates_theta() -> None:
    out = robot_kinematics(np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.8]), 0.5)
    assert out[2] == pytest.approx(0.8 * 0.5)
    assert out[0] > 0.0 and out[1] > 0.0   # curves up-left


# ---- jacobians ----------------------------------------------------------
def _fd_jac(f, p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    m = len(f(p))
    J = np.zeros((m, len(p)))
    for i in range(len(p)):
        pp, pm = p.copy(), p.copy()
        pp[i] += eps
        pm[i] -= eps
        J[:, i] = (f(pp) - f(pm)) / (2 * eps)
    return J


def test_jacobians_affine_identity() -> None:
    x = np.array([0.3, -0.2, 0.4])
    u = np.array([0.25, 0.6])
    dt = 0.25
    Ak, Bk, Fk = kinematics_jacobians(x, u, dt)
    recon = Ak @ x + Bk @ u + Fk
    assert recon == pytest.approx(robot_kinematics(x, u, dt))


def test_jacobians_match_finite_diff() -> None:
    x = np.array([0.3, -0.2, 0.4])
    u = np.array([0.25, 0.6])
    dt = 0.25
    Ak, Bk, _ = kinematics_jacobians(x, u, dt)
    fd_A = _fd_jac(lambda xx: robot_kinematics(xx, u, dt), x)
    fd_B = _fd_jac(lambda uu: robot_kinematics(x, uu, dt), u)
    assert Ak == pytest.approx(fd_A, abs=1e-5)
    assert Bk == pytest.approx(fd_B, abs=1e-5)


# ---- obstacle constraint ------------------------------------------------
def test_obstacle_constraint_grad_points_away_from_wall() -> None:
    occ = np.zeros((20, 40), dtype=bool)
    occ[:, :5] = True                       # wall on the left (x < 0.5)
    w = OccupancyGridWorld.build(occ, 0.10, (0.0, 0.0), 0.04)
    x_bar = np.array([1.5, 1.0, 0.0])       # well to the right of the wall
    Ck, Dk = obstacle_constraint(w, x_bar)
    assert Ck[0] > 0.0                      # distance grows moving +x (away)
    assert Ck[2] == 0.0                     # no theta dependence
    # linearization passes through the measured distance at x_bar.
    d_c = float(w.dist_at_batch(np.array([x_bar[0]]), np.array([x_bar[1]]))[0])
    assert Ck @ x_bar + Dk == pytest.approx(d_c)


def test_obstacle_constraint_center_oob_disables() -> None:
    """Center OOB -> (zeros, 1e9) sentinel (bot literally off the map)."""
    w = empty_world(20, 20, res=0.1)        # bounds (0, 2, 0, 2)
    C, D = obstacle_constraint(w, np.array([-0.05, 1.0, 0.0]))     # px<xmin
    assert np.allclose(C, 0.0)
    assert D == 1e9


def test_obstacle_constraint_cardinal_neighbor_oob_one_sided_diff(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Cardinal path: neighbor OOB -> one-sided diff."""
    from project.config import TRAJOPT_CONFIG
    monkeypatch.setattr(TRAJOPT_CONFIG.trajopt, 'use_sobel_stencil', False)
    w = empty_world(20, 20, res=0.1)        # bounds (0, 2, 0, 2)
    # px=0.05, R=0.1 -> px-R=-0.05 OOB; px+R=0.15 in bounds. xm_ok=False.
    C, D = obstacle_constraint(w, np.array([0.05, 1.0, 0.0]))
    assert D != 1e9                             # constraint NOT disabled
    assert C[0] > 0.0                           # forward diff points +x (away from x=0 wall)
    assert C[2] == 0.0


def test_obstacle_constraint_sobel_at_convex_corner() -> None:
    """Sobel stencil produces diagonal gradient at a convex corner; cardinal
    misses it. Bot diagonal from a corner should see grad pointing away."""
    from factories import world_from_ascii
    # rows[0] = y=0 (south). Obstacle block in the SE quadrant (low y, high x);
    # its NW vertex (cell-corner) at world (0.2, 0.2) is the convex corner the
    # bot sees from NW. Free space wraps around the corner to the NW.
    rows = [
        "..###",
        "..###",
        ".....",
        ".....",
        ".....",
    ]
    w = world_from_ascii(rows, res=0.10, origin=(0.0, 0.0), clearance_m=0.0)
    # Geometry: corner at world (0.2, 0.2); bot at (0.15, 0.25).
    #   Δx = corner.x - bot.x = +0.05  -> corner is EAST of bot
    #   Δy = corner.y - bot.y = -0.05  -> corner is SOUTH of bot
    # => corner is SE of bot, equivalently bot is NW of corner.
    Ck, Dk = obstacle_constraint(w, np.array([0.15, 0.25, 0.0]))
    assert Dk != 1e9                           # constraint active
    # Gradient should push NW (away from SE corner): gx<0 AND gy>0 both fire.
    assert Ck[0] < 0.0                         # push -x (away from corner +x)
    assert Ck[1] > 0.0                         # push +y (away from corner -y)


def test_obstacle_constraint_sobel_matches_cardinal_in_open_space(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """In a linear-EDT region (far from walls), Sobel and cardinal agree."""
    from project.config import TRAJOPT_CONFIG
    w = empty_world(40, 40, res=0.1)
    x_bar = np.array([2.0, 2.0, 0.0])
    Ck_s, Dk_s = obstacle_constraint(w, x_bar)       # Sobel (default)
    monkeypatch.setattr(TRAJOPT_CONFIG.trajopt, 'use_sobel_stencil', False)
    Ck_c, Dk_c = obstacle_constraint(w, x_bar)       # cardinal
    assert np.allclose(Ck_s, Ck_c, atol=1e-3)
    assert Dk_s == pytest.approx(Dk_c, abs=1e-3)


# ---- solve_sqp ----------------------------------------------------------
def test_solve_sqp_straight_open_world() -> None:
    # Straight ref along the open center of an 8x8 m world (EDT >> dsafe), so
    # the obstacle constraint is well-formed and inactive.
    w = empty_world(80, 80, res=0.1)
    N, dt, v = 8, 0.25, 0.2
    x0 = np.array([2.0, 4.0, 0.0])
    x_ref = np.array([[2.0 + k * v * dt, 4.0, 0.0] for k in range(N + 1)])
    x_nom = x_ref.copy()
    u_nom = np.tile([v, 0.0], (N, 1))
    Q = np.diag([10.0, 10.0, 2.0])
    R = np.diag([0.05, 0.07])
    x_opt, u_opt = solve_sqp(
        x0, x_ref, x_nom, u_nom, w,
        N, dt, Q, R, dsafe=0.2, v_max=0.3, wz_max=2.5,
        n_iters=4, logger=RecordingLogger())
    assert x_opt is not None and u_opt is not None
    assert x_opt.shape == (N + 1, 3)
    assert u_opt.shape == (N, 2)
    assert np.all(np.abs(u_opt[:, 0]) <= 0.3 + 1e-6)
    assert np.all(np.abs(u_opt[:, 1]) <= 2.5 + 1e-6)
    # tracks the straight reference to its end.
    assert x_opt[-1, 0] == pytest.approx(x_ref[-1, 0], abs=0.1)
    assert x_opt[-1, 1] == pytest.approx(4.0, abs=0.05)


def test_solve_sqp_no_world_unconstrained() -> None:
    # world=None disables the obstacle constraint; must solve (not raise).
    # Regression: D was -1e9, pushing the obstacle row's lower bound above
    # +INF so OSQP rejected the problem.
    N, dt, v = 6, 0.25, 0.2
    x_ref = np.array([[k * v * dt, 0.0, 0.0] for k in range(N + 1)])
    x_opt, u_opt = solve_sqp(
        np.array([0.0, 0.0, 0.0]), x_ref, x_ref.copy(),
        np.tile([v, 0.0], (N, 1)), None,
        N, dt, np.diag([10.0, 10.0, 2.0]), np.diag([0.05, 0.07]),
        dsafe=0.2, v_max=0.3, wz_max=2.5, n_iters=3, logger=RecordingLogger())
    assert x_opt is not None and u_opt is not None
    assert x_opt[-1, 0] == pytest.approx(x_ref[-1, 0], abs=0.1)


def test_solve_sqp_uses_slack_near_wall() -> None:
    # Ref hugs the bottom wall (EDT < dsafe) -> obstacle constraint relaxed
    # onto slack -> the slack diagnostic warns.
    w = empty_world(40, 40, res=0.1)
    N, dt, v = 6, 0.25, 0.2
    x0 = np.array([0.5, 0.15, 0.0])
    x_ref = np.array([[0.5 + k * v * dt, 0.15, 0.0] for k in range(N + 1)])
    log = RecordingLogger()
    x_opt, _ = solve_sqp(
        x0, x_ref, x_ref.copy(), np.tile([v, 0.0], (N, 1)), w,
        N, dt, np.diag([10.0, 10.0, 2.0]), np.diag([0.05, 0.07]),
        dsafe=0.4, v_max=0.3, wz_max=2.5, n_iters=4, logger=log)
    assert x_opt is not None
    assert any("slack" in m for m in log.warn_msgs)


def test_solve_sqp_inner_fail_no_last_good(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ts, "_build_and_solve_qp", lambda *a, **k: (None, None))
    N = 4
    x_ref = np.zeros((N + 1, 3))
    out = solve_sqp(np.zeros(3), x_ref, x_ref.copy(), np.zeros((N, 2)), None,
                    N, 0.25, np.eye(3), np.eye(2), 0.2, 0.3, 2.5, 3,
                    RecordingLogger())
    assert out == (None, None)


def test_solve_sqp_inner_fail_returns_last_good(monkeypatch: pytest.MonkeyPatch) -> None:
    N = 4
    good = (np.ones((N + 1, 3)) * 5.0, np.ones((N, 2)) * 0.1)
    calls = {"n": 0}

    def fake(*a: object, **k: object) -> tuple:
        calls["n"] += 1
        return good if calls["n"] == 1 else (None, None)

    monkeypatch.setattr(ts, "_build_and_solve_qp", fake)
    x_ref = np.zeros((N + 1, 3))
    x_opt, u_opt = solve_sqp(np.zeros(3), x_ref, x_ref.copy(),
                             np.zeros((N, 2)), None, N, 0.25,
                             np.eye(3), np.eye(2), 0.2, 0.3, 2.5, 3,
                             RecordingLogger())
    assert calls["n"] >= 2
    assert x_opt is good[0] and u_opt is good[1]
