"""Tests for project/lowlevel/controls.py (DriveController state machine)."""
from dataclasses import replace
from math import pi

import numpy as np
import pytest

from factories import RecordingLogger
from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG, CorridorShape
from project.lowlevel.controls import (
    ALIGN, DONE, DRIVE, GAVE_UP, IDLE, ROTATE,
    S_BLOCKED, S_DONE, S_DRIVING, S_GAVE_UP, S_IDLE,
    DriveController, sat, wrap,
)
from shared169.planartransform import PlanarTransform

I = PlanarTransform.identity


def make_ctrl(*, corridor: dict | None = None, **over: object) -> DriveController:
    """DriveController with AUTODRIVE_CONFIG + optional corridor sub-overrides."""
    cfg = replace(AUTODRIVE_CONFIG, **over) if over else AUTODRIVE_CONFIG
    if corridor:
        cfg = replace(cfg, corridor=replace(cfg.corridor, **corridor))
    return DriveController(cfg, DETECTOR_CONFIG, RecordingLogger())


def wp(x: float, y: float, th: float = 0.0) -> PlanarTransform:
    return PlanarTransform.basic(x, y, th)


def _enable_rep(c, **over):
    """Helper: enable repulsion and apply sub-config overrides."""
    from dataclasses import replace
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion,
                                              enabled=True, **over))


def _disable_rep(c):
    """Helper: force repulsion off (decouples test from config default)."""
    from dataclasses import replace
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion, enabled=False))


# ---- module helpers -----------------------------------------------------
def test_wrap_and_sat() -> None:
    assert wrap(2 * pi) == pytest.approx(0.0)
    assert wrap(3 * pi / 2) == pytest.approx(-pi / 2)
    assert sat(5.0, 0.3) == 0.3
    assert sat(-5.0, 0.3) == -0.3
    assert sat(0.1, 0.3) == 0.1


# ---- lifecycle ----------------------------------------------------------
def test_full_lifecycle_rotate_drive_align_done() -> None:
    c = make_ctrl(driving_strategy="rotate_then_drive")
    c.set_path([wp(1.0, 0.0, 0.0)], I())
    assert c.phase == IDLE and c.goal is not None

    # ROTATE: facing +y, goal at +x -> rotate in place.
    vx, wz = c.step(0.0, 0.0, 0.0, pi / 2, I())
    assert c.phase == ROTATE and vx == 0.0 and wz != 0.0

    # DRIVE: aligned, far from goal.
    vx, _ = c.step(0.1, 0.0, 0.0, 0.0, I())
    assert c.phase == DRIVE and vx > 0.0

    # ALIGN: at goal xy but heading off.
    vx, _ = c.step(0.2, 0.97, 0.0, 0.5, I())
    assert c.phase == ALIGN and vx == 0.0

    # DONE: at goal xy + heading.
    vx, wz = c.step(0.3, 0.99, 0.0, 0.0, I())
    assert c.phase == DONE and (vx, wz) == (0.0, 0.0)
    assert c.status_code() == S_DONE

    # terminal hold: even with drifted pose, stays DONE at zero.
    assert c.step(0.4, 5.0, 5.0, 3.0, I()) == (0.0, 0.0)
    assert c.phase == DONE


# ---- giveup / set_goal / status ----------------------------------------
def test_giveup_is_terminal() -> None:
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0)], I())
    c.giveup()
    assert c.phase == GAVE_UP and c.goal is None
    assert c.status_code() == S_GAVE_UP
    assert c.step(1.0, 0.0, 0.0, 0.0, I()) == (0.0, 0.0)


def test_status_code_states() -> None:
    c = make_ctrl()
    assert c.status_code() == S_IDLE              # fresh: no goal
    c.set_goal(wp(1.0, 0.0))
    assert c.status_code() == S_DRIVING
    c.path_blocked = True
    assert c.status_code() == S_BLOCKED           # blocked overrides driving
    c.path_blocked = False
    c.giveup()
    assert c.status_code() == S_GAVE_UP


def test_set_goal_clears_path() -> None:
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0)], I())
    c.set_goal(wp(5.0, 5.0))
    assert len(c.path) == 0
    assert c.goal.x() == pytest.approx(5.0)


# ---- driving strategies -------------------------------------------------
def test_rotate_first_rotates_then_drives() -> None:
    c = make_ctrl(driving_strategy="rotate_then_drive")
    vx, _ = c._compute_cmd_rotate_first(1.0, pi / 2)       # big heading err
    assert vx == 0.0 and c.phase == ROTATE
    vx, _ = c._compute_cmd_rotate_first(1.0, 0.0)          # aligned
    assert vx > 0.0 and c.phase == DRIVE


def test_always_drive_cos_scale() -> None:
    c = make_ctrl()
    vx0, _ = c._compute_cmd_always_drive(1.0, 0.0, c.cfg.t_drive_s)
    assert vx0 == pytest.approx(min(1.0 / c.cfg.t_drive_s, c.cfg.v_max_auto))
    vx90, _ = c._compute_cmd_always_drive(1.0, pi / 2, c.cfg.t_drive_s)  # cos(90)=0
    assert vx90 == pytest.approx(0.0, abs=1e-9)
    assert c.phase == DRIVE


# ---- corridor: stop / clear --------------------------------------------
def test_corridor_hard_stop_gates_vx() -> None:
    c = make_ctrl(driving_strategy="always_drive_cos_scale")
    c.set_goal(wp(1.0, 0.0))
    # clear scan -> drives forward.
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.0, I())
    vx, _ = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert vx > 0.0
    # hit inside the stop zone (0.15 m < slow_start 0.2 m) -> gated to zero.
    c.update_corridor(np.array([0.15]), np.array([0.0]), np.array([True]),
                      0.1, I())
    assert not c.fwd_clear
    vx, _ = c.step(0.2, 0.0, 0.0, 0.0, I())
    assert vx == 0.0


def test_corridor_proximity_scales_not_binary() -> None:
    """Regression guard: a slow-zone hit ramps vx, not a hard 0/1 stop."""
    c = make_ctrl(driving_strategy="always_drive_cos_scale")
    # hit at 0.30 m: inside corridor, in the slow zone [0.20, 0.40].
    c.update_corridor(np.array([0.30]), np.array([0.0]), np.array([True]),
                      0.0, I())
    assert c.fwd_clear                                    # not a hard stop
    span = c.cfg.corridor.stop_dist_m - c.cfg.corridor.slow_start_m
    expect = (0.30 - c.cfg.corridor.slow_start_m) / span  # = 0.5
    assert c._fwd_scale == pytest.approx(expect)
    assert 0.0 < c._fwd_scale < 1.0
    # the scale actually multiplies the forward command.
    c.set_goal(wp(1.0, 0.0))
    vx, _ = c.step(0.0, 0.0, 0.0, 0.0, I())
    full = min(1.0 / c.cfg.t_drive_s, c.cfg.v_max_auto)
    assert vx == pytest.approx(full * expect)


# ---- robot-detection corridor ------------------------------------------
def test_robot_corridor_blocks_then_clears_on_ttl() -> None:
    c = make_ctrl()
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.3, 0.0)], now_s=0.0)       # robot 0.3 m ahead
    fwd, rev = c._check_robot_corridor(0.1)
    assert not fwd and rev                                # blocks forward only
    # TTL expiry (> robot_detection_ttl_s) -> ignored.
    fwd, rev = c._check_robot_corridor(10.0)
    assert fwd and rev


def test_robot_corridor_ignores_far_detection() -> None:
    c = make_ctrl()
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(1.5, 0.0)], now_s=0.0)
    assert c._check_robot_corridor(0.1) == (True, True)


# ---- trajopt tracking + fallback ---------------------------------------
def test_traj_controls_length_skew_rejected() -> None:
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)], 0.0)
    c.set_traj_controls([(0.2, 0.0)] * 5)                 # wrong length (!= 2)
    assert c.traj_controls is None
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])         # correct length
    assert c.traj_controls is not None


def test_trajopt_tracks_controls() -> None:
    c = make_ctrl(driving_strategy="trajopt")
    states = [(10.0, 0, 0, 0), (10.5, 0.1, 0, 0), (11.0, 0.2, 0, 0)]
    c.set_traj_states(states, now_s=10.25)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    vx, wz = c.step(10.25, 0.0, 0.0, 0.0, I())
    assert vx == pytest.approx(0.2)
    assert c.phase == DRIVE


def test_qp_infeasible_runs_fallback_then_recovers() -> None:
    c = make_ctrl(driving_strategy="trajopt",
                  fallback_strategy="always_drive_cos_scale")
    c.set_goal(wp(1.0, 0.0))
    c.set_qp_infeasible(True, 0.0)
    assert c.qp_infeasible
    vx, _ = c.step(0.0, 0.0, 0.0, 0.0, I())               # fallback drives
    assert vx > 0.0
    # min-dwell (1.5 s) holds the exit; only clears once past it.
    c.set_qp_infeasible(False, 0.5)
    assert c.qp_infeasible                                # still in dwell
    c.set_qp_infeasible(False, 2.0)
    assert not c.qp_infeasible


# ---- set_path / no-goal / pop ------------------------------------------
def test_set_path_releases_terminal_latch() -> None:
    c = make_ctrl()
    c.giveup()
    assert c.phase == GAVE_UP
    c.set_path([wp(1.0, 0.0)], I())          # releases the GAVE_UP latch
    assert c.phase != GAVE_UP


def test_no_goal_holds_zero_idle() -> None:
    c = make_ctrl()
    assert c.step(0.0, 0.0, 0.0, 0.0, I()) == (0.0, 0.0)
    assert c.phase == IDLE


def test_pop_path_empty_completes() -> None:
    c = make_ctrl()
    c.path.clear()
    c._pop_path()
    assert c.goal is None and c.phase == DONE


def test_snap_no_goal_noop() -> None:
    c = make_ctrl()
    c._snap_to_closest_waypoint()            # goal None -> early return
    assert c.goal is None


def test_snap_advances_to_closest_waypoint() -> None:
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0), wp(3.0, 0.0)], I())
    assert c.goal.x() == pytest.approx(1.0)  # goal=wp1, path=[wp2,wp3]
    c.x, c.y = 2.0, 0.0                       # bot sits at wp2
    c._snap_to_closest_waypoint()
    assert c.goal.x() == pytest.approx(2.0)
    assert len(c.path) == 1                   # wp1+wp2 consumed


def test_enter_fallback_idempotent() -> None:
    c = make_ctrl(driving_strategy="trajopt")
    c.set_goal(wp(1.0, 0.0))
    c.set_qp_infeasible(True, 0.0)
    c._enter_fallback("again", 0.0)          # idempotent -> early return
    assert c.qp_infeasible


# ---- intermediate-waypoint advance -------------------------------------
def test_cos_scale_advances_intermediate_waypoint() -> None:
    c = make_ctrl(driving_strategy="always_drive_cos_scale")
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0)], I())
    c.step(0.0, 0.97, 0.0, 0.0, I())         # within d_close_waypoint of wp1
    assert c.goal.x() == pytest.approx(2.0)  # advanced to wp2


def test_rotate_then_drive_advances_intermediate_waypoint() -> None:
    c = make_ctrl(driving_strategy="rotate_then_drive")
    c.set_path([wp(1.0, 0.0, 0.0), wp(2.0, 0.0, 0.0)], I())
    c.step(0.0, 0.97, 0.0, 0.0, I())         # at wp1, aligned -> pop
    assert c.goal.x() == pytest.approx(2.0)


# ---- reverse-direction scaling + gate ----------------------------------
def test_reverse_proximity_scale() -> None:
    c = make_ctrl(driving_strategy="always_drive_cos_scale")  # proximity on
    c.set_goal(wp(-1.0, 0.0))                # behind -> vx < 0
    c.update_corridor(np.array([-0.3]), np.array([0.0]), np.array([True]),
                      0.0, I())              # rev hit in slow zone
    vx, _ = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert vx < 0.0                          # scaled, not gated
    assert 0.0 < c._rev_scale < 1.0


def test_reverse_hard_gate_and_corridor_log() -> None:
    c = make_ctrl(corridor={"proximity_slowdown": False})
    c.set_goal(wp(-1.0, 0.0))
    c.step(0.0, 0.0, 0.0, 0.0, I())          # vx_des < 0
    c.update_corridor(np.array([-0.2]), np.array([0.0]), np.array([True]),
                      0.1, I())              # rev blocked (logs rev transition)
    assert not c.rev_clear
    vx, _ = c.step(0.2, 0.0, 0.0, 0.0, I())
    assert vx == 0.0                         # reverse gate fired


def test_forward_hard_gate_and_block_latch() -> None:
    c = make_ctrl(driving_strategy="always_drive_cos_scale",
                  corridor={"proximity_slowdown": False})
    _disable_rep(c)         # isolate gate behavior from repulsion default
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      0.0, I())              # fwd blocked (hard)
    vx, _ = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert vx == 0.0 and not c.path_blocked  # blocked, debounce not elapsed
    vx, _ = c.step(2.0, 0.0, 0.0, 0.0, I())  # > stuck_debounce_s later
    assert c.path_blocked                    # latched -> S_BLOCKED
    assert c.status_code() == S_BLOCKED


# ---- collision corridor shapes / modes ---------------------------------
def test_collision_corridor_rectangle() -> None:
    c = make_ctrl(corridor={"corridor_shape": CorridorShape.RECTANGLE})
    fwd, rev, fs, rs = c._check_collision_corridor(
        np.array([0.15]), np.array([0.0]), np.array([True]))
    assert not fwd and rev                   # hit in the forward rectangle


def test_collision_corridor_span_zero() -> None:
    c = make_ctrl(corridor={"slow_start_m": 0.4})   # == stop_dist -> span 0
    fwd, rev, fs, rs = c._check_collision_corridor(
        np.array([0.3]), np.array([0.0]), np.array([True]))
    assert not fwd and fs == 0.0             # no ramp; hard 0/1


def test_collision_corridor_proximity_disabled() -> None:
    c = make_ctrl(corridor={"proximity_slowdown": False})
    fwd, rev, fs, rs = c._check_collision_corridor(
        np.array([0.2]), np.array([0.0]), np.array([True]))
    assert not fwd and fs == 1.0 and rs == 1.0


# ---- robot corridor branches -------------------------------------------
def test_robot_corridor_disabled() -> None:
    c = make_ctrl(corridor={"use_robot_detections": False})
    c.set_robot_detections([(0.3, 0.0)], 0.0)
    assert c._check_robot_corridor(0.1) == (True, True)


def test_robot_corridor_outside_width_skipped() -> None:
    c = make_ctrl()
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.3, 1.0)], 0.0)    # yd >> halfwidth+R
    assert c._check_robot_corridor(0.1) == (True, True)


def test_robot_corridor_ellipse_behind_blocks_reverse() -> None:
    c = make_ctrl()                          # ellipse (default)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(-0.3, 0.0)], 0.0)   # inside ellipse, behind
    assert c._check_robot_corridor(0.1) == (True, False)


def test_robot_corridor_rectangle_fwd_and_rev() -> None:
    c = make_ctrl(corridor={"corridor_shape": CorridorShape.RECTANGLE})
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.3, 0.0)], 0.0)    # ahead
    assert c._check_robot_corridor(0.1) == (False, True)
    c.set_robot_detections([(-0.3, 0.0)], 0.0)   # behind
    assert c._check_robot_corridor(0.2) == (True, False)


def test_robot_corridor_breaks_when_both_blocked() -> None:
    c = make_ctrl(corridor={"corridor_shape": CorridorShape.RECTANGLE})
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.05, 0.0), (-0.05, 0.0)], 0.0)
    assert c._check_robot_corridor(0.1) == (False, False)


# ---- trajopt guard branches --------------------------------------------
def make_trajopt() -> DriveController:
    return make_ctrl(driving_strategy="trajopt")


def test_trajopt_watchdog_grace_when_traj_last_t_is_none() -> None:
    """Boot/post-set_path grace: _traj_last_t=None must NOT immediately
    enter fallback. Watchdog applies only to stale-traj cases, not 'haven't
    seen any traj yet'. Otherwise every new /path induces ~1.5s of
    needless fallback driving before MPC catches up."""
    c = make_trajopt()
    vx, wz = c.step(0.0, 0.0, 0.0, 0.0, I())     # _traj_last_t None -> grace
    assert (vx, wz) == (0.0, 0.0)
    assert not c.qp_infeasible, "None grace must not enter fallback"


def test_trajopt_watchdog_timeout_after_seen_then_stale() -> None:
    """Once a traj has been received, going stale > timeout_s DOES enter
    fallback (the legitimate stale-detection path)."""
    from project.config import AUTODRIVE_CONFIG
    c = make_trajopt()
    c.set_traj_states([(0.0, 0.0, 0.0, 0.0)], 0.0)        # _traj_last_t = 0.0
    timeout = AUTODRIVE_CONFIG.trajopt_consumer.timeout_s
    vx, wz = c.step(timeout + 1.0, 0.0, 0.0, 0.0, I())    # past stale
    assert (vx, wz) == (0.0, 0.0)
    assert c.qp_infeasible


def test_trajopt_no_states_idles() -> None:
    c = make_trajopt()
    c.set_qp_infeasible(False, 10.0)             # refresh watchdog, no traj
    assert c.step(10.0, 0.0, 0.0, 0.0, I()) == (0.0, 0.0)
    assert c.phase == IDLE


def test_trajopt_goal_sync_pops_reached_waypoint() -> None:
    c = make_trajopt()
    c.set_path([wp(0.0, 0.0), wp(1.0, 0.0)], I())
    c.set_traj_states([(10.0, 0, 0, 0), (10.5, 0.1, 0, 0), (11.0, 0.2, 0, 0)],
                      10.25)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    c.step(10.25, 0.0, 0.0, 0.0, I())            # at wp0 -> pop to wp1
    assert c.goal.x() == pytest.approx(1.0)


def test_trajopt_stale_traj_idles() -> None:
    c = make_trajopt()
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)], 5.0)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    assert c.step(5.0, 0.0, 0.0, 0.0, I()) == (0.0, 0.0)   # whole traj too old
    assert c.phase == IDLE


def test_trajopt_prestart_drift_transient_then_persistent() -> None:
    c = make_trajopt()
    states = [(20.0, 0, 0, 0), (20.5, 0.1, 0, 0), (21.0, 0.2, 0, 0)]
    c.set_traj_states(states, 10.0)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    assert c.step(10.0, 0.0, 0.0, 0.0, I()) == (0.0, 0.0)   # transient -> hold
    c.set_traj_states(states, 11.0)              # refresh watchdog
    c.step(11.5, 0.0, 0.0, 0.0, I())             # persistent -> fallback
    assert c.qp_infeasible


def test_trajopt_prestart_within_tol_tracks_first_control() -> None:
    c = make_trajopt()
    c.set_traj_states([(10.02, 0, 0, 0), (10.5, 0.1, 0, 0), (11.0, 0.2, 0, 0)],
                      10.0)
    c.set_traj_controls([(0.2, 0.0), (0.3, 0.0)])
    vx, _ = c.step(10.0, 0.0, 0.0, 0.0, I())     # now < times[0] within tol -> i=0
    assert vx == pytest.approx(0.2)


def test_trajopt_past_end_is_done() -> None:
    c = make_trajopt()
    c.set_traj_states([(10.0, 0, 0, 0), (10.2, 0.1, 0, 0), (10.4, 0.2, 0, 0)],
                      10.4)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    vx, wz = c.step(10.4, 0.0, 0.0, 0.0, I())    # now >= times[-1] -> DONE
    assert (vx, wz) == (0.0, 0.0) and c.phase == DONE


def test_repulsion_config_present_with_layering_invariant() -> None:
    """RepulsionConfig wired; R_inf > slow_start (layering invariant)."""
    from project.config import AUTODRIVE_CONFIG, RepulsionConfig
    assert isinstance(AUTODRIVE_CONFIG.repulsion, RepulsionConfig)
    assert (AUTODRIVE_CONFIG.repulsion.R_inf_m
            > AUTODRIVE_CONFIG.corridor.slow_start_m)
    assert AUTODRIVE_CONFIG.repulsion.no_progress_timeout_s > 0.0


def test_repulsion_empty_scan_is_zero() -> None:
    """No valid hits -> F = (0, 0)."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([], dtype=float), np.array([], dtype=float),
        np.array([], dtype=bool),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert (Fx, Fy) == (0.0, 0.0)


def test_repulsion_outside_R_inf_is_zero() -> None:
    """Hits beyond R_inf contribute nothing."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([1.0]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx == pytest.approx(0.0)
    assert Fy == pytest.approx(0.0)


def test_repulsion_hit_ahead_pushes_back() -> None:
    """Obstacle ahead -> Fx < 0."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([0.25]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx < 0.0
    assert Fy == pytest.approx(0.0, abs=1e-12)


def test_repulsion_hit_left_pushes_right() -> None:
    """Obstacle on left (yL>0) -> Fy < 0."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([0.0]), np.array([0.25]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx == pytest.approx(0.0, abs=1e-12)
    assert Fy < 0.0


def test_repulsion_d_min_clamps_singularity() -> None:
    """d < d_min should not blow up."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([0.01]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert np.isfinite(Fx) and np.isfinite(Fy)
    assert Fx < 0.0
    # Should match the clamp result.
    Fx_clamp, _ = compute_repulsion_vec(
        np.array([0.10]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx == pytest.approx(Fx_clamp)


def test_repulsion_invalid_mask_excluded() -> None:
    """valid=False hits dropped."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx_both, _ = compute_repulsion_vec(
        np.array([0.25, 0.25]), np.array([0.0, 0.0]),
        np.array([False, True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    Fx_one, _ = compute_repulsion_vec(
        np.array([0.25]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx_both == pytest.approx(Fx_one)


def test_repulsion_mean_norm_two_identical_hits() -> None:
    """Mean-norm: two identical-position hits = one hit (density-invariant)."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx1, _ = compute_repulsion_vec(
        np.array([0.25]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    Fx2, _ = compute_repulsion_vec(
        np.array([0.25, 0.25]), np.array([0.0, 0.0]),
        np.array([True, True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx2 == pytest.approx(Fx1)


def test_repulsion_vector_sum_orthogonal_hits() -> None:
    """One hit ahead + one hit left -> mean per-axis."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx_a, _ = compute_repulsion_vec(
        np.array([0.25]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    _, Fy_l = compute_repulsion_vec(
        np.array([0.0]), np.array([0.25]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    Fx_both, Fy_both = compute_repulsion_vec(
        np.array([0.25, 0.0]), np.array([0.0, 0.25]),
        np.array([True, True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx_both == pytest.approx(Fx_a / 2.0)
    assert Fy_both == pytest.approx(Fy_l / 2.0)


def test_repulsion_at_R_inf_boundary_vanishes() -> None:
    """d == R_inf exactly: in_band uses strict `<`, so contribution is 0."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([0.5]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert (Fx, Fy) == (0.0, 0.0)


def test_repulsion_at_d_min_boundary_is_finite() -> None:
    """d == d_min exactly: clamp boundary; force must be finite."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([0.10]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert np.isfinite(Fx) and np.isfinite(Fy)
    assert Fx < 0.0


def test_repulsion_invariant_finite_for_random_inputs() -> None:
    """Invariant: force finite for any input in (0, R_inf)."""
    from project.lowlevel.controls import compute_repulsion_vec
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.uniform(0.05, 0.49)
        ang = rng.uniform(-np.pi, np.pi)
        Fx, Fy = compute_repulsion_vec(
            np.array([d * np.cos(ang)]), np.array([d * np.sin(ang)]),
            np.array([True]),
            k_rep=0.02, R_inf=0.5, d_min=0.10)
        assert np.isfinite(Fx) and np.isfinite(Fy)


def test_repulsion_invariant_obstacle_behind_pushes_forward() -> None:
    """Direction symmetry: obstacle behind (xL<0) -> Fx>0."""
    from project.lowlevel.controls import compute_repulsion_vec
    Fx, Fy = compute_repulsion_vec(
        np.array([-0.25]), np.array([0.0]), np.array([True]),
        k_rep=0.02, R_inf=0.5, d_min=0.10)
    assert Fx > 0.0
    assert Fy == pytest.approx(0.0, abs=1e-12)


def test_F_rep_updated_on_scan_when_enabled() -> None:
    """update_corridor stashes (Fx, Fy) when enabled."""
    c = make_ctrl()
    _enable_rep(c)
    # Hit at 0.20m (well inside default R_inf=0.30m).
    c.update_corridor(np.array([0.20]), np.array([0.0]), np.array([True]),
                      0.0, I())
    Fx, Fy = c._F_rep
    assert Fx < 0.0
    assert Fy == pytest.approx(0.0, abs=1e-12)


def test_F_rep_zero_when_disabled() -> None:
    """Repulsion disabled -> _F_rep stays (0, 0) even w/ a hit."""
    c = make_ctrl()
    _disable_rep(c)         # decouple from config default
    c.update_corridor(np.array([0.20]), np.array([0.0]), np.array([True]),
                      0.0, I())
    assert c._F_rep == (0.0, 0.0)


def test_F_rep_lock_attribute_exists_and_functional() -> None:
    """Lock guards _F_rep across scan/odom cb threads; verify acquirable."""
    import threading as _t
    c = make_ctrl()
    assert isinstance(c._F_rep_lock, type(_t.Lock()))
    assert c._F_rep_lock.acquire(timeout=0.1)
    c._F_rep_lock.release()


def test_apply_repulsion_disabled_passes_through() -> None:
    """Disabled -> no-op."""
    c = make_ctrl()
    _disable_rep(c)
    c._F_rep = (-0.5, 0.3)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert (vx, wz) == (0.2, 0.0)


def test_apply_repulsion_does_not_touch_vx() -> None:
    """Fx is discarded -- vx untouched even w/ obstacle dead ahead."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    _enable_rep(c, alpha_w=0.0)
    c._F_rep = (-0.5, 0.0)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert vx == pytest.approx(0.2)
    assert wz == pytest.approx(0.0)


def test_apply_repulsion_fy_steers_away_forward() -> None:
    """Fwd + obstacle on left -> wz < 0 (turn right)."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    _enable_rep(c, alpha_w=2.0)
    c._F_rep = (0.0, -0.3)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert vx == pytest.approx(0.2)
    assert wz == pytest.approx(-0.6)


def test_apply_repulsion_fy_flips_sign_when_reversing() -> None:
    """Reverse + obstacle on left -> wz > 0 (turn nose left so rear swings right)."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    _enable_rep(c, alpha_w=2.0)
    c._F_rep = (0.0, -0.3)
    vx, wz = c._apply_repulsion(-0.2, 0.0)
    assert wz == pytest.approx(0.6)


def test_apply_repulsion_yaw_suppressed_at_zero_vx() -> None:
    """|vx| < vx_eps -> no yaw bias."""
    c = make_ctrl()
    _enable_rep(c, alpha_w=2.0, vx_eps_m_s=0.02)
    c._F_rep = (-0.1, -0.3)
    vx, wz = c._apply_repulsion(0.0, 1.0)
    assert wz == pytest.approx(1.0)


def test_apply_repulsion_saturates_wz() -> None:
    """Huge Fy doesn't exceed wz envelope; vx never touched."""
    c = make_ctrl()
    _enable_rep(c, alpha_w=1.0)
    c._F_rep = (100.0, 100.0)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert vx == pytest.approx(0.2)        # vx pass-through
    assert abs(wz) <= c.cfg.wz_max_auto + 1e-9


def test_apply_repulsion_skipped_in_trajopt_when_feasible() -> None:
    """MPC tracking feasibly + skip_in_trajopt -> repulsion no-op."""
    c = make_ctrl(driving_strategy='trajopt')
    _enable_rep(c, alpha_w=2.0, skip_in_trajopt=True)
    c.qp_infeasible = False
    c._F_rep = (-0.5, -0.5)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert (vx, wz) == (0.2, 0.0)


def test_apply_repulsion_active_in_trajopt_fallback() -> None:
    """MPC fallback (qp_infeasible) -> repulsion applies (yaw only)."""
    c = make_ctrl(driving_strategy='trajopt')
    _enable_rep(c, alpha_w=2.0)
    c.qp_infeasible = True
    c._F_rep = (0.0, -0.3)
    vx, wz = c._apply_repulsion(0.2, 0.0)
    assert vx == pytest.approx(0.2)
    assert wz == pytest.approx(-0.6)


def test_apply_repulsion_yaw_bias_just_above_vx_eps() -> None:
    """Boundary: vx slightly above eps -> bias active (strict `>`)."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    _enable_rep(c, alpha_w=2.0, vx_eps_m_s=0.02)
    c._F_rep = (0.0, -0.3)
    _, wz = c._apply_repulsion(0.021, 0.0)
    assert wz < 0.0


def test_step_applies_repulsion_before_gate() -> None:
    """E2E: repulsion on + left hit inside R_inf (gate clear) -> wz<0."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    _enable_rep(c, alpha_w=5.0)
    c.set_goal(wp(1.0, 0.0))
    # Lateral hit at y=0.25m: inside R_inf=0.30, outside corridor (hw=0.15).
    c.update_corridor(np.array([0.0]), np.array([0.25]), np.array([True]),
                      0.0, I())
    assert c.fwd_clear
    vx, wz = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert vx > 0.0
    assert wz < 0.0


def test_step_repulsion_off_unchanged() -> None:
    """Regression: repulsion off -> step() unchanged."""
    c = make_ctrl(driving_strategy="rotate_then_drive")
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.0, I())
    vx, wz = c.step(0.0, 0.0, 0.0, 0.0, I())
    full = min(1.0 / c.cfg.t_drive_s, c.cfg.v_max_auto)
    assert vx == pytest.approx(full)
    assert wz == pytest.approx(0.0)


def test_no_progress_watchdog_latches_path_blocked() -> None:
    """Repulsion active, gate clear, bot stuck -> latch after timeout."""
    c = make_ctrl()
    _enable_rep(c, no_progress_timeout_s=1.0, no_progress_dist_thresh_m=0.02)
    c.set_goal(wp(1.0, 0.0))
    assert not c.gave_up_no_progress
    c.update_corridor(np.array([0.0]), np.array([0.30]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    assert not c.gave_up_no_progress
    c.update_corridor(np.array([0.0]), np.array([0.30]), np.array([True]),
                      1.1, I())
    c.step(1.1, 0.0, 0.0, 0.0, I())
    assert c.gave_up_no_progress
    assert not c.path_blocked            # gate-clear scan -> path_blocked False
    assert c.status_code() == S_BLOCKED  # OR'd in status_code()
    assert any("no-progress" in m for m in c.log.warn_msgs)


def test_no_progress_watchdog_resets_on_progress() -> None:
    """Closure > thresh resets watchdog baseline."""
    c = make_ctrl()
    _enable_rep(c, no_progress_timeout_s=1.0, no_progress_dist_thresh_m=0.02)
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.5, I())
    c.step(0.5, 0.1, 0.0, 0.0, I())
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      1.5, I())
    c.step(1.5, 0.1, 0.0, 0.0, I())
    assert not c.path_blocked


def test_no_progress_watchdog_off_when_repulsion_disabled() -> None:
    """Watchdog only arms when repulsion enabled."""
    c = make_ctrl()
    _disable_rep(c)
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      10.0, I())
    c.step(10.0, 0.0, 0.0, 0.0, I())
    assert not c.path_blocked


def test_no_progress_watchdog_rebaselines_on_goal_change() -> None:
    """Fresh PlanarTransform for the same pose -> id() changes ->
    watchdog must rebaseline, not carry stale _np_since from prior goal."""
    c = make_ctrl()
    _enable_rep(c, no_progress_timeout_s=1.0, no_progress_dist_thresh_m=0.02)
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    c.set_goal(wp(1.0, 0.0))    # NEW instance, same pose
    c.update_corridor(np.array([2.0]), np.array([0.0]), np.array([True]),
                      1.1, I())
    c.step(1.1, 0.0, 0.0, 0.0, I())
    assert not c.path_blocked


def test_repulsion_includes_robot_detections() -> None:
    """Robot det in influence band contributes to _F_rep."""
    c = make_ctrl()
    _enable_rep(c, include_robot_detections=True)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.2, 0.0)], now_s=0.0)
    c.update_corridor(np.array([]), np.array([]),
                      np.array([], dtype=bool), 0.0, I())
    Fx, _ = c._F_rep
    assert Fx < 0.0


def test_repulsion_excludes_dets_when_flag_off() -> None:
    """include_robot_detections=False -> dets ignored."""
    c = make_ctrl()
    _enable_rep(c, include_robot_detections=False)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.3, 0.0)], now_s=0.0)
    c.update_corridor(np.array([]), np.array([]),
                      np.array([], dtype=bool), 0.0, I())
    assert c._F_rep == (0.0, 0.0)


def test_repulsion_det_ttl_expired() -> None:
    """Stale det (past TTL) doesn't contribute."""
    c = make_ctrl()
    _enable_rep(c)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.3, 0.0)], now_s=0.0)
    c.update_corridor(np.array([]), np.array([]),
                      np.array([], dtype=bool), 10.0, I())
    assert c._F_rep == (0.0, 0.0)


def test_repulsion_lidar_and_dets_combine() -> None:
    """Lidar (left) + det (ahead) both contribute."""
    c = make_ctrl()
    _enable_rep(c, include_robot_detections=True)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.20, 0.0)], now_s=0.0)
    c.update_corridor(np.array([0.0]), np.array([0.20]),
                      np.array([True]), 0.0, I())
    Fx, Fy = c._F_rep
    assert Fx < 0.0
    assert Fy < 0.0


def test_repulsion_concat_empty_lidar_with_dets() -> None:
    """Empty-shape (0,) lidar + dets: concat must not raise."""
    c = make_ctrl()
    _enable_rep(c, include_robot_detections=True)
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    c.set_robot_detections([(0.20, 0.0)], now_s=0.0)
    c.update_corridor(np.array([]), np.array([]),
                      np.array([], dtype=bool), 0.0, I())
    Fx, _ = c._F_rep
    assert Fx < 0.0


# ---- Task 7: integration sanity ----------------------------------------
def test_repulsion_deflects_around_obstacle_in_slow_zone() -> None:
    """Lateral hit inside R_inf (gate clear) -> drives fwd AND yaws right.
    Baseline (repulsion off): same scenario yields wz==0."""
    c = make_ctrl(driving_strategy='rotate_then_drive')
    _enable_rep(c, alpha_w=3.0)
    c.set_goal(wp(1.0, 0.0))
    c.update_corridor(np.array([0.0]), np.array([0.25]), np.array([True]),
                      0.0, I())
    assert c.fwd_clear
    vx, wz = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert vx > 0.0
    assert wz < 0.0

    c2 = make_ctrl(driving_strategy='rotate_then_drive')
    _disable_rep(c2)
    c2.set_goal(wp(1.0, 0.0))
    c2.update_corridor(np.array([0.0]), np.array([0.25]), np.array([True]),
                       0.0, I())
    _, wz2 = c2.step(0.0, 0.0, 0.0, 0.0, I())
    assert wz2 == pytest.approx(0.0)


def test_repulsion_skipped_end_to_end_in_trajopt_feasible() -> None:
    """Trajopt feasible + dets: skip_in_trajopt gate kills bias end-to-end."""
    c = make_ctrl(driving_strategy='trajopt')
    _enable_rep(c, alpha_w=5.0, skip_in_trajopt=True,
                include_robot_detections=True)
    c.set_goal(wp(1.0, 0.0))
    c.set_traj_states([(0.0, 0.0, 0.0, 0.0),
                       (0.1, 0.05, 0.0, 0.0),
                       (0.2, 0.10, 0.0, 0.0)], 0.0)
    c.set_traj_controls([(0.5, 0.0), (0.5, 0.0)])
    c.qp_infeasible = False
    c.set_robot_detections([(0.0, 0.20)], now_s=0.0)    # det on left, would push right
    c.update_corridor(np.array([0.0]), np.array([0.20]),
                      np.array([True]), 0.0, I())
    # Sanity: _F_rep IS populated (det + lidar both contribute).
    assert c._F_rep[1] < 0.0
    # But step() must NOT apply it: wz tracks the nominal trajectory (0.0).
    _, wz = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert wz == pytest.approx(0.0, abs=1e-9)


def test_repulsion_full_enable_smoke() -> None:
    """Production enable path: config.replace + 2-tick cycle stays finite + in envelope."""
    from dataclasses import replace
    cfg = replace(AUTODRIVE_CONFIG,
                  repulsion=replace(AUTODRIVE_CONFIG.repulsion, enabled=True))
    c = DriveController(cfg, DETECTOR_CONFIG, RecordingLogger())
    c.set_goal(wp(1.0, 0.0))
    c.set_robot_detections([(0.3, 0.0)], now_s=0.0)
    c.update_corridor(np.array([0.0]), np.array([0.30]),
                      np.array([True]), 0.0, I())
    # Two ticks exercise both _apply_repulsion + _update_no_progress_watchdog.
    vx1, wz1 = c.step(0.0, 0.0, 0.0, 0.0, I())
    vx2, wz2 = c.step(0.05, 0.0, 0.0, 0.0, I())
    for v in (vx1, wz1, vx2, wz2):
        assert np.isfinite(v)
    assert abs(vx1) <= c.cfg.v_max_auto + 1e-9
    assert abs(wz1) <= c.cfg.wz_max_auto + 1e-9
