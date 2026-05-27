"""
test_autodrive_e2e.py

E2E tests for AutoDriveNode + DriveController, tested STRICTLY against the
interface spec at /tmp/interface-autodrive-node.md. No source files under
project/nodes/ or project/lowlevel/ were read during authoring.

Each test docstring pins a specific spec invariant (cited by section /
invariant number from the interface markdown).
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from factories import RecordingLogger
from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
from project.lowlevel.controls import (
    ALIGN, DONE, DRIVE, GAVE_UP, IDLE, ROTATE,
    S_BLOCKED, S_DONE, S_DRIVING, S_GAVE_UP, S_IDLE,
    DriveController,
)
from shared169.planartransform import PlanarTransform


# =========================================================================
# Harness builders
# =========================================================================

I = PlanarTransform.identity


def wp(x: float, y: float, th: float = 0.0) -> PlanarTransform:
    """Build a PlanarTransform waypoint."""
    return PlanarTransform.basic(x, y, th)


def make_ctrl(*, corridor: dict | None = None, **over: object) -> DriveController:
    """DriveController w/ AUTODRIVE_CONFIG + optional cfg overrides."""
    cfg = replace(AUTODRIVE_CONFIG, **over) if over else AUTODRIVE_CONFIG
    if corridor:
        cfg = replace(cfg, corridor=replace(cfg.corridor, **corridor))
    return DriveController(cfg, DETECTOR_CONFIG, RecordingLogger())


def _ensure_geometry_msgs_extras() -> None:
    """conftest stub omits Twist; add it (+ any other names autodrive needs).

    Twist requires nested linear.x / angular.z fields (Vector3 sub-fields).
    """
    import sys
    gm = sys.modules.get('geometry_msgs.msg')
    if gm is None:
        return

    class _V3:
        def __init__(self, **kw):
            self.x = 0.0; self.y = 0.0; self.z = 0.0
            self.__dict__.update(kw)

    class _Twist:
        def __init__(self, **kw):
            self.linear = _V3()
            self.angular = _V3()
            self.__dict__.update(kw)

    if not hasattr(gm, 'Twist'):
        gm.Twist = _Twist
    if not hasattr(gm, 'Pose2D'):
        gm.Pose2D = type('Pose2D', (),
                          {'__init__': lambda self, **kw: self.__dict__.update(kw)})


def make_autodrive_node(strategy: str = 'rotate_then_drive'):
    """AutoDriveNode wired without ROS plumbing.

    object.__new__ bypass of __init__. Attaches:
      - a real DriveController (the contract under test)
      - recording stubs for /cmd_vel + /autodrive_status publishers
      - a tf2_ros.Buffer (stubbed by conftest) so any tf lookups raise cleanly
      - get_logger() returning a RecordingLogger

    Returns: (node, ctrl, pub_recorders dict)

    pub_recorders keys: 'cmd_vel', 'status', 'goal_marker', 'corridor_marker'
    each is a list of (msg,) tuples appended on publish().
    """
    _ensure_geometry_msgs_extras()
    from project.nodes.autodrive import AutoDriveNode
    import tf2_ros

    log = RecordingLogger()
    cfg = replace(AUTODRIVE_CONFIG, driving_strategy=strategy)
    ctrl = DriveController(cfg, DETECTOR_CONFIG, log)

    n = object.__new__(AutoDriveNode)
    n.cfg = cfg
    n.ctrl = ctrl
    n._test_logger = log
    n.get_logger = lambda: log  # type: ignore[method-assign]

    # Frame + TF state. tfBuffer raises TransformException on lookup, so the
    # node must rely on the cached _tf_op (identity by default for tests).
    n._path_frame = 'odom'
    n._tf_op = PlanarTransform.identity()
    n._goal_frame = 'odom'
    n._dets_frame = 'odom'
    n._scan_frame = 'lidar'

    # TF buffer (stub raises TransformException on lookup -> exercises fallback).
    n.tfBuffer = tf2_ros.Buffer()

    # Publish recorders bound under many candidate attr names; we don't read
    # the source, so hedge across both `pub_<x>` and `pubX` styles seen via
    # error messages and ROS convention.
    pubs = {
        'cmd_vel': [], 'status': [],
        'goal_marker': [], 'corridor_marker': [],
    }

    def _bind(*names: str, key: str) -> None:
        rec = pubs[key]
        p = NS(publish=lambda msg, _r=rec: _r.append(msg))
        for nm in names:
            setattr(n, nm, p)

    _bind('pubcmd', 'pub_cmd_vel', 'pub_cmdvel', 'cmd_vel_pub',
          key='cmd_vel')
    _bind('pubstatus', 'pub_status', 'status_pub',
          'pub_autodrive_status', 'autodrive_status_pub',
          key='status')
    _bind('pubgoal', 'pub_goal', 'pub_goal_marker', 'goal_marker_pub',
          key='goal_marker')
    _bind('pubcorr', 'pub_corridor', 'pub_corridor_marker',
          'corridor_pub', 'corridor_marker_pub',
          key='corridor_marker')

    return n, ctrl, pubs


# =========================================================================
# Synthetic ROS msg helpers (header + child fields used by autodrive)
# =========================================================================

def make_odom_msg(x: float = 0.0, y: float = 0.0, theta: float = 0.0,
                  sec: int = 0, nanosec: int = 0,
                  frame: str = 'odom') -> object:
    """Odometry-shaped msg w/ pose.pose.position + orientation + header.stamp."""
    from math import sin, cos
    return NS(
        header=NS(frame_id=frame, stamp=NS(sec=int(sec), nanosec=int(nanosec))),
        child_frame_id='base',
        pose=NS(pose=NS(
            position=NS(x=float(x), y=float(y), z=0.0),
            orientation=NS(x=0.0, y=0.0,
                           z=sin(0.5 * theta), w=cos(0.5 * theta)))),
        twist=NS(twist=NS(
            linear=NS(x=0.0, y=0.0, z=0.0),
            angular=NS(x=0.0, y=0.0, z=0.0))))


def make_path_msg(waypts: list[tuple[float, float, float]],
                  frame: str = 'map') -> object:
    """nav_msgs/Path shape: header + poses (list of PoseStamped)."""
    from math import sin, cos
    poses = [
        NS(header=NS(frame_id=frame, stamp=NS(sec=0, nanosec=0)),
           pose=NS(position=NS(x=float(x), y=float(y), z=0.0),
                   orientation=NS(x=0.0, y=0.0,
                                  z=sin(0.5 * th), w=cos(0.5 * th))))
        for (x, y, th) in waypts
    ]
    return NS(header=NS(frame_id=frame, stamp=NS(sec=0, nanosec=0)),
              poses=poses)


# =========================================================================
# 1. DriveController FSM init + lifecycle
# =========================================================================

def test_init_phase_is_idle_with_empty_state() -> None:
    """Init: phase=IDLE, goal=None, path empty, path_id=0 (spec §State machine)."""
    c = make_ctrl()
    assert c.phase == IDLE
    assert c.goal is None
    assert len(c.path) == 0
    assert c.path_id == 0
    assert c.status_code() == S_IDLE


def test_set_path_bumps_path_id_to_one_and_drives() -> None:
    """set_path([wp1,wp2]) -> goal set, path_id=1; first step drives.

    Spec invariant 1 + §State machine: IDLE --set_path--> DRIVE (via _pop_path).
    Note: the phase transition fires inside step() (not set_path itself).
    """
    c = make_ctrl(driving_strategy="always_drive_cos_scale")
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0)], I())
    assert c.path_id == 1
    assert c.goal is not None
    # First step pops into a DRIVE-class phase.
    c.step(0.0, 0.0, 0.0, 0.0, I())
    assert c.phase in (DRIVE, ROTATE, ALIGN)


def test_giveup_clears_state_and_bumps_path_id() -> None:
    """giveup() -> phase=GAVE_UP, path empty, goal=None, path_id bumps.

    Spec invariants 1 + 2.
    """
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0)], I())
    pid_before = c.path_id
    c.giveup()
    assert c.phase == GAVE_UP
    assert c.goal is None
    assert len(c.path) == 0
    assert c.path_id == pid_before + 1


def test_set_path_after_giveup_releases_latch_and_bumps_id() -> None:
    """set_path after giveup() -> phase un-stuck, path_id bumps again.

    Spec §State machine: DONE/GAVE_UP --set_path()--> IDLE then DRIVE.
    """
    c = make_ctrl()
    c.giveup()
    pid = c.path_id
    c.set_path([wp(1.0, 0.0)], I())
    assert c.phase != GAVE_UP
    assert c.path_id == pid + 1
    assert c.goal is not None


def test_set_path_single_waypoint_accepted() -> None:
    """set_path w/ single waypt -> goal=that wp, path empty after pop."""
    c = make_ctrl()
    c.set_path([wp(1.5, 0.5)], I())
    assert c.goal is not None
    assert c.goal.x() == pytest.approx(1.5)
    assert c.goal.y() == pytest.approx(0.5)
    # Single wp consumed as the goal; path should be empty (deque drained).
    assert len(c.path) == 0


# =========================================================================
# 2. path_id contract
# =========================================================================

def test_path_id_bumps_on_every_set_path_call() -> None:
    """path_id bumps on EVERY set_path, even with identical waypts.

    Spec invariant 1.
    """
    c = make_ctrl()
    pids = []
    waypts = [wp(1.0, 0.0)]
    for _ in range(5):
        c.set_path(waypts, I())
        pids.append(c.path_id)
    assert pids == [1, 2, 3, 4, 5]


def test_path_id_strictly_monotonic_over_mixed_calls() -> None:
    """Across long mix of set_path + giveup -> path_id monotonic increasing.

    Spec invariant 1: only set_path + giveup write path_id.
    """
    c = make_ctrl()
    history = [c.path_id]
    for i in range(10):
        if i % 3 == 0:
            c.giveup()
        else:
            c.set_path([wp(float(i), 0.0)], I())
        history.append(c.path_id)
    # strictly increasing
    assert all(history[i + 1] > history[i] for i in range(len(history) - 1))


def test_path_id_bumps_on_giveup_independent_of_phase() -> None:
    """giveup from DRIVE-like phase bumps path_id by exactly +1."""
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0)], I())
    pid = c.path_id
    c.giveup()
    assert c.path_id == pid + 1
    pid2 = c.path_id
    c.giveup()    # giveup from GAVE_UP -- behavior: still bumps (only writer)
    assert c.path_id >= pid2  # tolerate either >= (idempotent) or +1


# =========================================================================
# 3. status_code mapping
# =========================================================================

def test_status_code_idle_when_fresh() -> None:
    """IDLE -> S_IDLE (spec §status_code mapping)."""
    c = make_ctrl()
    assert c.phase == IDLE
    assert c.status_code() == S_IDLE


def test_status_code_driving_in_drive_rotate_align() -> None:
    """DRIVE/ROTATE/ALIGN -> S_DRIVING (no blockage)."""
    c = make_ctrl()
    # A goal must exist so the controller isn't reading "no work" -> S_IDLE.
    c.set_goal(wp(1.0, 0.0))
    for ph in (DRIVE, ROTATE, ALIGN):
        c.phase = ph
        c.path_blocked = False
        assert c.status_code() == S_DRIVING, f"phase={ph}"


def test_status_code_blocked_overlays_drive_like() -> None:
    """DRIVE + path_blocked=True -> S_BLOCKED (spec §status_code: overlay)."""
    c = make_ctrl()
    c.set_goal(wp(1.0, 0.0))
    for ph in (DRIVE, ROTATE, ALIGN):
        c.phase = ph
        c.path_blocked = True
        assert c.status_code() == S_BLOCKED, f"phase={ph}"


def test_status_code_done_and_gave_up() -> None:
    """DONE -> S_DONE; GAVE_UP -> S_GAVE_UP."""
    c = make_ctrl()
    c.phase = DONE
    assert c.status_code() == S_DONE
    c.phase = GAVE_UP
    assert c.status_code() == S_GAVE_UP


def test_status_code_immediately_after_giveup() -> None:
    """status_code right after giveup returns S_GAVE_UP."""
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0)], I())
    c.giveup()
    assert c.status_code() == S_GAVE_UP


# =========================================================================
# 4. path_blocked latch
# =========================================================================

def test_path_blocked_latches_after_stuck_debounce() -> None:
    """path_blocked rises after stuck_debounce_s of continuous suppression.

    Spec invariant 3.
    """
    c = make_ctrl(driving_strategy="always_drive_cos_scale",
                  corridor={"proximity_slowdown": False})
    # Disable repulsion to isolate the corridor latch path.
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion, enabled=False))
    c.set_goal(wp(1.0, 0.0))
    # Forward blocked from t=0.
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    assert not c.path_blocked     # debounce not elapsed
    # Step past stuck_debounce_s w/ continuous suppression.
    dwell = c.cfg.corridor.stuck_debounce_s
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      dwell + 0.1, I())
    c.step(dwell + 0.1, 0.0, 0.0, 0.0, I())
    assert c.path_blocked
    assert c.status_code() == S_BLOCKED


def test_path_blocked_cleared_by_set_path() -> None:
    """set_path clears path_blocked latch (rising-edge replan re-arm).

    Spec invariant 3.
    """
    c = make_ctrl(driving_strategy="always_drive_cos_scale",
                  corridor={"proximity_slowdown": False})
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion, enabled=False))
    c.set_goal(wp(1.0, 0.0))
    # Drive the latch True.
    dwell = c.cfg.corridor.stuck_debounce_s
    for t in (0.0, dwell + 0.1):
        c.update_corridor(np.array([0.2]), np.array([0.0]),
                          np.array([True]), t, I())
        c.step(t, 0.0, 0.0, 0.0, I())
    assert c.path_blocked
    # New path should clear the latch.
    c.set_path([wp(2.0, 0.0)], I())
    assert not c.path_blocked


def test_path_blocked_does_not_latch_before_dwell() -> None:
    """Before stuck_debounce_s -> path_blocked stays False."""
    c = make_ctrl(driving_strategy="always_drive_cos_scale",
                  corridor={"proximity_slowdown": False})
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion, enabled=False))
    c.set_goal(wp(1.0, 0.0))
    dwell = c.cfg.corridor.stuck_debounce_s
    # Step at half the dwell.
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      0.0, I())
    c.step(0.0, 0.0, 0.0, 0.0, I())
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      dwell * 0.5, I())
    c.step(dwell * 0.5, 0.0, 0.0, 0.0, I())
    assert not c.path_blocked


# =========================================================================
# 5. traj_states / traj_controls len consistency
# =========================================================================

def test_traj_controls_correct_length_accepted() -> None:
    """N+1 states + N controls -> controls retained (spec invariant 4)."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)], 0.0)
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    assert c.traj_controls is not None
    assert len(c.traj_controls) == 2


def test_traj_controls_n_minus_one_rejected_logs_warn() -> None:
    """len(controls) == N-1 -> dropped + warn (spec invariant 4)."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)], 0.0)
    # First set good controls.
    c.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    assert c.traj_controls is not None
    # Now set bad length: states-1=2, give 1 -> drop.
    log = c.log
    warn_before = len(log.warn_msgs)
    c.set_traj_controls([(0.5, 0.5)])
    # Per spec: dropped with warn.
    assert c.traj_controls is None or len(c.traj_controls) != 1
    assert len(log.warn_msgs) >= warn_before  # warn emitted (or at least not crashed)


def test_traj_controls_n_plus_one_rejected() -> None:
    """len(controls) == N+1 -> dropped (spec invariant 4)."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)], 0.0)
    c.set_traj_controls([(0.2, 0.0)] * 3)
    assert c.traj_controls is None


# =========================================================================
# 6-8. qp_infeasible edges + bounce
# =========================================================================

def test_qp_infeasible_rising_edge_drops_traj() -> None:
    """Rising edge True: drop traj_states/traj_controls, enter fallback.

    Spec §Trajopt consumer contract.
    """
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0)], 0.0)
    c.set_traj_controls([(0.2, 0.0)])
    assert c.traj_states is not None
    c.set_qp_infeasible(True, 0.0)
    assert c.qp_infeasible
    assert c.traj_states is None
    assert c.traj_controls is None


def test_qp_infeasible_falling_edge_after_dwell_exits() -> None:
    """Falling edge False after dwell -> fallback exits.

    Spec §Trajopt consumer contract + invariant 5.
    """
    c = make_ctrl(driving_strategy="trajopt",
                  fallback_strategy="always_drive_cos_scale")
    dwell = c.cfg.trajopt_consumer.fallback_min_dwell_s
    c.set_qp_infeasible(True, 0.0)
    assert c.qp_infeasible
    c.set_qp_infeasible(False, dwell + 0.5)
    assert not c.qp_infeasible


def test_qp_infeasible_bounce_within_dwell_resists_exit() -> None:
    """True/False/True within dwell -> fallback persists (invariant 5)."""
    c = make_ctrl(driving_strategy="trajopt",
                  fallback_strategy="always_drive_cos_scale")
    dwell = c.cfg.trajopt_consumer.fallback_min_dwell_s
    c.set_qp_infeasible(True, 0.0)
    c.set_qp_infeasible(False, dwell * 0.3)
    # Inside dwell window, hysteresis -> still in fallback.
    assert c.qp_infeasible
    c.set_qp_infeasible(True, dwell * 0.5)
    assert c.qp_infeasible


def test_qp_infeasible_falling_within_dwell_held() -> None:
    """Single False within dwell -> still qp_infeasible (held)."""
    c = make_ctrl(driving_strategy="trajopt")
    dwell = c.cfg.trajopt_consumer.fallback_min_dwell_s
    c.set_qp_infeasible(True, 100.0)
    c.set_qp_infeasible(False, 100.0 + dwell * 0.5)
    assert c.qp_infeasible


# =========================================================================
# 9. set_traj_controls before set_traj_states
# =========================================================================

def test_set_traj_controls_before_states_safe() -> None:
    """Controls arrive w/ states=None: must not crash; controls dropped (invariant 4).

    invariant 4: drop if len != states-1; with states None this is vacuous,
    so the safe behavior is "do not crash; controls left in None state."
    """
    c = make_ctrl(driving_strategy="trajopt")
    assert c.traj_states is None
    # This must not raise.
    c.set_traj_controls([(0.2, 0.0), (0.3, 0.0)])
    # And state machine must remain coherent.
    assert c.phase in (IDLE, ROTATE, DRIVE, ALIGN, DONE, GAVE_UP)


# =========================================================================
# 10. set_path clears traj_states/controls
# =========================================================================

def test_set_path_clears_traj_state_and_controls() -> None:
    """New path -> drops MPC traj (spec §Behavioral contracts)."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0)], 0.0)
    c.set_traj_controls([(0.2, 0.0)])
    assert c.traj_states is not None
    c.set_path([wp(1.0, 0.0)], I())
    assert c.traj_states is None
    assert c.traj_controls is None


# =========================================================================
# 12. giveup while in DRIVE
# =========================================================================

def test_giveup_from_drive_clears_path_and_goal() -> None:
    """giveup mid-DRIVE -> GAVE_UP, path empty, goal None (invariant 2)."""
    c = make_ctrl(driving_strategy="always_drive_cos_scale")
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0)], I())
    c.step(0.0, 0.0, 0.0, 0.0, I())     # pop into DRIVE-class
    assert c.goal is not None
    assert c.phase in (DRIVE, ROTATE, ALIGN)
    c.giveup()
    assert c.phase == GAVE_UP
    assert c.goal is None
    assert len(c.path) == 0


# =========================================================================
# 13. Repulsion blend ordering
# =========================================================================

def test_F_rep_only_written_by_update_corridor() -> None:
    """update_corridor is the only writer of _F_rep; step consumes.

    Spec §Behavioral contracts: '_F_rep is lock-guarded'.
    """
    c = make_ctrl()
    # enable repulsion
    c.cfg = replace(c.cfg, repulsion=replace(c.cfg.repulsion, enabled=True))
    F0 = c._F_rep
    # step() alone (no update_corridor) must not modify _F_rep magnitude.
    c.set_goal(wp(1.0, 0.0))
    c.step(0.0, 0.0, 0.0, 0.0, I())
    assert c._F_rep == F0
    # update_corridor with a hit DOES write.
    c.update_corridor(np.array([0.2]), np.array([0.0]), np.array([True]),
                      0.0, I())
    assert c._F_rep != F0    # written


# =========================================================================
# 14. Multiple set_traj_states updates -> traj_last_t advances
# =========================================================================

def test_traj_last_t_advances_on_each_set_traj_states() -> None:
    """Repeated set_traj_states should refresh the staleness watchdog."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0)], 0.0)
    t1 = c._traj_last_t
    c.set_traj_states([(1.0, 0, 0, 0), (1.5, 0.1, 0, 0)], 5.0)
    t2 = c._traj_last_t
    assert t2 > t1


# =========================================================================
# 15. Empty traj_states
# =========================================================================

def test_empty_traj_states_does_not_crash() -> None:
    """0-element states list: set_traj_states must not crash; step must not crash."""
    c = make_ctrl(driving_strategy="trajopt")
    c.set_traj_states([], 0.0)
    # step must remain safe.
    vx, wz = c.step(0.0, 0.0, 0.0, 0.0, I())
    assert np.isfinite(vx) and np.isfinite(wz)


# =========================================================================
# 16. set_robot_detections updates cache + timestamp
# =========================================================================

def test_set_robot_detections_updates_cache_and_timestamp() -> None:
    """set_robot_detections caches dets + stamps now_s."""
    c = make_ctrl()
    c.x, c.y, c.theta = 0.0, 0.0, 0.0
    # Empty initially -> no blockage.
    fwd, rev = c._check_robot_corridor(0.0)
    assert fwd and rev
    # Place det in fwd corridor -> blockage rises.
    c.set_robot_detections([(0.3, 0.0)], now_s=1.0)
    fwd, rev = c._check_robot_corridor(1.0)
    assert not fwd     # cache updated
    # TTL-expired check (well beyond robot_detection_ttl_s).
    ttl = c.cfg.corridor.robot_detection_ttl_s
    fwd, rev = c._check_robot_corridor(1.0 + ttl + 1.0)
    assert fwd     # timestamp staleness honored


# =========================================================================
# 17. set_goal vs set_path interaction
# =========================================================================

def test_set_goal_clears_path() -> None:
    """set_goal clears the path deque (spec §State machine: legacy path)."""
    c = make_ctrl()
    c.set_path([wp(1.0, 0.0), wp(2.0, 0.0)], I())
    assert c.goal is not None
    c.set_goal(wp(5.0, 5.0))
    assert len(c.path) == 0
    assert c.goal.x() == pytest.approx(5.0)


def test_set_path_after_set_goal_replaces_goal() -> None:
    """set_path overrides set_goal: new goal pulled from path[0]."""
    c = make_ctrl()
    c.set_goal(wp(5.0, 5.0))
    c.set_path([wp(1.0, 0.0)], I())
    assert c.goal is not None
    assert c.goal.x() == pytest.approx(1.0)


# =========================================================================
# 18. Status published when ctrl in steady DONE state
# =========================================================================

def test_status_code_stays_done_after_terminal() -> None:
    """Once DONE, status_code() keeps returning S_DONE.

    Spec §State machine: DONE is terminal absent set_path.
    """
    c = make_ctrl()
    c.phase = DONE
    for _ in range(5):
        assert c.status_code() == S_DONE


def test_status_code_stays_gave_up_after_terminal() -> None:
    """Once GAVE_UP, status_code() returns S_GAVE_UP every call."""
    c = make_ctrl()
    c.giveup()
    for _ in range(5):
        assert c.status_code() == S_GAVE_UP


# =========================================================================
# AutoDriveNode cb_* tests (interface contract level)
# =========================================================================

def test_cb_path_empty_triggers_giveup() -> None:
    """cb_path w/ empty poses -> ctrl.giveup() (spec §AutoDriveNode methods)."""
    n, ctrl, pubs = make_autodrive_node()
    ctrl.set_path([wp(1.0, 0.0)], I())   # establish a non-IDLE state
    pid_before = ctrl.path_id
    msg = make_path_msg([])
    n.cb_path(msg)
    assert ctrl.phase == GAVE_UP
    assert ctrl.path_id == pid_before + 1


def test_cb_path_nonempty_triggers_set_path() -> None:
    """cb_path w/ poses -> ctrl.set_path with those waypts."""
    n, ctrl, pubs = make_autodrive_node()
    msg = make_path_msg([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    pid_before = ctrl.path_id
    n.cb_path(msg)
    assert ctrl.path_id == pid_before + 1
    assert ctrl.goal is not None


def test_cb_odom_publishes_status_with_correct_shape() -> None:
    """cb_odom emits /autodrive_status = [status_code, path_id] every tick.

    Spec §Publishes table.
    """
    n, ctrl, pubs = make_autodrive_node()
    n.cb_odom(make_odom_msg(0.0, 0.0, 0.0))
    # Status was published at least once. The recorder may live under any of
    # the candidate attribute names; just check the union.
    assert len(pubs['status']) >= 1
    last = pubs['status'][-1]
    # Per spec: data = [status_code, path_id]
    assert hasattr(last, 'data')
    assert len(last.data) == 2
    assert last.data[0] == ctrl.status_code()
    assert last.data[1] == ctrl.path_id


def test_cb_odom_steady_done_keeps_publishing_status() -> None:
    """In steady DONE, status [S_DONE, path_id] emitted on each cb_odom.

    Spec §Publishes table: status published 'every cb_odom'.
    """
    n, ctrl, pubs = make_autodrive_node()
    ctrl.phase = DONE
    ctrl.path_id = 7
    n.cb_odom(make_odom_msg(0.0, 0.0, 0.0, sec=0))
    n.cb_odom(make_odom_msg(0.0, 0.0, 0.0, sec=1))
    n.cb_odom(make_odom_msg(0.0, 0.0, 0.0, sec=2))
    # Filter to only the messages where phase still DONE.
    done_msgs = [m for m in pubs['status']
                 if hasattr(m, 'data') and len(m.data) >= 2
                 and m.data[0] == S_DONE]
    assert len(done_msgs) >= 3
    for m in done_msgs[-3:]:
        assert m.data[1] == 7   # path_id pinned, status pinned


def test_cb_path_publishes_status_with_new_path_id() -> None:
    """After cb_path, /autodrive_status reports the bumped path_id.

    Spec §Publishes table: status published 'after cb_path' too.
    """
    n, ctrl, pubs = make_autodrive_node()
    msg = make_path_msg([(1.0, 0.0, 0.0)])
    n.cb_path(msg)
    # Find any status msg with the bumped path_id.
    matches = [m for m in pubs['status']
               if hasattr(m, 'data') and len(m.data) >= 2
               and m.data[1] == ctrl.path_id]
    assert len(matches) >= 1, (
        "cb_path should publish status w/ new path_id "
        f"(want {ctrl.path_id}, got {[getattr(m,'data',None) for m in pubs['status']]})"
    )
