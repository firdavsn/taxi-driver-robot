#!/usr/bin/env python3
"""
autodrive.py

Autonomous driving node. Drives bot to 2D goal pose w/ final heading align.
Pubs /cmd_vel at /odom rate.

Node:         /autodrive
Subscribe:    /odom, /scan, /path, /robot_detections,
              /goal_pose (disabled by default),
              /trajopt/{traj_states, traj_controls, qp_infeasible}
Publish:      /cmd_vel, /autodrive/{corridor_marker, goal_marker},
              /autodrive_status
TF Listen:    <any> -> odom (goal-frame conv)

Control (Driving.pdf):
  ROTATE:  spin until |theta_err| < theta_close.
  DRIVE:   vx = sat(d/t_drive, v_max); wz = sat(theta_err/t_drive, wz_max).
  ALIGN:   spin to goal heading.
  DONE:    hold zero.
  UNSTICK: lidar-reactive escape -- 1/r^3 anti-centroid of in-corridor
           hits gives creep direction; corridor gate bypassed; bounded
           by unstick.max_dist_m budget then GAVE_UP.

Corridor: dir-aware lidar gate. Fwd/rev rects in lidar frame, both
|yL| < halfwidth; cb_odom zeros vx in cmded dir if that rect's blocked.
"""
import bisect
import traceback

from math import pi, atan2, hypot
from collections import deque

import numpy as np

import rclpy
import tf2_ros

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.duration             import Duration
from rclpy.executors            import MultiThreadedExecutor
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup
from rclpy.qos                  import QoSProfile, DurabilityPolicy

from geometry_msgs.msg          import Twist, PoseStamped, PoseArray
from nav_msgs.msg               import Odometry, Path
from sensor_msgs.msg            import LaserScan
from std_msgs.msg               import Bool, Float64MultiArray, Int32MultiArray
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import AUTODRIVE_CONFIG, CorridorShape, DETECTOR_CONFIG
from project.nodes.util         import MarkersCreator, TRANSLUCENT


# Phase tags (str so they log nicely). GAVE_UP fires when planner pubs an
# empty /path (cancel cmd); terminal until next non-empty /path. UNSTICK
# is a lidar-reactive escape mode entered when path_blocked persists past
# unstick.trigger_after_s; bypasses corridor gate, creeps along the
# 1/r^3-weighted anti-centroid of in-corridor hits.
IDLE, ROTATE, DRIVE, ALIGN, DONE, GAVE_UP, UNSTICK = (
    'IDLE', 'ROTATE', 'DRIVE', 'ALIGN', 'DONE', 'GAVE_UP', 'UNSTICK')

# /autodrive_status state enum (goals7 §2.2). Coarser than phase: brain
# (goals8) doesn't care about ROTATE/DRIVE/ALIGN internal distinctions.
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4


def wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2*pi * round(a / (2*pi))


def sat(v: float, lim: float) -> float:
    """Symmetric saturation: clip v to [-lim, lim]."""
    return max(-lim, min(lim, v))


class AutoDriveNode(Node):
    """Autodrive: /odom + /goal_pose + /scan -> /cmd_vel."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener, callback groups, and state."""
        super().__init__(name)

        # Sanity-check strategy knobs (see config.py).
        assert AUTODRIVE_CONFIG.driving_strategy in (
            "rotate_then_drive", "always_drive_cos_scale", "trajopt"
        ), f"driving_strategy '{AUTODRIVE_CONFIG.driving_strategy}' not supported"
        assert AUTODRIVE_CONFIG.fallback_strategy in (
            "rotate_then_drive", "always_drive_cos_scale"
        ), f"fallback_strategy '{AUTODRIVE_CONFIG.fallback_strategy}' not supported"

        # Pose (from /odom).
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        # Velocities
        self.vx_des = 0.0
        self.wz_des = 0.0

        # Goal (in odom frame) + phase.
        self.goal: PlanarTransform | None = None
        self.phase: str = IDLE

        # Pending waypoints from /path (in their original frame, see self.path_frame).
        # The next waypoint is popped into self.goal once the current goal's
        # ALIGN phase completes (see _pop_path / compute_cmd_vel).
        self.path: deque[PlanarTransform] = deque()
        self.path_frame: str = 'map'

        # Trajopt time-stamped trajectory (used when driving_strategy == 'trajopt').
        # traj_states: [(t_abs_s, x, y, theta), ...] N+1 entries
        # traj_controls: [(v, w), ...] N entries  (feedforward from MPC)
        self.traj_states:   list | None = None
        self.traj_controls: list | None = None
        self.qp_infeasible: bool = False     # True => run fallback strategy
        # Min-dwell deadline. _exit_fallback respects this for QP-feasible
        # edges (prevents churn when trajopt rapidly oscillates); new /path
        # or /goal_pose exits force=True regardless.
        self._fallback_until: Time | None = None
        # Watchdog: last time a /trajopt/traj_states msg arrived.
        self._traj_last_t: Time | None = None
        # Latched warn so timeout-trip log fires at most once per outage.
        self._traj_timeout_warned: bool = False
        # Prestart drift tracker: when MPC traj starts > prestart_tol_s in the
        # future, this records the first tick. Persistent drift => fallback.
        self._prestart_since: Time | None = None

        # Corridor clearance (from /scan). Default True until 1st scan.
        # Dir-aware: fwd rect gates vx>0, rev rect gates vx<0.
        self.fwd_clear = True
        self.rev_clear = True

        # Proximity scale factors [0,1] from _check_collision_corridor.
        # 1.0 = no in-corridor threat; 0.0 = at or inside slow_start_m.
        self._fwd_scale: float = 1.0
        self._rev_scale: float = 1.0

        # Latest /robot_detections (typically map frame). TTL-gated in
        # _check_robot_corridor so a stale msg can't freeze the bot if
        # /detect crashes mid-run.
        self._robot_dets:       list[tuple[float, float]] = []
        self._robot_dets_t:     Time | None = None
        self._robot_dets_frame: str = 'map'

        # Corridor-block state. blocked_since records the first /odom tick
        # where the active-dir corridor gate suppressed non-zero vx_des.
        # path_blocked = True iff the block has persisted continuously
        # > stuck_debounce_s. Drives S_BLOCKED in /autodrive_status.
        self.blocked_since: Time | None = None
        self.path_blocked: bool = False

        # UNSTICK state. _stuck_since: first tick where path_blocked latched
        # True; crosses unstick.trigger_after_s -> _enter_unstick. _entry_xy
        # is pose at UNSTICK entry; pose-delta vs entry is the dist budget.
        # _entry_t bounds dwell against unstick.max_time_s; on expiry we
        # restore _entry_phase (typ. DRIVE) and let the normal trigger
        # re-arm UNSTICK if still blocked.
        # _unstick_hits_xL/yL: in-corridor lidar hits (lidar frame), refreshed
        # in cb_scan, read by _compute_cmd_unstick for repulsion vec.
        self._stuck_since:         Time | None = None
        self._unstick_entry_xy:    tuple[float, float] | None = None
        self._unstick_entry_t:     Time | None = None
        self._unstick_entry_phase: str | None = None
        self._unstick_hits_xL:     np.ndarray = np.empty(0, dtype=np.float32)
        self._unstick_hits_yL:     np.ndarray = np.empty(0, dtype=np.float32)

        # /autodrive_status path-id counter. Increments on every /path arrival
        # (incl. empty give-up cmds). Planner gates BLOCKED-trigger on this
        # matching its own _pub_path_id to dodge stale-block race (goals7 §2.2).
        self.local_path_id: int = 0

        # Callback groups: fast for /odom & /goal_pose; slow for /scan.
        # /scan can be a few hundred pts; keep it off the 50Hz control thread.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        # TRANSIENT_LOCAL = late-joiner gets latched /path; pub side must match.
        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        self.pubcmd    = self.create_publisher(Twist,       'cmd_vel', 10)
        self.pubmarker = self.create_publisher(MarkerArray, 'autodrive/corridor_marker', 1)
        self.pub_goal_marker = self.create_publisher(Marker, 'autodrive/goal_marker', 1)
        # [state_code, path_id] -- packed via Int32MultiArray (no custom-msg
        # infra). Pubbed on every cb_odom tick + on cb_path (state change).
        # S_BLOCKED conveys the corridor-block info (no separate /path_blocked).
        self.pub_status  = self.create_publisher(
            Int32MultiArray, 'autodrive_status', 10)

        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        # /goal_pose (RViz 2D Goal Pose) is currently disabled in favor of
        # /path from planner_node. Re-enable by uncommenting if you want to
        # drive directly to a single RViz-clicked pose (clears any path).
        # self.subgoal = self.create_subscription(
        #     PoseStamped, 'goal_pose', self.cb_goal, 10,
        #     callback_group=fastgroup)
        self.subpath = self.create_subscription(
            Path, 'path', self.cb_path, latched_qos,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)
        self.subdet  = self.create_subscription(
            PoseArray, 'robot_detections', self.cb_robot_detections, 10,
            callback_group=slowgroup)

        if AUTODRIVE_CONFIG.driving_strategy == 'trajopt':
            self.sub_traj_states = self.create_subscription(
                Path, 'trajopt/traj_states', self.cb_traj_states, 1,
                callback_group=fastgroup)
            self.sub_traj_controls = self.create_subscription(
                Float64MultiArray, 'trajopt/traj_controls', self.cb_traj_controls, 1,
                callback_group=fastgroup)
            self.sub_qp_infeasible = self.create_subscription(
                Bool, 'trajopt/qp_infeasible', self.cb_qp_infeasible, 1,
                callback_group=fastgroup)

        # TF listener (own thread) for goal-frame conversion.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info("AutoDrive running")
        self.get_logger().info(
            f"Strategy={AUTODRIVE_CONFIG.driving_strategy} "
            f"(fallback={AUTODRIVE_CONFIG.fallback_strategy}), "
            f"V_MAX={AUTODRIVE_CONFIG.v_max_auto:.2f} m/s, "
            f"WZ_MAX={AUTODRIVE_CONFIG.wz_max_auto:.2f} rad/s, "
            f"T_DRIVE={AUTODRIVE_CONFIG.t_drive_s:.2f} s"
        )

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    def _set_phase(self, new: str) -> None:
        """Log phase transitions; no-op if unchanged."""
        if new != self.phase:
            self.get_logger().info(f"[phase] {self.phase} -> {new}")
            self.phase = new

    def _enter_fallback(self, reason: str) -> None:
        """Flip qp_infeasible False->True; arm min-dwell deadline; snap goal.

        Idempotent (re-entry is a no-op). On the false->true edge, snaps
        self.goal forward to the closest remaining waypt so the fallback
        strategy drives toward where the bot actually is -- not back to the
        waypt where the failed MPC traj started.
        """
        if self.qp_infeasible:
            return
        self.qp_infeasible = True
        dwell_s = AUTODRIVE_CONFIG.trajopt_consumer.fallback_min_dwell_s
        self._fallback_until = (
            self.get_clock().now() + Duration(seconds=dwell_s))
        self._snap_to_closest_waypoint()
        self.get_logger().warn(
            f"[fallback] entered ({reason}) -> {AUTODRIVE_CONFIG.fallback_strategy}; "
            f"min dwell {dwell_s:.1f}s before retrying trajopt")

    def _snap_to_closest_waypoint(self) -> None:
        """Snap self.goal to closest waypt in (goal + path) to bot pose.

        Why: in trajopt mode, MPC tracks a smooth curve that can glide past
        path waypts w/o coming within d_close_waypoint_m, so the proximity-
        based sync in _compute_cmd_trajopt never advances self.goal. On
        fallback entry, self.goal would still point at the waypt where the
        failed MPC traj started -- potentially far behind. Snap forward so
        the fallback strategy drives toward the right waypt.

        Pops self.path directly (not via _pop_path) so any phase/transition
        bookkeeping in _pop_path isn't disturbed.
        """
        if self.goal is None:
            return

        # One TF lookup for all path waypts (same frame).
        if self.path and self.path_frame != 'odom':
            try:
                tfmsg = self.tfBuffer.lookup_transform(
                    'odom', self.path_frame, Time())
                odom_from_path = PlanarTransform.fromTransform(tfmsg.transform)
            except tf2_ros.TransformException as ex:
                self.get_logger().warn(
                    f"snap: TF '{self.path_frame}' -> 'odom' unavailable: {ex}")
                return
        else:
            odom_from_path = PlanarTransform.identity()

        def d2(g: PlanarTransform) -> float:
            dx, dy = g.x() - self.x, g.y() - self.y
            return dx * dx + dy * dy

        best_d2 = d2(self.goal)
        best_i  = -1
        best_g  = self.goal
        for i, wp in enumerate(self.path):
            g   = odom_from_path * wp
            cur = d2(g)
            if cur < best_d2:
                best_d2 = cur
                best_i  = i
                best_g  = g

        if best_i < 0:
            return  # current goal already closest

        for _ in range(best_i + 1):
            self.path.popleft()
        self.goal = best_g
        self._publish_goal_marker()
        self.get_logger().info(
            f"[snap] advanced {best_i + 1} waypt(s) -> "
            f"({best_g.x():.2f}, {best_g.y():.2f}) "
            f"d={best_d2 ** 0.5:.2f}m")

    def _exit_fallback(self, reason: str, *, force: bool = False) -> None:
        """Clear qp_infeasible if past min-dwell (or force=True).

        Args:
          reason -- short tag for the exit log.
          force  -- bypass the min-dwell window. Use for external triggers
                    (new /path, new /goal_pose) where staying in fallback
                    no longer makes sense regardless of trajopt state.
        """
        if not self.qp_infeasible:
            return
        if (not force) and self._fallback_until is not None:
            now = self.get_clock().now()
            if now < self._fallback_until:
                # Still inside min-dwell. Keep fallback active; don't spam
                # the log -- the F-edge cb fires fast when trajopt flaps.
                return
        self.qp_infeasible = False
        self._fallback_until = None
        self.get_logger().info(f"[fallback] exited ({reason}) -- resuming trajopt")

    def _compute_cmd_w(self, theta_err: float) -> float:
        """Sat angular cmd from heading err."""
        return sat(theta_err / AUTODRIVE_CONFIG.t_drive_s, AUTODRIVE_CONFIG.wz_max_auto)

    def _compute_cmd_rotate_first(self, d: float, theta_err: float) -> tuple[float, float]:
        """(d, theta_err) -> (vx, wz); rotate-in-place then drive."""
        if abs(theta_err) > AUTODRIVE_CONFIG.theta_close:
            self._set_phase(ROTATE)
            vx = 0.0
            wz = self._compute_cmd_w(theta_err)
        else:
            self._set_phase(DRIVE)
            vx = sat(d / AUTODRIVE_CONFIG.t_drive_s, AUTODRIVE_CONFIG.v_max_auto)
            wz = self._compute_cmd_w(theta_err)
        return (vx, wz)

    def _compute_cmd_always_drive(self, d: float, theta_err: float) -> tuple[float, float]:
        """(d, theta_err) -> (vx, wz); vx scales by cos(theta_err)."""
        self._set_phase(DRIVE)
        vx = sat(d / AUTODRIVE_CONFIG.t_drive_s * np.cos(theta_err),
                 AUTODRIVE_CONFIG.v_max_auto)
        wz = self._compute_cmd_w(theta_err)
        return (vx, wz)

    # ---- UNSTICK (lidar-reactive escape) -------------------------------

    def _enter_unstick(self) -> None:
        """Arm UNSTICK phase. Idempotent."""
        if self.phase == UNSTICK:
            return
        self._unstick_entry_xy    = (self.x, self.y)
        self._unstick_entry_t     = self.get_clock().now()
        self._unstick_entry_phase = self.phase
        self.get_logger().warn(
            f"[unstick] entering UNSTICK after "
            f"{AUTODRIVE_CONFIG.unstick.trigger_after_s:.1f}s of path_blocked")
        self._set_phase(UNSTICK)

    def _exit_unstick(self, reason: str, *, terminal: bool = False) -> None:
        """Leave UNSTICK; clear bookkeeping.

        terminal=True -> caller sets phase itself (transitioning to GAVE_UP/
        DONE, or restoring the pre-UNSTICK phase on time-budget expiry).
        Else phase resets to IDLE so next cb_odom picks ROTATE/DRIVE from
        current goal.
        """
        self.get_logger().info(f"[unstick] exit ({reason})")
        self._unstick_entry_xy    = None
        self._unstick_entry_t     = None
        self._unstick_entry_phase = None
        self._stuck_since         = None
        # Reset corridor-block accounting so we don't immediately retrigger.
        self.blocked_since = None
        if self.path_blocked:
            self.path_blocked = False
        if not terminal and self.phase == UNSTICK:
            self._set_phase(IDLE)

    def _compute_cmd_unstick(self) -> tuple[float, float]:
        """Lidar-reactive escape: 1/r^3 weighted repulsion -> creep direction.

        Each scan refreshes _unstick_hits (in-corridor hits, lidar frame).
        Repulsion vec = -sum(hit / |hit|^3). Bot rotates to face it (or face
        away, whichever needs less spin) then creeps at v_unstick.

        Exits:
          - corridor clears -> IDLE (normal driving resumes next tick)
          - dist budget exhausted -> GAVE_UP
          - degenerate repulsion (|vec| < eps) -> GAVE_UP (boxed in)
        """
        cfg = AUTODRIVE_CONFIG.unstick

        # Budget = pose delta from entry. Use real motion (not cmd integ) so
        # wheel slip doesn't drift the budget.
        if self._unstick_entry_xy is None:
            self._unstick_entry_xy = (self.x, self.y)
        ex, ey = self._unstick_entry_xy
        budget = hypot(self.x - ex, self.y - ey)
        if budget >= cfg.max_dist_m:
            self.get_logger().warn(
                f"[unstick] budget {budget:.2f}m >= {cfg.max_dist_m:.2f}m; -> GAVE_UP")
            self._exit_unstick("budget exhausted", terminal=True)
            self._set_phase(GAVE_UP)
            return (0.0, 0.0)

        # Time budget: bound UNSTICK dwell so endless rotation w/o motion
        # (e.g. boxed-in repulsion vec keeps flipping) doesn't pin us here.
        # On expiry, restore the pre-UNSTICK phase and let cb_odom's trigger
        # re-arm UNSTICK after another trigger_after_s if still blocked.
        if self._unstick_entry_t is not None:
            elapsed = (self.get_clock().now()
                       - self._unstick_entry_t).nanoseconds * 1e-9
            if elapsed >= cfg.max_time_s:
                entry_phase = self._unstick_entry_phase or IDLE
                self.get_logger().warn(
                    f"[unstick] time {elapsed:.1f}s >= {cfg.max_time_s:.1f}s; "
                    f"falling back to {entry_phase} (will retry if still blocked)")
                self._exit_unstick("time budget exhausted", terminal=True)
                self._set_phase(entry_phase)
                return (0.0, 0.0)

        # Corridor cleared -> done. Use the latched flags (refreshed in cb_scan).
        if self.fwd_clear and self.rev_clear:
            self._exit_unstick(f"corridor cleared ({budget:.2f}m used)")
            return (0.0, 0.0)

        hx = self._unstick_hits_xL
        hy = self._unstick_hits_yL
        if hx.size == 0:
            # No cached in-corridor hits yet (e.g., scan hasn't arrived); hold.
            return (0.0, 0.0)

        # Per-hit repulsion: -hit / |hit|^3 (unit anti-direction * 1/|hit|^2).
        # r_min floor avoids 1/0 blowup on very-near hits.
        r2 = hx * hx + hy * hy
        np.maximum(r2, cfg.r_min_m ** 2, out=r2)
        r3 = r2 * np.sqrt(r2)
        vx_rep = float(-np.sum(hx / r3))
        vy_rep = float(-np.sum(hy / r3))
        mag = hypot(vx_rep, vy_rep)
        if mag < cfg.vec_eps:
            self.get_logger().warn(
                f"[unstick] repulsion vec degenerate (|vec|={mag:.3f}); "
                f"likely boxed in -> GAVE_UP")
            self._exit_unstick("degenerate vec", terminal=True)
            self._set_phase(GAVE_UP)
            return (0.0, 0.0)

        # theta_esc in bot frame. Diff-drive: pick fwd vs rev driving to
        # minimize required rotation. If escape is mostly behind (|theta|>pi/2),
        # aim REAR at escape and drive backward.
        theta_esc = atan2(vy_rep, vx_rep)
        if abs(theta_esc) > pi / 2:
            rot_err = wrap(theta_esc - pi)             # angle to rear-align
            v_dir   = -1.0
        else:
            rot_err = theta_esc
            v_dir   = 1.0

        if abs(rot_err) > cfg.heading_tol:
            wz = sat(rot_err / max(cfg.heading_tol, 1e-6) * cfg.wz_unstick,
                     cfg.wz_unstick)
            return (0.0, wz)
        return (v_dir * cfg.v_unstick, 0.0)

    def compute_cmd_vel(self) -> tuple[float, float]:
        """Pick (vx, wz) from (pose, goal). Zero if no goal."""
        # DONE/GAVE_UP are terminal -- hold zero until next /path. Without
        # this, odom drift past d_close_m flips phase back to DRIVE
        # spontaneously (goals7 §1: "never freeze" / steady status reporting).
        if self.phase in (DONE, GAVE_UP):
            return (0.0, 0.0)

        # UNSTICK takes priority over the normal control stack. Lidar-reactive
        # escape; corridor gate is bypassed in cb_odom while we're in this phase.
        if self.phase == UNSTICK:
            return self._compute_cmd_unstick()

        if (AUTODRIVE_CONFIG.driving_strategy == 'trajopt'
                and not self.qp_infeasible):
            return self._compute_cmd_trajopt()

        if self.goal is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        # On QP infeasibility, swap in the configured fallback strategy.
        active_strategy = (
            AUTODRIVE_CONFIG.fallback_strategy
            if (AUTODRIVE_CONFIG.driving_strategy == 'trajopt'
                and self.qp_infeasible)
            else AUTODRIVE_CONFIG.driving_strategy)

        dx = self.goal.x() - self.x
        dy = self.goal.y() - self.y
        d  = hypot(dx, dy)

        # Looser tol on intermediate waypoints (roll through corners); tight on final.
        d_arrive = (AUTODRIVE_CONFIG.d_close_waypoint_m
                    if self.path else AUTODRIVE_CONFIG.d_close_m)

        if d > d_arrive:
            theta_target = atan2(dy, dx)
            theta_err    = wrap(theta_target - self.theta)

            if active_strategy == "always_drive_cos_scale":
                vx, wz = self._compute_cmd_always_drive(d, theta_err)
            else:
                vx, wz = self._compute_cmd_rotate_first(d, theta_err)

        else:
            # cos_scale skips intermediate ALIGN: theta_err fbk rolls through
            # corners (cos<0 -> reverse J-turn). rotate_then_drive keeps ALIGN.
            # Final waypoint always ALIGNs to user-clicked goal heading.
            if active_strategy == "always_drive_cos_scale" and self.path:
                self._pop_path()
                vx, wz = 0.0, 0.0
            else:
                theta_err = wrap(self.goal.theta() - self.theta)
                if abs(theta_err) > AUTODRIVE_CONFIG.theta_done:
                    self._set_phase(ALIGN)
                    vx = 0.0
                    wz = self._compute_cmd_w(theta_err)
                elif self.path:
                    self._pop_path()
                    vx, wz = 0.0, 0.0
                else:
                    self._set_phase(DONE)
                    vx, wz = 0.0, 0.0

        return (vx, wz)

    def cb_odom(self, msg: Odometry) -> None:
        """/odom cb: pull pose, recompute /cmd_vel, publish (one-per-odom)."""
        pose = msg.pose.pose
        self.x     = pose.position.x
        self.y     = pose.position.y
        self.theta = wrap(2.0 * atan2(pose.orientation.z, pose.orientation.w))

        vx, wz = self.compute_cmd_vel()
        self.vx_des = vx
        self.wz_des = wz

        # Proximity slow-down: scale vx by nearest-in-corridor-hit distance
        # before the hard gate. Ramps from 1.0 (threat at stop_dist_m) down
        # to 0.0 (threat at slow_start_m). Hard gate below still zeroes vx
        # completely once a hit is inside slow_start_m. UNSTICK bypasses both.
        if self.phase != UNSTICK:
            if vx > 0.0:
                vx *= self._fwd_scale
            elif vx < 0.0:
                vx *= self._rev_scale
        
        self.get_logger().info(f'fwd_scale: {self._fwd_scale:.2f}, rev_scale: {self._rev_scale:.2f}')

        # Corridor gate (dir-aware): zero vx if the cmded-dir rect is blocked.
        # Spin always allowed. Needed because always_drive_cos_scale can cmd
        # vx<0 when cos(theta_err)<0 (goal behind bot). UNSTICK bypasses the
        # gate -- the whole point of the phase is to creep through it.
        gate_blocked = False
        if self.phase != UNSTICK:
            if vx > 0.0 and not self.fwd_clear:
                vx = 0.0
                gate_blocked = True
            elif vx < 0.0 and not self.rev_clear:
                vx = 0.0
                gate_blocked = True

        cmd = Twist()
        cmd.linear.x  = vx
        cmd.angular.z = wz
        self.pubcmd.publish(cmd)

        # path_blocked = True iff the corridor gate has been suppressing a
        # non-zero vx_des continuously > stuck_debounce_s. Reported as
        # S_BLOCKED via /autodrive_status; planner owns the replan trigger.
        now = self.get_clock().now()
        if gate_blocked and abs(self.vx_des) > 0.0:
            if self.blocked_since is None:
                self.blocked_since = now
            blocked_dur = (now - self.blocked_since).nanoseconds * 1e-9
            new_blocked = blocked_dur > AUTODRIVE_CONFIG.corridor.stuck_debounce_s
        else:
            self.blocked_since = None
            new_blocked = False

        if new_blocked != self.path_blocked:
            self.get_logger().warn(
                f"[blocked] {self.path_blocked} -> {new_blocked}")
            self.path_blocked = new_blocked

        # UNSTICK trigger: path_blocked has been latched True > trigger_after_s
        # while we have a goal and we're not already in a special-state phase.
        ucfg = AUTODRIVE_CONFIG.unstick
        if (ucfg.enable and self.path_blocked
                and self.phase not in (UNSTICK, GAVE_UP, DONE, IDLE)):
            if self._stuck_since is None:
                self._stuck_since = now
            stuck_dur = (now - self._stuck_since).nanoseconds * 1e-9
            if stuck_dur > ucfg.trigger_after_s:
                self._enter_unstick()
        elif not self.path_blocked:
            self._stuck_since = None
        self._publish_status()

    def _publish_status(self) -> None:
        """Pub /autodrive_status = [state_code, local_path_id].

        State derived from phase + path_blocked + goal. DONE/GAVE_UP are
        latched in compute_cmd_vel so they don't oscillate.
        """
        if self.phase == DONE:
            state = S_DONE
        elif self.phase == GAVE_UP:
            state = S_GAVE_UP
        elif self.path_blocked:
            state = S_BLOCKED
        elif self.goal is None:
            state = S_IDLE
        else:
            state = S_DRIVING
        self.pub_status.publish(
            Int32MultiArray(data=[int(state), int(self.local_path_id)]))

    def cb_goal(self, msg: PoseStamped) -> None:
        """/goal_pose cb: stash goal (converted to odom frame via TF)."""
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Goal has empty frame_id -- dropping")
            return

        goal = self._conv_to_odom(PlanarTransform.fromPose(msg.pose), frame)
        if goal is None:
            self.get_logger().warn("Goal frame -> odom TF unavailable -- dropping goal")
            return
        self.goal = goal

        # Clear the path
        self.path.clear()

        # Fresh goal -> drop any in-progress fallback so trajopt gets first
        # shot. force=True bypasses min-dwell: a new goal supersedes the
        # reason we were in fallback.
        self._exit_fallback("new goal_pose", force=True)

        self.get_logger().info(
            f"New goal (given in '{frame}', stored in 'odom'): "
            f"x={self.goal.x():.3f} m, y={self.goal.y():.3f} m, "
            f"theta={self.goal.theta():.3f} rad"
        )

        self._publish_goal_marker()

    def _conv_to_odom(self, pt: PlanarTransform, frame: str) -> PlanarTransform | None:
        """Convert pt -> odom frame via TF; None on TF failure."""
        if frame == 'odom':
            return pt
        try:
            tfmsg = self.tfBuffer.lookup_transform(
                'odom', frame, Time())
        except tf2_ros.TransformException as ex:
            self.get_logger().warn(
                f"Path waypoint frame '{frame}' -> 'odom' TF unavailable: {ex}"
            )
            return None
        odom_from_frame = PlanarTransform.fromTransform(tfmsg.transform)
        return odom_from_frame * pt

    def _pop_path(self) -> None:
        """Advance to next waypt -> self.goal; DONE when empty.

        No fallback bookkeeping here -- fallback exit is gated by the
        time-based min-dwell in _exit_fallback (see _enter_fallback).
        """
        if self.path:
            wp = self.path.popleft()
            goal = self._conv_to_odom(wp, self.path_frame)
            if goal is None:
                self.get_logger().warn(
                    f"Waypoint frame '{self.path_frame}' -> 'odom' TF unavailable -- skipping update"
                )
                # Maintain goal and phase until next pop attempt
                self.path.appendleft(wp)  # Put the waypoint back for the next attempt
                return
            self.goal = goal
            self._publish_goal_marker()
            return

        self.get_logger().info("Path completed -- no more waypoints")
        self.goal = None
        self._set_phase(DONE)

    def cb_path(self, msg: Path) -> None:
        """Load /path waypts (kept in src frame; lazy convert on pop).

        Empty path = planner give-up: clear, halt, GAVE_UP phase (terminal
        until next non-empty /path). Increments local_path_id on any /path
        msg so /autodrive_status acks the planner's latest publish.
        """
        self.local_path_id += 1
        if not msg.poses:
            self.get_logger().warn(
                f"Empty /path received -- halting; GAVE_UP "
                f"(path_id={self.local_path_id})")
            self.path.clear()
            self.goal = None
            self._set_phase(GAVE_UP)
            self._publish_status()
            return

        frame = msg.header.frame_id or 'map'
        self.path_frame = frame
        self.path.clear()
        for pose_stamped in msg.poses:
            self.path.append(PlanarTransform.fromPose(pose_stamped.pose))

        # Release DONE/GAVE_UP latch (terminal states block compute_cmd_vel).
        # _pop_path below sets the goal; next cb_odom picks up DRIVE/ROTATE.
        if self.phase in (DONE, GAVE_UP):
            self._set_phase(IDLE)

        # Fresh path -> drop any in-progress fallback so trajopt gets first
        # shot. force=True bypasses min-dwell: a new plan supersedes the
        # reason we were in fallback.
        self._exit_fallback("new path", force=True)

        self.get_logger().info(
            f"Received path with {len(self.path)} waypoint(s) in '{frame}' "
            f"(path_id={self.local_path_id})"
        )
        self._pop_path()
        self._publish_status()

    def _check_collision_corridor(self, xL, yL, valid):
        """Per-scan collision check.

        Returns (fwd_clear, rev_clear, in_corr_mask, fwd_scale, rev_scale).

        in_corr_mask: union of fwd_hit | rev_hit, cached by cb_scan for
          UNSTICK's repulsion-vec compute.
        fwd_scale / rev_scale: proximity speed-scale factors in [0, 1].
          1.0 = no in-corridor threat; ramps to 0 as the closest in-corridor
          hit (Euclidean) approaches slow_start_m; 0.0 at or inside slow_start_m.
          Always 1.0 when proximity_slowdown is False.

        With proximity_slowdown enabled, fwd_clear / rev_clear are True as
        long as no hit is within slow_start_m (Euclidean). The speed cap in
        cb_odom handles the gradual slow-down outside that inner zone.
        Without proximity_slowdown, behaviour is the original hard binary
        stop at the full corridor boundary.
        """
        cfg = AUTODRIVE_CONFIG.corridor
        stop_dist = cfg.stop_dist_m
        halfwidth  = cfg.halfwidth_m

        if cfg.corridor_shape == CorridorShape.ELLIPSE:
            # For an elliptical corridor, also check if points are within the ellipse defined by (xL/stop_dist)^2 + (yL/halfwidth)^2 < 1
            within_ellipse = (xL / stop_dist) ** 2 + (yL / halfwidth) ** 2 < 1
            fwd_hit = valid & within_ellipse & (xL > 0.0)
            rev_hit = valid & within_ellipse & (xL < 0.0)
        else: # Default rectangular corridor
            within_width = np.abs(yL) < halfwidth
            fwd_hit = valid & within_width & (xL > 0.0) & (xL <  stop_dist)
            rev_hit = valid & within_width & (xL < 0.0) & (xL > -stop_dist)

        if cfg.proximity_slowdown:
            slow = cfg.slow_start_m
            span = stop_dist - slow  # ramp width [m]; may be 0 if slow==stop_dist

            # Euclidean distance to each in-corridor hit.
            fwd_dist = np.where(fwd_hit, np.hypot(xL, yL), np.inf)
            rev_dist = np.where(rev_hit, np.hypot(xL, yL), np.inf)

            # Hard stop: any hit closer than slow_start_m.
            fwd_clear = not bool((fwd_dist < slow).any())
            rev_clear = not bool((rev_dist < slow).any())

            # Speed scale: linear ramp from 1 at stop_dist down to 0 at slow_start_m.
            if span > 0.0:
                min_fwd = float(fwd_dist.min()) if fwd_hit.any() else np.inf
                min_rev = float(rev_dist.min()) if rev_hit.any() else np.inf
                fwd_scale = float(np.clip((min_fwd - slow) / span, 0.0, 1.0))
                rev_scale = float(np.clip((min_rev - slow) / span, 0.0, 1.0))
            else:
                # slow_start_m >= stop_dist: full corridor is stop zone, no ramp.
                fwd_scale = 1.0 if fwd_clear else 0.0
                rev_scale = 1.0 if rev_clear else 0.0
        else:
            # Original hard-binary behaviour: blocked at full corridor boundary.
            fwd_clear = not bool(fwd_hit.any())
            rev_clear = not bool(rev_hit.any())
            fwd_scale = rev_scale = 1.0


        fwd_clear = not bool(fwd_hit.any())
        rev_clear = not bool(rev_hit.any())

        return fwd_clear, rev_clear, (fwd_hit | rev_hit), fwd_scale, rev_scale

    def cb_robot_detections(self, msg: PoseArray) -> None:
        """Cache map-frame robot detections; TTL-gated in corridor check."""
        self._robot_dets = [(p.position.x, p.position.y) for p in msg.poses]
        self._robot_dets_t = self.get_clock().now()
        self._robot_dets_frame = msg.header.frame_id or 'map'

    def _check_robot_corridor(self) -> tuple[bool, bool]:
        """Inflate /robot_detections to body radius + test vs corridor.

        Mirrors planner.world.augment_robot_detections so autodrive stops on
        the same chassis envelope the planner routes around (raw scan sees
        only the ~3.5cm tower; chassis can extend past it into the corridor).
        Returns (fwd_clear, rev_clear); True if no fresh detection blocks.
        """
        cfg = AUTODRIVE_CONFIG.corridor
        if not cfg.use_robot_detections:
            return True, True
        if self._robot_dets_t is None or not self._robot_dets:
            return True, True
        age_s = (self.get_clock().now()
                 - self._robot_dets_t).nanoseconds * 1e-9
        if age_s > cfg.robot_detection_ttl_s:
            return True, True
        # Compose detection_frame -> odom (TF) w/ odom -> bot (self pose).
        try:
            tfmsg = self.tfBuffer.lookup_transform(
                'odom', self._robot_dets_frame, Time())
        except tf2_ros.TransformException:
            return True, True
        odom_from_world = PlanarTransform.fromTransform(tfmsg.transform)
        c, s = np.cos(self.theta), np.sin(self.theta)
        R         = DETECTOR_CONFIG.robot_body_radius_m
        halfwidth = cfg.halfwidth_m
        stop_dist = cfg.stop_dist_m
        fwd_clear = rev_clear = True
        for mx, my in self._robot_dets:
            # det in map -> odom -> bot frame (R(-theta) * (p_odom - bot)).
            ox, oy = odom_from_world.inParent(mx, my)
            dx, dy = ox - self.x, oy - self.y
            xd =  c * dx + s * dy
            yd = -s * dx + c * dy
            if abs(yd) >= halfwidth + R:
                continue            # disk fully outside corridor width
            if cfg.corridor_shape == CorridorShape.ELLIPSE:
                # Minkowski-sum approx: inflate ellipse axes by R, test ctr.
                if (xd / (stop_dist + R)) ** 2 + (
                        yd / (halfwidth + R)) ** 2 >= 1.0:
                    continue
                # Mark both sides the disk straddles (robot right next to us
                # blocks fwd AND rev).
                if xd + R > 0.0:
                    fwd_clear = False
                if xd - R < 0.0:
                    rev_clear = False
            else:                   # rectangle: exact disk-vs-rect AABB
                if xd + R > 0.0 and xd - R < stop_dist:
                    fwd_clear = False
                if xd - R < 0.0 and xd + R > -stop_dist:
                    rev_clear = False
            if not fwd_clear and not rev_clear:
                break
        return fwd_clear, rev_clear


    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: update fwd/rev corridor flags; pub marker.

        Rects (lidar frame, both |yL| < halfwidth):
            fwd:  0 < xL < stop_dist;   rev: -stop_dist < xL < 0
        Vectorized; valid mask drops nan/inf + out-of-range.
        """
        r   = np.asarray(msg.ranges)
        phi = msg.angle_min + np.arange(r.size) * msg.angle_increment

        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        xL    = r * np.cos(phi)
        yL    = r * np.sin(phi)

        fwd_prev, rev_prev = self.fwd_clear, self.rev_clear
        scan_fwd, scan_rev, in_corr, fwd_scale, rev_scale = self._check_collision_corridor(xL, yL, valid)
        self._fwd_scale = fwd_scale
        self._rev_scale = rev_scale
        # AND in /robot_detections gate: catches the other bot's chassis when
        # raw scan sees only the (narrow) tower outside the corridor.
        det_fwd, det_rev = self._check_robot_corridor()
        self.fwd_clear = scan_fwd and det_fwd
        self.rev_clear = scan_rev and det_rev
        # Cache in-corridor hits (lidar frame) for UNSTICK. Refresh every
        # scan so the repulsion vec is closed-loop on bot motion / rotation.
        self._unstick_hits_xL = xL[in_corr].astype(np.float32, copy=False)
        self._unstick_hits_yL = yL[in_corr].astype(np.float32, copy=False)
        

        # Only log transitions on the currently-active side (avoid spam from
        # the idle side flickering btwn scans).
        vxd = self.vx_des
        if vxd > 0.0 and self.fwd_clear != fwd_prev:
            state = "CLEAR" if self.fwd_clear else "BLOCKED"
            self.get_logger().info(f"[corridor fwd] {state}")
        elif vxd < 0.0 and self.rev_clear != rev_prev:
            state = "CLEAR" if self.rev_clear else "BLOCKED"
            self.get_logger().info(f"[corridor rev] {state}")

        self._publish_corridor_marker(msg.header)

    def cb_traj_states(self, msg: Path) -> None:
        """Stash MPC ref states; refresh watchdog."""
        states = []
        for ps in msg.poses:
            t = ps.header.stamp.sec + ps.header.stamp.nanosec * 1e-9
            x = ps.pose.position.x
            y = ps.pose.position.y
            theta = 2.0 * atan2(ps.pose.orientation.z, ps.pose.orientation.w)
            states.append((t, x, y, theta))
        self.traj_states = states
        self._traj_last_t = self.get_clock().now()
        self._traj_timeout_warned = False

    def cb_traj_controls(self, msg: Float64MultiArray) -> None:
        """Stash MPC fwd controls [v0,w0,...,v_{N-1},w_{N-1}]; drop on skew."""
        d = msg.data
        parsed = [(d[2 * i], d[2 * i + 1]) for i in range(len(d) // 2)]
        # Controls must be N = states-1; mismatch => topic skew, drop.
        if self.traj_states is not None and len(parsed) != len(self.traj_states) - 1:
            self.get_logger().warn(
                f"traj_controls len={len(parsed)} != traj_states-1="
                f"{len(self.traj_states) - 1}; ignoring this msg")
            return
        self.traj_controls = parsed

    def cb_qp_infeasible(self, msg: Bool) -> None:
        """Track QP feasibility; both polarities refresh watchdog (solver alive)."""
        # Either polarity proves the solver is alive -- T just means it's
        # failing, not silent. Without this refresh, sustained QP failures
        # trip the watchdog spuriously after timeout_s.
        self._traj_last_t = self.get_clock().now()
        self._traj_timeout_warned = False
        if msg.data:
            if not self.qp_infeasible:
                self.traj_states = None
                self.traj_controls = None
                self._enter_fallback("QP infeasible")
        else:
            if self.qp_infeasible:
                self._exit_fallback("QP feasible again")

    def _compute_cmd_trajopt(self) -> tuple[float, float]:
        """Track MPC traj via temporal interpolation; fall back on guard fails.

        Guards: solver-silence timeout, stale-traj age bail, prestart clock-
        drift (transient => zero, persistent => fallback). Keeps self.goal
        current so fallback uses the right waypoint.
        """
        # Watchdog: trajopt node silent for too long => fallback.
        now = self.get_clock().now()
        timeout_s = AUTODRIVE_CONFIG.trajopt_consumer.timeout_s
        if (self._traj_last_t is None
                or (now - self._traj_last_t).nanoseconds * 1e-9 > timeout_s):
            if not self._traj_timeout_warned:
                self.get_logger().warn(
                    f"No /trajopt/traj_states for >{timeout_s:.1f}s")
                self._traj_timeout_warned = True
            self._enter_fallback("traj_states watchdog timeout")
            return (0.0, 0.0)

        # Sync self.goal w/ bot progress so fallback uses fresh waypoint.
        while (self.path and self.goal is not None and
               hypot(self.goal.x() - self.x, self.goal.y() - self.y)
               <= AUTODRIVE_CONFIG.d_close_waypoint_m):
            self._pop_path()
            if self.goal is None:
                break

        if self.traj_states is None or self.traj_controls is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        t_now = now.nanoseconds * 1e-9
        times = [s[0] for s in self.traj_states]

        # Bail if entire traj is too old (trajopt hung mid-pub).
        max_age_s = AUTODRIVE_CONFIG.trajopt_consumer.max_traj_age_s
        if t_now - times[0] > max_age_s:
            self.get_logger().warn(
                f"trajopt traj stale: age={t_now - times[0]:.2f}s "
                f"> {max_age_s:.2f}s; holding zero",
                throttle_duration_sec=1.0)
            self._set_phase(IDLE)
            return (0.0, 0.0)

        prestart_tol_s = AUTODRIVE_CONFIG.trajopt_consumer.prestart_tol_s
        if times[0] - t_now > prestart_tol_s:
            # Traj starts too far in the future. Transient => zero; persistent
            # (>= timeout_s) => enter fallback so next tick swaps strategy.
            drift_s = times[0] - t_now
            if self._prestart_since is None:
                self._prestart_since = now
                self.get_logger().warn(
                    f"trajopt prestart drift={drift_s:.3f}s > tol={prestart_tol_s:.3f}s; "
                    "holding zero")
            elif (now - self._prestart_since).nanoseconds * 1e-9 > timeout_s:
                self.get_logger().warn(
                    f"persistent prestart drift ({drift_s:.3f}s)")
                self._enter_fallback("persistent prestart drift")
                self._prestart_since = None
            self._set_phase(IDLE)
            return (0.0, 0.0)

        # Past prestart guard => clear the latch.
        self._prestart_since = None

        if t_now < times[0]:
            i = 0
        elif t_now >= times[-1]:
            self._set_phase(DONE)
            return (0.0, 0.0)
        else:
            # times[i] <= t_now < times[i+1]
            i = bisect.bisect_right(times, t_now) - 1

        ci = min(i, len(self.traj_controls) - 1)
        vx, wz = self.traj_controls[ci]

        self._set_phase(DRIVE)
        return (sat(vx, AUTODRIVE_CONFIG.v_max_auto),
                sat(wz, AUTODRIVE_CONFIG.wz_max_auto))

    def _publish_corridor_marker(self, hdr) -> None:
        """Pub fwd+rev corridor rects as MarkerArray of translucent CUBEs.
        green=clear, red=blocked. Args: hdr -- scan-msg Header (reused).
        """
        stop_dist = AUTODRIVE_CONFIG.corridor.stop_dist_m
        halfwidth = AUTODRIVE_CONFIG.corridor.halfwidth_m

        def _tint(clear: bool, alpha: float) -> tuple:
            return (0.0, 1.0, 0.0, alpha) if clear else (1.0, 0.0, 0.0, alpha)

        mc = MarkersCreator(self)
        if AUTODRIVE_CONFIG.corridor.corridor_shape == CorridorShape.ELLIPSE:
            # Single ellipse (both dirs must be clear -> green).
            clear = self.fwd_clear and self.rev_clear
            mc.add_cylinder(
                0.0, 0.0, ns='autodrive', id=2,
                frame_id=hdr.frame_id, stamp=hdr.stamp,
                size=(2.0 * stop_dist, 2.0 * halfwidth, 0.01),
                color=_tint(clear, TRANSLUCENT))
        for mid, cx, clear in (
            (0,  0.5 * stop_dist, self.fwd_clear),
            (1, -0.5 * stop_dist, self.rev_clear),
        ):
            mc.add_cube(
                cx, 0.0, ns='autodrive', id=mid,
                frame_id=hdr.frame_id, stamp=hdr.stamp,
                size=(stop_dist, 2.0 * halfwidth, 0.01),
                color=_tint(clear, TRANSLUCENT))
        mc.publish(self.pubmarker)

    def _publish_goal_marker(self) -> None:
        """Pub current goal as a green ARROW in odom frame."""
        if self.goal is None:
            return
        mc = MarkersCreator(self)
        m = mc.add_arrow(
            self.goal.x(), self.goal.y(), self.goal.theta(),
            ns='autodrive_goal', id=0, frame_id='odom',
            shaft_len=0.3, shaft_dia=0.05, head_dia=0.05,
            color=(0.0, 1.0, 0.0, 0.8), frame_locked=True)
        self.pub_goal_marker.publish(m)


def main(args: list[str] | None = None) -> None:
    """Init ROS, spin AutoDriveNode on a MultiThreadedExecutor, clean up."""
    rclpy.init(args=args)
    node = AutoDriveNode('autodrive')

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
