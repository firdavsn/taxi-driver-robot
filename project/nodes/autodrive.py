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
  ROTATE: spin until |theta_err| < theta_close.
  DRIVE:  vx = sat(d/t_drive, v_max); wz = sat(theta_err/t_drive, wz_max).
  ALIGN:  spin to goal heading.
  DONE:   hold zero.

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
# empty /path (cancel cmd); terminal until next non-empty /path.
IDLE, ROTATE, DRIVE, ALIGN, DONE, GAVE_UP = (
    'IDLE', 'ROTATE', 'DRIVE', 'ALIGN', 'DONE', 'GAVE_UP')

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
        self.qp_infeasible: bool = False     # raw last-Bool latch
        self._in_fallback: bool = False      # running fallback strategy
        self._fallback_exit_in: int = 0      # waypts to exit; 0=not armed
        self._fallback_rearm_count: int = 0  # sticky at MAX_FALLBACK_REARMS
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

    # Max rearms before sticky (avoids forever-fallback on Bool flap w/o
    # fresh traj_states).
    MAX_FALLBACK_REARMS: int = 3

    def _enter_fallback(self, reason: str) -> None:
        """Activate fallback. Idempotent: re-entry cancels armed exit.

        Sole site setting _in_fallback=True (Bool T edge / watchdog /
        prestart drift funnel here). First entry snaps self.goal to closest
        path waypt so we drive fwd, not back to the failed MPC start.
        """
        if self._in_fallback:
            if self._fallback_exit_in > 0:
                self._fallback_exit_in = 0
                self.get_logger().info(
                    f"[fallback] {reason}: cancel pending exit")
            return
        self._in_fallback = True
        self._fallback_exit_in = 0
        self._fallback_rearm_count = 0
        self._snap_to_closest_waypoint()
        self.get_logger().warn(
            f"[fallback] entered ({reason}) -> {AUTODRIVE_CONFIG.fallback_strategy}")

    def _snap_to_closest_waypoint(self) -> None:
        """Snap self.goal to closest waypt in (goal + path) to bot pose.

        Why: in trajopt mode, MPC tracks a smooth curve that can glide past
        path waypts w/o coming within d_close_waypoint_m, so the proximity-
        based sync in _compute_cmd_trajopt never advances self.goal. On
        fallback entry, self.goal would still point at the waypt where the
        failed MPC traj started -- potentially far behind. Snap forward so
        the fallback strategy drives toward the right waypt.

        Pops self.path directly (not via _pop_path) so fallback recovery
        counter isn't disturbed.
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

    def _exit_fallback(self, reason: str) -> None:
        """Clear fallback state -> dispatcher resumes trajopt next tick.
        Leaves qp_infeasible (raw Bool latch, owned by cb_qp_infeasible).
        """
        # TODO: signal trajopt to invalidate warm start (x_nom, u_nom) on
        # exit -- stuck warm start can immediately re-trip qp_infeasible.
        if not self._in_fallback:
            return
        self._in_fallback = False
        self._fallback_exit_in = 0
        self._fallback_rearm_count = 0
        self._prestart_since = None
        self.get_logger().info(f"[fallback] exited ({reason}) -- resuming trajopt")

    def _trajopt_healthy(self) -> tuple[bool, str]:
        """(healthy, reason). Healthy iff !qp_infeasible AND traj_states fresh.

        traj_states != None is load-bearing: trajopt pubs Bool(False) BEFORE
        traj_states (trajopt.py:307 vs :309), so cb_qp_infeasible can land
        first w/ traj_states still None from fallback entry.
        """
        if self.qp_infeasible:
            return False, "QP still infeasible"
        if self.traj_states is None:
            return False, "no traj_states since fallback entered"
        if self._traj_last_t is None:
            return False, "no _traj_last_t"
        age_s = (self.get_clock().now() - self._traj_last_t).nanoseconds * 1e-9
        if age_s >= AUTODRIVE_CONFIG.trajopt_consumer.timeout_s:
            return False, f"traj age {age_s:.2f}s >= timeout"
        return True, "ok"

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

    def compute_cmd_vel(self) -> tuple[float, float]:
        """Pick (vx, wz) from (pose, goal). Zero if no goal."""
        # DONE/GAVE_UP are terminal -- hold zero until next /path. Without
        # this, odom drift past d_close_m flips phase back to DRIVE
        # spontaneously (goals7 §1: "never freeze" / steady status reporting).
        if self.phase in (DONE, GAVE_UP):
            return (0.0, 0.0)

        if (AUTODRIVE_CONFIG.driving_strategy == 'trajopt'
                and not self._in_fallback):
            return self._compute_cmd_trajopt()

        if self.goal is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        # While in fallback, swap in the configured fallback strategy.
        active_strategy = (
            AUTODRIVE_CONFIG.fallback_strategy
            if (AUTODRIVE_CONFIG.driving_strategy == 'trajopt'
                and self._in_fallback)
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

        # Corridor gate (dir-aware): zero vx if the cmded-dir rect is blocked.
        # Spin always allowed. Needed because always_drive_cos_scale can cmd
        # vx<0 when cos(theta_err)<0 (goal behind bot).
        gate_blocked = False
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

        # Fresh goal -> drop any in-progress fallback so trajopt gets first shot.
        self._exit_fallback("new goal_pose")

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

        While in fallback, decrements the recovery counter on each successful
        pop; on counter==0, only exits fallback if trajopt looks healthy
        (fresh /trajopt msgs + non-empty traj_states). Otherwise resets the
        counter and keeps falling back -- prevents the kill-loop where exit
        is immediately undone by the watchdog when trajopt is stuck-failing.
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

            # Exit-debounce: counter ticks down on pop. On 0: exit if healthy,
            # else rearm up to MAX_FALLBACK_REARMS before sticky.
            if self._in_fallback and self._fallback_exit_in > 0:
                self._fallback_exit_in -= 1
                if self._fallback_exit_in == 0:
                    healthy, reason = self._trajopt_healthy()
                    if healthy:
                        self._exit_fallback("recovery debounce complete")
                    else:
                        self._fallback_rearm_count += 1
                        if self._fallback_rearm_count >= self.MAX_FALLBACK_REARMS:
                            self.get_logger().warn(
                                f"[fallback] giving up trajopt resume after "
                                f"{self.MAX_FALLBACK_REARMS} rearms ({reason}); "
                                f"sticky until next /path or /goal_pose")
                        else:
                            self._fallback_exit_in = (
                                AUTODRIVE_CONFIG.trajopt_consumer
                                .fallback_recovery_waypoints)
                            self.get_logger().info(
                                f"[fallback] exit deferred ({reason}); rearmed "
                                f"for {self._fallback_exit_in} waypt(s) "
                                f"[{self._fallback_rearm_count}/"
                                f"{self.MAX_FALLBACK_REARMS}]")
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

        # Fresh path -> drop any in-progress fallback so trajopt gets first shot.
        self._exit_fallback("new path")

        self.get_logger().info(
            f"Received path with {len(self.path)} waypoint(s) in '{frame}' "
            f"(path_id={self.local_path_id})"
        )
        self._pop_path()
        self._publish_status()

    def _check_collision_corridor(self, xL, yL, valid) -> bool:
        """Check if any points in the lidar scan are within the collision corridor."""
        within_width = np.abs(yL) < AUTODRIVE_CONFIG.corridor.halfwidth_m

        if AUTODRIVE_CONFIG.corridor.corridor_shape == CorridorShape.ELLIPSE:
            # For an elliptical corridor, also check if points are within the ellipse defined by (xL/stop_dist)^2 + (yL/halfwidth)^2 < 1
            stop_dist = AUTODRIVE_CONFIG.corridor.stop_dist_m
            halfwidth = AUTODRIVE_CONFIG.corridor.halfwidth_m
            within_ellipse = (xL / stop_dist) ** 2 + (yL / halfwidth) ** 2 < 1
            fwd_hit = valid & within_ellipse & (xL > 0.0)
            rev_hit = valid & within_ellipse & (xL < 0.0)
        else: # Default rectangular corridor
            fwd_hit = valid & within_width & (xL > 0.0) & (xL <  AUTODRIVE_CONFIG.corridor.stop_dist_m)
            rev_hit = valid & within_width & (xL < 0.0) & (xL > -AUTODRIVE_CONFIG.corridor.stop_dist_m)

        fwd_clear = not bool(fwd_hit.any())
        rev_clear = not bool(rev_hit.any())

        return fwd_clear, rev_clear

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
        scan_fwd, scan_rev = self._check_collision_corridor(xL, yL, valid)
        # AND in /robot_detections gate: catches the other bot's chassis when
        # raw scan sees only the (narrow) tower outside the corridor.
        det_fwd, det_rev = self._check_robot_corridor()
        self.fwd_clear = scan_fwd and det_fwd
        self.rev_clear = scan_rev and det_rev
        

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
        """Track QP state + manage fallback w/ exit debounce.

        Either polarity refreshes _traj_last_t (solver-alive watchdog).
        Edges:
          T edge:    null traj cache + _enter_fallback.
          T sticky:  _enter_fallback (cancels armed exit).
          F edge & in fallback: arm exit countdown (_pop_path expires it).
          F otherwise: no-op.
        """
        self._traj_last_t = self.get_clock().now()
        self._traj_timeout_warned = False

        raw = bool(msg.data)
        was_infeasible = self.qp_infeasible
        self.qp_infeasible = raw

        if raw and not was_infeasible:
            self.traj_states = None
            self.traj_controls = None
            self._enter_fallback("QP infeasible")
        elif raw and self._in_fallback:
            self._enter_fallback("QP failed again")
        elif (not raw) and was_infeasible and self._in_fallback:
            if self._fallback_exit_in == 0:
                self._fallback_exit_in = (
                    AUTODRIVE_CONFIG.trajopt_consumer.fallback_recovery_waypoints)
                self.get_logger().info(
                    f"[fallback] QP feasible -- exit in "
                    f"{self._fallback_exit_in} waypt(s)")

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
