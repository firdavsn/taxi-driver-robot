#!/usr/bin/env python3
"""
autodrive.py

Autonomous driving ROS2 node. Local planner that drives the bot to a 2D
goal pose (from RViz "2D Goal Pose"), with a final heading alignment.
Publishes /cmd_vel at the /odom rate (one Twist per /odom msg)

Node:         /autodrive
Subscribe:    /odom                          nav_msgs/Odometry
              /goal_pose                     geometry_msgs/PoseStamped   (RViz 2D Goal Pose)
              /scan                          sensor_msgs/LaserScan
              /path                          nav_msgs/Path                 (Sequence of Goal Poses from planner_node)
Publish:      /cmd_vel                       geometry_msgs/Twist
              /autodrive/corridor_marker     visualization_msgs/MarkerArray  (fwd+rev rects)
              /autodrive/goal_marker         visualization_msgs/Marker       (goal arrow)
TF Listen:    <any_frame> -> odom                                         (goal-frame conv)

Control law follows Driving.pdf:
  ROTATE: spin in place until |theta_err to target pos| < THETA_CLOSE.
  DRIVE:  vx = sat(d/T_drive, V_MAX); wz = sat(theta_err/T_drive, WZ_MAX).
  ALIGN: at target pos -- spin to match goal heading.
  DONE:   hold zero.

Corridor: dir-aware lidar gate. Two rects in lidar frame --
fwd (0 < xL < CORRIDOR_STOP_DIST) and rev (-CORRIDOR_STOP_DIST < xL < 0),
both |yL| < CORRIDOR_HALFWIDTH. cb_odom zeros vx in the cmded dir if
that dir's rect is obstructed (spin always allowed). 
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

from geometry_msgs.msg          import Twist, PoseStamped
from nav_msgs.msg               import Odometry, Path
from sensor_msgs.msg            import LaserScan
from std_msgs.msg               import Bool, Float64MultiArray
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import AUTODRIVE_CONFIG


# Phase tags (str so they log nicely).
IDLE, ROTATE, DRIVE, ALIGN, DONE = 'IDLE', 'ROTATE', 'DRIVE', 'ALIGN', 'DONE'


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

        # Sanity-check the strategy knob (see config.py).
        assert AUTODRIVE_CONFIG.driving_strategy in (
            "rotate_then_drive", "always_drive_cos_scale", "trajopt"
        ), f"driving_strategy '{AUTODRIVE_CONFIG.driving_strategy}' not supported yet"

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

        # Trajopt time-stamped trajectory (used when DRIVING_STRATEGY == 'trajopt').
        # traj_states: [(t_abs_s, x, y, theta), ...] N+1 entries
        # traj_controls: [(v, w), ...] N entries  (feedforward from MPC)
        self.traj_states:   list | None = None
        self.traj_controls: list | None = None
        self.qp_infeasible: bool = False # Whether the trajopt failed (if True, fallback on rotate_then_drive)
        # Watchdog: last time a /trajopt/traj_states msg arrived.
        self._traj_last_t: Time | None = None
        # Latched warn so timeout-trip log fires at most once per outage.
        self._traj_timeout_warned: bool = False

        # Corridor clearance (from /scan). Default True until 1st scan.
        # Dir-aware: fwd rect gates vx>0, rev rect gates vx<0.
        self.fwd_clear = True
        self.rev_clear = True

        # Path-blocked state. blocked_since records the first /odom tick
        # where the active-direction corridor gate suppressed a non-zero
        # vx_des. /path_blocked = True iff the block has persisted
        # continuously > STUCK_DEBOUNCE_S (multi-cycle debounce avoids
        # spurious replans on momentary lidar noise).
        self.blocked_since: Time | None = None
        self.path_blocked: bool = False

        # Callback groups: fast for /odom & /goal_pose; slow for /scan.
        # /scan can be a few hundred pts; keep it off the 50Hz control thread.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        self.pubcmd    = self.create_publisher(Twist,       'cmd_vel', 10)
        self.pubmarker = self.create_publisher(MarkerArray, 'autodrive/corridor_marker', 1)
        self.pub_goal_marker = self.create_publisher(Marker, 'autodrive/goal_marker', 1)
        self.pub_blocked = self.create_publisher(Bool,      'path_blocked', 1)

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
            Path, 'path', self.cb_path, 1,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)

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
            f"Strategy={AUTODRIVE_CONFIG.driving_strategy}, "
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

    def _compute_cmd_w(self, theta_err: float) -> float:
        """Compute angular velocity command to get to goal based on heading error."""
        return sat(theta_err / AUTODRIVE_CONFIG.t_drive_s, AUTODRIVE_CONFIG.wz_max_auto)

    def _compute_cmd_rotate_first(self, d: float, theta_err: float) -> tuple[float, float]:
        """Given distance and heading error to target, compute (vx, wz)."""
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
        """Given distance and heading error to target, compute (vx, wz)."""
        self._set_phase(DRIVE)
        vx = sat(d / AUTODRIVE_CONFIG.t_drive_s * np.cos(theta_err),
                 AUTODRIVE_CONFIG.v_max_auto)
        wz = self._compute_cmd_w(theta_err)
        return (vx, wz)

    def compute_cmd_vel(self) -> tuple[float, float]:
        """Pick (vx, wz) from (pose, goal).

        Returns: (vx, wz) -- body fwd/spin vel [m/s, rad/s]. Zero if no goal.
        """
        if AUTODRIVE_CONFIG.driving_strategy == 'trajopt' and not self.qp_infeasible:
            return self._compute_cmd_trajopt()

        if self.goal is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        dx = self.goal.x() - self.x
        dy = self.goal.y() - self.y
        d  = hypot(dx, dy)

        # Looser arrival tol on intermediate waypoints so the bot rolls
        # through corners; tight tol on the final goal.
        d_arrive = (AUTODRIVE_CONFIG.d_close_waypoint_m
                    if self.path else AUTODRIVE_CONFIG.d_close_m)

        if d > d_arrive:
            # Not at target position yet -- ROTATE or DRIVE.
            theta_target = atan2(dy, dx)
            theta_err    = wrap(theta_target - self.theta)

            if AUTODRIVE_CONFIG.driving_strategy == "always_drive_cos_scale":
                vx, wz = self._compute_cmd_always_drive(d, theta_err)
            else:  # rotate_then_drive, or trajopt falling back on QP infeasibility
                vx, wz = self._compute_cmd_rotate_first(d, theta_err)

        else:
            # At target position. cos_scale skips intermediate ALIGN: the
            # whole point of cos_scale is to roll smoothly through corners
            # via its theta_err feedback (cos<0 -> reverse J-turn). ALIGN
            # at every waypoint kills that. rotate_then_drive keeps ALIGN
            # since explicit pre-rotation matches its philosophy.
            # Final waypoint always ALIGNs to the user-clicked goal heading.
            if AUTODRIVE_CONFIG.driving_strategy == "always_drive_cos_scale" and self.path:
                self._pop_path()
                vx, wz = 0.0, 0.0
            else:
                theta_err = wrap(self.goal.theta() - self.theta)
                if abs(theta_err) > AUTODRIVE_CONFIG.theta_done:
                    self._set_phase(ALIGN)
                    vx = 0.0
                    wz = self._compute_cmd_w(theta_err)
                elif self.path:
                    # Heading aligned -- advance to next.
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

        # /path_blocked = True iff gate has been suppressing a non-zero
        # vx_des continuously > stuck_debounce_s. Planner subscribes and
        # owns the replan trigger.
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
                f"[path_blocked] {self.path_blocked} -> {new_blocked}")
            self.path_blocked = new_blocked
        self.pub_blocked.publish(Bool(data=self.path_blocked))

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

        self.get_logger().info(
            f"New goal (given in '{frame}', stored in 'odom'): "
            f"x={self.goal.x():.3f} m, y={self.goal.y():.3f} m, "
            f"theta={self.goal.theta():.3f} rad"
        )

        self._publish_goal_marker()

    def _conv_to_odom(self, pt: PlanarTransform, frame: str) -> PlanarTransform | None:
        """Convert a PlanarTransform pt in frame to odom frame via TF.

        Args:
            pt -- PlanarTransform in the given frame.
            frame -- The TF frame of the input pt (e.g., 'map').
        Returns:
            The input pt converted to odom frame, or None if the TF is unavailable.
        """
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
        """Advance to the next waypoint in self.path, if any.

        Pops the next waypoint, converts it from self.path_frame to odom,
        and stores it as self.goal. If the conversion fails (TF unavailable)
        the popping is skipped. If the path is
        empty, clears the goal and enters DONE.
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
        """/path cb: load waypoints from planner_node and start on the first.

        Waypoints are stored in their original frame (msg.header.frame_id)
        and converted to odom lazily as each one is popped, so a moving
        map->odom transform is reflected in real time.
        """
        if not msg.poses:
            self.get_logger().warn("Received empty path -- ignoring")
            return

        frame = msg.header.frame_id or 'map'
        self.path_frame = frame
        self.path.clear()
        for pose_stamped in msg.poses:
            self.path.append(PlanarTransform.fromPose(pose_stamped.pose))

        self.get_logger().info(
            f"Received path with {len(self.path)} waypoint(s) in '{frame}'"
        )
        self._pop_path()

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: update fwd/rev corridor flags; pub active-dir marker.

        Rects in lidar frame (both |yL| < CORRIDOR_HALFWIDTH):
            fwd:  0 < xL < CORRIDOR_STOP_DIST
            rev: -CORRIDOR_STOP_DIST < xL < 0
        Vectorized w/ numpy; valid mask filters nan/inf and out-of-range samples
        (angle_increment may be negative after rplidarfix -- arange handles it).
        """
        r   = np.asarray(msg.ranges)
        phi = msg.angle_min + np.arange(r.size) * msg.angle_increment

        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        xL    = r * np.cos(phi)
        yL    = r * np.sin(phi)

        within_width = np.abs(yL) < AUTODRIVE_CONFIG.corridor.halfwidth_m
        fwd_hit = valid & within_width & (xL > 0.0) & (xL <  AUTODRIVE_CONFIG.corridor.stop_dist_m)
        rev_hit = valid & within_width & (xL < 0.0) & (xL > -AUTODRIVE_CONFIG.corridor.stop_dist_m)

        fwd_prev, rev_prev = self.fwd_clear, self.rev_clear
        self.fwd_clear = not bool(fwd_hit.any())
        self.rev_clear = not bool(rev_hit.any())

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
        """/trajopt/traj_states cb: store time-stamped MPC reference states.

        Each PoseStamped.header.stamp is the absolute ROS time of that step.
        Refreshes the watchdog timer used in _compute_cmd_trajopt.
        """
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
        """/trajopt/traj_controls cb: store MPC feedforward controls.

        Data is interleaved [v0, w0, v1, w1, ..., v_{N-1}, w_{N-1}].
        If self.traj_states is set, controls must be one shorter (N vs N+1);
        a mismatch indicates topic skew so we drop the controls msg rather
        than overwriting good state data with stale controls.
        """
        d = msg.data
        parsed = [(d[2 * i], d[2 * i + 1]) for i in range(len(d) // 2)]
        if self.traj_states is not None and len(parsed) != len(self.traj_states) - 1:
            self.get_logger().warn(
                f"traj_controls len={len(parsed)} != traj_states-1="
                f"{len(self.traj_states) - 1}; ignoring this msg")
            return
        self.traj_controls = parsed

    def cb_qp_infeasible(self, msg: Bool) -> None:
        """/trajopt/qp_infeasible cb: switch to rotate_then_drive when QP fails."""
        if msg.data and not self.qp_infeasible:
            self.get_logger().warn("QP infeasible -- switching to rotate_then_drive fallback")
            self.traj_states = None
            self.traj_controls = None
        elif not msg.data and self.qp_infeasible:
            self.get_logger().info("QP feasible again -- resuming trajopt tracking")
        # A False msg is a sign the trajopt node is alive; refresh watchdog
        # so the timeout path doesn't trip while the solver is healthy.
        if not msg.data:
            self._traj_last_t = self.get_clock().now()
            self._traj_timeout_warned = False
        self.qp_infeasible = msg.data

    def _compute_cmd_trajopt(self) -> tuple[float, float]:
        """Trajopt tracking: temporal interpolation over the MPC trajectory.

        bisects times[] for the bracketing index, then applies the
        feedforward control for that interval. Several guard rails:
          * /trajopt/traj_states silence > TRAJOPT_TIMEOUT_S -- trip
            self.qp_infeasible so the next tick falls through to
            rotate_then_drive.
          * times[0] older than TRAJOPT_MAX_TRAJ_AGE_S -- bail to IDLE.
          * t_now noticeably before times[0] -- emit zero (clock drift).
        Also keeps self.goal current via _pop_path() so a fallback to
        rotate_then_drive uses the right waypoint.
        Returns (0, 0) when no valid trajectory is available.
        """
        # Watchdog: trajopt node silent for too long => fallback.
        now = self.get_clock().now()
        timeout_s = AUTODRIVE_CONFIG.trajopt_consumer.timeout_s
        if (self._traj_last_t is None
                or (now - self._traj_last_t).nanoseconds * 1e-9 > timeout_s):
            if not self._traj_timeout_warned:
                self.get_logger().warn(
                    f"No /trajopt/traj_states for >{timeout_s:.1f}s; "
                    "falling back to rotate_then_drive")
                self._traj_timeout_warned = True
            # One-shot trip: next compute_cmd_vel call routes around trajopt.
            self.qp_infeasible = True
            return (0.0, 0.0)

        # Keep self.goal in sync w/ bot progress so the fallback path's
        # rotate_then_drive controller uses a current waypoint, not a stale
        # one left behind when trajopt was driving.
        while (self.path and self.goal is not None and
               hypot(self.goal.x() - self.x, self.goal.y() - self.y)
               <= AUTODRIVE_CONFIG.d_close_waypoint_m):
            self._pop_path()  # may set self.goal = None when path runs out
            if self.goal is None:
                break

        if self.traj_states is None or self.traj_controls is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        t_now = now.nanoseconds * 1e-9
        times = [s[0] for s in self.traj_states]

        # Bail if entire traj is too old (e.g. trajopt hung mid-publish).
        max_age_s = AUTODRIVE_CONFIG.trajopt_consumer.max_traj_age_s
        if t_now - times[0] > max_age_s:
            self.get_logger().warn(
                f"trajopt traj stale: age={t_now - times[0]:.2f}s "
                f"> {max_age_s:.2f}s; holding zero",
                throttle_duration_sec=1.0)
            self._set_phase(IDLE)
            return (0.0, 0.0)

        if times[0] - t_now > AUTODRIVE_CONFIG.trajopt_consumer.prestart_tol_s:
            # Clock drift: traj is too far in the future to be meaningful.
            return (0.0, 0.0)

        if t_now < times[0]:
            # Pre-start (within tolerance): apply first control.
            i = 0
        elif t_now >= times[-1]:
            # Trajectory has expired; hold zero and signal done.
            self._set_phase(DONE)
            return (0.0, 0.0)
        else:
            # bisect_right gives idx s.t. times[i] <= t_now < times[i+1].
            i = bisect.bisect_right(times, t_now) - 1

        # Feedforward control for this interval (clamped to last valid step).
        ci = min(i, len(self.traj_controls) - 1)
        vx, wz = self.traj_controls[ci]

        self._set_phase(DRIVE)
        return (sat(vx, AUTODRIVE_CONFIG.v_max_auto),
                sat(wz, AUTODRIVE_CONFIG.wz_max_auto))

    def _publish_corridor_marker(self, hdr) -> None:
        """Pub both corridor rects as a single MarkerArray of translucent CUBEs.

        fwd (id=0, +stop_dist/2): green if fwd_clear, red if blocked.
        rev (id=1, -stop_dist/2): green if rev_clear, red if blocked.

        Args: hdr -- std_msgs/Header from the scan msg (frame + stamp reused).
        """
        stop_dist = AUTODRIVE_CONFIG.corridor.stop_dist_m
        halfwidth = AUTODRIVE_CONFIG.corridor.halfwidth_m
        arr = MarkerArray()
        for mid, cx, clear in (
            (0,  0.5 * stop_dist, self.fwd_clear),
            (1, -0.5 * stop_dist, self.rev_clear),
        ):
            m = Marker()
            m.header = hdr
            m.ns = 'autodrive'
            m.id = mid
            m.type   = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x    = cx
            m.pose.orientation.w = 1.0
            m.scale.x = stop_dist
            m.scale.y = 2.0 * halfwidth
            m.scale.z = 0.01
            m.color.r = 0.0 if clear else 1.0
            m.color.g = 1.0 if clear else 0.0
            m.color.b = 0.0
            m.color.a = 0.3
            arr.markers.append(m)
        self.pubmarker.publish(arr)

    def _publish_goal_marker(self) -> None:
        """Publish an arrow marker representing the current goal in the odom frame."""
        if self.goal is None:
            return

        m = Marker()
        m.header.frame_id = 'odom'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'autodrive_goal'
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.frame_locked = True

        # Position
        m.pose.position.x = self.goal.x()
        m.pose.position.y = self.goal.y()
        m.pose.position.z = 0.0

        # Orientation (convert 2D yaw to 3D quaternion)
        theta = self.goal.theta()
        m.pose.orientation.x = 0.0
        m.pose.orientation.y = 0.0
        m.pose.orientation.z = np.sin(theta / 2.0)
        m.pose.orientation.w = np.cos(theta / 2.0)

        # Scale (length, width, height)
        m.scale.x = 0.3  # Shaft length
        m.scale.y = 0.05 # Shaft diameter
        m.scale.z = 0.05 # Head diameter

        # Color (Green)
        m.color.r = 0.0
        m.color.g = 1.0
        m.color.b = 0.0
        m.color.a = 0.8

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
