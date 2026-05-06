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
import traceback

from math import pi, atan2, hypot

import numpy as np

import rclpy
import tf2_ros

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.executors            import MultiThreadedExecutor
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup

from geometry_msgs.msg          import Twist, PoseStamped
from nav_msgs.msg               import Odometry
from sensor_msgs.msg            import LaserScan
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import (
    DRIVING_STRATEGY,
    V_MAX_AUTO, WZ_MAX_AUTO,
    T_DRIVE,
    THETA_CLOSE, D_CLOSE, THETA_DONE,
    CORRIDOR_HALFWIDTH, CORRIDOR_STOP_DIST,
)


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
        assert DRIVING_STRATEGY in ("rotate_then_drive", "always_drive_cos_scale"), (
            f"DRIVING_STRATEGY '{DRIVING_STRATEGY}' not supported yet"
        )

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

        # Corridor clearance (from /scan). Default True until 1st scan.
        # Dir-aware: fwd rect gates vx>0, rev rect gates vx<0.
        self.fwd_clear = True
        self.rev_clear = True

        # Callback groups: fast for /odom & /goal_pose; slow for /scan.
        # /scan can be a few hundred pts; keep it off the 50Hz control thread.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        self.pubcmd    = self.create_publisher(Twist,       'cmd_vel', 10)
        self.pubmarker = self.create_publisher(MarkerArray, 'autodrive/corridor_marker', 1)
        self.pub_goal_marker = self.create_publisher(Marker, 'autodrive/goal_marker', 1)

        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subgoal = self.create_subscription(
            PoseStamped, 'goal_pose', self.cb_goal, 10,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)
            

        # TF listener (own thread) for goal-frame conversion.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info("AutoDrive running")
        self.get_logger().info(
            f"Strategy={DRIVING_STRATEGY}, V_MAX={V_MAX_AUTO:.2f} m/s, "
            f"WZ_MAX={WZ_MAX_AUTO:.2f} rad/s, T_DRIVE={T_DRIVE:.2f} s"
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
        return sat(theta_err / T_DRIVE, WZ_MAX_AUTO)

    def _compute_cmd_rotate_first(self, d: float, theta_err: float) -> tuple[float, float]:
        """Given distance and heading error to target, compute (vx, wz)."""
        if abs(theta_err) > THETA_CLOSE:
            self._set_phase(ROTATE)
            vx = 0.0
            wz = self._compute_cmd_w(theta_err)
        else:
            self._set_phase(DRIVE)
            vx = sat(d / T_DRIVE, V_MAX_AUTO)
            wz = self._compute_cmd_w(theta_err)
            
        return (vx, wz)

    def _compute_cmd_always_drive(self, d: float, theta_err: float) -> tuple[float, float]:
        """Given distance and heading error to target, compute (vx, wz)."""
        self._set_phase(DRIVE)
        vx = sat(d / T_DRIVE * np.cos(theta_err), V_MAX_AUTO)
        wz = self._compute_cmd_w(theta_err)
        
        return (vx, wz)

    def compute_cmd_vel(self) -> tuple[float, float]:
        """Pick (vx, wz) from (pose, goal).

        Returns: (vx, wz) -- body fwd/spin vel [m/s, rad/s]. Zero if no goal.
        """
        if self.goal is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        dx = self.goal.x() - self.x
        dy = self.goal.y() - self.y
        d  = hypot(dx, dy)
        

        if d > D_CLOSE:
            # Not at target position yet -- ROTATE or DRIVE.
            theta_target = atan2(dy, dx)
            theta_err    = wrap(theta_target - self.theta)
            
            if DRIVING_STRATEGY == "always_drive_cos_scale":
                vx, wz = self._compute_cmd_always_drive(d, theta_err)
            elif DRIVING_STRATEGY == "rotate_then_drive":
                vx, wz = self._compute_cmd_rotate_first(d, theta_err)
            else:
                raise ValueError(f"Unknown driving strategy: {DRIVING_STRATEGY}")

        else:
            # At target position -- final heading ALIGN (then DONE hold).
            theta_err = wrap(self.goal.theta() - self.theta)
            if abs(theta_err) > THETA_DONE:
                self._set_phase(ALIGN)
                vx = 0.0
                wz = self._compute_cmd_w(theta_err)
            else:
                self._set_phase(DONE)
                vx = 0.0
                wz = 0.0
        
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
        if vx > 0.0 and not self.fwd_clear:
            vx = 0.0
        elif vx < 0.0 and not self.rev_clear:
            vx = 0.0

        cmd = Twist()
        cmd.linear.x  = vx
        cmd.angular.z = wz
        self.pubcmd.publish(cmd)
        

    def cb_goal(self, msg: PoseStamped) -> None:
        """/goal_pose cb: stash goal (converted to odom frame via TF)."""
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Goal has empty frame_id -- dropping")
            return

        if frame == 'odom':
            self.goal = PlanarTransform.fromPose(msg.pose)
        else:
            # Latest transform (time=0) is enough.
            try:
                tfmsg = self.tfBuffer.lookup_transform(
                    'odom', frame, Time())
            except tf2_ros.TransformException as ex:
                self.get_logger().warn(
                    f"Goal frame '{frame}' -> 'odom' TF unavailable: {ex}"
                )
                return
            odom_from_frame = PlanarTransform.fromTransform(tfmsg.transform)
            goal_in_frame   = PlanarTransform.fromPose(msg.pose)
            self.goal       = odom_from_frame * goal_in_frame

        self.get_logger().info(
            f"New goal (given in '{frame}', stored in 'odom'): "
            f"x={self.goal.x():.3f} m, y={self.goal.y():.3f} m, "
            f"theta={self.goal.theta():.3f} rad"
        )

        self._publish_goal_marker()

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

        within_width = np.abs(yL) < CORRIDOR_HALFWIDTH
        fwd_hit = valid & within_width & (xL > 0.0) & (xL <  CORRIDOR_STOP_DIST)
        rev_hit = valid & within_width & (xL < 0.0) & (xL > -CORRIDOR_STOP_DIST)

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

    def _publish_corridor_marker(self, hdr) -> None:
        """Pub both corridor rects as a single MarkerArray of translucent CUBEs.

        fwd (id=0, +CORRIDOR_STOP_DIST/2): green if fwd_clear, red if blocked.
        rev (id=1, -CORRIDOR_STOP_DIST/2): green if rev_clear, red if blocked.

        Args: hdr -- std_msgs/Header from the scan msg (frame + stamp reused).
        """
        arr = MarkerArray()
        for mid, cx, clear in (
            (0,  0.5 * CORRIDOR_STOP_DIST, self.fwd_clear),
            (1, -0.5 * CORRIDOR_STOP_DIST, self.rev_clear),
        ):
            m = Marker()
            m.header = hdr
            m.ns = 'autodrive'
            m.id = mid
            m.type   = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x    = cx
            m.pose.orientation.w = 1.0
            m.scale.x = CORRIDOR_STOP_DIST
            m.scale.y = 2.0 * CORRIDOR_HALFWIDTH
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
