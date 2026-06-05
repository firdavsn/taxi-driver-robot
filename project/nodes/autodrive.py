#!/usr/bin/env python3
"""
autodrive.py

ROS2 adapter for DriveController (project.lowlevel.controls). Owns subs/pubs
+ TF + marker/status publishing; all control logic lives in DriveController.

Node:         /autodrive
Subscribe:    /odom, /scan, /path, /raw_robot_detections,
              /goal_pose (disabled by default),
              /trajopt/{traj_states, traj_controls, qp_infeasible}
Publish:      /cmd_vel, /autodrive/{corridor_marker, hardstop_marker, goal_marker},
              /autodrive_status
TF Listen:    <any> -> odom (path/goal/detection frame conv)
"""
import traceback
from math import atan2, cos, sin, pi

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
from std_msgs.msg               import Bool, Float32, Float64MultiArray, Int32MultiArray, String
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config             import AUTODRIVE_CONFIG, CorridorShape, DETECTOR_CONFIG
from project.lowlevel.controls  import DriveController, wrap
from project.nodes.util         import MarkersCreator, TRANSLUCENT


# ---- Repulsion arc-arrow viz (RVIZ); display-only, not control ----
_REP_ARC_GAIN     = 8.0     # wz [rad/s] -> arc sweep [rad]
_REP_ARC_MAX_RAD  = 2.8     # sweep cap [rad]
_REP_ARC_RADIUS_M = 0.20    # arc radius [m] (just outside body)
_REP_ARC_Z        = 0.05    # lift off ground plane [m]
_REP_ARC_MIN_WZ   = 1e-3    # |wz| below -> clear marker
_REP_ARC_COLOR    = (1.0, 0.3, 0.3, 0.9)


class AutoDriveNode(Node):
    """ROS2 wrapper: /odom + /scan + /path -> DriveController -> /cmd_vel."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

        self.ctrl = DriveController(
            AUTODRIVE_CONFIG, DETECTOR_CONFIG, self.get_logger())

        # Last-good odom<- TFs kept across dropouts: transient lookup miss
        # must not reset waypt/det conv to identity.
        self._path_frame = 'map'
        self._dets_frame = 'map'
        self._tf_op = PlanarTransform.identity()
        self._tf_od = PlanarTransform.identity()

        # /scan off the 50Hz control thread.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        # TRANSIENT_LOCAL: late-joiner gets latched /path; pub side must match.
        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        self.pubcmd    = self.create_publisher(Twist,       'cmd_vel', 10)
        self.pubmarker = self.create_publisher(MarkerArray, 'autodrive/corridor_marker', 1)
        self.pub_hardstop_marker = self.create_publisher(MarkerArray, 'autodrive/hardstop_marker', 1)
        self.pub_goal_marker = self.create_publisher(Marker, 'autodrive/goal_marker', 1)
        self.pub_repulsion_marker = self.create_publisher(
            MarkerArray, 'autodrive/repulsion_marker', 1)
        self.pub_status  = self.create_publisher(
            Int32MultiArray, 'autodrive_status', 10)
        self.pub_strategy = self.create_publisher(
            String, 'autodrive/strategy', 10)

        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subpath = self.create_subscription(
            Path, 'path', self.cb_path, latched_qos,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scanplus', self.cb_scan, 1,
            callback_group=slowgroup)
        self.subdet  = self.create_subscription(
            PoseArray, 'raw_robot_detections', self.cb_robot_detections, 10,
            callback_group=slowgroup)
        self.create_subscription(
            String, 'brain/fsm_state', self.cb_brain_state, 10,
            callback_group=slowgroup)
        self.create_subscription(
            Float32, 'loc_error', self.cb_loc_error, 10,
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

        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info("AutoDrive running")
        self.get_logger().info(
            f"Strategy={AUTODRIVE_CONFIG.driving_strategy} "
            f"(fallback={AUTODRIVE_CONFIG.fallback_strategy}), "
            f"V_MAX={AUTODRIVE_CONFIG.v_max_auto:.2f} m/s, "
            f"WZ_MAX={AUTODRIVE_CONFIG.wz_max_auto:.2f} rad/s, "
            f"T_DRIVE={AUTODRIVE_CONFIG.t_drive_s:.2f} s")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Helpers -------------------------------------------------------

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _lookup_odom_from(self, frame: str) -> PlanarTransform | None:
        """odom <- frame; None on TF fail."""
        if frame == 'odom':
            return PlanarTransform.identity()
        try:
            tfmsg = self.tfBuffer.lookup_transform('odom', frame, Time())
        except tf2_ros.TransformException:
            return None
        return PlanarTransform.fromTransform(tfmsg.transform)

    # ---- Callbacks -----------------------------------------------------

    def cb_odom(self, msg: Odometry) -> None:
        """/odom -> ctrl.step -> /cmd_vel + status + goal marker."""
        pose = msg.pose.pose
        x = pose.position.x
        y = pose.position.y
        theta = wrap(2.0 * atan2(pose.orientation.z, pose.orientation.w))

        op = self._lookup_odom_from(self._path_frame)
        if op is not None:
            self._tf_op = op

        vx, wz = self.ctrl.step(self._now_s(), x, y, theta, self._tf_op)

        cmd = Twist()
        cmd.linear.x  = vx
        cmd.angular.z = wz
        self.pubcmd.publish(cmd)

        self._publish_status()
        self._publish_goal_marker()
        self._publish_repulsion_marker()

    def cb_path(self, msg: Path) -> None:
        """/path: empty => give-up (GAVE_UP); else load waypts into ctrl.

        Planner stamps frame_id as "map#N" -- the N is the planner's
        _pub_path_id, which we echo back via status. Falls back to legacy
        local +=1 if no '#' present.
        """
        frame_id_raw = msg.header.frame_id or 'map'
        frame, _, pid_str = frame_id_raw.partition('#')
        frame = frame or 'map'
        parsed_id: int | None = None
        if pid_str:
            try:
                pid = int(pid_str)
                if pid >= 0:
                    parsed_id = pid     # reject negative / malformed
            except ValueError:
                pass        # malformed suffix -> legacy +=1
        if not msg.poses:
            self.ctrl.giveup(path_id=parsed_id)
            self._publish_status()
            return
        self._path_frame = frame
        op = self._lookup_odom_from(self._path_frame)
        if op is not None:
            self._tf_op = op
        waypts = [PlanarTransform.fromPose(ps.pose) for ps in msg.poses]
        self.ctrl.set_path(waypts, self._tf_op, path_id=parsed_id)
        self._publish_status()

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan -> ctrl corridor update; pub marker."""
        r   = np.asarray(msg.ranges)
        phi = msg.angle_min + np.arange(r.size) * msg.angle_increment
        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        xL = r * np.cos(phi)
        yL = r * np.sin(phi)

        od = self._lookup_odom_from(self._dets_frame)
        if od is not None:
            self._tf_od = od

        self.ctrl.update_corridor(xL, yL, valid, self._now_s(), self._tf_od)
        self._publish_corridor_marker(msg.header)
        self._publish_hardstop_marker(msg.header)

    def cb_robot_detections(self, msg: PoseArray) -> None:
        """/raw_robot_detections: cache dets + frame in ctrl."""
        self._dets_frame = msg.header.frame_id or 'map'
        dets = [(p.position.x, p.position.y) for p in msg.poses]
        self.ctrl.set_robot_detections(dets, self._now_s())

    def cb_brain_state(self, msg: String) -> None:
        """brain/fsm_state: suppress wall repulsion while brain is in DETECT."""
        self.ctrl.set_brain_in_detect(msg.data == 'DETECT')

    def cb_loc_error(self, msg: Float32) -> None:
        """/loc_error -> ctrl loc-hold gate."""
        self.ctrl.set_loc_error(float(msg.data))

    def cb_goal(self, msg: PoseStamped) -> None:
        """/goal_pose (disabled): stash goal (conv to odom via TF)."""
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Goal has empty frame_id -- dropping")
            return
        op = self._lookup_odom_from(frame)
        if op is None:
            self.get_logger().warn("Goal frame -> odom TF unavailable -- dropping")
            return
        self.ctrl.set_goal(op * PlanarTransform.fromPose(msg.pose))
        self._publish_goal_marker()

    def cb_traj_states(self, msg: Path) -> None:
        """/trajopt/traj_states -> ctrl; discard stale path_id but always bump watchdog."""
        # Watchdog bumped before discard: cross-topic ordering can deliver
        # "map#N+1" trajs before /path "map#N+1" updates ctrl.path_id;
        # gating would starve the 1s timeout into fallback every replan.
        now_s = self._now_s()
        self.ctrl.refresh_traj_watchdog(now_s)
        frame_id_raw = msg.header.frame_id or 'map'
        _frame, _, pid_str = frame_id_raw.partition('#')
        if pid_str:
            try:
                pid = int(pid_str)
                if pid < 0:
                    return      # malformed (negative); discard
                if pid != self.ctrl.path_id:
                    return      # stale traj for prior path; ignore
            except ValueError:
                pass
        states = []
        for ps in msg.poses:
            t = ps.header.stamp.sec + ps.header.stamp.nanosec * 1e-9
            x = ps.pose.position.x
            y = ps.pose.position.y
            theta = 2.0 * atan2(ps.pose.orientation.z, ps.pose.orientation.w)
            states.append((t, x, y, theta))
        self.ctrl.set_traj_states(states, now_s)

    def cb_traj_controls(self, msg: Float64MultiArray) -> None:
        """/trajopt/traj_controls: parse [v0,w0,...] -> ctrl."""
        d = msg.data
        parsed = [(d[2 * i], d[2 * i + 1]) for i in range(len(d) // 2)]
        self.ctrl.set_traj_controls(parsed)

    def cb_qp_infeasible(self, msg: Bool) -> None:
        """/trajopt/qp_infeasible: forward flag to ctrl."""
        self.ctrl.set_qp_infeasible(bool(msg.data), self._now_s())

    # ---- Publishers ----------------------------------------------------

    def _publish_status(self) -> None:
        """/autodrive_status = [state_code, path_id]; /autodrive/strategy = active strategy str."""
        self.pub_status.publish(Int32MultiArray(
            data=[int(self.ctrl.status_code()), int(self.ctrl.path_id)]))
        self.pub_strategy.publish(String(data=self.ctrl.active_strategy))

    def _publish_goal_marker(self) -> None:
        """Goal as green ARROW in odom frame."""
        goal = self.ctrl.goal
        if goal is None:
            return
        mc = MarkersCreator(self)
        m = mc.add_arrow(
            goal.x(), goal.y(), goal.theta(),
            ns='autodrive_goal', id=0, frame_id='odom',
            shaft_len=0.3, shaft_dia=0.05, head_dia=0.05,
            color=(0.0, 1.0, 0.0, 0.8), frame_locked=True)
        self.pub_goal_marker.publish(m)

    def _publish_repulsion_marker(self) -> None:
        """Repulsion yaw bias (alpha_w*Fy) as a curved arc-arrow in base frame.

        Potential bias (vx-independent) so it shows at standstill; CCW=left turn.
        """
        _, Fy = self.ctrl.repulsion_force()
        wz = AUTODRIVE_CONFIG.repulsion.alpha_w * Fy
        if abs(wz) < _REP_ARC_MIN_WZ:
            self.pub_repulsion_marker.publish(
                MarkersCreator.delete_all(frame_id='base', ns='autodrive_repulsion'))
            return

        d = 1.0 if wz > 0.0 else -1.0           # CCW (left) / CW (right)
        s = min(abs(wz) * _REP_ARC_GAIN, _REP_ARC_MAX_RAD)
        r, z, N = _REP_ARC_RADIUS_M, _REP_ARC_Z, 24
        pts = [(r * cos(d * s * i / N), r * sin(d * s * i / N), z)
               for i in range(N + 1)]
        mc = MarkersCreator(self)
        mc.add_line_strip(pts, ns='autodrive_repulsion', id=0, frame_id='base',
                          width=0.015, color=_REP_ARC_COLOR)
        ae = d * s                              # head at swept end, tangent dir
        mc.add_arrow(r * cos(ae), r * sin(ae), ae + d * pi / 2,
                     ns='autodrive_repulsion', id=1, frame_id='base', z=z,
                     shaft_len=0.05, shaft_dia=0.012, head_dia=0.03,
                     color=_REP_ARC_COLOR)
        mc.publish(self.pub_repulsion_marker)

    def _publish_corridor_marker(self, hdr) -> None:
        """Fwd+rev corridor as MarkerArray; green=clear, red=blocked."""
        cfg = AUTODRIVE_CONFIG.corridor
        stop_dist = cfg.stop_dist_m
        halfwidth = cfg.halfwidth_m

        def _tint(clear: bool, alpha: float) -> tuple:
            return (0.0, 1.0, 0.0, alpha) if clear else (1.0, 0.0, 0.0, alpha)

        mc = MarkersCreator(self)
        if cfg.corridor_shape == CorridorShape.HOURGLASS:
            # Two filled trapezoids; waist (±w @ x=0) -> outer (±o @ x=±sd).
            w, o = cfg.waist_halfwidth_m, cfg.outer_halfwidth_m
            sd = stop_dist
            for mid, q, winding, clear in (
                (0, [(0.0, -w), (sd, -o), (sd, o), (0.0, w)],  1, self.ctrl.fwd_clear),
                (1, [(0.0, -w), (-sd, -o), (-sd, o), (0.0, w)], -1, self.ctrl.rev_clear),
            ):
                tris = [q[0], q[1], q[2], q[0], q[2], q[3]][::winding]  # quad -> 2 tris, winding from +z
                mc.add_triangle_list(
                    tris, ns='autodrive', id=mid,
                    frame_id=hdr.frame_id, stamp=hdr.stamp,
                    color=_tint(clear, TRANSLUCENT))
        else:
            if cfg.corridor_shape == CorridorShape.ELLIPSE:
                clear = self.ctrl.fwd_clear and self.ctrl.rev_clear
                mc.add_cylinder(
                    0.0, 0.0, ns='autodrive', id=2,
                    frame_id=hdr.frame_id, stamp=hdr.stamp,
                    size=(2.0 * stop_dist, 2.0 * halfwidth, 0.01),
                    color=_tint(clear, TRANSLUCENT))
            for mid, cx, clear in (
                (0,  0.5 * stop_dist, self.ctrl.fwd_clear),
                (1, -0.5 * stop_dist, self.ctrl.rev_clear),
            ):
                mc.add_cube(
                    cx, 0.0, ns='autodrive', id=mid,
                    frame_id=hdr.frame_id, stamp=hdr.stamp,
                    size=(stop_dist, 2.0 * halfwidth, 0.01),
                    color=_tint(clear, TRANSLUCENT))
        mc.publish(self.pubmarker)

    def _publish_hardstop_marker(self, hdr) -> None:
        """Hard-stop corridor outline as MarkerArray; white=clear, red=blocked."""
        cfg = AUTODRIVE_CONFIG.corridor
        slow = cfg.slow_start_m

        def _outline_color(clear: bool) -> tuple:
            return (1.0, 1.0, 1.0, 1.0) if clear else (1.0, 0.0, 0.0, 1.0)

        mc = MarkersCreator(self)
        if cfg.hard_stop_shape == CorridorShape.HOURGLASS:
            w, o = cfg.hard_stop_waist_halfwidth_m, cfg.hard_stop_outer_halfwidth_m
            for mid, pts, clear in (
                (0, [(0.0, -w), (slow, -o), (slow, o), (0.0, w), (0.0, -w)],   self.ctrl.fwd_clear),
                (1, [(0.0, -w), (-slow, -o), (-slow, o), (0.0, w), (0.0, -w)], self.ctrl.rev_clear),
            ):
                mc.add_line_strip(pts, ns='autodrive_hardstop', id=mid,
                                  frame_id=hdr.frame_id, stamp=hdr.stamp,
                                  color=_outline_color(clear), width=0.02)
        elif cfg.hard_stop_shape == CorridorShape.ELLIPSE:
            hw = cfg.hard_stop_halfwidth_m
            n = 32
            clear = self.ctrl.fwd_clear and self.ctrl.rev_clear
            pts = [(slow * cos(a), hw * sin(a)) for a in
                   [2 * pi * i / n for i in range(n + 1)]]
            mc.add_line_strip(pts, ns='autodrive_hardstop', id=0,
                              frame_id=hdr.frame_id, stamp=hdr.stamp,
                              color=_outline_color(clear), width=0.02)
        else:  # RECTANGLE
            hw = cfg.hard_stop_halfwidth_m
            for mid, sx, clear in (
                (0,  slow, self.ctrl.fwd_clear),
                (1, -slow, self.ctrl.rev_clear),
            ):
                pts = [(0.0, -hw), (sx, -hw), (sx, hw), (0.0, hw), (0.0, -hw)]
                mc.add_line_strip(pts, ns='autodrive_hardstop', id=mid,
                                  frame_id=hdr.frame_id, stamp=hdr.stamp,
                                  color=_outline_color(clear), width=0.02)
        mc.publish(self.pub_hardstop_marker)


def main(args: list[str] | None = None) -> None:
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
