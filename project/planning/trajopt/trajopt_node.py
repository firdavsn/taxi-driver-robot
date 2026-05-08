"""
trajopt_node.py

Offboard trajectory optimization node. Runs on the laptop at TRAJOPT_HZ (10 Hz).
Receives the global path and odometry, solves a finite-horizon SQP/QP problem
over a receding N-step horizon, and publishes a time-stamped trajectory for
autodrive to track.

Node:         /trajopt_node
Subscribe:    /odom                  nav_msgs/Odometry          (body velocities)
              /pose_estimate         geometry_msgs/PoseStamped  (map-frame pose)
              /path                  nav_msgs/Path              (global waypoints from planner)
              /map                   nav_msgs/OccupancyGrid     (TRANSIENT_LOCAL)
Publish:      /trajopt/traj_states   nav_msgs/Path
                  N+1 states; poses[k].header.stamp = t_gen + k*TRAJOPT_DT
              /trajopt/traj_controls std_msgs/Float64MultiArray
                  N controls interleaved: [v0, w0, v1, w1, ..., v_{N-1}, w_{N-1}]
              /trajopt/markers       visualization_msgs/MarkerArray  (RViz debug)
              /trajopt/qp_infeasible std_msgs/Bool  (True when QP is infeasible)
TF Listen:    map -> <path_frame>    (waypoint frame conversion)
"""
import traceback
from collections import deque
from math import atan2, cos, hypot, pi, sin

import numpy as np

import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time

from geometry_msgs.msg import Point, PoseStamped, Quaternion, Vector3
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import Float64MultiArray, Bool, MultiArrayDimension
from visualization_msgs.msg import Marker, MarkerArray

from shared169.planartransform import PlanarTransform

from project.planning.world import OccupancyGridWorld
from project.planning.trajopt.trajopt_solver import robot_kinematics, solve_sqp
from project.config import TRAJOPT_CONFIG, AUTODRIVE_CONFIG, PLANNER_CONFIG


def _wrap(a: float) -> float:
    return a - 2 * pi * round(a / (2 * pi))


def _sat(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


def _dummy_rollout(
        x_init: np.ndarray,
        waypoints: list,
        N: int,
        dt: float,
        v_max: float,
        wz_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a kinematically feasible reference trajectory via P-controller rollout.

    Simulates a proportional controller driving toward the nearest active waypoint
    for N steps using the exact sinc kinematics.  The result feeds the QP cost
    as x_ref_traj and serves as the initial nominal for SQP linearization.

    Args:
        x_init:    (3,) initial state [px, py, theta]
        waypoints: list of (x, y, theta) tuples in map frame
        N, dt:     horizon length and timestep
        v_max, wz_max: velocity caps [m/s, rad/s]
    Returns:
        x_refs: (N+1, 3) reference states
        u_refs: (N, 2)   reference controls
    """
    x = np.array(x_init, dtype=float)
    x_refs = np.zeros((N + 1, 3))
    u_refs = np.zeros((N, 2))
    x_refs[0] = x
    wi = 0

    d_accept = TRAJOPT_CONFIG.trajopt.d_accept_m
    t_drive = AUTODRIVE_CONFIG.t_drive_s
    for k in range(N):
        if wi < len(waypoints):
            wx, wy, _ = waypoints[wi]
            dx, dy = wx - x[0], wy - x[1]
            d = hypot(dx, dy)
            # Advance waypoint index while inside acceptance radius. Loop
            # (not single bump) so clustered waypoints can be skipped per step.
            while d < d_accept and wi + 1 < len(waypoints):
                wi += 1
                wx, wy, _ = waypoints[wi]
                dx, dy = wx - x[0], wy - x[1]
                d = hypot(dx, dy)
            th_tgt = atan2(dy, dx)
            v  = _sat(d / t_drive, v_max)
            wz = _sat(_wrap(th_tgt - x[2]) / t_drive, wz_max)
        else:
            v = wz = 0.0

        u_refs[k] = [v, wz]
        x = robot_kinematics(x, np.array([v, wz]), dt)
        x_refs[k + 1] = x

    return x_refs, u_refs


class TrajoptNode(Node):
    """Offboard MPC node: /path + /odom + /map  ->  /trajopt/traj_{states,controls}."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

        # Map-frame pose (from /pose_estimate)
        self.x: float = 0.0
        self.y: float = 0.0
        self.theta: float = 0.0
        self.pose_received: bool = False

        # Body-frame velocities for delay compensation (from /odom)
        self.v_cur: float = 0.0
        self.w_cur: float = 0.0

        # Global path waypoints (x, y, theta) in map frame
        self.waypoints: deque[tuple[float, float, float]] = deque()

        # EDT world built from /map
        self.world: OccupancyGridWorld | None = None

        # Warm-start nominal trajectory from previous solve
        self.x_nom: np.ndarray | None = None
        self.u_nom: np.ndarray | None = None

        # Whether we have already warned that obstacle constraints are off.
        self._warned_no_world: bool = False

        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        # Publishers
        self.pub_states   = self.create_publisher(
            Path,               'trajopt/traj_states',   1)
        self.pub_controls = self.create_publisher(
            Float64MultiArray,  'trajopt/traj_controls', 1)
        self.pub_markers  = self.create_publisher(
            MarkerArray,        'trajopt/markers',        1)
        self.pub_qp_infeasible = self.create_publisher(
            Bool,               'trajopt/qp_infeasible',  1)

        # Subscriptions
        self.create_subscription(OccupancyGrid, 'map',           self.cb_map,   latched_qos)
        self.create_subscription(Odometry,      'odom',          self.cb_odom,  10)
        self.create_subscription(PoseStamped,   'pose_estimate', self.cb_pose,  10)
        self.create_subscription(Path,          'path',          self.cb_path,  1)

        # TF for waypoint frame conversion
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        # MPC solve timer
        self.create_timer(1.0 / TRAJOPT_CONFIG.trajopt.solve_hz, self.cb_solve)

        tcfg = TRAJOPT_CONFIG.trajopt
        self.get_logger().info(
            f"TrajoptNode running: N={tcfg.horizon_n}, dt={tcfg.dt_s}s, "
            f"hz={tcfg.solve_hz}, sqp_iters={tcfg.sqp_iters}, "
            f"dsafe={tcfg.dsafe_m}m, delay={tcfg.delay_s}s")

    def shutdown(self) -> None:
        self.destroy_node()

    # -----------------------------------------------------------------------
    # Subscriptions
    # -----------------------------------------------------------------------

    def cb_map(self, msg: OccupancyGrid) -> None:
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        occupied = (data < 0) | (data >= TRAJOPT_CONFIG.map.wall_threshold_pct)
        self.world = OccupancyGridWorld.build(
            occupied=occupied,
            resolution=info.resolution,
            origin_xy=(info.origin.position.x, info.origin.position.y),
            clearance_m=PLANNER_CONFIG.planner.clearance_m)
        self.get_logger().info(
            f"Map loaded: {W}x{H} @ {info.resolution:.4f} m/cell")

    def cb_pose(self, msg: PoseStamped) -> None:
        """Map-frame pose from the localize node."""
        self.x     = msg.pose.position.x
        self.y     = msg.pose.position.y
        self.theta = _wrap(2.0 * atan2(
            msg.pose.orientation.z, msg.pose.orientation.w))
        self.pose_received = True

    def cb_odom(self, msg: Odometry) -> None:
        """Body-frame velocities for delay compensation."""
        self.v_cur = msg.twist.twist.linear.x
        self.w_cur = msg.twist.twist.angular.z

    def cb_path(self, msg: Path) -> None:
        """Load global path waypoints (map frame from planner_node)."""
        if not msg.poses:
            return
        self.waypoints.clear()
        self.x_nom = None   # invalidate warm start for fresh path
        self.u_nom = None
        frame = msg.header.frame_id or 'map'
        for ps in msg.poses:
            result = self._to_map(ps.pose, frame)
            if result is None:
                self.get_logger().warn("Waypoint TF failed; skipping")
                continue
            self.waypoints.append(result)
        self.get_logger().info(
            f"Path received: {len(self.waypoints)} waypoints in '{frame}'")

    # -----------------------------------------------------------------------
    # MPC solve loop
    # -----------------------------------------------------------------------

    def cb_solve(self) -> None:
        if not self.waypoints or not self.pose_received:
            return

        tcfg = TRAJOPT_CONFIG.trajopt
        v_max  = AUTODRIVE_CONFIG.v_max_auto
        wz_max = AUTODRIVE_CONFIG.wz_max_auto

        # 1. Delay compensation: forward-predict from current state+velocity
        x_init = robot_kinematics(
            np.array([self.x, self.y, self.theta]),
            np.array([self.v_cur, self.w_cur]),
            tcfg.delay_s)

        # 2. Greedy waypoint advancement. Pop while inside d_accept_m, but cap
        # at 3 pops/tick so dense waypoints don't get race-skipped past the
        # bot's actual progress in a single solve cycle.
        max_pops = 3
        while self.waypoints and max_pops > 0:
            wx, wy, _ = self.waypoints[0]
            if hypot(x_init[0] - wx, x_init[1] - wy) <= tcfg.d_accept_m:
                self.waypoints.popleft()
                max_pops -= 1
            else:
                break
        if not self.waypoints:
            self.get_logger().info("All trajopt waypoints reached")
            return

        # 3. Dummy-controller rollout -> kinematically feasible reference
        wp_list  = list(self.waypoints)
        x_refs, u_refs = _dummy_rollout(
            x_init, wp_list, tcfg.horizon_n, tcfg.dt_s, v_max, wz_max)

        # 4. Warm start: shift previous solution forward one step if available
        if self.x_nom is not None and self.u_nom is not None:
            x_nom = np.concatenate(
                [self.x_nom[1:], self.x_nom[-1:]], axis=0)
            u_nom = np.concatenate(
                [self.u_nom[1:], self.u_nom[-1:]], axis=0)
        else:
            x_nom, u_nom = x_refs.copy(), u_refs.copy()

        # 5. SQP solve
        Q      = np.diag([tcfg.q_xy, tcfg.q_xy, tcfg.q_theta])
        R_ctrl = np.diag([tcfg.r_v,  tcfg.r_w])

        if tcfg.debug:
            self.get_logger().info(f'Solving SQP with x_init={x_init}, x_ref[0]={x_refs[0]}, u_ref[0]={u_refs[0]}')
        if self.world is None and not self._warned_no_world:
            self.get_logger().warn(
                "Obstacle constraints DISABLED (no /map yet); "
                "trajectory may clip walls until map arrives")
            self._warned_no_world = True
        try:
            x_opt, u_opt = solve_sqp(
                x_init, x_refs, x_nom, u_nom, self.world,
                tcfg.horizon_n, tcfg.dt_s, Q, R_ctrl,
                tcfg.dsafe_m, v_max, wz_max,
                tcfg.sqp_iters, logger=self.get_logger())
            if x_opt is None or u_opt is None:
                self.get_logger().warn("QP infeasible -- publishing qp_infeasible flag")
                self.pub_qp_infeasible.publish(Bool(data=True))
                return
        except Exception as ex:
            self.get_logger().error(f"SQP solve error: {ex}")
            traceback.print_exc()
            return

        # 6. Cache for next warm start and publish
        self.x_nom = x_opt
        self.u_nom = u_opt

        self.pub_qp_infeasible.publish(Bool(data=False))
        t_gen = self.get_clock().now()
        self._publish_trajectory(x_opt, u_opt, t_gen)
        self._publish_markers(x_opt, t_gen)

    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_trajectory(
            self, x_opt: np.ndarray, u_opt: np.ndarray, t_gen) -> None:
        # nav_msgs/Path: each pose stamp = t_gen + k * dt_s
        N  = TRAJOPT_CONFIG.trajopt.horizon_n
        dt = TRAJOPT_CONFIG.trajopt.dt_s
        path_msg = Path()
        path_msg.header.stamp    = t_gen.to_msg()
        path_msg.header.frame_id = 'map'
        for k in range(N + 1):
            t_k = Time(
                nanoseconds=t_gen.nanoseconds + int(k * dt * 1e9))
            ps = PoseStamped()
            ps.header.stamp    = t_k.to_msg()
            ps.header.frame_id = 'map'
            px, py, th = float(x_opt[k, 0]), float(x_opt[k, 1]), float(x_opt[k, 2])
            ps.pose.position.x = px
            ps.pose.position.y = py
            ps.pose.orientation = Quaternion(
                x=0.0, y=0.0,
                z=float(sin(0.5 * th)),
                w=float(cos(0.5 * th)))
            path_msg.poses.append(ps)
        self.pub_states.publish(path_msg)

        # Float64MultiArray: [v0, w0, v1, w1, ..., v_{N-1}, w_{N-1}]
        ctrl_msg = Float64MultiArray()
        ctrl_msg.layout.dim.append(MultiArrayDimension(
            label='vw', size=2 * N, stride=2 * N))
        ctrl_msg.data = u_opt.flatten().tolist()
        self.pub_controls.publish(ctrl_msg)

    def _publish_markers(self, x_opt: np.ndarray, t_gen) -> None:
        """Publish three marker types on /trajopt/markers for RViz debugging:
        1. LINE_STRIP (green)   -- spatial path of optimized states
        2. SPHERE_LIST (blue)   -- state positions
        3. ARROW per state (yellow) -- heading at each state
        """
        stamp    = t_gen.to_msg()
        frame_id = 'map'
        markers  = []
        N = TRAJOPT_CONFIG.trajopt.horizon_n

        pts = [Point(x=float(x_opt[k, 0]),
                     y=float(x_opt[k, 1]),
                     z=0.0)
               for k in range(N + 1)]

        # 1. LINE_STRIP
        line = Marker()
        line.header.stamp    = stamp
        line.header.frame_id = frame_id
        line.ns     = 'trajopt'
        line.id     = 0
        line.type   = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale  = Vector3(x=0.025, y=0.0, z=0.0)
        line.color.r = 0.0; line.color.g = 1.0
        line.color.b = 0.0; line.color.a = 0.9
        line.points  = pts
        markers.append(line)

        # 2. SPHERE_LIST
        spheres = Marker()
        spheres.header.stamp    = stamp
        spheres.header.frame_id = frame_id
        spheres.ns     = 'trajopt'
        spheres.id     = 1
        spheres.type   = Marker.SPHERE_LIST
        spheres.action = Marker.ADD
        spheres.scale  = Vector3(x=0.04, y=0.04, z=0.04)
        spheres.color.r = 0.0; spheres.color.g = 0.4
        spheres.color.b = 1.0; spheres.color.a = 0.8
        spheres.points  = pts
        markers.append(spheres)

        # 3. ARROW per state (heading)
        for k in range(N + 1):
            px, py, th = (float(x_opt[k, 0]),
                          float(x_opt[k, 1]),
                          float(x_opt[k, 2]))
            arr = Marker()
            arr.header.stamp    = stamp
            arr.header.frame_id = frame_id
            arr.ns     = 'trajopt_heading'
            arr.id     = k
            arr.type   = Marker.ARROW
            arr.action = Marker.ADD
            arr.pose.position.x = px
            arr.pose.position.y = py
            arr.pose.position.z = 0.0
            arr.pose.orientation = Quaternion(
                x=0.0, y=0.0,
                z=float(sin(0.5 * th)),
                w=float(cos(0.5 * th)))
            arr.scale = Vector3(x=0.08, y=0.015, z=0.015)
            arr.color.r = 1.0; arr.color.g = 0.9
            arr.color.b = 0.0; arr.color.a = 0.7
            markers.append(arr)

        self.pub_markers.publish(MarkerArray(markers=markers))

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _to_map(self, pose, frame: str) -> tuple[float, float, float] | None:
        """Convert geometry_msgs/Pose in `frame` to (x, y, theta) in map frame."""
        pt = PlanarTransform.fromPose(pose)
        if frame == 'map':
            return pt.x(), pt.y(), pt.theta()
        try:
            tf = self.tfBuffer.lookup_transform('map', frame, Time())
        except tf2_ros.TransformException as ex:
            self.get_logger().warn(f"TF '{frame}' -> 'map': {ex}")
            return None
        result = PlanarTransform.fromTransform(tf.transform) * pt
        return result.x(), result.y(), result.theta()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = TrajoptNode('trajopt_node')
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
