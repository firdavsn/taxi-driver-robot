"""
planner_node.py

ROS2 wrapper around decoupled project.planning.Planner. Owns sub/pub +
TF lookups + frame translation; algos live in project.planning.

Replan flow (driven by /path_blocked from autodrive):
  IDLE -> COLLECTING: clear obstacle log-odds + dyn_mask.
  COLLECTING: log-odds-accum N scans (hits filtered to free cells >=
              wall_margin from static walls).
  COLLECTING -> PLANNING: commit_obstacles -> dyn_mask, refresh, version++;
              PRM re-validates lazy edges, routes around. Pub path.
  PLANNING -> IDLE: hold until next /path_blocked=True (brute reset).

Node:         /planner
Subscribe:    /pose, /planner_goal_pose, /map (TRANSIENT_LOCAL),
              /initialpose (debug), /path_blocked, /scan
Publish:      /path (map frame), /obstacle_map (1 Hz, debug)
TF Listen:    <any> -> map (goal-frame conv)
"""
import traceback
from math import atan2, sin, cos

import numpy as np

import rclpy
import tf2_ros
from tf2_ros                      import TransformException
from rclpy.node                   import Node as RclpyNode
from rclpy.time                   import Time
from rclpy.qos                    import QoSProfile, DurabilityPolicy

from geometry_msgs.msg            import (Point, Pose, PoseStamped,
                                          PoseWithCovarianceStamped,
                                          Quaternion, Vector3)
from nav_msgs.msg                 import OccupancyGrid, Path
from sensor_msgs.msg              import LaserScan
from std_msgs.msg                 import Bool, ColorRGBA
from visualization_msgs.msg       import Marker, MarkerArray

from shared169.planartransform    import PlanarTransform

from project.planning.planner     import Node as PNode, Planner
from project.planning.world       import OccupancyGridWorld
from project.config import PLANNER_CONFIG


# Replan-event states.
IDLE, COLLECTING, PLANNING = 'IDLE', 'COLLECTING', 'PLANNING'


class PlannerNode(RclpyNode):
    """ROS2 planner node: subs/pubs/TF + Planner library + obstacle map."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

        self.world: OccupancyGridWorld | None = None
        self.planner: Planner | None = None
        self.start_pt: PlanarTransform | None = None
        self.last_goal_msg: PoseStamped | None = None
        self.map_origin: tuple[float, float] = (0.0, 0.0)
        self.map_resolution: float = 0.0

        # Replan event state machine.
        self._state: str = IDLE
        self._scans_collected: int = 0

        self.cfg = PLANNER_CONFIG.planner
        self.algorithm = PLANNER_CONFIG.algorithm

        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        # TRANSIENT_LOCAL: late-joining autodrive gets latched current path on
        # connect. MUST match autodrive.subpath's QoS or msgs are silently dropped.
        self.pubpath = self.create_publisher(Path, 'path', latched_qos)
        self.pubmarker = self.create_publisher(MarkerArray, '/path_markers', 1)
        self.pubobsmap = self.create_publisher(
            OccupancyGrid, 'obstacle_map', latched_qos)
        self.pub_dyn_markers = self.create_publisher(
            MarkerArray, '/dynamic_obstacles_markers', 1)

        self.create_subscription(OccupancyGrid, 'map', self.cb_map, latched_qos)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(PoseStamped, 'planner_goal_pose', self.cb_goal, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        self.create_subscription(Bool, 'path_blocked', self.cb_path_blocked, 1)
        self.create_subscription(LaserScan, 'scan', self.cb_scan, 1)

        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.pub_hz),
                          self.cb_pub_obstacle_map)
        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.pub_hz),
                          self.cb_pub_dyn_obstacle_markers)

        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info(
            f"Planner running (algorithm={self.algorithm!r}, "
            f"clearance={self.cfg.clearance_m:.2f}m, "
            f"obstacle scans={PLANNER_CONFIG.obstacle.scan_count})")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Map -----------------------------------------------------------

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build world + Planner from latched /map; cache origin/res."""
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Treat unknown (-1) as occupied; >= wall_threshold_pct is wall.
        occupied = (data < 0) | (data >= PLANNER_CONFIG.map.wall_threshold_pct)
        self.map_origin = (info.origin.position.x, info.origin.position.y)
        self.map_resolution = info.resolution
        self.world = OccupancyGridWorld.build(
            occupied=occupied, resolution=info.resolution,
            origin_xy=self.map_origin, clearance_m=self.cfg.clearance_m)
        self.planner = Planner(self.world, self.get_logger(), self.cfg)
        self.get_logger().info(
            f"Map loaded: {W}x{H} @ {info.resolution:.4f} m/cell, "
            f"origin=({self.map_origin[0]:.2f}, {self.map_origin[1]:.2f})")

    # ---- Pose stash ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        self.start_pt = PlanarTransform.fromPose(msg.pose)

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """Debug: log if clicked pose is free in world."""
        if self.world is None:
            self.get_logger().warn("initialpose before /map; ignoring")
            return
        base_in_map = self._to_map(msg.pose, frame=msg.header.frame_id)
        if base_in_map is None:
            return
        x, y = base_in_map.x(), base_in_map.y()
        is_free = self.world.is_free(x, y)
        self.get_logger().info(
            f"Initial pose at ({x:.2f}, {y:.2f}) is "
            f"{'FREE' if is_free else 'OCCUPIED'} in the world"
        )

    # ---- Goal / planning ----------------------------------------------

    def cb_goal(self, msg: PoseStamped) -> None:
        """Plan from /pose to msg, pub /path.

        Fresh msg (id-distinct from last_goal_msg) clears obstacle map -- new
        episode, no memory. State-machine replay reuses just-committed map.
        """
        if self.planner is None or self.start_pt is None:
            self.get_logger().warn("Goal before /map or /pose; ignoring")
            return

        # Fresh goal -> clear any accumulated dyn obstacles. Skip when
        # allow_replan is False (the dyn map never accumulates anyway).
        if (PLANNER_CONFIG.allow_replan and msg is not self.last_goal_msg
                and self.world is not None):
            self.world.clear_obstacle_map()
        self.last_goal_msg = msg

        # Try planning with the new goal
        path = self._try_plan(msg)
        
        if path is None or len(path) < 2:
            self.get_logger().warn(f"No path ({self.algorithm!r}); empty Path")
            self._publish_empty_path(msg.header.stamp)
            return

        # Get goal point for orientation fixing
        goal_pt = self._to_map(msg, msg.header.frame_id)
        if goal_pt is None:
            self._publish_empty_path(msg.header.stamp)
            return
        
        self._publish_and_finalize_path(path, goal_pt, msg.header.stamp)

    # ---- Replan flow --------------------------------------------------

    def cb_path_blocked(self, msg: Bool) -> None:
        """/path_blocked cb: True => IDLE -> COLLECTING (clear + fresh accum).
        Re-True during in-flight events ignored. No-op if allow_replan = False.
        """
        if not PLANNER_CONFIG.allow_replan:
            return
        if not msg.data or self._state != IDLE:
            return
        if self.last_goal_msg is None or self.world is None:
            return
        # self.world.clear_obstacle_map()
        self._state = COLLECTING
        self._scans_collected = 0
        self.get_logger().info(
            f"[replan] path blocked -- collecting {PLANNER_CONFIG.obstacle.scan_count} scans")

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: accum log-odds when COLLECTING; commit + plan + IDLE
        once obstacle.scan_count scans gathered.
        """
        if self._state != COLLECTING:
            return
        n = self._accumulate_scan(msg)
        self._scans_collected += 1
        self.get_logger().debug(
            f"[replan] scan {self._scans_collected}/{PLANNER_CONFIG.obstacle.scan_count} "
            f"({n} hits accumulated)")

        # Try Replanning after collected sufficient scans
        if self._scans_collected >= PLANNER_CONFIG.obstacle.scan_count:
            self._state = PLANNING
            blocked = self.world.commit_obstacles(PLANNER_CONFIG.obstacle.logodds_threshold)
            self.get_logger().info(
                f"[replan] {blocked} cells blocked -> replanning")
            # Push fresh /obstacle_map so trajopt sees new dyn cells in ~100ms
            # (not 1Hz timer tick) -- keeps MPC + global plan in sync on commit.
            self.cb_pub_obstacle_map()
            
            # Try to plan with current (static + dynamic) obstacles
            path = self._try_plan(self.last_goal_msg)
            goal_pt = self._to_map(self.last_goal_msg, self.last_goal_msg.header.frame_id)
            
            if path is not None:
                # Path found with current obstacles; publish and resume
                self._publish_and_finalize_path(path, goal_pt, self.last_goal_msg.header.stamp)
            else:
                # No path found; Clear dynamic obstacles and retry.
                self.get_logger().warn(
                    "[replan] No path found to goal. "
                    "Clearing dynamic obstacles and retrying.")
                self.world.clear_obstacle_map()
                path = self._try_plan(self.last_goal_msg)
                if path is not None:
                    self._publish_and_finalize_path(path, goal_pt, self.last_goal_msg.header.stamp)
                else: # Cannot get to goal at all; Just Continue Collecting
                    self.get_logger().error(
                        "[replan] No path found even after clearing all dynamic obstacles. "
                        "Goal or start position may be invalid.")
                    self._publish_empty_path(self.last_goal_msg.header.stamp)
                    self._state = COLLECTING
                    self._scans_collected = 0

    def _accumulate_scan(self, scan: LaserScan) -> int:
        """Project scan -> map, filter (in-bounds, free, EDT-margin),
        increment world log-odds at hits. Returns hit count accum.
        """
        if self.start_pt is None or self.world is None:
            return 0
        r = np.asarray(scan.ranges, dtype=np.float32)
        phi = scan.angle_min + np.arange(r.size, dtype=np.float32) * scan.angle_increment
        valid = (np.isfinite(r) & (r >= scan.range_min)
                 & (r <= scan.range_max)
                 & (r < PLANNER_CONFIG.obstacle.scan_max_range_m))
        xb = r[valid] * np.cos(phi[valid])
        yb = r[valid] * np.sin(phi[valid])
        c, s = np.cos(self.start_pt.theta()), np.sin(self.start_pt.theta())
        xm = self.start_pt.x() + c * xb - s * yb
        ym = self.start_pt.y() + s * xb + c * yb
        # Filter: hit lands in static-free cell AND >= margin from any
        # static wall (rejects localization noise on walls).
        free = self.world.is_free_batch(xm, ym)
        wall_dist = self.world.dist_at_batch(xm, ym)
        keep = free & (wall_dist >= PLANNER_CONFIG.obstacle.wall_margin_m)

        # Decay free cells
        ou = int((self.start_pt.x() - self.world.ox) / self.world.res)
        ov = int((self.start_pt.y() - self.world.oy) / self.world.res)
        hu = ((xm[keep] - self.world.ox) / self.world.res).astype(np.intp)
        hv = ((ym[keep] - self.world.oy) / self.world.res).astype(np.intp)
        free_us, free_vs = [], []
        for hu_i, hv_i in zip(hu, hv):
            # Bresenham ray from origin to hit, excluding the hit cell itself
            # (hit is accumulated separately with obstacle log-odds)
            for cu, cv in self.world._bresenham(ou, ov, hu_i, hv_i)[:-1]:
                free_us.append(cu)
                free_vs.append(cv)
        free_xs = np.array(free_us) * self.world.res + self.world.ox
        free_ys = np.array(free_vs) * self.world.res + self.world.oy
        self.world.accumulate_scan_logodds(free_xs, free_ys, -PLANNER_CONFIG.obstacle.logodds_decay)

        return self.world.accumulate_scan_logodds(
            xm[keep], ym[keep], PLANNER_CONFIG.obstacle.logodds_hit)

    def _try_plan(self, goal_msg: PoseStamped) -> list[PNode] | None:
        """Attempt to plan from current start to goal. Returns path or None."""
        if self.planner is None or self.start_pt is None:
            return None
        
        goal_pt = self._to_map(goal_msg, goal_msg.header.frame_id)
        if goal_pt is None:
            self.get_logger().warn("Goal TF failed in _try_plan; cannot plan")
            return None

        s = PNode(self.start_pt.x(), self.start_pt.y(), self.start_pt.theta())
        g = PNode(goal_pt.x(), goal_pt.y(), goal_pt.theta())

        try:
            path = self.planner.plan(s, g, algorithm=self.algorithm)
            return path
        except Exception as ex:
            self.get_logger().error(f"Planner crashed in _try_plan: {ex}")
            traceback.print_exc()
            return None

    def _publish_and_finalize_path(self, path: list[PNode], goal_pt: PlanarTransform, stamp) -> None:
        """Align path orientations, publish, log, and mark replan complete.
        
        Sets state to IDLE to end the replan state machine.
        """
        self._fix_orientations(path, goal_pt.theta())
        self._publish_path(path, stamp)
        self.get_logger().info(f"Path published: {len(path)} waypoints")
        self._state = IDLE

    # ---- Obstacle-map publish ------------------------------------------

    def cb_pub_obstacle_map(self) -> None:
        """1 Hz timer: pub /obstacle_map (static | dyn) for RVIZ."""
        if self.world is None:
            return
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = float(self.map_resolution)
        msg.info.width = int(self.world.W)
        msg.info.height = int(self.world.H)
        msg.info.origin.position.x = float(self.map_origin[0])
        msg.info.origin.position.y = float(self.map_origin[1])
        msg.info.origin.orientation.w = 1.0
        msg.data = self.world.occupancy_grid().reshape(-1).tolist()
        self.pubobsmap.publish(msg)

    def cb_pub_dyn_obstacle_markers(self) -> None:
        """1 Hz timer: pub dynamic obstacles as marker array for RVIZ visualization."""
        if self.world is None:
            return
        
        # Get all dynamic obstacle cells and convert to world coordinates
        dyn_cells = np.where(self.world._dyn_mask)
        
        if len(dyn_cells[0]) == 0:
            # No dynamic obstacles; publish empty marker array to clear previous markers
            marker_array = MarkerArray()
            self.pub_dyn_markers.publish(marker_array)
            return
        
        markers = []
        stamp = self.get_clock().now().to_msg()
        
        for idx, (v, u) in enumerate(zip(dyn_cells[0], dyn_cells[1])):
            # Convert grid (u, v) to world (x, y)
            x = self.map_origin[0] + u * self.map_resolution + self.map_resolution / 2.0
            y = self.map_origin[1] + v * self.map_resolution + self.map_resolution / 2.0
            
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.ns = 'dynamic_obstacles'
            m.id = idx
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = 0.0
            m.pose.orientation.w = 1.0
            m.scale.x = self.map_resolution
            m.scale.y = self.map_resolution
            m.scale.z = 0.01
            m.color.r = 1.0  # Red for dynamic obstacles
            m.color.g = 0.5
            m.color.b = 0.0
            m.color.a = 0.6
            markers.append(m)
        
        marker_array = MarkerArray(markers=markers)
        self.pub_dyn_markers.publish(marker_array)

    # ---- Helpers ------------------------------------------------------

    def _to_map(self, msg: PoseStamped, frame: str = None) -> PlanarTransform | None:
        """PoseStamped -> PlanarTransform in 'map'. None on TF fail (warn)."""
        if not frame:
            frame = msg.header.frame_id
        if not frame:
            return None
        if frame == 'map':
            return PlanarTransform.fromPose(msg.pose)
        try:
            tf = self.tfBuffer.lookup_transform(
                'map', frame, Time())
        except TransformException as ex:
            self.get_logger().warn(
                f"Pose frame {frame!r} -> 'map' TF unavailable: {ex}")
            return None
        map_from_frame = PlanarTransform.fromTransform(tf.transform)
        return map_from_frame * PlanarTransform.fromPose(msg.pose)

    
    def _fix_orientations(self, path: list[PNode], goal_theta: float) -> None:
        """Intermediate waypt thetas <- bearing-to-next; last keeps goal_theta."""
        for i in range(len(path) - 1):
            dx = path[i + 1].x - path[i].x
            dy = path[i + 1].y - path[i].y
            if dx * dx + dy * dy > 1e-9:
                path[i].theta = atan2(dy, dx)
        path[-1].theta = goal_theta

    def _publish_path(self, path: list[PNode], stamp) -> None:
        msg = Path()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        for n in path:
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'map'
            ps.pose.position.x = n.x
            ps.pose.position.y = n.y
            ps.pose.orientation = Quaternion(
                x=0.0, y=0.0,
                z=sin(0.5 * n.theta), w=cos(0.5 * n.theta))
            msg.poses.append(ps)
        self.pubpath.publish(msg)
        self._publish_path_markers(path, stamp)

    def _publish_path_markers(self, path: list[PNode], stamp) -> None:
        pts = [Point(x=n.x, y=n.y, z=0.0) for n in path]

        line = Marker()
        line.header.stamp = stamp
        line.header.frame_id = 'map'
        line.ns = 'planner_path'
        line.id = 0
        line.action = Marker.ADD
        line.type = Marker.LINE_STRIP
        line.pose = Pose()
        line.scale = Vector3(x=0.03, y=0.0, z=0.0)
        line.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
        line.points = pts

        points = Marker()
        points.header.stamp = stamp
        points.header.frame_id = 'map'
        points.ns = 'planner_path'
        points.id = 1
        points.action = Marker.ADD
        points.type = Marker.POINTS
        points.pose = Pose()
        points.scale = Vector3(x=0.06, y=0.06, z=0.0)
        points.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=1.0)
        points.points = pts

        self.pubmarker.publish(MarkerArray(markers=[line, points]))

    def _publish_empty_path(self, stamp) -> None:
        """Empty Path = autodrive halt signal (Goals 6 Sec 7)."""
        msg = Path()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        self.pubpath.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PlannerNode('planner')
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
