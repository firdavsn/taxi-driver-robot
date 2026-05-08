"""
planner_node.py

ROS2 wrapper around the decoupled project.planning.Planner library.
Owns sub/pub plumbing, TF lookups, frame translation, and config
translation; all algorithm work lives in project.planning.

Replan flow:
  /path_blocked (Bool) from autodrive triggers a replan event.
  IDLE -> COLLECTING: clear obstacle log-odds + dyn_mask.
  COLLECTING: log-odds-accumulate OBSTACLE_SCAN_COUNT subsequent /scan
              messages (filtering hits to free cells >= OBSTACLE_WALL_MARGIN
              from any static wall).
  COLLECTING -> PLANNING: commit_obstacles(threshold) -> dyn_mask, refresh,
              version++; planner re-validates lazy-PRM edges through new
              obstacles and routes around. Publish path.
  PLANNING -> IDLE: stay marked until next /path_blocked=True triggers a
              fresh clear+collect cycle (brute-force reset).

Node:         /planner
Subscribe:    /pose                 geometry_msgs/PoseStamped              (start)
              /planner_goal_pose    geometry_msgs/PoseStamped              (goal)
              /map                  nav_msgs/OccupancyGrid (TRANSIENT_LOCAL)
              /initialpose          geometry_msgs/PoseWithCovarianceStamped (debug)
              /path_blocked         std_msgs/Bool
              /scan                 sensor_msgs/LaserScan
Publish:      /path                 nav_msgs/Path                          (frame=map)
              /obstacle_map         nav_msgs/OccupancyGrid (1 Hz, debug)
TF Listen:    <any> -> map                                                 (goal-frame conv)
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

from project.planning.planner     import Node as PNode, Planner, PlannerConfig
from project.planning.world       import OccupancyGridWorld
from project.config import (
    PLANNER_ALGORITHM,
    PLANNER_CLEARANCE_M,
    PLANNER_CLEARANCE_BIAS_ALPHA, PLANNER_CLEARANCE_BIAS_SCALE,
    PLANNER_DSTEP, PLANNER_THETA_STEP, PLANNER_ALLOW_REVERSE,
    PLANNER_ASTAR_XY_RES, PLANNER_ASTAR_THETA_LEVELS,
    PLANNER_PRM_N_SAMPLES, PLANNER_PRM_K_NEIGHBORS,
    PLANNER_RRT_DSTEP, PLANNER_RRT_MAX_NODES, PLANNER_RRT_GOAL_BIAS,
    PLANNER_CONNECT_STEP, PLANNER_POSTPROCESS,
    WALL_THRESHOLD,
    ALLOW_REPLAN,
    OBSTACLE_SCAN_COUNT, OBSTACLE_LOGODDS_HIT, OBSTACLE_LOGODDS_THRESHOLD,
    OBSTACLE_WALL_MARGIN, OBSTACLE_SCAN_MAX_RANGE, OBSTACLE_MAP_PUB_HZ,
)


# Replan-event states.
IDLE, COLLECTING, PLANNING = 'IDLE', 'COLLECTING', 'PLANNING'


def _planner_cfg_from_project() -> PlannerConfig:
    """Translate project.config constants -> decoupled PlannerConfig."""
    return PlannerConfig(
        dstep                = PLANNER_DSTEP,
        theta_step           = PLANNER_THETA_STEP,
        allow_reverse        = PLANNER_ALLOW_REVERSE,
        astar_xy_res         = PLANNER_ASTAR_XY_RES,
        astar_theta_levels   = PLANNER_ASTAR_THETA_LEVELS,
        prm_n_samples        = PLANNER_PRM_N_SAMPLES,
        prm_k_neighbors      = PLANNER_PRM_K_NEIGHBORS,
        rrt_dstep            = PLANNER_RRT_DSTEP,
        rrt_max_nodes        = PLANNER_RRT_MAX_NODES,
        rrt_goal_bias        = PLANNER_RRT_GOAL_BIAS,
        connect_step         = PLANNER_CONNECT_STEP,
        clearance_m          = PLANNER_CLEARANCE_M,
        clearance_bias_alpha = PLANNER_CLEARANCE_BIAS_ALPHA,
        clearance_bias_scale = PLANNER_CLEARANCE_BIAS_SCALE,
        postprocess          = PLANNER_POSTPROCESS,
        seed                 = None,
    )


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

        self.cfg = _planner_cfg_from_project()
        self.algorithm = PLANNER_ALGORITHM

        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        self.pubpath = self.create_publisher(Path, 'path', 1)
        self.pubmarker = self.create_publisher(MarkerArray, '/path_markers', 1)
        self.pubobsmap = self.create_publisher(
            OccupancyGrid, 'obstacle_map', latched_qos)

        self.create_subscription(OccupancyGrid, 'map', self.cb_map, latched_qos)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(PoseStamped, 'planner_goal_pose', self.cb_goal, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        self.create_subscription(Bool, 'path_blocked', self.cb_path_blocked, 1)
        self.create_subscription(LaserScan, 'scan', self.cb_scan, 1)

        self.create_timer(1.0 / float(OBSTACLE_MAP_PUB_HZ),
                          self.cb_pub_obstacle_map)

        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info(
            f"Planner running (algorithm={self.algorithm!r}, "
            f"clearance={PLANNER_CLEARANCE_M:.2f}m, "
            f"obstacle scans={OBSTACLE_SCAN_COUNT})")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Map -----------------------------------------------------------

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build world + Planner from latched /map. Caches origin/res for
        the obstacle-map publisher.
        """
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Treat unknown (-1) as occupied; >= WALL_THRESHOLD is wall.
        occupied = (data < 0) | (data >= WALL_THRESHOLD)
        self.map_origin = (info.origin.position.x, info.origin.position.y)
        self.map_resolution = info.resolution
        self.world = OccupancyGridWorld.build(
            occupied=occupied, resolution=info.resolution,
            origin_xy=self.map_origin, clearance_m=PLANNER_CLEARANCE_M)
        self.planner = Planner(self.world, self.get_logger(), self.cfg)
        self.get_logger().info(
            f"Map loaded: {W}x{H} @ {info.resolution:.4f} m/cell, "
            f"origin=({self.map_origin[0]:.2f}, {self.map_origin[1]:.2f})")

    # ---- Pose stash ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        self.start_pt = PlanarTransform.fromPose(msg.pose)

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """Debug: log whether the clicked pose is free in the world."""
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
        """Plan from latest /pose to msg, publish /path. A fresh msg
        (identity-distinct from last_goal_msg) clears the obstacle map --
        a new episode starts with no memory of prior obstacles. A replay
        from the state machine reuses the just-committed obstacle map.
        """
        if self.planner is None or self.start_pt is None:
            self.get_logger().warn("Goal before /map or /pose; ignoring")
            return

        # Fresh goal -> clear any accumulated dyn obstacles. Skip when
        # ALLOW_REPLAN is False (the dyn map never accumulates anyway).
        if (ALLOW_REPLAN and msg is not self.last_goal_msg
                and self.world is not None):
            self.world.clear_obstacle_map()
        self.last_goal_msg = msg

        goal_pt = self._to_map(msg, msg.header.frame_id)
        if goal_pt is None:
            self.get_logger().warn("Goal TF failed; cannot plan")
            return

        s = PNode(self.start_pt.x(), self.start_pt.y(), self.start_pt.theta())
        g = PNode(goal_pt.x(), goal_pt.y(), goal_pt.theta())

        try:
            path = self.planner.plan(s, g, algorithm=self.algorithm)
        except Exception as ex:
            self.get_logger().error(f"Planner crashed: {ex}")
            traceback.print_exc()
            self._publish_empty_path(msg.header.stamp)
            return

        if path is None or len(path) < 2:
            self.get_logger().warn(f"No path ({self.algorithm!r}); empty Path")
            self._publish_empty_path(msg.header.stamp)
            return

        self._fix_orientations(path, g.theta)
        self._publish_path(path, msg.header.stamp)
        self.get_logger().info(f"Path published: {len(path)} waypoints")

    # ---- Replan flow --------------------------------------------------

    def cb_path_blocked(self, msg: Bool) -> None:
        """/path_blocked cb: True transitions IDLE -> COLLECTING (clears
        the obstacle map and starts a fresh accumulation window). Already-
        running events ignore further True signals. No-op when ALLOW_REPLAN
        is False (master toggle for the entire dyn-obstacle flow).
        """
        if not ALLOW_REPLAN:
            return
        if not msg.data or self._state != IDLE:
            return
        if self.last_goal_msg is None or self.world is None:
            return
        self.world.clear_obstacle_map()
        self._state = COLLECTING
        self._scans_collected = 0
        self.get_logger().info(
            f"[replan] path blocked -- collecting {OBSTACLE_SCAN_COUNT} scans")

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: log-odds-accumulate when COLLECTING; trigger commit +
        plan + IDLE transition once OBSTACLE_SCAN_COUNT scans are gathered.
        """
        if self._state != COLLECTING:
            return
        n = self._accumulate_scan(msg)
        self._scans_collected += 1
        self.get_logger().debug(
            f"[replan] scan {self._scans_collected}/{OBSTACLE_SCAN_COUNT} "
            f"({n} hits accumulated)")
        if self._scans_collected >= OBSTACLE_SCAN_COUNT:
            self._state = PLANNING
            blocked = self.world.commit_obstacles(OBSTACLE_LOGODDS_THRESHOLD)
            self.get_logger().info(
                f"[replan] {blocked} cells blocked -> replanning")
            self.cb_goal(self.last_goal_msg)
            self._state = IDLE

    def _accumulate_scan(self, scan: LaserScan) -> int:
        """Project scan -> map frame, filter (in-bounds, free, EDT-margin
        from static wall), increment world log-odds at hit cells.
        Returns count of hits actually accumulated.
        """
        if self.start_pt is None or self.world is None:
            return 0
        r = np.asarray(scan.ranges, dtype=np.float32)
        phi = scan.angle_min + np.arange(r.size, dtype=np.float32) * scan.angle_increment
        valid = (np.isfinite(r) & (r >= scan.range_min)
                 & (r <= scan.range_max) & (r < OBSTACLE_SCAN_MAX_RANGE))
        xb = r[valid] * np.cos(phi[valid])
        yb = r[valid] * np.sin(phi[valid])
        c, s = np.cos(self.start_pt.theta()), np.sin(self.start_pt.theta())
        xm = self.start_pt.x() + c * xb - s * yb
        ym = self.start_pt.y() + s * xb + c * yb
        # Filter: hit lands in static-free cell AND >= margin from any
        # static wall (rejects localization noise on walls).
        free = self.world.is_free_batch(xm, ym)
        wall_dist = self.world.dist_at_batch(xm, ym)
        keep = free & (wall_dist >= OBSTACLE_WALL_MARGIN)
        return self.world.accumulate_scan_logodds(
            xm[keep], ym[keep], OBSTACLE_LOGODDS_HIT)

    # ---- Obstacle-map publish ------------------------------------------

    def cb_pub_obstacle_map(self) -> None:
        """1 Hz timer: pub /obstacle_map (static OR dyn) for RVIZ."""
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

    # ---- Helpers ------------------------------------------------------

    def _to_map(self, msg: PoseStamped, frame: str = None) -> PlanarTransform | None:
        """Convert a PoseStamped to PlanarTransform in 'map' frame.

        Returns None on TF failure (logs a warn).
        """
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
        """Overwrite intermediate waypoint thetas w/ bearing-to-next; the
        final waypoint keeps the user-clicked goal heading.
        """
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
