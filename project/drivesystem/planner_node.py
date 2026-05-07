"""
planner_node.py

ROS2 wrapper around the decoupled project.planning.Planner library.
Owns sub/pub plumbing, TF lookups, frame translation, and config
translation; all algorithm work lives in project.planning.

Node:         /planner
Subscribe:    /pose                 geometry_msgs/PoseStamped              (start)
              /planner_goal_pose    geometry_msgs/PoseStamped              (goal)
              /map                  nav_msgs/OccupancyGrid (TRANSIENT_LOCAL)
              /initialpose          geometry_msgs/PoseWithCovarianceStamped (debug-only)
Publish:      /path                 nav_msgs/Path                          (frame=map)
TF Listen:    <any> -> map                                                 (goal-frame conv)

Plan flow on /planner_goal_pose:
  1. TF goal pose into 'map' frame.
  2. Use latest /pose (already in 'map') as the start.
  3. Build (start_node, goal_node) and call Planner.plan(...).
  4. None: warn + publish empty Path (autodrive halts on zero-length path).
  5. Success: overwrite each non-final waypoint's theta with the bearing to
     the next waypoint; last waypoint keeps the user's clicked goal theta.
"""
import traceback

from math import atan2, sin, cos, pi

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
from std_msgs.msg                 import ColorRGBA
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
)


TF_LOOKUP_TIMEOUT_S = 0.2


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
    """ROS2 planner node: subs/pubs/TF + Planner library."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener, planner config, state."""
        super().__init__(name)

        # State.
        self.world: OccupancyGridWorld | None = None
        self.planner: Planner | None = None
        self.start_pt: PlanarTransform | None = None    # latest /pose

        self.cfg = _planner_cfg_from_project()
        self.algorithm = PLANNER_ALGORITHM

        # Pubs.
        self.pubpath = self.create_publisher(Path, 'path', 1)
        self.pubmarker = self.create_publisher(
            MarkerArray, '/path_markers', 1)

        # Subs. /map is latched: TRANSIENT_LOCAL so we get the cached msg.
        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, latched_qos)
        self.create_subscription(
            PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            PoseStamped, 'planner_goal_pose', self.cb_goal, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)

        # TF listener for goal-frame conversion.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info(
            f"Planner running (algorithm={self.algorithm!r}, "
            f"clearance={PLANNER_CLEARANCE_M:.2f}m)")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    # ---- Map -----------------------------------------------------------

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build the world + Planner from the latched /map message."""
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Treat unknown (-1) as occupied for safety; >= WALL_THRESHOLD is wall.
        occupied = (data < 0) | (data >= WALL_THRESHOLD)
        origin = (info.origin.position.x, info.origin.position.y)
        self.world = OccupancyGridWorld.build(
            occupied=occupied, resolution=info.resolution,
            origin_xy=origin, clearance_m=PLANNER_CLEARANCE_M,
        )
        self.planner = Planner(self.world, self.get_logger(), self.cfg)
        self.get_logger().info(
            f"Map loaded: {W}x{H} @ {info.resolution:.4f} m/cell, "
            f"origin=({origin[0]:.2f}, {origin[1]:.2f}); planner ready")

    # ---- Pose stash ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        """Stash latest /pose (already in 'map' frame) as the planning start."""
        self.start_pt = PlanarTransform.fromPose(msg.pose)

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """
        Debug-only sub (Sec 2 g). Sec 4 testing print.
        Convert incoming pose to 'map' frame, check if free in the world
        and log the result.
        """
        if self.world is None:
            self.get_logger().warn(
                "initialpose received before /map; cannot check free space")
            return
        base_in_map   = self._to_map(msg.pose, frame=msg.header.frame_id)
        if base_in_map is None:
            self.get_logger().warn(
                "Initial pose received but TF failed; cannot check if free")
            return
        x, y = base_in_map.x(), base_in_map.y()
        is_free = self.world.is_free(x, y)
        self.get_logger().info(
            f"Initial pose at ({x:.2f}, {y:.2f}) is "
            f"{'FREE' if is_free else 'OCCUPIED'} in the world"
        )

    # ---- Goal / planning ----------------------------------------------

    def cb_goal(self, msg: PoseStamped) -> None:
        """/planner_goal_pose cb: TF -> map, run planner, publish Path."""
        if self.planner is None:
            self.get_logger().warn("Goal received before /map; ignoring")
            return
        if self.start_pt is None:
            self.get_logger().warn("Goal received before any /pose; ignoring")
            return

        goal_pt = self._to_map(msg)
        if goal_pt is None:
            self.get_logger().warn(
                "Goal received but TF failed; cannot plan")
            return

        start_node = PNode(self.start_pt.x(), self.start_pt.y(),
                           self.start_pt.theta())
        goal_node  = PNode(goal_pt.x(), goal_pt.y(), goal_pt.theta())

        try:
            path = self.planner.plan(start_node, goal_node,
                                    algorithm=self.algorithm)
        except Exception as ex:
            self.get_logger().error(f"Planner crashed: {ex}")
            traceback.print_exc()
            self._publish_empty_path(msg.header.stamp)
            return

        if path is None or len(path) < 2:
            self.get_logger().warn(
                f"No path found ({self.algorithm!r}); publishing empty Path")
            self._publish_empty_path(msg.header.stamp)
            return

        self._fix_orientations(path, goal_node.theta)
        self._publish_path(path, msg.header.stamp)
        self.get_logger().info(f"Path published: {len(path)} waypoints")

    # ---- Helpers -------------------------------------------------------

    def _to_map(self, msg: PoseStamped, frame: str = None) -> PlanarTransform | None:
        """Convert a PoseStamped to PlanarTransform in 'map' frame.

        Returns None on TF failure (logs a warn).
        """
        if not frame:
            frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Pose has empty frame_id -- dropping")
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
        """Overwrite each non-final waypoint's theta w/ bearing to next.

        Last waypoint keeps the user-clicked goal theta.
        """
        for i in range(len(path) - 1):
            dx = path[i + 1].x - path[i].x
            dy = path[i + 1].y - path[i].y
            if dx * dx + dy * dy > 1e-9:
                path[i].theta = atan2(dy, dx)
        path[-1].theta = goal_theta

    def _publish_path(self, path: list[PNode], stamp) -> None:
        """Serialize PNode list -> nav_msgs/Path (frame='map') and publish."""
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
        """Publish path as a line strip + waypoint points in 'map' frame."""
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
    """Init ROS, spin PlannerNode (single-threaded), clean up."""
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
