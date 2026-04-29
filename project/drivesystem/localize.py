#!/usr/bin/env python3
"""
localize.py

Localization ROS2 node. Broadcasts the map->odom frame transform.
Currently keeps this transform constant (identity), but it will eventually
adjust based on lidar scan matching or other localization methods.

Node:         /localize
Subscribe:    /odom                          nav_msgs/Odometry
              /scan                          sensor_msgs/LaserScan
TF Listen:    <any_frame> -> odom                                         (for reference frames)
TF Broadcast: map -> odom                    geometry_msgs/TransformStamped

The /odom and /scan subscribers are organized into callback groups:
  - fastgroup (MutuallyExclusive): /odom (50 Hz, time-critical)
  - slowgroup (MutuallyExclusive): /scan (sparse, allow separate thread)
"""
import traceback

import numpy as np
import scipy as sp

import rclpy
import tf2_ros
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.executors            import MultiThreadedExecutor
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup
from rclpy.qos                  import QoSProfile, DurabilityPolicy

from geometry_msgs.msg          import (TransformStamped, PoseWithCovarianceStamped,
                                        Point, Vector3, Pose)
from nav_msgs.msg               import Odometry, OccupancyGrid
from sensor_msgs.msg            import LaserScan
from std_msgs.msg               import ColorRGBA
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import WALL_THRESHOLD


class LocalizeNode(Node):
    """Localize: /odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener & broadcaster, callback groups, and state."""
        super().__init__(name)

        # Map-to-odom transform. TODO: adjust over time.
        self.map2odom = PlanarTransform.unity()

        # Wall points (sparse mask, row=v, col=u in grid frame). Set in cb_map.
        self.wallpts: coo_matrix | None = None
        self.map_res: float = 0.0   # m/pixel, set in cb_map


        # Callback groups: fast for /odom; slow for /scan.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()
        
        # TF broadcasters for map->odom (non-static) and map -> grid (static) transform.
        self.tfbroadcaster = tf2_ros.TransformBroadcaster(self)
        self.statictfbroadcaster = StaticTransformBroadcaster(self)
        
        # Subscribers.
        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)
        self.subinitialpose = self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10,
            callback_group=slowgroup)
        
        # Create a subscriber for the map data.  Note this topic uses
        # a quality of service with durability TRANSIENT_LOCAL
        # allowing new subscribers to get the last sent message.
        qos_profile = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             depth=1)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, qos_profile)
        
        # MarkerArray pub for debug viz (walls now, scan-wall pairs in Step 7).
        self.pubmarker = self.create_publisher(
            MarkerArray, '/visualization_marker_array', qos_profile)

        # Initialize relevant state variables.
        # self.nearest_wallpoints: np.ndarray | None = None

        # TF listener (own thread) for any frame conversions we may need later.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)


        self.get_logger().info("Localize running")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    def cb_odom(self, msg: Odometry) -> None:
        """/odom cb: stub for now (pose republish lands here in Step 9)."""
        pass

    def _broadcast_map2odom(self, timestamp: Time):
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'odom'
        trans.transform       = self.map2odom.toTransform()
        self.tfbroadcaster.sendTransform(trans)

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: broadcast map->odom TF, reusing the scan timestamp."""
        self._broadcast_map2odom(msg.header.stamp)

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """/initialpose cb: reset map2odom so base in map matches the desired pose.

        Incoming pose may be in any frame (header.frame_id) — convert to map
        first (identity when frame == 'map'). Then back out map2odom from the
        current odom->base:
            base_in_map = map2odom * odom2base
            => map2odom = base_in_map * odom2base.inv()
        """
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Initial pose has empty frame_id — dropping")
            return

        try:
            map_from_frame = PlanarTransform.fromTransform(
                self.tfBuffer.lookup_transform('map',  frame,  Time()).transform)
            odom2base = PlanarTransform.fromTransform(
                self.tfBuffer.lookup_transform('odom', 'base', Time()).transform)
        except TransformException as ex:
            self.get_logger().warn(f"Initial pose TF unavailable: {ex}")
            return

        base_in_map   = map_from_frame * PlanarTransform.fromPose(msg.pose.pose)
        self.map2odom = base_in_map * odom2base.inv()
        self._broadcast_map2odom(msg.header.stamp)

        self.get_logger().info(
            f"Initial pose (given in '{frame}'): "
            f"base_in_map={base_in_map} -> map2odom={self.map2odom}"
        )

    # def _precompute_closest_wall(self) -> None:
    #     """Precompute the coords of the closest wall point for each grid cell, for fast lookup during localization."""

    #     # Compute the distance transform of the free space, which gives the distance to the nearest occupied cell (wall).
    #     # The indices of the nearest wall point can be obtained from the distance transform output.
    #     free_mask = np.zeros((self.wallpts.shape[0], self.wallpts.shape[1]), dtype=bool)
    #     free_mask[self.wallpts.row, self.wallpts.col] = True
    #     dist_transform, indices = sp.ndimage.distance_transform_edt(~free_mask, return_indices=True)

    #     # Convert the indices of the nearest wall points to world coordinates.
    #     u = indices[1]  # column indices (u)
    #     v = indices[0]  # row indices (v)
    #     xs = (u + 0.5) * self.map_res
    #     ys = (v + 0.5) * self.map_res
    #     self.nearest_wallpoints = np.column_stack((xs, ys))

    
    def cb_map(self, mapmsg: OccupancyGrid) -> None:
        """/map cb: broadcast static map->grid TF, find wall points, publish viz."""
        # Grab the map info.
        width    = mapmsg.info.width
        height   = mapmsg.info.height
        res      = mapmsg.info.resolution
        map2grid = PlanarTransform.fromPose(mapmsg.info.origin)
        self.map_res = res

        # Broadcast the static map2grid transform.
        trans = TransformStamped()
        trans.header.stamp    = mapmsg.header.stamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'grid'
        trans.transform       = map2grid.toTransform()
        self.statictfbroadcaster.sendTransform(trans)

        # Wall points: occupied cells adjacent to free space (4-connectivity).
        # Row-major data -> (height, width). Row v, col u <=> grid (u, v).
        grid = np.asarray(mapmsg.data, dtype=np.int8).reshape(height, width)
        occupied = grid > WALL_THRESHOLD
        free     = grid == 0

        # Vectorized 4-neighbor "has free neighbor" check via shifts.
        free_nbr = np.zeros_like(free)
        free_nbr[1:,  :] |= free[:-1, :]   # neighbor above (smaller v)
        free_nbr[:-1, :] |= free[1:,  :]   # neighbor below
        free_nbr[:,  1:] |= free[:, :-1]   # neighbor left
        free_nbr[:, :-1] |= free[:,  1:]   # neighbor right

        walls = occupied & free_nbr
        self.wallpts = sp.sparse.coo_matrix(walls.astype(np.uint8))

        # Grid-frame coords of wall cell centers: (u+0.5)*res, (v+0.5)*res.
        u = self.wallpts.col
        v = self.wallpts.row
        xs = (u + 0.5) * res
        ys = (v + 0.5) * res
        wall_xy = np.column_stack((xs, ys))

        self.pubpoints(wall_xy, ns='walls', frame='grid',
                       timestamp=mapmsg.header.stamp)

        # Report.
        self.get_logger().info(
            "Received %dx%d map at resolution %4.3fm -> %5.3fm x %5.3fm" %
            (width, height, res, res * width, res * height))
        self.get_logger().info("Broadcast the map2grid TF of %s" % map2grid)
        self.get_logger().info(f"Found {wall_xy.shape[0]} wall points")

    def pubpoints(self, points, ns: str = 'points', frame: str = 'grid',
                  timestamp=None, color=(0.0, 0.0, 1.0, 1.0),
                  scale: float = 0.03) -> None:
        """Pub a list/array of (x,y) points as a POINTS marker."""
        if timestamp is None:
            timestamp = self.get_clock().now().to_msg()

        m = Marker()
        m.header.stamp    = timestamp
        m.header.frame_id = frame
        m.ns     = ns
        m.id     = 0
        m.action = Marker.ADD
        m.type   = Marker.POINTS
        m.pose   = Pose()
        m.scale  = Vector3(x=scale, y=scale, z=scale)
        m.color  = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=0.0) for p in points]

        arr = MarkerArray()
        arr.markers.append(m)
        self.pubmarker.publish(arr)


def main(args: list[str] | None = None) -> None:
    """Init ROS, spin LocalizeNode on a MultiThreadedExecutor, clean up."""
    rclpy.init(args=args)
    node = LocalizeNode('localize')

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    finally:
        node.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
