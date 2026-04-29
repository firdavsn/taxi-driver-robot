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
import scipy.sparse    # noqa: F401  — registers sp.sparse
import scipy.ndimage   # noqa: F401  — registers sp.ndimage

import rclpy
import tf2_ros
from tf2_ros                              import TransformException
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.duration             import Duration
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


# Step 7: process every Nth scan point (decimation knob; (f) in goals5.pdf §7).
SCAN_STRIDE = 1
# TF lookup timeout for odom->lidar at scan timestamp.
TF_LOOKUP_TIMEOUT_S = 0.1

OUTLIER_DIST_THRESHOLD_M = 0.5  # ignore scan pts whose nearest wall is too far away.


class LocalizeNode(Node):
    """Localize: /odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener & broadcaster, callback groups, and state."""
        super().__init__(name)

        # Map-to-odom transform. TODO: adjust over time.
        self.map2odom = PlanarTransform.unity()

        # Wall points (sparse mask, row=v, col=u in grid frame). Set in cb_map.
        self.wallpts: sp.sparse.coo_matrix | None = None
        self.map_res: float = 0.0   # m/pixel, set in cb_map

        # Nearest-wall lookup (Step 6). Set in cb_map._precompute_nearest_walls.
        self.nearest_walls: np.ndarray | None = None  # (H, W, 2) grid-frame (x,y)
        self.nearest_dist:  np.ndarray | None = None  # (H, W) distance [m]

        # map -> grid TF (saved in cb_map; needed by cb_scan to compose
        # grid -> lidar). Cached walls Marker is re-sent every scan so RViz
        # keeps it visible alongside the live scan-wall pairs.
        self.map2grid: PlanarTransform | None = None
        self._walls_marker: Marker | None = None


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

    def _convert_lidar_to_grid(self, r: np.ndarray, a: np.ndarray, grid2lidar: PlanarTransform) -> tuple[np.ndarray, np.ndarray]:
        """Convert lidar scan points from polar to grid coordinates."""
        xL = r * np.cos(a)
        yL = r * np.sin(a)
        s, c = grid2lidar.sin(), grid2lidar.cos()
        xG = grid2lidar.x() + c * xL - s * yL
        yG = grid2lidar.y() + s * xL + c * yL
        return xG, yG

    def _get_nearest_wall(self, xG: np.ndarray, yG: np.ndarray) -> np.ndarray:
        """Get nearest wall (x,y) for each grid point (xG, yG) via pixel lookup."""
        res  = self.map_res
        H, W = self.nearest_dist.shape
        u = np.clip((xG / res).astype(np.int64), 0, W - 1)
        v = np.clip((yG / res).astype(np.int64), 0, H - 1)

        return self.nearest_walls[v, u], self.nearest_dist[v,u]   # (N, 2) grid-frame xy of nearest wall

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb (Step 7 a-e): match scan pts to nearest walls, viz, broadcast.

        Math is done in grid frame (cleanest for (x,y) -> (u,v) lookup):
            grid2lidar = map2grid.inv() * map2odom * odom2lidar
        TF lookup uses the scan timestamp (per goals5.pdf §7) so accuracy holds
        while driving. Lidar frame name comes from msg.header.frame_id.
        """
        # (e) Always broadcast — regardless of pairing success.
        self._broadcast_map2odom(msg.header.stamp)

        if (self.nearest_walls is None or self.map2grid is None
                or self._walls_marker is None):
            return  # cb_map hasn't run yet.

        # (a) TF at scan stamp, then compose grid -> lidar.
        try:
            tf = self.tfBuffer.lookup_transform(
                'odom', msg.header.frame_id,
                Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=TF_LOOKUP_TIMEOUT_S))
        except TransformException as ex:
            self.get_logger().warn(
                f"odom->{msg.header.frame_id} TF unavailable: {ex}")
            return
        odom2lidar = PlanarTransform.fromTransform(tf.transform)
        grid2lidar = self.map2grid.inv() * self.map2odom * odom2lidar

        # (b) Convert (r, alpha) -> lidar (xL,yL) -> grid (xG,yG). Decimate via SCAN_STRIDE.
        n_full = len(msg.ranges)
        idx    = np.arange(0, n_full, SCAN_STRIDE)
        r      = np.asarray(msg.ranges, dtype=np.float64)[idx]
        a      = msg.angle_min + idx * msg.angle_increment
        # Require points to be in the map's valid range and finite (filter out inf/-inf/nan). This also
        valid  = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        if not valid.any():
            return
        r, a = r[valid], a[valid]
        xG, yG = self._convert_lidar_to_grid(r, a, grid2lidar)

        # valid = (xG >= 0) & (xG < self.nearest_dist.shape[1] * self.map_res) & \
        #         (yG >= 0) & (yG < self.nearest_dist.shape[0] * self.map_res)

        # (c) Nearest wall per scan pt. Pixel idx (u, v) = floor(x/res), floor(y/res).
        scan_xy = np.column_stack((xG, yG))
        wall_xy, dist_xy = self._get_nearest_wall(xG, yG)   # (N, 2) grid-frame xy of nearest wall

        # Ignore scan pts whose nearest wall is too far away
        # valid = self.nearest_dist[v, u] <= OUTLIER_DIST_THRESHOLD_M
        # scan_xy = scan_xy[valid]
        # wall_xy = wall_xy[valid]

        # (d) Pub walls (cached) + scan->wall pairs together so both stay latched.
        pairs_marker = self._make_lines_marker(
            scan_xy, wall_xy, ns='scan_wall_pairs', frame='grid',
            timestamp=msg.header.stamp,
            color=(0.0, 1.0, 0.0, 0.8), scale=0.01)
        self._publish_markers([self._walls_marker, pairs_marker])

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

    def _precompute_nearest_walls(self, walls: np.ndarray, res: float) -> None:
        """Per-cell nearest-wall lookup. Sets self.nearest_walls and .nearest_dist.

        For every grid cell, stores the grid-frame (x,y) of the closest wall
        point and the euclidean distance to it [m].

        Uses scipy.ndimage.distance_transform_edt with walls as background
        (=0) and non-walls as foreground (=1). With sampling=res, the returned
        distance is already in meters; indices are integer pixel coords (v,u).
        For wall cells, distance=0 and indices point back to themselves.
        """
        if not walls.any():
            self.nearest_walls = None
            self.nearest_dist  = None
            return

        dist_m, idx = sp.ndimage.distance_transform_edt(
            ~walls, return_indices=True, sampling=res)

        # idx shape (2, H, W): [0]=row(v) of nearest wall, [1]=col(u).
        v_nrst, u_nrst = idx[0], idx[1]
        xs = (u_nrst + 0.5) * res
        ys = (v_nrst + 0.5) * res

        self.nearest_walls = np.stack((xs, ys), axis=-1)  # (H, W, 2)
        self.nearest_dist  = dist_m                        # (H, W) [m]


    def cb_map(self, mapmsg: OccupancyGrid) -> None:
        """/map cb: broadcast static map->grid TF, find wall points, publish viz."""
        # Grab the map info.
        width    = mapmsg.info.width
        height   = mapmsg.info.height
        res      = mapmsg.info.resolution
        map2grid = PlanarTransform.fromPose(mapmsg.info.origin)
        self.map_res  = res
        self.map2grid = map2grid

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

        # Step 6: precompute nearest wall (x,y) + distance for every grid cell.
        self._precompute_nearest_walls(walls, res)

        # Grid-frame coords of wall cell centers: (u+0.5)*res, (v+0.5)*res.
        u = self.wallpts.col
        v = self.wallpts.row
        xs = (u + 0.5) * res
        ys = (v + 0.5) * res
        wall_xy = np.column_stack((xs, ys))

        # Cache walls marker so cb_scan can re-publish it alongside scan->wall pairs.
        self._walls_marker = self._make_points_marker(
            wall_xy, ns='walls', frame='grid', timestamp=mapmsg.header.stamp)
        self._publish_markers([self._walls_marker])

        # Report.
        self.get_logger().info(
            "Received %dx%d map at resolution %4.3fm -> %5.3fm x %5.3fm" %
            (width, height, res, res * width, res * height))
        self.get_logger().info("Broadcast the map2grid TF of %s" % map2grid)
        self.get_logger().info(
            f"Found {wall_xy.shape[0]} wall points; "
            f"nearest-wall lookup ready (max dist {self.nearest_dist.max():.2f} m)"
        )

    def _make_points_marker(self, points, ns: str = 'points',
                            frame: str = 'grid', timestamp=None,
                            color=(0.0, 0.0, 1.0, 1.0),
                            scale: float = 0.03) -> Marker:
        """Build a POINTS Marker from a list/array of (x,y) points."""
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
        return m

    def _make_lines_marker(self, p1s, p2s, ns: str = 'lines',
                           frame: str = 'grid', timestamp=None,
                           color=(0.0, 1.0, 0.0, 1.0),
                           scale: float = 0.01) -> Marker:
        """Build a LINE_LIST Marker from paired (start, end) points."""
        if timestamp is None:
            timestamp = self.get_clock().now().to_msg()

        m = Marker()
        m.header.stamp    = timestamp
        m.header.frame_id = frame
        m.ns     = ns
        m.id     = 0
        m.action = Marker.ADD
        m.type   = Marker.LINE_LIST
        m.pose   = Pose()
        # LINE_LIST: only scale.x (line width) is honored.
        m.scale  = Vector3(x=scale, y=0.0, z=0.0)
        m.color  = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
        pts = []
        for p1, p2 in zip(p1s, p2s):
            pts.append(Point(x=float(p1[0]), y=float(p1[1]), z=0.0))
            pts.append(Point(x=float(p2[0]), y=float(p2[1]), z=0.0))
        m.points = pts
        return m

    def _publish_markers(self, markers: list[Marker]) -> None:
        """Pub a list of Markers as a single MarkerArray."""
        arr = MarkerArray()
        arr.markers.extend(markers)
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
