#!/usr/bin/env python3
"""
localize.py

Localization ROS2 node. Owns the map->odom frame transform; updates it from
lidar scan matching. Currently still a constant -- Step 8 will fill in the
delta computation.

Node:         /localize
Subscribe:    /odom                          nav_msgs/Odometry
              /scan                          sensor_msgs/LaserScan
              /initialpose                   geometry_msgs/PoseWithCovarianceStamped
              /map                           nav_msgs/OccupancyGrid (Transient Local)
TF Listen:    odom -> base, odom -> <lidar_frame>
TF Broadcast: map -> odom                    geometry_msgs/TransformStamped
              map -> grid (static)           geometry_msgs/TransformStamped
Publish:      /visualization_marker_array    visualization_msgs/MarkerArray

Callback groups:
  - fastgroup (MutuallyExclusive): /odom (50 Hz, time-critical)
  - slowgroup (MutuallyExclusive): /scan, /initialpose
"""
import traceback

import numpy as np
import scipy as sp
import scipy.sparse # noqa: F401 -- registers sp.sparse
import scipy.ndimage # noqa: F401 -- registers sp.ndimage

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

from geometry_msgs.msg          import (TransformStamped, PoseWithCovarianceStamped, PoseStamped,
                                        Point, Vector3, Pose)
from nav_msgs.msg               import Odometry, OccupancyGrid
from sensor_msgs.msg            import LaserScan
from std_msgs.msg               import ColorRGBA
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import WALL_THRESHOLD, OUTLIER_DIST_THRESHOLD_M, T_LOCALIZE, SCAN_STRIDE, \
    DAMPEN_LOCALIZATION_WHEN_SPINNING, WEIGHTED_SCAN



# TF lookup timeout for odom->lidar at scan timestamp.
TF_LOOKUP_TIMEOUT_S = 0.2


class LocalizeNode(Node):
    """Localize: /odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener & broadcaster, callback groups, and state."""
        super().__init__(name)

        # Map-to-odom transform. TODO: adjust over time (Step 8).
        self.map2odom = PlanarTransform.unity()

        # Wall points (sparse mask, row=v, col=u in grid frame). Set in cb_map.
        self.wallpts: sp.sparse.coo_matrix | None = None
        self.map_res: float = 0.0   # m/pixel, set in cb_map

        # Nearest-wall lookup (Step 6). Set in _precompute_nearest_walls.
        self.nearest_walls: np.ndarray | None = None  # (H, W, 2) grid-frame (x,y)
        self.nearest_dist:  np.ndarray | None = None  # (H, W) distance [m]

        # map -> grid TF (saved in cb_map; needed by cb_scan to compose
        # grid -> lidar). Cached walls Marker is re-sent every scan so RViz
        # keeps it visible alongside the live scan-wall pairs.
        self.map2grid: PlanarTransform | None = None
        self._walls_marker: Marker | None = None

        # Initialize linear and angular velocities
        self.v = 0
        self.w = 0

        self.lidar_scan_t = 0 # The time of the previous lidar scan, used to compute dt for the localization update

        # Callback groups: fast for /odom; slow for /scan & /initialpose.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        # TF broadcasters for map->odom (non-static) and map->grid (static).
        self.tfbroadcaster       = tf2_ros.TransformBroadcaster(self)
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

        # Map sub: TRANSIENT_LOCAL so we get the latched message on connect.
        qos_profile = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 depth=1)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, qos_profile)

        # Publisher
        # MarkerArray pub for debug viz (walls + scan-wall pairs).
        self.pubmarker = self.create_publisher(
            MarkerArray, '/visualization_marker_array', qos_profile)
        self.pubpose = self.create_publisher(
            PoseStamped, '/pose_estimate', 1)

        # TF listener (own thread) -- used for odom->base & odom->lidar lookups.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info("Localize running")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    # ---- Callbacks (high-level pipelines) ------------------------------------

    def cb_odom(self, msg: Odometry) -> None:
        """/odom cb: stub for now (pose republish lands here in Step 9)."""
        # For Step 9: republish the current pose estimate as a PoseStamped.
        pose_estimate = PoseStamped()
        pose_estimate.header.stamp    = msg.header.stamp
        pose_estimate.header.frame_id = 'map'
        pose_estimate.pose            = self.map2odom * PlanarTransform.fromPose(msg.pose.pose)
        pose_estimate.pose = pose_estimate.pose.toPose()
        self.v = msg.twist.twist.linear.x
        self.w = msg.twist.twist.angular.z
        self.pubpose.publish(pose_estimate)


    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb (Step 7 a-e): match scan pts to walls, viz, broadcast."""
        # (e) Always broadcast -- even if pairing fails.
        # self._broadcast_map2odom(msg.header.stamp)
        current_time_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        dt = current_time_s - self.lidar_scan_t # dt ~ 0.13s typically
        self.lidar_scan_t = current_time_s

        if not self._map_ready():
            self._broadcast_map2odom(msg.header.stamp)  # keep broadcasting even if not ready
            return

        # (a) grid -> lidar, using TF at the scan timestamp.
        grid2lidar = self._lookup_grid2lidar(
            msg.header.stamp, msg.header.frame_id)
        if grid2lidar is None:
            return

        # (b) Decimate, validate ranges, polar -> grid.
        scan_xy = self._scan_in_grid(msg, grid2lidar)
        if scan_xy is None:
            return

        # (c) Pair w/ nearest wall + outlier split (Localization.pdf 1.4).
        scan_good, wall_good, scan_bad, wall_bad = self._pair_with_walls(scan_xy)

        # (d) Walls + green good pairs + red outliers, single MarkerArray.
        self._publish_scan_viz(scan_good, wall_good, scan_bad, wall_bad, msg.header.stamp)

        # Compute delta shift for map->odom
        delta = self._compute_localization_delta(scan_good, wall_good, weighted_scan=WEIGHTED_SCAN)
        
        # Scale the transform by an update fraction = dt/T_LOCALIZE
        full_delta_transform = PlanarTransform.basic(delta[0], delta[1], delta[2])

        t_localize = T_LOCALIZE
        if DAMPEN_LOCALIZATION_WHEN_SPINNING:
            # As w increases, dampen the update fraction
            t_localize = T_LOCALIZE * (1 + abs(self.w))  # Increase time constant with angular velocity
        update_fraction = min(1.0, dt / t_localize)  # Cap at 1.0 to avoid overshooting

        delta_step = full_delta_transform.scale(update_fraction)

        # Update the map2odom by prepending the small step
        self.map2odom = delta_step * self.map2odom

        # Broadcast with the timestamp from the scan message
        self._broadcast_map2odom(msg.header.stamp)
        # self.get_logger().info(f"dt: {dt}")

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """/initialpose cb: reset map2odom so base in map matches the desired pose.

        Incoming pose may be in any frame (header.frame_id) -- convert to map
        first (identity when frame == 'map'). Then back out map2odom from the
        current odom->base:
            base_in_map = map2odom * odom2base
            => map2odom = base_in_map * odom2base.inv()
        """
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Initial pose has empty frame_id -- dropping")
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

    def cb_map(self, mapmsg: OccupancyGrid) -> None:
        """/map cb: broadcast static map->grid, find walls, precompute LUT, viz."""
        # Map info + static map->grid TF.
        width, height = mapmsg.info.width, mapmsg.info.height
        res           = mapmsg.info.resolution
        map2grid      = PlanarTransform.fromPose(mapmsg.info.origin)
        self.map_res, self.map2grid = res, map2grid
        self._broadcast_map2grid(map2grid, mapmsg.header.stamp)

        # Wall mask -> sparse storage -> Step 6 nearest-wall LUT.
        walls = self._extract_walls_mask(mapmsg)
        self.wallpts = sp.sparse.coo_matrix(walls.astype(np.uint8))
        self._precompute_nearest_walls(walls, res)

        # Wall-point viz (cached so cb_scan can re-publish with each scan).
        wall_xy = self._wall_xy_from_sparse(self.wallpts, res)
        self._walls_marker = self._make_points_marker(
            wall_xy, ns='walls', frame='grid', timestamp=mapmsg.header.stamp)
        self._publish_markers([self._walls_marker])

        self.get_logger().info(
            "Received %dx%d map at resolution %4.3fm -> %5.3fm x %5.3fm" %
            (width, height, res, res * width, res * height))
        self.get_logger().info("Broadcast the map2grid TF of %s" % map2grid)
        self.get_logger().info(
            f"Found {wall_xy.shape[0]} wall points; "
            f"nearest-wall lookup ready (max dist {self.nearest_dist.max():.2f} m)"
        )
    # ---- Localizaation helpers -------------------------------------------------------

    def _form_localize_J(self, p: np.ndarray, r: np.ndarray, a: np.ndarray) -> np.ndarray:
        """
        Form the Jacobian matrix J for the localization optimization problem.

        Each row of J corresponds to:

        (px - rx, py - ry, rxpy - rypx) / ||p - r||, 
        where (px, py) are the wall points and (rx, ry) are the scan points.
        """
        # return -np.eye(2 * num_pts)
        num_pts = r.shape[0]
        J = np.zeros((num_pts, 3))
        J[:, 0] = (p[:, 0] - r[:, 0]) / a
        J[:, 1] = (p[:, 1] - r[:, 1]) / a
        J[:, 2] = (r[:, 0] * p[:, 1] - r[:, 1] * p[:, 0]) / a
        return J

    def _compute_localization_delta(
        self, scan_good: np.ndarray, wall_good: np.ndarray, weighted_scan: bool = True) -> None:
        """
        Compute delta shift for map->odom from good scan-wall pairs; broadcast.
        
        """
        if scan_good.shape[0] == 0:
            return np.array([0.0, 0.0, 0.0])  # No good pairs; no shift
        
        p = wall_good
        r = scan_good
        
        # e = a-J*delta
        # a = vstack of norms of wall_good - scan_good
        a = np.linalg.norm(p - r, axis=1)
        J = self._form_localize_J(p, r, a)
        
        if weighted_scan:
            D = np.diag(a)
            return np.linalg.pinv(D @ J) @ (D @ a)
        else:
            return np.linalg.pinv(J) @ a

    # ---- TF / state helpers --------------------------------------------------

    def _map_ready(self) -> bool:
        """True iff cb_map has populated everything cb_scan needs."""
        return (self.nearest_walls is not None
                and self.map2grid is not None
                and self._walls_marker is not None)

    def _broadcast_map2odom(self, timestamp) -> None:
        """Send the (current) map->odom TF with the given timestamp."""
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'odom'
        trans.transform       = self.map2odom.toTransform()
        self.tfbroadcaster.sendTransform(trans)

    def _broadcast_map2grid(self, map2grid: PlanarTransform, timestamp) -> None:
        """Send the static map->grid TF (latched via static broadcaster)."""
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'grid'
        trans.transform       = map2grid.toTransform()
        self.statictfbroadcaster.sendTransform(trans)

    def _lookup_grid2lidar(self, stamp, lidar_frame: str
                           ) -> PlanarTransform | None:
        """Compose grid->lidar at the scan stamp; None if TF unavailable.

            grid->lidar = grid->map * map->odom * odom->lidar
                        = map2grid.inv() * map2odom * odom2lidar
        """
        try:
            tf = self.tfBuffer.lookup_transform(
                'odom', lidar_frame, Time.from_msg(stamp),
                timeout=Duration(seconds=TF_LOOKUP_TIMEOUT_S))
        except TransformException as ex:
            self.get_logger().warn(f"odom->{lidar_frame} TF unavailable: {ex}")
            return None
        odom2lidar = PlanarTransform.fromTransform(tf.transform)
        return self.map2grid.inv() * self.map2odom * odom2lidar

    # ---- Scan helpers --------------------------------------------------------

    def _scan_in_grid(self, msg: LaserScan, grid2lidar: PlanarTransform
                      ) -> np.ndarray | None:
        """Decimate, range-validate, polar -> lidar -> grid. Returns (N, 2) or None."""
        n_full = len(msg.ranges)
        idx    = np.arange(0, n_full, SCAN_STRIDE)
        r      = np.asarray(msg.ranges, dtype=np.float64)[idx]
        a      = msg.angle_min + idx * msg.angle_increment
        valid  = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        if not valid.any():
            return None
        r, a   = r[valid], a[valid]
        xG, yG = self._convert_lidar_to_grid(r, a, grid2lidar)
        return np.column_stack((xG, yG))

    def _convert_lidar_to_grid(self, r: np.ndarray, a: np.ndarray,
                               grid2lidar: PlanarTransform
                               ) -> tuple[np.ndarray, np.ndarray]:
        """Polar (r, alpha) -> lidar (xL, yL) -> grid (xG, yG). Vectorized."""
        xL = r * np.cos(a)
        yL = r * np.sin(a)
        s, c = grid2lidar.sin(), grid2lidar.cos()
        xG = grid2lidar.x() + c * xL - s * yL
        yG = grid2lidar.y() + s * xL + c * yL
        return xG, yG

    def _lookup_nearest_walls(self, scan_xy: np.ndarray
                              ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized nearest-wall lookup for (N, 2) grid-frame scan pts.

        OOB scan pts are clipped to the nearest map-edge cell -- line direction
        is roughly right; long lines visibly flag mismatches and the outlier
        threshold prunes them out of the localization.

        Returns: ((N, 2) wall xy in grid frame, (N,) distance [m])
        """
        res  = self.map_res
        H, W = self.nearest_dist.shape
        u = np.clip((scan_xy[:, 0] / res).astype(np.int64), 0, W - 1)
        v = np.clip((scan_xy[:, 1] / res).astype(np.int64), 0, H - 1)
        return self.nearest_walls[v, u], self.nearest_dist[v, u]

    def _pair_with_walls(self, scan_xy: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray,
                                    np.ndarray, np.ndarray]:
        """Find nearest wall per scan pt; split into matched vs outliers.

        Determines outliers
        Outlier criterion: 
            1. wall distance > threshold.
            2. scan pt outside the grid 

        Returns: (scan_goodcan, wall_goodall, scan_badcan, wall_badall) -- each (M, 2).
        """
        wall_xy, dists = self._lookup_nearest_walls(scan_xy)

        # Outliers = scan pts whose nearest wall is too far away, or out of the grid
        # 1. Check distance threshold
        in_threshold = dists <= OUTLIER_DIST_THRESHOLD_M

        # 2. Check grid boundaries
        max_x = self.nearest_dist.shape[1] * self.map_res
        max_y = self.nearest_dist.shape[0] * self.map_res

        in_bounds = (scan_xy[:, 0] >= 0.0) & (scan_xy[:, 0] <= max_x) & \
                    (scan_xy[:, 1] >= 0.0) & (scan_xy[:, 1] <= max_y)

        # 3. Combine
        good = in_threshold & in_bounds
        bad  = ~good
        
        return scan_xy[good], wall_xy[good], scan_xy[bad], wall_xy[bad]

    # ---- Map helpers ---------------------------------------------------------

    def _extract_walls_mask(self, mapmsg: OccupancyGrid) -> np.ndarray:
        """Wall mask: occupied cells adjacent to free space (4-connectivity)."""
        H, W = mapmsg.info.height, mapmsg.info.width
        grid = np.asarray(mapmsg.data, dtype=np.int8).reshape(H, W)
        occupied = grid > WALL_THRESHOLD
        free     = grid == 0
        # Vectorized 4-neighbor "has free neighbor" check via shifts.
        free_nbr = np.zeros_like(free)
        free_nbr[1:,  :] |= free[:-1, :]   # neighbor above (smaller v)
        free_nbr[:-1, :] |= free[1:,  :]   # neighbor below
        free_nbr[:,  1:] |= free[:, :-1]   # neighbor left
        free_nbr[:, :-1] |= free[:,  1:]   # neighbor right
        return occupied & free_nbr

    def _wall_xy_from_sparse(self, sparse_walls: sp.sparse.coo_matrix,
                             res: float) -> np.ndarray:
        """Grid-frame (x, y) of each wall cell center, from sparse mask."""
        u = sparse_walls.col
        v = sparse_walls.row
        return np.column_stack(((u + 0.5) * res, (v + 0.5) * res))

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

    # ---- Marker / publish helpers --------------------------------------------

    def _publish_scan_viz(self, scan_good: np.ndarray, wall_good: np.ndarray,
                          scan_bad: np.ndarray, wall_bad: np.ndarray,
                          timestamp) -> None:
        """Walls + green good pairs + red outliers, all in one MarkerArray."""
        markers: list[Marker] = [self._walls_marker]
        if scan_good.shape[0] > 0:
            markers.append(self._make_lines_marker(
                scan_good, wall_good, ns='scan_wall_pairs', frame='grid',
                timestamp=timestamp,
                color=(0.0, 1.0, 0.0, 0.8), scale=0.01))
        if scan_bad.shape[0] > 0:
            markers.append(self._make_lines_marker(
                scan_bad, wall_bad, ns='scan_wall_outliers', frame='grid',
                timestamp=timestamp,
                color=(1.0, 0.0, 0.0, 0.6), scale=0.01))
        self._publish_markers(markers)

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
