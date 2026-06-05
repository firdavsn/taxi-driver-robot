#!/usr/bin/env python3
"""
localize.py

Owns map->odom TF; updates from lidar scan-match.

Node:         /localize
Subscribe:    /odom, /scan, /initialpose, /map (TRANSIENT_LOCAL)
TF Listen:    odom -> base, odom -> <lidar_frame>
TF Broadcast: map -> odom; map -> grid (static)
Publish:      /visualization_marker_array, /pose
"""
import time
import traceback
from collections import deque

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
from std_msgs.msg               import Bool, ColorRGBA, Float32
from visualization_msgs.msg     import Marker, MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import LOCALIZE_CONFIG
from project.nodes.util         import MarkersCreator



TF_LOOKUP_TIMEOUT_S = 0.2


class LocalizeNode(Node):
    """/odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

        self.map2odom = PlanarTransform.unity()

        # Wall pts (sparse mask, row=v, col=u in grid frame); set in cb_map.
        self.wallpts: sp.sparse.coo_matrix | None = None
        self.map_res: float = 0.0

        self.nearest_walls: np.ndarray | None = None  # (H, W, 2) grid (x,y)
        self.nearest_dist:  np.ndarray | None = None  # (H, W) [m]

        # Cached walls Marker re-sent every scan so RViz keeps it visible.
        self.map2grid: PlanarTransform | None = None
        self._walls_marker: Marker | None = None

        self.v = 0
        self.w = 0

        self.lidar_scan_t = 0

        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        self.tfbroadcaster       = tf2_ros.TransformBroadcaster(self)
        self.statictfbroadcaster = StaticTransformBroadcaster(self)

        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)
        self.subinitialpose = self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10,
            callback_group=slowgroup)

        # TRANSIENT_LOCAL so we get the latched /map on connect.
        qos_profile = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 depth=1)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, qos_profile)

        self.pubmarker = self.create_publisher(
            MarkerArray, '/visualization_marker_array', qos_profile)
        self.pubpose = self.create_publisher(
            PoseStamped, '/pose', 1)
        self.pub_loc_error = self.create_publisher(Float32, '/loc_error', 1)
        self._loc_ready_published: bool = False
        # cb_scan timing diag (stride=1 latency check).
        self._cb_dur_window: deque = deque(maxlen=100)
        self._cb_scan_count: int = 0
        self.pub_loc_ready = self.create_publisher(
            Bool, '/loc_ready',
            QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1))

        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.get_logger().info("Localize running")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Callbacks (high-level pipelines) ------------------------------------

    def cb_odom(self, msg: Odometry) -> None:
        """/odom: republish pose in map frame as /pose."""
        pose = PoseStamped()
        pose.header.stamp    = msg.header.stamp
        pose.header.frame_id = 'map'
        pose.pose            = self.map2odom * PlanarTransform.fromPose(msg.pose.pose)
        pose.pose = pose.pose.toPose()
        self.v = msg.twist.twist.linear.x
        self.w = msg.twist.twist.angular.z
        self.pubpose.publish(pose)


    def cb_scan(self, msg: LaserScan) -> None:
        """/scan: pair pts -> walls, viz, broadcast map->odom."""
        t0 = time.perf_counter()
        current_time_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        dt = current_time_s - self.lidar_scan_t   # ~0.13s typical
        self.lidar_scan_t = current_time_s

        if not self._map_ready():
            self._broadcast_map2odom(msg.header.stamp)
            return

        grid2lidar = self._lookup_grid2lidar(
            msg.header.stamp, msg.header.frame_id)
        if grid2lidar is None:
            return

        scan_xy = self._scan_in_grid(msg, grid2lidar)
        if scan_xy is None:
            return

        scan_good, wall_good, scan_bad, wall_bad = self._pair_with_walls(scan_xy)

        # Inlier-fraction guard: inlier-only residual is bounded by outlier_dist_m,
        # so a grossly wrong pose that tightly fits a few beams still reads "good".
        # Require enough beams to actually match the map before trusting it; else
        # publish a large sentinel so the planner loc-gate stays closed.
        n_good = int(scan_good.shape[0])
        n_total = n_good + int(scan_bad.shape[0])
        inlier_frac = (n_good / n_total) if n_total > 0 else 0.0
        loc_good = n_good > 0 and inlier_frac >= LOCALIZE_CONFIG.min_inlier_frac
        inlier_err = (float(np.mean(np.linalg.norm(scan_good - wall_good, axis=1)))
                      if n_good > 0 else float('inf'))
        pub_err = inlier_err if loc_good else LOCALIZE_CONFIG.loc_bad_sentinel_m
        err_msg = Float32()
        err_msg.data = float(pub_err)
        self.pub_loc_error.publish(err_msg)
        if (loc_good and not self._loc_ready_published
                and inlier_err <= LOCALIZE_CONFIG.loc_err_ready_m):
            ready_msg = Bool()
            ready_msg.data = True
            self.pub_loc_ready.publish(ready_msg)
            self._loc_ready_published = True
            self.get_logger().info(
                f'loc_ready: mean_err={inlier_err:.4f} m, inlier_frac={inlier_frac:.2f}')

        self._publish_scan_viz(scan_good, wall_good, scan_bad, wall_bad, msg.header.stamp)

        delta = self._compute_localization_delta(
            scan_good, wall_good, weighted_scan=LOCALIZE_CONFIG.weighted_scan)

        full_delta_transform = PlanarTransform.basic(delta[0], delta[1], delta[2])

        t_localize = LOCALIZE_CONFIG.t_localize_s
        if LOCALIZE_CONFIG.dampen_when_spinning:
            t_localize = LOCALIZE_CONFIG.t_localize_s * (1 + LOCALIZE_CONFIG.dampen_spin_scale * abs(self.w))
        update_fraction = min(1.0, dt / t_localize)   # cap @ 1.0 -- no overshoot

        delta_step = full_delta_transform.scale(update_fraction)
        self.map2odom = delta_step * self.map2odom

        self._broadcast_map2odom(msg.header.stamp)

        self._cb_dur_window.append((time.perf_counter() - t0) * 1e3)   # ms
        self._cb_scan_count += 1
        if self._cb_scan_count % 50 == 0:
            w = self._cb_dur_window
            self.get_logger().info(
                f"[cb_scan timing] mean={sum(w)/len(w):.1f}ms max={max(w):.1f}ms "
                f"scan_dt={dt*1e3:.0f}ms n_pts={n_total}")

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """/initialpose: reset map2odom = base_in_map * odom2base.inv()."""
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
        """/map: broadcast static map->grid, find walls, precompute LUT, viz."""
        width, height = mapmsg.info.width, mapmsg.info.height
        res           = mapmsg.info.resolution
        map2grid      = PlanarTransform.fromPose(mapmsg.info.origin)
        self.map_res, self.map2grid = res, map2grid
        self._broadcast_map2grid(map2grid, mapmsg.header.stamp)

        walls = self._extract_walls_mask(mapmsg)
        self.wallpts = sp.sparse.coo_matrix(walls.astype(np.uint8))
        self._precompute_nearest_walls(walls, res)

        # Cached so cb_scan can re-pub w/ each scan.
        wall_xy = self._wall_xy_from_sparse(self.wallpts, res)
        mc = MarkersCreator(self)
        self._walls_marker = mc.add_points(
            wall_xy, ns='walls', frame_id='grid',
            stamp=mapmsg.header.stamp,
            color=(0.0, 0.0, 1.0, 1.0), size=0.03)
        mc.publish(self.pubmarker)

        self.get_logger().info(
            "Received %dx%d map at resolution %4.3fm -> %5.3fm x %5.3fm" %
            (width, height, res, res * width, res * height))
        self.get_logger().info("Broadcast the map2grid TF of %s" % map2grid)
        self.get_logger().info(
            f"Found {wall_xy.shape[0]} wall points; "
            f"nearest-wall lookup ready (max dist {self.nearest_dist.max():.2f} m)"
        )
    # ---- Localization helpers ------------------------------------------------

    def _form_localize_J(self, p: np.ndarray, r: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Jacobian rows: ((px-rx)/a, (py-ry)/a, (rx*py-ry*px)/a)."""
        num_pts = r.shape[0]
        J = np.zeros((num_pts, 3))
        J[:, 0] = (p[:, 0] - r[:, 0]) / a
        J[:, 1] = (p[:, 1] - r[:, 1]) / a
        J[:, 2] = (r[:, 0] * p[:, 1] - r[:, 1] * p[:, 0]) / a
        return J

    def _compute_localization_delta(
        self, scan_good: np.ndarray, wall_good: np.ndarray, weighted_scan: bool = True) -> None:
        """LSQ delta shift for map->odom from good scan-wall pairs."""
        if scan_good.shape[0] == 0:
            return np.array([0.0, 0.0, 0.0])

        p = wall_good
        r = scan_good
        # e = a - J*delta;  a = ||wall_good - scan_good||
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
        """Send map->odom TF w/ given stamp."""
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'odom'
        trans.transform       = self.map2odom.toTransform()
        self.tfbroadcaster.sendTransform(trans)

    def _broadcast_map2grid(self, map2grid: PlanarTransform, timestamp) -> None:
        """Send static map->grid TF (latched)."""
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'grid'
        trans.transform       = map2grid.toTransform()
        self.statictfbroadcaster.sendTransform(trans)

    def _lookup_grid2lidar(self, stamp, lidar_frame: str
                           ) -> PlanarTransform | None:
        """grid->lidar = map2grid.inv() * map2odom * odom2lidar. None if TF fail."""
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
        idx    = np.arange(0, n_full, LOCALIZE_CONFIG.scan_stride)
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
        """Vectorized nearest-wall lookup; OOB clipped to map edge.

        Returns: ((N, 2) wall xy in grid frame, (N,) dist [m]).
        """
        res  = self.map_res
        H, W = self.nearest_dist.shape
        u = np.clip((scan_xy[:, 0] / res).astype(np.int64), 0, W - 1)
        v = np.clip((scan_xy[:, 1] / res).astype(np.int64), 0, H - 1)
        return self.nearest_walls[v, u], self.nearest_dist[v, u]

    def _pair_with_walls(self, scan_xy: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray,
                                    np.ndarray, np.ndarray]:
        """Nearest wall per scan pt; split good vs outliers (dist > thresh OR OOB).

        Returns: (scan_good, wall_good, scan_bad, wall_bad) -- each (M, 2).
        """
        wall_xy, dists = self._lookup_nearest_walls(scan_xy)

        in_threshold = dists <= LOCALIZE_CONFIG.outlier_dist_m

        max_x = self.nearest_dist.shape[1] * self.map_res
        max_y = self.nearest_dist.shape[0] * self.map_res
        in_bounds = (scan_xy[:, 0] >= 0.0) & (scan_xy[:, 0] <= max_x) & \
                    (scan_xy[:, 1] >= 0.0) & (scan_xy[:, 1] <= max_y)

        good = in_threshold & in_bounds
        bad  = ~good
        return scan_xy[good], wall_xy[good], scan_xy[bad], wall_xy[bad]

    # ---- Map helpers ---------------------------------------------------------

    def _extract_walls_mask(self, mapmsg: OccupancyGrid) -> np.ndarray:
        """Wall mask: occupied cells adj to free (4-conn, vectorized via shifts)."""
        H, W = mapmsg.info.height, mapmsg.info.width
        grid = np.asarray(mapmsg.data, dtype=np.int8).reshape(H, W)
        occupied = grid > LOCALIZE_CONFIG.map.wall_threshold_pct
        free     = grid == 0
        free_nbr = np.zeros_like(free)
        free_nbr[1:,  :] |= free[:-1, :]
        free_nbr[:-1, :] |= free[1:,  :]
        free_nbr[:,  1:] |= free[:, :-1]
        free_nbr[:, :-1] |= free[:,  1:]
        return occupied & free_nbr

    def _wall_xy_from_sparse(self, sparse_walls: sp.sparse.coo_matrix,
                             res: float) -> np.ndarray:
        """Grid-frame (x, y) of each wall cell center, from sparse mask."""
        u = sparse_walls.col
        v = sparse_walls.row
        return np.column_stack(((u + 0.5) * res, (v + 0.5) * res))

    def _precompute_nearest_walls(self, walls: np.ndarray, res: float) -> None:
        """Per-cell nearest-wall LUT via scipy EDT (sampling=res, dist in m)."""
        if not walls.any():
            self.nearest_walls = None
            self.nearest_dist  = None
            return

        dist_m, idx = sp.ndimage.distance_transform_edt(
            ~walls, return_indices=True, sampling=res)

        # idx shape (2, H, W): [0]=row(v), [1]=col(u).
        v_nrst, u_nrst = idx[0], idx[1]
        xs = (u_nrst + 0.5) * res
        ys = (v_nrst + 0.5) * res

        self.nearest_walls = np.stack((xs, ys), axis=-1)
        self.nearest_dist  = dist_m

    # ---- Marker / publish helpers --------------------------------------------

    def _publish_scan_viz(self, scan_good: np.ndarray, wall_good: np.ndarray,
                          scan_bad: np.ndarray, wall_bad: np.ndarray,
                          timestamp) -> None:
        """Walls + green good pairs + red outliers, all in one MarkerArray."""
        mc = MarkersCreator(self)
        mc.add(self._walls_marker)
        if scan_good.shape[0] > 0:
            mc.add_line_list(scan_good, wall_good,
                             ns='scan_wall_pairs', frame_id='grid',
                             stamp=timestamp,
                             color=(0.0, 1.0, 0.0, 0.8), width=0.01)
        if scan_bad.shape[0] > 0:
            mc.add_line_list(scan_bad, wall_bad,
                             ns='scan_wall_outliers', frame_id='grid',
                             stamp=timestamp,
                             color=(1.0, 0.0, 0.0, 0.6), width=0.01)
        mc.publish(self.pubmarker)


def main(args: list[str] | None = None) -> None:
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
