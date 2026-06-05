"""
detect.py

Scan -> other-bot lidar-tower centers w/ rolling-window debounce.

Node:        /detect
Subscribe:   /scanplus, /pose_estimate, /odom, /map (TRANSIENT_LOCAL)
Publish:     /robot_detections              PoseArray   (stability-gated)
             /robot_detections_markers      MarkerArray
             /raw_robot_detections          PoseArray   (pre-gate; FPs OK)
             /raw_robot_detections_markers  MarkerArray
"""
import time
import traceback
from collections import deque                 # kept for perf-instrumentation ring buffer
from math import cos, sin

import numpy as np

import rclpy
from rclpy.node                 import Node as RclpyNode
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup
from rclpy.qos                  import QoSProfile, DurabilityPolicy

from geometry_msgs.msg          import Pose, PoseArray, PoseStamped
from nav_msgs.msg               import OccupancyGrid, Odometry
from sensor_msgs.msg            import LaserScan
from visualization_msgs.msg     import MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import DETECTOR_CONFIG, MAP_CONFIG
from project.lowlevel.detection_tracker import DetectionTracker
from project.lowlevel.world    import OccupancyGridWorld
from project.nodes.util         import MarkersCreator, RED, TRANSLUCENT, GREEN


class DetectorNode(RclpyNode):
    """Detect other-bot lidar towers; pub PoseArray of map-frame centers."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.cfg = DETECTOR_CONFIG
        self.pose: PlanarTransform | None = None
        self.world: OccupancyGridWorld | None = None
        self._turn_until_ns: int = 0          # skip scans until this clock time

        # Tracker owns kasa fit + per-scan NMS + association + emission.
        self.tracker = DetectionTracker(
            self.cfg, lambda: self.get_clock().now().nanoseconds)

        # Perf instrumentation (rolling P50/P95 every 5s).
        self._cb_times_ms: deque = deque(maxlen=200)
        self._last_perf_log_s: float = 0.0

        slowgroup = MutuallyExclusiveCallbackGroup()
        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        self.pub = self.create_publisher(PoseArray, 'robot_detections', 10)
        self.pub_markers = self.create_publisher(
            MarkerArray, 'robot_detections_markers', 1)
        # Pre-gate dets for the collision check: FPs are cheaper than a crash.
        self.pub_raw = self.create_publisher(
            PoseArray, 'raw_robot_detections', 10)
        self.pub_raw_markers = self.create_publisher(
            MarkerArray, 'raw_robot_detections_markers', 1)
        self.create_subscription(
            PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(Odometry, 'odom', self.cb_odom, 10)
        self.create_subscription(
            LaserScan, 'scanplus', self.cb_scan, 1, callback_group=slowgroup)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, latched_qos)

        self.get_logger().info(
            f"DetectorNode running "
            f"(tower={self.cfg.robot_tower_radius_m:.3f}m, "
            f"body={self.cfg.robot_body_radius_m:.2f}m, "
            f"min_count={self.cfg.min_count}, "
            f"max_gap={self.cfg.max_gap_s:.2f}s, "
            f"drop_timeout={self.cfg.track_drop_timeout_s:.2f}s)")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Callbacks ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        self.pose = PlanarTransform.fromPose(msg.pose)

    def cb_odom(self, msg: Odometry) -> None:
        """Latch a skip-deadline while rotating (pose lags => FP dets)."""
        if abs(msg.twist.twist.angular.z) >= self.cfg.turn_skip_wz_thresh:
            now_ns = self.get_clock().now().nanoseconds
            self._turn_until_ns = now_ns + int(self.cfg.turn_skip_cooldown_s * 1e9)

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build static-map EDT (used by _filter_near_walls_and_on_bot)."""
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Unknown (-1) -> occupied.
        occupied = (data < 0) | (data >= MAP_CONFIG.wall_threshold_pct)
        # clearance_m=0: only .dist (EDT) needed here.
        self.world = OccupancyGridWorld.build(
            occupied, info.resolution,
            (info.origin.position.x, info.origin.position.y),
            clearance_m=0.0)
        self.get_logger().info(
            f"static EDT ready ({W}x{H} @ {info.resolution:.3f}m) -- "
            f"filtering dets w/in {self.cfg.wall_filter_dist_m:.2f}m of walls")

    def cb_scan(self, msg: LaserScan) -> None:
        """/scanplus: project -> rasterize -> tracker.process -> wall filter -> pub."""
        if self.pose is None:
            return
        
        ### Raw bot detections
        
        t0 = time.perf_counter()
        xm, ym = self._project(msg)
        xm, ym = self._filter_points_near_walls(xm, ym)
        mask, origin = self._rasterize(xm, ym)
        raw = self.tracker.detect_in_mask(mask, self.cfg.mask_res_m, origin)
        raw = self._filter_near_walls_and_near_bot(raw)
        now_ns = self.get_clock().now().nanoseconds
    
        self._publish(self.pub_raw, msg.header.stamp, raw)
        self._publish_markers(self.pub_raw_markers, msg.header.stamp, raw,
                              ns='raw_robot_detections', color=RED)
        
        ### Stable bot detections
        
        # Skip while turning (+cooldown): pose lags heading => phantom bot dets.
        if self.get_clock().now().nanoseconds < self._turn_until_ns:
            return
        
        stable = self.tracker.update(now_ns, raw)
        self._publish(self.pub, msg.header.stamp, stable)
        self._publish_markers(self.pub_markers, msg.header.stamp, stable,
                              ns='robot_detections', color=GREEN)

        self._cb_times_ms.append((time.perf_counter() - t0) * 1000.0)
        self._maybe_log_perf()

    # ---- Math helpers -------------------------------------------------

    def _project(self, scan: LaserScan) -> tuple[np.ndarray, np.ndarray]:
        """Polar scan -> (xm, ym) world hit pts via stashed pose.

        Drops returns beyond cfg.scan_range_max_m before projecting (saves
        rasterize cost on far-field noise we'd never trust anyway).
        """
        r = np.asarray(scan.ranges, dtype=np.float32)
        phi = scan.angle_min + np.arange(r.size, dtype=np.float32) * scan.angle_increment
        valid = (np.isfinite(r)
                 & (r >= scan.range_min)
                 & (r <= min(scan.range_max, self.cfg.scan_range_max_m)))
        xb = r[valid] * np.cos(phi[valid])
        yb = r[valid] * np.sin(phi[valid])
        c, s = cos(self.pose.theta()), sin(self.pose.theta())
        xm = self.pose.x() + c * xb - s * yb
        ym = self.pose.y() + s * xb + c * yb
        return xm, ym

    def _filter_points_near_walls(self, xm: np.ndarray, ym: np.ndarray
                                  ) -> tuple[np.ndarray, np.ndarray]:
        """Static-map subtraction: drop scan points w/in cfg.wall_filter_dist_m of a
        static wall so wall returns never form clusters (kasa can't fit a phantom
        tower to a corner). No-op before /map EDT loads. OOB pts -> 0.0 => dropped."""
        if self.world is None or xm.size == 0:
            return xm, ym
        keep = self.world.dist_at_batch(xm, ym) >= self.cfg.wall_filter_dist_m
        return xm[keep], ym[keep]

    def _filter_near_walls_and_near_bot(self, dets: list[tuple[float, float, float]]
                           ) -> list[tuple[float, float, float]]:
        """Drop dets w/in cfg.robot_body_radius_m of our pose (FP on self) and --
        once the map is loaded -- w/in cfg.wall_filter_dist_m of static walls (FP
        corners). Self-filter needs pose only, so it runs even before /map arrives
        (else the bot's own returns leak as phantom enemy tracks at startup)."""
        if not dets:
            return dets
        xs = np.asarray([d[0] for d in dets], dtype=np.float64)
        ys = np.asarray([d[1] for d in dets], dtype=np.float64)

        # FP-on-self: pose guaranteed set (cb_scan early-returns if pose is None).
        dx = xs - self.pose.x()
        dy = ys - self.pose.y()
        keep_away_from_self = np.hypot(dx, dy) >= self.cfg.robot_body_radius_m

        # FP-on-walls: only once static EDT is built. OOB cells -> 0.0 => dropped.
        if self.world is not None:
            wall_dist = self.world.dist_at_batch(xs, ys)
            keep_away_from_walls = wall_dist >= self.cfg.wall_filter_dist_m
            self.get_logger().info(f"[detect] _filter_near_walls_and_near_bot: self.world is not None")
        else:
            keep_away_from_walls = np.ones(len(dets), dtype=bool)

        keep = keep_away_from_walls & keep_away_from_self

        dropped = int((~keep).sum())
        if dropped:
            self.get_logger().debug(
                f"detect filter dropped {dropped}/{len(dets)} det(s)")
        return [d for d, k in zip(dets, keep) if k]

    def _rasterize(self, xm: np.ndarray, ym: np.ndarray
                   ) -> tuple[np.ndarray, tuple[float, float]]:
        """World pts -> bot-centered binary mask + origin (world)."""
        cfg = self.cfg
        ox = self.pose.x() - cfg.mask_half_extent_m
        oy = self.pose.y() - cfg.mask_half_extent_m
        w = max(2, int(round(2.0 * cfg.mask_half_extent_m / cfg.mask_res_m)))
        mask = np.zeros((w, w), dtype=bool)
        us = ((xm - ox) / cfg.mask_res_m).astype(np.intp)
        vs = ((ym - oy) / cfg.mask_res_m).astype(np.intp)
        in_b = (us >= 0) & (us < w) & (vs >= 0) & (vs < w)
        mask[vs[in_b], us[in_b]] = True
        return mask, (ox, oy)

    def _publish(self, pub, stamp, dets: list) -> None:
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        for (cx, cy, _r) in dets:
            p = Pose()
            p.position.x = cx
            p.position.y = cy
            p.orientation.w = 1.0
            msg.poses.append(p)
        pub.publish(msg)

    def _publish_markers(self, pub, stamp, dets: list, *,
                         ns: str, color: tuple) -> None:
        """SPHERE_LIST @ body_radius_m. Always re-pubbed (incl. empty) to clear."""
        pts = [(cx, cy) for (cx, cy, _r) in dets]
        mc = MarkersCreator(self)
        mc.add_sphere_list(
            pts, ns=ns, id=0,
            frame_id='map', stamp=stamp,
            radius=self.cfg.robot_body_radius_m,
            color=(color[0], color[1], color[2], TRANSLUCENT))
        mc.publish(pub)

    def _maybe_log_perf(self) -> None:
        """Log P50/P95 cb_scan wall time every 5s. Drops if < 10 samples."""
        if len(self._cb_times_ms) < 10:
            return
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if now_s - self._last_perf_log_s < 5.0:
            return
        arr = np.asarray(self._cb_times_ms)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        self.get_logger().info(
            f"cb_scan perf: P50={p50:.2f}ms P95={p95:.2f}ms "
            f"(n={len(self._cb_times_ms)}, tracks={len(self.tracker._tracks)})")
        self._last_perf_log_s = now_s


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DetectorNode('detect')
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
