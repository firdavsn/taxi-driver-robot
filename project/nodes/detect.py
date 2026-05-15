"""
detect.py

Detector node. Scan -> other-bot lidar-tower centers; future: camera ->
ArUco. Pubs /robot_detections w/ rolling-window debounce so stable
detections don't flicker across scan jitter.

Node:        /detect
Subscribe:   /scan, /pose_estimate, /map (TRANSIENT_LOCAL)
Publish:     /robot_detections          (PoseArray, map frame)
             /robot_detections_markers  (MarkerArray, RVIZ overlay)
"""
import traceback
from collections import deque
from math import cos, sin

import numpy as np

import rclpy
from rclpy.node                 import Node as RclpyNode
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup
from rclpy.qos                  import QoSProfile, DurabilityPolicy

from geometry_msgs.msg          import Pose, PoseArray, PoseStamped
from nav_msgs.msg               import OccupancyGrid
from sensor_msgs.msg            import LaserScan
from visualization_msgs.msg     import MarkerArray

from shared169.planartransform  import PlanarTransform

from project.config import DETECTOR_CONFIG, MAP_CONFIG
from project.lowlevel.robot_detect import check_for_semicircles_kasa
from project.lowlevel.world    import OccupancyGridWorld
from project.nodes.util         import MarkersCreator, ORANGE, TRANSLUCENT


class DetectorNode(RclpyNode):
    """Detect other-bot lidar towers; pub PoseArray of map-frame centers."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.cfg = DETECTOR_CONFIG
        self.pose: PlanarTransform | None = None
        # Static-map EDT world; None until /map arrives. dist_at_batch
        # used in _filter_near_walls to drop wall-corner false positives.
        self.world: OccupancyGridWorld | None = None
        # (t_ns, cx, cy) entries; pruned by detection_ttl_s on each cb_scan.
        self._window: deque = deque()

        slowgroup = MutuallyExclusiveCallbackGroup()

        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        self.pub = self.create_publisher(PoseArray, 'robot_detections', 10)
        # RVIZ overlay: translucent orange POINTS @ body_radius_m so you
        # can eyeball whether walls/clutter are false-positively detected.
        self.pub_markers = self.create_publisher(
            MarkerArray, 'robot_detections_markers', 1)
        self.create_subscription(
            PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1, callback_group=slowgroup)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, latched_qos)

        self.get_logger().info(
            f"DetectorNode running "
            f"(tower={self.cfg.robot_tower_radius_m:.3f}m, "
            f"body={self.cfg.robot_body_radius_m:.2f}m, "
            f"ttl={self.cfg.detection_ttl_s:.1f}s)")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Callbacks ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        self.pose = PlanarTransform.fromPose(msg.pose)

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build static-map EDT world (used by _filter_near_walls)."""
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Treat unknown (-1) as occupied; >= wall_threshold_pct is wall.
        occupied = (data < 0) | (data >= MAP_CONFIG.wall_threshold_pct)
        # clearance_m=0 -> we only need .dist (EDT); free_mask unused here.
        self.world = OccupancyGridWorld.build(
            occupied, info.resolution,
            (info.origin.position.x, info.origin.position.y),
            clearance_m=0.0)
        self.get_logger().info(
            f"static EDT ready ({W}x{H} @ {info.resolution:.3f}m) -- "
            f"filtering dets w/in {self.cfg.wall_filter_dist_m:.2f}m of walls")

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: project -> rasterize -> detect -> filter -> merge -> pub."""
        if self.pose is None:
            return
        xm, ym = self._project(msg)
        mask, origin = self._rasterize(xm, ym)
        fresh = check_for_semicircles_kasa(
            mask, self.cfg.mask_res_m, origin, self.cfg.robot_tower_radius_m)
        fresh = self._filter_near_walls(fresh)
        now_ns = self.get_clock().now().nanoseconds
        self._update_window(now_ns, fresh)
        self._publish(msg.header.stamp)
        self._publish_markers(msg.header.stamp)

    # ---- Math helpers -------------------------------------------------

    def _project(self, scan: LaserScan) -> tuple[np.ndarray, np.ndarray]:
        """Polar scan -> (xm, ym) world-frame hit pts via stashed pose."""
        r = np.asarray(scan.ranges, dtype=np.float32)
        phi = scan.angle_min + np.arange(r.size, dtype=np.float32) * scan.angle_increment
        valid = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
        xb = r[valid] * np.cos(phi[valid])
        yb = r[valid] * np.sin(phi[valid])
        c, s = cos(self.pose.theta()), sin(self.pose.theta())
        xm = self.pose.x() + c * xb - s * yb
        ym = self.pose.y() + s * xb + c * yb
        return xm, ym

    def _filter_near_walls(self, dets: list[tuple[float, float, float]]
                           ) -> list[tuple[float, float, float]]:
        """Drop dets w/in cfg.wall_filter_dist_m of any static wall.

        A real robot's center can't sit closer to a wall than its body
        radius (chassis would intersect it); the common false-positive is
        a wall corner/edge fit as a semicircle. No-op until /map arrives.
        """
        if self.world is None or not dets:
            return dets
        xs = np.asarray([d[0] for d in dets], dtype=np.float64)
        ys = np.asarray([d[1] for d in dets], dtype=np.float64)
        # OOB cells -> 0.0 (also filtered out by the threshold below).
        dist = self.world.dist_at_batch(xs, ys)
        keep = dist >= self.cfg.wall_filter_dist_m
        dropped = int((~keep).sum())
        if dropped:
            self.get_logger().debug(
                f"wall filter dropped {dropped}/{len(dets)} det(s)")
        return [d for d, k in zip(dets, keep) if k]

    def _rasterize(self, xm: np.ndarray, ym: np.ndarray
                   ) -> tuple[np.ndarray, tuple[float, float]]:
        """World pts -> bot-centered binary mask + origin (world coords)."""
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

    def _update_window(self, now_ns: int,
                       fresh: list[tuple[float, float, float]]) -> None:
        """Drop stale entries; NMS-merge fresh dets (refresh timestamps).

        Refresh-on-merge: stable robots seen every scan keep getting their
        timestamp bumped, so they don't age out. New dets > nms_merge_dist
        from existing append as fresh entries.
        """
        ttl_ns = int(self.cfg.detection_ttl_s * 1e9)
        cutoff = now_ns - ttl_ns
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()
        merge_d2 = self.cfg.nms_merge_dist_m ** 2
        existing = list(self._window)
        self._window.clear()
        for cx, cy, _r in fresh:
            for i, (t, ex, ey) in enumerate(existing):
                if (ex - cx) ** 2 + (ey - cy) ** 2 < merge_d2:
                    existing[i] = (now_ns, ex, ey)  # refresh timestamp
                    break
            else:
                existing.append((now_ns, float(cx), float(cy)))
        # Restore ordered by timestamp (oldest first) so popleft drops stale.
        existing.sort(key=lambda e: e[0])
        self._window.extend(existing)

    def _publish(self, stamp) -> None:
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        for _, cx, cy in self._window:
            p = Pose()
            p.position.x = cx
            p.position.y = cy
            p.orientation.w = 1.0
            msg.poses.append(p)
        self.pub.publish(msg)

    def _publish_markers(self, stamp) -> None:
        """RVIZ overlay: translucent orange POINTS at each detection.

        Single POINTS marker; pt diameter = 2 * robot_body_radius_m so dots
        match the chassis envelope the planner inflates to + autodrive
        gates on. Always re-published (incl. empty) so RVIZ clears stale
        dots when detections age out.
        """
        pts = [(cx, cy) for _, cx, cy in self._window]
        diam = 2.0 * self.cfg.robot_body_radius_m
        mc = MarkersCreator(self)
        mc.add_points(
            pts, ns='robot_detections', id=0,
            frame_id='map', stamp=stamp,
            size=diam,
            color=(ORANGE[0], ORANGE[1], ORANGE[2], TRANSLUCENT))
        mc.publish(self.pub_markers)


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
