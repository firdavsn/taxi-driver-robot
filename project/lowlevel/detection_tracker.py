"""
detection_tracker.py

Per-track NMS association of kasa dets -> stable /robot_detections.

Class owns: kasa/simple/hough semicircle fit (static), per-scan NMS,
per-track Hungarian association, presence/gap-gated emission.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from project.config import DetectorNodeConfig


Detection = tuple[float, float, float]   # (cx_world, cy_world, r_world)


@dataclass
class Track:
    """Per-opponent track: monotonic ID + history of matched (t_ns, x, y).

    last_seen_ns and latest_xy derive from history[-1] for convenience.
    """
    id: int
    history: list[tuple[int, float, float]]   # oldest-first
    created_ns: int

    @property
    def last_seen_ns(self) -> int:
        return self.history[-1][0]

    @property
    def latest_xy(self) -> tuple[float, float]:
        _, x, y = self.history[-1]
        return (x, y)


class DetectionTracker:
    """Per-track NMS association of kasa dets. NOT thread-safe; assumes the
    /scan callback owns all mutation (DetectorNode uses rclpy.spin =
    single-threaded executor)."""

    # ---- Class-level kasa/morph tuning constants (preserved from
    # robot_detect.py for tune_robot_detect.py parameter sweeps). ----
    _SIMPLE_KERNEL_PX:   int   = 3
    _KASA_RMS_MAX_M:     float = 0.025
    _HOUGH_UPSCALE:      int   = 4
    _HOUGH_DILATE_PX:    int   = 3
    _HOUGH_PARAM1:       int   = 50
    _HOUGH_PARAM2:       int   = 10
    _MIN_CLUSTER_CELLS:  int   = 2
    _MAX_CLUSTER_CELLS:  int   = 25
    _MAX_BBOX_FACTOR:    float = 2.5

    # ---- Algorithm constants (used by _associate, added in Task 7) --------
    _MASKED_COST:        float = 1e9         # Hungarian "this pair masked"
                                              # sentinel; safe for N,M <= 5
                                              # per max_tracked_robots cap

    # ---- Construction -----------------------------------------------------

    def __init__(self, cfg: "DetectorNodeConfig",
                 get_t_ns: Callable[[], int]) -> None:
        """get_t_ns is a clock seam: tests pass a counter, node passes
        `lambda: self.get_clock().now().nanoseconds`."""
        self.cfg = cfg
        self._get_t_ns = get_t_ns
        # Precompute *_ns from *_s once.
        self._assoc_dist_m       = cfg.assoc_dist_m
        self._max_gap_ns         = int(cfg.max_gap_s              * 1e9)
        self._track_history_ns   = int(cfg.track_history_window_s * 1e9)
        self._track_drop_ns      = int(cfg.track_drop_timeout_s   * 1e9)
        self._tracks: list[Track] = []
        self._next_id: int = 0

    # ---- Per-scan NMS -----------------------------------------------------

    def _per_scan_nms(self, fresh: list[Detection]) -> list[Detection]:
        """Greedy first-pass NMS within one scan; preserves input order.

        Two dets with centers < per_scan_nms_dist_m apart -> keep the
        earlier one only. Catches kasa-split-into-2 on a single tower.
        """
        accepted: list[Detection] = []
        d_min = self.cfg.per_scan_nms_dist_m
        for det in fresh:
            ok = True
            for prev in accepted:
                if (det[0] - prev[0]) ** 2 + (det[1] - prev[1]) ** 2 \
                        < d_min * d_min:
                    ok = False
                    break
            if ok:
                accepted.append(det)
        return accepted

    # ---- Association ------------------------------------------------------

    def _spawn(self, t_ns: int, x: float, y: float) -> None:
        """Create a new Track with monotonic id."""
        self._tracks.append(Track(
            id=self._next_id, history=[(t_ns, x, y)], created_ns=t_ns))
        self._next_id += 1

    def _associate(self, t_ns: int, fresh: list[Detection]) -> None:
        """Hungarian fresh -> tracks within assoc_dist_m; unmatched fresh
        spawn new tracks; unmatched tracks survive unchanged."""
        if not fresh:
            return
        if not self._tracks:
            for (x, y, _r) in fresh:
                self._spawn(t_ns, x, y)
            return

        # Anchor each track at its raw latest matched position (no smoothing).
        track_xys = np.array([tr.latest_xy for tr in self._tracks])
        fresh_xys = np.array([(f[0], f[1]) for f in fresh])

        cost = cdist(fresh_xys, track_xys)
        cost[cost > self._assoc_dist_m] = self._MASKED_COST

        fresh_idx, track_idx = linear_sum_assignment(cost)

        matched_fresh: set[int] = set()
        for fi, ti in zip(fresh_idx, track_idx):
            if cost[fi, ti] >= self._MASKED_COST:
                continue
            x, y, _r = fresh[fi]
            self._tracks[ti].history.append((t_ns, x, y))
            matched_fresh.add(int(fi))

        for fi, (x, y, _r) in enumerate(fresh):
            if fi in matched_fresh:
                continue
            self._spawn(t_ns, x, y)

    # ---- Pruning ----------------------------------------------------------

    def _prune(self, t_ns: int) -> None:
        """Drop history entries older than track_history_window_s; drop
        whole tracks whose last_seen is older than track_drop_timeout_s."""
        history_cutoff = t_ns - self._track_history_ns
        drop_cutoff    = t_ns - self._track_drop_ns
        for tr in self._tracks:
            tr.history = [h for h in tr.history if h[0] >= history_cutoff]
        self._tracks = [tr for tr in self._tracks
                        if tr.history and tr.history[-1][0] >= drop_cutoff]

    # ---- Emission ---------------------------------------------------------

    def _emit_stable(self, t_ns: int) -> list[Detection]:
        """Emit latest matched position for each track passing the
        min_count + staleness + max-gap gates. Sorted by track id;
        capped at max_tracked_robots."""
        out: list[tuple[int, float, float]] = []
        for tr in self._tracks:
            if len(tr.history) < self.cfg.min_count:
                continue
            if t_ns - tr.last_seen_ns > self._max_gap_ns:
                continue
            gaps_ok = all(
                tr.history[i + 1][0] - tr.history[i][0] <= self._max_gap_ns
                for i in range(len(tr.history) - 1))
            if not gaps_ok:
                continue
            x, y = tr.latest_xy
            out.append((tr.id, x, y))
        out.sort(key=lambda o: o[0])
        out = out[:self.cfg.max_tracked_robots]
        r = self.cfg.robot_tower_radius_m
        return [(x, y, r) for (_id, x, y) in out]

    # ---- Public pipeline --------------------------------------------------

    def update(self, t_ns: int, fresh: list[Detection]) -> list[Detection]:
        """Associate fresh -> tracks, prune, emit stable centroids."""
        self._associate(t_ns, fresh)
        self._prune(t_ns)
        return self._emit_stable(t_ns)

    # ---- Compose: raw kasa + per-scan NMS ---------------------------------

    def detect_in_mask(self, mask: np.ndarray, res: float,
                       origin: tuple[float, float]) -> list[Detection]:
        """Run kasa on the mask, then per-scan NMS. Returns raw dets."""
        raw = self.check_for_semicircles_kasa(
            mask, res, origin, self.cfg.robot_tower_radius_m)
        return self._per_scan_nms(raw)

    def process(self, mask: np.ndarray, res: float,
                origin: tuple[float, float], t_ns: int) -> list[Detection]:
        """Full pipeline: detect_in_mask + update."""
        return self.update(t_ns, self.detect_in_mask(mask, res, origin))

    # ---- Static detection helpers -----------------------------------------

    @staticmethod
    def check_for_semicircles_simple(mask: np.ndarray, res: float,
                                     origin: tuple[float, float],
                                     tower_radius_m: float) -> list[Detection]:
        """Morph-close + CCs; lenient size-gated cluster output."""
        if not mask.any():
            return []
        closed = DetectionTracker.morph_close(mask, DetectionTracker._SIMPLE_KERNEL_PX)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            closed.astype(np.uint8), connectivity=8)
        ox, oy = origin
        max_bbox_m = DetectionTracker._MAX_BBOX_FACTOR * 2.0 * tower_radius_m
        out: list[Detection] = []
        for cid in range(1, n):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if not (DetectionTracker._MIN_CLUSTER_CELLS <= area
                    <= DetectionTracker._MAX_CLUSTER_CELLS):
                continue
            w_px = int(stats[cid, cv2.CC_STAT_WIDTH])
            h_px = int(stats[cid, cv2.CC_STAT_HEIGHT])
            bbox_m = max(w_px, h_px) * res
            if bbox_m > max_bbox_m:
                continue
            cu, cv_ = centroids[cid]
            cx = ox + (cu + 0.5) * res
            cy = oy + (cv_ + 0.5) * res
            r = 0.5 * np.hypot(w_px, h_px) * res
            out.append((float(cx), float(cy), float(r)))
        return out

    @staticmethod
    def check_for_semicircles_kasa(mask: np.ndarray, res: float,
                                   origin: tuple[float, float],
                                   tower_radius_m: float) -> list[Detection]:
        """CCs + Kasa LSQ circle fit + radius/RMS gate (strict)."""
        if not mask.any():
            return []
        labeled, n = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
        if n == 0:
            return []
        ox, oy = origin
        max_bbox_m = DetectionTracker._MAX_BBOX_FACTOR * 2.0 * tower_radius_m
        r_lo = 0.5 * tower_radius_m
        r_hi = 2.0 * tower_radius_m
        out: list[Detection] = []
        for cid in range(1, n + 1):
            cluster = (labeled == cid)
            size = int(cluster.sum())
            if not (DetectionTracker._MIN_CLUSTER_CELLS <= size
                    <= DetectionTracker._MAX_CLUSTER_CELLS):
                continue
            vs, us = np.nonzero(cluster)
            xs = ox + (us + 0.5) * res
            ys = oy + (vs + 0.5) * res
            bbox_m = max(xs.max() - xs.min(), ys.max() - ys.min())
            if bbox_m > max_bbox_m:
                continue
            if size < 3:
                cx, cy = float(xs.mean()), float(ys.mean())
                out.append((cx, cy, tower_radius_m))
                continue
            fit = DetectionTracker.fit_circle_kasa(xs, ys)
            if fit is None:
                continue
            cx, cy, r, rms = fit
            if rms > DetectionTracker._KASA_RMS_MAX_M:
                continue
            if not (r_lo <= r <= r_hi):
                continue
            out.append((cx, cy, r))
        return out

    @staticmethod
    def check_for_semicircles_hough(mask: np.ndarray, res: float,
                                    origin: tuple[float, float],
                                    tower_radius_m: float) -> list[Detection]:
        """cv2.HoughCircles w/ upscale + dilate."""
        if not mask.any():
            return []
        s = max(1, int(DetectionTracker._HOUGH_UPSCALE))
        H, W = mask.shape
        big = cv2.resize(mask.astype(np.uint8) * 255, (W * s, H * s),
                         interpolation=cv2.INTER_NEAREST)
        k = max(1, int(DetectionTracker._HOUGH_DILATE_PX))
        big = cv2.dilate(big, np.ones((k, k), dtype=np.uint8))
        eff_res = res / s
        tower_px = max(2, int(round(tower_radius_m / eff_res)))
        circles = cv2.HoughCircles(
            big, cv2.HOUGH_GRADIENT, dp=1,
            minDist=max(4, 2 * tower_px),
            param1=DetectionTracker._HOUGH_PARAM1,
            param2=DetectionTracker._HOUGH_PARAM2,
            minRadius=max(2, tower_px // 2),
            maxRadius=int(2.5 * tower_px),
        )
        if circles is None:
            return []
        ox, oy = origin
        out: list[Detection] = []
        for cu, cv_, r_px in circles[0]:
            cx = ox + (float(cu) + 0.5) * eff_res
            cy = oy + (float(cv_) + 0.5) * eff_res
            out.append((cx, cy, float(r_px) * eff_res))
        return out

    @staticmethod
    def morph_close(mask: np.ndarray, kernel_px: int) -> np.ndarray:
        """Bool dilate + erode w/ square kernel; bridges 1-cell gaps."""
        k = max(1, int(kernel_px))
        if k <= 1:
            return mask
        kernel = np.ones((k, k), dtype=np.uint8)
        dil = cv2.dilate(mask.astype(np.uint8), kernel)
        return cv2.erode(dil, kernel).astype(bool)

    @staticmethod
    def fit_circle_kasa(xs: np.ndarray, ys: np.ndarray
                        ) -> tuple[float, float, float, float] | None:
        """Algebraic LSQ circle fit (Kasa). Returns (cx, cy, r, rms) or None."""
        if xs.size < 3:
            return None
        A = np.column_stack([xs, ys, np.ones_like(xs)])
        rhs = -(xs * xs + ys * ys)
        try:
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return None
        a, b, c = sol
        cx = -0.5 * a
        cy = -0.5 * b
        r2 = cx * cx + cy * cy - c
        if r2 <= 0.0:
            return None
        r = float(np.sqrt(r2))
        rms = float(np.sqrt(np.mean(
            (np.hypot(xs - cx, ys - cy) - r) ** 2)))
        return float(cx), float(cy), r, rms
