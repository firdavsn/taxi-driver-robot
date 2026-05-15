"""
robot_detect.py

Find lidar-tower-shaped clusters in a 2D obstacle mask + return world-frame
centers. Three swappable detectors (simple / kasa / hough); caller picks
one at the call site -- see world.augment_robot_detections.

Tower radius ~3.5 cm (other bot's RPLidar housing). Our lidar only hits
this tower, not the 30 cm chassis below, so the raw mask shows tiny
clusters that the planner must treat as full-size robots.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage as ndi


# ---- Tuned constants (scripts/tune_robot_detect.py) ---------------------
# _simple
_SIMPLE_KERNEL_PX: int = 3        # morph-close kernel size (odd)

# _kasa
_KASA_RMS_MAX_M:   float = 0.025  # circle-fit RMS gate

# _hough -- HoughCircles wants gradient images; tiny binary clusters give
# Canny nothing to bite. We upscale the mask + dilate before the call.
_HOUGH_UPSCALE:    int = 4        # mask pixel multiplier before Hough
_HOUGH_DILATE_PX:  int = 3        # post-upscale dilate (give Hough edges)
_HOUGH_PARAM1:     int = 50       # Canny upper threshold (Hough internals)
_HOUGH_PARAM2:     int = 10       # accumulator threshold (lower => more lenient)

# Shared cluster gates across simple + kasa.
_MIN_CLUSTER_CELLS: int   = 2
_MAX_CLUSTER_CELLS: int   = 25
_MAX_BBOX_FACTOR:   float = 2.5   # bbox max-extent <= factor * tower_diameter


Detection = tuple[float, float, float]   # (cx_world, cy_world, r_world)


# =========================================================================
# Public API
# =========================================================================

def check_for_semicircles_simple(mask: np.ndarray, res: float,
                                 origin: tuple[float, float],
                                 tower_radius_m: float) -> list[Detection]:
    """Morphological close + connected components; report small clusters.

    Lenient: any size-gated cluster is reported (no fit-goodness check).
    Fastest of the three; tends to over-report. Center = component
    centroid; r = half bbox-diagonal.
    """
    if not mask.any():
        return []
    closed = _morph_close(mask, _SIMPLE_KERNEL_PX)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closed.astype(np.uint8), connectivity=8)

    ox, oy = origin
    max_bbox_m = _MAX_BBOX_FACTOR * 2.0 * tower_radius_m
    out: list[Detection] = []
    for cid in range(1, n):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if not (_MIN_CLUSTER_CELLS <= area <= _MAX_CLUSTER_CELLS):
            continue
        w_px = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_px = int(stats[cid, cv2.CC_STAT_HEIGHT])
        bbox_m = max(w_px, h_px) * res
        if bbox_m > max_bbox_m:
            continue
        # OpenCV centroid is (col, row) in pixel coords.
        cu, cv_ = centroids[cid]
        cx = ox + (cu + 0.5) * res
        cy = oy + (cv_ + 0.5) * res
        r = 0.5 * np.hypot(w_px, h_px) * res
        out.append((float(cx), float(cy), float(r)))
    return out


def check_for_semicircles_kasa(mask: np.ndarray, res: float,
                               origin: tuple[float, float],
                               tower_radius_m: float) -> list[Detection]:
    """Connected components + Kasa algebraic circle fit + radius/RMS gate.

    Strict: cluster must fit a circle whose radius matches the tower w/in
    [0.5x, 2x] and whose RMS residual <= ~1 cell. Center = Kasa center.
    Cleanest center estimate of the three; best default for inflation.
    """
    if not mask.any():
        return []
    labeled, n = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return []

    ox, oy = origin
    max_bbox_m = _MAX_BBOX_FACTOR * 2.0 * tower_radius_m
    r_lo = 0.5 * tower_radius_m
    r_hi = 2.0 * tower_radius_m

    out: list[Detection] = []
    for cid in range(1, n + 1):
        cluster = (labeled == cid)
        size = int(cluster.sum())
        if not (_MIN_CLUSTER_CELLS <= size <= _MAX_CLUSTER_CELLS):
            continue
        vs, us = np.nonzero(cluster)
        xs = ox + (us + 0.5) * res
        ys = oy + (vs + 0.5) * res
        bbox_m = max(xs.max() - xs.min(), ys.max() - ys.min())
        if bbox_m > max_bbox_m:
            continue
        if size < 3:
            # Kasa needs >= 3 pts; size-2 clusters fall back to centroid.
            cx, cy = float(xs.mean()), float(ys.mean())
            out.append((cx, cy, tower_radius_m))
            continue
        fit = _fit_circle_kasa(xs, ys)
        if fit is None:
            continue
        cx, cy, r, rms = fit
        if rms > _KASA_RMS_MAX_M:
            continue
        if not (r_lo <= r <= r_hi):
            continue
        out.append((cx, cy, r))
    return out


def check_for_semicircles_hough(mask: np.ndarray, res: float,
                                origin: tuple[float, float],
                                tower_radius_m: float) -> list[Detection]:
    """cv2.HoughCircles w/ upscale + dilate preprocessing.

    HoughCircles uses internal Canny on the grayscale image, which gives
    nothing useful on tiny binary clusters. We upscale the mask + dilate
    so the arc has enough pixel coverage for Canny to find edges.
    """
    if not mask.any():
        return []
    s = max(1, int(_HOUGH_UPSCALE))
    H, W = mask.shape
    big = cv2.resize(mask.astype(np.uint8) * 255, (W * s, H * s),
                     interpolation=cv2.INTER_NEAREST)
    k = max(1, int(_HOUGH_DILATE_PX))
    big = cv2.dilate(big, np.ones((k, k), dtype=np.uint8))
    eff_res = res / s
    tower_px = max(2, int(round(tower_radius_m / eff_res)))
    circles = cv2.HoughCircles(
        big, cv2.HOUGH_GRADIENT, dp=1,
        minDist=max(4, 2 * tower_px),
        param1=_HOUGH_PARAM1, param2=_HOUGH_PARAM2,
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


# =========================================================================
# Helpers
# =========================================================================

def _morph_close(mask: np.ndarray, kernel_px: int) -> np.ndarray:
    """Bool dilate + erode w/ a square kernel; bridges 1-cell gaps."""
    k = max(1, int(kernel_px))
    if k <= 1:
        return mask
    kernel = np.ones((k, k), dtype=np.uint8)
    dil = cv2.dilate(mask.astype(np.uint8), kernel)
    return cv2.erode(dil, kernel).astype(bool)


def _fit_circle_kasa(xs: np.ndarray, ys: np.ndarray
                     ) -> tuple[float, float, float, float] | None:
    """Algebraic LSQ circle fit (Kasa method).

    Solves x^2+y^2 + a*x + b*y + c = 0 for (a, b, c) via LSQ. Center =
    (-a/2, -b/2). r = sqrt(c + cx^2 + cy^2). Returns (cx, cy, r, rms) or
    None if degenerate.
    """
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
