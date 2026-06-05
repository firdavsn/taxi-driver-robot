"""
corridor_geom.py

Pure geometry for the HOURGLASS corridor shape (waist->outer linear taper).
Shared by lidar collision (controls), robot-disk test, and PRM arrival check.
"""
from __future__ import annotations

import numpy as np


def hard_stop_hit(
        xL: np.ndarray, yL: np.ndarray, valid: np.ndarray,
        shape: str, slow_start_m: float,
        halfwidth_m: float, waist_halfwidth_m: float,
        outer_halfwidth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shape-aware hard-stop zone hit test (lidar frame).

    Returns (fwd_hit, rev_hit) bool arrays — True where a valid point falls
    inside the hard-stop zone on the forward / reverse side respectively.

    Args:
        shape            -- 'hourglass' | 'ellipse' | 'rectangle'
        slow_start_m     -- axial extent of hard-stop zone [m]
        halfwidth_m      -- lateral half-width for rectangle/ellipse [m]
        waist_halfwidth_m -- hourglass half-width at x=0 [m]
        outer_halfwidth_m -- hourglass half-width at |x|=slow_start_m [m]
    """
    if shape == 'hourglass':
        hw = hourglass_halfwidth(xL, waist_halfwidth_m, outer_halfwidth_m, slow_start_m)
        within = (np.abs(yL) < hw) & (np.abs(xL) < slow_start_m)
    elif shape == 'ellipse':
        within = ((xL / slow_start_m) ** 2 + (yL / halfwidth_m) ** 2 < 1.0)
    else:  # rectangle
        within = (np.abs(yL) < halfwidth_m) & (np.abs(xL) < slow_start_m)
    fwd_hit = valid & within & (xL > 0.0)
    rev_hit = valid & within & (xL < 0.0)
    return fwd_hit, rev_hit


def hourglass_halfwidth(
        x: float | np.ndarray, waist_hw: float, outer_hw: float,
        stop_dist: float) -> float | np.ndarray:
    """Local corridor half-width [m] at axial x; linear waist->outer taper.

    Args:    x -- axial dist from bot [m], scalar or ndarray.
             waist_hw, outer_hw -- half-width at x=0 / |x|=stop_dist [m].
             stop_dist -- axial extent per trapezoid [m].
    Returns: half-width [m] at x; clamped to outer_hw beyond stop_dist.
    """
    frac = np.clip(np.abs(x) / stop_dist, 0.0, 1.0)
    return waist_hw + (outer_hw - waist_hw) * frac
