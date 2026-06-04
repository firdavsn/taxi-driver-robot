"""
corridor_geom.py

Pure geometry for the HOURGLASS corridor shape (waist->outer linear taper).
Shared by lidar collision (controls), robot-disk test, and PRM arrival check.
"""
from __future__ import annotations

import numpy as np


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
