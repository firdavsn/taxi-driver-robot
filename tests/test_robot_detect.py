"""Tests for project/lowlevel/robot_detect.py (tower-cluster detection)."""
import numpy as np
import pytest

from factories import circle_points
from project.lowlevel.robot_detect import (
    _fit_circle_kasa, _morph_close,
    check_for_semicircles_hough, check_for_semicircles_kasa,
    check_for_semicircles_simple,
)


# ---- _fit_circle_kasa ---------------------------------------------------
def test_kasa_recovers_known_circle() -> None:
    cx, cy, r = 1.0, 2.0, 0.05
    xs, ys = circle_points(cx, cy, r, 16, arc=2 * np.pi)
    fit = _fit_circle_kasa(xs, ys)
    assert fit is not None
    fcx, fcy, fr, rms = fit
    assert fcx == pytest.approx(cx, abs=1e-6)
    assert fcy == pytest.approx(cy, abs=1e-6)
    assert fr == pytest.approx(r, abs=1e-6)
    assert rms == pytest.approx(0.0, abs=1e-6)


def test_kasa_too_few_points() -> None:
    assert _fit_circle_kasa(np.array([0.0, 1.0]), np.array([0.0, 1.0])) is None


# ---- _morph_close -------------------------------------------------------
def test_morph_close_kernel_one_noop() -> None:
    m = np.array([[True, False], [False, True]])
    assert np.array_equal(_morph_close(m, 1), m)


def test_morph_close_bridges_gap() -> None:
    m = np.zeros((5, 5), dtype=bool)
    m[2, 1] = m[2, 3] = True            # 1-cell gap at (2, 2)
    closed = _morph_close(m, 3)
    assert closed[2, 2]                  # gap bridged
    assert closed[2, 1] and closed[2, 3]


# ---- check_for_semicircles_kasa ----------------------------------------
def test_kasa_detector_finds_tower_block() -> None:
    res, origin, tower = 0.05, (0.0, 0.0), 0.035
    mask = np.zeros((10, 10), dtype=bool)
    mask[4:6, 4:6] = True               # 2x2 tower-sized cluster
    dets = check_for_semicircles_kasa(mask, res, origin, tower)
    assert len(dets) == 1
    cx, cy, r = dets[0]
    assert cx == pytest.approx(0.25, abs=0.03)
    assert cy == pytest.approx(0.25, abs=0.03)
    assert 0.5 * tower <= r <= 2.0 * tower


def test_kasa_detector_empty_mask() -> None:
    assert check_for_semicircles_kasa(np.zeros((8, 8), dtype=bool),
                                      0.05, (0.0, 0.0), 0.035) == []


def test_kasa_detector_rejects_wall_line() -> None:
    res, origin, tower = 0.05, (0.0, 0.0), 0.035
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 1:9] = True                  # long thin wall -> bbox too big
    assert check_for_semicircles_kasa(mask, res, origin, tower) == []


# ---- check_for_semicircles_simple --------------------------------------
def test_simple_detector_finds_block() -> None:
    res, origin, tower = 0.05, (0.0, 0.0), 0.035
    mask = np.zeros((10, 10), dtype=bool)
    mask[4:6, 4:6] = True
    dets = check_for_semicircles_simple(mask, res, origin, tower)
    assert len(dets) >= 1
    cx, cy, r = dets[0]
    assert cx == pytest.approx(0.25, abs=0.05)
    assert r > 0.0


def test_simple_detector_empty_mask() -> None:
    assert check_for_semicircles_simple(np.zeros((8, 8), dtype=bool),
                                        0.05, (0.0, 0.0), 0.035) == []


# ---- check_for_semicircles_hough ---------------------------------------
def test_hough_detector_empty_mask() -> None:
    assert check_for_semicircles_hough(np.zeros((8, 8), dtype=bool),
                                       0.05, (0.0, 0.0), 0.15) == []


def test_hough_detector_returns_valid_detections() -> None:
    # Filled disk (radius 4 cells) -> upscale+dilate gives Hough a clear circle.
    res, origin = 0.05, (0.0, 0.0)
    yy, xx = np.ogrid[:30, :30]
    mask = (xx - 15) ** 2 + (yy - 15) ** 2 <= 4 ** 2
    dets = check_for_semicircles_hough(mask, res, origin, 4 * res)
    assert len(dets) >= 1
    for cx, cy, r in dets:
        assert r > 0.0
        assert 0.0 <= cx <= 30 * res and 0.0 <= cy <= 30 * res


# ---- detector reject/fallback branches ----------------------------------
def test_simple_rejects_oversized_blob() -> None:
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:20, 5:20] = True             # area >> max cluster cells
    assert check_for_semicircles_simple(mask, 0.05, (0.0, 0.0), 0.035) == []


def test_simple_rejects_long_thin_line() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[5, 2:8] = True                 # area ok, bbox too wide
    assert check_for_semicircles_simple(mask, 0.05, (0.0, 0.0), 0.035) == []


def test_kasa_size_two_centroid_fallback() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 4:6] = True                 # 2-cell cluster -> centroid fallback
    dets = check_for_semicircles_kasa(mask, 0.05, (0.0, 0.0), 0.035)
    assert len(dets) == 1
    assert dets[0][2] == pytest.approx(0.035)   # r == tower_radius


def test_kasa_rejects_high_rms_line() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 3:6] = True                 # 3 collinear cells -> huge fit RMS
    assert check_for_semicircles_kasa(mask, 0.05, (0.0, 0.0), 0.035) == []


def test_kasa_rejects_radius_out_of_range() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[4:6, 4:6] = True               # r~0.035, but tower=0.01 -> out of band
    assert check_for_semicircles_kasa(mask, 0.05, (0.0, 0.0), 0.01) == []


def test_kasa_rejects_undersized_cluster() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 5] = True                   # single cell -> below min size gate
    assert check_for_semicircles_kasa(mask, 0.05, (0.0, 0.0), 0.035) == []


def test_kasa_rejects_high_rms_block() -> None:
    # 4x4 filled block: interior points can't lie on one ring -> RMS > gate.
    mask = np.zeros((12, 12), dtype=bool)
    mask[4:8, 4:8] = True
    assert check_for_semicircles_kasa(mask, 0.05, (0.0, 0.0), 0.035) == []


def test_hough_no_circle_found() -> None:
    # Non-empty but tiny cluster -> HoughCircles returns None.
    mask = np.zeros((20, 20), dtype=bool)
    mask[10:12, 10:12] = True
    assert check_for_semicircles_hough(mask, 0.05, (0.0, 0.0), 0.15) == []
