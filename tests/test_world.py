"""Tests for project/lowlevel/world.py (OccupancyGridWorld)."""
from math import sqrt

import numpy as np
import pytest

from factories import empty_world, world_from_ascii
from project.lowlevel.world import OccupancyGridWorld

SQRT2 = sqrt(2.0)


@pytest.fixture
def single_obstacle() -> OccupancyGridWorld:
    """3x3, res=1, one occupied cell at center (u=1, v=1). clearance 0.5.

    EDT distances [m] (dist to nearest occupied cell):
        s 1 s        s = sqrt(2)
        1 0 1        center occupied -> 0
        s 1 s
    """
    occ = np.zeros((3, 3), dtype=bool)
    occ[1, 1] = True
    return OccupancyGridWorld.build(occ, 1.0, (0.0, 0.0), 0.5)


# ---- build / EDT / bounds ----------------------------------------------
def test_build_edt_distances(single_obstacle: OccupancyGridWorld) -> None:
    w = single_obstacle
    # center occupied -> dist 0; edge -> 1; corner -> sqrt2.
    assert w.dist[1, 1] == pytest.approx(0.0)
    assert w.dist[0, 1] == pytest.approx(1.0)
    assert w.dist[1, 0] == pytest.approx(1.0)
    assert w.dist[0, 0] == pytest.approx(SQRT2)
    assert w.dist.dtype == np.float32


def test_build_free_mask_threshold(single_obstacle: OccupancyGridWorld) -> None:
    # clearance 0.5: only the dist=0 center is blocked.
    assert not w_free(single_obstacle, 1.5, 1.5)        # center
    assert w_free(single_obstacle, 0.5, 0.5)            # corner
    assert w_free(single_obstacle, 1.5, 0.5)            # edge


def test_bounds() -> None:
    w = world_from_ascii(["...", "...", "..."], res=0.5, origin=(1.0, 2.0))
    xmin, xmax, ymin, ymax = w.bounds()
    assert (xmin, ymin) == (1.0, 2.0)
    assert xmax == pytest.approx(1.0 + 3 * 0.5)
    assert ymax == pytest.approx(2.0 + 3 * 0.5)


# ---- is_free / dist lookups --------------------------------------------
def w_free(w: OccupancyGridWorld, x: float, y: float) -> bool:
    return w.is_free(x, y)


def test_is_free_out_of_bounds(single_obstacle: OccupancyGridWorld) -> None:
    assert not single_obstacle.is_free(-1.0, 0.5)
    assert not single_obstacle.is_free(0.5, 99.0)


def test_is_free_batch_matches_scalar(single_obstacle: OccupancyGridWorld) -> None:
    xs = np.array([0.5, 1.5, 1.5, -1.0])
    ys = np.array([0.5, 1.5, 0.5, 0.5])
    batch = single_obstacle.is_free_batch(xs, ys)
    scalar = [single_obstacle.is_free(float(x), float(y)) for x, y in zip(xs, ys)]
    assert list(batch) == scalar
    assert batch.tolist() == [True, False, True, False]


def test_dist_at_batch(single_obstacle: OccupancyGridWorld) -> None:
    xs = np.array([1.5, 0.5, -5.0])     # center, corner, OOB
    ys = np.array([1.5, 0.5, 0.5])
    d = single_obstacle.dist_at_batch(xs, ys)
    assert d[0] == pytest.approx(0.0)
    assert d[1] == pytest.approx(SQRT2)
    assert d[2] == pytest.approx(0.0)   # OOB -> 0


# ---- nearest_free / nearest_safe ---------------------------------------
def test_nearest_free_snaps_to_edge(single_obstacle: OccupancyGridWorld) -> None:
    res = single_obstacle.res
    got = single_obstacle.nearest_free(1.5, 1.5, max_radius_m=2.0)
    assert got is not None
    assert single_obstacle.is_free(*got)
    # nearest free is one cell away (an edge center), dist == res.
    assert sqrt((got[0] - 1.5) ** 2 + (got[1] - 1.5) ** 2) == pytest.approx(res)


def test_nearest_free_none_when_all_blocked() -> None:
    occ = np.ones((3, 3), dtype=bool)
    w = OccupancyGridWorld.build(occ, 1.0, (0.0, 0.0), 0.5)
    assert w.nearest_free(1.5, 1.5, max_radius_m=5.0) is None


def test_nearest_safe_respects_min_dist(single_obstacle: OccupancyGridWorld) -> None:
    # min_dist 1.2: edges (1.0) excluded, corners (sqrt2) ok.
    got = single_obstacle.nearest_safe(1.5, 1.5, min_dist_m=1.2, max_radius_m=3.0)
    assert got is not None
    d = single_obstacle.dist_at_batch(np.array([got[0]]), np.array([got[1]]))[0]
    assert d >= 1.2
    # no cell clears 5 m of clearance in a 3x3.
    assert single_obstacle.nearest_safe(1.5, 1.5, 5.0, 3.0) is None


# ---- version counter ----------------------------------------------------
def test_version_starts_zero_and_bumps() -> None:
    w = empty_world(8, 8, res=1.0, clearance_m=0.5)
    assert w.version() == 0
    w.set_dynamic_from_detections([(4.5, 4.5)], body_radius_m=0.6)
    assert w.version() == 1


# ---- log-odds accumulate / commit / clear ------------------------------
def test_logodds_commit_blocks_cell() -> None:
    w = empty_world(8, 8, res=1.0, clearance_m=0.5)
    cx, cy = 4.5, 4.5
    assert w.is_free(cx, cy)
    xs, ys = np.array([cx]), np.array([cy])
    for _ in range(3):
        n = w.accumulate_scan_logodds(xs, ys, l_hit=2.0)
        assert n == 1
    cnt = w.commit_obstacles(threshold=1.0)
    assert cnt >= 1
    assert not w.is_free(cx, cy)
    assert w.version() == 1


def test_commit_idempotent_without_new_hits() -> None:
    w = empty_world(8, 8, res=1.0, clearance_m=0.5)
    w.accumulate_scan_logodds(np.array([4.5]), np.array([4.5]), l_hit=2.0)
    w.commit_obstacles(1.0)
    v = w.version()
    w.commit_obstacles(1.0)             # same mask -> no bump
    assert w.version() == v


def test_clear_obstacle_map_restores() -> None:
    w = empty_world(8, 8, res=1.0, clearance_m=0.5)
    cx, cy = 4.5, 4.5
    w.accumulate_scan_logodds(np.array([cx]), np.array([cy]), l_hit=2.0)
    w.commit_obstacles(1.0)
    assert not w.is_free(cx, cy)
    w.clear_obstacle_map()
    assert w.is_free(cx, cy)
    assert w.version() == 2             # commit + clear


# ---- set_dynamic_from_detections (task-4 method) -----------------------
def test_set_dynamic_from_detections_blocks_then_clears() -> None:
    w = empty_world(12, 12, res=0.1, clearance_m=0.05)
    cx, cy = 0.6, 0.6
    assert w.is_free(cx, cy)
    cnt = w.set_dynamic_from_detections([(cx, cy)], body_radius_m=0.15)
    assert cnt > 0
    assert not w.is_free(cx, cy)
    assert w.version() == 1
    # empty list replaces -> dyn cleared.
    cnt2 = w.set_dynamic_from_detections([], body_radius_m=0.15)
    assert cnt2 == 0
    assert w.is_free(cx, cy)
    assert w.version() == 2


def test_set_dynamic_replaces_not_accumulates() -> None:
    w = empty_world(20, 20, res=0.1, clearance_m=0.05)
    a, b = (0.5, 0.5), (1.4, 1.4)
    w.set_dynamic_from_detections([a], 0.15)
    assert not w.is_free(*a)
    # second call with only b -> a frees, b blocks (robots that left drop out).
    w.set_dynamic_from_detections([b], 0.15)
    assert w.is_free(*a)
    assert not w.is_free(*b)


# ---- augment_robot_detections (empty-mask short-circuit) ---------------
def test_augment_no_dyn_returns_zero() -> None:
    w = empty_world(8, 8, res=0.1, clearance_m=0.05)
    assert w.augment_robot_detections(tower_radius_m=0.035, body_radius_m=0.15) == 0
    assert w.version() == 0


# ---- occupancy_grid -----------------------------------------------------
def test_occupancy_grid_static_and_dynamic() -> None:
    w = empty_world(10, 10, res=0.1, clearance_m=0.05)
    w.set_dynamic_from_detections([(0.5, 0.5)], body_radius_m=0.12)
    grid = w.occupancy_grid()
    assert grid.shape == (w.H, w.W)
    assert grid.dtype == np.int8
    assert set(np.unique(grid)).issubset({0, 100})
    assert grid[0, 0] == 100            # border wall (static)
    u = int((0.5 - w.ox) / w.res)
    v = int((0.5 - w.oy) / w.res)
    assert grid[v, u] == 100            # injected dyn disk


# ---- _bresenham ---------------------------------------------------------
def test_bresenham_horizontal(single_obstacle: OccupancyGridWorld) -> None:
    cells = single_obstacle._bresenham(0, 0, 3, 0)
    assert cells == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_bresenham_vertical(single_obstacle: OccupancyGridWorld) -> None:
    cells = single_obstacle._bresenham(0, 0, 0, 3)
    assert cells == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_bresenham_diagonal_endpoints(single_obstacle: OccupancyGridWorld) -> None:
    cells = single_obstacle._bresenham(0, 0, 3, 3)
    assert cells[0] == (0, 0)
    assert cells[-1] == (3, 3)
    assert len(cells) == 4              # one step per row on the 45-deg line


def test_bresenham_steep_line(single_obstacle: OccupancyGridWorld) -> None:
    # dv > du -> vertical-major branch with a u step partway.
    cells = single_obstacle._bresenham(0, 0, 1, 3)
    assert cells[0] == (0, 0)
    assert cells[-1] == (1, 3)
    assert len(cells) == 4             # one cell per v


def test_bresenham_shallow_line(single_obstacle: OccupancyGridWorld) -> None:
    # du > dv -> horizontal-major branch with a v step partway.
    cells = single_obstacle._bresenham(0, 0, 3, 1)
    assert cells[0] == (0, 0)
    assert cells[-1] == (3, 1)
    assert len(cells) == 4             # one cell per u


# ---- extra coverage -----------------------------------------------------
def test_build_casts_non_bool_occupied() -> None:
    occ = np.zeros((3, 3), dtype=np.int8)
    occ[1, 1] = 1
    w = OccupancyGridWorld.build(occ, 1.0, (0.0, 0.0), 0.5)
    assert not w.is_free(1.5, 1.5)
    assert w.is_free(0.5, 0.5)


def test_nearest_free_beyond_radius_is_none(single_obstacle: OccupancyGridWorld) -> None:
    # free cells exist in the search box but none within 0.5 m (nearest is 1 m).
    assert single_obstacle.nearest_free(1.5, 1.5, max_radius_m=0.5) is None


def test_nearest_safe_beyond_radius_is_none(single_obstacle: OccupancyGridWorld) -> None:
    # corners clear 1.2 m of dist but sit sqrt2 m away (> 1.0 m radius).
    assert single_obstacle.nearest_safe(1.5, 1.5, min_dist_m=1.2,
                                        max_radius_m=1.0) is None


def test_clear_obstacle_map_noop_when_empty() -> None:
    w = empty_world(8, 8, res=1.0, clearance_m=0.5)
    w.clear_obstacle_map()             # no dynamic layer -> early return
    assert w.version() == 0


def test_set_dynamic_same_centers_no_version_bump() -> None:
    w = empty_world(20, 20, res=0.1, clearance_m=0.05)
    w.set_dynamic_from_detections([(1.0, 1.0)], 0.15)
    v = w.version()
    cnt = w.set_dynamic_from_detections([(1.0, 1.0)], 0.15)   # identical mask
    assert w.version() == v
    assert cnt > 0


def test_augment_robot_detections_inflates_tower() -> None:
    w = empty_world(40, 40, res=0.05, clearance_m=0.03)
    w._dyn_mask = np.zeros_like(w._static_occ)
    w._dyn_mask[20:22, 20:22] = True   # 2x2 tower cluster
    before = int(w._dyn_mask.sum())
    n = w.augment_robot_detections(tower_radius_m=0.035, body_radius_m=0.20)
    assert n >= 1
    assert int(w._dyn_mask.sum()) > before   # inflated to body radius
    assert w.version() >= 1


def test_augment_robot_detections_no_tower_found() -> None:
    # A large blob is not tower-shaped -> detector returns nothing -> 0.
    w = empty_world(40, 40, res=0.05, clearance_m=0.03)
    w._dyn_mask = np.zeros_like(w._static_occ)
    w._dyn_mask[10:25, 10:25] = True   # 15x15 blob (area >> tower gate)
    assert w.augment_robot_detections(0.035, 0.20) == 0
