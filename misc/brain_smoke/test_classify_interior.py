#!/usr/bin/env python3
"""Tests for classify_interior in build_map_cache.py.

ROS-free; runnable from the workspace root:
    PYTHONPATH=src/terminator python misc/brain_smoke/test_classify_interior.py
"""
import sys
import numpy as np

sys.path.insert(0, 'src/terminator')
from project.scripts.build_map_cache import classify_interior


def _border(H: int, W: int) -> np.ndarray:
    """1-cell-thick border occupancy grid."""
    g = np.zeros((H, W), dtype=bool)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
    return g


def assert_equal(name: str, got: np.ndarray, expected: np.ndarray) -> None:
    if not np.array_equal(got, expected):
        ys, xs = np.where(got != expected)
        print(f"FAIL [{name}]: mismatch at {list(zip(ys.tolist(), xs.tolist()))}")
        sys.exit(1)
    print(f"PASS [{name}]")


# 1. Single box inside perimeter
def test_single_box() -> None:
    g = _border(10, 10)
    g[4:6, 4:6] = True  # 2x2 box
    interior, ambiguous = classify_interior(g)
    expected = np.zeros((10, 10), dtype=bool)
    expected[4:6, 4:6] = True
    assert ambiguous == [], f"expected no ambiguous, got {ambiguous}"
    assert_equal("single_box", interior, expected)


# 2. Multiple boxes inside perimeter
def test_multiple_boxes() -> None:
    g = _border(15, 15)
    g[3:5, 3:5] = True   # box A
    g[8:10, 9:11] = True  # box B
    interior, _ = classify_interior(g)
    expected = np.zeros((15, 15), dtype=bool)
    expected[3:5, 3:5] = True
    expected[8:10, 9:11] = True
    assert_equal("multiple_boxes", interior, expected)


# 3. No interior boxes — only perimeter
def test_no_interior() -> None:
    g = _border(10, 10)
    interior, _ = classify_interior(g)
    assert not interior.any(), f"FAIL [no_interior]: expected all False, got {interior.sum()} True cells"
    print("PASS [no_interior]")


# 4. Diagonal-connected box (only diagonal cells, not orthogonally connected to anything)
def test_diagonal_box() -> None:
    g = _border(12, 12)
    # 2x2 box connected only diagonally within itself
    g[5, 5] = True
    g[6, 6] = True
    interior, _ = classify_interior(g)
    # Both cells form one component (diagonal = connected via 3x3 kernel)
    expected = np.zeros((12, 12), dtype=bool)
    expected[5, 5] = True
    expected[6, 6] = True
    assert_equal("diagonal_box", interior, expected)


# 5. Box touching perimeter diagonally — merges with perimeter, NOT interior
def test_box_touching_perimeter() -> None:
    g = _border(10, 10)
    g[1, 1] = True   # diagonal neighbor of corner cell g[0,0] and g[0,1] and g[1,0]
    interior, _ = classify_interior(g)
    # g[1,1] is diagonally adjacent to g[0,0], g[0,1], g[1,0] — all border cells
    # so via 3x3 kernel it merges with the perimeter component
    assert not interior[1, 1], "FAIL [box_touching_perimeter]: cell should be part of perimeter, not interior"
    print("PASS [box_touching_perimeter]")


# 6. Realistic L-shaped perimeter with interior box
def test_l_shaped_perimeter() -> None:
    g = np.zeros((12, 12), dtype=bool)
    # L-shaped perimeter: full border + extra arm
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
    g[6, :7] = True   # horizontal arm
    # Interior box
    g[2:4, 2:4] = True
    interior, _ = classify_interior(g)
    expected = np.zeros((12, 12), dtype=bool)
    expected[2:4, 2:4] = True
    assert_equal("l_shaped_perimeter", interior, expected)


# 7. Empty map — all False
def test_empty_map() -> None:
    g = np.zeros((8, 8), dtype=bool)
    interior, ambiguous = classify_interior(g)
    assert not interior.any(), "FAIL [empty_map]: expected all False"
    assert ambiguous == []
    print("PASS [empty_map]")


# 8. All occupied — one giant component, nothing interior
def test_all_occupied() -> None:
    g = np.ones((8, 8), dtype=bool)
    interior, _ = classify_interior(g)
    assert not interior.any(), f"FAIL [all_occupied]: expected all False, got {interior.sum()} True"
    print("PASS [all_occupied]")


if __name__ == '__main__':
    test_single_box()
    test_multiple_boxes()
    test_no_interior()
    test_diagonal_box()
    test_box_touching_perimeter()
    test_l_shaped_perimeter()
    test_empty_map()
    test_all_occupied()
    print("\nAll tests passed.")
