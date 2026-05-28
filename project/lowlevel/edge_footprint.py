"""
edge_footprint.py

Cell -> PRM-edge inverted index. Drives Planner._apply_dyn_diff surgical
recheck on dyn-mask flips. Pure lib; no Planner imports.
"""
from __future__ import annotations

from math import ceil, hypot
from typing import Iterable

import numpy as np


def _disk_offsets(radius_cells: int) -> np.ndarray:
    """Sorted (dv, du) offsets w/in radius_cells of (0, 0). Inclusive disk."""
    r = int(radius_cells)
    if r <= 0:
        return np.zeros((1, 2), dtype=np.int16)
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    mask = (xx * xx + yy * yy) <= r * r
    vs, us = np.where(mask)
    out = np.empty((vs.size, 2), dtype=np.int16)
    out[:, 0] = vs - r
    out[:, 1] = us - r
    return out


class EdgeFootprintIndex:
    """cell -> edges whose footprint (sample cells + clearance disk) touches it."""
    __slots__ = ("_cell_to_edges", "_edge_cells",
                 "_H", "_W", "_res", "_ox", "_oy",
                 "_connect_step", "_clearance_m", "_clearance_cells",
                 "_disk")

    def __init__(self, H: int, W: int, res: float, ox: float, oy: float,
                 connect_step: float, clearance_m: float) -> None:
        self._cell_to_edges: dict[tuple[int, int], list[int]] = {}
        self._edge_cells: dict[int, np.ndarray] = {}     # eid -> (K, 2) int16 (v, u)
        self._H = int(H)
        self._W = int(W)
        self._res = float(res)
        self._ox = float(ox)
        self._oy = float(oy)
        self._connect_step = float(connect_step)
        self._clearance_m = float(clearance_m)
        self._clearance_cells = int(ceil(clearance_m / res))
        self._disk = _disk_offsets(self._clearance_cells)

    # ---- Build -----

    @classmethod
    def build(cls, nodes_xy: np.ndarray, edges_ij: Iterable[tuple[int, int]],
              edge_ids: Iterable[int],
              H: int, W: int, res: float, ox: float, oy: float,
              connect_step: float, clearance_m: float
              ) -> "EdgeFootprintIndex":
        """Build from coords + edge list. edges_ij + edge_ids zipped 1:1."""
        idx = cls(H, W, res, ox, oy, connect_step, clearance_m)
        for (i, j), eid in zip(edges_ij, edge_ids):
            cells = idx._edge_dilated_cells(
                float(nodes_xy[i, 0]), float(nodes_xy[i, 1]),
                float(nodes_xy[j, 0]), float(nodes_xy[j, 1]))
            idx._register(eid, cells)
        return idx

    def add_edge(self, edge_id: int,
                 ax: float, ay: float, bx: float, by: float) -> None:
        """Incremental insert for extend_prm. eid must be unique."""
        if edge_id in self._edge_cells:
            return                              # idempotent
        cells = self._edge_dilated_cells(ax, ay, bx, by)
        self._register(edge_id, cells)

    # ---- Query -----

    def edges_touching(self, changed_vu: np.ndarray) -> set[int]:
        """Union of edge IDs touching any (v, u) in changed_vu (K, 2)."""
        out: set[int] = set()
        if changed_vu.size == 0:
            return out
        c2e = self._cell_to_edges
        for v, u in changed_vu:
            ids = c2e.get((int(v), int(u)))
            if ids is not None:
                out.update(ids)
        return out

    # ---- Internal -----

    def _edge_dilated_cells(self, ax: float, ay: float,
                            bx: float, by: float) -> np.ndarray:
        """Sample pts along (a, b) at connect_step; dedupe to cells; dilate."""
        d = hypot(bx - ax, by - ay)
        n_steps = max(2, int(ceil(d / self._connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        xs = ax + (bx - ax) * ts
        ys = ay + (by - ay) * ts
        us = ((xs - self._ox) / self._res).astype(np.int32)
        vs = ((ys - self._oy) / self._res).astype(np.int32)
        sample = np.unique(np.stack([vs, us], axis=1), axis=0)
        cells = (sample[:, None, :] + self._disk[None, :, :]).reshape(-1, 2)
        in_b = ((cells[:, 0] >= 0) & (cells[:, 0] < self._H)
                & (cells[:, 1] >= 0) & (cells[:, 1] < self._W))
        cells = cells[in_b]
        cells = np.unique(cells, axis=0).astype(np.int16, copy=False)
        return cells

    def _register(self, eid: int, cells: np.ndarray) -> None:
        c2e = self._cell_to_edges
        for v, u in cells:
            key = (int(v), int(u))
            lst = c2e.get(key)
            if lst is None:
                c2e[key] = [eid]
            else:
                lst.append(eid)
        self._edge_cells[int(eid)] = cells

    # ---- Diagnostics -----

    def stats(self) -> dict[str, float]:
        n_edges = len(self._edge_cells)
        n_entries = sum(len(v) for v in self._cell_to_edges.values())
        n_cells = len(self._cell_to_edges)
        return {
            'edges':     float(n_edges),
            'cells':     float(n_cells),
            'entries':   float(n_entries),
            'avg_cells_per_edge': (n_entries / n_edges) if n_edges else 0.0,
            'avg_edges_per_cell': (n_entries / n_cells) if n_cells else 0.0,
        }
