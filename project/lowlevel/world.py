"""
world.py

OccupancyGrid + EDT world. Bot = circle; clearance_m folded into
free_mask at build (lookup = single fancy-index read).
Obstacle-map flow: accumulate_scan_logodds -> commit_obstacles -> _refresh.
"""
import os
from contextlib import contextmanager

import numpy as np
import scipy.ndimage as ndi
import yaml
from PIL import Image


class OccupancyGridWorld:
    """Free-mask + EDT world (slots; hot-path).

    Invariants:
    - free_mask[v, u] = (dist >= clearance_m); u=int((x-ox)/res), v=int((y-oy)/res).
    - Dyn layers: _logodds (accum) + _dyn_mask (set on commit, lidar-derived)
      + _robot_mask (TTL-gated /robot_detections disks). _refresh re-runs EDT
      over static | dyn | robot.
    - _version bumps on commit/clear/robot-set -> PRM lazy-edge cache invalidates.
    """
    __slots__ = ("free_mask", "dist", "res", "inv_res",
                 "ox", "oy", "H", "W", "clearance_m", "_bounds",
                 "_static_occ", "_dyn_mask", "_robot_mask", "_logodds", "_version",
                 "_static_dist", "_interior_seed", "_commit_threshold", "_seed_value")

    def __init__(self, free_mask: np.ndarray, dist: np.ndarray,
                 res: float, ox: float, oy: float, clearance_m: float,
                 static_occ: np.ndarray,
                 static_dist: np.ndarray | None = None,
                 commit_threshold: float = 1.70) -> None:
        self.free_mask = free_mask
        self.dist = dist
        self.res = float(res)
        self.inv_res = 1.0 / float(res)
        self.ox = float(ox)
        self.oy = float(oy)
        H, W = free_mask.shape
        self.H, self.W = int(H), int(W)
        self.clearance_m = float(clearance_m)
        self._bounds = (self.ox, self.ox + W * self.res,
                        self.oy, self.oy + H * self.res)
        self._static_occ = static_occ
        self._dyn_mask = np.zeros_like(static_occ)
        self._robot_mask = np.zeros_like(static_occ)
        self._logodds = np.zeros(static_occ.shape, dtype=np.float32)
        self._version = 0
        # Perimeter EDT + belief params (B1/B2).
        self._static_dist = static_dist if static_dist is not None else dist.copy()
        self._interior_seed = np.zeros(static_occ.shape, dtype=bool)
        self._commit_threshold = float(commit_threshold)
        self._seed_value = 0.0

    @classmethod
    def build(cls, occupied: np.ndarray, resolution: float,
              origin_xy: tuple[float, float], clearance_m: float,
              commit_threshold: float = 1.70) -> "OccupancyGridWorld":
        """Build from raw occ mask via scipy EDT."""
        if occupied.dtype != bool:
            occupied = occupied.astype(bool)
        dist = ndi.distance_transform_edt(~occupied) * float(resolution)
        free_mask = np.ascontiguousarray(dist >= float(clearance_m))
        dist = np.ascontiguousarray(dist.astype(np.float32))
        # Independent copy: _static_dist must NEVER alias self.dist (_refresh overwrites it).
        static_dist = np.ascontiguousarray(dist.copy())
        return cls(free_mask, dist, float(resolution),
                   float(origin_xy[0]), float(origin_xy[1]),
                   float(clearance_m), static_occ=occupied.copy(),
                   static_dist=static_dist,
                   commit_threshold=commit_threshold)

    @staticmethod
    def load_occupancy_from_yaml(
        yaml_path: str, walls_only: bool = False
    ) -> "tuple[np.ndarray, float, tuple[float, float]]":
        """PGM -> (occupied, resolution_m, origin_xy).

        walls_only=False: unknown band folded in (matches plan.py cb_map).
        walls_only=True:  p>=oth only -- no unknown band, for interior classifier.
        Returns occupied with row0=world-bottom (flipud applied).
        """
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        img_path = meta['image']
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(yaml_path), img_path)
        res = float(meta['resolution'])
        origin = meta['origin']                 # [ox, oy, oyaw]
        oth = float(meta.get('occupied_thresh', 0.65))
        fth = float(meta.get('free_thresh', 0.196))
        negate = int(meta.get('negate', 0))
        pix = np.asarray(Image.open(img_path), dtype=np.uint8)
        if pix.ndim == 3:
            pix = pix[..., 0]
        # ROS map_server: p = (255-pix)/255, or pix/255 if negate.
        p = (pix.astype(np.float32) / 255.0
             if negate else (255 - pix).astype(np.float32) / 255.0)
        if walls_only:
            occupied_top = p >= oth
        else:
            # Unknown band (fth < p < oth) folded in as occupied, matching plan.py.
            occupied_top = (p >= oth) | ((p > fth) & (p < oth))
        # Image row 0 is top; world y=0 at origin grows upward -> flip.
        occupied = np.flipud(occupied_top)
        return occupied, res, (float(origin[0]), float(origin[1]))

    @classmethod
    def from_map_yaml(cls, yaml_path: str, clearance_m: float
                      ) -> "OccupancyGridWorld":
        """Build world from ROS nav_msgs map yaml (no ROS dep).

        Mirrors nodes/plan.py:cb_map: unknown (between free_thresh and
        occupied_thresh) treated as occupied. Pixel y-axis flipped to match
        ROS map convention (image row 0 = top, world y increases upward).
        """
        occupied, res, origin_xy = cls.load_occupancy_from_yaml(yaml_path, walls_only=False)
        return cls.build(occupied, res, origin_xy, clearance_m)

    def is_free(self, x: float, y: float) -> bool:
        """True iff (x, y) in-bounds + inflated bot fits."""
        # Uses /res not *inv_res to stay float-identical w/ callers that
        # convert world->grid via /res; mismatch = +/-1 cell at integer
        # indices -> silent "start not free" false neg.
        u = int((x - self.ox) / self.res)
        v = int((y - self.oy) / self.res)
        if not (0 <= u < self.W and 0 <= v < self.H):
            return False
        return bool(self.free_mask[v, u])

    def is_free_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized is_free. OOB pts -> False."""
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        np.clip(u, 0, self.W - 1, out=u)
        np.clip(v, 0, self.H - 1, out=v)
        out = self.free_mask[v, u]
        out &= in_b
        return out

    def dist_at_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized EDT distance-to-wall [m]. OOB -> 0.0."""
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        np.clip(u, 0, self.W - 1, out=u)
        np.clip(v, 0, self.H - 1, out=v)
        out = self.dist[v, u].astype(np.float32, copy=True)
        out[~in_b] = 0.0
        return out

    def static_wall_dist_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized static-only EDT [m] (ignores dyn/robot layers). OOB -> 0.0."""
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        np.clip(u, 0, self.W - 1, out=u)
        np.clip(v, 0, self.H - 1, out=v)
        out = self._static_dist[v, u].astype(np.float32, copy=True)
        out[~in_b] = 0.0
        return out

    def in_bounds_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Bool mask: True where (x, y) maps to a valid grid cell."""
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        return (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)

    def bounds(self) -> tuple[float, float, float, float]:
        """World extent [m]: (xmin, xmax, ymin, ymax)."""
        return self._bounds

    def nearest_free(self, x: float, y: float, max_radius_m: float
                     ) -> tuple[float, float] | None:
        """Nearest free-mask cell center to (x, y) w/in radius; None if absent."""
        u0 = int((x - self.ox) / self.res)
        v0 = int((y - self.oy) / self.res)
        r = int(max_radius_m / self.res) + 1
        u_lo, u_hi = max(0, u0 - r), min(self.W, u0 + r + 1)
        v_lo, v_hi = max(0, v0 - r), min(self.H, v0 + r + 1)
        sub = self.free_mask[v_lo:v_hi, u_lo:u_hi]
        if not sub.any():
            return None
        vs, us = np.where(sub)
        us = us + u_lo
        vs = vs + v_lo
        du = us - u0
        dv = vs - v0
        d2 = du * du + dv * dv
        k = int(d2.argmin())
        dist_m = float(np.sqrt(d2[k])) * self.res
        if dist_m > max_radius_m:
            return None
        u, v = int(us[k]), int(vs[k])
        return ((u + 0.5) * self.res + self.ox,
                (v + 0.5) * self.res + self.oy)

    def nearest_safe(self, x: float, y: float, min_dist_m: float,
                     max_radius_m: float) -> tuple[float, float] | None:
        """Nearest cell w/ EDT >= min_dist_m w/in radius (stuck-recovery escape waypt)."""
        u0 = int((x - self.ox) / self.res)
        v0 = int((y - self.oy) / self.res)
        r = int(max_radius_m / self.res) + 1
        u_lo, u_hi = max(0, u0 - r), min(self.W, u0 + r + 1)
        v_lo, v_hi = max(0, v0 - r), min(self.H, v0 + r + 1)
        sub = self.dist[v_lo:v_hi, u_lo:u_hi] >= min_dist_m
        if not sub.any():
            return None
        vs, us = np.where(sub)
        us = us + u_lo
        vs = vs + v_lo
        du = us - u0
        dv = vs - v0
        d2 = du * du + dv * dv
        k = int(d2.argmin())
        dist_m = float(np.sqrt(d2[k])) * self.res
        if dist_m > max_radius_m:
            return None
        u, v = int(us[k]), int(vs[k])
        return ((u + 0.5) * self.res + self.ox,
                (v + 0.5) * self.res + self.oy)

    def version(self) -> int:
        """Mutation counter; PRM lazy-edge cache invalidates on bump."""
        return int(self._version)

    # ---- Obstacle map --------------------------------------------------

    def accumulate_scan_logodds(self, xs: np.ndarray, ys: np.ndarray,
                                l_hit: float,
                                lo: float | None = None,
                                hi: float | None = None) -> int:
        """+l_hit at each hit cell (world-frame, prefiltered). Returns in-bounds count.

        lo/hi clamp touched cells -> bounded clear time (else saturated cells
        never decay below threshold). Omit both to leave log-odds unbounded.
        """
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v = u[in_b], v[in_b]
        np.add.at(self._logodds, (v, u), np.float32(l_hit))
        if lo is not None or hi is not None:
            self._logodds[v, u] = np.clip(self._logodds[v, u], lo, hi)
        return int(in_b.sum())

    def decay_logodds(self, step: float,
                      lo: float | None = None,
                      hi: float | None = None) -> None:
        """Ambient time-decay: subtract `step` from all log-odds cells EXCEPT _interior_seed.

        Seeded inner-wall cells never ambiently fade (known boxes shouldn't
        evaporate from inattention); they clear only via observed-free ray decay
        (accumulate_scan_logodds with negative l_hit). When _interior_seed is
        all-False (default / un-seeded worlds), ~_interior_seed is all-True ->
        decays everything, preserving prior behavior. No-op if step==0; clamps
        to [lo, hi] if given.
        """
        if step == 0.0:
            return
        self._logodds[~self._interior_seed] -= np.float32(step)
        if lo is not None or hi is not None:
            np.clip(self._logodds, lo, hi, out=self._logodds)

    def commit_obstacles(self, threshold: float) -> int:
        """Threshold log-odds -> dyn_mask; _refresh + version++ iff changed."""
        new_dyn = self._logodds > float(threshold)
        if np.array_equal(new_dyn, self._dyn_mask):
            return int(new_dyn.sum())
        self._dyn_mask = new_dyn
        self._refresh()
        self._version += 1
        return int(new_dyn.sum())

    def seed_interior(self, interior_mask: np.ndarray, seed_value: float,
                      lo: float, hi: float) -> None:
        """Store interior seed mask + clamp seed_value to [lo, hi]; write into _logodds.

        Does NOT call _refresh -- caller commits when ready (avoids a redundant
        EDT rebuild if commit follows immediately).
        """
        self._interior_seed = interior_mask.astype(bool)
        self._seed_value = float(np.clip(seed_value, lo, hi))
        self._logodds[self._interior_seed] = self._seed_value

    def commit_belief(self) -> int:
        """Threshold _logodds -> _dyn_mask via _commit_threshold; version++ iff changed."""
        return self.commit_obstacles(self._commit_threshold)

    def clear_obstacle_map(self) -> None:
        """Zero log-odds (re-apply seed), re-derive _dyn_mask; version++ iff changed."""
        self._logodds[:] = 0.0
        self._logodds[self._interior_seed] = self._seed_value
        self.commit_belief()

    def reset_dyn_mask(self) -> None:
        """Re-derive _dyn_mask from current _logodds (incl. seed); version++ iff changed.

        Preserves _logodds so evidence between 1Hz retries is retained.
        Seeded cells re-enter _dyn_mask immediately if logodds >= threshold.
        """
        self.commit_belief()

    def set_robot_detections(self, centers_xy: list[tuple[float, float]],
                             body_radius_m: float) -> int:
        """Replace _robot_mask w/ body-radius disks at centers; clear if empty.

        Caller (plan.py timer) feeds TTL-gated /robot_detections, so empty
        centers => stale => mask cleared. _refresh + version++ iff changed.
        """
        new_robot = np.zeros_like(self._static_occ)
        if centers_xy:
            yy, xx = np.ogrid[:self.H, :self.W]
            body_cells = body_radius_m / self.res
            for cx, cy in centers_xy:
                cu = (cx - self.ox) / self.res - 0.5
                cv = (cy - self.oy) / self.res - 0.5
                new_robot |= (xx - cu) ** 2 + (yy - cv) ** 2 <= body_cells ** 2
        if np.array_equal(new_robot, self._robot_mask):
            return int(new_robot.sum())
        self._robot_mask = new_robot
        self._refresh()
        self._version += 1
        return int(new_robot.sum())

    def set_dynamic_from_detections(self, centers_xy: list[tuple[float, float]],
                                    body_radius_m: float,
                                    accumulate: bool = False) -> int:
        """Paint body-radius disks at detection centers into dyn layer.

        accumulate=False replaces _dyn_mask (frame-independent); True ORs in
        so prior detections persist (caller drives reset). _refresh +
        version++ iff mask changed.
        """
        if accumulate:
            new_dyn = self._dyn_mask.copy()
        else:
            new_dyn = np.zeros_like(self._static_occ)
        if centers_xy:
            yy, xx = np.ogrid[:self.H, :self.W]
            body_cells = body_radius_m / self.res
            for cx, cy in centers_xy:
                cu = (cx - self.ox) / self.res - 0.5
                cv = (cy - self.oy) / self.res - 0.5
                new_dyn |= (xx - cu) ** 2 + (yy - cv) ** 2 <= body_cells ** 2
        if np.array_equal(new_dyn, self._dyn_mask):
            return int(new_dyn.sum())
        self._dyn_mask = new_dyn
        self._refresh()
        self._version += 1
        return int(new_dyn.sum())

    @contextmanager
    def transient_detections(self, centers_xy: list[tuple[float, float]],
                             body_radius_m: float):
        """Scoped dyn-mask overlay: bake disks on enter, restore on exit."""
        if not centers_xy:
            yield
            return
        snapshot = self._dyn_mask.copy()
        try:
            yy, xx = np.ogrid[:self.H, :self.W]
            body_cells = body_radius_m / self.res
            new_dyn = self._dyn_mask.copy()
            for cx, cy in centers_xy:
                cu = (cx - self.ox) / self.res - 0.5
                cv = (cy - self.oy) / self.res - 0.5
                new_dyn |= (xx - cu) ** 2 + (yy - cv) ** 2 <= body_cells ** 2
            # Bake inside try: _refresh exception still triggers finally restore.
            if not np.array_equal(new_dyn, self._dyn_mask):
                self._dyn_mask = new_dyn
                self._refresh()
                self._version += 1
            yield
        finally:
            if not np.array_equal(snapshot, self._dyn_mask):
                self._dyn_mask = snapshot
                try:
                    self._refresh()
                except Exception:
                    pass
                self._version += 1

    def occupancy_grid(self) -> np.ndarray:
        """(H, W) int8: 100 where (static | dyn | robot), 0 else; RVIZ-ready."""
        return np.where(self._static_occ | self._dyn_mask | self._robot_mask,
                        np.int8(100), np.int8(0))

    def _refresh(self) -> None:
        """Re-derive free_mask + dist via EDT over static | dyn | robot occupancy."""
        eff_occ = self._static_occ | self._dyn_mask | self._robot_mask
        dist = ndi.distance_transform_edt(~eff_occ) * self.res
        # Race window: cg_mpc reads dist concurrently via dist_at_batch.
        # Write dist first so a free_mask=True cell never points at stale dist.
        self.dist = np.ascontiguousarray(dist.astype(np.float32))
        self.free_mask = np.ascontiguousarray(dist >= self.clearance_m)

    def _bresenham(self, u_start: int, v_start: int, u_end: int, v_end: int) -> list[tuple[int, int]]:
        """Bresenham line: grid cells along ray start->end (inclusive)."""
        du = abs(u_end - u_start)
        dv = abs(v_end - v_start)
        u_step = 1 if u_end > u_start else -1
        v_step = 1 if v_end > v_start else -1

        cells = []

        if du > dv:
            err = du / 2.0
            v = v_start
            for u in range(u_start, u_end + u_step, u_step):
                cells.append((u, v))
                err -= dv
                if err < 0:
                    v += v_step
                    err += du
        else:
            err = dv / 2.0
            u = u_start
            for v in range(v_start, v_end + v_step, v_step):
                cells.append((u, v))
                err -= du
                if err < 0:
                    u += u_step
                    err += dv

        return cells


def medial_axis(free: np.ndarray) -> np.ndarray:
    """EDT-ridge medial axis of free space (no skimage dep).

    A free cell sits on the axis when an adjacent free cell's nearest-obstacle
    feature jumps to a different boundary arc -- i.e. the cell is ~equidistant
    from >=2 boundary points (the medial-axis definition). This is the ridge
    the MedialAxisSampler tiles.

    Args:    free -- bool navigable mask (True=free), row0=bottom.
    Returns: bool mask, same shape; True = on medial axis.
    """
    _, inds = ndi.distance_transform_edt(free, return_indices=True)
    fy, fx = inds.astype(np.int32)
    axis = np.zeros(free.shape, dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):        # 4 unique adjacencies
        sfy = np.roll(fy, (-dy, -dx), axis=(0, 1))
        sfx = np.roll(fx, (-dy, -dx), axis=(0, 1))
        gap = np.hypot((fy - sfy).astype(np.float64), (fx - sfx).astype(np.float64))
        both = free & np.roll(free, (-dy, -dx), axis=(0, 1))
        axis |= both & (gap > 2.0)                          # >sqrt2 px => features on opposite walls
    return axis
