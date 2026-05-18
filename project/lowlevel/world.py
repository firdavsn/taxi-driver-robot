"""
world.py

Project-side World impl backed by an OccupancyGrid + Euclidean distance
transform. Decoupled: knows about numpy/scipy but not about ROS or
nav_msgs. The planner ROS node unpacks nav_msgs/OccupancyGrid into
(occupied mask, resolution, origin) and calls OccupancyGridWorld.build.

Robot is treated as a circle: collision reduces to a 2D distance lookup
against clearance_m (R_robot + safety margin). clearance_m is folded
into a precomputed free_mask (bool) at build time so per-call lookups
are a single fancy-indexed read -- no compare, no float fetch.

Obstacle-map flow:
  accumulate_scan_logodds(...)  -- per-scan, increment log-odds at hits
  commit_obstacles(threshold)   -- threshold log-odds -> dyn_mask, refresh
  clear_obstacle_map()          -- reset log-odds + dyn_mask
  occupancy_grid()              -- (H, W) int8 (0/100) for RVIZ pub
"""
import numpy as np
import scipy.ndimage as ndi


class OccupancyGridWorld:
    """Free-mask + EDT world (slots; hot-path).

    Invariants:
    - free_mask[v, u] = (dist >= clearance_m); u = int((x-ox)/res), v = int((y-oy)/res).
    - Dyn layer: _logodds (float, per-scan accum) + _dyn_mask (bool, set on commit);
      both reset by clear_obstacle_map; _refresh re-runs EDT over static | dyn.
    - _version bumps on commit/clear -> PRM lazy-edge cache invalidates.
    """
    __slots__ = ("free_mask", "dist", "res", "inv_res",
                 "ox", "oy", "H", "W", "clearance_m", "_bounds",
                 "_static_occ", "_dyn_mask", "_logodds", "_version")

    def __init__(self, free_mask: np.ndarray, dist: np.ndarray,
                 res: float, ox: float, oy: float, clearance_m: float,
                 static_occ: np.ndarray) -> None:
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
        self._logodds = np.zeros(static_occ.shape, dtype=np.float32)
        self._version = 0

    @classmethod
    def build(cls, occupied: np.ndarray, resolution: float,
              origin_xy: tuple[float, float], clearance_m: float
              ) -> "OccupancyGridWorld":
        """Build from a raw occupancy mask via scipy EDT."""
        if occupied.dtype != bool:
            occupied = occupied.astype(bool)
        dist = ndi.distance_transform_edt(~occupied) * float(resolution)
        free_mask = np.ascontiguousarray(dist >= float(clearance_m))
        dist = np.ascontiguousarray(dist.astype(np.float32))
        return cls(free_mask, dist, float(resolution),
                   float(origin_xy[0]), float(origin_xy[1]),
                   float(clearance_m), static_occ=occupied.copy())

    def is_free(self, x: float, y: float) -> bool:
        """True iff (x, y) is in-bounds and the inflated robot fits.

        Uses / res (not * inv_res) to stay numerically identical to
        any caller that converts world->grid via / res. The two are
        math-equal but float-wise can disagree by +/-1 cell at exact-integer
        indices -- silently kills planners w/ a "start not free" false neg.
        """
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

    def bounds(self) -> tuple[float, float, float, float]:
        """World extent [m]: (xmin, xmax, ymin, ymax). Cached."""
        return self._bounds

    def nearest_free(self, x: float, y: float, max_radius_m: float
                     ) -> tuple[float, float] | None:
        """Nearest free-mask cell center to (x, y) within max_radius_m.

        Used to snap an illegal planner start (bot parked inside inflation
        buffer) onto the closest legal cell so a path can still be produced.
        Returns world (x, y) [m] or None if no free cell within radius.
        """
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
        """Nearest cell whose EDT distance >= min_dist_m, within max_radius_m.

        Used for stuck-recovery: when the bot is parked inside the inflation
        buffer, finds the closest cell that is genuinely past min_dist_m of
        clearance (not just barely on the free-mask boundary) so it can be
        used as an escape waypoint.
        """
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
        """Mutation counter. PRM lazy-edge cache invalidates on bump."""
        return int(self._version)

    # ---- Obstacle map --------------------------------------------------

    def accumulate_scan_logodds(self, xs: np.ndarray, ys: np.ndarray,
                                l_hit: float) -> int:
        """Increment log-odds at hit cells. xs, ys are world-frame hit
        coords (already filtered for free + wall margin upstream). Each
        beam contributes l_hit to its single cell; multiple beams in
        same scan or across scans accumulate. Returns in-bounds hit count.
        """
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v = u[in_b], v[in_b]
        np.add.at(self._logodds, (v, u), np.float32(l_hit))
        return int(in_b.sum())

    def commit_obstacles(self, threshold: float) -> int:
        """Threshold log-odds -> dyn_mask, _refresh, version++. Returns
        count of cells now marked blocked. Idempotent if no cells cross.
        """
        new_dyn = self._logodds > float(threshold)
        if np.array_equal(new_dyn, self._dyn_mask):
            return int(new_dyn.sum())
        self._dyn_mask = new_dyn
        self._refresh()
        self._version += 1
        return int(new_dyn.sum())

    def clear_obstacle_map(self) -> None:
        """Zero log-odds + dyn_mask. _refresh + version++ iff dyn changed."""
        self._logodds[:] = 0.0
        if not self._dyn_mask.any():
            return
        self._dyn_mask = np.zeros_like(self._static_occ)
        self._refresh()
        self._version += 1

    def augment_robot_detections(self, tower_radius_m: float,
                                 body_radius_m: float) -> int:
        """Find tower-shaped clusters in _dyn_mask -> inflate to body_radius.

        Other robots show up as tiny lidar-tower clusters (~3.5 cm cylinder
        is all we see; 30 cm chassis is below scan plane). Without this,
        PRM routes through the chassis. _refresh + version++ iff any cell
        flipped (PRM lazy edges re-validate). Returns detection count.
        """
        # NOTE: three detectors available -- swap by editing the import +
        # call below. Tuning: scripts/tune_robot_detect.py.
        from project.lowlevel.robot_detect import (
            check_for_semicircles_simple,
            # check_for_semicircles_kasa,
            # check_for_semicircles_hough,
        )
        if not self._dyn_mask.any():
            return 0
        detections = check_for_semicircles_simple(
            self._dyn_mask, self.res, (self.ox, self.oy), tower_radius_m)
        if not detections:
            return 0

        yy, xx = np.ogrid[:self.H, :self.W]
        body_cells = body_radius_m / self.res
        changed = False
        for cx, cy, _r in detections:
            cu = (cx - self.ox) / self.res - 0.5
            cv = (cy - self.oy) / self.res - 0.5
            disk = (xx - cu) ** 2 + (yy - cv) ** 2 <= body_cells ** 2
            if (disk & ~self._dyn_mask).any():
                self._dyn_mask |= disk
                changed = True

        if changed:
            self._refresh()
            self._version += 1
        return len(detections)

    def occupancy_grid(self) -> np.ndarray:
        """(H, W) int8: 100 where (static OR dyn), 0 elsewhere. RVIZ-ready."""
        return np.where(self._static_occ | self._dyn_mask,
                        np.int8(100), np.int8(0))

    def _refresh(self) -> None:
        """Re-derive free_mask + dist via EDT over static | dyn occupancy."""
        eff_occ = self._static_occ | self._dyn_mask
        dist = ndi.distance_transform_edt(~eff_occ) * self.res
        self.free_mask = np.ascontiguousarray(dist >= self.clearance_m)
        self.dist = np.ascontiguousarray(dist.astype(np.float32))

    def _bresenham(self, u_start: int, v_start: int, u_end: int, v_end: int) -> list[tuple[int, int]]:
        """Bresenham's line algorithm: grid cells along ray from start to end (inclusive).
        
        Used for ray-casting in scan accumulation: all cells along the ray from
        origin (u_start, v_start) to hit (u_end, v_end) are marked as free with
        decayed log-odds (they were traversed by the laser beam).
        
        Args:
            u_start, v_start: Origin cell (u, v) in grid coordinates
            u_end, v_end: Hit cell (u, v) in grid coordinates
            
        Returns:
            List of (u, v) grid cells along the ray, inclusive of start and end.
        """
        du = abs(u_end - u_start)
        dv = abs(v_end - v_start)
        u_step = 1 if u_end > u_start else -1
        v_step = 1 if v_end > v_start else -1
        
        cells = []
        
        if du > dv:
            # More horizontal: step in u direction
            err = du / 2.0
            v = v_start
            for u in range(u_start, u_end + u_step, u_step):
                cells.append((u, v))
                err -= dv
                if err < 0:
                    v += v_step
                    err += du
        else:
            # More vertical: step in v direction
            err = dv / 2.0
            u = u_start
            for v in range(v_start, v_end + v_step, v_step):
                cells.append((u, v))
                err -= du
                if err < 0:
                    u += u_step
                    err += dv
        
        return cells
