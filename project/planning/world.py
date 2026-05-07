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

Plain __slots__ class (not a dataclass) so all hot-path scalars
(inv_res, ox, oy, H, W, _bounds) are flat fields, avoiding
tuple unpacks and shape lookups on every is_free call.
"""
import numpy as np
import scipy.ndimage as ndi


class OccupancyGridWorld:
    """is_free / bounds backed by a precomputed binary free-mask.

    World point (x, y) [m] -> grid index
        col = int((x - ox) * inv_res),   row = int((y - oy) * inv_res)
    Free iff free_mask[row, col] (which is dist >= clearance_m,
    folded in at build time).

    Fields:
        free_mask -- (H, W) bool, True where the inflated robot fits.
        dist -- (H, W) float32 Euclidean dist to wall [m]; kept for
                      future cost-aware planners + debug viz.
        res -- meters per cell.
        inv_res -- 1.0 / res, cached for hot-path multiplies.
        ox, oy -- origin (world coords of cell (row=0, col=0)).
        H, W -- free_mask shape, cached.
        clearance_m -- R_robot + safety margin [m] (build-time, immutable).
        _bounds -- (xmin, xmax, ymin, ymax) cached for the sampler.
    """
    __slots__ = ("free_mask", "dist", "res", "inv_res",
                 "ox", "oy", "H", "W", "clearance_m", "_bounds")

    def __init__(self, free_mask: np.ndarray, dist: np.ndarray,
                 res: float, ox: float, oy: float, clearance_m: float):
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

    @classmethod
    def build(cls, occupied: np.ndarray, resolution: float,
              origin_xy: tuple[float, float], clearance_m: float
              ) -> "OccupancyGridWorld":
        """Build from a raw occupancy mask via scipy EDT.

        Folds clearance_m into a precomputed bool free_mask so per-call
        lookups skip the float compare. Note: distance_transform_edt of
        an all-occupied input returns 0 everywhere; an all-free input
        returns finite distances bounded by the array shape.

        Args:
            occupied -- (H, W) bool, True where occupied/wall.
            resolution -- m/cell.
            origin_xy -- (ox, oy) [m]: world coord of cell (row=0, col=0).
            clearance_m -- R_robot + safety margin [m].
        Returns: OccupancyGridWorld w/ EDT + free-mask precomputed.
        """
        if occupied.dtype != bool:
            occupied = occupied.astype(bool)
        free = ~occupied
        dist = ndi.distance_transform_edt(free) * float(resolution)
        free_mask = np.ascontiguousarray(dist >= float(clearance_m))
        dist = np.ascontiguousarray(dist.astype(np.float32))
        return cls(free_mask, dist, float(resolution),
                   float(origin_xy[0]), float(origin_xy[1]),
                   float(clearance_m))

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
        """Vectorized is_free. OOB pts return False. Uses / res to match
        is_free (see that docstring for the FP-parity rationale)."""
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        np.clip(u, 0, self.W - 1, out=u)
        np.clip(v, 0, self.H - 1, out=v)
        out = self.free_mask[v, u]
        out &= in_b
        return out

    def dist_at_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized EDT distance-to-wall lookup [m]. OOB pts return 0.0
        (treated as "wall-adjacent"). Used by the planner for wall-repulsion
        cost bias. Same trunc-via-/res indexing as is_free for FP parity.
        """
        u = ((xs - self.ox) / self.res).astype(np.intp)
        v = ((ys - self.oy) / self.res).astype(np.intp)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        np.clip(u, 0, self.W - 1, out=u)
        np.clip(v, 0, self.H - 1, out=v)
        out = self.dist[v, u].astype(np.float32, copy=True)
        out[~in_b] = 0.0
        return out

    def bounds(self) -> tuple[float, float, float, float]:
        """World extent [m]. Returns: (xmin, xmax, ymin, ymax). Cached."""
        return self._bounds

    def version(self) -> int:
        """World mutation counter; 0 for this static impl. Forward hook
        for future dynamic-obstacle subclasses (PRM's lazy edge cache
        invalidates when this bumps).
        """
        return 0
