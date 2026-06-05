"""
world.py

OccupancyGrid + EDT world. Bot = circle; clearance_m folded into
free_mask at build (lookup = single fancy-index read).
Obstacle-map flow: accumulate_scan_logodds -> update_tiers -> commit_belief
/ commit_semiperm (two-sub-mask: _semiperm_occ | _dyn_occ) -> _refresh.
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
                 "_static_dist", "_semiperm", "_commit_threshold", "_seed_value",
                 "_semiperm_occ", "_dyn_occ", "_promote_dwell", "_demote_dwell",
                 "_logodds_min", "_l_promote", "_l_demote", "_n_promote", "_n_demote",
                 "_seed_mask")

    def __init__(self, free_mask: np.ndarray, dist: np.ndarray,
                 res: float, ox: float, oy: float, clearance_m: float,
                 static_occ: np.ndarray,
                 static_dist: np.ndarray | None = None,
                 commit_threshold: float = 1.70,
                 logodds_min: float = 0.0,
                 l_promote: float = 3.0, l_demote: float = 0.8,
                 n_promote: int = 40, n_demote: int = 4) -> None:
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
        self._semiperm = np.zeros(static_occ.shape, dtype=bool)
        self._seed_mask: np.ndarray | None = None   # fixed original seed set (reboost target)
        self._commit_threshold = float(commit_threshold)
        self._seed_value = 0.0
        # Three-tier state: committed sub-masks + promote/demote dwell counters.
        self._semiperm_occ = np.zeros(static_occ.shape, dtype=bool)
        self._dyn_occ = np.zeros(static_occ.shape, dtype=bool)
        self._promote_dwell = np.zeros(static_occ.shape, dtype=np.int16)
        self._demote_dwell = np.zeros(static_occ.shape, dtype=np.int16)
        self._logodds_min = float(logodds_min)
        self._l_promote = float(l_promote)
        self._l_demote = float(l_demote)
        self._n_promote = int(n_promote)
        self._n_demote = int(n_demote)

    @classmethod
    def build(cls, occupied: np.ndarray, resolution: float,
              origin_xy: tuple[float, float], clearance_m: float,
              commit_threshold: float = 1.70,
              logodds_min: float = 0.0,
              l_promote: float = 3.0, l_demote: float = 0.8,
              n_promote: int = 40, n_demote: int = 4) -> "OccupancyGridWorld":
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
                   commit_threshold=commit_threshold,
                   logodds_min=logodds_min,
                   l_promote=l_promote, l_demote=l_demote,
                   n_promote=n_promote, n_demote=n_demote)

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

    def decay_logodds(self, step: float, semiperm_step: float = 0.0,
                      lo: float | None = None,
                      hi: float | None = None) -> None:
        """Ambient time-decay: subtract `step` from non-semiperm cells, `semiperm_step` from semiperm.

        Two rates so semi-permanent cells fade SLOWLY (semiperm_step << step):
        real walls re-observed each scan get +logodds_hit, which outpaces the
        slow rate, so they persist; only persistently-unobserved (occluded /
        unreachable) semiperm fades below threshold and stops blocking -- this
        unsticks a robot boxed in by false/stale semiperm. semiperm_step=0.0
        (default) reproduces the legacy "semiperm never ambiently fades"
        behavior. No-op if both steps 0; clamps to [lo, hi] if given.
        """
        if step == 0.0 and semiperm_step == 0.0:
            return
        if step:
            self._logodds[~self._semiperm] -= np.float32(step)
        if semiperm_step:
            self._logodds[self._semiperm] -= np.float32(semiperm_step)
        if lo is not None or hi is not None:
            np.clip(self._logodds, lo, hi, out=self._logodds)

    def update_tiers(self, swept_free: np.ndarray,
                     allow_promote: bool = True) -> np.ndarray:
        """Promote-freeze / demote-decay FSM on the semi-permanent tier.

        Promote: a non-robot cell held >l_promote for n_promote scans joins
        _semiperm. Demote: a semiperm cell observed swept-free <l_demote for
        n_demote scans leaves _semiperm + floors to logodds_min. Robot-covered
        cells freeze the promote dwell (held, not incremented/reset). Does NOT
        _refresh / bump version -- the commit timer propagates.

        allow_promote=False (loc-gate / promote toggle): skip promotion + zero the
        promote dwell, so promotion needs n_promote consecutive scans after re-enable.
        Demote stays active -> clear-only mode.

        Args:    swept_free    -- (H, W) bool; cell was ray-swept free this scan.
                 allow_promote -- gate dyn -> semiperm promotion.
        Returns: (H, W) bool mask of cells demoted this scan.
        """
        # ---- Promote (freeze under robot cover) ----
        if allow_promote:
            promote_lvl = (~self._semiperm) & (self._logodds > self._l_promote)
            hot = promote_lvl & (~self._robot_mask)
            self._promote_dwell[hot] += 1
            self._promote_dwell[~promote_lvl] = 0      # reset only on a genuine band excursion
            newly = hot & (self._promote_dwell >= self._n_promote)
            self._semiperm |= newly
            self._promote_dwell[newly] = 0
        else:
            self._promote_dwell[:] = 0
        # ---- Demote (swept-gated decay) ----
        cold = self._semiperm & swept_free & (self._logodds < self._l_demote)
        cool = self._semiperm & ~cold
        self._demote_dwell[cold] += 1
        self._demote_dwell[cool] = np.maximum(self._demote_dwell[cool] - 1, 0)
        drop = self._semiperm & (self._demote_dwell >= self._n_demote)
        self._semiperm &= ~drop
        self._logodds[drop] = self._logodds_min
        self._demote_dwell[drop] = 0
        np.clip(self._promote_dwell, 0, self._n_promote, out=self._promote_dwell)
        np.clip(self._demote_dwell,  0, self._n_demote,  out=self._demote_dwell)
        return drop

    def seed_interior(self, interior_mask: np.ndarray, seed_value: float,
                      lo: float, hi: float) -> None:
        """Store interior seed mask + clamp seed_value to [lo, hi]; write into _logodds.

        Does NOT call _refresh -- caller commits when ready (avoids a redundant
        EDT rebuild if commit follows immediately).
        """
        self._semiperm = interior_mask.astype(bool)
        self._seed_mask = self._semiperm.copy()   # fixed; _semiperm later grows via promotion
        self._seed_value = float(np.clip(seed_value, lo, hi))
        self._logodds[self._semiperm] = self._seed_value

    def reboost_seed(self) -> int:
        """Re-stamp ALL originally-seeded inner-wall cells back up to seed_value.

        Uses the constant _seed_mask (captured at seed_interior), independent of
        the current _semiperm flag -> demoted/eroded inner walls are restored.
        Re-arms _semiperm so restored cells rejoin the semiperm tier (slow decay,
        committed by commit_semiperm). np.maximum: never lowers actively-hit walls.
        No _refresh; commit_semiperm timer re-derives _semiperm_occ + propagates.

        Returns: # cells actually raised (were below seed_value).
        """
        if self._seed_mask is None:
            return 0
        m = self._seed_mask
        self._semiperm[m] = True
        n_healed = int((self._logodds[m] < np.float32(self._seed_value)).sum())
        self._logodds[m] = np.maximum(self._logodds[m], np.float32(self._seed_value))
        return n_healed

    def commit_belief(self) -> int:
        """Compose _dyn_mask from both tiers (>_commit_threshold); version++ iff changed.

        Splits above-threshold cells into disjoint _semiperm_occ / _dyn_occ
        sub-masks, then ORs them into _dyn_mask. Returns committed cell count.
        """
        self._dyn_occ      = (~self._semiperm) & (self._logodds > self._commit_threshold)
        self._semiperm_occ =   self._semiperm  & (self._logodds > self._commit_threshold)
        new_dyn = self._semiperm_occ | self._dyn_occ
        if np.array_equal(new_dyn, self._dyn_mask):
            return int(new_dyn.sum())
        self._dyn_mask = new_dyn
        self._refresh()
        self._version += 1
        return int(new_dyn.sum())

    def commit_semiperm(self) -> bool:
        """Re-compose _dyn_mask remove-only: drop promoted/demoted cells from _dyn_occ.

        NEVER adds dynamic cells (Q2) -- only the commit_belief replan path
        introduces fresh dynamic evidence. Returns True iff composition changed.
        """
        self._semiperm_occ = self._semiperm & (self._logodds > self._commit_threshold)
        # Remove promoted + demote-floored/faded; never add (Q2).
        self._dyn_occ &= (~self._semiperm) & (self._logodds > self._commit_threshold)
        new_dyn = self._semiperm_occ | self._dyn_occ
        if np.array_equal(new_dyn, self._dyn_mask):
            return False
        self._dyn_mask = new_dyn
        self._refresh()
        self._version += 1
        return True

    def clear_obstacle_map(self) -> None:
        """Floor non-semiperm log-odds, preserve semiperm (no re-seed); re-derive _dyn_mask.

        Semi-permanent cells (seeded or promoted) keep their current belief +
        membership; only the dynamic/free tier is wiped to _logodds_min.
        _demote_dwell is intentionally NOT reset (update_tiers decays it).
        """
        self._logodds[~self._semiperm] = self._logodds_min
        self._promote_dwell[~self._semiperm] = 0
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
