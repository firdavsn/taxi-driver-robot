"""
planner.py

Lazy-PRM path planner. Pure lib; ROS node feeds World + PlannerConfig.
Bot = circle; world inflates by clearance radius. Pluggable Sampler.
"""
from __future__ import annotations

import random
from dataclasses import replace
from heapq import heappush, heappop
from math import pi, hypot, inf, ceil, exp, atan2
from typing import Any, Protocol

import numpy as np
from scipy.spatial import KDTree

from project.config import PlannerConfig  # re-export; defined in config.py
from project.lowlevel.corridor_geom import hourglass_halfwidth
from project.lowlevel.world import medial_axis


# ---- World protocol ------------------------------------------------------

class World(Protocol):
    """Duck-typed obstacle world. See world.OccupancyGridWorld."""
    def is_free(self, x: float, y: float) -> bool: ...
    def bounds(self) -> tuple[float, float, float, float]: ...
    # Optional fast-paths: is_free_batch, dist_at_batch, version(). Medial
    # axis sampler needs grid attrs (.dist, .res, .ox, .oy, .clearance_m).


# ---- Geometric pose ------------------------------------------------------

def wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2 * pi * round(a / (2 * pi))


class Node:
    """Geometric pose (x, y, theta). No search state."""
    __slots__ = ("x", "y", "theta")

    def __init__(self, x: float, y: float, theta: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = wrap(float(theta))

    def distance(self, other: "Node") -> float:
        """Euclidean (x, y) distance [m]."""
        return hypot(self.x - other.x, self.y - other.y)

    def __repr__(self) -> str:
        return f"<N x={self.x:.2f} y={self.y:.2f} th={self.theta:+.2f}>"


# ---- Sampler abstraction -------------------------------------------------

def _sqd(pts: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Squared Euclidean dist from each row of pts (M,2) to point p (2,)."""
    dx = pts[:, 0] - p[0]
    dy = pts[:, 1] - p[1]
    return dx * dx + dy * dy


def _farthest_point_sample(pts: np.ndarray, n: int,
                           rng: np.random.Generator,
                           seed_pts: np.ndarray | None = None) -> np.ndarray:
    """Greedy max-min ('farthest-point') sampling -> indices into pts.

    Each pick is the candidate maximizing min distance to all already-chosen
    (and to seed_pts), giving blue-noise spacing.

    Args:
        pts      -- (M,2) candidate coords.
        n        -- target count (clamped to M).
        rng      -- picks the first point when seed_pts is None/empty.
        seed_pts -- (S,2) pre-chosen coords to disperse against, or None.
    Returns: (k,) int indices into pts, k = min(max(n,0), M).
    """
    M = len(pts)
    k = min(max(int(n), 0), M)
    if k == 0:
        return np.empty(0, dtype=np.intp)
    if seed_pts is not None and len(seed_pts):
        d2 = np.full(M, np.inf)
        for s in seed_pts:
            d2 = np.minimum(d2, _sqd(pts, s))
        first = int(np.argmax(d2))
    else:
        first = int(rng.integers(M))
        d2 = _sqd(pts, pts[first])
    chosen = np.empty(k, dtype=np.intp)
    chosen[0] = first
    d2[first] = -1.0
    for i in range(1, k):
        nxt = int(np.argmax(d2))
        chosen[i] = nxt
        d2 = np.minimum(d2, _sqd(pts, pts[nxt]))
        d2[nxt] = -1.0
    return chosen


class Sampler(Protocol):
    """Free-space sample source for PRM topology build."""
    def sample_n(self, n: int) -> list[Node]: ...


class UniformSampler:
    """Uniform rejection sampling over world bounds."""

    def __init__(self, world: World, rng: random.Random,
                 max_tries_per_sample: int = 50) -> None:
        self.world = world
        self.rng = rng
        self.max_tries = int(max_tries_per_sample)

    def sample_n(self, n: int) -> list[Node]:
        xmin, xmax, ymin, ymax = self.world.bounds()
        is_free = self.world.is_free
        rng = self.rng
        out: list[Node] = []
        for _ in range(n):
            for _ in range(self.max_tries):
                x = rng.uniform(xmin, xmax)
                y = rng.uniform(ymin, ymax)
                if is_free(x, y):
                    out.append(Node(x, y, rng.uniform(-pi, pi)))
                    break
        return out


class MedialAxisSampler:
    """MAPRM backbone: farthest-point sampling on the medial axis + room fill."""
    # Needs grid world w/ .res, .ox, .oy, .clearance_m and .free_mask (or .dist).

    _AXIS_POOL_CAP = 8000           # subsample huge pools to bound O(N*pool)
    _FREE_POOL_CAP = 12000

    def __init__(self, world: Any, rng: np.random.Generator,
                 noise_m: float = 0.10, offaxis_frac: float = 0.15) -> None:
        self.world = world
        self.rng = rng
        self.noise_m = float(noise_m)
        self.offaxis_frac = float(offaxis_frac)
        self._res = float(world.res)
        self._ox = float(world.ox)
        self._oy = float(world.oy)
        free = getattr(world, 'free_mask', None)
        if free is None:                        # duck-typed worlds w/o free_mask
            free = world.dist >= world.clearance_m
        self._axis_pts = self._cell_centers(medial_axis(free), self._AXIS_POOL_CAP)
        self._free_pts = self._cell_centers(free, self._FREE_POOL_CAP)

    def _cell_centers(self, mask: np.ndarray, cap: int) -> np.ndarray:
        """(K,2) world-coord centers of True cells, random-subsampled to cap."""
        vs, us = np.where(mask)
        if vs.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if vs.size > cap:
            sel = self.rng.choice(vs.size, size=cap, replace=False)
            vs, us = vs[sel], us[sel]
        xs = (us + 0.5) * self._res + self._ox
        ys = (vs + 0.5) * self._res + self._oy
        return np.column_stack((xs, ys))

    def sample_n(self, n: int) -> list[Node]:
        if n <= 0:
            return []
        n_fill = int(round(self.offaxis_frac * n))
        n_axis = n - n_fill
        if len(self._axis_pts) == 0:            # degenerate map -> all to free FPS
            n_axis, n_fill = 0, n
        axis_sel = self._axis_pts[_farthest_point_sample(self._axis_pts, n_axis, self.rng)]
        seed = axis_sel if len(axis_sel) else None
        fill_sel = self._free_pts[_farthest_point_sample(
            self._free_pts, n_fill, self.rng, seed_pts=seed)]
        if not (len(axis_sel) or len(fill_sel)):
            return []
        return self._finalize(np.vstack((axis_sel, fill_sel)))

    def _finalize(self, pts: np.ndarray) -> list[Node]:
        """Add jitter (revert per-point if it leaves free) + random theta."""
        m = len(pts)
        rng = self.rng
        jx = pts[:, 0] + rng.normal(scale=self.noise_m, size=m)
        jy = pts[:, 1] + rng.normal(scale=self.noise_m, size=m)
        is_free_batch = getattr(self.world, 'is_free_batch', None)
        if is_free_batch is not None:
            ok = is_free_batch(jx, jy)
        else:
            ok = np.fromiter((self.world.is_free(float(x), float(y))
                              for x, y in zip(jx, jy)), dtype=bool, count=m)
        xs = np.where(ok, jx, pts[:, 0])        # base cell centers are free by construction
        ys = np.where(ok, jy, pts[:, 1])
        thetas = rng.uniform(-pi, pi, size=m)
        return [Node(float(xs[i]), float(ys[i]), float(thetas[i])) for i in range(m)]


def _make_sampler(cfg: PlannerConfig, world: World,
                  py_rng: random.Random, np_rng: np.random.Generator
                  ) -> Sampler:
    """Build sampler from cfg.sampler_kind."""
    kind = cfg.sampler_kind
    if kind == 'uniform':
        return UniformSampler(world, py_rng)
    if kind == 'medial_axis':
        return MedialAxisSampler(world, np_rng,
                                 noise_m=cfg.sampler_noise_m,
                                 offaxis_frac=cfg.sampler_offaxis_frac)
    raise ValueError(f"unknown sampler_kind {kind!r}; "
                     f"pick from ('uniform', 'medial_axis', 'hybrid')")


# ---- Planner -------------------------------------------------------------

class Planner:
    """Lazy-PRM path planner."""
    ALGORITHMS = ("prm",)

    def __init__(self, world: World, logger: object,
                 cfg: PlannerConfig | None = None,
                 sampler: Sampler | None = None) -> None:
        """Logger duck-typed; pass `sampler` to override cfg.sampler_kind."""
        self.world = world
        self.logger = logger
        self.cfg = cfg or PlannerConfig()
        self._py_rng = random.Random(self.cfg.seed)
        self._np_rng = np.random.default_rng(self.cfg.seed)
        # Cache hot-path callables; skip self.world.* hops on every call.
        self._is_free_xy = world.is_free
        self._is_free_batch_fn = getattr(world, "is_free_batch", None)
        self._dist_batch_fn = getattr(world, "dist_at_batch", None)
        if sampler is not None:
            self.sampler = self.extend_sampler = sampler
        elif self.cfg.sampler_kind == 'hybrid':
            self.sampler        = _make_sampler(replace(self.cfg, sampler_kind='medial_axis'),
                                                 world, self._py_rng, self._np_rng)   # cache build
            self.extend_sampler = _make_sampler(replace(self.cfg, sampler_kind='uniform'),
                                                 world, self._py_rng, self._np_rng)   # online extend
        else:
            self.sampler = self.extend_sampler = _make_sampler(
                self.cfg, world, self._py_rng, self._np_rng)

        # Lazy PRM: topology cached per-world; edge validity lazy + sticky.
        self._prm_world: World | None = None
        self._prm_world_version: int = 0
        self._prm_nodes: list[Node] | None = None
        self._prm_kdtree: KDTree | None = None
        self._prm_adj: list[list[tuple[int, float]]] | None = None
        # _edge_factor          = free; val=cost factor (>=1.0)
        # _edge_blocked_static  = pure-static blocked; never cleared
        # _edge_blocked_dyn     = runtime/dyn blocked; flipped by dyn diffs
        # absent from all three = unchecked. keys = (i, j) w/ i<j.
        self._edge_factor: dict[tuple[int, int], float] = {}
        self._edge_blocked_static: set[tuple[int, int]] = set()
        self._edge_blocked_dyn:    set[tuple[int, int]] = set()
        # Footprint: built on load_prm_cache; drives _apply_dyn_diff.
        self._footprint: "EdgeFootprintIndex | None" = None
        self._edge_ids: dict[tuple[int, int], int] = {}
        self._id_to_edge: list[tuple[int, int]] = []
        self._next_edge_id: int = 0
        self._last_dyn_snapshot: np.ndarray | None = None
        # Bumps on structural graph change; gates viz republish (id() goes stale
        # once rebuilds stop -- extend/insert mutate _prm_nodes in place).
        self._graph_epoch: int = 0

    @property
    def _edge_blocked(self) -> set[tuple[int, int]]:
        """Union view: static | dyn."""
        return self._edge_blocked_static | self._edge_blocked_dyn

    def _alloc_edge_id(self, key: tuple[int, int]) -> int:
        """Stable int id for (i,j); idempotent."""
        eid = self._edge_ids.get(key)
        if eid is not None:
            return eid
        eid = self._next_edge_id
        self._next_edge_id += 1
        self._edge_ids[key] = eid
        self._id_to_edge.append(key)
        return eid

    # ---- Mutators --------------------------------------------------------

    def set_seed(self, seed: int | None) -> None:
        """Update cfg.seed; takes effect on next plan() re-seed. None = entropy."""
        self.cfg.seed = int(seed) if seed is not None else None

    def invalidate_prm(self) -> None:
        """Force PRM topology rebuild on next plan()."""
        # _prm_ensure_cached rebuilds iff _prm_world is not self.world.
        self._prm_world = None

    def graph_epoch(self) -> int:
        """Structural-change counter (gates viz republish)."""
        return self._graph_epoch

    def _bump_graph_epoch(self) -> None:
        self._graph_epoch += 1

    # ---- Public dispatch -------------------------------------------------

    def plan(self, start: Node, goal: Node, algorithm: str = "prm"
             ) -> list[Node] | None:
        """Plan start -> goal; waypt list or None. Illegal start may prepend escape waypt."""
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}; "
                             f"pick from {self.ALGORITHMS}")

        resolved = self._resolve_start(start)
        if resolved is None:
            return None
        start, true_start = resolved

        if not self._is_free(goal):
            self.logger.warn(
                f"Goal ({goal.x:.2f}, {goal.y:.2f}) OCCUPIED; abort")
            return None

        if self._check_segment(start, goal)[0]:
            self.logger.debug("Start + goal directly connect; straight path")
            path: list[Node] | None = [start, goal]
        else:
            self.logger.debug(
                f"Start & Goal do not connect; planning 'prm' "
                f"({start.x:.2f},{start.y:.2f},{start.theta:+.2f}) "
                f"-> ({goal.x:.2f},{goal.y:.2f},{goal.theta:+.2f})"
            )
            # Re-seed per call so seed=K gives deterministic plans.
            self._py_rng = random.Random(self.cfg.seed)
            self._np_rng = np.random.default_rng(self.cfg.seed)
            path = self.plan_prm(start, goal)
        # Resample uniformly so downstream sees consistent waypt spacing.
        if path and self.cfg.postprocess:
            path = self._shortcut(path)
        if path and self.cfg.resample_spacing_m > 0.0:
            path = self._resample_uniform(path, self.cfg.resample_spacing_m)
        if path and true_start is not None:
            path = [true_start, *path]
        return path

    def _resolve_start(self, start: Node
                       ) -> tuple[Node, Node | None] | None:
        """(eff_start, true_start_or_None) or None to abort.

        escape_when_stuck -> insert escape waypt (true_start kept).
        else legacy snap  -> replace start w/ nearest free cell.
        """
        if self._is_free(start):
            return start, None

        cfg = self.cfg
        if cfg.escape_when_stuck:
            min_dist = cfg.escape_safety_dist_m
            radius = max(2.0 * cfg.clearance_m, min_dist + cfg.clearance_m)
            safe_fn = getattr(self.world, 'nearest_safe', None)
            escape = (safe_fn(start.x, start.y, min_dist, radius)
                      if safe_fn is not None else None)
            if escape is None:
                self.logger.warn(
                    f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED + "
                    f"no cell w/ EDT>={min_dist:.2f}m within {radius:.2f}m; "
                    f"abort")
                return None
            ex, ey = escape
            self.logger.warn(
                f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED -> "
                f"inserting escape waypoint at ({ex:.2f}, {ey:.2f}), "
                f"EDT>={min_dist:.2f}m")
            return Node(ex, ey, atan2(ey - start.y, ex - start.x)), start

        snap_fn = getattr(self.world, 'nearest_free', None)
        snap = (snap_fn(start.x, start.y, 2.0 * cfg.clearance_m)
                if snap_fn is not None else None)
        if snap is None:
            self.logger.warn(
                f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED + "
                f"no free cell w/in {2.0 * cfg.clearance_m:.2f}m; abort")
            return None
        sx, sy = snap
        self.logger.warn(
            f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED -> "
            f"snapped to ({sx:.2f}, {sy:.2f})")
        return Node(sx, sy, start.theta), None

    # ---- Local planner ---------------------------------------------------

    def _is_free(self, n: Node) -> bool:
        return self._is_free_xy(n.x, n.y)

    def _check_segment(self, a: Node, b: Node) -> tuple[bool, float]:
        """Walk a->b at cfg.connect_step substeps -> (free, min EDT [m])."""
        d = a.distance(b)
        n_steps = max(2, int(ceil(d / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        xs = a.x + (b.x - a.x) * ts
        ys = a.y + (b.y - a.y) * ts
        if self._is_free_batch_fn is not None:
            free = bool(self._is_free_batch_fn(xs, ys).all())
        else:
            free = all(self._is_free_xy(float(x), float(y))
                       for x, y in zip(xs, ys))
        if not free or self._dist_batch_fn is None:
            return free, inf
        theta = atan2(b.y - a.y, b.x - a.x)
        if not self._check_corridor_at_node(b, theta):
            return False, inf
        return free, float(self._dist_batch_fn(xs, ys).min())
    
    def _check_corridor_at_node(self, node: Node, theta: float) -> bool:
        """True iff arrival corridor at node (facing theta) is obstacle-free."""
        cfg = self.cfg
        if not cfg.check_arrival_corridor:
            return True
        hw = cfg.corridor_halfwidth_m
        sd = cfg.corridor_stop_dist_m
        hourglass = cfg.corridor_shape == 'hourglass'
        hw_grid = cfg.corridor_outer_halfwidth_m if hourglass else hw
        if hw_grid <= 0.0 or sd <= 0.0:
            return True
        n_fwd = max(2, int(ceil(sd / cfg.connect_step)))
        n_lat = max(2, int(ceil(2.0 * hw_grid / cfg.connect_step)))
        xs_r = np.linspace(0.0, sd, n_fwd)
        ys_r = np.linspace(-hw_grid, hw_grid, n_lat)
        xg, yg = np.meshgrid(xs_r, ys_r)
        xg = xg.ravel()
        yg = yg.ravel()
        if cfg.corridor_shape == 'ellipse':
            inside = (xg / sd) ** 2 + (yg / hw) ** 2 < 1.0
            xg = xg[inside]
            yg = yg[inside]
        elif hourglass:
            # fwd-only arrival corridor: just the forward trapezoid.
            hw_local = hourglass_halfwidth(
                xg, cfg.corridor_waist_halfwidth_m,
                cfg.corridor_outer_halfwidth_m, sd)
            inside = np.abs(yg) < hw_local
            xg = xg[inside]
            yg = yg[inside]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        xs_w = node.x + cos_t * xg - sin_t * yg
        ys_w = node.y + sin_t * xg + cos_t * yg
        if self._is_free_batch_fn is not None:
            return bool(self._is_free_batch_fn(xs_w, ys_w).all())
        return all(self._is_free_xy(float(x), float(y))
                   for x, y in zip(xs_w, ys_w))

    def _cost_factor(self, dist_min: float) -> float:
        """Edge-cost mult: 1 + alpha*exp(-(dist_min - clearance)/scale). >=1 keeps heuristic admissible."""
        cfg = self.cfg
        if cfg.clearance_bias_alpha <= 0.0:
            return 1.0
        margin = max(0.0, dist_min - cfg.clearance_m)
        return 1.0 + cfg.clearance_bias_alpha * exp(
            -margin / cfg.clearance_bias_scale)

    def _shortcut(self, path: list[Node]) -> list[Node]:
        """Greedy: keep first; jump to farthest connectable waypt.

        Two-pass: prefer shortcuts w/ min EDT >= clearance + margin (preserves
        A*'s clearance bias); fall back to free-only if strict pass fails.
        """
        if len(path) <= 2:
            return path
        cfg = self.cfg
        min_dist = cfg.clearance_m + cfg.shortcut_margin_m
        out: list[Node] = [path[0]]
        i, n = 0, len(path)
        while i < n - 1:
            # Strict: free AND min EDT >= clearance + margin.
            j = n - 1
            while j > i:
                free, dist_min = self._check_segment(path[i], path[j])
                if free and dist_min >= min_dist:
                    break
                j -= 1
            if j == i:
                # Relaxed: free-only. Tight passages may force this.
                j = n - 1
                while j > i and not self._check_segment(path[i], path[j])[0]:
                    j -= 1
                if j == i:
                    self.logger.warn(
                        f"Shortcut: no collision-free edge from waypt {i}; "
                        f"input violates connectivity invariant -- "
                        f"returning original path")
                    return list(path)
            out.append(path[j])
            i = j
        return out

    def _resample_uniform(self, path: list[Node],
                          spacing_m: float) -> list[Node]:
        """Arc-length resample at ~spacing_m. Theta=0; planner_node fixes post-pub."""
        if len(path) < 2 or spacing_m <= 0.0:
            return path
        xs = np.fromiter((p.x for p in path), dtype=np.float64, count=len(path))
        ys = np.fromiter((p.y for p in path), dtype=np.float64, count=len(path))
        seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        total = float(cum[-1])
        if total < spacing_m:
            return path
        n = max(2, int(round(total / spacing_m)) + 1)
        s_new = np.linspace(0.0, total, n)
        x_new = np.interp(s_new, cum, xs)
        y_new = np.interp(s_new, cum, ys)
        return [Node(float(x), float(y), 0.0) for x, y in zip(x_new, y_new)]

    # ---- PRM topology ----------------------------------------------------

    def _sample_alley_nodes(self, n: int) -> list[Node]:
        """Sample up to n nodes in alley-dense regions (disc-conv of static occ)."""
        from scipy.ndimage import convolve as _ndi_convolve
        cfg = self.cfg
        world = self.world
        if not (hasattr(world, 'free_mask') and hasattr(world, 'res')):
            return []
        res = float(world.res)
        r_cells = max(1, int(round(cfg.alley_density_radius_m / res)))
        ky, kx = np.ogrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
        kernel = (kx ** 2 + ky ** 2 <= r_cells ** 2).astype(np.float32)
        kernel /= kernel.sum()      # response = fraction of cells occupied

        # Static occ only -- dyn would make roadmap topology non-deterministic.
        static_occ = getattr(world, '_static_occ', None)
        if static_occ is None:
            static_occ = ~world.free_mask
        occ_f = static_occ.astype(np.float32)

        # cval=1: OOB cells = occupied -> avoid spurious low-density boundary ring.
        density = _ndi_convolve(occ_f, kernel, mode='constant', cval=1.0)

        alley_mask = (density >= cfg.alley_density_thresh) & world.free_mask
        flat_idx = np.where(alley_mask.ravel())[0]
        if flat_idx.size == 0:
            return []

        H, W = world.free_mask.shape
        ox = float(world.ox)
        oy = float(world.oy)
        rng = self._np_rng
        # 10x oversample to absorb jitter-rejected.
        budget = min(max(n * 10, n + 1), flat_idx.size * 10)
        chosen = rng.choice(flat_idx, size=budget, replace=True)
        vs = (chosen // W).astype(np.float64)
        us = (chosen %  W).astype(np.float64)
        xs = (us + 0.5) * res + ox + rng.normal(
            scale=cfg.alley_jitter_m, size=budget)
        ys = (vs + 0.5) * res + oy + rng.normal(
            scale=cfg.alley_jitter_m, size=budget)

        is_free_batch = getattr(world, 'is_free_batch', None)
        if is_free_batch is not None:
            free_arr = is_free_batch(xs, ys)
        else:
            free_arr = np.fromiter(
                (world.is_free(float(x), float(y)) for x, y in zip(xs, ys)),
                dtype=bool, count=budget)

        keep = np.where(free_arr)[0][:n]
        thetas = rng.uniform(-pi, pi, size=keep.size)
        return [Node(float(xs[i]), float(ys[i]), float(thetas[k]))
                for k, i in enumerate(keep)]

    def plan_prm(self, start: Node, goal: Node) -> list[Node] | None:
        """Lazy PRM. Topology cached per world; edge validity sticky-by-version."""
        if not self._is_free(start) or not self._is_free(goal):
            return None
        self._prm_ensure_cached()
        return self._prm_query(start, goal)

    def ensure_prm_cached(self) -> None:
        """Public wrapper: lets the node's commit timer avoid a private method."""
        self._prm_ensure_cached()

    def _prm_ensure_cached(self) -> None:
        """Build topology if absent; surgical-diff or wipe on world bump.

        Static-blocked entries always survive.
        """
        v_now = _world_version(self.world)
        if self._prm_world is not self.world:
            self._prm_build()
            self._prm_world_version = v_now
            return
        if v_now == self._prm_world_version:
            return
        self._prm_world_version = v_now
        if (self.cfg.use_surgical_dyn_diff
                and self._footprint is not None
                and self._prm_nodes is not None):
            self._apply_dyn_diff()
        else:
            # Legacy lazy mode (no footprint): wipe + lazy revalidate.
            self._edge_factor.clear()
            self._edge_blocked_dyn.clear()
            self._bump_graph_epoch()

    def _apply_dyn_diff(self) -> None:
        """Recheck edges w/ footprint on flipped dyn|robot cells; symmetric, so
        a clear reconnects. Past dyn_diff_fallback_frac: eager full revalidate.
        """
        cur = self._effective_dyn_mask()
        if cur is None:
            return                              # world stub w/o dyn layer
        prev = self._last_dyn_snapshot
        if prev is None or prev.shape != cur.shape:
            self._last_dyn_snapshot = cur.copy()
            return
        changed = cur ^ prev
        n_changed = int(changed.sum())
        if n_changed == 0:
            return
        total = changed.size
        if n_changed > self.cfg.dyn_diff_fallback_frac * total:
            self.logger.debug(
                f"_apply_dyn_diff: catastrophic ({n_changed}/{total} cells); "
                f"eager full re-validation")
            self._revalidate_dyn_all()
            self._last_dyn_snapshot = cur.copy()
            self._bump_graph_epoch()
            return
        changed_vu = np.argwhere(changed)
        affected = self._footprint.edges_touching(changed_vu)
        if not affected:
            self._last_dyn_snapshot = cur.copy()
            return
        nodes = self._prm_nodes
        n_flip_blocked = 0
        n_flip_free    = 0
        n_factor_only  = 0
        for eid in affected:
            if eid >= len(self._id_to_edge):
                self.logger.warn(
                    f"_apply_dyn_diff: stale footprint edge id {eid} "
                    f"(known={len(self._id_to_edge)}); rebuilding footprint")
                self._edge_ids.clear()
                self._id_to_edge.clear()
                self._next_edge_id = 0
                self._revalidate_dyn_all()
                self._build_edge_footprint()
                self._bump_graph_epoch()
                return
            i, j = self._id_to_edge[eid]
            key = (i, j) if i < j else (j, i)
            if key in self._edge_blocked_static:
                continue
            free, d_min = self._check_segment(nodes[i], nodes[j])
            was_free = key in self._edge_factor
            self._edge_factor.pop(key, None)
            self._edge_blocked_dyn.discard(key)
            if free:
                self._edge_factor[key] = self._cost_factor(d_min)
                if not was_free:
                    n_flip_free += 1
                else:
                    n_factor_only += 1
            else:
                self._edge_blocked_dyn.add(key)
                if was_free:
                    n_flip_blocked += 1
        if n_flip_blocked or n_flip_free:
            self._bump_graph_epoch()
        self.logger.debug(
            f"_apply_dyn_diff: {n_changed} cells changed -> "
            f"{len(affected)} edges checked: "
            f"+{n_flip_blocked} newly-blocked, "
            f"+{n_flip_free} newly-free, "
            f"{n_factor_only} factor-only refresh")
        self._last_dyn_snapshot = cur.copy()

    def _effective_dyn_mask(self) -> np.ndarray | None:
        """Combined dyn|robot mask (None if stub world lacks both)."""
        dyn = getattr(self.world, '_dyn_mask', None)
        rob = getattr(self.world, '_robot_mask', None)
        if dyn is None and rob is None:
            return None
        if dyn is None:
            return rob.copy()
        if rob is None:
            return dyn.copy()
        return dyn | rob

    def _build_edge_footprint(self) -> None:
        """Footprint over all edges + seed dyn snapshot; enables _apply_dyn_diff."""
        from project.lowlevel.edge_footprint import EdgeFootprintIndex
        nodes = self._prm_nodes
        if nodes is None:
            return
        all_edges = list(dict.fromkeys(
            list(self._edge_factor)
            + list(self._edge_blocked_static)
            + list(self._edge_blocked_dyn)))
        all_eids = [self._alloc_edge_id(k) for k in all_edges]
        w = self.world
        coords_xy = (np.asarray([(n.x, n.y) for n in nodes], dtype=np.float32)
                     if nodes else np.zeros((0, 2), dtype=np.float32))
        self._footprint = EdgeFootprintIndex.build(
            coords_xy, all_edges, all_eids,
            H=getattr(w, 'H', 0), W=getattr(w, 'W', 0),
            res=getattr(w, 'res', self.cfg.connect_step),
            ox=getattr(w, 'ox', 0.0), oy=getattr(w, 'oy', 0.0),
            connect_step=self.cfg.connect_step,
            clearance_m=self.cfg.clearance_m)
        self._last_dyn_snapshot = self._effective_dyn_mask()
        self._prm_world = self.world
        self._prm_world_version = _world_version(self.world)

    def _revalidate_dyn_all(self) -> None:
        """Re-check every non-static edge (free->factor, blocked->dyn).

        Non-destructive fallback: full _edge_factor rebuild, not a lazy wipe.
        """
        nodes = self._prm_nodes
        if nodes is None or self._prm_adj is None:
            return
        pairs: set[tuple[int, int]] = set()
        for i, nbrs in enumerate(self._prm_adj):
            for j, _w in nbrs:
                key = (i, j) if i < j else (j, i)
                if key not in self._edge_blocked_static:
                    pairs.add(key)
        self._edge_factor.clear()
        self._edge_blocked_dyn.clear()
        for (i, j) in pairs:
            free, d_min = self._check_segment(nodes[i], nodes[j])
            if free:
                self._edge_factor[(i, j)] = self._cost_factor(d_min)
            else:
                self._edge_blocked_dyn.add((i, j))

    def _prm_build(self) -> None:
        """Sample free nodes; KDTree K-NN -> adjacency (no validity check)."""
        cfg = self.cfg
        nodes = self.sampler.sample_n(cfg.prm_n_samples)
        if cfg.alley_dense_sampling and cfg.alley_extra_samples > 0:
            extra = self._sample_alley_nodes(cfg.alley_extra_samples)
            if extra:
                self.logger.info(
                    f"Alley-dense sampling: +{len(extra)} nodes "
                    f"(thresh={cfg.alley_density_thresh:.2f}, "
                    f"r={cfg.alley_density_radius_m:.2f}m)")
                nodes = nodes + extra
        n_count = len(nodes)
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n_count)]
        adj_set: list[set[int]] = [set() for _ in range(n_count)]

        if n_count > 0:
            coords = np.asarray([(n.x, n.y) for n in nodes],
                                dtype=np.float32)
            kdtree = KDTree(coords)
            k = min(cfg.prm_k_neighbors + 1, n_count)
            _, idxs = kdtree.query(coords, k=k)
            for i, nbrs in enumerate(idxs):
                for j in nbrs[1:]:
                    j = int(j)
                    if j == i or j in adj_set[i]:
                        continue
                    d = nodes[i].distance(nodes[j])
                    adj[i].append((j, d)); adj_set[i].add(j)
                    adj[j].append((i, d)); adj_set[j].add(i)
        else:
            kdtree = None

        self._prm_nodes = nodes
        self._prm_kdtree = kdtree
        self._prm_adj = adj
        self._edge_factor.clear()
        self._edge_blocked_static.clear()
        self._edge_blocked_dyn.clear()
        self._edge_ids.clear()
        self._id_to_edge.clear()
        self._next_edge_id = 0
        self._footprint = None
        self._last_dyn_snapshot = None
        self._prm_world = self.world
        self._bump_graph_epoch()

    def build_prm_topology(self) -> None:
        """Public alias for _prm_build (sampling + KNN; no edge validity)."""
        self._prm_build()

    def validate_all_edges(self
                           ) -> tuple[int, int, np.ndarray, np.ndarray,
                                      np.ndarray]:
        """Eager-validate every (i<j) in _prm_adj.

        Returns: n_free, n_blocked, edges_ij [E_free,2], edge_min_edt
        [E_free], blocked_ij [E_blocked,2].
        """
        if self._prm_adj is None or self._prm_nodes is None:
            raise RuntimeError(
                "validate_all_edges: call build_prm_topology() first")
        pairs: set[tuple[int, int]] = set()
        for i, nbrs in enumerate(self._prm_adj):
            for j, _w in nbrs:
                pairs.add((i, j) if i < j else (j, i))
        free_ij: list[tuple[int, int]] = []
        free_edt: list[float] = []
        blocked_ij: list[tuple[int, int]] = []
        nodes = self._prm_nodes
        total = len(pairs)
        if total == 0:
            return (0, 0,
                    np.zeros((0, 2), dtype=np.int32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0, 2), dtype=np.int32))
        # Sorted -> determinism (same seed yields identical cache bytes).
        step = max(1, total // 10)
        # Pure-static world (build script has no dyn) -> blocked = static.
        for n_done, (i, j) in enumerate(sorted(pairs)):
            free, d_min = self._check_segment(nodes[i], nodes[j])
            if free:
                self._edge_factor[(i, j)] = self._cost_factor(d_min)
                free_ij.append((i, j))
                free_edt.append(float(d_min))
            else:
                self._edge_blocked_static.add((i, j))
                blocked_ij.append((i, j))
            if (n_done + 1) % step == 0:
                self.logger.info(
                    f"validate_all_edges: {n_done + 1}/{total} "
                    f"({100.0 * (n_done + 1) / total:.0f}%)")
        return (
            len(free_ij), len(blocked_ij),
            (np.asarray(free_ij, dtype=np.int32) if free_ij
             else np.zeros((0, 2), dtype=np.int32)),
            np.asarray(free_edt, dtype=np.float32),
            (np.asarray(blocked_ij, dtype=np.int32) if blocked_ij
             else np.zeros((0, 2), dtype=np.int32)),
        )

    def load_prm_cache(self, path: str, map_yaml: str) -> None:
        """Pre-populate PRM from .npz; raises PRMCacheMismatchError on drift.

        Call before first plan(). map_yaml re-hashed vs cache map_sha256.
        Cost factor recomputed from current bias knobs (cache stores min-EDT).
        """
        from project.lowlevel import prm_cache as _pc
        blob = _pc.load(path, expected_cfg=self.cfg, map_yaml=map_yaml)
        n = int(blob.xs.size)
        nodes = [Node(float(blob.xs[i]), float(blob.ys[i]),
                      float(blob.thetas[i])) for i in range(n)]
        kdtree = (KDTree(np.column_stack(
            [blob.xs, blob.ys]).astype(np.float32))
                  if n > 0 else None)
        # Adj = KNN union (free + blocked); blocked entries needed so
        # _prm_edge_free short-circuits via _edge_blocked.
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        def _add(i: int, j: int) -> None:
            d = nodes[i].distance(nodes[j])
            adj[i].append((j, d))
            adj[j].append((i, d))
        for i, j in blob.edges_ij.tolist():
            _add(int(i), int(j))
        for i, j in blob.knn_blocked_ij.tolist():
            _add(int(i), int(j))
        self._edge_factor.clear()
        self._edge_blocked_static.clear()
        self._edge_blocked_dyn.clear()
        self._edge_ids.clear()
        self._id_to_edge.clear()
        self._next_edge_id = 0
        # Hydrate factor + assign edge IDs (free first, then static-blocked).
        for (i, j), d_min in zip(blob.edges_ij.tolist(),
                                 blob.edge_min_edt.tolist()):
            key = (int(i), int(j))
            self._edge_factor[key] = self._cost_factor(float(d_min))
            self._alloc_edge_id(key)
        for i, j in blob.knn_blocked_ij.tolist():
            key = (int(i), int(j))
            self._edge_blocked_static.add(key)
            self._alloc_edge_id(key)
        self._prm_nodes = nodes
        self._prm_kdtree = kdtree
        self._prm_adj = adj
        self._build_edge_footprint()    # footprint + dyn snapshot; sets _prm_world
        self._bump_graph_epoch()
        fp = self._footprint.stats()
        self.logger.info(
            f"PRM cache loaded: {n} samples, "
            f"{len(self._edge_factor)} free edges, "
            f"{len(self._edge_blocked_static)} static-blocked edges; "
            f"footprint: {int(fp['cells'])} cells / "
            f"{fp['avg_cells_per_edge']:.1f} cells/edge from {path!r}")

    def extend_prm(self, n_extra: int) -> int:
        """Append samples; KNN-connect + validate new edges; returns n_free.

        In-memory only; bootstraps via build_prm_topology if PRM empty.
        """
        if n_extra <= 0:
            return 0
        if self._prm_nodes is not None and len(self._prm_nodes) >= self.cfg.prm_max_nodes:
            self.logger.info(
                f"extend_prm: skipped — node cap reached ({len(self._prm_nodes)}/{self.cfg.prm_max_nodes})")
            return 0
        if self._prm_nodes is None:
            self.build_prm_topology()
        new_nodes = self.extend_sampler.sample_n(int(n_extra))
        if not new_nodes:
            return 0
        n_old = len(self._prm_nodes)
        self._prm_nodes.extend(new_nodes)
        n_total = len(self._prm_nodes)
        coords = np.asarray([(p.x, p.y) for p in self._prm_nodes],
                            dtype=np.float32)
        self._prm_kdtree = KDTree(coords)
        self._prm_adj.extend([] for _ in range(len(new_nodes)))
        k = min(self.cfg.prm_k_neighbors + 1, n_total)
        _, idxs = self._prm_kdtree.query(coords[n_old:], k=k)
        idxs = np.atleast_2d(idxs)
        n_free_added = 0
        for local, nbrs in enumerate(idxs):
            i = n_old + local
            for j in nbrs:
                j = int(j)
                if j == i:
                    continue
                key = (i, j) if i < j else (j, i)
                if (key in self._edge_factor
                        or key in self._edge_blocked_static
                        or key in self._edge_blocked_dyn):
                    continue
                a = self._prm_nodes[i]
                b = self._prm_nodes[j]
                d = a.distance(b)
                self._prm_adj[i].append((j, d))
                self._prm_adj[j].append((i, d))
                free, d_min = self._check_segment(a, b)
                if free:
                    self._edge_factor[key] = self._cost_factor(d_min)
                    n_free_added += 1
                else:
                    # Conservative: dyn-bucket (might actually be static).
                    self._edge_blocked_dyn.add(key)
                # No footprint = no cache loaded; legacy wipe handles invalidation.
                if self._footprint is not None:
                    eid = self._alloc_edge_id(key)
                    self._footprint.add_edge(eid, a.x, a.y, b.x, b.y)
        self._bump_graph_epoch()
        self.logger.debug(
            f"extend_prm: +{len(new_nodes)} samples "
            f"(N={n_total}), +{n_free_added} free edges")
        return n_free_added

    def insert_node(self, x: float, y: float) -> bool:
        """Insert a specific (x, y) into the PRM; KNN-connect + validate edges.

        Returns True if inserted, False if the point is occupied or the PRM
        hasn't been built yet. Bootstraps PRM topology if it is None.
        """
        if self._prm_nodes is None:
            self.build_prm_topology()
        if not self.world.is_free(x, y):
            return False
        new_node = Node(x, y, 0.0)
        n_old = len(self._prm_nodes)
        self._prm_nodes.append(new_node)
        n_total = len(self._prm_nodes)
        coords = np.asarray([(p.x, p.y) for p in self._prm_nodes],
                            dtype=np.float32)
        self._prm_kdtree = KDTree(coords)
        self._prm_adj.append([])
        k = min(self.cfg.prm_k_neighbors + 1, n_total)
        _, nbrs = self._prm_kdtree.query(coords[n_old:n_old + 1], k=k)
        nbrs = np.atleast_1d(nbrs[0])
        for j in nbrs:
            j = int(j)
            if j == n_old:
                continue
            key = (n_old, j) if n_old < j else (j, n_old)
            if (key in self._edge_factor
                    or key in self._edge_blocked_static
                    or key in self._edge_blocked_dyn):
                continue
            b = self._prm_nodes[j]
            d = new_node.distance(b)
            self._prm_adj[n_old].append((j, d))
            self._prm_adj[j].append((n_old, d))
            free, d_min = self._check_segment(new_node, b)
            if free:
                self._edge_factor[key] = self._cost_factor(d_min)
            else:
                self._edge_blocked_dyn.add(key)
            if self._footprint is not None:
                eid = self._alloc_edge_id(key)
                self._footprint.add_edge(eid, new_node.x, new_node.y, b.x, b.y)
        self._bump_graph_epoch()
        self.logger.debug(
            f"insert_node: pinned ({x:.2f}, {y:.2f}), N={n_total}")
        return True

    def prm_nodes(self) -> list[Node] | None:
        """Snapshot of PRM samples (None until 1st plan builds roadmap).

        Returns a copy: the viz thread (cg_viz) reads this while the plan
        thread (cg_plan) appends via extend_prm/insert_node. list() is a
        single GIL-atomic copy, so callers iterate private state.
        """
        nodes = self._prm_nodes
        return None if nodes is None else list(nodes)

    def prm_edges(self) -> list[tuple[Node, Node]] | None:
        """Snapshot of confirmed-free PRM edges (lazy-validated, grows w/ queries).

        Race-safe for cross-thread viz reads: list() snapshots keys + nodes in
        one GIL-atomic step each (the live dict is mutated concurrently by lazy
        edge validation). Stale indices from a snapshot straddling a rebuild are
        skipped, not dereferenced.
        """
        nodes = self._prm_nodes
        if nodes is None:
            return None
        nodes = list(nodes)
        n = len(nodes)
        return [(nodes[i], nodes[j]) for i, j in list(self._edge_factor)
                if i < n and j < n]

    def _prm_edge_free(self, i: int, j: int) -> tuple[bool, float]:
        """Lazy edge validity (sticky). Returns (free, factor); factor=1 if blocked."""
        key = (i, j) if i < j else (j, i)
        factor = self._edge_factor.get(key)
        if factor is not None:
            return True, factor
        if key in self._edge_blocked_static or key in self._edge_blocked_dyn:
            return False, 1.0
        a = self._prm_nodes[i]
        b = self._prm_nodes[j]
        free, dist_min = self._check_segment(a, b)
        if not free:
            self._edge_blocked_dyn.add(key)        # conservative bucket
            if self._footprint is not None:
                eid = self._alloc_edge_id(key)
                self._footprint.add_edge(eid, a.x, a.y, b.x, b.y)
            return False, 1.0
        factor = self._cost_factor(dist_min)
        self._edge_factor[key] = factor
        if self._footprint is not None:
            eid = self._alloc_edge_id(key)
            self._footprint.add_edge(eid, a.x, a.y, b.x, b.y)
        return True, factor

    def _prm_query(self, start: Node, goal: Node) -> list[Node] | None:
        """A* over cached graph w/ start/goal grafted as virtual nodes."""
        base_nodes = self._prm_nodes
        nbase = len(base_nodes)
        if nbase == 0:
            return None

        nodes = base_nodes + [start, goal]
        start_i, goal_i = nbase, nbase + 1

        # Extend adj w/o mutating cached topology; virtual_factors = start/goal
        # edge bias, base-base bias from self._edge_factor.
        adj_ext: list[list[tuple[int, float]]] = [list(a)
                                                  for a in self._prm_adj]
        adj_ext.append([])
        adj_ext.append([])
        virtual_factors: dict[tuple[int, int], float] = {}
        kk = min(self.cfg.prm_k_neighbors + 1, nbase)
        # Batch both KDTree queries into one BLAS call.
        query_pts = np.asarray([(start.x, start.y), (goal.x, goal.y)],
                               dtype=np.float32)
        _, idxs_all = self._prm_kdtree.query(query_pts, k=kk)
        for src_node, src_i, nbrs in (
                (start, start_i, np.atleast_1d(idxs_all[0])),
                (goal,  goal_i,  np.atleast_1d(idxs_all[1]))):
            for j in nbrs:
                j = int(j)
                free, dist_min = self._check_segment(src_node, base_nodes[j])
                if not free:
                    continue
                d = src_node.distance(base_nodes[j])
                adj_ext[src_i].append((j, d))
                adj_ext[j].append((src_i, d))
                virtual_factors[(min(src_i, j), max(src_i, j))] = (
                    self._cost_factor(dist_min))
        # Direct start->goal fallback edge.
        free, dist_min = self._check_segment(start, goal)
        if free:
            d = start.distance(goal)
            adj_ext[start_i].append((goal_i, d))
            adj_ext[goal_i].append((start_i, d))
            virtual_factors[(start_i, goal_i)] = self._cost_factor(dist_min)

        return self._graph_astar_lazy(
            nodes, adj_ext, start_i, goal_i, nbase, virtual_factors)

    # ---- A* over PRM graph ----------------------------------------------

    def _graph_astar_lazy(self, nodes: list[Node],
                          adj: list[list[tuple[int, float]]],
                          start_i: int, goal_i: int,
                          nbase: int,
                          virtual_factors: dict[tuple[int, int], float]
                          ) -> list[Node] | None:
        """A* over PRM w/ lazy edge validation + cost-bias factors."""
        # Base-base edges -> _prm_edge_free (sticky); virtual (start/goal)
        # pre-validated by caller w/ factor in virtual_factors.
        n = len(nodes)
        goal = nodes[goal_i]
        parent: list[int] = [-1] * n
        g_cost = np.full(n, np.inf, dtype=np.float64)
        f_cost = np.full(n, np.inf, dtype=np.float64)
        closed = np.zeros(n, dtype=bool)

        g_cost[start_i] = 0.0
        f_cost[start_i] = nodes[start_i].distance(goal)
        # Heap of (f, tiebreak, idx); duplicates skipped via stale-f check.
        heap: list[tuple[float, int, int]] = [(f_cost[start_i], 0, start_i)]
        tie = 1

        while heap:
            f_pop, _, i = heappop(heap)
            if closed[i] or f_pop != f_cost[i]:
                continue
            closed[i] = True
            if i == goal_i:
                return _reconstruct(nodes, parent, goal_i)
            for j, w in adj[i]:
                if closed[j]:
                    continue
                if i < nbase and j < nbase:
                    free, factor = self._prm_edge_free(i, j)
                    if not free:
                        continue
                else:
                    factor = virtual_factors.get(
                        (i, j) if i < j else (j, i), 1.0)
                creach = g_cost[i] + w * factor
                if creach < g_cost[j]:
                    parent[j] = i
                    g_cost[j] = creach
                    f_cost[j] = creach + nodes[j].distance(goal)
                    heappush(heap, (f_cost[j], tie, j)); tie += 1
        return None


def _reconstruct(nodes: list[Node], parent: list[int],
                 goal_i: int) -> list[Node]:
    """Walk parent[] back to root; root-first."""
    out: list[Node] = []
    i = goal_i
    while i != -1:
        out.append(nodes[i])
        i = parent[i]
    out.reverse()
    return out


def _world_version(world: World) -> int:
    """World mutation counter; 0 if world has no version()."""
    fn = getattr(world, "version", None)
    return int(fn()) if callable(fn) else 0


# ---- Smoke test ----------------------------------------------------------

class _PrintLogger:
    def debug(self, m: str) -> None: print(f"[dbg]  {m}")
    def info(self, m: str) -> None: print(f"[info] {m}")
    def warn(self, m: str) -> None: print(f"[warn] {m}")
    def error(self, m: str) -> None: print(f"[err]  {m}")


def main() -> None:
    """Smoke test: PRM on toy world w/ both samplers."""
    from project.lowlevel.world import OccupancyGridWorld
    occ = np.zeros((100, 100), dtype=bool)
    occ[40:60, 30:70] = True
    world = OccupancyGridWorld.build(occ, 0.05, (0.0, 0.0), 0.10)
    s, g = Node(0.5, 0.5, 0.0), Node(4.5, 4.5, 0.0)
    for kind in ('uniform', 'medial_axis'):
        cfg = PlannerConfig(seed=0,
                            prm_n_samples=200, prm_k_neighbors=10,
                            clearance_m=0.10,
                            sampler_kind=kind, sampler_noise_m=0.10)
        planner = Planner(world, _PrintLogger(), cfg)
        path = planner.plan(s, g)
        if path is None:
            print(f"prm/{kind}: FAIL")
        else:
            tot = sum(path[i].distance(path[i+1])
                      for i in range(len(path)-1))
            print(f"prm/{kind}: {len(path):3d} waypoints, {tot:.2f}m")


if __name__ == "__main__":
    main()
