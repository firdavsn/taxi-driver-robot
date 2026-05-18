"""
planner.py

Lazy-PRM path planner. Pure lib (no rclpy / project.config); ROS node
feeds World + PlannerConfig.

State: (x, y, theta) [m, m, rad]. Bot circular; world inflates by
clearance radius.

Sampler is pluggable (see Sampler protocol below):
  - UniformSampler:     rejection-sample uniformly over bounds.
  - MedialAxisSampler:  bias to EDT-ridge (Voronoi-optimal skeleton)
                        w/ configurable gaussian jitter.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from heapq import heappush, heappop
from math import pi, hypot, inf, ceil, exp, atan2
from typing import Any, Protocol

import numpy as np
from scipy.spatial import KDTree


# ---- World protocol ------------------------------------------------------

class World(Protocol):
    """Duck-typed obstacle world. See world.OccupancyGridWorld."""
    def is_free(self, x: float, y: float) -> bool: ...
    def bounds(self) -> tuple[float, float, float, float]: ...
    # Optional fast-paths: is_free_batch(xs, ys), dist_at_batch(xs, ys),
    # version(). MedialAxisSampler additionally requires grid attrs
    # (.dist, .res, .ox, .oy, .clearance_m) -- see OccupancyGridWorld.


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


# ---- Config --------------------------------------------------------------

@dataclass
class PlannerConfig:
    """Lazy-PRM knobs. project.config builds one of these."""
    # PRM topology
    prm_n_samples:       int   = 300
    prm_k_neighbors:     int   = 15
    connect_step:        float = 0.05        # local-planner substep [m]
    # EDT wall-repulsion cost bias: edge cost *= 1 + alpha*exp(-(dmin-clr)/scale).
    # Pushes plans to corridor center, else autodrive fwd-corridor gate (extends
    # past the bot) trips on walls a body-clearance-only path hugs. alpha=0 off.
    clearance_m:               float = 0.15  # must match world's clearance [m]
    clearance_bias_alpha:      float = 1.5
    clearance_bias_scale:      float = 0.10  # [m]
    # Stuck recovery: start inside inflation buffer -> prepend escape waypt at
    # nearest cell w/ EDT >= escape_safety_dist_m (vs. snapping, which drops
    # the true start). Local planner then drives bot out before the real plan.
    escape_when_stuck:         bool  = True
    escape_safety_dist_m:      float = 0.25  # EDT thresh [m]
    postprocess:         bool  = True        # greedy-shortcut path
    # Uniform arc-length resample after shortcut. Gives autodrive/trajopt
    # consistent waypt spacing on the long straight segments shortcut leaves
    # behind. 0 or negative => disabled.
    resample_spacing_m:  float = 0.30        # uniform waypt spacing [m]
    # Sampling strategy: 'uniform' (rejection sample bounds) or 'medial_axis'
    # (bias to Voronoi-optimal skeleton w/ gaussian jitter; weighted by EDT).
    sampler_kind:        str   = 'uniform'
    sampler_noise_m:     float = 0.10        # medial_axis: jitter std [m]
    sampler_bias_exponent: float = 2.0       # medial_axis: weight exponent on EDT
    seed: int | None = None

    # ---- Arrival-corridor edge filter ----------------------------------------
    #
    # When True, _check_segment performs an additional validity check at the
    # destination node of each candidate PRM edge: it samples points inside the
    # robot's forward collision corridor (oriented along the approach angle
    # theta = atan2(dy, dx)) and verifies all of them are obstacle-free under
    # the world's inflated free_mask.
    #
    # Motivation: the world's is_free() treats the robot as a circle of radius
    # clearance_m. A node can be "free" by this circular test yet still be
    # unreachable in practice because the robot's forward collision corridor --
    # a rectangle or ellipse extending corridor_stop_dist_m ahead and
    # corridor_halfwidth_m to each side -- clips a wall when the robot arrives
    # from a specific direction. Autodrive detects this via its lidar corridor
    # gate and immediately issues S_BLOCKED, triggering a replan loop. Filtering
    # such edges at PRM build time eliminates this class of false-free nodes
    # from the roadmap entirely.
    #
    # Cost: one batch is_free query (~20–80 pts) per validated edge. Edges that
    # already fail the substep walk never reach this check. Only edges that pass
    # the walk but fail the corridor check incur measurable overhead, which is
    # small relative to total build time on typical arena maps.
    #
    # When False: _check_segment behaves exactly as before (substep walk only).
    # Set False to: benchmark corridor-check overhead; use on open maps where
    # no alley is narrower than corridor_stop_dist_m; or when the corridor
    # params have not yet been calibrated to match AutoDriveCorridorConfig.
    check_arrival_corridor: bool  = False       # master toggle; see above
    corridor_halfwidth_m:   float = 0.15        # lateral half-extent [m]
    corridor_stop_dist_m:   float = 0.4         # forward extent [m]
    corridor_shape:         str   = 'ellipse'   # 'ellipse' | 'rectangle'

    # ---- Obstacle-density-biased supplementary sampling ----------------------
    #
    # When True, _prm_build appends a second batch of nodes after the primary
    # sampler (uniform or medial_axis). This extra pass concentrates samples in
    # map regions that are surrounded by many obstacle cells -- i.e. tight
    # alleys, doorways, and pinch points -- where the primary sampler places too
    # few nodes for the PRM roadmap to stay connected.
    #
    # How it works:
    #   1. Convolve the static occupancy grid with a filled-disc kernel of
    #      radius alley_density_radius_m. Each cell's response is the fraction
    #      of nearby cells that are occupied (0 = open field, ~1 = solid wall).
    #   2. Threshold at alley_density_thresh to get a binary "alley mask".
    #   3. Intersect alley mask with free_mask so only drivable cells remain.
    #   4. Draw alley_extra_samples candidate cell centres uniformly from the
    #      masked set, apply gaussian jitter (std = alley_jitter_m), reject any
    #      that land in obstacles, keep the first alley_extra_samples survivors.
    #
    # The extra nodes are merged into the node list before the KDTree and
    # adjacency are built. Open regions receive no extra samples; total build
    # cost scales with alley_extra_samples, not map area.
    #
    # Tuning guidance:
    #   alley_density_radius_m -- set to ~half the expected alley width so the
    #     convolution response is high throughout the gap, not just at edges.
    #   alley_density_thresh   -- 0.2 catches any nearby walls; 0.5+ is very
    #     selective (fully enclosed corridors only). Start around 0.25–0.35.
    #   alley_extra_samples    -- add enough to give ~3–5 nodes per alley metre.
    #
    # Requires grid world attrs (.free_mask, .res, .ox, .oy) -- same as
    # MedialAxisSampler. Silently skipped if world lacks these (no grid world).
    #
    # When False: _prm_build calls only the primary sampler (existing behavior).
    alley_dense_sampling:   bool  = False   # master toggle; see above
    alley_density_radius_m: float = 0.5     # disc-kernel radius [m]
    alley_density_thresh:   float = 0.30    # fraction-occupied threshold (0–1)
    alley_extra_samples:    int   = 150     # extra nodes to place in alley regions
    alley_jitter_m:         float = 0.05    # gaussian jitter std on candidate pts [m]


# ---- Sampler abstraction -------------------------------------------------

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
    """Bias samples to Voronoi-optimal (high EDT) free space + gaussian jitter.

    Pick base cells w/ prob proportional to (EDT - clearance)^bias_exponent
    (>=0 outside free region); larger exponent -> sharper bias to medial
    axis / corridor center. Then jitter by N(0, noise_m^2) and reject if
    landed in obstacle. Bulk-vectorized (one rng draw + one batch is_free).

    Requires grid world w/ .dist (EDT [m]), .res, .ox, .oy, .clearance_m.
    """

    def __init__(self, world: Any, rng: np.random.Generator,
                 noise_m: float = 0.10, bias_exponent: float = 2.0,
                 max_tries_per_sample: int = 20) -> None:
        self.world = world
        self.rng = rng
        self.noise_m = float(noise_m)
        self.budget_mult = int(max_tries_per_sample)
        H, W = world.dist.shape
        self._H, self._W = int(H), int(W)
        self._res = float(world.res)
        self._ox = float(world.ox)
        self._oy = float(world.oy)
        # Weighted distribution over cells: ~(EDT - clearance)^exponent.
        # Zero outside free region; renorm to a probability mass.
        margin = np.maximum(world.dist - world.clearance_m,
                            np.float32(0.0))
        weights = (margin.astype(np.float64) ** float(bias_exponent)).ravel()
        total = weights.sum()
        self._probs: np.ndarray | None = (
            weights / total) if total > 0.0 else None

    def sample_n(self, n: int) -> list[Node]:
        if self._probs is None or n <= 0:
            return []
        rng = self.rng
        budget = max(n * self.budget_mult, n + 1)
        # Pick `budget` base cells in one weighted draw; add gaussian jitter;
        # keep the first n free landings.
        flat = rng.choice(self._probs.size, size=budget, p=self._probs)
        vs = (flat // self._W).astype(np.float64)
        us = (flat %  self._W).astype(np.float64)
        xs = (us + 0.5) * self._res + self._ox + rng.normal(
            scale=self.noise_m, size=budget)
        ys = (vs + 0.5) * self._res + self._oy + rng.normal(
            scale=self.noise_m, size=budget)

        is_free_batch = getattr(self.world, 'is_free_batch', None)
        if is_free_batch is not None:
            free_mask = is_free_batch(xs, ys)
        else:
            free_mask = np.fromiter(
                (self.world.is_free(float(x), float(y))
                 for x, y in zip(xs, ys)),
                dtype=bool, count=budget)
        keep = np.where(free_mask)[0][:n]
        thetas = rng.uniform(-pi, pi, size=keep.size)
        return [Node(float(xs[i]), float(ys[i]), float(thetas[k]))
                for k, i in enumerate(keep)]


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
                                 bias_exponent=cfg.sampler_bias_exponent)
    raise ValueError(f"unknown sampler_kind {kind!r}; "
                     f"pick from ('uniform', 'medial_axis')")


# ---- Planner -------------------------------------------------------------

class Planner:
    """Lazy-PRM path planner."""
    ALGORITHMS = ("prm",)

    def __init__(self, world: World, logger: object,
                 cfg: PlannerConfig | None = None,
                 sampler: Sampler | None = None) -> None:
        """Logger duck-typed (.info/.warn) to keep lib rclpy-free.
        Pass `sampler` to override cfg.sampler_kind.
        """
        self.world = world
        self.logger = logger
        self.cfg = cfg or PlannerConfig()
        self._py_rng = random.Random(self.cfg.seed)
        self._np_rng = np.random.default_rng(self.cfg.seed)
        # Cache hot-path callables; skip self.world.* hops on every call.
        self._is_free_xy = world.is_free
        self._is_free_batch_fn = getattr(world, "is_free_batch", None)
        self._dist_batch_fn = getattr(world, "dist_at_batch", None)
        self.sampler = sampler or _make_sampler(
            self.cfg, world, self._py_rng, self._np_rng)

        # Lazy PRM cache: topology (nodes + KDTree + adjacency) built once
        # per world; edge validity filled lazily by A* expansion + stored
        # sticky-by-world-version. Version bump drops validities; topology
        # unaffected.
        self._prm_world: World | None = None
        self._prm_world_version: int = 0
        self._prm_nodes: list[Node] | None = None
        self._prm_kdtree: KDTree | None = None
        self._prm_adj: list[list[tuple[int, float]]] | None = None
        # Free edges -> cost-bias factor (>=1.0). Blocked edges -> in set.
        # Absent from both = unchecked. (i, j) keys w/ i < j.
        self._edge_factor: dict[tuple[int, int], float] = {}
        self._edge_blocked: set[tuple[int, int]] = set()

    # ---- Public dispatch -------------------------------------------------

    def plan(self, start: Node, goal: Node, algorithm: str = "prm"
             ) -> list[Node] | None:
        """Plan path start -> goal; waypoint list or None.

        Illegal start (inside inflation buffer) prepends an escape waypt
        per cfg.escape_when_stuck; goal stays strict.
        """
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
            self.logger.info("Start + goal directly connect; straight path")
            path: list[Node] | None = [start, goal]
        else:
            self.logger.info(
                f"Start & Goal do not connect; planning 'prm' "
                f"({start.x:.2f},{start.y:.2f},{start.theta:+.2f}) "
                f"-> ({goal.x:.2f},{goal.y:.2f},{goal.theta:+.2f})"
            )
            # Re-seed per call so seed=K gives deterministic plans.
            self._py_rng = random.Random(self.cfg.seed)
            self._np_rng = np.random.default_rng(self.cfg.seed)
            path = self.plan_prm(start, goal)
        # Shortcut no-op on 2-waypt direct paths; resample applies uniformly
        # so downstream (autodrive/trajopt) gets consistent waypt spacing
        # regardless of which planning branch produced the path.
        if path and self.cfg.postprocess:
            path = self._shortcut(path)
        if path and self.cfg.resample_spacing_m > 0.0:
            path = self._resample_uniform(path, self.cfg.resample_spacing_m)
        if path and true_start is not None:
            path = [true_start, *path]
        return path

    def _resolve_start(self, start: Node
                       ) -> tuple[Node, Node | None] | None:
        """Returns (effective_start, true_start_or_None) or None to abort.

        If start is free: return (start, None). Otherwise consult cfg:
          escape_when_stuck -> insert escape waypt (true_start kept).
          else legacy snap   -> replace start w/ nearest free cell.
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
        """Walk a->b at cfg.connect_step substeps; return (free, dist_min).

        dist_min = min EDT [m] along segment, inf when world has no EDT.
        free = all substeps in free space. One walk replaces the prior
        is-free / min-dist split.
        """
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
        """True iff the arrival corridor at node (facing theta) is obstacle-free.

        Samples a grid inside the ellipse/rectangle (corridor_halfwidth_m wide,
        corridor_stop_dist_m long) in robot frame, rotates by theta, checks
        world. Returns True immediately if corridor_halfwidth_m <= 0 (disabled).
        """
        cfg = self.cfg
        if not cfg.check_arrival_corridor:
            return True
        hw = cfg.corridor_halfwidth_m
        sd = cfg.corridor_stop_dist_m
        if hw <= 0.0 or sd <= 0.0:
            return True
        n_fwd = max(2, int(ceil(sd / cfg.connect_step)))
        n_lat = max(2, int(ceil(2.0 * hw / cfg.connect_step)))
        xs_r = np.linspace(0.0, sd, n_fwd)
        ys_r = np.linspace(-hw, hw, n_lat)
        xg, yg = np.meshgrid(xs_r, ys_r)
        xg = xg.ravel()
        yg = yg.ravel()
        if cfg.corridor_shape == 'ellipse':
            inside = (xg / sd) ** 2 + (yg / hw) ** 2 < 1.0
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
        """Edge-cost multiplier from min wall-dist along edge.

        factor = 1 + alpha * exp(-(dist_min - clearance_m) / scale)
        dist_min=clearance -> 1+alpha (hugs wall); dist_min=inf -> 1.0.
        factor >= 1 keeps euclidean heuristic admissible.
        """
        cfg = self.cfg
        if cfg.clearance_bias_alpha <= 0.0:
            return 1.0
        margin = max(0.0, dist_min - cfg.clearance_m)
        return 1.0 + cfg.clearance_bias_alpha * exp(
            -margin / cfg.clearance_bias_scale)

    def _shortcut(self, path: list[Node]) -> list[Node]:
        """Greedy: keep first; jump to farthest waypt that still connects.

        Every appended segment is verified collision-free. Input invariant
        (consecutive waypts connectable, e.g. A* output) means the j==i+1
        fallback is always free in practice; defensive abort if violated.
        """
        if len(path) <= 2:
            return path
        out: list[Node] = [path[0]]
        i, n = 0, len(path)
        while i < n - 1:
            j = n - 1
            # Walk j down to find farthest connectable waypt; guard j>i so
            # the j==i+1 segment is checked too (prior bug: silently trusted).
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
        """Resample piecewise-linear path at ~spacing_m arc-length intervals.

        Theta set to 0; planner_node._fix_orientations rewrites it from
        bearing-to-next post-pub. Short paths (total < spacing) returned as-is.
        """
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
        """Sample up to n free nodes concentrated in obstacle-dense regions.

        Locates "alley" cells -- free cells that are surrounded by a high
        fraction of obstacle cells within alley_density_radius_m -- using a
        normalised disc convolution of the static occupancy grid, then draws
        candidate positions uniformly from those cells with gaussian jitter.

        Returns fewer than n nodes when the world lacks grid attrs, when no
        cells exceed the density threshold, or when the free alley area is
        exhausted. Never raises; degrades silently to an empty list.
        """
        from scipy.ndimage import convolve as _ndi_convolve
        cfg = self.cfg
        world = self.world
        if not (hasattr(world, 'free_mask') and hasattr(world, 'res')):
            return []
        res = float(world.res)
        # Disc kernel: radius in cells rounded to nearest integer.
        # Larger radius -> averages over a wider neighbourhood, making the
        # response high even in the centre of a wide alley (good for corridors
        # that are many cells wide). Smaller radius -> only cells immediately
        # adjacent to walls score high (good for doorways / single-cell gaps).
        r_cells = max(1, int(round(cfg.alley_density_radius_m / res)))
        ky, kx = np.ogrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
        kernel = (kx ** 2 + ky ** 2 <= r_cells ** 2).astype(np.float32)
        kernel /= kernel.sum()  # normalise -> response = fraction of cells occupied

        # Use structural (static) occupancy only. Dynamic obstacles appear and
        # vanish; basing alley detection on them would make the roadmap topology
        # non-deterministic across replans. Fall back if world hides _static_occ.
        static_occ = getattr(world, '_static_occ', None)
        if static_occ is None:
            static_occ = ~world.free_mask  # approximate: inflated obstacles
        occ_f = static_occ.astype(np.float32)

        # mode='constant', cval=1.0: treat cells outside the map boundary as
        # occupied. This conservatively marks map-edge free cells as alley-like,
        # which is acceptable since they are rarely traversable anyway and avoids
        # boundary artefacts (spurious low-density ring at the map edge).
        density = _ndi_convolve(occ_f, kernel, mode='constant', cval=1.0)

        # Intersection with free_mask: only drivable cells are candidates.
        alley_mask = (density >= cfg.alley_density_thresh) & world.free_mask
        flat_idx = np.where(alley_mask.ravel())[0]
        if flat_idx.size == 0:
            return []

        H, W = world.free_mask.shape
        ox = float(world.ox)
        oy = float(world.oy)
        rng = self._np_rng
        # Oversample by 10x to absorb jitter-induced rejections; cap at the
        # number of available alley cells so we don't draw duplicates more
        # than necessary on very small alleys.
        budget = min(max(n * 10, n + 1), flat_idx.size * 10)
        chosen = rng.choice(flat_idx, size=budget, replace=True)
        vs = (chosen // W).astype(np.float64)
        us = (chosen %  W).astype(np.float64)
        # Cell centre world coordinates + gaussian jitter. Jitter should be
        # small relative to res so samples stay inside their source cell's
        # neighbourhood; alley_jitter_m ~ res/2 to res is a sensible range.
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
        """Lazy PRM. Topology cached per world; edge validity cached lazy
        + sticky-by-world-version.
        """
        if not self._is_free(start) or not self._is_free(goal):
            return None
        self._prm_ensure_cached()
        return self._prm_query(start, goal)

    def _prm_ensure_cached(self) -> None:
        """Build topology if absent/world changed; clear validities on
        world-version bump (topology stays).
        """
        v_now = _world_version(self.world)
        if self._prm_world is not self.world:
            self._prm_build()
            self._prm_world_version = v_now
        elif v_now != self._prm_world_version:
            # Dyn mutations -> drop sticky edge validities; topology stays.
            self._edge_factor.clear()
            self._edge_blocked.clear()
            self._prm_world_version = v_now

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
        self._edge_blocked.clear()
        self._prm_world = self.world

    def prm_nodes(self) -> list[Node] | None:
        """Live PRM sample list (None until first plan call builds the roadmap)."""
        return self._prm_nodes

    def prm_edges(self) -> list[tuple[Node, Node]] | None:
        """Confirmed-free PRM edges (None until roadmap is built).

        Returns one (a, b) pair per edge that A* has lazily validated as
        collision-free (i.e. present in _edge_factor). Unchecked edges and
        edges confirmed blocked (_edge_blocked) are excluded. Only edges
        touched by at least one plan query appear here, so the set grows
        as more of the roadmap is explored.
        """
        if self._prm_nodes is None:
            return None
        nodes = self._prm_nodes
        return [(nodes[i], nodes[j]) for i, j in self._edge_factor]

    def _prm_edge_free(self, i: int, j: int) -> tuple[bool, float]:
        """Lazy edge validity (sticky). Returns (free, factor); factor=1 if blocked."""
        key = (i, j) if i < j else (j, i)
        factor = self._edge_factor.get(key)
        if factor is not None:
            return True, factor
        if key in self._edge_blocked:
            return False, 1.0
        a = self._prm_nodes[i]
        b = self._prm_nodes[j]
        free, dist_min = self._check_segment(a, b)
        if not free:
            self._edge_blocked.add(key)
            return False, 1.0
        factor = self._cost_factor(dist_min)
        self._edge_factor[key] = factor
        return True, factor

    def _prm_query(self, start: Node, goal: Node) -> list[Node] | None:
        """A* over cached graph w/ start/goal grafted as virtual nodes."""
        base_nodes = self._prm_nodes
        nbase = len(base_nodes)
        if nbase == 0:
            return None

        nodes = base_nodes + [start, goal]
        start_i, goal_i = nbase, nbase + 1

        # Extend adjacency w/o mutating cached topology. virtual_factors
        # holds cost-bias for any edge touching start/goal; base-base
        # factors come from self._edge_factor.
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
        """A* over PRM w/ lazy edge validation + cost-bias factors.

        Base-base edges (both idx < nbase) validate via _prm_edge_free
        (sticky cache). Virtual edges (start/goal) pre-validated by caller;
        factor from virtual_factors.
        """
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
    """Minimal logger for the smoke test (rclpy-free)."""
    def info(self, m: str) -> None: print(f"[info] {m}")
    def warn(self, m: str) -> None: print(f"[warn] {m}")
    def error(self, m: str) -> None: print(f"[err]  {m}")


def main() -> None:
    """Run PRM on a toy world w/ both samplers; print path length."""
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
