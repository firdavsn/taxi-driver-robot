"""
planner.py

Lazy-PRM path planner. Pure lib (no rclpy / project.config); ROS node
feeds World + PlannerConfig.

State: (x, y, theta) [m, m, rad]. Bot circular; world inflates by
clearance radius.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from heapq import heappush, heappop
from math import pi, hypot, inf, ceil, exp, atan2
from typing import Protocol

import numpy as np
from scipy.spatial import KDTree


# ---- World protocol ------------------------------------------------------

class World(Protocol):
    """Duck-typed obstacle world. See world.OccupancyGridWorld."""
    def is_free(self, x: float, y: float) -> bool: ...
    def bounds(self) -> tuple[float, float, float, float]: ...
    # Optional fast-paths: is_free_batch(xs, ys), dist_at_batch(xs, ys).


# ---- Config --------------------------------------------------------------

@dataclass
class PlannerConfig:
    """Lazy-PRM knobs. project.config builds one of these."""
    # PRM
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
    seed: int | None = None


# ---- Node ----------------------------------------------------------------

def wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2 * pi * round(a / (2 * pi))


class Node:
    """Search-tree + planner state; (x, y, theta) is the public state."""
    __slots__ = ("x", "y", "theta",
                 "parent", "cost", "togo", "seen", "done")

    def __init__(self, x: float, y: float, theta: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = wrap(float(theta))
        self.parent: Node | None = None
        self.cost: float = 0.0
        self.togo: float = inf
        self.seen: bool = False
        self.done: bool = False

    def distance(self, other: "Node") -> float:
        """Euclidean dist in (x, y) [m]."""
        return hypot(self.x - other.x, self.y - other.y)

    def __repr__(self) -> str:
        return f"<N x={self.x:.2f} y={self.y:.2f} th={self.theta:+.2f}>"


# ---- Planner -------------------------------------------------------------

class Planner:
    """Lazy-PRM path planner."""
    ALGORITHMS = ("prm",)

    def __init__(self, world: World, logger: object,
                 cfg: PlannerConfig | None = None) -> None:
        """Logger duck-typed (.info/.warn) to keep lib rclpy-free."""
        self.world = world
        self.logger = logger
        self.cfg = cfg or PlannerConfig()
        self._rng = random.Random(self.cfg.seed)
        self._npr = np.random.default_rng(self.cfg.seed)
        # Cache hot-path callables; skip self.world.* hops on every call.
        self._is_free_xy = world.is_free
        self._is_free_batch_fn = getattr(world, "is_free_batch", None)
        self._dist_batch_fn = getattr(world, "dist_at_batch", None)

        # Lazy PRM cache: topology (nodes + KDTree + adjacency keys) built
        # once per world; edge validity filled lazily by A* expansion and
        # stored sticky, tagged by world version. Version bump drops
        # validities; topology unaffected.
        self._prm_world: World | None = None
        self._prm_world_version: int = 0
        self._prm_node_objs: list[Node] | None = None
        self._prm_kdtree: KDTree | None = None
        self._prm_adj: list[list[tuple[int, float]]] | None = None
        # Per edge (i, j) w/ i<j: validity in {'unchecked', 'free', 'blocked'}.
        self._prm_edge_state: dict[tuple[int, int], str] = {}
        # Per edge (i, j) w/ i<j: cached cost-bias factor (>= 1.0); only
        # populated for 'free' edges. Same lifecycle as edge_state.
        self._prm_edge_factor: dict[tuple[int, int], float] = {}

    # ---- Public dispatch -------------------------------------------------

    def plan(self, start: Node, goal: Node, algorithm: str = "prm"
             ) -> list[Node] | None:
        """Plan path start -> goal; waypoint list or None.

        Args:    start, goal -- (x, y, theta) endpoints.
                 algorithm   -- API-compat kwarg; only 'prm' is supported.
        Returns: waypoint list incl. start + goal, or None if no path.

        Illegal start (inside inflation buffer) prepends an escape waypt
        per cfg.escape_when_stuck; goal stays strict.
        """
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}; "
                             f"pick from {self.ALGORITHMS}")

        # Illegal start recovery: escape_when_stuck -> prepend escape waypt
        # at EDT>=escape_safety_dist_m, keep true start in path. Else legacy
        # snap: replace start w/ nearest free cell.
        true_start: Node | None = None
        if not self._is_free(start):
            if self.cfg.escape_when_stuck:
                min_dist = self.cfg.escape_safety_dist_m
                radius = max(2.0 * self.cfg.clearance_m,
                             min_dist + self.cfg.clearance_m)
                safe_fn = getattr(self.world, 'nearest_safe', None)
                escape = safe_fn(start.x, start.y, min_dist, radius) \
                    if safe_fn is not None else None
                if escape is None:
                    self.logger.warn(
                        f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED + "
                        f"no cell w/ EDT>={min_dist:.2f}m within {radius:.2f}m; "
                        f"abort")
                    return None
                ex, ey = escape
                escape_node = Node(ex, ey, atan2(ey - start.y, ex - start.x))
                self.logger.warn(
                    f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED -> "
                    f"inserting escape waypoint at ({ex:.2f}, {ey:.2f}), "
                    f"EDT>={min_dist:.2f}m")
                true_start = start
                start = escape_node
            else:
                snap_fn = getattr(self.world, 'nearest_free', None)
                snap = snap_fn(start.x, start.y, 2.0 * self.cfg.clearance_m) \
                    if snap_fn is not None else None
                if snap is None:
                    self.logger.warn(
                        f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED + "
                        f"no free cell w/in {2.0 * self.cfg.clearance_m:.2f}m; "
                        f"abort")
                    return None
                sx, sy = snap
                self.logger.warn(
                    f"Start ({start.x:.2f}, {start.y:.2f}) OCCUPIED -> "
                    f"snapped to ({sx:.2f}, {sy:.2f})")
                start = Node(sx, sy, start.theta)

        if not self._is_free(goal):
            self.logger.warn(
                f"Goal ({goal.x:.2f}, {goal.y:.2f}) OCCUPIED; abort")
            return None

        if self._connects_line(start, goal):
            self.logger.info("Start + goal directly connect; straight path")
            if true_start is not None:
                return [true_start, start, goal]
            return [start, goal]

        self.logger.info(
            f"Start & Goal do not connect; planning 'prm' "
            f"({start.x:.2f},{start.y:.2f},{start.theta:+.2f}) "
            f"-> ({goal.x:.2f},{goal.y:.2f},{goal.theta:+.2f})"
        )
        # Re-seed per call so seed=K gives deterministic plans.
        self._rng = random.Random(self.cfg.seed)
        self._npr = np.random.default_rng(self.cfg.seed)
        path = self.plan_prm(start, goal)
        if path and self.cfg.postprocess:
            path = self._shortcut(path)
        if path and self.cfg.resample_spacing_m > 0.0:
            path = self._resample_uniform(path, self.cfg.resample_spacing_m)
        if path and true_start is not None:
            path = [true_start, *path]
        return path

    # ---- Local planner / sampling ----------------------------------------

    def _is_free(self, n: Node) -> bool:
        return self._is_free_xy(n.x, n.y)

    def _free_at(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        """All substeps free? Uses world's batch impl when available."""
        if xs.size == 0:
            return True
        if self._is_free_batch_fn is not None:
            return bool(self._is_free_batch_fn(xs, ys).all())
        return all(self._is_free_xy(float(x), float(y))
                   for x, y in zip(xs, ys))

    def _connects_line(self, a: Node, b: Node) -> bool:
        """Straight-line collision check, incl. endpoints."""
        d = a.distance(b)
        n_steps = max(2, int(ceil(d / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        return self._free_at(a.x + (b.x - a.x) * ts,
                             a.y + (b.y - a.y) * ts)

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

    def _edge_dist_min(self, a: Node, b: Node) -> float:
        """Min EDT dist [m] along edge a->b; inf w/o dist_at_batch."""
        if self._dist_batch_fn is None:
            return inf
        d = a.distance(b)
        n_steps = max(2, int(ceil(d / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        xs = a.x + (b.x - a.x) * ts
        ys = a.y + (b.y - a.y) * ts
        return float(self._dist_batch_fn(xs, ys).min())

    def _shortcut(self, path: list[Node]) -> list[Node]:
        """Greedy: keep first; jump to farthest waypt that still connects."""
        if len(path) <= 2:
            return path
        out: list[Node] = [path[0]]
        i, n = 0, len(path)
        while i < n - 1:
            j = n - 1
            while j > i + 1 and not self._connects_line(path[i], path[j]):
                j -= 1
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

    def _sample_free(self, max_tries: int = 1000) -> Node | None:
        """Uniform free-space sample; None if rejection budget hits."""
        xmin, xmax, ymin, ymax = self.world.bounds()
        for _ in range(max_tries):
            n = Node(self._rng.uniform(xmin, xmax),
                     self._rng.uniform(ymin, ymax),
                     self._rng.uniform(-pi, pi))
            if self._is_free(n):
                return n
        return None

    @staticmethod
    def _seed_root(n: Node, togo: float = 0.0) -> None:
        """Reset n's search fields; mark seen, no parent."""
        n.cost, n.togo = 0.0, togo
        n.seen, n.done = True, False
        n.parent = None

    # ---- PRM -------------------------------------------------------------

    def plan_prm(self, start: Node, goal: Node) -> list[Node] | None:
        """Lazy PRM. Topology cached per world; edge validity cached lazy
        + sticky-by-world-version.

        First call builds topology + runs A*. Edges validated as A* touches
        them and cached; later queries reuse until world.version() bumps
        (drops validities, keeps topology).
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
            # Same world identity, dyn mutations -> drop sticky validities
            # + factor cache; topology unaffected.
            self._prm_edge_state = {k: 'unchecked'
                                    for k in self._prm_edge_state}
            self._prm_edge_factor.clear()
            self._prm_world_version = v_now

    def _prm_build(self) -> None:
        """Sample N free nodes; KDTree K-NN; build adjacency (no validity)."""
        cfg = self.cfg
        nodes: list[Node] = []
        for _ in range(cfg.prm_n_samples):
            n = self._sample_free(max_tries=50)
            if n is not None:
                nodes.append(n)
        n_count = len(nodes)
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n_count)]
        adj_set: list[set[int]] = [set() for _ in range(n_count)]
        edge_state: dict[tuple[int, int], str] = {}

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
                    edge_state[(min(i, j), max(i, j))] = 'unchecked'
        else:
            kdtree = None

        self._prm_node_objs = nodes
        self._prm_kdtree = kdtree
        self._prm_adj = adj
        self._prm_edge_state = edge_state
        self._prm_edge_factor = {}
        self._prm_world = self.world

    def _prm_edge_free(self, i: int, j: int) -> bool:
        """Lazy edge validity (sticky cache); caches cost-bias factor on free."""
        key = (min(i, j), max(i, j))
        st = self._prm_edge_state.get(key, 'unchecked')
        if st == 'unchecked':
            assert self._prm_node_objs is not None
            a = self._prm_node_objs[i]
            b = self._prm_node_objs[j]
            ok = self._connects_line(a, b)
            if ok:
                self._prm_edge_factor[key] = self._cost_factor(
                    self._edge_dist_min(a, b))
            st = 'free' if ok else 'blocked'
            self._prm_edge_state[key] = st
        return st == 'free'

    def _prm_query(self, start: Node, goal: Node) -> list[Node] | None:
        """A* over cached graph w/ start/goal grafted as virtual nodes."""
        assert (self._prm_node_objs is not None and self._prm_adj is not None)
        base_nodes = self._prm_node_objs
        nbase = len(base_nodes)
        if nbase == 0:
            # Empty graph fallback: direct start->goal if free, else None.
            if self._connects_line(start, goal):
                goal.parent = start
                start.parent = None
                return [start, goal]
            return None

        nodes = base_nodes + [start, goal]
        start_i = nbase
        goal_i = nbase + 1

        # Per-query adjacency: extend cached topology w/ virtual edges
        # (don't mutate self._prm_adj). virtual_factors holds cost-bias for
        # any edge touching start/goal (idx >= nbase); base-base factors
        # come from self._prm_edge_factor.
        adj_ext: list[list[tuple[int, float]]] = [list(a)
                                                   for a in self._prm_adj]
        adj_ext.append([])  # start_i
        adj_ext.append([])  # goal_i
        virtual_factors: dict[tuple[int, int], float] = {}
        kk = min(self.cfg.prm_k_neighbors + 1, nbase)
        for src_node, src_i in ((start, start_i), (goal, goal_i)):
            _, idxs = self._prm_kdtree.query(
                np.asarray([(src_node.x, src_node.y)], dtype=np.float32),
                k=kk)
            for j in idxs[0]:
                j = int(j)
                if self._connects_line(src_node, base_nodes[j]):
                    d = src_node.distance(base_nodes[j])
                    adj_ext[src_i].append((j, d))
                    adj_ext[j].append((src_i, d))
                    virtual_factors[(min(src_i, j), max(src_i, j))] = (
                        self._cost_factor(
                            self._edge_dist_min(src_node, base_nodes[j])))
        # Direct start->goal as fallback edge.
        if self._connects_line(start, goal):
            d = start.distance(goal)
            adj_ext[start_i].append((goal_i, d))
            adj_ext[goal_i].append((start_i, d))
            virtual_factors[(start_i, goal_i)] = self._cost_factor(
                self._edge_dist_min(start, goal))

        return self._graph_astar_lazy(nodes, adj_ext, start_i, goal_i,
                                      nbase, virtual_factors)

    # ---- Graph search ----------------------------------------------------

    @staticmethod
    def _chain(n: Node | None) -> list[Node]:
        """Walk n's parent chain; return [n, parent, ..., root]."""
        out: list[Node] = []
        while n is not None:
            out.append(n)
            n = n.parent
        return out

    def _reconstruct(self, last: Node) -> list[Node]:
        """Walk parent chain back to root (root-first order)."""
        path = self._chain(last)
        path.reverse()
        return path

    def _graph_astar_lazy(self, nodes: list[Node],
                          adj: list[list[tuple[int, float]]],
                          start_i: int, goal_i: int,
                          nbase: int,
                          virtual_factors: dict[tuple[int, int],
                                                float] | None = None
                          ) -> list[Node] | None:
        """A* over PRM graph w/ lazy edge validation + cost-bias factors.

        Base-base edges (both idx < nbase): validated via _prm_edge_free;
        factor from self._prm_edge_factor. Virtual edges (start/goal):
        pre-validated by caller; factor from virtual_factors, default 1.0.
        """
        for n in nodes:
            n.parent = None
            n.cost = 0.0
            n.togo = inf
            n.seen = False
            n.done = False

        s = nodes[start_i]; g = nodes[goal_i]
        self._seed_root(s, togo=s.distance(g))
        on_deck: list[tuple[float, int, Node]] = []
        tie = 0
        heappush(on_deck, (s.cost + s.togo, tie, s)); tie += 1
        id2i = {id(n): i for i, n in enumerate(nodes)}

        while on_deck:
            f_pop, _, n = heappop(on_deck)
            if n.done or f_pop != n.cost + n.togo:
                continue
            n.done = True
            if n is g:
                return self._reconstruct(g)
            ni = id2i[id(n)]
            for j, w in adj[ni]:
                key = (min(ni, j), max(ni, j))
                # Base-base: lazy-validate + cached factor. Virtual: always
                # free; factor from per-query dict.
                if ni < nbase and j < nbase:
                    if not self._prm_edge_free(ni, j):
                        continue
                    factor = self._prm_edge_factor.get(key, 1.0)
                else:
                    factor = (virtual_factors or {}).get(key, 1.0)
                m = nodes[j]
                if m.done:
                    continue
                creach = n.cost + w * factor
                if not m.seen:
                    m.seen = True
                    m.parent = n
                    m.cost = creach
                    m.togo = m.distance(g)
                    heappush(on_deck, (creach + m.togo, tie, m)); tie += 1
                elif creach < m.cost:
                    m.parent = n
                    m.cost = creach
                    heappush(on_deck, (creach + m.togo, tie, m)); tie += 1
        return None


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
    """Run PRM on a toy world; print path length."""
    from project.lowlevel.world import OccupancyGridWorld
    occ = np.zeros((100, 100), dtype=bool)
    occ[40:60, 30:70] = True
    world = OccupancyGridWorld.build(occ, 0.05, (0.0, 0.0), 0.10)
    cfg = PlannerConfig(seed=0,
                        prm_n_samples=200, prm_k_neighbors=10,
                        clearance_m=0.10)
    planner = Planner(world, _PrintLogger(), cfg)
    s, g = (0.5, 0.5, 0.0), (4.5, 4.5, 0.0)

    path = planner.plan(Node(*s), Node(*g))
    if path is None:
        print("prm: FAIL")
    else:
        tot = sum(path[i].distance(path[i+1]) for i in range(len(path)-1))
        print(f"prm: {len(path):3d} waypoints, {tot:.2f}m")


if __name__ == "__main__":
    main()
