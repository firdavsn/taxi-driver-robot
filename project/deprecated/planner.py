"""
planner.py

Decoupled multi-algo path planner. Pure lib (no rclpy / project.config).
ROS node feeds World + PlannerConfig.

State: 3D (x, y, theta) [m, m, rad]. Edges = const-curvature arcs from
{fwd, rev} x {left, straight, right} prims; shared by A* successors +
RRT/DualTree extension.

Algos (plan kwarg): astar | prm | rrt | dualtree.
Robot circular; world inflates by clearance radius.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from heapq import heappush, heappop
from math import pi, sin, cos, hypot, inf, ceil, exp, atan2
from typing import Protocol

import numpy as np
from scipy.spatial import KDTree


# ---- World protocol ------------------------------------------------------

class World(Protocol):
    """Duck-typed obstacle world. See world.OccupancyGridWorld."""
    def is_free(self, x: float, y: float) -> bool: ...
    def bounds(self) -> tuple[float, float, float, float]: ...
    # Optional fast-path: is_free_batch(xs, ys) -> np.ndarray[bool].


# ---- Config --------------------------------------------------------------

@dataclass
class PlannerConfig:
    """Algorithm knobs. Project translates project.config -> this dataclass."""
    # Motion primitives (shared across algorithms).
    dstep:               float = 0.10        # arc length per primitive [m]
    theta_step:          float = pi / 8      # turning-arc heading change [rad]
    allow_reverse:       bool  = True
    # A*
    astar_xy_res:        float = 0.10        # grid cell size [m]
    astar_theta_levels:  int   = 16          # discrete heading levels (covers 2*pi)
    # PRM
    prm_n_samples:       int   = 300
    prm_k_neighbors:     int   = 15
    # RRT / Dual Tree
    rrt_dstep:           float = 0.20        # extension step length [m]
    rrt_max_nodes:       int   = 1500        # abort threshold per tree
    rrt_goal_bias:       float = 0.10        # single-tree RRT only
    # Local planner.
    connect_step:        float = 0.05        # substep length for is_free [m]
    # Pivot-in-place primitive (diff-drive only). Adds (fwd=0, steer=+/-1)
    # which rotates by theta_step rad without translating -- lets the
    # planner navigate tight corridors that pure-arc primitives can't.
    allow_pivot:         bool  = True
    # EDT-based wall-repulsion cost bias (A* + PRM). Edge cost multiplied
    # by 1 + alpha * exp(-(dist_min - clearance_m) / scale). Pushes plans
    # into the middle of corridors instead of hugging the inflated wall
    # boundary -- the autodrive fwd-corridor gate (extends beyond the bot)
    # otherwise trips on walls a body-clearance-only path runs along.
    # alpha = 0 disables the bias.
    clearance_m:               float = 0.15  # must match world's clearance
    clearance_bias_alpha:      float = 1.5
    clearance_bias_scale:      float = 0.10  # [m]
    # Stuck-recovery: when start is inside the inflation buffer, instead of
    # snapping (replacing start), insert an escape waypoint at the nearest
    # cell whose EDT distance >= escape_safety_dist_m, keeping the true
    # start in the path. Lets the local planner drive the bot out of
    # collision before it begins the real plan.
    escape_when_stuck:         bool  = True
    escape_safety_dist_m:      float = 0.25  # absolute EDT threshold [m]
    # Post-process.
    postprocess:         bool  = True        # greedy-shortcut the path
    # RNG.
    seed: int | None = None


# ---- Node ----------------------------------------------------------------

def wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2 * pi * round(a / (2 * pi))


class Node:
    """Search-tree + planner state. (x, y, theta) is the public state.

    Carries A* fields (cost/togo/seen/done), tree linkage (parent), and
    primitive bookkeeping (forward, steer) so one class works across all
    four algorithms.
    """
    __slots__ = ("x", "y", "theta",
                 "parent", "cost", "togo", "seen", "done",
                 "forward", "steer")

    def __init__(self, x: float, y: float, theta: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = wrap(float(theta))
        self.parent: Node | None = None
        self.cost: float = 0.0
        self.togo: float = inf
        self.seen: bool = False
        self.done: bool = False
        self.forward: int = 1   # +1 fwd, -1 rev
        self.steer:   int = 0   # -1 right, 0 straight, +1 left

    def distance(self, other: "Node") -> float:
        """Euclidean distance in (x, y) [m]."""
        return hypot(self.x - other.x, self.y - other.y)

    def __repr__(self) -> str:
        return f"<N x={self.x:.2f} y={self.y:.2f} th={self.theta:+.2f}>"


# ---- Planner -------------------------------------------------------------

class Planner:
    """Multi-algorithm planner.

    Public:  plan(start, goal, algorithm) -> list[Node] | None
             plan_astar / plan_prm / plan_rrt / plan_dualtree / plan_raw_local
    """
    ALGORITHMS = ("astar", "prm", "rrt", "dualtree", "raw_local")

    def __init__(self, world: World, logger: object,
                 cfg: PlannerConfig | None = None) -> None:
        """Logger is duck-typed (any obj w/ .info/.warn) so the library
        stays rclpy-free; the ROS node passes self.get_logger().
        """
        self.world = world
        self.logger = logger
        self.cfg = cfg or PlannerConfig()
        self._rng = random.Random(self.cfg.seed)
        self._npr = np.random.default_rng(self.cfg.seed)
        # Cache hot-path callables; bypass self.world.* hops on every call.
        self._is_free_xy = world.is_free
        self._is_free_batch_fn = getattr(world, "is_free_batch", None)
        self._dist_batch_fn = getattr(world, "dist_at_batch", None)
        self._primitives: list[tuple[int, int]] = self._build_primitive_set()
        if self._primitives:
            self._prim_fwd = np.array([p[0] for p in self._primitives])
            self._prim_steer = np.array([p[1] for p in self._primitives])
        else:
            self._prim_fwd = np.empty(0, dtype=np.int64)
            self._prim_steer = np.empty(0, dtype=np.int64)

        # Lazy PRM cache. Topology (nodes + KDTree + adjacency keys) is built
        # once per world; edge validity is filled in lazily by A* expansion
        # and stored sticky, tagged by world version. On version mismatch
        # we drop validities (keep topology).
        self._prm_world: World | None = None
        self._prm_world_version: int = 0
        self._prm_node_objs: list[Node] | None = None
        self._prm_kdtree: KDTree | None = None
        # Per node: list of (neighbor_idx, distance) pairs (topology only).
        self._prm_adj: list[list[tuple[int, float]]] | None = None
        # Per edge (i, j) w/ i<j: validity in {'unchecked', 'free', 'blocked'}.
        self._prm_edge_state: dict[tuple[int, int], str] = {}
        # Per edge (i, j) w/ i<j: cached cost-bias factor (>= 1.0); only
        # populated for edges in state 'free'. Same lifecycle as edge_state.
        self._prm_edge_factor: dict[tuple[int, int], float] = {}

    # ---- Public dispatch -------------------------------------------------

    def plan(self, start: Node, goal: Node, algorithm: str = "rrt"
             ) -> list[Node] | None:
        """Dispatch by algorithm name. Returns waypoint list or None.

        Snaps illegal start (bot parked inside inflation buffer) to nearest
        free cell within 2*clearance_m -- goals6 §6: planner must be able
        to drive away from marginal walls. Goal stays strict.
        """
        # Handle illegal start (bot parked inside inflation buffer).
        # Two recovery modes:
        #  - escape_when_stuck: keep true start in path, prepend escape
        #    waypoint sitting >= escape_safety_dist_m from any obstacle.
        #  - else: legacy snap (replace start with nearest free cell).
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

        # First check if they connect directly for debugging + PRM/shortcutting.
        if self._connects_line(start, goal):
            self.logger.info(
                f"Start and goal directly connect; returning straight path")
            if true_start is not None:
                return [true_start, start, goal]
            return [start, goal]

        self.logger.info(
            f"Start & Goal do not connect; planning {algorithm!r} "
            f"({start.x:.2f},{start.y:.2f},{start.theta:+.2f}) "
            f"-> ({goal.x:.2f},{goal.y:.2f},{goal.theta:+.2f})"
        )
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}; "
                             f"pick from {self.ALGORITHMS}")
        # Re-seed each call so seed=K gives deterministic plans.
        self._rng = random.Random(self.cfg.seed)
        self._npr = np.random.default_rng(self.cfg.seed)
        fn = {"astar": self.plan_astar, "prm": self.plan_prm,
              "rrt":   self.plan_rrt,   "dualtree": self.plan_dualtree, "raw_local": self.plan_raw_local}[algorithm]
        path = fn(start, goal)
        if path and self.cfg.postprocess:
            path = self._shortcut(path)
        if path and true_start is not None:
            path = [true_start, *path]
        return path

    # ---- Local planner / sampling ----------------------------------------

    def _build_primitive_set(self) -> list[tuple[int, int]]:
        """List of (forward, steer) primitive tuples.

        forward in {-1, +1}: arcs (rev/fwd, optionally turning).
        forward = 0: pivot-in-place (steer in {-1, +1}) -- only when
                     cfg.allow_pivot is True.
        """
        prims: list[tuple[int, int]] = []
        fwds = (1, -1) if self.cfg.allow_reverse else (1,)
        for f in fwds:
            for s in (-1, 0, 1):
                prims.append((f, s))
        if self.cfg.allow_pivot:
            prims.append((0, -1))
            prims.append((0, +1))
        return prims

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
        """Straight-line collision check (incl. endpoints). PRM + shortcut."""
        d = a.distance(b)
        n_steps = max(2, int(ceil(d / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        return self._free_at(a.x + (b.x - a.x) * ts,
                             a.y + (b.y - a.y) * ts)

    def _cost_factor(self, dist_min: float) -> float:
        """Edge-cost multiplier from min wall-distance along an edge.

        factor = 1 + alpha * exp(-(dist_min - clearance_m) / scale)

        At dist_min == clearance_m (path hugs inflated wall): factor = 1+alpha.
        Decays exponentially as dist_min grows past clearance. dist_min=inf
        (no EDT info) collapses to factor = 1.0.
        Bonus stays >= 1, so the euclidean heuristic stays admissible.
        """
        cfg = self.cfg
        if cfg.clearance_bias_alpha <= 0.0:
            return 1.0
        margin = max(0.0, dist_min - cfg.clearance_m)
        return 1.0 + cfg.clearance_bias_alpha * exp(
            -margin / cfg.clearance_bias_scale)

    def _edge_dist_min(self, a: Node, b: Node) -> float:
        """Min EDT dist [m] along straight edge a->b. inf if world has no
        dist_at_batch (factor then collapses to 1.0).
        """
        if self._dist_batch_fn is None:
            return inf
        d = a.distance(b)
        n_steps = max(2, int(ceil(d / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        xs = a.x + (b.x - a.x) * ts
        ys = a.y + (b.y - a.y) * ts
        return float(self._dist_batch_fn(xs, ys).min())

    def _shortcut(self, path: list[Node]) -> list[Node]:
        """Greedy: keep first; jump to farthest waypoint that still connects."""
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

    def _sample_free(self, max_tries: int = 1000) -> Node | None:
        """Uniform free-space sample. None if rejection budget hits."""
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

    # =====================================================================
    # ALGORITHMS
    # =====================================================================

    def plan_astar(self, start: Node, goal: Node) -> list[Node] | None:
        """A* on a discrete (x, y, theta) grid w/ motion-primitive successors.

        Costs in METERS so the Euclidean heuristic is admissible. Goal test
        on (x, y) cell only -- planner_node._fix_orientations rewrites theta.
        """
        cfg = self.cfg
        xmin, xmax, ymin, ymax = self.world.bounds()
        res = cfg.astar_xy_res
        T = cfg.astar_theta_levels
        H = max(1, int(ceil((ymax - ymin) / res)) + 1)
        W = max(1, int(ceil((xmax - xmin) / res)) + 1)
        grid = np.empty((H, W, T), dtype=object)
        two_pi_T = 2 * pi / T

        def idx(n: Node) -> tuple[int, int, int]:
            u = int(round((n.x - xmin) / res))
            v = int(round((n.y - ymin) / res))
            t = int(round(n.theta / two_pi_T)) % T
            return v, u, t

        if not self._is_free(start) or not self._is_free(goal):
            return None
        si = idx(start); gv, gu, _ = idx(goal)
        if not (0 <= si[0] < H and 0 <= si[1] < W
                and 0 <= gv < H and 0 <= gu < W):
            return None

        self._seed_root(start, togo=start.distance(goal))
        grid[si] = start

        on_deck: list[tuple[float, int, Node]] = []
        tie = 0
        heappush(on_deck, (start.cost + start.togo, tie, start)); tie += 1

        c_step    = cfg.dstep
        c_reverse = 0.05 * cfg.dstep
        fwds_arr   = self._prim_fwd
        steers_arr = self._prim_steer

        while on_deck:
            f_pop, _, node = heappop(on_deck)
            if node.done or f_pop != node.cost + node.togo:
                continue
            node.done = True
            ni = idx(node)
            if ni[0] == gv and ni[1] == gu:
                if node is not goal:
                    goal.parent = node.parent
                    goal.cost   = node.cost
                    goal.togo   = 0.0
                    last = goal
                else:
                    last = node
                return self._reconstruct(last)

            out = self._primitive_children(node, cfg.dstep)
            if out is None:
                continue
            end_x, end_y, end_th, valid, dist_min = out

            for k in range(len(self._primitives)):
                if not valid[k]:
                    continue
                fwd, steer = int(fwds_arr[k]), int(steers_arr[k])
                cx, cy, ct = float(end_x[k]), float(end_y[k]), float(end_th[k])
                u = int(round((cx - xmin) / res))
                v = int(round((cy - ymin) / res))
                if not (0 <= v < H and 0 <= u < W):
                    continue
                ci = (v, u, int(round(ct / two_pi_T)) % T)

                # Penalize ONLY genuine fwd<->rev flips. Pivot transitions
                # (fwd=0 <-> +/-1) are heading changes, not direction changes.
                flipped = (node.parent is not None
                           and node.forward * fwd < 0)
                # Clearance bias: scale arc-length cost by (1+alpha*exp...).
                # Reverse penalty stays unscaled (discrete preference).
                factor = self._cost_factor(float(dist_min[k]))
                step_cost = c_step * factor + (c_reverse if flipped else 0.0)
                creach = node.cost + step_cost

                slot = grid[ci]
                if slot is None:
                    child = Node(cx, cy, ct)
                    child.forward, child.steer = fwd, steer
                    child.parent = node
                    child.cost   = creach
                    child.togo   = child.distance(goal)
                    child.seen   = True
                    grid[ci] = child
                    heappush(on_deck, (creach + child.togo, tie, child)); tie += 1
                elif not slot.done and slot.cost > creach:
                    # Improve: mutate, push fresh entry. Old entry's f no
                    # longer matches slot.cost+slot.togo -> skipped on pop.
                    slot.parent = node
                    slot.cost = creach
                    slot.forward, slot.steer = fwd, steer
                    heappush(on_deck, (creach + slot.togo, tie, slot)); tie += 1

        return None

    def plan_raw_local(self, start: Node, goal: Node) -> list[Node] | None:
        """Raw local planner: just connect start to goal and let the local
        planner handle any collisions. Useful for debugging the trajopt
        without a high level planner.
        """
        return [start, goal]

    def plan_prm(self, start: Node, goal: Node) -> list[Node] | None:
        """Lazy PRM. Caches graph topology (nodes + KDTree + which edges
        exist) per world; validates edges on A* expansion and caches the
        result sticky-by-world-version.

        First call: builds topology + runs A*. First-query edges get
        validated as A* touches them; subsequent queries reuse cached
        validities until the world's version changes (then validities
        drop, topology stays).
        """
        if not self._is_free(start) or not self._is_free(goal):
            return None
        self._prm_ensure_cached()
        return self._prm_query(start, goal)

    def _prm_ensure_cached(self) -> None:
        """Build PRM graph topology if absent or world changed; clear
        edge validities + factors if only the world's version bumped.
        """
        v_now = _world_version(self.world)
        if self._prm_world is not self.world:
            self._prm_build()
            self._prm_world_version = v_now
        elif v_now != self._prm_world_version:
            # Same world identity, dynamic mutations -> drop sticky validities
            # and the factor cache; topology is unaffected.
            self._prm_edge_state = {k: 'unchecked'
                                    for k in self._prm_edge_state}
            self._prm_edge_factor.clear()
            self._prm_world_version = v_now

    def _prm_build(self) -> None:
        """Sample N free nodes; KDTree K-NN; build adjacency (topology only,
        no edge validity). Runs once per world.
        """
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
        """Lazy edge validity check. First call validates + caches; subsequent
        calls reuse the cached state. Both i and j refer to base-graph nodes.
        Also caches the cost-bias factor on free edges (skipped for blocked).
        """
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
        """A* over the cached graph + start/goal grafted as virtual nodes."""
        assert (self._prm_node_objs is not None and self._prm_adj is not None)
        base_nodes = self._prm_node_objs
        nbase = len(base_nodes)
        if nbase == 0:
            # Fallback: direct start->goal if line is clear, else None.
            if self._connects_line(start, goal):
                goal.parent = start
                start.parent = None
                return [start, goal]
            return None

        nodes = base_nodes + [start, goal]
        start_i = nbase
        goal_i = nbase + 1

        # Per-query adjacency: extend cached topology w/ virtual edges. Don't
        # mutate self._prm_adj. Per-query virtual_factors holds the cost-bias
        # factor for any edge involving start/goal (idx >= nbase); base-base
        # factors come from self._prm_edge_factor (sticky cache).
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

        # A* w/ lazy edge validation + cached cost factors. Base-base edges
        # are filtered + factored via self._prm_edge_factor (sticky cache);
        # virtual edges use the per-query virtual_factors dict.
        return self._graph_astar_lazy(nodes, adj_ext, start_i, goal_i,
                                      nbase, virtual_factors)

    def plan_rrt(self, start: Node, goal: Node) -> list[Node] | None:
        """Single-tree RRT, goal-biased."""
        if not self._is_free(start) or not self._is_free(goal):
            return None

        cfg = self.cfg
        start.parent = None
        tree: list[Node] = [start]

        for _ in range(cfg.rrt_max_nodes):
            target = (goal if self._rng.random() < cfg.rrt_goal_bias
                      else self._sample_free(max_tries=50))
            if target is None:
                continue

            new = self._extend(self._nearest(tree, target), target,
                               cfg.rrt_dstep)
            if new is None:
                continue
            tree.append(new)

            if (new.distance(goal) <= cfg.rrt_dstep
                    and self._connects_line(new, goal)):
                goal.parent = new
                return self._reconstruct(goal)

        return None

    def plan_dualtree(self, start: Node, goal: Node) -> list[Node] | None:
        """RRT-Connect: two trees rooted at start + goal grow toward each
        other; alternate extend-then-greedy-connect; bridge on touch.
        """
        if not self._is_free(start) or not self._is_free(goal):
            return None

        cfg = self.cfg
        start.parent = None
        goal.parent  = None
        ts: list[Node] = [start]
        tg: list[Node] = [goal]
        from_start = True
        budget = cfg.rrt_max_nodes

        while len(ts) + len(tg) < 2 * budget:
            target = self._sample_free(max_tries=50)
            if target is None:
                continue

            ta, tb = (ts, tg) if from_start else (tg, ts)
            new_a = self._extend(self._nearest(ta, target), target,
                                 cfg.rrt_dstep)
            if new_a is not None:
                ta.append(new_a)
                bridge_b = self._greedy_connect(tb, new_a, cfg.rrt_dstep,
                                                max_steps=budget)
                if bridge_b is not None:
                    return (self._splice(new_a, bridge_b) if from_start
                            else self._splice(bridge_b, new_a))

            from_start = not from_start

        return None

    # =====================================================================
    # SHARED HELPERS
    # =====================================================================

    def _nearest(self, tree: list[Node], target: Node) -> Node:
        """Tree node closest to target (Euclidean) w/ theta tie-break.

        With pivot primitives, multiple tree nodes can share xy at
        different thetas. Pure-xy argmin keeps returning the lowest-index
        tie -> RRT pivot-spams forever. Tiny theta-toward-target penalty
        breaks ties without affecting non-pivot scenarios.
        """
        n = len(tree)
        if n == 1:
            return tree[0]
        coords = np.fromiter(
            (v for nd in tree for v in (nd.x, nd.y)),
            dtype=np.float64, count=2 * n,
        ).reshape(n, 2)
        dx = coords[:, 0] - target.x
        dy = coords[:, 1] - target.y
        d2 = dx * dx + dy * dy
        thetas = np.fromiter((nd.theta for nd in tree),
                             dtype=np.float64, count=n)
        desired = np.arctan2(target.y - coords[:, 1],
                             target.x - coords[:, 0])
        th_err = (thetas - desired + pi) % (2 * pi) - pi
        return tree[int((d2 + 1e-4 * th_err * th_err).argmin())]

    def _primitive_children(self, node: Node, dstep: float
                            ) -> tuple[np.ndarray, np.ndarray,
                                       np.ndarray, np.ndarray,
                                       np.ndarray] | None:
        """Vectorized primitive expansion.

        Returns: (end_x, end_y, end_th, valid, dist_min)
            valid[k]    -- every substep along primitive k is free.
            dist_min[k] -- min EDT dist-to-wall over the primitive's
                           substeps; inf if world has no dist_at_batch.
                           Used for clearance-biased cost in A*.
        None iff no primitives. is_free + dist_at evaluated in batch.
        """
        prims = self._primitives
        if not prims:
            return None

        n_prim = len(prims)
        n_steps = max(2, int(ceil(dstep / self.cfg.connect_step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        n_sub = ts.size

        nx, ny, th = node.x, node.y, node.theta
        s_th, c_th = sin(th), cos(th)
        fwds_arr   = self._prim_fwd
        steers_arr = self._prim_steer
        dthetas = (fwds_arr * steers_arr * self.cfg.theta_step).astype(np.float64)
        # Three primitive families: pivot (fwd=0), straight (fwd!=0, steer=0),
        # curved (fwd!=0, steer!=0). Pivots have no translation; checking
        # is_free at the (single) point still rejects the rare case of a
        # pivot inside a wall.
        is_pivot = (fwds_arr == 0)
        is_str = (steers_arr == 0) & ~is_pivot

        xs = np.empty((n_prim, n_sub))
        ys = np.empty((n_prim, n_sub))
        end_th = np.empty(n_prim)

        if is_pivot.any():
            xs[is_pivot] = nx
            ys[is_pivot] = ny
            end_th[is_pivot] = th + (steers_arr[is_pivot].astype(np.float64)
                                     * self.cfg.theta_step)

        if is_str.any():
            fwd_str = fwds_arr[is_str].astype(np.float64)[:, None]
            xs[is_str] = nx + fwd_str * dstep * c_th * ts[None, :]
            ys[is_str] = ny + fwd_str * dstep * s_th * ts[None, :]
            end_th[is_str] = th

        is_curved = ~is_pivot & ~is_str
        if is_curved.any():
            dth_c = dthetas[is_curved][:, None]
            r_c   = (fwds_arr[is_curved].astype(np.float64) * dstep
                     / dthetas[is_curved])[:, None]
            ths   = th + dth_c * ts[None, :]
            xs[is_curved] = nx - r_c * s_th + r_c * np.sin(ths)
            ys[is_curved] = ny + r_c * c_th - r_c * np.cos(ths)
            end_th[is_curved] = ths[:, -1]

        if self._is_free_batch_fn is not None:
            free = self._is_free_batch_fn(xs.reshape(-1), ys.reshape(-1)
                                          ).reshape(n_prim, n_sub)
        else:
            free = np.fromiter(
                (self._is_free_xy(float(x), float(y))
                 for x, y in zip(xs.reshape(-1), ys.reshape(-1))),
                dtype=bool, count=n_prim * n_sub,
            ).reshape(n_prim, n_sub)

        # Per-primitive min wall-distance for clearance-biased cost. inf
        # falls back to factor = 1.0 in A*.
        if self._dist_batch_fn is not None:
            dists = self._dist_batch_fn(xs.reshape(-1), ys.reshape(-1)
                                        ).reshape(n_prim, n_sub)
            dist_min = dists.min(axis=1)
        else:
            dist_min = np.full(n_prim, inf, dtype=np.float64)

        return xs[:, -1], ys[:, -1], end_th, free.all(axis=1), dist_min

    def _extend(self, near: Node, target: Node, dstep: float) -> Node | None:
        """Pick the primitive whose endpoint is closest to target. None if
        all primitives collide. dist_min is unused here (RRT/DualTree are
        feasibility-only; clearance bias is an A*/PRM-cost concept).
        """
        out = self._primitive_children(near, dstep)
        if out is None:
            return None
        end_x, end_y, end_th, valid, _ = out
        if not valid.any():
            return None

        dx = end_x - target.x
        dy = end_y - target.y
        d2 = dx * dx + dy * dy
        d2[~valid] = np.inf
        k_best = int(d2.argmin())

        cand = Node(end_x[k_best], end_y[k_best], end_th[k_best])
        cand.parent  = near
        cand.forward = int(self._prim_fwd[k_best])
        cand.steer   = int(self._prim_steer[k_best])
        return cand

    def _greedy_connect(self, tree: list[Node], target: Node, dstep: float,
                        max_steps: int) -> Node | None:
        """Greedy extend-toward-target until reach (success) or stall."""
        near = self._nearest(tree, target)
        prev_d = near.distance(target)
        for _ in range(max_steps):
            new = self._extend(near, target, dstep)
            if new is None:
                return None
            tree.append(new)
            if (new.distance(target) <= dstep
                    and self._connects_line(new, target)):
                return new
            d = new.distance(target)
            if d >= prev_d:
                return None
            prev_d, near = d, new
        return None

    @staticmethod
    def _chain(n: Node | None) -> list[Node]:
        """Walk n's parent chain; return [n, parent, ..., root]."""
        out: list[Node] = []
        while n is not None:
            out.append(n)
            n = n.parent
        return out

    def _splice(self, start_side: Node, goal_side: Node) -> list[Node]:
        """Build path from start (root of start_side's tree) to goal."""
        return list(reversed(self._chain(start_side))) + self._chain(goal_side)

    def _reconstruct(self, last: Node) -> list[Node]:
        """Walk parent chain back to the root."""
        path = self._chain(last)
        path.reverse()
        return path

    def _graph_astar(self, nodes: list[Node],
                     adj: list[list[tuple[int, float]]],
                     start_i: int, goal_i: int) -> list[Node] | None:
        """A* on an indexed adjacency-list graph. Used by PRM."""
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
            for j, w in adj[id2i[id(n)]]:
                m = nodes[j]
                if m.done:
                    continue
                creach = n.cost + w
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

    def _graph_astar_lazy(self, nodes: list[Node],
                          adj: list[list[tuple[int, float]]],
                          start_i: int, goal_i: int,
                          nbase: int,
                          virtual_factors: dict[tuple[int, int],
                                                float] | None = None
                          ) -> list[Node] | None:
        """A* over the PRM graph w/ lazy edge validation + cost-bias factors.

        Edges where both endpoints are base-graph nodes (idx < nbase) are
        consulted via _prm_edge_free (sticky cache); their cost-bias factor
        comes from self._prm_edge_factor. Virtual edges (involving start/
        goal at idx >= nbase) are pre-validated by the caller; their
        factors come from `virtual_factors` (per-query dict, default 1.0).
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
        vfac = virtual_factors or {}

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
                # Base-base: lazy-validate + look up cached factor. Virtual:
                # always free; factor from per-query dict.
                if ni < nbase and j < nbase:
                    if not self._prm_edge_free(ni, j):
                        continue
                    factor = self._prm_edge_factor.get(key, 1.0)
                else:
                    factor = vfac.get(key, 1.0)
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
    """World mutation counter; 0 if world doesn't expose version().

    Forward hook for dynamic obstacles: a world that adds/removes obstacles
    over time should bump its version so PRM's lazy edge cache invalidates.
    """
    fn = getattr(world, "version", None)
    return int(fn()) if callable(fn) else 0


# ---- Smoke test ----------------------------------------------------------

class _PrintLogger:
    """Minimal logger for the smoke test (rclpy-free)."""
    def info(self, m: str) -> None: print(f"[info] {m}")
    def warn(self, m: str) -> None: print(f"[warn] {m}")
    def error(self, m: str) -> None: print(f"[err]  {m}")


def main() -> None:
    """Run all 4 algos on a toy world; print path lengths."""
    from project.lowlevel.world import OccupancyGridWorld
    occ = np.zeros((100, 100), dtype=bool)
    occ[40:60, 30:70] = True
    world = OccupancyGridWorld.build(occ, 0.05, (0.0, 0.0), 0.10)
    cfg = PlannerConfig(seed=0, dstep=0.20, theta_step=pi/8,
                        rrt_dstep=0.30, rrt_max_nodes=2000,
                        prm_n_samples=200, prm_k_neighbors=10,
                        astar_xy_res=0.15, astar_theta_levels=8,
                        clearance_m=0.10)
    planner = Planner(world, _PrintLogger(), cfg)
    s, g = (0.5, 0.5, 0.0), (4.5, 4.5, 0.0)

    for alg in Planner.ALGORITHMS:
        path = planner.plan(Node(*s), Node(*g), algorithm=alg)
        if path is None:
            print(f"{alg:>8}: FAIL")
        else:
            tot = sum(path[i].distance(path[i+1]) for i in range(len(path)-1))
            print(f"{alg:>8}: {len(path):3d} waypoints, {tot:.2f}m")


if __name__ == "__main__":
    main()
