# High-Level Planner Implementation

This document describes the high-level path planner that produces global
geometric paths from the robot's current pose to a goal pose. The planner
is split into three modules:

- [`project/planning/planner.py`](../planner.py) — pure-library
  multi-algorithm planner (no ROS / no project config).
- [`project/planning/world.py`](../world.py) — collision world backed by an
  occupancy grid + Euclidean distance transform (EDT), with a dynamic
  obstacle layer.
- [`project/drivesystem/planner_node.py`](../../drivesystem/planner_node.py) —
  ROS2 node: subs/pubs, TF, config translation, and the replan state machine.

The downstream consumer is `autodrive`, which receives `nav_msgs/Path` on
`/path` and follows it (or invokes the trajopt node for the final segment).
The planner produces a sequence of `(x, y, theta)` waypoints; intermediate
headings are rewritten as bearing-to-next so autodrive sees smooth tangents.

---

## 1. World model (`world.py`)

### 1.1 Representation

`OccupancyGridWorld` wraps a 2D grid of cells. The grid origin is `(ox, oy)`
in the map frame and the resolution is `res` [m/cell]. World ↔ grid:

```
col = int((x - ox) / res)
row = int((y - oy) / res)
```

Two precomputed arrays drive every collision query:

- `dist[H, W]` (float32) — Euclidean distance, in meters, from each cell to
  the nearest occupied cell. Built via `scipy.ndimage.distance_transform_edt`
  on the inverted occupancy mask, then scaled by `res`.
- `free_mask[H, W]` (bool) — `dist >= clearance_m`. `clearance_m` is the
  robot's body radius plus a safety margin, so the robot is treated as a
  *point* against an inflated obstacle field. This collapses collision
  checking to a single fancy-indexed boolean read — no compare, no math.

### 1.2 Collision queries

- `is_free(x, y)` — scalar lookup. Bounds-checked, returns False for
  out-of-bounds points. Note: the conversion uses `/ res` (not `* inv_res`)
  to stay numerically identical to upstream callers; the two are
  math-equivalent but float-wise can disagree by ±1 cell on integer grid
  coordinates, which silently bricks planners with "start not free" false
  negatives.
- `is_free_batch(xs, ys)` — vectorized version used by the planner's
  primitive expansion and substep checks.
- `dist_at_batch(xs, ys)` — vectorized EDT distance lookup, used by the
  planner's clearance-bias cost.

### 1.3 Dynamic obstacle layer

The world keeps a static occupancy mask and a dynamic obstacle layer driven
by lidar accumulation:

- `_static_occ[H, W]` (bool) — the original occupancy from `/map`.
- `_logodds[H, W]` (float32) — per-cell log-odds, accumulated across
  multiple `/scan` messages.
- `_dyn_mask[H, W]` (bool) — committed dynamic obstacles (cells whose
  log-odds crossed the threshold).
- `_version` (int) — bumps on commit/clear so the lazy-PRM edge cache can
  invalidate.

Lifecycle:

1. `accumulate_scan_logodds(xs, ys, l_hit)` — per scan, increment log-odds
   at the hit cells. The caller (planner_node) pre-filters hits to free
   cells that are at least `OBSTACLE_WALL_MARGIN` away from any static wall
   (rejects localization noise that lands on walls). Multiple scans
   accumulate; a single noisy beam doesn't promote a cell on its own.
2. `commit_obstacles(threshold)` — threshold log-odds → new `_dyn_mask`. If
   the mask changed, re-run EDT over `static | dyn` to refresh `dist` and
   `free_mask`, then bump `_version`.
3. `clear_obstacle_map()` — zero log-odds and `_dyn_mask`; refresh + bump
   version iff the dyn layer was non-empty.

`occupancy_grid()` returns an `int8` `(H, W)` view (0 / 100) of
`static | dyn` for RVIZ visualization on `/obstacle_map`.

---

## 2. Planner library (`planner.py`)

### 2.1 State and primitives

A search state is `(x, y, theta)`, wrapped in a `Node` with parent linkage,
A* fields (`cost`, `togo`, `seen`, `done`), and primitive bookkeeping
(`forward ∈ {-1, 0, +1}`, `steer ∈ {-1, 0, +1}`).

Motion primitives are constant-curvature arcs of length `dstep`:

- Forward / reverse × {left-arc, straight, right-arc} — six primitives.
- Optionally: pivot-in-place `(forward=0, steer=±1)` — rotates by
  `theta_step` without translating. Lets the planner negotiate corridors
  too tight for arcs alone.

The same primitive set is used by A* successor expansion and by RRT /
DualTree extension, ensuring the geometric paths are dynamically feasible
for a diff-drive robot.

`_primitive_children(node, dstep)` evaluates all primitives in one
vectorized batch:

- Pivots: zero translation, heading += `±theta_step`.
- Straights: line of substeps along the heading.
- Curved arcs: `(x, y, theta)` along a circle of radius
  `r = forward * dstep / (forward * steer * theta_step)`.

Substeps (spaced at `connect_step`) are bulk-checked via
`world.is_free_batch`, and a per-primitive `dist_min` is computed via
`world.dist_at_batch` for use in the A* / PRM cost bias.

### 2.2 Local planner

`_connects_line(a, b)` — straight-line collision check at `connect_step`
spacing. Used by:

- The top-level shortcut at `plan()` entry (skips search entirely if start
  and goal see each other).
- The greedy post-processor `_shortcut`.
- PRM edge validation.
- RRT/DualTree goal-reach test.

### 2.3 Clearance-biased cost

A core ergonomic concern: an A*/PRM plan that just clears the inflated wall
margin will hug the wall, and downstream autodrive's forward-corridor gate
(which extends *past* the body radius) will then trip on those same walls.
Fix: scale edge cost by

```
factor = 1 + alpha * exp(-(dist_min - clearance_m) / scale)
```

- `dist_min == clearance_m` (path hugs the inflated boundary): `factor = 1+α`.
- `dist_min` grows past clearance: factor decays exponentially toward 1.
- `factor >= 1` always, so the Euclidean heuristic remains admissible.
- `alpha = 0` disables the bias; an EDT-less world (`dist_at_batch` missing)
  collapses `dist_min` to `inf`, also yielding `factor = 1`.

Reverse motion gets a flat `0.05 * dstep` penalty on top, applied only on
genuine fwd↔rev flips (pivot transitions are heading changes, not direction
changes, so they aren't penalized).

### 2.4 Algorithms

`Planner.plan(start, goal, algorithm)` dispatches by name; valid names are
`"astar"`, `"prm"`, `"rrt"`, `"dualtree"`. The dispatcher first tries a
direct `_connects_line(start, goal)` shortcut — useful for short hops and
as a debugging signal. The seed is reset before each call so a fixed
`seed=K` yields deterministic plans across re-invocations.

#### A* (`plan_astar`)

A* on a discrete `(x, y, theta)` lattice with motion-primitive successors.

- Lattice: `astar_xy_res` cell size in xy, `astar_theta_levels` discrete
  heading bins covering `2π`.
- `grid[H, W, T]` (object array) holds the current best Node per cell.
- Costs are in **meters** so the Euclidean heuristic `togo = node.distance(goal)`
  is admissible.
- Successor expansion is vectorized via `_primitive_children`. Each valid
  primitive endpoint is scored as `step_cost = dstep * factor + reverse_pen`.
- Goal test is on the `(x, y)` cell only — `planner_node._fix_orientations`
  rewrites intermediate thetas afterward, so theta-exact goal matching
  would just over-constrain the search.
- Lazy heap: improving an existing node mutates it in place and pushes a
  fresh entry. The stale `(f, _, node)` tuple is filtered on pop by checking
  `f_pop != node.cost + node.togo`.

#### PRM (`plan_prm`) — lazy, sticky, world-versioned

**The graph is immutable; only edge annotations evolve.** Once
`_prm_build` runs, four things are frozen for the lifetime of the world:

- `_prm_node_objs` — the sampled nodes.
- `_prm_kdtree` — KDTree over their xy.
- `_prm_adj` — adjacency list (which edges exist).
- The *set of keys* in `_prm_edge_state` (which edges we'll ever consider).

Per-query A* never adds, removes, or rewires anything in those four. The
only thing that changes per query is the **value** stored in
`_prm_edge_state[(i,j)]`, which flips `'unchecked' → 'free' | 'blocked'`
the first time A* expands that edge. After the flip, the entry is
permanent until the world version bumps, at which point all entries
reset back to `'unchecked'` (topology stays, validities re-derive).

**That is the entire purpose of the cache.** It is not storing the graph
or rebuilding anything — it's a per-edge "have I already collision-checked
this?" annotation that lets repeat queries skip `_connects_line` calls
on edges A* has already validated. `_prm_edge_factor` plays the same
role for the cost-bias factor on free edges.

Why this matters: KDTree construction and the k-NN sweep that builds the
adjacency list are the expensive parts of PRM setup; doing them once and
freezing the result is the whole point. Edge validity is the *cheap*
per-query work, and even that is amortized across queries via the cache.



Probabilistic Roadmap built once per world identity:

1. **Topology build (one-shot per world):** sample `prm_n_samples` free
   states; build a KDTree on their `(x, y)`; connect each node to its
   `prm_k_neighbors` nearest. Edge state starts as `'unchecked'`. Edge
   *validity* is **not** checked at build time — that's the "lazy" part.

2. **Per-query A* (`_graph_astar_lazy`):** standard A* over the indexed
   adjacency list with `togo = node.distance(goal)`. When A* expands an
   edge between two base-graph nodes, it calls `_prm_edge_free(i, j)`:

    - First touch validates the edge with `_connects_line` and caches the
      result (`'free'` or `'blocked'`).
    - Free edges also cache a `_cost_factor(_edge_dist_min(...))` bias.

   Subsequent queries through the same edge hit the cache. The result:
   queries amortize over time as the graph's "useful" subset gets validated.

3. **Start/goal grafting:** start and goal are added as virtual nodes
   `nbase, nbase+1`. Their edges to nearest base nodes are validated
   eagerly (per-query, can't be cached because start/goal change every
   call) and stored in a per-query `virtual_factors` dict. A direct
   start↔goal fallback edge is also tried.

4. **World version invalidation:** when `world.version()` bumps (dynamic
   obstacles committed or cleared), all edge validities reset to
   `'unchecked'` and the factor cache clears. Topology stays — only
   validities are revalidated lazily on the next query.

#### RRT (`plan_rrt`)

Single-tree RRT, goal-biased.

- Each iteration: with probability `rrt_goal_bias`, target the goal; else
  uniform-sample a free state.
- `_nearest(tree, target)` — Euclidean nearest with a small theta-toward-
  target tie-break. With pivot primitives multiple tree nodes can share xy
  at different thetas, and pure-xy argmin returns the lowest-index tie,
  causing pivot-spam. The tie-breaker breaks the cycle without affecting
  non-pivot paths.
- `_extend(near, target, dstep)` — pick the primitive whose endpoint is
  closest to the target among collision-free options.
- Connect-to-goal: when `new` is within `rrt_dstep` of goal AND
  `_connects_line(new, goal)`, terminate and reconstruct.

#### DualTree (`plan_dualtree`) — RRT-Connect

Two trees rooted at start and goal grow toward each other.

- Sample a free state, alternate which tree extends.
- The extending tree adds one primitive step. Then `_greedy_connect` walks
  the *other* tree greedily toward the new node, bailing as soon as
  distance stops decreasing.
- On bridge: splice the chains via `_splice` (start-side reversed +
  goal-side, since each tree's `parent` chain points toward its own root).

### 2.5 Post-processing

If `cfg.postprocess` is set (default true), the returned path is greedy-
shortcut: keep the first waypoint, then jump to the farthest later
waypoint that still `_connects_line`'s, and repeat. Removes redundant
intermediate waypoints introduced by the lattice / sampling.

---

## 3. ROS2 node (`planner_node.py`)

### 3.1 Topics

| Direction | Topic | Type | Notes |
|-----------|-------|------|-------|
| sub | `map` | `nav_msgs/OccupancyGrid` | TRANSIENT_LOCAL latched |
| sub | `pose_estimate` | `geometry_msgs/PoseStamped` | start pose |
| sub | `planner_goal_pose` | `geometry_msgs/PoseStamped` | goal pose |
| sub | `initialpose` | `PoseWithCovarianceStamped` | debug click |
| sub | `path_blocked` | `std_msgs/Bool` | replan trigger |
| sub | `scan` | `sensor_msgs/LaserScan` | obstacle accumulation |
| pub | `path` | `nav_msgs/Path` | output, frame=`map` |
| pub | `path_markers` | `MarkerArray` | RVIZ visualization |
| pub | `obstacle_map` | `OccupancyGrid` | 1 Hz dyn-obstacle dump |

Goal poses arriving in any frame are TF-projected into `map` via
`_to_map`. Failed lookups log a warn and the goal is dropped.

### 3.2 Map ingestion

`cb_map` thresholds the `OccupancyGrid` data: cells with value `< 0`
(unknown) or `>= WALL_THRESHOLD` are treated as occupied. The result is
fed to `OccupancyGridWorld.build`, and a fresh `Planner` is constructed
around it. Origin and resolution are cached for the dyn-map publisher.

### 3.3 Plan / publish

`cb_goal`:

1. If the message is identity-distinct from `last_goal_msg`, this is a
   *new* episode — clear the dyn-obstacle map (no memory of stale
   obstacles). When the replan state machine re-fires `cb_goal` with the
   *same* message identity, the just-committed obstacle map is preserved.
2. Convert start (from `start_pt`) and goal (TF-projected) into `PNode`s.
3. Call `planner.plan(s, g, algorithm)`, catching exceptions and falling
   back to an empty Path (autodrive halt).
4. `_fix_orientations`: rewrite each intermediate waypoint's theta to the
   bearing toward the next waypoint; the final waypoint keeps the user-
   clicked goal heading. This makes the path locally tangent-aligned for
   downstream pure-pursuit / trajopt.
5. Publish `nav_msgs/Path` and a `MarkerArray` for RVIZ.

An empty Path is the autodrive halt signal (Goals 6 §7).

### 3.4 Config translation

`_planner_cfg_from_project()` is the single point where `project.config`
constants are translated into a `PlannerConfig` dataclass. This is the
seam that keeps `planner.py` rclpy-free and project-config-free — the
library only knows about the dataclass.

---

## 4. Replan flow

The replan state machine lives in `planner_node` and coordinates between
autodrive's `/path_blocked` signal, the lidar accumulation in `world.py`,
and the planner library's lazy-PRM cache invalidation.

### 4.1 States

```
IDLE  --(/path_blocked=True)-->  COLLECTING
COLLECTING  --(N scans gathered)-->  PLANNING
PLANNING  --(plan published)-->  IDLE
```

### 4.2 Sequence

1. **`IDLE`.** Default state. `path_blocked=True` arrives from autodrive
   when the corridor gate detects an obstruction in the planned corridor.
   The state machine clears the obstacle log-odds and `_dyn_mask` (a fresh
   accumulation window), transitions to `COLLECTING`, and resets
   `_scans_collected` to 0. Subsequent `path_blocked=True` messages are
   ignored while not in `IDLE` (event in flight).

2. **`COLLECTING`.** Each `/scan` callback runs `_accumulate_scan`:

    - Project beams into the map frame using the cached `start_pt` (the
      last `/pose_estimate`).
    - Drop beams that are infinite, out of `[range_min, range_max]`, or
      beyond `OBSTACLE_SCAN_MAX_RANGE`.
    - Filter hits to cells that are (a) free in the static map and
      (b) at least `obstacle.wall_margin_m` from any static wall (via
      the EDT). This is critical: lidar localization noise often lands
      on walls, and without the margin filter every replan would lock
      walls into the dyn layer and the world would slowly fill with
      fake obstacles.
    - `world.accumulate_scan_logodds(xm, ym, obstacle.logodds_hit)` adds
      `l_hit` to each surviving hit cell. Multiple beams from a single
      scan and beams across scans both accumulate, so a cell needs
      consistent evidence to cross threshold.

   After `obstacle.scan_count` scans, transition to `PLANNING`.

3. **`PLANNING`.** `world.commit_obstacles(obstacle.logodds_threshold)`
   thresholds the log-odds into a fresh `_dyn_mask`, re-runs the EDT over
   `static | dyn`, and bumps `_version`. Then `cb_goal(self.last_goal_msg)`
   is invoked:

    - The message identity check sees `msg is last_goal_msg`, so the
      obstacle map is **not** cleared — we want to plan *through* the
      just-committed obstacles.
    - Inside the planner, `_world_version(world)` now differs from the
      cached PRM version, so `_prm_ensure_cached` resets all edge states
      to `'unchecked'` and clears the factor cache. Topology is
      preserved — only validities re-derive lazily as A* expands them.
      Edges that previously crossed an obstacle, but no longer do (or vice
      versa), revalidate with the new EDT.
    - The newly published path routes around the dyn obstacles.

4. **Back to `IDLE`.** The dyn layer persists until either the next
   `/path_blocked=True` (which clears it as part of starting a fresh
   accumulation window) or a *new* goal arrives (different message
   identity → `cb_goal` clears the dyn map at the top).

### 4.3 Lazy-PRM × dynamic obstacles

This is the load-bearing optimization that makes replanning cheap:

- The PRM topology (~`prm_n_samples` nodes + ~`k * n_samples` edges) is
  built once per world identity. Subsequent replans never resample.
- Per-query A* over the graph touches only edges along plausible paths,
  so most edges never get validated — and when they do, the result sticks
  until the world version bumps.
- A version bump (commit / clear) drops *only* validities, not topology.
  The next query re-validates lazily, again only along paths A* explores.

Net effect: a replan after a new commit is dominated by the cost of
A*-driven edge revalidation along candidate paths, not by graph rebuild
or full edge sweep.

### 4.4 Obstacle-map publishing

A 1 Hz timer publishes `world.occupancy_grid()` on `/obstacle_map`
(`OccupancyGrid`, latched). Cells are `100` where either the static or
dyn layer is set, `0` elsewhere. This gives RVIZ a live view of what the
planner currently sees as occupied.
