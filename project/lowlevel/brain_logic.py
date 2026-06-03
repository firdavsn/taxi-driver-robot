"""brain_logic.py -- pure-python strategy core for the brain node.

ROS-free. Holds the leg FSM (INIT / IDLE / DRIVING), the PRM-graph route
solver (A* distance matrix + branch-and-bound DFS over pickups/dropoffs),
and the wire-payload builder for /brain/status. The ROS node
(nodes/brain.py) is a thin shell: it converts ROS messages into a
WorldSnapshot + Events, calls BrainLogic.step(), and carries out the
returned Action.

Imports are stdlib only (plus project.config, itself ROS-free). No rclpy,
no *_msgs. Enforced by misc/brain_smoke test 12.

---------------------------------------------------------------------------
ARCHITECTURE OVERVIEW
---------------------------------------------------------------------------

    ROS callbacks (brain.py)          BrainLogic (this file)
    ─────────────────────────         ──────────────────────
    cb_game   → cache game_state      step(WorldSnapshot, Events) → Action
    cb_taxi   → cache taxi_state
    cb_pose   → cache robot_pose      Internally:
    cb_prm    → rebuild prm_adj         FSM: INIT → IDLE → DRIVING
    cb_pickup → set pending event              ↑_____________|
    cb_initialpose → set pending event           (via /picked_up scan)
                                        Solver: _solve_maxscore (DFS B&B)
    tick() every 0.5s:                  Cache: plan_seq, plan_key
      build WorldSnapshot
      drain Events (one-shot)
      call logic.step()
      execute returned Action

---------------------------------------------------------------------------
LEG FSM
---------------------------------------------------------------------------

    INIT  -- startup state before /initialpose is received.
             No goals are sent. Brain is fully passive.

    IDLE  -- ready to send the next leg. step() will call _plan_inputs,
             possibly replan, and then emit Action.send_goal for the
             step at plan_seq[0]. Transitions to DRIVING immediately
             when a goal is sent.

    DRIVING -- a goal has been sent to the planner. The only exit is a
               /picked_up ArUco scan that arrives AFTER goal_sent_s.
               When that scan arrives, plan_seq.popleft() removes the
               completed step and FSM drops back to IDLE so the next
               leg fires on the same tick.

               NOTE: there is NO timeout and NO coupling to autodrive_status.
               If the planner never reaches the goal, the robot stays in
               DRIVING forever (until an /initialpose resets it).

---------------------------------------------------------------------------
PLAN SEQUENCE FORMAT
---------------------------------------------------------------------------

    plan_seq is a deque of (kind, ride_idx, prm_node) tuples representing
    the REMAINING steps to execute. plan_seq[0] is always the current step.
    Completed steps are popleft()ed; the synthetic 'start' entry is stripped
    at replan time so it never appears in plan_seq.

        deque([
         ('pickup',   0,  pu_node_for_ride_0),   ← plan_seq[0]: current
         ('dropoff',  0,  do_node_for_ride_0),
         ('pickup',   1,  pu_node_for_ride_1),
         ('dropoff',  1,  do_node_for_ride_1),
         ('abandon',  2,  current_loc),           ← silently skipped
        ])

    On replan, plan_seq is rebuilt from scratch (deque of new best_seq[1:]).
    An 'abandon' at plan_seq[0] is skipped with popleft() in step 8.

---------------------------------------------------------------------------
RIDE INDEXING
---------------------------------------------------------------------------

    all_rides = carried + pending   (in _replan)

    Indices [0 .. len(carried)-1] refer to passengers already in the cab.
    Indices [len(carried) .. ] refer to passengers still to be picked up.

    in_cab_init = frozenset(range(len(carried))) tells the solver which
    rides to treat as already loaded at the start of planning.

    true_pickups[i]  / true_dropoffs[i] are the RAW map coordinates for
    ride index i (not snapped to PRM). Used only for goal orientation --
    the robot faces the true passenger location so the camera can see the
    ArUco marker.
"""
from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from project.config import BrainLogicConfig

if TYPE_CHECKING:
    from project.lowlevel.world import OccupancyGridWorld


# Type aliases for readability throughout this file.
# Node is always a (x, y) map-frame coordinate snapped to the PRM graph.
# RideKey is the unique identity of a ride: (start_x, start_y, end_x, end_y).
# Two rides with the same endpoints share a key and are treated as the same ride.
Node    = tuple[float, float]
RideKey = tuple[float, float, float, float]


@dataclass(frozen=True)
class Ride:
    # Frozen so it can be hashed and used in sets/dicts as a value.
    # key: (sx, sy, ex, ey) -- unique identity, stable across message republishes.
    # start_point: raw pickup location in map frame (not snapped).
    # end_point:   raw dropoff location in map frame (not snapped).
    # price:       game score awarded on completion (pickup_bonus_frac * price
    #              at pickup, remainder at dropoff).
    # time_left_s: seconds until the ride expires; solver uses this to prune
    #              branches that can't complete the ride in time.
    key:         RideKey
    start_point: tuple[float, float]
    end_point:   tuple[float, float]
    price:       float = 0.0
    time_left_s: float = float('inf')


@dataclass
class WorldSnapshot:
    """Immutable per-tick view of the world handed to BrainLogic.step().

    Built by brain.py's _build_snapshot() from cached ROS messages. The
    brain_logic layer never touches ROS types directly -- everything comes
    in through this struct.

    now_s: wall-clock seconds (get_clock().now()). Used to compute goal
           age and periodic-replan period_bin. NOT a message stamp.
    pose:  (x, y) robot position in map frame. Snapped to PRM in step().
    world: occupancy grid; always None currently (wired in a future slice).
    prm_nodes: flat list of all PRM node positions.
    prm_adj:   adjacency dict {node: [(neighbour, euclidean_dist), ...]}.
               Empty until the planner publishes /prm_samples_markers.
    game_rides: rides still waiting for pickup (from /game_state).
    cab_rides:  rides currently in the cab (from /taxi_state).
    initialpose_received: True after the user has set the robot's pose in
               RViz. Brain stays in INIT until this is True.
    standoff_map: dict mapping each raw ride coordinate (as published in
               game_state / taxi_state) to the standoff PRM node that plan.py
               inserted into the roadmap for it. The standoff node is placed
               ~25 cm outward from the wall along the wall normal, so the
               robot arrives at a position where its camera can see the ArUco
               marker even if the raw coordinate is a few cm off. Built by
               plan.py's cb_game_state and published on /ride_standoff_map;
               empty dict until the first game_state arrives. _snap_ride_pt()
               consults this map before falling back to nearest-neighbor snap.
    """
    now_s:                float
    pose:                 tuple[float, float]
    world:                'OccupancyGridWorld | None'
    prm_nodes:            list[Node]
    prm_adj:              dict[Node, list[tuple[Node, float]]]
    standoff_map:         dict   # raw ride pt → standoff PRM node (from plan.py)
    game_rides:           list[Ride]
    cab_rides:            list[Ride]
    initialpose_received: bool
    other_robots:         list[tuple[float, float]] = field(default_factory=list)  # (x, y) positions of detected other bots


@dataclass
class Events:
    """Edge-triggered inputs that fire at most once per tick.

    brain.py accumulates these in pending fields between ticks, then
    _drain_events() atomically moves them into an Events struct and clears
    the pending fields. This means each event is consumed by exactly one
    call to logic.step() -- if the step ignores it (e.g. because FSM is
    in the wrong state), the event is LOST and will NOT re-fire next tick.

    new_initialpose: True on the tick immediately after /initialpose arrives.
                     Resets the FSM and plan cache.
    last_pickup_t_s: Timestamp (seconds) of the most recent /picked_up scan,
                     or None if no scan arrived since the last tick. The
                     scan advances the plan cursor only if this timestamp
                     is strictly greater than goal_sent_s (i.e. the scan
                     arrived AFTER the current leg's goal was dispatched).
    last_pickup_id:  ArUco marker ID from the scan (informational only).
    """
    new_initialpose:    bool                    = False
    last_pickup_t_s:    float | None            = None
    last_pickup_id:     int | None              = None
    force_restrategize: tuple[str, bool] | None = None  # (reason, blacklist)


@dataclass
class Action:
    """What brain.py should do this tick. Returned by BrainLogic.step().

    kind = 'noop':         do nothing (log the reason if log is set).
    kind = 'send_goal':    publish goal_x/y/theta to planner_goal_pose.
    kind = 'publish_ready': publish True on /ready (latched, one-shot).

    The shell (brain.py) is responsible for the actual ROS publishing;
    this class stays ROS-free so tests can run without a live node.
    """
    kind:       str   = 'noop'
    goal_x:     float = 0.0
    goal_y:     float = 0.0
    goal_theta: float = 0.0   # radians, map frame
    log:        str   = ''

    @classmethod
    def noop(cls, log: str = '') -> 'Action':
        return cls(kind='noop', log=log)

    @classmethod
    def send_goal(cls, x: float, y: float, theta: float, log: str = '') -> 'Action':
        return cls(kind='send_goal', goal_x=x, goal_y=y, goal_theta=theta, log=log)

    @classmethod
    def publish_ready(cls, log: str = '') -> 'Action':
        return cls(kind='publish_ready', log=log)


# ---------------------------------------------------------------------------
# msg lift (ROS-free, duck-typed)
# ---------------------------------------------------------------------------

def msg_to_ride(r, age_s: float = 0.0) -> Ride:
    """Convert a game_msgs/Ride ROS message into a plain Ride dataclass.

    Duck-typed so this works in tests without importing ROS message types.
    age_s is how many seconds old the message is (now - receive_time); it
    is subtracted from ride_time_left so the solver always works with a
    live estimate rather than the stale stamp in the message header.
    """
    sx, sy = r.start_point.x, r.start_point.y
    ex, ey = r.end_point.x,   r.end_point.y
    tl     = r.ride_time_left
    # Clamp to 0 -- a ride that already expired has 0 time left, not negative.
    time_left_s = max(0.0,
                      float(tl.sec) + float(tl.nanosec) * 1e-9 - age_s)
    # Round to 3 decimal places (1 mm) so the same physical ride published
    # by game_state and taxi_state with minor float noise gets the same key.
    key = (round(sx, 3), round(sy, 3), round(ex, 3), round(ey, 3))
    return Ride(
        key=key,
        start_point=(sx, sy), end_point=(ex, ey),
        price=float(getattr(r, 'price', 0.0)),
        time_left_s=time_left_s)


# ---------------------------------------------------------------------------
# Snapping: map coordinates → nearest PRM node
# ---------------------------------------------------------------------------

def _snap_to_prm(pt: tuple[float, float],
                 prm_nodes: list[Node]) -> Node | None:
    """Return the nearest PRM node to pt using squared-distance comparison.

    Returns None if the graph is empty (PRM not yet received). The caller
    must handle None -- a None snap means the robot or a ride endpoint is
    not yet associated with any graph node and the plan cannot proceed.

    This is a brute-force O(N) scan. For the typical PRM sizes (~200 nodes)
    this is negligible; no k-d tree needed.
    """
    if not prm_nodes:
        return None
    x, y = pt
    return min(prm_nodes, key=lambda n: (n[0] - x) ** 2 + (n[1] - y) ** 2)


def _snap_ride_pt(pt: tuple[float, float],
                  standoff_map: dict,
                  prm_nodes: list[Node]) -> Node | None:
    """Snap a raw ride coordinate to a PRM node.

    Two-step lookup, preferred first:

    1. Explicit standoff node (standoff_map).  plan.py computes a standoff
       point ~25 cm outward from the wall (along the wall normal) and inserts
       it into the PRM, then publishes the raw→standoff mapping on
       /ride_standoff_map.  Using this exact node guarantees the robot stops
       at the intended standoff distance rather than at whatever random PRM
       sample happens to be nearest.  The node is verified to still exist in
       the current prm_nodes list, because the PRM is periodically rebuilt
       (invalidate_prm) and old nodes are discarded.

    2. Nearest-neighbor snap (_snap_to_prm) as fallback.  Used when the
       standoff map hasn't been received yet, was cleared after a PRM
       rebuild, or when the standoff node was dropped from the graph.
    """
    node = standoff_map.get(pt)
    if node is not None and node in prm_nodes:
        return node
    return _snap_to_prm(pt, prm_nodes)


# ---------------------------------------------------------------------------
# A* shortest-path over the PRM graph
# ---------------------------------------------------------------------------

def _astar(src: Node, dst: Node,
           adj: dict[Node, list[tuple[Node, float]]],
           unreachable_cost: float) -> float:
    """Return the shortest path cost from src to dst over the PRM graph.

    Uses a standard A* with a Euclidean distance heuristic (admissible
    because PRM edge weights ARE Euclidean distances).

    Returns unreachable_cost (a large sentinel, default 1e6) when:
      - src == dst (trivially 0.0 instead)
      - either endpoint is not in the graph
      - no path exists (disconnected graph regions / obstacles)

    The heap stores (f_score, counter, node). The counter is a monotone
    tie-breaker so Python never tries to compare two Node tuples when
    f_scores are equal (nodes are plain tuples and compare fine, but
    this avoids subtle ordering bugs if node coordinates happen to be equal).
    """
    if src == dst:
        return 0.0
    if src not in adj or dst not in adj:
        return unreachable_cost

    def h(n: Node) -> float:
        # Euclidean distance to goal -- admissible and consistent.
        return math.hypot(n[0] - dst[0], n[1] - dst[1])

    counter = 0
    open_heap = [(h(src), counter, src)]
    g_score: dict[Node, float] = {src: 0.0}
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur == dst:
            return g_score[cur]
        g_cur = g_score[cur]
        for nbr, w in adj.get(cur, ()):
            tentative = g_cur + w
            if tentative < g_score.get(nbr, float('inf')):
                g_score[nbr] = tentative
                counter += 1
                heapq.heappush(open_heap, (tentative + h(nbr), counter, nbr))
    return unreachable_cost


def _compute_dist_matrix(key_nodes: list[Node],
                         adj: dict[Node, list[tuple[Node, float]]],
                         unreachable_cost: float) -> dict[Node, dict[Node, float]]:
    """Build an all-pairs shortest-path matrix for a subset of PRM nodes.

    Only computes distances between key_nodes (robot position + all pickup
    and dropoff nodes), NOT the full PRM graph. This keeps the solver's
    distance lookups O(1) without running A* for every (i, j) pair the
    DFS explores.

    Duplicate nodes in key_nodes are de-duped (dict.fromkeys preserves
    order). Self-distances are pre-filled as 0.0. The matrix is symmetric
    (dist[a][b] == dist[b][a]) because the PRM graph is undirected.

    For N key nodes, this runs N*(N-1)/2 A* searches. With ~10 key nodes
    (robot + 4 rides * 2 endpoints) that's 45 A* runs -- fast enough to
    run synchronously inside tick().
    """
    unique = list(dict.fromkeys(key_nodes))     # de-dupe, keep order
    dist: dict[Node, dict[Node, float]] = {n: {n: 0.0} for n in unique}
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            a, b = unique[i], unique[j]
            d = _astar(a, b, adj, unreachable_cost)
            dist[a][b] = d
            dist[b][a] = d
    return dist


# ---------------------------------------------------------------------------
# Legacy DFS solver (distance-minimizing) -- superseded by _solve_maxscore
# ---------------------------------------------------------------------------

def _solve_sequence(dist_matrix, pickups: list[Node], dropoffs: list[Node],
                    robot_start: Node, capacity: int,
                    initial_visited_pickups: frozenset[int] = frozenset(),
                    initial_load: int = 0):
    """Branch-and-bound DFS that minimizes total travel distance.

    SUPERSEDED by _solve_maxscore (which maximizes discounted game score).
    Kept for reference / testing. Not called by BrainLogic.step() anymore.

    initial_visited_pickups: indices of passengers already in the cab at
        the start of planning. They are treated as already picked up so
        the solver goes straight to their dropoffs.
    initial_load: number of passengers currently in cab (= len(initial_visited_pickups)).
    """
    n_passengers = len(pickups)
    best_dist = float('inf')
    best_seq = None
    memo: dict = {}

    def dfs(node, load, picked, dropped, cost, seq):
        nonlocal best_dist, best_seq
        # Branch-and-bound pruning: if we've already exceeded the best
        # known cost, abandon this branch immediately.
        if cost >= best_dist:
            return
        # Terminal: all passengers delivered.
        if len(dropped) == n_passengers:
            if cost < best_dist:
                best_dist = cost
                best_seq = list(seq)
            return
        # Memo: if we've been to this (location, picked-set, dropped-set)
        # state with lower or equal cost, skip -- we can't improve.
        state = (node, frozenset(picked), frozenset(dropped))
        if state in memo and memo[state] <= cost:
            return
        memo[state] = cost

        # Try picking up someone not yet picked.
        if load < capacity:
            for i in range(n_passengers):
                if i in picked:
                    continue
                nxt = pickups[i]
                d = dist_matrix[node][nxt]
                picked.add(i)
                seq.append(('pickup', i, nxt))
                dfs(nxt, load + 1, picked, dropped, cost + d, seq)
                seq.pop()
                picked.remove(i)

        # Try dropping off anyone currently in the cab.
        for i in range(n_passengers):
            if i in picked and i not in dropped:
                nxt = dropoffs[i]
                d = dist_matrix[node][nxt]
                dropped.add(i)
                seq.append(('dropoff', i, nxt))
                dfs(nxt, load - 1, picked, dropped, cost + d, seq)
                seq.pop()
                dropped.remove(i)

    dfs(robot_start, initial_load,
        set(initial_visited_pickups), set(),
        0.0, [('start', -1, robot_start)])
    return best_dist, best_seq


# ---------------------------------------------------------------------------
# Active solver: score-maximizing DFS with B&B + Pareto memo
# ---------------------------------------------------------------------------

def _solve_maxscore(
    dist:        dict[Node, dict[Node, float]],
    pickups:     list[Node],
    dropoffs:    list[Node],
    prices:      list[float],
    time_left:   list[float],
    p_other:     list[float],
    ff_pickup:   list[float],
    ff_dropoff:  list[float],
    in_cab_init: frozenset[int],
    robot_start: Node,
    capacity:    int,
    cfg:         'BrainLogicConfig',
) -> tuple[float, list[tuple[str, int, Node]] | None]:
    """Max-score branch-and-bound DFS over the ride assignment problem.

    OBJECTIVE: maximise the sum of discounted ride rewards.

    Each ride i has:
      price[i]     -- base reward for completing the ride
      time_left[i] -- seconds until the ride expires; impossible to score
                      after this deadline
      p_other[i]   -- probability another robot claims this ride first
                      (stub: always 0.0 until the estimator is wired up)

    REWARD MODEL (from config):
      pickup_bonus = race_factor * pickup_bonus_frac * price * gamma^arrival_time
      dropoff_reward = race_factor * (1 - pickup_bonus_frac) * price * gamma^arrival_time

      gamma_per_s (default 0.98): time-discount. Score decays by 2% per second
      of travel time, incentivising faster routes over pure distance.

      race_factor(i): 1.0 if the passenger is already in the cab (certain
      reward), else (1 - p_other[i]). This discounts the expected value of
      pending rides by the probability a competitor steals them.

      pickup_bonus_frac (default 0.5): fraction of price earned at pickup.
      The remaining 50% is earned at dropoff. This means the robot gets
      partial credit for picking up a passenger even if it can't deliver.

    DFS STATE:
      loc:       current PRM node (starts at robot_snap)
      in_cab:    frozenset of ride indices currently in the cab
      completed: frozenset of ride indices successfully dropped off
      abandoned: frozenset of ride indices the solver chose to give up
      elapsed:   travel time so far (seconds, computed via dist/speed)
      score:     accumulated reward so far
      seq:       plan sequence built so far (mutated in-place, restored on backtrack)

    PRUNING -- upper bound on remaining score:
      For each pending viable ride: assume we can get both pickup and dropoff
      rewards (pu_w + 1.0) * price * gamma^elapsed (optimistic: ignores
      travel time to pickup, assumes we're already there).
      For each in-cab viable ride: assume we get 1.0 * price * gamma^elapsed.
      If this upper bound is below the current best, prune.

    MEMO -- Pareto frontier per (loc, in_cab, completed, abandoned):
      We store a list of (elapsed, score) pairs seen for each state.
      A new visit is dominated (and pruned) if there exists a prior visit
      with elapsed2 <= elapsed AND score2 >= score (arrived sooner, scored
      at least as much). Non-dominated priors are retained.

    BRANCHES at each node:
      1. Pickup any pending ride that fits in the cab AND can still be
         completed (full round-trip) before expiry.
      2. Dropoff any in-cab ride that can be reached before expiry.
      3. Abandon any in-cab ride (eject without scoring) -- allows the
         solver to cut losses and pursue a more profitable itinerary.
         Abandons cost nothing (no travel, no time penalty).

    OUTPUT:
      (best_score, best_seq) where best_seq is the full plan sequence
      including the synthetic ('start', -1, robot_snap) entry at index 0.

    FALLBACKS (applied after the DFS, in priority order):
      The DFS can produce a plan with only the synthetic 'start' entry when
      every ride's deadline has expired and all branches are pruned by the
      time-left filter. In that case the robot would have no actionable step,
      so we force a greedy next move ignoring all deadlines:

      1. Carried passengers first: if anyone is in the cab, head to the
         dropoff of the highest-priced carried ride. The robot already has
         the passenger; abandoning them scores nothing and wastes the pickup
         bonus already earned. We pick by price (not distance) because the
         game rewards completing rides regardless of lateness.

      2. Pending pickup fallback: if the cab is empty and there are pending
         rides, head to the pickup of the highest-priced pending ride (then
         its dropoff). Even a late ride may still score if the game server
         hasn't expired it yet -- doing something is always better than
         sitting still.

      These fallbacks guarantee best_seq always has at least one actionable
      step as long as n > 0 (i.e. there is at least one ride known to the
      solver). The only way best_seq remains just [('start',...)] after this
      block is if n == 0, which cannot happen because _replan only calls this
      function when carried + pending is non-empty.
    """
    n        = len(pickups)
    gamma    = cfg.gamma_per_s          # e.g. 0.98 per second
    pu_w     = cfg.pickup_bonus_frac    # e.g. 0.5 (50% of price at pickup)
    speed    = cfg.effective_speed_mps  # e.g. 0.3 m/s (used to convert dist→time)

    def tt(a: Node, b: Node) -> float:
        # Travel time in seconds between two PRM nodes.
        return dist[a][b] / speed

    def race_factor(i: int) -> float:
        # in_cab_init is frozen at solver-entry time. Passengers already in the
        # cab have race_factor=1.0 (we definitely have them). Pending rides are
        # discounted by the probability a competitor grabs them first.
        return 1.0 if i in in_cab_init else (1.0 - p_other[i])

    def seats_free(in_cab: frozenset[int]) -> int:
        return capacity - len(in_cab)

    memo: dict[tuple, list[tuple[float, float]]] = {}
    best_score:   float = float('-inf')
    best_elapsed: float = float('inf')
    best_seq:     list | None = None

    def dfs(loc, in_cab, completed, abandoned, elapsed, score, seq) -> None:
        nonlocal best_score, best_elapsed, best_seq

        # --- compute viable sets ---
        # pending_viable: rides not yet picked up, not abandoned, AND we can
        # still do the full round-trip (pickup + dropoff) within their deadline.
        pending_viable = [
            i for i in range(n)
            if i not in in_cab and i not in completed and i not in abandoned
            and elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                <= time_left[i]
        ]
        # cab_dropoff_viable: all rides currently in the cab. We always attempt
        # to deliver carried passengers -- dropping them off late still earns
        # partial credit and is always better than never dropping them off.
        cab_dropoff_viable = list(in_cab)

        # --- upper-bound pruning ---
        # Optimistic estimate: assume all viable pending rides yield both
        # pickup and dropoff rewards instantly (no additional travel time).
        # If even this over-estimate can't beat best_score, prune.
        disc = gamma ** elapsed
        ub = score \
           + sum((race_factor(i) * ff_pickup[i] * pu_w + ff_dropoff[i]) * prices[i] * disc
                 for i in pending_viable) \
           + sum(ff_dropoff[i] * prices[i] * disc
                 for i in cab_dropoff_viable)
        # strict < so equal-bound branches can still refine via elapsed tiebreak
        if ub < best_score:
            return

        # --- Pareto memo ---
        # State = (location, who's in cab, who's done, who's abandoned).
        # If we've visited this state before with (elapsed2 <= elapsed AND
        # score2 >= score), then this visit is dominated -- the prior visit
        # was at least as far along with at least as much score. Prune.
        state = (loc, in_cab, completed, abandoned)
        frontier = memo.get(state, [])
        if any(e2 <= elapsed and s2 >= score for (e2, s2) in frontier):
            return
        # Update frontier: keep only non-dominated prior visits + this one.
        memo[state] = [
            (e2, s2) for (e2, s2) in frontier
            if not (elapsed <= e2 and score >= s2)
        ] + [(elapsed, score)]

        # --- update global best ---
        # Primary: higher score. Secondary: shorter elapsed time (faster route).
        if score > best_score or (score == best_score and elapsed < best_elapsed):
            best_score   = score
            best_elapsed = elapsed
            best_seq     = list(seq)

        sf = seats_free(in_cab)

        # --- branch 1: pickup ---
        # Only if there's room in the cab. For each viable pending ride,
        # drive to its pickup node and add pickup_bonus to score.
        if sf > 0:
            for i in pending_viable:
                ne  = elapsed + tt(loc, pickups[i])
                rwd = race_factor(i) * ff_pickup[i] * pu_w * prices[i] * (gamma ** ne)
                seq.append(('pickup', i, pickups[i]))
                dfs(pickups[i], in_cab | {i}, completed, abandoned,
                    ne, score + rwd, seq)
                seq.pop()

        # --- branch 2: dropoff ---
        # Drive to the dropoff of any in-cab ride. Earn the remaining reward.
        # Cap ne for reward calculation only: gamma**ne underflows to 0.0 for
        # large ne (unreachable nodes use 1e6 as cost), which makes rwd=0.0 and
        # causes the carried-passenger dropoff to be silently dropped from the
        # plan when the PRM graph is sparse. The cap keeps rwd strictly positive
        # so the dropoff sequence always beats the start-only baseline.
        _gamma_cap = 1000.0
        for i in cab_dropoff_viable:
            ne  = elapsed + tt(loc, dropoffs[i])
            rwd = ff_dropoff[i] * prices[i] * (gamma ** min(ne, _gamma_cap))
            seq.append(('dropoff', i, dropoffs[i]))
            dfs(dropoffs[i], in_cab - {i}, completed | {i}, abandoned,
                ne, score + rwd, seq)
            seq.pop()

        # --- branch 3: abandon ---
        # Eject a passenger from the cab without scoring. No travel cost.
        # Useful when a low-value in-cab ride is blocking a high-value
        # pending ride that would overflow capacity.
        for i in in_cab:
            seq.append(('abandon', i, loc))
            dfs(loc, in_cab - {i}, completed, abandoned | {i},
                elapsed, score, seq)
            seq.pop()

    # Kick off the DFS from the robot's current position.
    # in_cab_init = already-carried passengers; completed/abandoned start empty.
    dfs(robot_start, in_cab_init, frozenset(), frozenset(),
        0.0, 0.0, [('start', -1, robot_start)])

    best_seq = _apply_solver_fallback(
        best_seq, n, in_cab_init, pickups, dropoffs, prices)
    return best_score, best_seq


def _apply_solver_fallback(
    best_seq: list | None,
    n: int,
    in_cab_init: frozenset,
    pickups: list,
    dropoffs: list,
    prices: list,
) -> list | None:
    """Guarantee a non-empty plan when the solver found no actionable step.

    If best_seq is only the synthetic 'start' entry, force a greedy next
    move ignoring deadlines: dropoff the highest-priced carried ride first,
    else pickup the highest-priced pending ride. Shared by both solvers.
    """
    if best_seq is not None and len(best_seq) == 1 and n > 0:
        if in_cab_init:
            best_i = max(in_cab_init, key=lambda i: prices[i])
            best_seq = best_seq + [('dropoff', best_i, dropoffs[best_i])]
        else:
            not_carried = [i for i in range(n) if i not in in_cab_init]
            if not_carried:
                best_i = max(not_carried, key=lambda i: prices[i])
                best_seq = best_seq + [
                    ('pickup',  best_i, pickups[best_i]),
                    ('dropoff', best_i, dropoffs[best_i]),
                ]
    return best_seq


def _solve_beam(
    dist:        dict,
    pickups:     list,
    dropoffs:    list,
    prices:      list,
    time_left:   list,
    p_other:     list,
    ff_pickup:   list,
    ff_dropoff:  list,
    in_cab_init: frozenset,
    robot_start: tuple,
    capacity:    int,
    cfg,
) -> tuple:
    """Greedy beam search over the ride assignment problem.

    Same reward model and state representation as _solve_maxscore; used
    when n > cfg.exact_solver_max_rides. Maintains a frontier of at most
    cfg.heuristic_beam_width partial states, ranked by score + optimistic
    upper bound. Each iteration expands every state in the frontier,
    collects all children, prunes back to beam_width, and repeats until
    no state can generate new actions.

    Complexity: O(beam_width * n * 3n) per ride — tractable for any n.
    Quality: beam_width=1 is pure greedy; larger widths explore more
    alternatives and approach the exact solution as width → ∞.
    """
    n         = len(pickups)
    gamma     = cfg.gamma_per_s
    pu_w      = cfg.pickup_bonus_frac
    speed     = cfg.effective_speed_mps
    bw        = cfg.heuristic_beam_width
    _gamma_cap = 1000.0

    def tt(a, b):
        return dist[a][b] / speed

    def race_factor(i):
        return 1.0 if i in in_cab_init else (1.0 - p_other[i])

    def upper_bound(loc, in_cab, completed, abandoned, elapsed, score):
        disc = gamma ** elapsed
        pending_viable = [
            i for i in range(n)
            if i not in in_cab and i not in completed and i not in abandoned
            and elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                <= time_left[i]
        ]
        return (score
                + sum((race_factor(i) * ff_pickup[i] * pu_w + ff_dropoff[i]) * prices[i] * disc
                      for i in pending_viable)
                + sum(ff_dropoff[i] * prices[i] * disc
                      for i in in_cab))

    # Each frontier entry: (loc, in_cab, completed, abandoned, elapsed, score, seq)
    frontier = [(robot_start, in_cab_init, frozenset(), frozenset(),
                 0.0, 0.0, [('start', -1, robot_start)])]

    best_score   = float('-inf')
    best_elapsed = float('inf')
    best_seq     = None

    while frontier:
        children = []
        for (loc, in_cab, completed, abandoned, elapsed, score, seq) in frontier:
            # Track best terminal (or intermediate) state seen.
            if score > best_score or (score == best_score and elapsed < best_elapsed):
                best_score   = score
                best_elapsed = elapsed
                best_seq     = list(seq)

            expanded = False

            # Branch 1: pickup
            if capacity - len(in_cab) > 0:
                for i in range(n):
                    if (i in in_cab or i in completed or i in abandoned):
                        continue
                    if (elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                            > time_left[i]):
                        continue
                    ne  = elapsed + tt(loc, pickups[i])
                    rwd = race_factor(i) * ff_pickup[i] * pu_w * prices[i] * (gamma ** ne)
                    new_seq = seq + [('pickup', i, pickups[i])]
                    children.append((pickups[i], in_cab | {i}, completed, abandoned,
                                     ne, score + rwd, new_seq))
                    expanded = True

            # Branch 2: dropoff
            for i in in_cab:
                ne  = elapsed + tt(loc, dropoffs[i])
                rwd = ff_dropoff[i] * prices[i] * (gamma ** min(ne, _gamma_cap))
                new_seq = seq + [('dropoff', i, dropoffs[i])]
                children.append((dropoffs[i], in_cab - {i}, completed | {i}, abandoned,
                                 ne, score + rwd, new_seq))
                expanded = True

            # Branch 3: abandon
            for i in in_cab:
                new_seq = seq + [('abandon', i, loc)]
                children.append((loc, in_cab - {i}, completed, abandoned | {i},
                                 elapsed, score, new_seq))
                expanded = True

            # If no actions were possible, this is a terminal state —
            # already captured in best above; don't re-add to children.

        if not children:
            break

        # Rank children by score + optimistic upper bound; keep top bw.
        children.sort(
            key=lambda s: -(s[5] + upper_bound(s[0], s[1], s[2], s[3], s[4], s[5])))
        frontier = children[:bw]

    best_seq = _apply_solver_fallback(
        best_seq, n, in_cab_init, pickups, dropoffs, prices)
    return best_score, best_seq


# ---------------------------------------------------------------------------
# BrainLogic -- the main class
# ---------------------------------------------------------------------------

class BrainLogic:
    """Leg FSM + plan cache + route solver. Pure python; no ROS.

    Instantiated once by BrainNode.__init__. brain.py calls step() every
    tick, passing the current world state and any edge-triggered events.
    step() returns an Action which brain.py executes (publish goal, etc.).

    State that persists across ticks:
      fsm / fsm_since_s  -- current leg state and when it was entered
      plan_seq / plan_cursor / plan_key / plan_score  -- cached route plan
      goal_sent_s        -- timestamp when the last goal was dispatched
      last_goal_pt       -- PRM node of the last goal (for dedup)
      true_pickups/dropoffs  -- raw (unsnapped) ride endpoints for orientation
      _ride_ids          -- stable P{i}/C{i} ID assignment per RideKey
    """

    def __init__(self, cfg: BrainLogicConfig):
        self.cfg = cfg

        # FSM state. Transitions:
        #   INIT → IDLE  (after /initialpose AND /loc_ready, i.e. localization settled)
        #   IDLE → DRIVING  (when a goal is sent)
        #   DRIVING → IDLE  (when /picked_up scan arrives after goal_sent_s)
        #   any → IDLE  (on new /initialpose, resets plan)
        self.fsm: str = 'INIT'
        self.fsm_since_s: float = 0.0
        self._loc_ready: bool = False  # set by set_loc_ready() when /loc_ready arrives

        # --- plan cache ---
        # plan_seq: remaining steps the solver chose, as a deque.
        #   None means no plan has been computed yet (e.g. no rides visible).
        #   plan_seq[0] is always the current step; steps are popleft()ed as
        #   they complete. The synthetic 'start' entry is stripped at replan time.
        # plan_score: the solver's predicted score for this plan.
        # plan_key: hash of the inputs that produced plan_seq. When the
        #   current inputs hash to a different key, _replan() runs.
        self.plan_seq:   deque[tuple[str, int, Node]] | None = None
        self.plan_score: float = float('-inf')
        self.plan_key:   tuple | None = None

        # --- label lookups ---
        # plan_labels: {solver_idx → label string} at the time of the last
        #   replan. Used as fallback when a ride has since left game/cab state.
        # plan_keys: {solver_idx → RideKey} for live relabeling. When we have
        #   a live ride matching a key, we use its current prefix (P vs C).
        # _live_labels: {RideKey → current label} rebuilt every tick in
        #   _refresh_live_labels() from game_rides and cab_rides.
        self.plan_labels: dict[int, str] = {}
        self.plan_keys:   dict[int, RideKey] = {}
        self._live_labels: dict[RideKey, str] = {}

        # --- stable ride ID assignment ---
        # _ride_ids maps RideKey → integer ID, assigned on first sight.
        # IDs are permanent -- a ride that moves from game_state (P{i}) to
        # taxi_state (C{i}) keeps the same i. They survive initialpose resets.
        # The first batch of rides seen is sorted by time_left_s ascending
        # so P0 = the soonest-to-expire ride.
        self._ride_ids: dict[RideKey, int] = {}
        self._next_ride_id: int = 0
        self._initial_batch_done: bool = False

        # true_pickups[i] / true_dropoffs[i]: raw map-frame coordinates for
        # ride index i in the current plan. NOT snapped to PRM. Used in step()
        # to compute the goal orientation (theta) so the robot faces the actual
        # passenger / ArUco marker location from the snapped PRM node.
        self.true_pickups:  list[tuple[float, float]] = []
        self.true_dropoffs: list[tuple[float, float]] = []

        # Point-blocking state: maps known pickup/dropoff (x,y) → monotonic
        # timestamp of the most recent enemy-bot detection within
        # cfg.point_blocked_radius_m.  Points are added on first sight with
        # -inf (blocked infinitely long ago → free_factor = 1.0) and never
        # removed, so completed-ride locations remain tracked.
        self._point_blocked_at: dict[tuple[float, float], float] = {}

        # last_goal_pt: PRM node of the most recently sent goal. Used to detect
        # when the plan hasn't changed (dedup) and avoid spamming republishes.
        # Cleared to None after a pickup scan advances the plan.
        self.last_goal_pt:  Node | None = None

        # goal_sent_s: timestamp (seconds) when the current leg's goal was sent.
        # The /picked_up scan gate checks ev.last_pickup_t_s > goal_sent_s to
        # ensure we only advance on scans received AFTER the goal was dispatched,
        # not on stale scans from the previous leg. PUBLIC: brain.py reads this.
        self.goal_sent_s:   float = float('inf')

        # ready_published: True after we've published once on /ready.
        # /ready is a one-shot latched signal telling the game server "this
        # robot has a pose and a map and is ready to accept rides."
        self.ready_published: bool = False

        # _last_goal_theta: the heading angle (radians) sent in the most
        # recent Action.send_goal.  Cached so the DETECT recovery logic can
        # rotate ±detect_rot_deg relative to the original approach angle
        # without re-deriving it from true_pickups/dropoffs each tick.
        # Reset to 0.0 on every new send_goal (step 10).
        self._last_goal_theta: float = 0.0

        # _detect_recovery: sub-state of the DETECT FSM phase.
        #   None         -- dwell phase: waiting up to detect_window_s for scan.
        #   'rot_left'   -- sent a goal rotated +detect_rot_deg from approach.
        #   'rot_right'  -- sent a goal rotated -detect_rot_deg from approach.
        # Transitions:  None → rot_left → rot_right → give_up (→ IDLE).
        # Reset to None whenever a /picked_up scan pops a step, or when a
        # new goal is dispatched (step 10).
        self._detect_recovery: str | None = None
        # Timestamp when the current recovery goal was sent.  Used to gate
        # the wait between rotations (detect_rot_wait_s).
        self._detect_recovery_sent_s: float = float('inf')

        # Last restrategize event: (reason, monotonic_time_s).  Set whenever
        # _force_restrategize fires; never cleared so the dashboard can show
        # age_s since last event even after recovery.
        self._last_restrategize: tuple[str, float] | None = None

        # _blacklisted_rides: RideKeys of rides that the robot gave up on
        # after exhausting detection recovery (dwell + left + right rotations
        # all failed).  _plan_inputs filters these out of both carried and
        # pending lists, so the solver never generates a plan step for them
        # again.  The blacklist persists for the lifetime of the BrainLogic
        # instance (i.e. until /initialpose resets the node, not just until
        # the next replan).  This prevents the robot from spinning on the
        # same broken marker repeatedly across many replan cycles.
        self._blacklisted_rides: set = set()

        # _robot_proximity_m: exclusion radius for rides near other robots.
        # Rides (pickup or dropoff) within this distance of a detected other
        # robot are filtered out of planning. This is a soft filter that
        # changes per-tick as robot positions update (unlike blacklisting).
        self._robot_proximity_m: float = cfg.robot_exclusion_radius_m

    def set_loc_ready(self) -> None:
        """Called by brain.py when /loc_ready arrives from the localizer."""
        self._loc_ready = True

    def _set_fsm(self, new_state: str, now_s: float) -> None:
        """Transition the FSM to new_state. No-op if already in that state.

        Idempotent: calling _set_fsm('DRIVING', t) while already DRIVING
        does NOT update fsm_since_s, so the dashboard shows the true start
        time of the current leg, not the time of the last redundant call.
        """
        if new_state == self.fsm:
            return
        self.fsm = new_state
        self.fsm_since_s = now_s

    def _force_restrategize(self, blacklist: bool, now_s: float,
                            logger=None, reason: str = '') -> None:
        """Blacklist the current ride (if blacklist=True) and force a full replan.

        Called from the DETECT give-up path and from the /force_restrategize
        topic handler (step 2c). Always transitions FSM to IDLE so the solver
        reruns on the next tick.

        blacklist=True:  add ride key to _blacklisted_rides, remove all steps
                         for that ride from plan_seq.
        blacklist=False: just force a replan without penalising the ride.
        """
        if blacklist and self.plan_seq:
            _, idx, _ = self.plan_seq[0]
            ride_key = self.plan_keys.get(idx)
            if ride_key is not None:
                self._blacklisted_rides.add(ride_key)
                if logger:
                    logger.info(
                        f'blacklisted ride {self._label_for(idx)} '
                        f'(key={ride_key})')
            self.plan_seq = deque(s for s in self.plan_seq if s[1] != idx)
        self.last_goal_pt = None
        self._detect_recovery = None
        self._detect_recovery_sent_s = float('inf')
        self.plan_key = None
        self._last_restrategize = (reason, time.monotonic())
        self._set_fsm('IDLE', now_s)

    def ensure_ride_ids(self, game_rides: list[Ride],
                        cab_rides:  list[Ride]) -> None:
        """Assign stable integer IDs to any rides seen for the first time.

        Idempotent -- safe to call every tick and from outside step()
        (brain.py calls it in publish_rides_markers() so markers have IDs
        even before the first step() runs).

        First batch: sorted by time_left_s ascending so P0 is always the
        ride about to expire soonest, giving it a memorable label for
        debugging/dashboard visibility.

        Subsequent rides: assigned IDs in arrival order (no sorting).
        """
        new_keys:  list[RideKey] = []
        new_times: list[float]   = []
        seen_now:  set[RideKey]  = set()
        for r in list(game_rides) + list(cab_rides):
            if r.key in self._ride_ids or r.key in seen_now:
                continue
            seen_now.add(r.key)
            new_keys.append(r.key)
            new_times.append(r.time_left_s)
        if not new_keys:
            return
        if not self._initial_batch_done:
            # Sort initial batch by time-to-live ascending: P0 = most urgent.
            order = sorted(range(len(new_keys)), key=lambda i: new_times[i])
            new_keys = [new_keys[i] for i in order]
            self._initial_batch_done = True
        for key in new_keys:
            self._ride_ids[key] = self._next_ride_id
            self._next_ride_id += 1

    def _refresh_live_labels(self, w: WorldSnapshot) -> None:
        """Rebuild the RideKey → current-label map from live game/cab state.

        game_rides get label 'P{i}' (Pending); cab_rides get 'C{i}' (Carried).
        When a ride moves from game_state to taxi_state its label flips from
        P{i} to C{i} automatically on the next tick, with the same i.
        Called at the top of every step() so _label_for() always returns
        the freshest prefix.
        """
        live: dict[RideKey, str] = {}
        for r in w.game_rides:
            i = self._ride_ids.get(r.key)
            if i is not None:
                live[r.key] = f'P{i}'
        for r in w.cab_rides:
            i = self._ride_ids.get(r.key)
            if i is not None:
                live[r.key] = f'C{i}'
        self._live_labels = live

    def _label_for(self, idx: int) -> str:
        """Return the current display label for plan_seq entry at solver index idx.

        Tries the live label first (P/C prefix reflects current game state).
        Falls back to the replan-time label (plan_labels[idx]) if the ride
        has since left both game_state and taxi_state (e.g. it was completed
        and the game server stopped publishing it).
        """
        key = self.plan_keys.get(idx)
        if key is not None:
            live = self._live_labels.get(key)
            if live is not None:
                return live
        return self.plan_labels.get(idx, '')

    # -----------------------------------------------------------------------
    # Main step -- called every tick by brain.py
    # -----------------------------------------------------------------------

    def step(self, w: WorldSnapshot, ev: Events, logger=None) -> Action:
        """Decide what to do this tick. Returns one Action for brain.py to execute.

        The function runs top-to-bottom with early returns at each gate.
        Internally it's structured as:

          1. Bookkeeping (ride IDs, live labels)
          2. initialpose reset (if new pose received)
          3. Prerequisites gate (have pose? have map?)
          4. /ready one-shot (first IDLE tick with map)
          5. /picked_up advance (if scan arrived after current goal)
          6. Plan inputs (snap + hash; decide if replan needed)
          7. Replan (if inputs changed)
          8. Skip 'abandon' entries in plan
          9. DRIVING dedup / preempt gate
         10. Send goal (new leg)
        """
        cfg = self.cfg

        # Step 1 -- bookkeeping.
        # Register any new rides seen this tick and rebuild the live label map.
        # Done unconditionally so IDs are always assigned even if we return early.
        self.ensure_ride_ids(w.game_rides, w.cab_rides)
        self._refresh_live_labels(w)

        # Step 2 -- initialpose reset.
        # A new /initialpose means the user has re-calibrated the robot's
        # position in RViz. Wipe the plan and restart from IDLE so the brain
        # replans from the corrected position. Does NOT reset ride IDs.
        # Exception: when still in INIT the brain must wait for /loc_ready
        # before leaving INIT (handled in Step 2b below).
        if ev.new_initialpose:
            if self.fsm != 'INIT':
                self._set_fsm('IDLE', w.now_s)   # re-calibration mid-game
            self.plan_seq = None
            self.plan_key = None
            self.last_goal_pt = None
            if logger:
                logger.info('plan: cleared (new initialpose)')

        # Step 2b -- wait for localization to settle before leaving INIT.
        # /loc_ready is a one-shot latched Bool published by localize.py the
        # first time the mean scan-wall residual drops below loc_err_ready_m.
        if self.fsm == 'INIT':
            if not w.initialpose_received:
                return Action.noop()
            if not self._loc_ready:
                if logger:
                    logger.info('INIT: waiting for /loc_ready (localization settling)',
                                throttle_duration_sec=2.0)
                return Action.noop()
            self._set_fsm('IDLE', w.now_s)
            if logger:
                logger.info('INIT→IDLE: localization settled')

        # Step 2c -- force restrategize signal (from planner or other node).
        # Only acted on when DRIVING/DETECT -- if IDLE, there's no active goal
        # to blacklist and the solver will replan on the next tick anyway.
        if ev.force_restrategize is not None and self.fsm in ('DRIVING', 'DETECT'):
            reason, blacklist = ev.force_restrategize
            if logger:
                logger.info(
                    f'force_restrategize: {reason} (blacklist={blacklist})')
            self._force_restrategize(blacklist=blacklist, now_s=w.now_s,
                                     logger=logger, reason=reason)
            return Action.noop(log=f'restrategizing: {reason}')

        # Step 3 -- prerequisites gate.
        # Don't send any goals until the robot has a known position (initialpose)
        # and a map (PRM graph). Without these, any goal would be invalid.
        if not w.initialpose_received:
            if logger:
                logger.info('waiting for initialpose', throttle_duration_sec=2.0)
            return Action.noop()
        if not w.prm_adj:
            if logger:
                logger.info('waiting for PRM', throttle_duration_sec=2.0)
            return Action.noop(log='no PRM yet; cannot plan')

        # Step 4 -- /ready one-shot.
        # On the first IDLE tick after we have both pose and map, publish True
        # on /ready to signal the game server that this robot is operational.
        # The topic is TRANSIENT_LOCAL (latched) so late subscribers see it.
        # We gate on IDLE (not INIT) because INIT → IDLE only fires after step 2.
        if self.fsm == 'IDLE' and not self.ready_published:
            self.ready_published = True
            return Action.publish_ready(log='ready=True')

        # Step 5 -- DRIVING branch.
        # While DRIVING, the only thing we do is check for a /picked_up scan.
        # If one arrives after the current goal was dispatched, pop the completed
        # step and drop to IDLE. Either way, return immediately -- the IDLE
        # branch below only runs on ticks where we are already IDLE, ensuring
        # that _plan_inputs sees fresh game/taxi state (not the same-tick state
        # before the game server has published the updated taxi_state).
        if self.fsm == 'DRIVING':
            if (ev.last_pickup_t_s is not None
                    and ev.last_pickup_t_s > self.goal_sent_s):
                if self.plan_seq:
                    completed = self.plan_seq.popleft()
                    if logger:
                        logger.info(
                            f'/picked_up advance: completed {completed[0]} {completed[1]}; '
                            f'{len(self.plan_seq)} steps remaining')
                # Advance goal_sent_s to now so repeated scans of the same
                # marker (robot sitting in front of it) don't pop more steps.
                self.goal_sent_s = w.now_s
                self.last_goal_pt = None
                self._detect_recovery = None
                self._detect_recovery_sent_s = float('inf')
                self._set_fsm('IDLE', w.now_s)
            else:
                # No pickup scan this tick.  Check whether the robot has
                # arrived close enough to the goal node to start trying to
                # detect the ArUco marker.  This is only relevant for
                # pickup/dropoff steps (abandon steps have no physical goal).
                # The threshold detect_arrival_m (default 0.30 m) matches the
                # reliable camera detection range for the markers on the boxes.
                # When the threshold is crossed we transition to DETECT, which
                # starts the detection clock (fsm_since_s) from this tick.
                if (self.plan_seq
                        and self.plan_seq[0][0] in ('pickup', 'dropoff')):
                    node = self.plan_seq[0][2]
                    if (math.hypot(w.pose[0] - node[0], w.pose[1] - node[1])
                            < cfg.detect_arrival_m):
                        self._set_fsm('DETECT', w.now_s)
                        return Action.noop(log='arrived; entering DETECT')
                target = (f'{self.plan_seq[0][0]} @ '
                          f'({self.plan_seq[0][2][0]:.2f},{self.plan_seq[0][2][1]:.2f})'
                          if self.plan_seq else 'none')
                return Action.noop(log=f'DRIVING -> {target}')
            return Action.noop()

        # Step 5b -- DETECT branch.
        #
        # The robot has arrived within detect_arrival_m of the standoff node
        # for a pickup or dropoff.  The game requires an ArUco scan (/picked_up)
        # to register the event.  This branch runs a three-phase recovery loop:
        #
        #   Phase 0 -- dwell (None):
        #     Sit at the goal for detect_window_s seconds.  A /picked_up scan
        #     arriving in this phase (or in any phase) immediately completes
        #     the step, resets recovery, and transitions to IDLE.  This is the
        #     happy path: the marker is visible from the standoff position.
        #
        #   Phase 1 -- rotate left ('rot_left'):
        #     The dwell expired without a scan.  The marker might be slightly
        #     to the left of where the robot is facing.  We send a new goal at
        #     the same (x, y) but with heading = _last_goal_theta + detect_rot_deg.
        #     We stay at 'rot_left' until detect_rot_wait_s seconds have passed,
        #     giving autodrive time to execute the rotation and the camera time
        #     to scan the new angle.
        #
        #   Phase 2 -- rotate right ('rot_right'):
        #     Left sweep didn't find the marker.  Try the symmetric right sweep:
        #     heading = _last_goal_theta - detect_rot_deg.  Same wait.
        #
        #   Give-up:
        #     Both sweeps exhausted without a scan.  Call _give_up_current_ride()
        #     which blacklists the ride key and removes all remaining steps for
        #     this ride from plan_seq.  The blacklist persists across replans so
        #     the solver won't re-assign this ride.  Transition to IDLE so the
        #     next tick can plan for remaining rides.
        #
        # IMPORTANT: the /picked_up check is first, before the timeout checks,
        # so a late-arriving scan ALWAYS wins over any recovery action.  A scan
        # received during a rotation (while _detect_recovery != None) still
        # correctly advances the plan -- the recovery state is reset as part of
        # the successful pickup/dropoff path.
        #
        # The rotation goals re-use the goal node's (x, y).  Autodrive only
        # needs to spin in place; the robot stays at the standoff distance.
        if self.fsm == 'DETECT':
            # A /picked_up scan arriving at any point during DETECT (dwell or
            # rotation) completes the current step.  goal_sent_s is bumped to
            # now so repeated scans of the same marker can't pop a second step.
            if (ev.last_pickup_t_s is not None
                    and ev.last_pickup_t_s > self.goal_sent_s):
                if self.plan_seq:
                    completed = self.plan_seq.popleft()
                    if logger:
                        logger.info(
                            f'/picked_up (DETECT): completed {completed[0]} {completed[1]}; '
                            f'{len(self.plan_seq)} steps remaining')
                self.goal_sent_s = w.now_s
                self.last_goal_pt = None
                self._detect_recovery = None
                self._detect_recovery_sent_s = float('inf')
                self._set_fsm('IDLE', w.now_s)
                return Action.noop()

            # Guard: if plan_seq is empty or the current step is not a
            # pickup/dropoff (e.g. all steps were abandoned while DETECT was
            # active), fall back to IDLE immediately.
            if not self.plan_seq or self.plan_seq[0][0] not in ('pickup', 'dropoff'):
                self._set_fsm('IDLE', w.now_s)
                return Action.noop()

            node  = self.plan_seq[0][2]
            dwell = w.now_s - self.fsm_since_s  # seconds since DETECT was entered

            # Phase 0 → Phase 1 transition: dwell expired, start left rotation.
            if self._detect_recovery is None:
                if dwell > cfg.detect_window_s:
                    self._detect_recovery = 'rot_left'
                    self._detect_recovery_sent_s = w.now_s
                    theta = self._last_goal_theta + math.radians(cfg.detect_rot_deg)
                    return Action.send_goal(node[0], node[1], theta,
                                            log='DETECT: rotating left')

            # Phase 1 → Phase 2 transition: left wait elapsed, start right rotation.
            elif self._detect_recovery == 'rot_left':
                if w.now_s - self._detect_recovery_sent_s > cfg.detect_rot_wait_s:
                    self._detect_recovery = 'rot_right'
                    self._detect_recovery_sent_s = w.now_s
                    theta = self._last_goal_theta - math.radians(cfg.detect_rot_deg)
                    return Action.send_goal(node[0], node[1], theta,
                                            log='DETECT: rotating right')

            # Phase 2 → give-up: right wait elapsed, all recovery exhausted.
            elif self._detect_recovery == 'rot_right':
                if w.now_s - self._detect_recovery_sent_s > cfg.detect_rot_wait_s:
                    self._force_restrategize(blacklist=True, now_s=w.now_s,
                                             logger=logger, reason='detect_failed')
                    return Action.noop(log='DETECT: detection failed; gave up ride')

            # Still waiting (dwell/rotation pause). Log silenced, but MUST return
            # an Action -- never None (brain reads action.kind).
            return Action.noop()

        # Step 6 -- plan inputs.
        # Snap the robot and all ride endpoints to PRM nodes and compute a
        # cache key. If the key matches plan_key (same rides, same graph,
        # same replan period bin), no replan is needed -- use the cached plan.
        inputs = self._plan_inputs(w)
        if inputs is None:
            # No rides visible at all (both game_rides and cab_rides empty,
            # or snapping failed). Nothing to navigate to.
            return Action.noop(log='no rides')
        robot_snap, pending, carried, key = inputs

        # Snapshot the cached score BEFORE potentially replanning.
        # The preempt gate in step 9 compares new_score vs cached_score
        # to decide if a plan change is worth interrupting the current leg.
        cached_score = self.plan_score
        if key != self.plan_key:
            # Step 7 -- replan.
            # Inputs changed (new ride appeared, ride expired, PRM rebuilt,
            # or periodic replan period elapsed). Run the full solver.
            self._replan(robot_snap, pending, carried, key, w.prm_adj, w.other_robots, logger)
        new_score = self.plan_score

        # Guard: solver returned no sequence (shouldn't happen if inputs is
        # not None, but defend against edge cases like all rides unreachable).
        if not self.plan_seq:
            if logger:
                logger.info('plan_seq empty after replan -- no viable steps')
            return Action.noop()

        # Step 8 -- skip 'abandon' entries.
        # 'abandon' steps are synthetic instructions to eject a passenger
        # (give up the ride to free cab capacity). There's no physical
        # navigation needed -- just pop past them silently.
        while self.plan_seq and self.plan_seq[0][0] == 'abandon':
            abandoned = self.plan_seq.popleft()
            if logger:
                logger.info(f'plan: skipped abandon idx={abandoned[1]}; '
                            f'{len(self.plan_seq)} steps remaining')
        if not self.plan_seq:
            if logger:
                logger.info('plan_seq empty after skipping abandons')
            return Action.noop()

        kind, idx, node = self.plan_seq[0]

        # Step 9 -- DRIVING dedup / preempt gate.
        # Only applies when we're already navigating to a goal. If IDLE,
        # skip straight to "send goal" below.
        if self.fsm == 'DRIVING':
            if self.last_goal_pt is not None:
                lx, ly = self.last_goal_pt
                tol = cfg.goal_dedup_tol_m
                if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
                    # The plan's current step is the same node we already sent.
                    # Don't republish -- the planner is already navigating there.
                    return Action.noop(log='same target; continue')

            # Preempt check: should we abandon the current leg for a new goal?
            # We preempt if EITHER:
            #   - the old goal no longer exists in the new plan (ride expired
            #     or was claimed by someone else), OR
            #   - the new plan is significantly better (new_score - cached_score
            #     >= preempt_min_gain, default 1.0 pts).
            # Without this gate, a new ride appearing would cause the robot to
            # immediately abandon its current leg for a marginally better one,
            # causing thrashing.
            old_goal_in_new_plan = False
            if self.last_goal_pt is not None:
                lx, ly = self.last_goal_pt
                tol = cfg.goal_dedup_tol_m
                for (kj, _ij, nj) in self.plan_seq:
                    if kj in ('pickup', 'dropoff') \
                            and abs(nj[0] - lx) < tol \
                            and abs(nj[1] - ly) < tol:
                        old_goal_in_new_plan = True
                        break
            if old_goal_in_new_plan \
                    and (new_score - cached_score) < cfg.preempt_min_gain:
                return Action.noop(log='preempt blocked; under min_gain')

        # Step 10 -- send goal.
        # Compute the goal orientation so the robot faces the actual passenger
        # location (not the PRM node, which is nearby but not exact). The
        # robot's camera needs to point at the ArUco marker for detection.
        # theta = angle from the PRM node toward the true passenger location.
        true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                   else self.true_dropoffs[idx] if kind == 'dropoff'
                   else None)
        theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
                 if true_pt is not None else 0.0)

        # Record state for the next tick's dedup + pickup-gate checks.
        self.last_goal_pt = node
        self.goal_sent_s  = w.now_s   # used by /picked_up gate in step 5
        self._last_goal_theta = theta
        self._detect_recovery = None
        self._detect_recovery_sent_s = float('inf')
        self._set_fsm('DRIVING', w.now_s)
        label = self._label_for(idx) or f'#{idx}'
        return Action.send_goal(
            node[0], node[1], theta,
            log=f'{kind} {label} @ ({node[0]:.2f}, {node[1]:.2f}) '
                f'theta={math.degrees(theta):.0f}deg '
                f'({len(self.plan_seq)} steps remaining)')

    # -----------------------------------------------------------------------
    # Replan orchestration
    # -----------------------------------------------------------------------

    def _plan_inputs(self, w: WorldSnapshot):
        """Snap ride endpoints to PRM and compute the replan cache key.

        Returns (robot_snap, pending, carried, key) or None if there are
        no rides to navigate to (or snapping fails).

        Each entry in pending / carried is an 8-tuple:
          (label, pickup_snap, dropoff_snap, pickup_true, dropoff_true,
           ride_key, price, time_left_s)

        The cache key intentionally excludes the robot's current snap
        position. Replanning on every robot movement would be very
        expensive and unnecessary -- the solver's route is still optimal
        from wherever the robot currently is (it will just drive there
        from its current position rather than the snapped start).

        Key components:
          - (pickup_snap, dropoff_snap) for each carried ride
          - (pickup_snap, dropoff_snap) for each pending ride
          - len(prm_adj): forces replan when the PRM graph is rebuilt
          - period_bin: int(now_s // replan_period_s) forces a periodic
            replan every replan_period_s seconds (default 5s) to allow
            the solver to account for the robot's actual current position
            and any rides approaching expiry.
        """
        robot_snap = _snap_to_prm(w.pose, w.prm_nodes)
        if robot_snap is None:
            return None

        # Carried: passengers already in the cab (from taxi_state).
        # These will be passed to the solver as in_cab_init, meaning the
        # solver starts with them already picked up and plans their dropoffs.
        # Blacklisted rides are excluded even when carried -- this is a rare
        # edge case (robot picked up a passenger but failed the dropoff scan),
        # but excluding them prevents the solver from endlessly replanning a
        # step the robot cannot complete.
        carried_keys: set[RideKey] = set()
        carried = []
        for r in w.cab_rides:
            if r.key in self._blacklisted_rides:
                continue
            # Use standoff map first, then nearest-neighbor snap as fallback.
            pu = _snap_ride_pt(r.start_point, w.standoff_map, w.prm_nodes)
            do = _snap_ride_pt(r.end_point,   w.standoff_map, w.prm_nodes)
            if pu is None or do is None:
                continue
            i = self._ride_ids.get(r.key, -1)
            carried.append(
                (f'C{i}', pu, do, r.start_point, r.end_point, r.key,
                 float(r.price), float(r.time_left_s)))
            carried_keys.add(r.key)

        # Pending: rides available for pickup (from game_state).
        # Skip rides already in the cab (carried_keys dedup) and blacklisted
        # rides (detection gave up on them; solver must not re-plan for them).
        pending = []
        for r in w.game_rides:
            if r.key in carried_keys or r.key in self._blacklisted_rides:
                continue
            pu = _snap_ride_pt(r.start_point, w.standoff_map, w.prm_nodes)
            do = _snap_ride_pt(r.end_point,   w.standoff_map, w.prm_nodes)
            if pu is None or do is None:
                continue
            i = self._ride_ids.get(r.key, -1)
            pending.append(
                (f'P{i}', pu, do, r.start_point, r.end_point, r.key,
                 float(r.price), float(r.time_left_s)))

        if not carried and not pending:
            return None

        # Cache key: hash of the snapped ride endpoints + graph size + time bin.
        period_bin = int(w.now_s // self.cfg.replan_period_s)
        key = (
            tuple((p[1], p[2]) for p in carried),
            tuple((p[1], p[2]) for p in pending),
            len(w.prm_adj),
            period_bin,
        )
        return robot_snap, pending, carried, key

    def update_blocked_points(
        self,
        other_robots: list[tuple[float, float]],
        now: float,
        adj: dict[Node, list[tuple[Node, float]]] | None = None,
    ) -> None:
        """Mark pickup/dropoff points as blocked when an enemy is within radius.

        Called from brain.py cb_detections on every scan so blocking is tracked
        continuously, not just at replan boundaries.

        If adj is provided, a robot must also satisfy the A* path distance
        threshold (same radius) in addition to the euclidean pre-filter.
        """
        radius = self.cfg.point_blocked_radius_m
        for pt in self._point_blocked_at:
            for rx, ry in other_robots:
                if math.hypot(pt[0] - rx, pt[1] - ry) >= radius:
                    continue
                if adj is not None:
                    robot_node = min(adj, key=lambda n: math.hypot(n[0] - rx, n[1] - ry))
                    pt_node = min(adj, key=lambda n: math.hypot(n[0] - pt[0], n[1] - pt[1]))
                    if _astar(robot_node, pt_node, adj, math.inf) >= radius:
                        continue
                self._point_blocked_at[pt] = now
                break

    def free_factor_for(self, pt: tuple[float, float]) -> float:
        """Return occupancy probability [0,1] for a known pickup/dropoff point.

        0 = just blocked, exponentially recovers toward 1 over time.
        """
        t_last = self._point_blocked_at.get(pt)
        if t_last is None:
            return 1.0
        dt = time.monotonic() - t_last
        return 1.0 - math.exp(-self.cfg.point_recovery_rate_per_s * dt)

    def _replan(self, robot_snap, pending, carried, key, adj, other_robots, logger=None) -> None:
        """Run the route solver and cache its output.

        Called whenever plan_key != the current key (inputs changed).

        Layout of all_rides = carried + pending:
          Indices [0 .. len(carried)-1] are carried passengers.
          Indices [len(carried) .. N-1] are pending passengers.
          in_cab_init = frozenset(range(len(carried))) tells the solver
          which indices to treat as already loaded.

        After this call:
          plan_seq    -- new route sequence from the solver
          plan_score  -- predicted score
          plan_key    -- the key that produced this plan
          plan_cursor -- ALWAYS reset to 1 (skip 'start' entry)
          plan_labels / plan_keys -- label lookups for this plan
          true_pickups / true_dropoffs -- raw map coords indexed by solver idx
        """
        # carried comes first so that index i in [0..len(carried)-1]
        # maps to in_cab_init's set of integers.
        all_rides = carried + pending
        pickups   = [r[1] for r in all_rides]   # snapped pickup nodes
        dropoffs  = [r[2] for r in all_rides]   # snapped dropoff nodes
        prices    = [r[6] for r in all_rides]
        time_left = [r[7] for r in all_rides]
        # true_pickups: raw (unsnapped) pickup locations for computing enemy proximity
        true_pu_pts = [r[3] for r in all_rides]
        true_do_pts = [r[4] for r in all_rides]
        # p_other: probability another robot claims ride i before us.
        # Computed from proximity of pickup point to detected enemy robots.
        p_other   = [self._compute_enemy_probability(pt, other_robots)
                     for pt in true_pu_pts]
        labels    = {i: r[0] for i, r in enumerate(all_rides)}
        ride_keys = {i: r[5] for i, r in enumerate(all_rides)}

        # Store raw (unsnapped) endpoints so step() can aim the camera correctly.
        self.true_pickups  = true_pu_pts
        self.true_dropoffs = true_do_pts
        for pt in true_pu_pts + true_do_pts:
            self._point_blocked_at.setdefault(pt, -math.inf)

        ff_pickup  = [self.free_factor_for(pt) for pt in true_pu_pts]
        ff_dropoff = [self.free_factor_for(pt) for pt in true_do_pts]

        # All-pairs distance matrix over key nodes only (robot + pickups + dropoffs).
        key_nodes = [robot_snap, *pickups, *dropoffs]
        dist = _compute_dist_matrix(key_nodes, adj, self.cfg.unreachable_cost)

        # in_cab_init: frozenset of indices that are carried passengers.
        # The solver starts these passengers as already in the cab.
        in_cab_init = frozenset(range(len(carried)))

        n_rides = len(all_rides)
        use_beam = n_rides > self.cfg.exact_solver_max_rides
        solver_name = 'beam' if use_beam else 'exact'
        if logger:
            logger.info(
                f'plan: solving {n_rides} ride(s) '
                f'via {solver_name} solver '
                f'(threshold={self.cfg.exact_solver_max_rides}) '
                f'from robot_snap={robot_snap}')

        solver = _solve_beam if use_beam else _solve_maxscore
        best_score, best_seq = solver(
            dist, pickups, dropoffs, prices, time_left, p_other,
            ff_pickup, ff_dropoff,
            in_cab_init=in_cab_init,
            robot_start=robot_snap,
            capacity=self.cfg.capacity,
            cfg=self.cfg,
        )

        # --- fallback diagnostic ---
        # Empty cab + score 0 == the solver found no scoreable plan and the
        # fallback fired (no pending ride passed round_trip <= time_left).
        # Per ride: UNREACH(p/d) = that leg hit unreachable_cost (PRM gap,
        # cause 1); rt=Xs = finite round-trip > time_left (overestimate,
        # cause 2). tl = time_left for reference.
        if logger and not carried and best_score <= 0.0 and pending:
            uc    = self.cfg.unreachable_cost
            speed = self.cfg.effective_speed_mps
            parts = []
            for i in range(len(carried), n_rides):
                d_pick = dist[robot_snap][pickups[i]]
                d_trip = dist[pickups[i]][dropoffs[i]]
                if d_pick >= uc or d_trip >= uc:
                    tag = f"UNREACH({'p' if d_pick >= uc else ''}"\
                          f"{'d' if d_trip >= uc else ''})"
                else:
                    tag = f'rt={(d_pick + d_trip) / speed:.1f}s'
                parts.append(f'{labels.get(i, i)} {tag} tl={time_left[i]:.0f}s')
            logger.info('fallback DIAG: ' + ' | '.join(parts))

        # Drop the synthetic ('start', -1, robot_snap) entry; plan_seq[0] is
        # always the current step to execute.
        self.plan_seq    = deque(best_seq[1:])
        self.plan_score  = best_score
        self.plan_key    = key
        self.plan_labels = labels
        self.plan_keys   = ride_keys
        if logger:
            steps = ', '.join(f'{k} {labels.get(i, i)}' for k, i, _ in self.plan_seq)
            logger.info(f'plan: replanned score={best_score:.2f} '
                        f'steps=[{steps}]')

    def _compute_enemy_probability(self, pickup_pt: tuple[float, float],
                                     other_robots: list[tuple[float, float]]) -> float:
        """Compute probability that an enemy robot claims this ride.

        Based on proximity of the pickup point to detected enemy robots.
        Uses a distance-normalized model: p = min_dist / (min_dist + threshold).
        This gives:
          - At distance 0: p = 0.0 (enemy at pickup, we can't win)
          - At threshold distance: p = 0.5 (even odds)
          - At large distance: p → 0.0 (low competition)

        Returns a value in [0.0, 1.0] representing the probability that
        an enemy robot will claim this ride before us.
        """
        if not other_robots:
            return 0.0

        # Find minimum distance from pickup to any enemy robot
        min_dist = float('inf')
        for robot_x, robot_y in other_robots:
            dist = ((pickup_pt[0] - robot_x) ** 2 +
                    (pickup_pt[1] - robot_y) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist

        # Use threshold from config; default to 5.0 m
        threshold = self.cfg.robot_enemy_proximity_threshold_m
        # p = min_dist / (min_dist + threshold)
        return min_dist / (min_dist + threshold)

    # -----------------------------------------------------------------------
    # Telemetry helpers (data for /brain/status → dashboard)
    # -----------------------------------------------------------------------

    def label_for_key(self, key: RideKey, prefix: str) -> str:
        """Build a stable '{prefix}{i}' label for a ride by its RideKey.

        Used by brain.py when building parallel label arrays for the
        dashboard's ride tables. Returns '' if the key was never registered
        (shouldn't happen if ensure_ride_ids ran first).
        """
        i = self._ride_ids.get(key)
        return f'{prefix}{i}' if i is not None else ''

    def telemetry(self, game_rides: list[Ride] | None = None,
                  cab_rides:  list[Ride] | None = None) -> dict:
        """Build the logic-owned portion of the /brain/status JSON payload.

        Called every tick by brain.py._publish_telemetry() regardless of
        whether step() ran (gated by play_game / prerequisites). The
        dashboard should always get fresh data.

        Optional game/cab lists enable per-ride stable-label arrays that
        the dashboard uses to annotate its ride tables with P{i}/C{i} labels
        parallel to the raw ride lists in /game_state and /taxi_state.
        """
        now_ns = int(self.fsm_since_s * 1e9)
        ride_labels = None
        if game_rides is not None or cab_rides is not None:
            ride_labels = {
                'game': [self.label_for_key(r.key, 'P') for r in (game_rides or [])],
                'cab':  [self.label_for_key(r.key, 'C') for r in (cab_rides  or [])],
            }
        if self.plan_seq is None:
            plan_status = 'waiting'
        elif not self.plan_seq:
            plan_status = 'done'
        else:
            plan_status = 'ok'
        restrat = None
        if self._last_restrategize is not None:
            rs_reason, rs_t = self._last_restrategize
            restrat = {'reason': rs_reason, 'age_s': time.monotonic() - rs_t}
        return {
            'leg_state':          self.fsm.lower(),   # 'init' | 'idle' | 'driving'
            'leg_state_since_ns': now_ns,
            'current_target':     self._build_current_target(),
            'plan':               self._build_plan_dict(),
            'plan_status':        plan_status,
            'graph':              {'prm_nodes': 0, 'prm_edges': 0},  # brain.py overwrites
            'ride_labels':        ride_labels,
            'restrategize':       restrat,
        }

    def _build_current_target(self) -> dict | None:
        """Return a dict describing the current plan step for the dashboard.

        Returns None if there is no active plan or the front step is a
        synthetic 'abandon' entry (no physical location to show).
        """
        if not self.plan_seq:
            return None
        kind, idx, node = self.plan_seq[0]
        if kind == 'abandon':
            return None
        true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                   else self.true_dropoffs[idx] if kind == 'dropoff'
                   else None)
        theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
                 if true_pt is not None else 0.0)
        return {
            'kind':      kind,
            'label':     self._label_for(idx) if idx >= 0 else '',
            'x':         float(node[0]),
            'y':         float(node[1]),
            'theta_deg': math.degrees(theta),
        }

    def _build_plan_dict(self) -> dict | None:
        """Return the remaining plan steps as a JSON-serialisable dict.

        plan_seq is already stripped of the 'start' entry and completed steps,
        so seq[0] is the current step. score is None if not finite (avoids
        JSON allow_nan issues). 'abandon' entries are omitted from the output.
        """
        if self.plan_seq is None:
            return None
        seq_out = []
        for (kind, idx, node) in self.plan_seq:
            if kind == 'abandon':
                continue
            seq_out.append({
                'kind':  kind,
                'label': self._label_for(idx) if idx >= 0 else '',
                'x':     float(node[0]),
                'y':     float(node[1]),
            })
        # isfinite guard: plan_score starts as -inf; JSON encoder chokes on that
        # when allow_nan=False (which we use for strict dashboard compatibility).
        score = float(self.plan_score) if math.isfinite(self.plan_score) else None
        return {'score': score, 'seq': seq_out}


# ---------------------------------------------------------------------------
# Wire payload assembly (pure, no ROS)
# ---------------------------------------------------------------------------

def build_wire_payload(logic_tel: dict, brain_state: dict, now_ns: int) -> dict:
    """Assemble the complete /brain/status JSON payload.

    Merges logic.telemetry() output (plan, FSM state, labels) with
    brain-side state (game telemetry, recent pickup history, PRM counts)
    and a wall-clock timestamp. Pure function; no ROS.

    brain_state keys expected:
      play_game            bool  -- config flag; False = brain inactive
      initialpose_received bool  -- True after first /initialpose
      goal_sent_s          float -- when the last planner goal was dispatched
      game                 dict  -- score, time_left, rides_remaining, cab labels
      recent_pickups       list  -- last N /picked_up events with age and flag
      prm_node_count       int   -- current PRM node count
      prm_edge_count       int   -- current PRM edge count (undirected)
    """
    # goal_sent_age_s: how long ago we sent the current goal. None if we
    # haven't sent any goal yet (goal_sent_s starts at inf).
    goal_sent_age_s = (None if not math.isfinite(brain_state['goal_sent_s'])
                       else max(0.0, now_ns * 1e-9 - brain_state['goal_sent_s']))
    payload = dict(logic_tel)  # starts with leg_state, current_target, plan, graph
    payload['t_ns']                 = now_ns
    payload['play_game']            = bool(brain_state['play_game'])
    payload['initialpose_received'] = bool(brain_state['initialpose_received'])
    payload['goal_sent_age_s']      = goal_sent_age_s
    payload['game']                 = brain_state['game']
    payload['recent_pickups']       = brain_state['recent_pickups']
    # Overwrite the stub 'graph' dict from logic.telemetry() with real counts.
    payload['graph']                = {'prm_nodes': brain_state['prm_node_count'],
                                       'prm_edges': brain_state['prm_edge_count']}
    return payload
