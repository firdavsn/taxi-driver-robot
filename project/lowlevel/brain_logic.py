"""
brain_logic.py

Pure-python strategy core: leg FSM, PRM route solver, wire-payload builder.
ROS-free; brain.py is a thin shell that converts msgs → WorldSnapshot/Events,
calls BrainLogic.step(), and executes the returned Action.

See docs/brain-logic-overview.md for architecture, FSM states, and plan-seq format.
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


# Node: (x, y) map-frame coordinate snapped to PRM.
# RideKey: (sx, sy, ex, ey) -- same endpoints → same ride identity.
Node    = tuple[float, float]
RideKey = tuple[float, float, float, float]


@dataclass(frozen=True)
class Ride:
    # Frozen for hashing. key stable across republishes; time_left_s used by solver.
    key:         RideKey
    start_point: tuple[float, float]
    end_point:   tuple[float, float]
    price:       float = 0.0
    time_left_s: float = float('inf')


@dataclass
class WorldSnapshot:
    """Per-tick world view passed to BrainLogic.step() by brain.py.

    now_s: wall-clock seconds (NOT a msg stamp); used for period_bin replan gating.
    standoff_map: raw ride pt → standoff PRM node inserted by plan.py (~25 cm
        off wall); _snap_ride_pt() prefers this over nearest-neighbor snap.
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
    other_robots:         list[tuple[float, float]] = field(default_factory=list)  # (x, y) enemy bot positions


@dataclass
class Events:
    """Edge-triggered inputs consumed by exactly one step() call (not re-fired if ignored).

    last_pickup_t_s/_id: /picked_up ArUco scan -- telemetry only (dashboard ring
        buffer). Plan advance keys off taxi_state transitions, not these (a scan can
        fire on the wrong/no ride). See _step_completed_by_taxi.
    """
    new_initialpose:    bool                    = False
    last_pickup_t_s:    float | None            = None
    last_pickup_id:     int | None              = None
    force_restrategize: tuple[str, bool] | None = None  # (reason, blacklist)


@dataclass
class Action:
    """Return value of BrainLogic.step(): what brain.py should do this tick.

    kind: 'noop' | 'send_goal' | 'publish_ready'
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
    """Convert duck-typed game_msgs/Ride → Ride. age_s subtracted from time_left for freshness."""
    sx, sy = r.start_point.x, r.start_point.y
    ex, ey = r.end_point.x,   r.end_point.y
    tl     = r.ride_time_left
    # Signed (NOT clamped): a carried ride past its deadline reports negative time
    # left so the solver sees how much late-dropoff grace remains. ROS canonical
    # negative Duration recovers correctly via sec + nanosec*1e-9.
    time_left_s = float(tl.sec) + float(tl.nanosec) * 1e-9 - age_s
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
    """Nearest-neighbor snap to PRM; None if graph empty. O(N) -- fine for ~200 nodes."""
    if not prm_nodes:
        return None
    x, y = pt
    return min(prm_nodes, key=lambda n: (n[0] - x) ** 2 + (n[1] - y) ** 2)


def _snap_ride_pt(pt: tuple[float, float],
                  standoff_map: dict,
                  prm_nodes: list[Node]) -> Node | None:
    """Snap raw ride coord to PRM: standoff_map first, nearest-neighbor fallback.

    Standoff node verified still in prm_nodes -- PRM rebuilds drop old nodes.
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
    """A* shortest-path cost on PRM; returns unreachable_cost if no path exists."""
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
    """All-pairs A* matrix for key_nodes only (robot + pickup/dropoff nodes).

    N*(N-1)/2 A* runs; ~45 for 10 key nodes -- fast enough for synchronous tick().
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
    """B&B DFS minimizing total travel distance. Superseded by _solve_maxscore; kept for tests."""
    n_passengers = len(pickups)
    best_dist = float('inf')
    best_seq = None
    memo: dict = {}

    def dfs(node, load, picked, dropped, cost, seq):
        nonlocal best_dist, best_seq
        if cost >= best_dist:
            return
        if len(dropped) == n_passengers:
            if cost < best_dist:
                best_dist = cost
                best_seq = list(seq)
            return
        state = (node, frozenset(picked), frozenset(dropped))
        if state in memo and memo[state] <= cost:
            return
        memo[state] = cost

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
    """Score-maximizing B&B DFS. See docs/brain-maxscore-solver.md for reward model + pruning."""
    n        = len(pickups)
    gamma    = cfg.gamma_per_s          # e.g. 0.98 per second
    pu_w     = cfg.pickup_bonus_frac    # e.g. 0.5 (50% of price at pickup)
    speed    = cfg.effective_speed_mps  # e.g. 0.3 m/s (used to convert dist→time)
    grace    = cfg.grace_time_s         # late-dropoff window past deadline [s]

    def tt(a: Node, b: Node) -> float:
        return dist[a][b] / speed

    def ride_value(i: int, t_drop: float) -> float:
        # Realized price for delivering ride i at elapsed t_drop: full / floored-half / gone.
        if t_drop <= time_left[i]:           return prices[i]
        if t_drop <= time_left[i] + grace:   return math.floor(prices[i] * cfg.late_score_frac)
        return 0.0

    def race_factor(i: int) -> float:
        # 1.0 for already-carried (certain); else discounted by competitor-steal probability.
        return 1.0 if i in in_cab_init else (1.0 - p_other[i])

    def seats_free(in_cab: frozenset[int]) -> int:
        return capacity - len(in_cab)

    memo: dict[tuple, list[tuple[float, float]]] = {}
    best_score:   float = float('-inf')
    best_elapsed: float = float('inf')
    best_seq:     list | None = None

    def dfs(loc, in_cab, completed, abandoned, elapsed, score, seq) -> None:
        nonlocal best_score, best_elapsed, best_seq

        # ---- viable sets ----
        # pending_viable: must pick up before the deadline AND drop off before the
        # grace window closes (a late dropoff still earns floored-half, see ride_value).
        pending_viable = [
            i for i in range(n)
            if i not in in_cab and i not in completed and i not in abandoned
            and elapsed + tt(loc, pickups[i]) <= time_left[i]
            and elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                <= time_left[i] + grace
        ]
        cab_dropoff_viable = list(in_cab)

        # ---- upper-bound pruning ----
        # Optimistic: all viable pending rides yield both rewards instantly.
        disc = gamma ** elapsed
        ub = score \
           + sum((race_factor(i) * ff_pickup[i] * pu_w + ff_dropoff[i]) * prices[i] * disc
                 for i in pending_viable) \
           + sum(ff_dropoff[i] * prices[i] * disc
                 for i in cab_dropoff_viable)
        # strict < so equal-bound branches can still refine via elapsed tiebreak
        if ub < best_score:
            return

        # ---- Pareto memo ----
        state = (loc, in_cab, completed, abandoned)
        frontier = memo.get(state, [])
        if any(e2 <= elapsed and s2 >= score for (e2, s2) in frontier):
            return
        memo[state] = [
            (e2, s2) for (e2, s2) in frontier
            if not (elapsed <= e2 and score >= s2)
        ] + [(elapsed, score)]

        # ---- update global best: score primary, elapsed secondary ----
        if score > best_score or (score == best_score and elapsed < best_elapsed):
            best_score   = score
            best_elapsed = elapsed
            best_seq     = list(seq)

        sf = seats_free(in_cab)

        # ---- branch 1: pickup ----
        if sf > 0:
            for i in pending_viable:
                ne  = elapsed + tt(loc, pickups[i])
                rwd = race_factor(i) * ff_pickup[i] * pu_w * prices[i] * (gamma ** ne)
                seq.append(('pickup', i, pickups[i]))
                dfs(pickups[i], in_cab | {i}, completed, abandoned,
                    ne, score + rwd, seq)
                seq.pop()

        # ---- branch 2: dropoff ----
        # _gamma_cap: prevents γ^ne underflow to 0.0 for unreachable nodes (cost=1e6),
        # which would silently drop carried passengers from the plan on sparse PRMs.
        _gamma_cap = 1000.0
        for i in cab_dropoff_viable:
            ne  = elapsed + tt(loc, dropoffs[i])
            rwd = ff_dropoff[i] * ride_value(i, ne) * (gamma ** min(ne, _gamma_cap))
            seq.append(('dropoff', i, dropoffs[i]))
            dfs(dropoffs[i], in_cab - {i}, completed | {i}, abandoned,
                ne, score + rwd, seq)
            seq.pop()

        # ---- branch 3: abandon ----
        # Eject w/o scoring. No travel cost. Frees capacity for higher-value pending ride.
        for i in in_cab:
            seq.append(('abandon', i, loc))
            dfs(loc, in_cab - {i}, completed, abandoned | {i},
                elapsed, score, seq)
            seq.pop()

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
    """If best_seq is only 'start', force greedy fallback: dropoff carried or pickup pending."""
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
    """Beam search fallback for n > cfg.exact_solver_max_rides. See docs/brain-maxscore-solver.md."""
    n         = len(pickups)
    gamma     = cfg.gamma_per_s
    pu_w      = cfg.pickup_bonus_frac
    speed     = cfg.effective_speed_mps
    bw        = cfg.heuristic_beam_width
    grace     = cfg.grace_time_s
    _gamma_cap = 1000.0

    def tt(a, b):
        return dist[a][b] / speed

    def ride_value(i, t_drop):
        # Realized price for delivering ride i at elapsed t_drop: full / floored-half / gone.
        if t_drop <= time_left[i]:           return prices[i]
        if t_drop <= time_left[i] + grace:   return math.floor(prices[i] * cfg.late_score_frac)
        return 0.0

    def race_factor(i):
        return 1.0 if i in in_cab_init else (1.0 - p_other[i])

    def upper_bound(loc, in_cab, completed, abandoned, elapsed, score):
        disc = gamma ** elapsed
        pending_viable = [
            i for i in range(n)
            if i not in in_cab and i not in completed and i not in abandoned
            and elapsed + tt(loc, pickups[i]) <= time_left[i]
            and elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                <= time_left[i] + grace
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
                    # pick up before deadline AND drop off before grace window closes
                    if (elapsed + tt(loc, pickups[i]) > time_left[i]
                            or elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                            > time_left[i] + grace):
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
                rwd = ff_dropoff[i] * ride_value(i, ne) * (gamma ** min(ne, _gamma_cap))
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

        if not children:
            break

        # rank by score + upper bound; keep top bw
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
    """Leg FSM + route solver + plan cache. Pure python; no ROS.

    Persistent state: fsm, plan_seq/key/score, goal_sent_s, true_pickups/dropoffs, _ride_ids.
    """

    def __init__(self, cfg: BrainLogicConfig):
        self.cfg = cfg

        # ---- FSM ----
        # INIT → IDLE: after /initialpose + /loc_ready.
        # IDLE → DRIVING: goal sent. DRIVING → IDLE: /picked_up scan after goal_sent_s.
        # any → IDLE: new /initialpose resets plan.
        self.fsm: str = 'INIT'
        self.fsm_since_s: float = 0.0
        self._loc_ready: bool = False

        # ---- plan cache ----
        # plan_seq[0] = current step; popleft()ed on completion. None = no plan yet.
        # plan_key: hash of solver inputs; mismatch triggers _replan().
        self.plan_seq:   deque[tuple[str, int, Node]] | None = None
        self.plan_score: float = float('-inf')
        self.plan_key:   tuple | None = None

        # ---- label lookups ----
        # plan_labels: fallback when ride leaves game/cab state after replan.
        # _live_labels: rebuilt each tick; P{i} for game_rides, C{i} for cab_rides.
        self.plan_labels: dict[int, str] = {}
        self.plan_keys:   dict[int, RideKey] = {}
        self._live_labels: dict[RideKey, str] = {}

        # ---- stable ride IDs ----
        # Permanent: P{i} → C{i} when ride moves game→cab; survives initialpose resets.
        # First batch sorted by time_left_s asc so P0 = most urgent.
        self._ride_ids: dict[RideKey, int] = {}
        self._next_ride_id: int = 0
        self._initial_batch_done: bool = False

        # true_pickups/dropoffs: raw (unsnapped) coords for goal theta computation
        # so robot faces actual passenger / ArUco marker from the PRM node.
        self.true_pickups:  list[tuple[float, float]] = []
        self.true_dropoffs: list[tuple[float, float]] = []

        # (x,y) → monotonic time of last enemy detection within point_blocked_radius_m.
        # Initialized to -inf (→ free_factor=1.0). Never removed; tracks completed locs.
        self._point_blocked_at: dict[tuple[float, float], float] = {}

        self.last_goal_pt:  Node | None = None  # dedup: avoids republishing same goal

        # Cab ride-keys seen last tick. Diff vs current cab drives plan advance:
        # pickup done => key appears; dropoff done => key disappears (authoritative
        # vs /picked_up ArUco scans, which can fire on the wrong/no ride).
        self._prev_cab_keys: set[RideKey] = set()

        # goal_sent_s: PUBLIC (brain.py reads). Guards /picked_up advance against
        # stale scans from previous leg (only advance if scan_t > goal_sent_s).
        self.goal_sent_s:   float = float('inf')

        self.ready_published: bool = False  # /ready is one-shot latched

        # _last_goal_theta: cached for DETECT recovery to rotate ±detect_rot_deg
        # relative to original approach angle without re-deriving each tick.
        self._last_goal_theta: float = 0.0

        # _detect_recovery: None=dwell, 'rot_left', 'rot_right'. See docs/brain-detect-recovery.md.
        self._detect_recovery: str | None = None
        self._detect_recovery_sent_s: float = float('inf')

        # Never cleared; dashboard reads age_s since last event.
        self._last_restrategize: tuple[str, float] | None = None
        self._last_periodic_restrategize_s: float = 0.0

        # Rides sidelined after give-up / goal_unreachable. key -> now_s expiry;
        # excluded only while now_s < expiry (cfg.blacklist_cooldown_s window), then
        # retried -- transient backoff, not a permanent ban (would poison the fixed
        # stop-pair set forever). See _is_blacklisted.
        self._blacklisted_rides: dict[RideKey, float] = {}

        # Soft per-tick exclusion radius for enemy-near rides (unlike blacklisting).
        self._robot_proximity_m: float = cfg.robot_exclusion_radius_m

    def set_loc_ready(self) -> None:
        """Called by brain.py when /loc_ready arrives from the localizer."""
        self._loc_ready = True

    def _set_fsm(self, new_state: str, now_s: float) -> None:
        """Idempotent FSM transition; no-op if already in new_state (preserves fsm_since_s)."""
        if new_state == self.fsm:
            return
        self.fsm = new_state
        self.fsm_since_s = now_s

    def _force_restrategize(self, blacklist: bool, now_s: float,
                            logger=None, reason: str = '') -> None:
        """Cooldown current ride (if blacklist=True) and force replan → IDLE next tick."""
        if blacklist and self.plan_seq:
            _, idx, _ = self.plan_seq[0]
            ride_key = self.plan_keys.get(idx)
            if ride_key is not None:
                cooldown = self.cfg.blacklist_cooldown_s
                self._blacklisted_rides[ride_key] = now_s + cooldown
                if logger:
                    logger.info(
                        f'blacklisted ride {self._label_for(idx)} '
                        f'(key={ride_key}, {cooldown:.0f}s cooldown)')
            self.plan_seq = deque(s for s in self.plan_seq if s[1] != idx)
        self.last_goal_pt = None
        self._detect_recovery = None
        self._detect_recovery_sent_s = float('inf')
        self.plan_key = None
        self._last_restrategize = (reason, time.monotonic())
        self._set_fsm('IDLE', now_s)

    def _is_blacklisted(self, key: RideKey, now_s: float) -> bool:
        """True if key still within its blacklist cooldown; prunes expired keys."""
        exp = self._blacklisted_rides.get(key)
        if exp is None:
            return False
        if now_s >= exp:
            self._blacklisted_rides.pop(key, None)
            return False
        return True

    def ensure_ride_ids(self, game_rides: list[Ride],
                        cab_rides:  list[Ride]) -> None:
        """Assign stable int IDs to new rides. Idempotent; safe every tick.

        First batch sorted by time_left_s asc (P0 = most urgent). Subsequent arrivals in order.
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
            order = sorted(range(len(new_keys)), key=lambda i: new_times[i])
            new_keys = [new_keys[i] for i in order]
            self._initial_batch_done = True
        for key in new_keys:
            self._ride_ids[key] = self._next_ride_id
            self._next_ride_id += 1

    def _refresh_live_labels(self, w: WorldSnapshot) -> None:
        """Rebuild RideKey → P{i}/C{i} label map from live game/cab state."""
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
        """Live P/C label for solver idx; falls back to replan-time label if ride left game/cab."""
        key = self.plan_keys.get(idx)
        if key is not None:
            live = self._live_labels.get(key)
            if live is not None:
                return live
        return self.plan_labels.get(idx, '')

    def _step_completed_by_taxi(self, kind: str, idx: int,
                                prev_cab_keys: set, cur_cab_keys: set) -> bool:
        """Front step done per authoritative taxi_state.

        pickup  => ride now in cab; dropoff => ride left cab (was carried, now gone).
        """
        key = self.plan_keys.get(idx)
        if key is None:
            return False
        if kind == 'pickup':
            return key in cur_cab_keys
        if kind == 'dropoff':
            return key in prev_cab_keys and key not in cur_cab_keys
        return False

    def _plan_front_stale(self, cur_cab_keys: set, game_keys: set) -> bool:
        """Cached front step contradicts live taxi/game state (forces a replan)."""
        kind, idx, _ = self.plan_seq[0]
        key = self.plan_keys.get(idx)
        if key is None:
            return False
        if kind == 'dropoff':                       # think carrying, but not
            return key not in cur_cab_keys
        if kind == 'pickup':                        # already grabbed, or vanished
            return key in cur_cab_keys or key not in game_keys
        return False

    # -----------------------------------------------------------------------
    # Main step -- called every tick by brain.py
    # -----------------------------------------------------------------------

    def step(self, w: WorldSnapshot, ev: Events, logger=None) -> Action:
        """Decide what to do this tick; returns one Action for brain.py to execute.

        Steps: 1=bookkeeping, 2=initialpose reset, 3=prerequisites, 4=/ready one-shot,
        5=DRIVING/DETECT branch (advance on taxi_state transition), 6=plan inputs,
        6b=stale-plan reconcile, 7=replan, 8=skip abandons, 9=dedup/preempt, 10=send goal.
        """
        cfg = self.cfg

        # Step 1 -- bookkeeping (unconditional; IDs must be assigned even on early return).
        self.ensure_ride_ids(w.game_rides, w.cab_rides)
        self._refresh_live_labels(w)

        # Cab transition snapshot: capture once per tick so every branch sees a
        # consistent prev/cur and _prev_cab_keys advances even on early return.
        cur_cab_keys  = {r.key for r in w.cab_rides}
        prev_cab_keys = self._prev_cab_keys
        self._prev_cab_keys = cur_cab_keys

        # Step 2 -- initialpose reset (does NOT reset ride IDs).
        if ev.new_initialpose:
            if self.fsm != 'INIT':
                self._set_fsm('IDLE', w.now_s)   # re-calibration mid-game
            self.plan_seq = None
            self.plan_key = None
            self.last_goal_pt = None
            if logger:
                logger.info('plan: cleared (new initialpose)')

        # Step 2b -- INIT gate: wait for /initialpose then /loc_ready.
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

        # Step 2c -- force restrategize (DRIVING/DETECT only; IDLE replans anyway).
        if ev.force_restrategize is not None and self.fsm in ('DRIVING', 'DETECT'):
            reason, blacklist = ev.force_restrategize
            if logger:
                logger.info(
                    f'force_restrategize: {reason} (blacklist={blacklist})')
            self._force_restrategize(blacklist=blacklist, now_s=w.now_s,
                                     logger=logger, reason=reason)
            return Action.noop(log=f'restrategizing: {reason}')

        # Step 3 -- prerequisites gate (need pose + PRM).
        if not w.initialpose_received:
            if logger:
                logger.info('waiting for initialpose', throttle_duration_sec=2.0)
            return Action.noop()
        if not w.prm_adj:
            if logger:
                logger.info('waiting for PRM', throttle_duration_sec=2.0)
            return Action.noop(log='no PRM yet; cannot plan')

        # Step 4 -- /ready one-shot (first IDLE tick after pose+map; TRANSIENT_LOCAL latched).
        if self.fsm == 'IDLE' and not self.ready_published:
            self.ready_published = True
            return Action.publish_ready(log='ready=True')

        # Step 4b -- game-state-change replan: if rides/PRM changed while DRIVING,
        # bust the plan and fall back to IDLE so Step 6/7 re-solve next tick. Skipped
        # in DETECT: a non-give-up restrategize must not reset an in-progress scan
        # (its dwell/recovery). Scan completion is handled by taxi advance (Step 5b).
        if self.fsm == 'DRIVING' and self.plan_key is not None:
            inputs = self._plan_inputs(w)
            if inputs is not None:
                _, _, _, key = inputs
                if key[:3] != self.plan_key[:3]:
                    self._force_restrategize(blacklist=False, now_s=w.now_s,
                                             logger=logger, reason='game_state_changed')
                    return Action.noop(log='game state changed; restrategizing')

        # Step 4c -- periodic restrategize: catches ride timeouts that don't trigger a
        # game_state message change. DRIVING-only: in DETECT it would reset the dwell
        # faster than the ~11s give-up sequence completes, stranding the bot on the
        # marker (deferred until the scan ends via give-up / taxi advance).
        if self.fsm == 'DRIVING':
            if w.now_s - self._last_periodic_restrategize_s >= cfg.replan_period_s:
                self._last_periodic_restrategize_s = w.now_s
                self._force_restrategize(blacklist=False, now_s=w.now_s,
                                         logger=logger, reason='periodic_timeout_check')
                return Action.noop(log='periodic restrategize')

        # Step 5 -- DRIVING branch (always returns; IDLE branch sees fresh game/taxi state).
        if self.fsm == 'DRIVING':
            if (self.plan_seq and self._step_completed_by_taxi(
                    self.plan_seq[0][0], self.plan_seq[0][1],
                    prev_cab_keys, cur_cab_keys)):
                completed = self.plan_seq.popleft()
                if logger:
                    logger.info(
                        f'taxi advance: completed {completed[0]} {completed[1]}; '
                        f'{len(self.plan_seq)} steps remaining')
                self.goal_sent_s = w.now_s
                self.last_goal_pt = None
                self._detect_recovery = None
                self._detect_recovery_sent_s = float('inf')
                self._set_fsm('IDLE', w.now_s)
            else:
                # Check proximity to goal for DETECT transition (pickup/dropoff only).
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

        # Step 5b -- DETECT branch. See docs/brain-detect-recovery.md for state machine.
        # taxi_state completion check is FIRST -- a registered pickup/dropoff always
        # wins over any in-progress recovery action.
        if self.fsm == 'DETECT':
            if (self.plan_seq and self._step_completed_by_taxi(
                    self.plan_seq[0][0], self.plan_seq[0][1],
                    prev_cab_keys, cur_cab_keys)):
                completed = self.plan_seq.popleft()
                if logger:
                    logger.info(
                        f'taxi advance (DETECT): completed {completed[0]} {completed[1]}; '
                        f'{len(self.plan_seq)} steps remaining')
                self.goal_sent_s = w.now_s
                self.last_goal_pt = None
                self._detect_recovery = None
                self._detect_recovery_sent_s = float('inf')
                self._set_fsm('IDLE', w.now_s)
                return Action.noop()

            # Guard: plan empty or non-pickup/dropoff front (e.g. abandoned mid-DETECT).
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

            return Action.noop()  # still waiting (dwell/rotation pause)

        # Step 6 -- plan inputs.
        inputs = self._plan_inputs(w)
        if inputs is None:
            return Action.noop(log='no rides')
        robot_snap, pending, carried, key = inputs

        # Step 6b -- reconcile cached plan vs live state (defense in depth). A front step
        # that contradicts taxi/game (e.g. dropoff for a ride no longer in cab) forces a
        # replan via the gate below even when the world fingerprint is otherwise unchanged.
        if self.plan_seq and self._plan_front_stale(cur_cab_keys,
                                                    {r.key for r in w.game_rides}):
            self.plan_key = None

        # Step 7 -- replan if inputs changed; snapshot score before for preempt gate.
        cached_score = self.plan_score
        if key != self.plan_key:
            self._replan(robot_snap, pending, carried, key, w.prm_adj, w.other_robots, logger)
        new_score = self.plan_score

        if not self.plan_seq:
            if logger:
                logger.info('plan_seq empty after replan -- no viable steps')
            return Action.noop()

        # Step 8 -- skip 'abandon' entries (synthetic eject; no physical navigation).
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

        # Step 9 -- DRIVING dedup / preempt gate (IDLE skips to send_goal).
        if self.fsm == 'DRIVING':
            if self.last_goal_pt is not None:
                lx, ly = self.last_goal_pt
                tol = cfg.goal_dedup_tol_m
                if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
                    return Action.noop(log='same target; continue')

            # Preempt if old goal gone from plan OR new_score gain >= preempt_min_gain.
            # Gate prevents thrashing when a marginally better ride appears.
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

        # Step 10 -- send goal. theta = angle from PRM node → true passenger location.
        true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                   else self.true_dropoffs[idx] if kind == 'dropoff'
                   else None)
        theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
                 if true_pt is not None else 0.0)

        self.last_goal_pt = node
        self.goal_sent_s  = w.now_s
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
        """Snap ride endpoints to PRM; compute replan cache key.

        Returns (robot_snap, pending, carried, key) or None if no rides to plan.
        Each entry in pending/carried is (label, pu_snap, do_snap, pu_true, do_true,
            ride_key, price, time_left_s).
        Key excludes robot pos (replanning on every move is wasteful; solver still works).
        Key includes len(prm_adj) and period_bin to trigger periodic replans.
        """
        robot_snap = _snap_to_prm(w.pose, w.prm_nodes)
        if robot_snap is None:
            return None

        # Carried: passed as in_cab_init. Cooldown applies even when carried (dropoff
        # scan failed) -- backs off for cfg.blacklist_cooldown_s, then retries the dropoff.
        carried_keys: set[RideKey] = set()
        carried = []
        for r in w.cab_rides:
            if self._is_blacklisted(r.key, w.now_s):
                continue
            pu = _snap_ride_pt(r.start_point, w.standoff_map, w.prm_nodes)
            do = _snap_ride_pt(r.end_point,   w.standoff_map, w.prm_nodes)
            if pu is None or do is None:
                continue
            i = self._ride_ids.get(r.key, -1)
            carried.append(
                (f'C{i}', pu, do, r.start_point, r.end_point, r.key,
                 float(r.price), float(r.time_left_s)))
            carried_keys.add(r.key)

        # Pending: exclude already-carried (dedup) and in-cooldown (give-up/unreachable).
        pending = []
        for r in w.game_rides:
            if r.key in carried_keys or self._is_blacklisted(r.key, w.now_s):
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
        """Mark known ride points blocked when an enemy is within radius.

        adj: if provided, A* path distance must also be < radius (euclidean pre-filter).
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
        """Occupancy probability [0,1]: 0=just blocked, recovers exponentially toward 1."""
        t_last = self._point_blocked_at.get(pt)
        if t_last is None:
            return 1.0
        dt = time.monotonic() - t_last
        return 1.0 - math.exp(-self.cfg.point_recovery_rate_per_s * dt)

    def _replan(self, robot_snap, pending, carried, key, adj, other_robots, logger=None) -> None:
        """Run route solver; cache plan_seq/score/key/labels/true_pickups/dropoffs.

        all_rides = carried + pending: indices [0..len(carried)-1] = in_cab_init.
        """
        # carried first so in_cab_init = frozenset(range(len(carried))) is correct.
        all_rides = carried + pending
        pickups   = [r[1] for r in all_rides]
        dropoffs  = [r[2] for r in all_rides]
        prices    = [r[6] for r in all_rides]
        time_left = [r[7] for r in all_rides]
        true_pu_pts = [r[3] for r in all_rides]
        true_do_pts = [r[4] for r in all_rides]
        p_other   = [self._compute_enemy_probability(pt, other_robots)
                     for pt in true_pu_pts]
        labels    = {i: r[0] for i, r in enumerate(all_rides)}
        ride_keys = {i: r[5] for i, r in enumerate(all_rides)}

        self.true_pickups  = true_pu_pts
        self.true_dropoffs = true_do_pts
        for pt in true_pu_pts + true_do_pts:
            self._point_blocked_at.setdefault(pt, -math.inf)

        ff_pickup  = [self.free_factor_for(pt) for pt in true_pu_pts]
        ff_dropoff = [self.free_factor_for(pt) for pt in true_do_pts]

        key_nodes = [robot_snap, *pickups, *dropoffs]
        dist = _compute_dist_matrix(key_nodes, adj, self.cfg.unreachable_cost)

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

        # fallback diagnostic: empty cab + score≤0 → solver found no scoreable plan.
        # UNREACH(p/d) = PRM gap; rt=Xs = round-trip > time_left.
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

        # Drop synthetic 'start' entry; plan_seq[0] = current step.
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
        """p = min_dist / (min_dist + threshold): 0@enemy, 0.5@threshold, →0 far away."""
        if not other_robots:
            return 0.0

        min_dist = float('inf')
        for robot_x, robot_y in other_robots:
            dist = ((pickup_pt[0] - robot_x) ** 2 +
                    (pickup_pt[1] - robot_y) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
        threshold = self.cfg.robot_enemy_proximity_threshold_m
        return min_dist / (min_dist + threshold)

    # -----------------------------------------------------------------------
    # Telemetry helpers (data for /brain/status → dashboard)
    # -----------------------------------------------------------------------

    def label_for_key(self, key: RideKey, prefix: str) -> str:
        """Return '{prefix}{i}' for a RideKey; '' if key not yet registered."""
        i = self._ride_ids.get(key)
        return f'{prefix}{i}' if i is not None else ''

    def telemetry(self, game_rides: list[Ride] | None = None,
                  cab_rides:  list[Ride] | None = None) -> dict:
        """Build logic-owned portion of /brain/status JSON. Called every tick regardless of step()."""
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
        """Current plan step as dashboard dict; None if no plan or front is 'abandon'."""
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
        """Remaining plan steps as JSON-serialisable dict; 'abandon' entries omitted."""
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
    """Merge logic.telemetry() + brain_state into /brain/status JSON payload. Pure; no ROS.

    brain_state keys: play_game, initialpose_received, goal_sent_s, game,
        recent_pickups, prm_node_count, prm_edge_count.
    """
    goal_sent_age_s = (None if not math.isfinite(brain_state['goal_sent_s'])
                       else max(0.0, now_ns * 1e-9 - brain_state['goal_sent_s']))
    payload = dict(logic_tel)
    payload['t_ns']                 = now_ns
    payload['play_game']            = bool(brain_state['play_game'])
    payload['initialpose_received'] = bool(brain_state['initialpose_received'])
    payload['goal_sent_age_s']      = goal_sent_age_s
    payload['game']                 = brain_state['game']
    payload['recent_pickups']       = brain_state['recent_pickups']
    # overwrite stub 'graph' from logic.telemetry() with real PRM counts
    payload['graph']                = {'prm_nodes': brain_state['prm_node_count'],
                                       'prm_edges': brain_state['prm_edge_count']}
    return payload
