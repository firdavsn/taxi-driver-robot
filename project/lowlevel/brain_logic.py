"""brain_logic.py -- pure-python strategy core for the brain node.

ROS-free. Holds the leg FSM (INIT / IDLE / DRIVING), the PRM-graph route
solver (A* distance matrix + branch-and-bound DFS over pickups/dropoffs),
and the wire-payload builder for /brain/status. The ROS node
(nodes/brain.py) is a thin shell: it converts ROS messages into a
WorldSnapshot + Events, calls BrainLogic.step(), and carries out the
returned Action.

Imports are stdlib only (plus project.config, itself ROS-free). No rclpy,
no *_msgs. Enforced by misc/brain_smoke test 12.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from project.config import BrainLogicConfig

if TYPE_CHECKING:
    from project.lowlevel.world import OccupancyGridWorld


Node    = tuple[float, float]
RideKey = tuple[float, float, float, float]


@dataclass(frozen=True)
class Ride:
    key:         RideKey
    start_point: tuple[float, float]
    end_point:   tuple[float, float]
    price:       float = 0.0
    time_left_s: float = float('inf')


@dataclass
class WorldSnapshot:
    """Immutable per-tick view of the world handed to BrainLogic.step().

    now_s: float seconds from BrainNode's get_clock(). NOT a message stamp.
    pose:  (x, y); yaw not extracted in slice 1 (unused; slice 5 adds it).
    world: always None in slice 1 (slice 5 wires /map).
    """
    now_s:                float
    pose:                 tuple[float, float]
    world:                'OccupancyGridWorld | None'
    prm_nodes:            list[Node]
    prm_adj:              dict[Node, list[tuple[Node, float]]]
    game_rides:           list[Ride]
    cab_rides:            list[Ride]
    initialpose_received: bool


@dataclass
class Events:
    """Edge-triggered inputs drained once per tick by the ROS shell."""
    new_initialpose: bool          = False
    last_pickup_t_s: float | None  = None
    last_pickup_id:  int | None    = None


@dataclass
class Action:
    """What the shell should do this tick. kind in {noop, send_goal, publish_ready}."""
    kind:       str   = 'noop'
    goal_x:     float = 0.0
    goal_y:     float = 0.0
    goal_theta: float = 0.0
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


# --- msg lift (ROS-free, duck-typed) ----------------------------------------

def msg_to_ride(r, age_s: float = 0.0) -> Ride:
    """Duck-typed msg -> Ride. age_s subtracts rx staleness from time_left_s."""
    sx, sy = r.start_point.x, r.start_point.y
    ex, ey = r.end_point.x,   r.end_point.y
    tl     = r.ride_time_left
    time_left_s = max(0.0,
                      float(tl.sec) + float(tl.nanosec) * 1e-9 - age_s)
    return Ride(
        key=(sx, sy, ex, ey),
        start_point=(sx, sy), end_point=(ex, ey),
        price=float(getattr(r, 'price', 0.0)),
        time_left_s=time_left_s)


# --- snapping ---------------------------------------------------------------

def _snap_to_prm(pt: tuple[float, float],
                 prm_nodes: list[Node]) -> Node | None:
    """Nearest PRM node to pt, or None if the graph is empty."""
    if not prm_nodes:
        return None
    x, y = pt
    return min(prm_nodes, key=lambda n: (n[0] - x) ** 2 + (n[1] - y) ** 2)


# --- A* over the PRM graph --------------------------------------------------

def _astar(src: Node, dst: Node,
           adj: dict[Node, list[tuple[Node, float]]],
           unreachable_cost: float) -> float:
    """Shortest-path cost src->dst over adj. Euclidean heuristic.

    Returns unreachable_cost when no path exists or an endpoint is not in
    the graph.
    """
    if src == dst:
        return 0.0
    if src not in adj or dst not in adj:
        return unreachable_cost

    def h(n: Node) -> float:
        return math.hypot(n[0] - dst[0], n[1] - dst[1])

    # (f_score, counter, node); counter breaks ties so heap never compares nodes.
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
    """All-pairs shortest paths over key_nodes only. Fills dist[n][n]=0.0."""
    unique = list(dict.fromkeys(key_nodes))     # de-dupe, keep order
    dist: dict[Node, dict[Node, float]] = {n: {n: 0.0} for n in unique}
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            a, b = unique[i], unique[j]
            d = _astar(a, b, adj, unreachable_cost)
            dist[a][b] = d
            dist[b][a] = d
    return dist


# --- DFS route solver -------------------------------------------------------

def _solve_sequence(dist_matrix, pickups: list[Node], dropoffs: list[Node],
                    robot_start: Node, capacity: int,
                    initial_visited_pickups: frozenset[int] = frozenset(),
                    initial_load: int = 0):
    """Branch-and-bound DFS over (load, picked, dropped, location).

    initial_visited_pickups + initial_load let passengers already in the cab
    (carried over from a previous leg) skip re-pickup and count against
    capacity from the start.
    """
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

        # Try dropping off someone in the cab.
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


def _solve_maxscore(
    dist:        dict[Node, dict[Node, float]],
    pickups:     list[Node],
    dropoffs:    list[Node],
    prices:      list[float],
    time_left:   list[float],
    p_other:     list[float],
    in_cab_init: frozenset[int],
    robot_start: Node,
    capacity:    int,
    cfg:         'BrainLogicConfig',
) -> tuple[float, list[tuple[str, int, Node]] | None]:
    """Max-score DFS with B&B + Pareto memo. See spec rev 3."""
    n        = len(pickups)
    gamma    = cfg.gamma_per_s
    pu_w     = cfg.pickup_bonus_frac
    speed    = cfg.effective_speed_mps

    def tt(a: Node, b: Node) -> float:
        return dist[a][b] / speed

    def race_factor(i: int) -> float:
        # in_cab_init is solver-entry frozen set; NOT in_cab (which mutates).
        return 1.0 if i in in_cab_init else (1.0 - p_other[i])

    def seats_free(in_cab: frozenset[int]) -> int:
        return capacity - len(in_cab)

    memo: dict[tuple, list[tuple[float, float]]] = {}
    best_score:   float = float('-inf')
    best_elapsed: float = float('inf')
    best_seq:     list | None = None

    def dfs(loc, in_cab, completed, abandoned, elapsed, score, seq) -> None:
        nonlocal best_score, best_elapsed, best_seq

        pending_viable = [
            i for i in range(n)
            if i not in in_cab and i not in completed and i not in abandoned
            and elapsed + tt(loc, pickups[i]) + tt(pickups[i], dropoffs[i])
                <= time_left[i]
        ]
        cab_dropoff_viable = [
            i for i in in_cab
            if elapsed + tt(loc, dropoffs[i]) <= time_left[i]
        ]

        disc = gamma ** elapsed
        ub = score \
           + sum(race_factor(i) * (pu_w + 1.0) * prices[i] * disc
                 for i in pending_viable) \
           + sum(race_factor(i) * 1.0 * prices[i] * disc
                 for i in cab_dropoff_viable)
        # strict < so equal-bound branches can still refine via elapsed tiebreak
        if ub < best_score:
            return

        state = (loc, in_cab, completed, abandoned)
        frontier = memo.get(state, [])
        if any(e2 <= elapsed and s2 >= score for (e2, s2) in frontier):
            return
        memo[state] = [
            (e2, s2) for (e2, s2) in frontier
            if not (elapsed <= e2 and score >= s2)
        ] + [(elapsed, score)]

        if score > best_score or (score == best_score and elapsed < best_elapsed):
            best_score   = score
            best_elapsed = elapsed
            best_seq     = list(seq)

        sf = seats_free(in_cab)

        if sf > 0:
            for i in pending_viable:
                ne  = elapsed + tt(loc, pickups[i])
                rwd = race_factor(i) * pu_w * prices[i] * (gamma ** ne)
                seq.append(('pickup', i, pickups[i]))
                dfs(pickups[i], in_cab | {i}, completed, abandoned,
                    ne, score + rwd, seq)
                seq.pop()

        for i in cab_dropoff_viable:
            ne  = elapsed + tt(loc, dropoffs[i])
            rwd = race_factor(i) * 1.0 * prices[i] * (gamma ** ne)
            seq.append(('dropoff', i, dropoffs[i]))
            dfs(dropoffs[i], in_cab - {i}, completed | {i}, abandoned,
                ne, score + rwd, seq)
            seq.pop()

        for i in in_cab:
            seq.append(('abandon', i, loc))
            dfs(loc, in_cab - {i}, completed, abandoned | {i},
                elapsed, score, seq)
            seq.pop()

    dfs(robot_start, in_cab_init, frozenset(), frozenset(),
        0.0, 0.0, [('start', -1, robot_start)])
    return best_score, best_seq


class BrainLogic:
    """Leg FSM + plan cache + route solver. Pure python; no ROS."""

    def __init__(self, cfg: BrainLogicConfig):
        self.cfg = cfg
        self.fsm: str = 'INIT'
        self.fsm_since_s: float = 0.0
        # plan cache
        self.plan_seq:    list[tuple[str, int, Node]] | None = None
        self.plan_score:  float = float('-inf')
        self.plan_key:    tuple | None = None
        self.plan_cursor: int = 1
        # plan_labels: replan-time fallback; plan_keys maps idx -> RideKey for live relabel
        self.plan_labels: dict[int, str] = {}
        self.plan_keys:   dict[int, RideKey] = {}
        self._live_labels: dict[RideKey, str] = {}
        # stable passenger ids; survive initialpose; initial batch sorted by ttl ASC
        self._ride_ids: dict[RideKey, int] = {}
        self._next_ride_id: int = 0
        self._initial_batch_done: bool = False
        self.true_pickups:  list[tuple[float, float]] = []
        self.true_dropoffs: list[tuple[float, float]] = []
        self.last_goal_pt:  Node | None = None
        self.goal_sent_s:   float = 0.0    # PUBLIC; brain reads directly
        self._ready_published: bool = False

    def _set_fsm(self, new_state: str, now_s: float) -> None:
        """Bump fsm_since_s only on a real transition (no-op idempotent)."""
        if new_state == self.fsm:
            return
        self.fsm = new_state
        self.fsm_since_s = now_s

    def ensure_ride_ids(self, game_rides: list[Ride],
                        cab_rides:  list[Ride]) -> None:
        """Stable id assignment for newly-seen rides. Idempotent."""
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
            # initial batch sorted by ttl ASC so P0 = soonest-to-expire
            order = sorted(range(len(new_keys)), key=lambda i: new_times[i])
            new_keys = [new_keys[i] for i in order]
            self._initial_batch_done = True
        for key in new_keys:
            self._ride_ids[key] = self._next_ride_id
            self._next_ride_id += 1

    def _refresh_live_labels(self, w: WorldSnapshot) -> None:
        """Build RideKey -> label using stable ride ids (P/C share i)."""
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
        """Live label for a plan_seq idx; falls back to the replan-time label
        when the underlying ride has left game/cab state (completed)."""
        key = self.plan_keys.get(idx)
        if key is not None:
            live = self._live_labels.get(key)
            if live is not None:
                return live
        return self.plan_labels.get(idx, '')

    # --- main step ----------------------------------------------------------

    def step(self, w: WorldSnapshot, ev: Events) -> Action:
        cfg = self.cfg

        self.ensure_ride_ids(w.game_rides, w.cab_rides)
        self._refresh_live_labels(w)

        if ev.new_initialpose:
            self._set_fsm('IDLE', w.now_s)
            self.plan_seq = None
            self.plan_key = None
            self.last_goal_pt = None

        if not w.initialpose_received:
            return Action.noop()
        if not w.prm_adj:
            return Action.noop(log='no PRM yet; cannot plan')

        # /ready one-shot gated on PRM to mean "ready w/ map"
        if self.fsm == 'IDLE' and not self._ready_published:
            self._ready_published = True
            return Action.publish_ready(log='ready=True')

        # drain /picked_up: advance cursor, demote to IDLE for same-tick re-emit
        if (self.fsm == 'DRIVING'
                and ev.last_pickup_t_s is not None
                and ev.last_pickup_t_s > self.goal_sent_s):
            self.plan_cursor = min(
                self.plan_cursor + 1, len(self.plan_seq or []))
            self.last_goal_pt = None
            self._set_fsm('IDLE', w.now_s)

        inputs = self._plan_inputs(w)
        if inputs is None:
            return Action.noop(log='no rides')
        robot_snap, pending, carried, key = inputs

        cached_score = self.plan_score       # snapshot BEFORE _replan
        if key != self.plan_key:
            self._replan(robot_snap, pending, carried, key, w.prm_adj)
        new_score = self.plan_score

        if self.plan_seq is None or self.plan_cursor >= len(self.plan_seq):
            return Action.noop()

        while (self.plan_cursor < len(self.plan_seq)
               and self.plan_seq[self.plan_cursor][0] == 'abandon'):
            self.plan_cursor += 1
        if self.plan_cursor >= len(self.plan_seq):
            return Action.noop()

        kind, idx, node = self.plan_seq[self.plan_cursor]

        # in-flight DRIVING: dedup same-target, else gate preempt
        if self.fsm == 'DRIVING':
            if self.last_goal_pt is not None:
                lx, ly = self.last_goal_pt
                tol = cfg.goal_dedup_tol_m
                if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
                    return Action.noop(log='same target; continue')
            # preempt fires if old goal vanished from plan OR new beats cached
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

        true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                   else self.true_dropoffs[idx] if kind == 'dropoff'
                   else None)
        theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
                 if true_pt is not None else 0.0)
        self.last_goal_pt = node
        self.goal_sent_s  = w.now_s
        self._set_fsm('DRIVING', w.now_s)
        label = self._label_for(idx) or f'#{idx}'
        return Action.send_goal(
            node[0], node[1], theta,
            log=f'step {self.plan_cursor}/{len(self.plan_seq) - 1}: '
                f'{kind} {label} @ ({node[0]:.2f}, {node[1]:.2f}) '
                f'theta={math.degrees(theta):.0f}deg')

    # --- replan orchestration -----------------------------------------------

    def _plan_inputs(self, w: WorldSnapshot):
        """Snap + dedupe solver inputs.

        Returns (robot_snap, pending, carried, plan_key) or None if there's
        nothing to do or snapping failed. pending/carried entries are
        (label, pickup_snap, dropoff_snap, pickup_true, dropoff_true).
        """
        robot_snap = _snap_to_prm(w.pose, w.prm_nodes)
        if robot_snap is None:
            return None

        # Carried: from cab rides. Labels use stable ride ids (C{i} same i
        # as the passenger's prior P{i}). r.key carried at tuple[5] so
        # _replan can record per-plan-idx RideKey for live relabeling.
        carried_keys: set[RideKey] = set()
        carried = []
        for r in w.cab_rides:
            pu = _snap_to_prm(r.start_point, w.prm_nodes)
            do = _snap_to_prm(r.end_point, w.prm_nodes)
            if pu is None or do is None:
                continue
            i = self._ride_ids.get(r.key, -1)
            carried.append(
                (f'C{i}', pu, do, r.start_point, r.end_point, r.key,
                 float(r.price), float(r.time_left_s)))
            carried_keys.add(r.key)

        # Pending: from game rides, minus anything already in the cab.
        pending = []
        for r in w.game_rides:
            if r.key in carried_keys:
                continue
            pu = _snap_to_prm(r.start_point, w.prm_nodes)
            do = _snap_to_prm(r.end_point, w.prm_nodes)
            if pu is None or do is None:
                continue
            i = self._ride_ids.get(r.key, -1)
            pending.append(
                (f'P{i}', pu, do, r.start_point, r.end_point, r.key,
                 float(r.price), float(r.time_left_s)))

        if not carried and not pending:
            return None

        # excludes robot_snap; leg-by-leg execution stays optimal across snaps.
        # len(adj) forces replan on PRM rebuild; period_bin forces periodic replan.
        period_bin = int(w.now_s // self.cfg.replan_period_s)
        key = (
            tuple((p[1], p[2]) for p in carried),
            tuple((p[1], p[2]) for p in pending),
            len(w.prm_adj),
            period_bin,
        )
        return robot_snap, pending, carried, key

    def _replan(self, robot_snap, pending, carried, key, adj) -> None:
        """Recompute + cache the route plan via _solve_maxscore."""
        # carried first so indices [0..len(carried)-1] match in_cab_init
        all_rides = carried + pending
        pickups   = [r[1] for r in all_rides]
        dropoffs  = [r[2] for r in all_rides]
        prices    = [r[6] for r in all_rides]
        time_left = [r[7] for r in all_rides]
        p_other   = [0.0] * len(all_rides)       # stub until estimator lands
        labels    = {i: r[0] for i, r in enumerate(all_rides)}
        ride_keys = {i: r[5] for i, r in enumerate(all_rides)}
        self.true_pickups  = [r[3] for r in all_rides]
        self.true_dropoffs = [r[4] for r in all_rides]

        key_nodes = [robot_snap, *pickups, *dropoffs]
        dist = _compute_dist_matrix(key_nodes, adj, self.cfg.unreachable_cost)

        in_cab_init = frozenset(range(len(carried)))

        best_score, best_seq = _solve_maxscore(
            dist, pickups, dropoffs, prices, time_left, p_other,
            in_cab_init=in_cab_init,
            robot_start=robot_snap,
            capacity=self.cfg.capacity,
            cfg=self.cfg,
        )

        self.plan_seq    = best_seq
        self.plan_score  = best_score
        self.plan_key    = key
        self.plan_cursor = 1    # skip the synthetic 'start' entry
        self.plan_labels = labels
        self.plan_keys   = ride_keys

    # --- telemetry ----------------------------------------------------------

    def label_for_key(self, key: RideKey, prefix: str) -> str:
        """Build a stable {prefix}{i} label for a ride. Returns empty
        string if the key was never registered (shouldn't happen if
        ensure_ride_ids() ran first)."""
        i = self._ride_ids.get(key)
        return f'{prefix}{i}' if i is not None else ''

    def telemetry(self, game_rides: list[Ride] | None = None,
                  cab_rides:  list[Ride] | None = None) -> dict:
        """Logic-owned subset of the /brain/status wire payload. Optional
        game/cab lists let the brain shell embed per-ride stable labels
        parallel to /game_state.rides and /taxi_state.rides for the
        dashboard tables."""
        now_ns = int(self.fsm_since_s * 1e9)
        ride_labels = None
        if game_rides is not None or cab_rides is not None:
            ride_labels = {
                'game': [self.label_for_key(r.key, 'P') for r in (game_rides or [])],
                'cab':  [self.label_for_key(r.key, 'C') for r in (cab_rides  or [])],
            }
        return {
            'leg_state':          self.fsm.lower(),       # init | idle | driving
            'leg_state_since_ns': now_ns,
            'current_target':     self._build_current_target(),
            'plan':               self._build_plan_dict(),
            'graph':              {'prm_nodes': 0, 'prm_edges': 0},  # brain overwrites
            'ride_labels':        ride_labels,
        }

    def _build_current_target(self) -> dict | None:
        if not (self.plan_seq is not None
                and 0 < self.plan_cursor < len(self.plan_seq)):
            return None
        kind, idx, node = self.plan_seq[self.plan_cursor]
        # abandons are synthetic — never render as physical target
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
        if self.plan_seq is None:
            return None
        seq_out = []
        for (kind, idx, node) in self.plan_seq:
            seq_out.append({
                'kind':  kind,
                'label': self._label_for(idx) if idx >= 0 else '',
                'x':     float(node[0]),
                'y':     float(node[1]),
                'idx':   int(idx),
            })
        # isfinite (not ==-inf) so allow_nan=False JSON guard never sees ±inf
        score = float(self.plan_score) if math.isfinite(self.plan_score) else None
        return {'score': score, 'cursor': int(self.plan_cursor), 'seq': seq_out}


def build_wire_payload(logic_tel: dict, brain_state: dict, now_ns: int) -> dict:
    """Assemble the /brain/status JSON payload from logic.telemetry()
    output + brain-side state + wall-clock nanoseconds. Pure; no ROS.

    brain_state keys: play_game, initialpose_received, goal_sent_s,
    game, recent_pickups, prm_node_count, prm_edge_count.
    """
    goal_sent_age_s = (None if brain_state['goal_sent_s'] == 0.0
                       else max(0.0, now_ns * 1e-9 - brain_state['goal_sent_s']))
    payload = dict(logic_tel)               # leg_state, leg_state_since_ns, current_target, plan, graph
    payload['t_ns']                 = now_ns
    payload['play_game']            = bool(brain_state['play_game'])
    payload['initialpose_received'] = bool(brain_state['initialpose_received'])
    payload['goal_sent_age_s']      = goal_sent_age_s
    payload['game']                 = brain_state['game']
    payload['recent_pickups']       = brain_state['recent_pickups']
    payload['graph']                = {'prm_nodes': brain_state['prm_node_count'],
                                       'prm_edges': brain_state['prm_edge_count']}
    return payload
