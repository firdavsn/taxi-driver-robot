#!/usr/bin/env python3
"""brain.py -- high-level strategy node.

Computes an optimal pickup/dropoff sequence (DFS over the planner's PRM
graph) and hands the next waypoint as a single goal pose to the planner.
Advances to the next leg the moment a /picked_up ArUco detection arrives
(scan-gated). No /autodrive_status coupling: if the planner can't reach
a waypoint, the bot will sit until manually re-posed.

Stays idle until the user has set an initial pose in RViz (i.e. until a
/initialpose message arrives), so we don't fire off goals from a default
robot-at-origin pose estimate.
"""
import collections
import heapq
import json
import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Int64, String
from visualization_msgs.msg import MarkerArray

from game_msgs.msg import GameState, TaxiState

from project.config import BRAIN_CONFIG
from project.nodes.util import GREEN, MarkersCreator, ORANGE, RED

# Leg lifecycle. IDLE: tick() may publish the next leg.
# DRIVING: goal out, planner navigating. Advance happens the moment a
# /picked_up message arrives strictly after the goal was sent.
LEG_IDLE, LEG_DRIVING = 'idle', 'driving'

# Ride viz: small sphere at the point, label nudged to the side so the dot
# and the text don't overlap in a top-down RViz view. Colors come from the
# shared util presets (GREEN for pickup, ORANGE for dropoff).
DOT_RADIUS    = 0.05                 # m -- sphere radius (diameter = 0.10)
LABEL_SIZE    = 0.22                 # m -- text height
LABEL_OFFSET  = 0.18                 # m -- horizontal nudge off the dot


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain')

        # Latest-message state.
        self.game_state: GameState | None = None
        self.taxi_state: TaxiState | None = None
        self.robot_pose: PoseStamped | None = None
        self.prm_node_positions: list[tuple[float, float]] = []
        # Raw edge pairs from /prm_samples_markers prm_edges marker
        # (each entry is ((x1, y1), (x2, y2))).
        self.prm_edges_raw: list[tuple[tuple[float, float],
                                       tuple[float, float]]] = []
        # Adjacency list keyed by PRM node (x, y); value is a list of
        # (neighbor, Euclidean weight). Built by _rebuild_graph().
        self.adj: dict[tuple[float, float],
                       list[tuple[tuple[float, float], float]]] = {}
        self.initialpose_received: bool = False
        self.leg_state: str = LEG_IDLE
        # Bumped on every leg_state mutation; dashboard /brain/status reports
        # this so the panel can compute time-in-state from brain's clock.
        self._leg_state_since_ns: int = 0
        # Last snapped node sent as a goal. Used to suppress redundant
        # republishing when the plan didn't advance.
        self.last_goal_pt: tuple[float, float] | None = None
        # Scan-gating timestamps. We only count detections received
        # strictly after the current leg's goal was sent, so stale
        # detections from a previous leg don't trigger a false advance.
        self.last_pickup_seen_ns: int = 0
        self.goal_sent_ns: int = 0
        # Ring of last N /picked_up detections for dashboard telemetry.
        self._recent_pickups: collections.deque = collections.deque(maxlen=5)

        # --- plan cache ---
        # plan_seq is a list of (kind, ride_label_idx, node) tuples where
        # kind is 'start' | 'pickup' | 'dropoff'. plan_seq[0] is always
        # ('start', -1, robot_snap). Plan executes one step per leg.
        self.plan_seq: list[tuple[str, int, tuple[float, float]]] | None = None
        # True (unsnapped) pickup/dropoff coords, parallel to the solver's
        # pickups[]/dropoffs[] arrays. Indexed by the ride_idx field in
        # plan_seq tuples. Used to orient goals toward the actual passenger
        # location from the snapped PRM node.
        self.true_pickups: list[tuple[float, float]] = []
        self.true_dropoffs: list[tuple[float, float]] = []
        self.plan_cost: float = float('inf')
        # plan_key is the hashable signature of the inputs that produced
        # plan_seq. If the current inputs hash to a different key, we
        # replan; otherwise we serve the cached plan.
        self.plan_key: tuple | None = None
        # Cursor = index of the *next* action in plan_seq to execute.
        # Starts at 1 (skip the synthetic 'start' entry); advances on
        # each /picked_up detection while LEG_DRIVING.
        self.plan_cursor: int = 1
        # Display-only map: solver passenger-index -> 'P{j}' style label
        # (where j is the index into the user-visible ride lists). Built
        # by _replan() so publish_legend() can show meaningful labels.
        self.plan_labels: dict[int, str] = {}

        # Subscriptions.
        self.create_subscription(GameState, 'game_state', self.cb_game, 10)
        self.create_subscription(TaxiState, 'taxi_state', self.cb_taxi, 10)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            MarkerArray, '/prm_samples_markers', self.cb_prm, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        self.create_subscription(Int64, '/picked_up', self.cb_pickup, 10)

        # Publishers. All three viz topics are MarkerArray so we can use
        # MarkersCreator uniformly across the node.
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        self.pub_marker = self.create_publisher(
            MarkerArray, '/brain_target_marker', 10)
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)
        # Live telemetry for dashboard brain panel. JSON payload @ tick_hz.
        self.pub_status = self.create_publisher(String, 'brain/status', 10)

        self._leg_state_since_ns = self.get_clock().now().nanoseconds
        self.create_timer(1.0 / BRAIN_CONFIG.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={BRAIN_CONFIG.play_game}); '
            'waiting for /initialpose before issuing goals')

    # --- callbacks: stash latest ---
    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg
        self.publish_rides_markers()

    def cb_taxi(self, msg: TaxiState) -> None:
        self.taxi_state = msg

    def cb_pose(self, msg: PoseStamped) -> None:
        self.robot_pose = msg

    def cb_prm(self, msg: MarkerArray) -> None:
        """Capture both PRM nodes (prm_samples) and edges (prm_edges).

        prm_edges is a LINE_LIST marker -- points come in pairs (one
        edge = two consecutive points).
        """
        saw_nodes = False
        for m in msg.markers:
            if m.ns == 'prm_samples':
                self.prm_node_positions = [(p.x, p.y) for p in m.points]
                saw_nodes = True
            elif m.ns == 'prm_edges':
                pts = m.points
                self.prm_edges_raw = [
                    ((pts[i].x, pts[i].y), (pts[i + 1].x, pts[i + 1].y))
                    for i in range(0, len(pts) - 1, 2)
                ]
        if saw_nodes:
            self._rebuild_graph()

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        # Brain unlocks once the user has calibrated localization in RViz.
        if not self.initialpose_received:
            self.get_logger().info('initialpose received; brain active')
        self.initialpose_received = True
        # Cancel any in-flight leg so a fresh calibration starts clean.
        self._set_leg_state(LEG_IDLE)

    def cb_pickup(self, msg: Int64) -> None:
        self.last_pickup_seen_ns = self.get_clock().now().nanoseconds
        will_release = (self.leg_state == LEG_DRIVING
                        and self.last_pickup_seen_ns > self.goal_sent_ns)
        self._recent_pickups.append({
            'id': int(msg.data),
            't_ns': self.last_pickup_seen_ns,
            'after_goal': bool(will_release),
        })
        self.get_logger().info(
            f'/picked_up id={msg.data} (leg_state={self.leg_state}, '
            f'will_release={will_release})')

    def _set_leg_state(self, new: str) -> None:
        """Mutate leg_state + keep _leg_state_since_ns in sync."""
        if new == self.leg_state:
            return
        self.leg_state = new
        self._leg_state_since_ns = self.get_clock().now().nanoseconds

    def _finish_leg(self, reason: str = '') -> None:
        """Reset per-leg state and advance the plan cursor by one."""
        self._set_leg_state(LEG_IDLE)
        # Clear last_goal_pt so the next tick will (re)publish even if
        # the next leg snaps to the same PRM node (otherwise the dedup
        # check would skip publishing and we'd hang).
        self.last_goal_pt = None
        if self.plan_seq is not None:
            self.plan_cursor = min(self.plan_cursor + 1,
                                   len(self.plan_seq))
        self.get_logger().info(
            f'advanced to cursor={self.plan_cursor} ({reason})')

    # --- main loop ---
    def tick(self) -> None:
        # Publish status FIRST so the dashboard panel stays live through every
        # early-return below (play_game off, no initialpose, no PRM, etc.).
        self._publish_status()
        if not BRAIN_CONFIG.play_game:
            # Game-play disabled: ride markers still publish from cb_game,
            # but the brain doesn't pick passengers or send planner goals.
            return
        if not self.initialpose_received:
            return
        if self.game_state is None or self.robot_pose is None:
            return
        if not self.adj:
            self._log_throttled('no PRM yet; cannot plan, waiting')
            return
        if self.leg_state == LEG_DRIVING:
            # Scan-gated advance. Detection must have arrived strictly
            # after the goal was sent so a marker seen during the
            # previous leg doesn't count.
            if self.last_pickup_seen_ns > self.goal_sent_ns:
                self._finish_leg(reason='scanned')
            else:
                waited_s = (self.get_clock().now().nanoseconds
                            - self.goal_sent_ns) / 1e9
                self._log_throttled(
                    f'driving leg (cursor={self.plan_cursor}); '
                    f'waiting for /picked_up ({waited_s:.1f}s elapsed)')
            return

        # Build the would-be inputs and only replan if they changed.
        inputs = self._plan_inputs()
        if inputs is None:
            return    # snap failed or no rides to act on
        robot_snap, pending, carried, key = inputs
        if key != self.plan_key:
            self._replan(robot_snap, pending, carried, key)

        if self.plan_seq is None or self.plan_cursor >= len(self.plan_seq):
            # Nothing more to do (empty plan or all actions done). Idle.
            return

        # Send the action at the current cursor as a goal.
        kind, idx, node = self.plan_seq[self.plan_cursor]
        if self.last_goal_pt is not None:
            lx, ly = self.last_goal_pt
            tol = BRAIN_CONFIG.goal_dedup_tol_m
            if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
                # Same node we already commanded -- arm scan-gating from
                # now and wait; don't spam republishes.
                self.goal_sent_ns = self.get_clock().now().nanoseconds
                self._set_leg_state(LEG_DRIVING)
                return

        # Orient the goal toward the true (unsnapped) ride endpoint so the
        # camera ends up facing the marker / passenger location.
        true_pt = (self.true_pickups[idx] if kind == 'pickup'
                   else self.true_dropoffs[idx] if kind == 'dropoff'
                   else None)
        if true_pt is not None:
            theta = math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
        else:
            theta = 0.0

        send_pt = Point(x=node[0], y=node[1], z=0.0)
        self.publish_goal(send_pt, theta)
        self.publish_marker(send_pt)
        self.last_goal_pt = node
        self.goal_sent_ns = self.get_clock().now().nanoseconds
        self._set_leg_state(LEG_DRIVING)
        label = self.plan_labels.get(idx, f'#{idx}')
        self.get_logger().info(
            f'step {self.plan_cursor}/{len(self.plan_seq) - 1}: '
            f'{kind} {label} @ ({node[0]:.2f}, {node[1]:.2f}) '
            f'theta={math.degrees(theta):.0f}deg')

    def _snap_to_prm(self, pt) -> tuple[float, float] | None:
        """Return the nearest PRM node to pt, or None if no PRM yet.

        pt may be a geometry_msgs.Point or any (x, y) tuple/object with
        .x .y attributes.
        """
        if not self.prm_node_positions:
            return None
        if hasattr(pt, 'x'):
            x, y = pt.x, pt.y
        else:
            x, y = pt
        return min(self.prm_node_positions,
                   key=lambda n: (n[0] - x) ** 2 + (n[1] - y) ** 2)

    def _log_throttled(self, msg: str) -> None:
        now = self.get_clock().now().nanoseconds
        prev_t, prev_msg = getattr(self, '_log_state', (0, ''))
        if msg != prev_msg or now - prev_t > 3_000_000_000:
            self.get_logger().info(msg)
            self._log_state = (now, msg)

    # --- graph build ---
    def _rebuild_graph(self) -> None:
        """Build self.adj from the latest cached nodes + edges.

        Endpoints in prm_edges_raw are matched against prm_node_positions
        via rounded-coordinate keys (the planner publishes endpoints
        equal to the node coords, so exact match works in practice; we
        still round to be safe against float drift).
        """
        # Reset.
        self.adj = {n: [] for n in self.prm_node_positions}
        # Bucket nodes by rounded coords for edge endpoint lookup.
        idx: dict[tuple[int, int], tuple[float, float]] = {}
        for n in self.prm_node_positions:
            idx[(round(n[0], 4), round(n[1], 4))] = n
        added = 0
        for (a, b) in self.prm_edges_raw:
            na = idx.get((round(a[0], 4), round(a[1], 4)))
            nb = idx.get((round(b[0], 4), round(b[1], 4)))
            if na is None or nb is None or na == nb:
                continue
            w = math.hypot(na[0] - nb[0], na[1] - nb[1])
            self.adj[na].append((nb, w))
            self.adj[nb].append((na, w))
            added += 1
        # Force a replan on the next IDLE tick (graph topology may have
        # shifted enough that the cached plan is no longer optimal). Leave
        # self.plan_seq populated so the dashboard's current-target line
        # stays stable through PRM republishes mid-leg -- the next IDLE
        # tick will overwrite plan_seq with the fresh plan.
        self.plan_key = None
        self._log_throttled(
            f'PRM graph: {len(self.adj)} nodes, {added} edges')

    # --- A* over the PRM graph ---
    def _astar(self, src: tuple[float, float],
               dst: tuple[float, float]) -> float:
        """Shortest-path cost from src to dst over self.adj.

        Returns BRAIN_CONFIG.unreachable_cost when no path exists or the
        endpoints aren't in the graph. Euclidean heuristic.
        """
        if src == dst:
            return 0.0
        if src not in self.adj or dst not in self.adj:
            return BRAIN_CONFIG.unreachable_cost

        def h(n):
            return math.hypot(n[0] - dst[0], n[1] - dst[1])

        # (f_score, counter, node) on the heap; counter breaks ties so
        # heap never tries to compare two tuple-nodes for ordering.
        counter = 0
        open_heap = [(h(src), counter, src)]
        g_score: dict[tuple[float, float], float] = {src: 0.0}
        while open_heap:
            _, _, cur = heapq.heappop(open_heap)
            if cur == dst:
                return g_score[cur]
            g_cur = g_score[cur]
            for nbr, w in self.adj.get(cur, ()):
                tentative = g_cur + w
                if tentative < g_score.get(nbr, float('inf')):
                    g_score[nbr] = tentative
                    counter += 1
                    heapq.heappush(
                        open_heap, (tentative + h(nbr), counter, nbr))
        return BRAIN_CONFIG.unreachable_cost

    def _compute_dist_matrix(
            self, key_nodes: list[tuple[float, float]],
    ) -> dict[tuple[float, float], dict[tuple[float, float], float]]:
        """All-pairs shortest paths over `key_nodes` only.

        Returns dict-of-dicts. dist[n][n] = 0.0 self-entries are filled
        in so the solver doesn't KeyError when two ride endpoints snap
        to the same PRM node.
        """
        unique = list(dict.fromkeys(key_nodes))     # de-dupe, keep order
        dist: dict = {n: {n: 0.0} for n in unique}
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                d = self._astar(a, b)
                dist[a][b] = d
                dist[b][a] = d
        return dist

    # --- DFS route solver (extended from the prototype) ---
    def _solve_sequence(
            self,
            dist_matrix,
            pickups: list[tuple[float, float]],
            dropoffs: list[tuple[float, float]],
            robot_start: tuple[float, float],
            capacity: int,
            initial_visited_pickups: frozenset[int] = frozenset(),
            initial_load: int = 0,
    ):
        """Branch-and-bound DFS over (load, picked, dropped, location).

        Extended from the prototype with `initial_visited_pickups` +
        `initial_load` so passengers already in the cab (carried over
        from a previous leg) are not re-picked-up and are correctly
        counted against capacity from the start.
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

    # --- replan orchestration ---
    def _plan_inputs(self):
        """Snap and dedupe the inputs the solver needs.

        Returns (robot_snap, pending_rides, carried_rides, plan_key) or
        None if there's nothing to do or snapping failed.

        - pending_rides: list of (label, pickup_snap, dropoff_snap)
            for rides in game_state.rides not currently in our cab.
        - carried_rides: list of (label, pickup_snap, dropoff_snap)
            for rides in taxi_state.rides (only dropoffs matter, but we
            still snap pickup for completeness).
        - plan_key: hashable signature of all of the above.
        """
        robot_snap = self._snap_to_prm(self.robot_pose.pose.position)
        if robot_snap is None:
            return None

        # Carried: from taxi_state.
        carried_raw = (self.taxi_state.rides
                       if self.taxi_state is not None else [])
        carried_keys: set[tuple[float, float, float, float]] = set()
        carried = []
        for j, r in enumerate(carried_raw):
            pu = self._snap_to_prm(r.start_point)
            do = self._snap_to_prm(r.end_point)
            if pu is None or do is None:
                continue
            pu_true = (r.start_point.x, r.start_point.y)
            do_true = (r.end_point.x, r.end_point.y)
            carried.append((f'C{j}', pu, do, pu_true, do_true))
            carried_keys.add(pu_true + do_true)

        # Pending: from game_state, minus anything already in the cab
        # (in case the game keeps a ride in both lists).
        pending = []
        for j, r in enumerate(self.game_state.rides):
            k = (r.start_point.x, r.start_point.y,
                 r.end_point.x, r.end_point.y)
            if k in carried_keys:
                continue
            pu = self._snap_to_prm(r.start_point)
            do = self._snap_to_prm(r.end_point)
            if pu is None or do is None:
                continue
            pu_true = (r.start_point.x, r.start_point.y)
            do_true = (r.end_point.x, r.end_point.y)
            pending.append((f'P{j}', pu, do, pu_true, do_true))

        if not carried and not pending:
            return None     # nothing to plan

        # Hashable signature. Intentionally does *not* include robot_snap:
        # once a plan is built, executing it leg-by-leg stays optimal until
        # something about the world changes (PRM, pending rides, or what's
        # in the cab). Re-optimizing on every leg-end would just rediscover
        # the same sequence. Replanning happens when this key changes.
        key = (
            tuple((p[1], p[2]) for p in carried),
            tuple((p[1], p[2]) for p in pending),
            len(self.adj),    # graph version proxy
        )
        return robot_snap, pending, carried, key

    def _replan(self, robot_snap, pending, carried, key) -> None:
        """Recompute the route plan and cache it."""
        # Solver's parallel pickups[]/dropoffs[] arrays. Carried first
        # so we can pre-mark their pickups as visited.
        all_rides = carried + pending
        pickups  = [r[1] for r in all_rides]
        dropoffs = [r[2] for r in all_rides]
        labels   = {i: r[0] for i, r in enumerate(all_rides)}
        # Parallel arrays of true (unsnapped) ride endpoints, indexed by
        # ride_idx; used in tick() to orient goals toward the passenger.
        self.true_pickups  = [r[3] for r in all_rides]
        self.true_dropoffs = [r[4] for r in all_rides]

        # Key nodes for the distance matrix: robot + every pickup +
        # every dropoff. de-duped inside _compute_dist_matrix.
        key_nodes = [robot_snap, *pickups, *dropoffs]
        dist = self._compute_dist_matrix(key_nodes)

        initial_visited = frozenset(range(len(carried)))
        initial_load    = len(carried)

        best_dist, best_seq = self._solve_sequence(
            dist, pickups, dropoffs, robot_snap,
            BRAIN_CONFIG.capacity,
            initial_visited_pickups=initial_visited,
            initial_load=initial_load,
        )

        self.plan_seq    = best_seq
        self.plan_cost   = best_dist
        self.plan_key    = key
        self.plan_cursor = 1    # skip the synthetic 'start' entry
        self.plan_labels = labels
        if best_seq is None:
            self.get_logger().warn(
                f'solver returned no plan ({len(all_rides)} rides)')
        else:
            self.get_logger().info(
                f'replanned: {len(all_rides)} rides, '
                f'{len(best_seq) - 1} steps, cost={best_dist:.2f}')

    # --- publishing ---
    def _publish_status(self) -> None:
        """Emit live telemetry JSON on /brain/status. See dashboard brain panel."""
        now_ns = self.get_clock().now().nanoseconds

        # --- plan dict (or None if no plan) ---
        plan_dict = None
        if self.plan_seq is not None:
            seq_out = []
            for (kind, idx, node) in self.plan_seq:
                seq_out.append({
                    'kind':  kind,
                    'label': self.plan_labels.get(idx, '') if idx >= 0 else '',
                    'x':     float(node[0]),
                    'y':     float(node[1]),
                    'idx':   int(idx),
                })
            cost = (None if math.isinf(self.plan_cost) else float(self.plan_cost))
            plan_dict = {
                'cost':   cost,
                'cursor': int(self.plan_cursor),
                'seq':    seq_out,
            }

        # --- current target (next plan step, oriented as in tick()) ---
        target = None
        if (self.plan_seq is not None
                and 0 < self.plan_cursor < len(self.plan_seq)):
            kind, idx, node = self.plan_seq[self.plan_cursor]
            true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                       else self.true_dropoffs[idx] if kind == 'dropoff'
                       else None)
            theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
                     if true_pt is not None else 0.0)
            target = {
                'kind':      kind,
                'label':     self.plan_labels.get(idx, '') if idx >= 0 else '',
                'x':         float(node[0]),
                'y':         float(node[1]),
                'theta_deg': math.degrees(theta),
            }

        # --- game scoreboard ---
        game = None
        if self.game_state is not None:
            time_left = None
            tl = getattr(self.game_state, 'game_time_left', None)
            if tl is not None:
                time_left = float(tl.sec) + float(tl.nanosec) * 1e-9
            score = None
            cab_labels: list[str] = []
            if self.taxi_state is not None:
                score = int(self.taxi_state.score)
                cab_labels = [f'C{j}' for j in range(len(self.taxi_state.rides))]
            game = {
                'score':            score,
                'rides_remaining':  len(self.game_state.rides),
                'time_left_s':      time_left,
                'cab':              cab_labels,
            }

        # --- recent pickups (ages relative to publish time) ---
        recent = [
            {
                'id':         p['id'],
                'age_s':      max(0.0, (now_ns - p['t_ns']) * 1e-9),
                'after_goal': p['after_goal'],
            }
            for p in self._recent_pickups
        ]

        goal_age = (None if self.goal_sent_ns == 0
                    else max(0.0, (now_ns - self.goal_sent_ns) * 1e-9))

        payload = {
            't_ns':                  now_ns,
            'play_game':             bool(BRAIN_CONFIG.play_game),
            'initialpose_received':  bool(self.initialpose_received),
            'leg_state':             self.leg_state,
            'leg_state_since_ns':    int(self._leg_state_since_ns),
            'goal_sent_age_s':       goal_age,
            'current_target':        target,
            'plan':                  plan_dict,
            'game':                  game,
            'graph': {
                'prm_nodes': len(self.adj),
                'prm_edges': sum(len(v) for v in self.adj.values()) // 2,
            },
            'recent_pickups':        recent,
        }
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.pub_status.publish(msg)

    def publish_goal(self, pt: Point, theta: float = 0.0) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = pt.x
        msg.pose.position.y = pt.y
        msg.pose.orientation.z = math.sin(0.5 * theta)
        msg.pose.orientation.w = math.cos(0.5 * theta)
        self.pub_goal.publish(msg)
        self.get_logger().info(
            f'sent goal: ({pt.x:.2f}, {pt.y:.2f}) '
            f'theta={math.degrees(theta):.0f}deg')

    def publish_rides_markers(self) -> None:
        """Pub a MarkerArray showing every ride: pickup + dropoff dots in
        distinct colors and a numbered text label next to each.
        """
        if not BRAIN_CONFIG.play_game:
            return
        if self.game_state is None:
            return

        mc = MarkersCreator(self)
        # Wipe previous markers first so vanished rides disappear.
        mc.add(MarkersCreator.delete_all().markers[0])

        rides = self.game_state.rides
        pickup_pts  = [(r.start_point.x, r.start_point.y) for r in rides]
        dropoff_pts = [(r.end_point.x,   r.end_point.y)   for r in rides]
        if pickup_pts:
            mc.add_sphere_list(
                pickup_pts, ns='rides_pickup',
                color=GREEN, radius=DOT_RADIUS)
            mc.add_sphere_list(
                dropoff_pts, ns='rides_dropoff',
                color=ORANGE, radius=DOT_RADIUS)
        for i, (pu, do) in enumerate(zip(pickup_pts, dropoff_pts)):
            mc.add_text(
                f'P{i}', pu[0] + LABEL_OFFSET, pu[1],
                ns='rides_pickup_lbl',  id=i, color=GREEN,  size=LABEL_SIZE)
            mc.add_text(
                f'D{i}', do[0] + LABEL_OFFSET, do[1],
                ns='rides_dropoff_lbl', id=i, color=ORANGE, size=LABEL_SIZE)

        mc.publish(self.pub_rides)

    def publish_marker(self, pt: Point) -> None:
        """Pub the current-target dot at pt (red sphere, /brain_target_marker)."""
        mc = MarkersCreator(self)
        mc.add_sphere_list(
            [(pt.x, pt.y, 0.1)],
            ns='brain_target', color=RED, radius=0.125)
        mc.publish(self.pub_marker)


def main():
    rclpy.init()
    node = BrainNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
