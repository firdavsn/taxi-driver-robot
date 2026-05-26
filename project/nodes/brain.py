#!/usr/bin/env python3
"""brain.py -- high-level strategy node.

Computes an optimal pickup/dropoff sequence (DFS over the planner's PRM
graph) and hands the next waypoint as a single goal pose to the planner.
Waits for /autodrive_status DONE/GAVE_UP before sending another goal, so
the planner finishes one waypoint before getting the next one.

Stays idle until the user has set an initial pose in RViz (i.e. until a
/initialpose message arrives), so we don't fire off goals from a default
robot-at-origin pose estimate.
"""
import heapq
import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Int32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from game_msgs.msg import GameState, TaxiState

from project.config import BRAIN_CONFIG

# /autodrive_status state enum (mirrors autodrive.py:66).
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4

# Ride viz: small sphere at the point, label nudged to the side so the dot
# and the text don't overlap in a top-down RViz view.
DOT_DIAM      = 0.10                 # m -- sphere diameter
PICKUP_COLOR  = (0.2, 0.9, 0.2)      # green
DROPOFF_COLOR = (1.0, 0.5, 0.1)      # orange
LABEL_SIZE    = 0.22                 # m -- text height
LABEL_OFFSET  = 0.18                 # m -- horizontal nudge off the dot

# Legend: single multi-line text marker in the map frame, off to the side
# of the play area. Shows everything game-related in one place: clock,
# score, per-ride price + time-left, and the brain's current pick.
LEGEND_POS  = (-1.2, 1.5, 0.0)     # map-frame (x, y, z); tweak to taste
LEGEND_SIZE = 0.12                 # text height [m]
LEGEND_COLOR = (1.0, 1.0, 0.2)     # yellow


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
        self.goal_in_flight: bool = False
        # Last snapped node sent as a goal. Used to suppress redundant
        # republishing when the plan didn't advance.
        self.last_goal_pt: tuple[float, float] | None = None

        # --- plan cache ---
        # plan_seq is a list of (kind, ride_label_idx, node) tuples where
        # kind is 'start' | 'pickup' | 'dropoff'. plan_seq[0] is always
        # ('start', -1, robot_snap). Plan executes one step per leg.
        self.plan_seq: list[tuple[str, int, tuple[float, float]]] | None = None
        self.plan_cost: float = float('inf')
        # plan_key is the hashable signature of the inputs that produced
        # plan_seq. If the current inputs hash to a different key, we
        # replan; otherwise we serve the cached plan.
        self.plan_key: tuple | None = None
        # Cursor = index of the *next* action in plan_seq to execute.
        # Starts at 1 (skip the synthetic 'start' entry); advances on
        # autodrive DONE/GAVE_UP.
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
            Int32MultiArray, 'autodrive_status', self.cb_status, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)

        # Publishers.
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        self.pub_marker = self.create_publisher(
            Marker, '/brain_target_marker', 10)
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)
        self.pub_legend = self.create_publisher(
            Marker, '/brain_legend_marker', 10)

        self.create_timer(1.0 / BRAIN_CONFIG.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={BRAIN_CONFIG.play_game}); '
            'waiting for /initialpose before issuing goals')

    # --- callbacks: stash latest ---
    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg
        self.publish_rides_markers()
        self.publish_legend()

    def cb_taxi(self, msg: TaxiState) -> None:
        self.taxi_state = msg
        self.publish_legend()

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
        # Cancel any in-flight goal so a fresh calibration starts clean.
        self.goal_in_flight = False

    def cb_status(self, msg: Int32MultiArray) -> None:
        if not msg.data:
            return
        state = int(msg.data[0])
        if self.goal_in_flight and state in (S_DONE, S_GAVE_UP):
            self.goal_in_flight = False
            # Clear last_goal_pt so the next tick will (re)publish the
            # next leg's goal even if it snaps to the same PRM node as
            # the leg we just finished (otherwise the dedup check would
            # skip publishing and we'd hang).
            self.last_goal_pt = None
            # Advance the cursor; the next tick will pick the new action
            # (and likely replan from the new robot pose / ride set).
            if self.plan_seq is not None:
                self.plan_cursor = min(self.plan_cursor + 1,
                                       len(self.plan_seq))
            self.get_logger().info(
                f'arrived (state={state}); cursor={self.plan_cursor}')

    # --- main loop ---
    def tick(self) -> None:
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
        if self.goal_in_flight:
            return

        # Build the would-be inputs and only replan if they changed.
        inputs = self._plan_inputs()
        if inputs is None:
            return    # snap failed or no rides to act on
        robot_snap, pending, carried, key = inputs
        if key != self.plan_key:
            self._replan(robot_snap, pending, carried, key)
            # Republish the legend so the new plan shows up promptly.
            self.publish_legend()

        if self.plan_seq is None or self.plan_cursor >= len(self.plan_seq):
            # Nothing more to do (empty plan or all actions done). Idle.
            return

        # Send the action at the current cursor as a goal.
        _, _, node = self.plan_seq[self.plan_cursor]
        if self.last_goal_pt is not None:
            lx, ly = self.last_goal_pt
            tol = BRAIN_CONFIG.goal_dedup_tol_m
            if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
                # Same node we already commanded -- mark in-flight and
                # wait for the planner to finish; don't spam republishes.
                self.goal_in_flight = True
                return

        send_pt = Point(x=node[0], y=node[1], z=0.0)
        self.publish_goal(send_pt)
        self.publish_marker(send_pt)
        self.last_goal_pt = node
        self.goal_in_flight = True
        kind, idx, _ = self.plan_seq[self.plan_cursor]
        label = self.plan_labels.get(idx, f'#{idx}')
        self.get_logger().info(
            f'step {self.plan_cursor}/{len(self.plan_seq) - 1}: '
            f'{kind} {label} @ ({node[0]:.2f}, {node[1]:.2f})')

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
        # Any cached plan is now invalid (graph changed).
        self.plan_key = None
        self.plan_seq = None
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
            carried.append((f'C{j}', pu, do))
            carried_keys.add(
                (r.start_point.x, r.start_point.y,
                 r.end_point.x, r.end_point.y))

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
            pending.append((f'P{j}', pu, do))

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
    def publish_goal(self, pt: Point) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = pt.x
        msg.pose.position.y = pt.y
        msg.pose.orientation.w = 1.0
        self.pub_goal.publish(msg)
        self.get_logger().info(f'sent goal: ({pt.x:.2f}, {pt.y:.2f})')

    def publish_rides_markers(self) -> None:
        """Pub a MarkerArray showing every ride: up-arrow at pickup,
        down-arrow at dropoff, numbered text label for each. All markers
        share a color; the number distinguishes passengers.
        """
        if not BRAIN_CONFIG.play_game:
            return
        if self.game_state is None:
            return

        arr = MarkerArray()
        now = self.get_clock().now().to_msg()

        # Wipe previous markers first so vanished rides disappear.
        clear = Marker()
        clear.header.stamp = now
        clear.header.frame_id = 'map'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        for i, ride in enumerate(self.game_state.rides):
            arr.markers.append(self._dot_marker(
                ns='rides_pickup',  mid=i, pt=ride.start_point,
                color=PICKUP_COLOR, now=now))
            arr.markers.append(self._dot_marker(
                ns='rides_dropoff', mid=i, pt=ride.end_point,
                color=DROPOFF_COLOR, now=now))
            arr.markers.append(self._label_marker(
                ns='rides_pickup_lbl',  mid=i, pt=ride.start_point,
                text=f'P{i}', color=PICKUP_COLOR, now=now))
            arr.markers.append(self._label_marker(
                ns='rides_dropoff_lbl', mid=i, pt=ride.end_point,
                text=f'D{i}', color=DROPOFF_COLOR, now=now))

        self.pub_rides.publish(arr)

    def publish_legend(self) -> None:
        """One multi-line text marker that summarizes game state.

        Shows clock + score, the brain's current target, and one line
        per ride (index, price, seconds-until-drop, [carried?]). Positioned
        in the map frame at LEGEND_POS so it sits off to the side of the
        play area, not on top of the robot or the rides.
        """
        if not BRAIN_CONFIG.play_game:
            return
        if self.game_state is None:
            return

        lines: list[str] = []

        # Clock + score header.
        t_left = self._duration_to_s(self.game_state.game_time_left)
        score = self.taxi_state.current_score if self.taxi_state else 0
        lines.append(f'Time left: {t_left:5.1f}s')
        lines.append(f'Score:     {score}')

        # Set of (start, end) ride keys currently in the cab. Used to
        # tag rides we're carrying in the per-ride list. (TaxiState.rides
        # repeats Ride objects rather than indices, so we match on coords.)
        carried_keys: set[tuple[float, float, float, float]] = set()
        if self.taxi_state is not None:
            for r in self.taxi_state.rides:
                carried_keys.add(
                    (r.start_point.x, r.start_point.y,
                     r.end_point.x, r.end_point.y))

        # Per-ride detail (pending rides only -- carried ones get
        # repeated in the Plan: section with a [in cab] tag).
        if not self.game_state.rides:
            lines.append('(no rides)')
        else:
            lines.append('Rides:')
            game_t = self._time_to_s(self.game_state.game_time)
            for i, r in enumerate(self.game_state.rides):
                drop_t = self._time_to_s(r.drop_time)
                secs = max(0.0, drop_t - game_t)
                key = (r.start_point.x, r.start_point.y,
                       r.end_point.x, r.end_point.y)
                carry = ' [in cab]' if key in carried_keys else ''
                lines.append(
                    f'  P{i}: ${r.price}  {secs:4.1f}s{carry}')

        # Plan section: remaining actions in the cached plan, with cost.
        if self.plan_seq is not None and len(self.plan_seq) > 1:
            lines.append(f'Plan (cost={self.plan_cost:.2f}):')
            for i in range(1, len(self.plan_seq)):
                kind, idx, _ = self.plan_seq[i]
                label = self.plan_labels.get(idx, f'#{idx}')
                tag = '>' if i == self.plan_cursor else ' '
                lines.append(f' {tag}{kind:<7s} {label}')
        else:
            lines.append('Plan: -')

        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.ns = 'brain_legend'
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = LEGEND_POS[0]
        m.pose.position.y = LEGEND_POS[1]
        m.pose.position.z = LEGEND_POS[2]
        m.pose.orientation.w = 1.0
        m.scale.z = LEGEND_SIZE
        m.color.r, m.color.g, m.color.b = LEGEND_COLOR
        m.color.a = 1.0
        m.text = '\n'.join(lines)
        self.pub_legend.publish(m)

    @staticmethod
    def _time_to_s(t) -> float:
        return t.sec + t.nanosec * 1e-9

    @staticmethod
    def _duration_to_s(d) -> float:
        return d.sec + d.nanosec * 1e-9

    def _dot_marker(self, ns: str, mid: int, pt: Point,
                    color: tuple[float, float, float], now) -> Marker:
        m = Marker()
        m.header.stamp = now
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = pt.x
        m.pose.position.y = pt.y
        m.pose.position.z = 0.0
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = DOT_DIAM
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 1.0
        return m

    def _label_marker(self, ns: str, mid: int, pt: Point,
                      text: str, color: tuple[float, float, float],
                      now) -> Marker:
        m = Marker()
        m.header.stamp = now
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        # Nudge the text off the dot so they don't overlap in top-down
        # view. The offset direction here is +x; in a top-down view that
        # places the label just east of the point.
        m.pose.position.x = pt.x + LABEL_OFFSET
        m.pose.position.y = pt.y
        m.pose.position.z = 0.0
        m.pose.orientation.w = 1.0
        m.scale.z = LABEL_SIZE
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 1.0
        m.text = text
        return m

    def publish_marker(self, pt: Point) -> None:
        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.ns = 'brain_target'
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = pt.x
        m.pose.position.y = pt.y
        m.pose.position.z = 0.1
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.25
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 1.0
        self.pub_marker.publish(m)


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
