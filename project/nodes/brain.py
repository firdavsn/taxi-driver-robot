#!/usr/bin/env python3
"""
brain.py

High-level strategy node (thin ROS shell over BrainLogic FSM).

Node:        /brain
Subscribe:   game_state               game_msgs/GameState
             taxi_state               game_msgs/TaxiState
             pose_estimate            geometry_msgs/PoseStamped
             /prm_samples_markers     visualization_msgs/MarkerArray
             initialpose              geometry_msgs/PoseWithCovarianceStamped
             /picked_up               std_msgs/Int64
             /ride_standoff_map       std_msgs/Float64MultiArray
             /loc_ready               std_msgs/Bool
             robot_detections         geometry_msgs/PoseArray
             /force_restrategize      std_msgs/String
Publish:     planner_goal_pose        geometry_msgs/PoseStamped
             /brain_target_marker     visualization_msgs/MarkerArray
             /brain_rides_marker      visualization_msgs/MarkerArray
             /brain_plan_markers      visualization_msgs/MarkerArray
             /brain_free_factor_markers visualization_msgs/MarkerArray
             brain/status             std_msgs/String (JSON)
             brain/fsm_state          std_msgs/String
             ready                    std_msgs/Bool (latched)

See docs/brain-node-architecture.md for callback/tick split and event model.
"""
import collections
import json
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, PoseArray, Vector3
from std_msgs.msg import Bool, ColorRGBA, Float64MultiArray, Int64, String
from visualization_msgs.msg import Marker, MarkerArray

from game_msgs.msg import GameState, TaxiState

from project.config import BRAIN_CONFIG, BRAIN_LOGIC_CONFIG
from project.lowlevel.brain_logic import (
    BrainLogic, Ride, WorldSnapshot, Events, build_wire_payload, msg_to_ride,
    _snap_to_prm)
from project.nodes.util import GREEN, MarkersCreator, ORANGE, RED, WHITE

# ---- RViz ride marker sizing ----
DOT_RADIUS   = 0.05   # sphere radius [m] (dot ⌀ = 0.10 m)
LABEL_SIZE   = 0.22   # text height [m]
LABEL_OFFSET = 0.18   # horizontal nudge from dot centre to label [m]


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain')

        # cfg_brain: ROS-side (tick rate, play_game). logic: solver (capacity, discount, …).
        self.cfg_brain = BRAIN_CONFIG
        self.logic     = BrainLogic(BRAIN_LOGIC_CONFIG)

        # ---- Cached ROS messages (None until first msg arrives) ----
        self.game_state: GameState | None = None
        # recv timestamp [s] -- ages ride time_left for live countdowns
        self._game_state_rx_s: float | None = None
        self.taxi_state: TaxiState | None = None
        self.robot_pose: PoseStamped | None = None

        # PRM graph -- rebuilt into prm_adj by _rebuild_graph() on each cb_prm
        self.prm_nodes: list[tuple[float, float]] = []
        self.prm_edges_raw: list[tuple[tuple[float, float],
                                       tuple[float, float]]] = []
        self.prm_adj: dict[tuple[float, float],
                           list[tuple[tuple[float, float], float]]] = {}

        # raw ride coord → standoff PRM node (from /ride_standoff_map / plan.py)
        # -- passed to _build_snapshot so brain_logic uses the exact inserted node
        self.standoff_map: dict[tuple[float, float], tuple[float, float]] = {}
        # Latched True on first /initialpose; never resets.
        self.initialpose_received: bool = False

        self.other_robot_poses: list[tuple[float, float]] = []

        # ---- Pending edge events (set by cbs, drained once per tick) ----
        self._pending_new_initialpose: bool = False
        self._pending_last_pickup_t_s: float | None = None
        self._pending_last_pickup_id:  int | None   = None
        # (reason, blacklist) or None -- from /force_restrategize
        self._pending_force_restrategize: tuple[str, bool] | None = None

        # Ring buffer: last 5 /picked_up detections for dashboard.
        # Each entry: {'id': int, 't_ns': int, 'after_goal': bool}.
        # after_goal=True => scan arrived post-goal while DRIVING (valid pop condition).
        self._recent_pickups: collections.deque = collections.deque(maxlen=5)

        # ---- Subscriptions ----
        _latched = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.create_subscription(GameState, 'game_state', self.cb_game, 10)
        self.create_subscription(TaxiState, 'taxi_state', self.cb_taxi, 10)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            Float64MultiArray, '/prm_graph', self.cb_prm_graph, _latched)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        self.create_subscription(Int64, '/picked_up', self.cb_pickup, 10)
        self.create_subscription(
            Float64MultiArray, '/ride_standoff_map', self.cb_standoff_map, _latched)
        self.create_subscription(
            Bool, '/loc_ready', self.cb_loc_ready, _latched)
        self.create_subscription(PoseArray, 'robot_detections', self.cb_detections, 10)
        self.create_subscription(
            String, '/force_restrategize', self.cb_force_restrategize, 1)

        # ---- Publishers ----
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        self.pub_marker = self.create_publisher(
            MarkerArray, '/brain_target_marker', 10)
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)
        self.pub_plan = self.create_publisher(
            MarkerArray, '/brain_plan_markers', 10)
        self.pub_free_factors = self.create_publisher(
            MarkerArray, '/brain_free_factor_markers', 10)
        self.pub_status = self.create_publisher(String, 'brain/status', 10)
        # Autodrive subscribes to suppress wall repulsion during DETECT.
        self.pub_fsm_state = self.create_publisher(String, 'brain/fsm_state', 10)
        self._last_published_fsm: str = ''
        # Latched -- late subscribers (e.g. game server restart) still receive it.
        self.pub_ready = self.create_publisher(
            Bool, 'ready',
            QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1))

        # tick_hz default 2 Hz
        self.create_timer(1.0 / self.cfg_brain.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={self.cfg_brain.play_game}); '
            'waiting for /initialpose before issuing goals')

    # -----------------------------------------------------------------------
    # Callbacks -- store data only, never call logic or publish goals
    # -----------------------------------------------------------------------

    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg
        self._game_state_rx_s = self.get_clock().now().nanoseconds * 1e-9
        self.publish_rides_markers()

    def cb_taxi(self, msg: TaxiState) -> None:
        self.taxi_state = msg
        self.publish_rides_markers()

    def cb_pose(self, msg: PoseStamped) -> None:
        self.robot_pose = msg

    def cb_prm_graph(self, msg: Float64MultiArray) -> None:
        """Decode /prm_graph Float64MultiArray and rebuild adjacency graph.

        Format: [n_nodes, x0, y0, ..., n_edges, ax0, ay0, bx0, by0, ...]
        """
        d = msg.data
        if len(d) < 1:
            return
        idx = 0
        n_nodes = int(d[idx]); idx += 1
        if len(d) < idx + 2 * n_nodes + 1:
            return
        self.prm_nodes = [(d[idx + 2 * i], d[idx + 2 * i + 1]) for i in range(n_nodes)]
        idx += 2 * n_nodes
        n_edges = int(d[idx]); idx += 1
        if len(d) < idx + 4 * n_edges:
            return
        self.prm_edges_raw = [
            ((d[idx + 4 * i], d[idx + 4 * i + 1]), (d[idx + 4 * i + 2], d[idx + 4 * i + 3]))
            for i in range(n_edges)
        ]
        self._rebuild_graph()

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """Latch initialpose_received and raise _pending_new_initialpose edge event."""
        if not self.initialpose_received:
            self.get_logger().info('initialpose received; brain active')
        self.initialpose_received = True
        self._pending_new_initialpose = True

    def cb_pickup(self, msg: Int64) -> None:
        """Store ArUco detection as pending event; plan-step-pop logic is in step().

        Two scans btwn ticks collapse to one -- only the later timestamp survives.
        after_goal=True => scan arrived post-goal while DRIVING (valid pop condition).
        """
        now_s = self.get_clock().now().nanoseconds * 1e-9
        self._pending_last_pickup_t_s = now_s
        self._pending_last_pickup_id  = int(msg.data)
        after_goal = self.logic.fsm == 'DRIVING' and now_s > self.logic.goal_sent_s
        self._recent_pickups.append({
            'id':         int(msg.data),
            't_ns':       int(now_s * 1e9),
            'after_goal': after_goal,
        })
        self.get_logger().info(
            f'/picked_up id={msg.data} (fsm={self.logic.fsm}, '
            f'after_goal={after_goal})')

    def cb_standoff_map(self, msg: Float64MultiArray) -> None:
        """Receive the raw→standoff node mapping published by plan.py."""
        d = msg.data
        self.standoff_map = {
            (d[i], d[i + 1]): (d[i + 2], d[i + 3])
            for i in range(0, len(d) - 3, 4)
        }

    def cb_detections(self, msg: PoseArray) -> None:
        """Cache (x, y) map-frame positions of detected robots; list replaced wholesale."""
        self.other_robot_poses = [
            (p.position.x, p.position.y) for p in msg.poses
        ]
        self.logic.update_blocked_points(self.other_robot_poses, time.monotonic(), adj=self.prm_adj)

    def cb_loc_ready(self, msg: Bool) -> None:
        if msg.data:
            self.logic.set_loc_ready()

    def cb_force_restrategize(self, msg: String) -> None:
        """Parse '{reason}|{blacklist}' and store as a pending event."""
        parts = msg.data.split('|', 1)
        if len(parts) != 2:
            self.get_logger().warn(
                f'malformed /force_restrategize: {msg.data!r}')
            return
        reason, blacklist_str = parts
        blacklist = blacklist_str.strip() == 'True'
        self._pending_force_restrategize = (reason, blacklist)

    # -----------------------------------------------------------------------
    # PRM graph construction
    # -----------------------------------------------------------------------

    def _rebuild_graph(self) -> None:
        """Build prm_adj from prm_nodes + prm_edges_raw; rounds coords to 4dp to bridge float drift."""
        self.prm_adj = {n: [] for n in self.prm_nodes}
        # Rounded-key lookup so edge endpoints match nodes despite float drift.
        idx: dict[tuple[int, int], tuple[float, float]] = {}
        for n in self.prm_nodes:
            idx[(round(n[0], 4), round(n[1], 4))] = n
        added = 0
        for (a, b) in self.prm_edges_raw:
            na = idx.get((round(a[0], 4), round(a[1], 4)))
            nb = idx.get((round(b[0], 4), round(b[1], 4)))
            if na is None or nb is None or na == nb:
                continue  # endpoint not in node list or self-loop; skip
            w = math.hypot(na[0] - nb[0], na[1] - nb[1])
            self.prm_adj[na].append((nb, w))
            self.prm_adj[nb].append((na, w))
            added += 1
        self._log_throttled(
            f'PRM graph: {len(self.prm_adj)} nodes, {added} edges')

    def _log_throttled(self, msg: str) -> None:
        """Log at most once per 3 s, or immediately when message changes."""
        now = self.get_clock().now().nanoseconds
        prev_t, prev_msg = getattr(self, '_log_state', (0, ''))
        if msg != prev_msg or now - prev_t > 3_000_000_000:
            self.get_logger().info(msg)
            self._log_state = (now, msg)

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------

    def tick(self) -> None:
        """Decision loop at tick_hz: telemetry → guard → snapshot → drain → step → apply."""
        # Telemetry first -- dashboard stays live even on early return.
        self._publish_telemetry()
        current_fsm = self.logic.fsm
        if current_fsm != self._last_published_fsm:
            self.pub_fsm_state.publish(String(data=current_fsm))
            self._last_published_fsm = current_fsm
        self._publish_plan_markers()
        self._publish_free_factor_markers()
        if not self.cfg_brain.play_game:
            return
        snapshot = self._build_snapshot()
        if snapshot is None:
            # Missing robot_pose or game_state -- can't plan yet.
            return
        events = self._drain_events()
        try:
            action = self.logic.step(snapshot, events, self.get_logger())
        except Exception as exc:
            self.get_logger().error(f'step() raised {type(exc).__name__}: {exc}',
                                    throttle_duration_sec=2.0)
            return
        self._apply_action(action)

    def _build_snapshot(self) -> 'WorldSnapshot | None':
        """Package cached msgs into a ROS-free WorldSnapshot; None if pose/game_state absent.

        age_s ages ride time_left by game_state msg staleness; 0.0 on cold-start
        (avoids epoch-sized ages before first cb_game).
        """
        if self.robot_pose is None or self.game_state is None:
            return None
        pose_xy = (self.robot_pose.pose.position.x,
                   self.robot_pose.pose.position.y)

        now_s = self.get_clock().now().nanoseconds * 1e-9
        age_s = (0.0 if self._game_state_rx_s is None
                 else max(0.0, now_s - self._game_state_rx_s))
        game_rides = [msg_to_ride(r, age_s) for r in self.game_state.rides]
        cab_rides  = ([msg_to_ride(r, age_s) for r in self.taxi_state.rides]
                      if self.taxi_state is not None else [])
        return WorldSnapshot(
            now_s                = now_s,
            pose                 = pose_xy,
            world                = None,       # not yet wired
            prm_nodes            = self.prm_nodes,
            prm_adj              = self.prm_adj,
            standoff_map         = self.standoff_map,
            game_rides           = game_rides,
            cab_rides            = cab_rides,
            initialpose_received = self.initialpose_received,
            other_robots         = self.other_robot_poses)

    def _drain_events(self) -> Events:
        """Move pending edge events into Events and clear; each event fires exactly once per tick."""
        ev = Events(
            new_initialpose     = self._pending_new_initialpose,
            last_pickup_t_s     = self._pending_last_pickup_t_s,
            last_pickup_id      = self._pending_last_pickup_id,
            force_restrategize  = self._pending_force_restrategize)
        self._pending_new_initialpose    = False
        self._pending_last_pickup_t_s    = None
        self._pending_last_pickup_id     = None
        self._pending_force_restrategize = None
        return ev

    def _apply_action(self, action) -> None:
        """Dispatch Action from logic.step(): send_goal → pub goal+marker; noop → throttled log."""
        if action.kind == 'send_goal':
            self._publish_planner_goal(
                action.goal_x, action.goal_y, action.goal_theta)
            self._publish_brain_target_marker(action.goal_x, action.goal_y)
            if action.log:
                self.get_logger().info(action.log)
        elif action.kind == 'publish_ready':
            if action.log:
                self.get_logger().info(action.log)
        else:   # 'noop'
            if action.log:
                self._log_throttled(action.log)
        
        if self.cfg_brain.play_game and self.logic.ready_published:
            self.pub_ready.publish(Bool(data=True))

    # -----------------------------------------------------------------------
    # Publishing helpers
    # -----------------------------------------------------------------------

    def _publish_planner_goal(self, x: float, y: float, theta: float) -> None:
        """Publish PoseStamped to planner; orientation = pure yaw quat (qz=sin(θ/2), qw=cos(θ/2)).

        theta faces robot toward the unsnapped passenger location so camera sees the ArUco marker.
        """
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(0.5 * theta)
        msg.pose.orientation.w = math.cos(0.5 * theta)
        self.pub_goal.publish(msg)

    def _publish_brain_target_marker(self, x: float, y: float) -> None:
        """Publish red sphere in RViz at current goal."""
        mc = MarkersCreator(self)
        mc.add_sphere_list(
            [(x, y, 0.1)], ns='brain_target', color=RED, radius=0.04)
        mc.publish(self.pub_marker)

    def _publish_plan_markers(self) -> None:
        """Publish plan arrows in RViz; color = action type (green=pickup, orange=dropoff, white=abandon)."""
        mc = MarkersCreator(self)
        mc.add(MarkersCreator.delete_all().markers[0])

        plan = self.logic.plan_seq
        if not plan or self.robot_pose is None:
            self.pub_plan.publish(mc.build())
            return

        rp = self.robot_pose.pose.position
        nodes = [(rp.x, rp.y)] + [prm_node for _, _, prm_node in plan]
        actions = [kind for kind, _, _ in plan]  # action at nodes[1], nodes[2], ...
        color_map = {'pickup': GREEN, 'dropoff': ORANGE, 'abandon': WHITE}

        for idx, (a, b) in enumerate(zip(nodes, nodes[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 1e-6:
                continue
            theta = math.atan2(dy, dx)
            color = color_map.get(actions[idx], WHITE)
            mc.add_arrow(a[0], a[1], theta,
                         ns='plan_arrows', id=idx,
                         shaft_len=length, shaft_dia=0.04, head_dia=0.06,
                         color=color)

        self.pub_plan.publish(mc.build())

    def _publish_free_factor_markers(self) -> None:
        """Publish spheres at ride points; color RED→GREEN by free_factor (0=blocked, 1=clear)."""
        mc = MarkersCreator(self)
        mc.add(MarkersCreator.delete_all().markers[0])

        for uid, pt in enumerate(self.logic._point_blocked_at):
            ff = self.logic.free_factor_for(pt)
            m = Marker()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = 'map'
            m.ns = 'free_factors'
            m.id = uid
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(pt[0])
            m.pose.position.y = float(pt[1])
            m.pose.position.z = 0.05
            m.pose.orientation.w = 1.0
            d = 0.24  # sphere diameter 24 cm
            m.scale = Vector3(x=d, y=d, z=d)
            c = ColorRGBA()
            c.r = float(1.0 - ff)
            c.g = float(ff)
            c.b = 0.0
            c.a = 0.7
            m.color = c
            mc.add(m)

        self.pub_free_factors.publish(mc.build())

    def publish_rides_markers(self) -> None:
        """Publish ride dot/label markers; called from cb_game/cb_taxi for immediate RViz update.

        Green=pickup (P{i}), orange=dropoff (D{i}/C{i}). Labels stacked vertically per anchor
        (within 2 cm). delete_all() first so expired rides vanish cleanly.
        """
        if not self.cfg_brain.play_game:
            return
        if self.game_state is None and self.taxi_state is None:
            return

        game_msg_rides = self.game_state.rides if self.game_state is not None else []
        cab_msg_rides  = self.taxi_state.rides if self.taxi_state is not None else []

        # ensure_ride_ids called here because cb_game/cb_taxi fire before first tick()
        game_rides = [msg_to_ride(r) for r in game_msg_rides]
        cab_rides  = [msg_to_ride(r) for r in cab_msg_rides]
        self.logic.ensure_ride_ids(game_rides, cab_rides)

        mc = MarkersCreator(self)
        mc.add(MarkersCreator.delete_all().markers[0])

        game_pickups  = [r.start_point for r in game_rides]
        game_dropoffs = [r.end_point   for r in game_rides]
        cab_dropoffs  = [r.end_point   for r in cab_rides]

        if game_pickups:
            mc.add_sphere_list(
                game_pickups, ns='rides_pickup', color=GREEN, radius=DOT_RADIUS)
        if game_dropoffs or cab_dropoffs:
            mc.add_sphere_list(
                game_dropoffs + cab_dropoffs,
                ns='rides_dropoff', color=ORANGE, radius=DOT_RADIUS)

        # Stacked labels: rides w/ same anchor (2 cm grid) offset vertically by LABEL_DY.
        LABEL_DY = LABEL_SIZE
        stacks: dict[tuple[float, float], list[tuple[str, str, int, tuple]]] = {}
        for r in game_rides:
            i = self.logic._ride_ids.get(r.key, -1)
            ka = (round(r.start_point[0], 2), round(r.start_point[1], 2))
            kb = (round(r.end_point[0],   2), round(r.end_point[1],   2))
            stacks.setdefault(ka, []).append(
                ('rides_pickup_lbl',  f'P{i}', i, r.start_point))
            stacks.setdefault(kb, []).append(
                ('rides_dropoff_lbl', f'D{i}', i, r.end_point))
        for r in cab_rides:
            i = self.logic._ride_ids.get(r.key, -1)
            kb = (round(r.end_point[0], 2), round(r.end_point[1], 2))
            # id offset 10000+i prevents C{i} collision w/ D{i} in same ns
            stacks.setdefault(kb, []).append(
                ('rides_dropoff_lbl', f'C{i}', 10000 + i, r.end_point))
        for labels in stacks.values():
            for k, (ns, txt, idx, anchor) in enumerate(labels):
                color = GREEN if ns == 'rides_pickup_lbl' else ORANGE
                mc.add_text(
                    txt, anchor[0] + LABEL_OFFSET, anchor[1] + k * LABEL_DY,
                    ns=ns, id=idx, color=color, size=LABEL_SIZE)

        # Cyan dots at actual nav nodes + line from raw→snapped; standoff_map checked first
        # so dots are stable across PRM rebuilds (vs nearest-sample snap jumping).
        CYAN = (0.0, 1.0, 1.0, 1.0)
        if self.prm_nodes:
            prm_set = set(self.prm_nodes)

            def _snap_viz(raw):
                node = self.standoff_map.get(raw)
                if node is not None and node in prm_set:
                    return node
                return _snap_to_prm(raw, self.prm_nodes)

            snap_nodes: list[tuple[float, float]] = []
            raw_pts:    list[tuple[float, float]] = []
            for r in game_rides:
                for raw in (r.start_point, r.end_point):
                    snapped = _snap_viz(raw)
                    if snapped is not None:
                        snap_nodes.append(snapped)
                        raw_pts.append(raw)
            for r in cab_rides:
                snapped = _snap_viz(r.end_point)
                if snapped is not None:
                    snap_nodes.append(snapped)
                    raw_pts.append(r.end_point)
            if snap_nodes:
                mc.add_sphere_list(
                    snap_nodes, ns='rides_snap_node',
                    color=CYAN, radius=DOT_RADIUS * 1.5)
                mc.add_line_list(
                    raw_pts, snap_nodes,
                    ns='rides_snap_line', color=CYAN, width=0.01)

        mc.publish(self.pub_rides)

    # -----------------------------------------------------------------------
    # Telemetry
    # -----------------------------------------------------------------------

    def _publish_telemetry(self) -> None:
        """Publish brain/status JSON; allow_nan=False raises on inf/-inf (plan_score sanitised)."""
        game_rides = ([msg_to_ride(r) for r in self.game_state.rides]
                      if self.game_state is not None else [])
        cab_rides  = ([msg_to_ride(r) for r in self.taxi_state.rides]
                      if self.taxi_state is not None else [])
        logic_tel = self.logic.telemetry(game_rides, cab_rides)
        brain_state = {
            'play_game':            self.cfg_brain.play_game,
            'initialpose_received': self.initialpose_received,
            'goal_sent_s':          self.logic.goal_sent_s,
            'game':                 self._build_game_telemetry(),
            'recent_pickups':       self._build_recent_pickups_payload(),
            'prm_node_count':       len(self.prm_adj),
            # each undirected edge appears twice in prm_adj; //2 = true edge count
            'prm_edge_count':       sum(len(v) for v in self.prm_adj.values()) // 2,
        }
        now_ns  = self.get_clock().now().nanoseconds
        payload = build_wire_payload(logic_tel, brain_state, now_ns)
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.pub_status.publish(msg)

    def _build_game_telemetry(self) -> dict | None:
        """Build 'game' sub-dict; None if game_state absent. score from taxi_state (server sends it there)."""
        if self.game_state is None:
            return None
        time_left = None
        tl = getattr(self.game_state, 'game_time_left', None)
        if tl is not None:
            time_left = float(tl.sec) + float(tl.nanosec) * 1e-9
        score = None
        cab_labels: list[str] = []
        if self.taxi_state is not None:
            score = int(self.taxi_state.score)
            cab_labels = [f'C{j}' for j in range(len(self.taxi_state.rides))]
        return {
            'score':           score,
            'rides_remaining': len(self.game_state.rides),
            'time_left_s':     time_left,
            'cab':             cab_labels,
        }

    def _build_recent_pickups_payload(self) -> list[dict]:
        """Serialize recent-pickups ring buffer; converts t_ns → age_s for dashboard display."""
        now_ns = self.get_clock().now().nanoseconds
        return [{'id':         p['id'],
                 'age_s':      max(0.0, (now_ns - p['t_ns']) * 1e-9),
                 'after_goal': p['after_goal']}
                for p in self._recent_pickups]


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
