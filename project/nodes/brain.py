#!/usr/bin/env python3
"""brain.py -- high-level strategy node (thin ROS shell).

All decision logic lives in project.lowlevel.brain_logic.BrainLogic (a
ROS-free FSM + route solver). This node only: caches incoming messages,
builds a WorldSnapshot + Events each tick, calls BrainLogic.step(), and
carries out the returned Action (send a planner goal / publish /ready /
noop). Telemetry for the dashboard is published every tick regardless of
gating so the panel stays live.

Stays idle until the user sets an initial pose in RViz (an /initialpose
message), so we don't fire goals from a default robot-at-origin estimate.
"""
import collections
import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Bool, Int64, String
from visualization_msgs.msg import MarkerArray

from game_msgs.msg import GameState, TaxiState

from project.config import BRAIN_CONFIG, BRAIN_LOGIC_CONFIG
from project.lowlevel.brain_logic import (
    BrainLogic, Ride, WorldSnapshot, Events, build_wire_payload)
from project.nodes.util import GREEN, MarkersCreator, ORANGE, RED

# Ride viz: small sphere at the point, label nudged to the side so the dot
# and the text don't overlap in a top-down RViz view.
DOT_RADIUS   = 0.05                 # m -- sphere radius (diameter = 0.10)
LABEL_SIZE   = 0.22                 # m -- text height
LABEL_OFFSET = 0.18                 # m -- horizontal nudge off the dot


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain')
        self.cfg_brain = BRAIN_CONFIG
        self.logic     = BrainLogic(BRAIN_LOGIC_CONFIG)

        # Latest-message caches.
        self.game_state: GameState | None = None
        self.taxi_state: TaxiState | None = None
        self.robot_pose: PoseStamped | None = None
        self.prm_nodes: list[tuple[float, float]] = []
        self.prm_edges_raw: list[tuple[tuple[float, float],
                                       tuple[float, float]]] = []
        self.prm_adj: dict[tuple[float, float],
                           list[tuple[tuple[float, float], float]]] = {}
        self.initialpose_received: bool = False

        # Pending edge-triggered events, drained once per tick.
        self._pending_new_initialpose: bool = False
        self._pending_last_pickup_t_s: float | None = None
        self._pending_last_pickup_id:  int | None   = None

        # Ring of last N /picked_up detections for dashboard telemetry.
        self._recent_pickups: collections.deque = collections.deque(maxlen=5)

        # Subscriptions.
        self.create_subscription(GameState, 'game_state', self.cb_game, 10)
        self.create_subscription(TaxiState, 'taxi_state', self.cb_taxi, 10)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            MarkerArray, '/prm_samples_markers', self.cb_prm, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        self.create_subscription(Int64, '/picked_up', self.cb_pickup, 10)

        # Publishers.
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        self.pub_marker = self.create_publisher(
            MarkerArray, '/brain_target_marker', 10)
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)
        self.pub_status = self.create_publisher(String, 'brain/status', 10)
        # /ready latched (TRANSIENT_LOCAL) so a late/restarted subscriber
        # still sees it. Published once after initialpose + PRM are ready.
        self.pub_ready = self.create_publisher(
            Bool, 'ready',
            QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1))

        self.create_timer(1.0 / self.cfg_brain.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={self.cfg_brain.play_game}); '
            'waiting for /initialpose before issuing goals')

    # --- callbacks: stash latest / record events ---------------------------

    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg
        self.publish_rides_markers()

    def cb_taxi(self, msg: TaxiState) -> None:
        self.taxi_state = msg
        # Cab rides feed dropoff markers too -- otherwise picked-up rides
        # vanish from RViz the moment they leave game_state.rides.
        self.publish_rides_markers()

    def cb_pose(self, msg: PoseStamped) -> None:
        self.robot_pose = msg

    def cb_prm(self, msg: MarkerArray) -> None:
        """Capture PRM nodes (prm_samples) + edges (prm_edges), rebuild adj.

        prm_edges is a LINE_LIST marker -- points come in pairs.
        """
        saw_nodes = False
        for m in msg.markers:
            if m.ns == 'prm_samples':
                self.prm_nodes = [(p.x, p.y) for p in m.points]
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
        # Latch the bool (FSM's first gate) AND raise the edge flag.
        if not self.initialpose_received:
            self.get_logger().info('initialpose received; brain active')
        self.initialpose_received = True
        self._pending_new_initialpose = True

    def cb_pickup(self, msg: Int64) -> None:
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

    # --- graph build --------------------------------------------------------

    def _rebuild_graph(self) -> None:
        """Build self.prm_adj from cached nodes + edges.

        Edge endpoints are matched to nodes via rounded-coordinate keys
        (the planner publishes endpoints equal to node coords; rounding
        guards against float drift).
        """
        self.prm_adj = {n: [] for n in self.prm_nodes}
        idx: dict[tuple[int, int], tuple[float, float]] = {}
        for n in self.prm_nodes:
            idx[(round(n[0], 4), round(n[1], 4))] = n
        added = 0
        for (a, b) in self.prm_edges_raw:
            na = idx.get((round(a[0], 4), round(a[1], 4)))
            nb = idx.get((round(b[0], 4), round(b[1], 4)))
            if na is None or nb is None or na == nb:
                continue
            w = math.hypot(na[0] - nb[0], na[1] - nb[1])
            self.prm_adj[na].append((nb, w))
            self.prm_adj[nb].append((na, w))
            added += 1
        self._log_throttled(
            f'PRM graph: {len(self.prm_adj)} nodes, {added} edges')

    def _log_throttled(self, msg: str) -> None:
        now = self.get_clock().now().nanoseconds
        prev_t, prev_msg = getattr(self, '_log_state', (0, ''))
        if msg != prev_msg or now - prev_t > 3_000_000_000:
            self.get_logger().info(msg)
            self._log_state = (now, msg)

    # --- main loop ----------------------------------------------------------

    def tick(self) -> None:
        # Telemetry FIRST so the dashboard panel stays live through every
        # early-return gate below.
        self._publish_telemetry()
        if not self.cfg_brain.play_game:
            return
        snapshot = self._build_snapshot()
        if snapshot is None:
            return
        events = self._drain_events()
        action = self.logic.step(snapshot, events)
        self._apply_action(action)

    def _build_snapshot(self) -> 'WorldSnapshot | None':
        if self.robot_pose is None or self.game_state is None:
            return None
        pose_xy = (self.robot_pose.pose.position.x,
                   self.robot_pose.pose.position.y)

        game_rides = [self._msg_to_ride(r) for r in self.game_state.rides]
        cab_rides  = ([self._msg_to_ride(r) for r in self.taxi_state.rides]
                      if self.taxi_state is not None else [])
        return WorldSnapshot(
            now_s                = self.get_clock().now().nanoseconds * 1e-9,
            pose                 = pose_xy,
            world                = None,
            prm_nodes            = self.prm_nodes,
            prm_adj              = self.prm_adj,
            game_rides           = game_rides,
            cab_rides            = cab_rides,
            initialpose_received = self.initialpose_received)

    def _drain_events(self) -> Events:
        ev = Events(
            new_initialpose = self._pending_new_initialpose,
            last_pickup_t_s = self._pending_last_pickup_t_s,
            last_pickup_id  = self._pending_last_pickup_id)
        self._pending_new_initialpose = False
        self._pending_last_pickup_t_s = None
        self._pending_last_pickup_id  = None
        return ev

    def _apply_action(self, action) -> None:
        if action.kind == 'send_goal':
            self._publish_planner_goal(
                action.goal_x, action.goal_y, action.goal_theta)
            self._publish_brain_target_marker(action.goal_x, action.goal_y)
            if action.log:
                self.get_logger().info(action.log)
        elif action.kind == 'publish_ready':
            if self.cfg_brain.play_game:
                self.pub_ready.publish(Bool(data=True))
            if action.log:
                self.get_logger().info(action.log)
        else:   # 'noop'
            if action.log:
                self._log_throttled(action.log)

    # --- publishing ---------------------------------------------------------

    def _publish_planner_goal(self, x: float, y: float, theta: float) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(0.5 * theta)
        msg.pose.orientation.w = math.cos(0.5 * theta)
        self.pub_goal.publish(msg)

    def _publish_brain_target_marker(self, x: float, y: float) -> None:
        mc = MarkersCreator(self)
        mc.add_sphere_list(
            [(x, y, 0.1)], ns='brain_target', color=RED, radius=0.04)
        mc.publish(self.pub_marker)

    def publish_rides_markers(self) -> None:
        """Pub every ride: pickup + dropoff dots in distinct colors with
        time-based stable labels (P/D/C share the same i per passenger).

        Renders outstanding rides (game_state.rides, P/D) AND in-cab rides
        (taxi_state.rides, C) so dropoffs stay visible after pickup. Labels
        sharing an ArUco anchor are stacked vertically to avoid z-fighting.
        """
        if not self.cfg_brain.play_game:
            return
        if self.game_state is None and self.taxi_state is None:
            return

        game_msg_rides = self.game_state.rides if self.game_state is not None else []
        cab_msg_rides  = self.taxi_state.rides if self.taxi_state is not None else []

        # Lift to Ride dataclasses so we can register them with the logic
        # before reading back stable ids (cb_game/cb_taxi can fire before
        # step() runs in the timer loop).
        game_rides = [self._msg_to_ride(r) for r in game_msg_rides]
        cab_rides  = [self._msg_to_ride(r) for r in cab_msg_rides]
        self.logic.ensure_ride_ids(game_rides, cab_rides)

        mc = MarkersCreator(self)
        # Wipe previous markers first so vanished rides disappear.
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

        # Stack labels per shared anchor. LABEL_DY ~= LABEL_SIZE so adjacent
        # rows touch but don't overlap. Anchor key rounded to 2cm so
        # near-identical coords (float drift) merge into one stack.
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
            # Marker id offset so C{i} doesn't collide with D{i} in the same ns.
            stacks.setdefault(kb, []).append(
                ('rides_dropoff_lbl', f'C{i}', 10000 + i, r.end_point))
        for labels in stacks.values():
            for k, (ns, txt, idx, anchor) in enumerate(labels):
                color = GREEN if ns == 'rides_pickup_lbl' else ORANGE
                mc.add_text(
                    txt, anchor[0] + LABEL_OFFSET, anchor[1] + k * LABEL_DY,
                    ns=ns, id=idx, color=color, size=LABEL_SIZE)

        mc.publish(self.pub_rides)

    @staticmethod
    def _msg_to_ride(r) -> Ride:
        sx, sy = r.start_point.x, r.start_point.y
        ex, ey = r.end_point.x,   r.end_point.y
        tl = r.ride_time_left
        return Ride(
            key=(sx, sy, ex, ey),
            start_point=(sx, sy), end_point=(ex, ey),
            price=float(getattr(r, 'price', 0.0)),
            time_left_s=float(tl.sec) + float(tl.nanosec) * 1e-9)

    # --- telemetry ----------------------------------------------------------

    def _publish_telemetry(self) -> None:
        # Lift the latest ROS msgs to Ride dataclasses so the logic can emit
        # per-ride stable labels parallel to the live msg arrays.
        game_rides = ([self._msg_to_ride(r) for r in self.game_state.rides]
                      if self.game_state is not None else [])
        cab_rides  = ([self._msg_to_ride(r) for r in self.taxi_state.rides]
                      if self.taxi_state is not None else [])
        logic_tel = self.logic.telemetry(game_rides, cab_rides)
        brain_state = {
            'play_game':            self.cfg_brain.play_game,
            'initialpose_received': self.initialpose_received,
            'goal_sent_s':          self.logic.goal_sent_s,
            'game':                 self._build_game_telemetry(),
            'recent_pickups':       self._build_recent_pickups_payload(),
            'prm_node_count':       len(self.prm_adj),
            'prm_edge_count':       sum(len(v) for v in self.prm_adj.values()) // 2,
        }
        now_ns  = self.get_clock().now().nanoseconds
        payload = build_wire_payload(logic_tel, brain_state, now_ns)
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.pub_status.publish(msg)

    def _build_game_telemetry(self) -> dict | None:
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
