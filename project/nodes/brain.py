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

---------------------------------------------------------------------------
TOPICS SUBSCRIBED
---------------------------------------------------------------------------
  game_state            game_msgs/GameState    -- rides available for pickup
  taxi_state            game_msgs/TaxiState    -- rides currently in the cab,
                                                  current score
  pose_estimate         geometry_msgs/PoseStamped -- robot map-frame pose
                                                  (published by localize node)
  /prm_samples_markers  visualization_msgs/MarkerArray -- PRM graph from planner
                                                  (nodes as prm_samples ns,
                                                   edges as prm_edges ns)
  initialpose           geometry_msgs/PoseWithCovarianceStamped -- RViz "2D Pose
                                                  Estimate" button; gates brain
  /picked_up            std_msgs/Int64          -- ArUco marker ID detected by
                                                  the detector node; pops the
                                                  current plan step when DRIVING

---------------------------------------------------------------------------
TOPICS PUBLISHED
---------------------------------------------------------------------------
  planner_goal_pose     geometry_msgs/PoseStamped  -- next waypoint for autodrive
  /brain_target_marker  visualization_msgs/MarkerArray -- red dot at current goal
  /brain_rides_marker   visualization_msgs/MarkerArray -- green/orange dots at all
                                                  pickup/dropoff locations
  brain/status          std_msgs/String (JSON)  -- full telemetry for dashboard
  ready                 std_msgs/Bool (latched) -- published once when brain is ready

---------------------------------------------------------------------------
ARCHITECTURE: CALLBACKS vs TICK
---------------------------------------------------------------------------

ROS callbacks run whenever a message arrives (could be mid-tick). They
only STORE data into instance variables -- they never call BrainLogic or
publish goals. This keeps the decision loop deterministic.

tick() runs on a fixed timer (tick_hz, default 2 Hz). It:
  1. Publishes telemetry (always, even if logic is gated)
  2. Builds a WorldSnapshot from the latest cached messages
  3. Atomically drains edge-triggered Events (one-shot per tick)
  4. Calls logic.step() to get an Action
  5. Executes the Action (publish goal / ready / noop)

The WorldSnapshot is a plain-data snapshot that the ROS-free BrainLogic
can operate on without any ROS imports.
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

# RViz marker sizing for ride visualizations.
# Dots are small spheres; labels are text markers offset sideways so the
# text doesn't overlap the dot in a top-down view.
DOT_RADIUS   = 0.05   # sphere radius in metres (dot diameter = 0.10 m)
LABEL_SIZE   = 0.22   # text height in metres
LABEL_OFFSET = 0.18   # horizontal nudge from the dot centre to the label


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain')

        # Config objects. BRAIN_CONFIG controls ROS-side behaviour (tick rate,
        # play_game flag). BRAIN_LOGIC_CONFIG controls the solver (capacity,
        # discount factor, etc.). See project/config.py for all values.
        self.cfg_brain = BRAIN_CONFIG
        self.logic     = BrainLogic(BRAIN_LOGIC_CONFIG)

        # --- cached ROS messages ---
        # Updated by callbacks; read by _build_snapshot() each tick.
        # All are None until the first message of each type arrives.
        self.game_state: GameState | None = None
        # Timestamp of the last game_state message (seconds). Used to age
        # ride time-left values so the solver works with live countdowns.
        self._game_state_rx_s: float | None = None
        self.taxi_state: TaxiState | None = None
        self.robot_pose: PoseStamped | None = None

        # PRM graph data, updated by cb_prm and rebuilt into an adjacency
        # dict by _rebuild_graph(). The logic layer receives prm_adj each tick.
        self.prm_nodes: list[tuple[float, float]] = []
        self.prm_edges_raw: list[tuple[tuple[float, float],
                                       tuple[float, float]]] = []
        self.prm_adj: dict[tuple[float, float],
                           list[tuple[tuple[float, float], float]]] = {}

        # Standoff map from /ride_standoff_map (published by plan.py).
        # Maps raw ride coordinate → standoff PRM node. Used in _build_snapshot
        # so brain_logic uses the exact inserted node rather than snap fallback.
        self.standoff_map: dict[tuple[float, float], tuple[float, float]] = {}
        # Latched bool: True after the first /initialpose is received.
        # Never goes back to False (even after further /initialpose messages).
        self.initialpose_received: bool = False

        # Cached positions of other detected robots.
        self.other_robot_poses: list[tuple[float, float]] = []

        # --- pending edge-triggered events ---
        # Callbacks set these; _drain_events() atomically moves them into an
        # Events struct and clears them. Each event fires for exactly ONE tick.
        # If logic.step() ignores the event (wrong FSM state, etc.), it is lost.
        self._pending_new_initialpose: bool = False
        self._pending_last_pickup_t_s: float | None = None
        self._pending_last_pickup_id:  int | None   = None

        # Pending /force_restrategize event: set by cb_force_restrategize,
        # drained into Events each tick. Stores (reason, blacklist) or None.
        self._pending_force_restrategize: tuple[str, bool] | None = None

        # Ring buffer of the last 5 /picked_up detections for the dashboard.
        # Each entry is {'id': int, 't_ns': int, 'after_goal': bool}.
        # after_goal=True means the scan arrived after the current goal was sent
        # and WOULD trigger a plan step pop (barring other conditions).
        self._recent_pickups: collections.deque = collections.deque(maxlen=5)

        # --- subscriptions ---
        _latched = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.create_subscription(GameState, 'game_state', self.cb_game, 10)
        self.create_subscription(TaxiState, 'taxi_state', self.cb_taxi, 10)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            MarkerArray, '/prm_samples_markers', self.cb_prm, _latched)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)
        # /picked_up is published by the ArUco detector node when it sees a
        # passenger marker. The Int64 payload is the ArUco marker ID.
        self.create_subscription(Int64, '/picked_up', self.cb_pickup, 10)
        self.create_subscription(
            Float64MultiArray, '/ride_standoff_map', self.cb_standoff_map, _latched)
        self.create_subscription(
            Bool, '/loc_ready', self.cb_loc_ready, _latched)
        self.create_subscription(PoseArray, 'robot_detections', self.cb_detections, 10)
        self.create_subscription(
            String, '/force_restrategize', self.cb_force_restrategize, 1)

        # --- publishers ---
        # planner_goal_pose: the brain's output. Each message tells autodrive
        # "navigate to this (x, y, theta)". Only sent when logic.step()
        # returns Action.send_goal.
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        # /brain_target_marker: red dot in RViz at the current goal position.
        self.pub_marker = self.create_publisher(
            MarkerArray, '/brain_target_marker', 10)
        # /brain_rides_marker: green dots at pickups, orange at dropoffs.
        # Updated on every game_state / taxi_state message.
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)
        # /brain_plan_markers: arrows tracing the current planned route.
        self.pub_plan = self.create_publisher(
            MarkerArray, '/brain_plan_markers', 10)
        # /brain_free_factor_markers: spheres at ride points, red→green by occupancy.
        self.pub_free_factors = self.create_publisher(
            MarkerArray, '/brain_free_factor_markers', 10)
        # brain/status: JSON telemetry string consumed by the dashboard.
        # Published every tick regardless of logic gating.
        self.pub_status = self.create_publisher(String, 'brain/status', 10)
        # brain/fsm_state: FSM state string published on every transition.
        # Autodrive subscribes to suppress wall repulsion during DETECT.
        self.pub_fsm_state = self.create_publisher(String, 'brain/fsm_state', 10)
        self._last_published_fsm: str = ''
        # /ready: latched (TRANSIENT_LOCAL) Bool, published once when the
        # brain has a pose and a map. Late subscribers (e.g. game server
        # restarting) still receive it. Only published if play_game=True.
        self.pub_ready = self.create_publisher(
            Bool, 'ready',
            QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1))

        # Main decision loop. Fires at tick_hz (default 2 Hz = every 0.5s).
        self.create_timer(1.0 / self.cfg_brain.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={self.cfg_brain.play_game}); '
            'waiting for /initialpose before issuing goals')

    # -----------------------------------------------------------------------
    # Callbacks -- store data only, never call logic or publish goals
    # -----------------------------------------------------------------------

    def cb_game(self, msg: GameState) -> None:
        # Cache the latest game state and record when it arrived (for aging).
        # Also refresh ride markers immediately so RViz stays in sync.
        self.game_state = msg
        self._game_state_rx_s = self.get_clock().now().nanoseconds * 1e-9
        self.publish_rides_markers()

    def cb_taxi(self, msg: TaxiState) -> None:
        # Cache taxi state. This tells us which passengers are currently in
        # the cab (taxi_state.rides) and the accumulated score.
        # Also refresh markers so in-cab dropoff dots stay visible in RViz
        # after the ride moves out of game_state.
        self.taxi_state = msg
        self.publish_rides_markers()

    def cb_pose(self, msg: PoseStamped) -> None:
        # Just cache the latest pose estimate. The logic reads it each tick
        # via _build_snapshot().
        self.robot_pose = msg

    def cb_prm(self, msg: MarkerArray) -> None:
        """Parse the PRM graph from the planner's marker array and rebuild adj.

        The planner publishes a single MarkerArray containing two namespaces:
          'prm_samples' -- POINTS marker; each point is a PRM node (x, y).
          'prm_edges'   -- LINE_LIST marker; points come in consecutive pairs
                           where pair (2k, 2k+1) is one undirected edge.

        When nodes arrive, immediately rebuild the adjacency dict so the
        logic has an up-to-date graph the next time step() runs.
        """
        saw_nodes = False
        for m in msg.markers:
            if m.ns == 'prm_samples':
                self.prm_nodes = [(p.x, p.y) for p in m.points]
                saw_nodes = True
            elif m.ns == 'prm_edges':
                pts = m.points
                # Each consecutive pair of points is one edge endpoint pair.
                self.prm_edges_raw = [
                    ((pts[i].x, pts[i].y), (pts[i + 1].x, pts[i + 1].y))
                    for i in range(0, len(pts) - 1, 2)
                ]
        if saw_nodes:
            self._rebuild_graph()

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """Handle the RViz '2D Pose Estimate' button.

        Latches initialpose_received to True (never goes False again).
        Also raises _pending_new_initialpose as an edge event so that
        logic.step() resets the FSM and plan cache on the next tick.

        The distinction matters: initialpose_received is a level signal
        (gating the brain from doing anything at all), while
        _pending_new_initialpose is an edge signal (fires once to trigger
        the reset, then clears).
        """
        if not self.initialpose_received:
            self.get_logger().info('initialpose received; brain active')
        self.initialpose_received = True
        self._pending_new_initialpose = True

    def cb_pickup(self, msg: Int64) -> None:
        """Handle an ArUco detection from the detector node.

        Stores the detection timestamp as a pending event. The actual
        plan-step-pop logic lives in BrainLogic.step() (step 5), not here.
        This callback only records the event and logs a diagnostic.

        after_goal (logged and stored for dashboard): True if the scan
        arrived while DRIVING and after the current goal was sent. This is
        the condition that WOULD trigger popping the current plan step.
        If False, the scan will be discarded by step() (wrong FSM state or
        stale timestamp).

        IMPORTANT: _pending_last_pickup_t_s is overwritten if a second scan
        arrives before the next tick. Only the most recent scan's timestamp
        is passed to step(). Multiple scans between ticks count as one event.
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
        """Cache positions of other detected robots from /robot_detections.

        Each pose in the PoseArray is an (x, y) position of a detected robot
        in the map frame.  The list is replaced wholesale every message so
        stale detections are automatically dropped when the detector stops
        publishing them.
        """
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
        """Assemble self.prm_adj from cached node list and raw edge pairs.

        Edge endpoints from the planner should exactly equal node coordinates,
        but float drift can cause tiny mismatches. Rounding to 4 decimal places
        (0.1 mm resolution) bridges any such gaps when looking up endpoints
        in the node index.

        Result: self.prm_adj is a dict mapping each (x, y) node to a list
        of (neighbour_node, euclidean_weight) tuples. Undirected, so each
        edge appears in both directions.
        """
        self.prm_adj = {n: [] for n in self.prm_nodes}
        # Build a rounded-key lookup so edge endpoints can be matched to nodes.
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
        """Log msg at most once every 3 seconds, or when the message changes.

        Used for repeated status messages (e.g. "no PRM yet") that would
        spam the console if logged every tick. Different messages are always
        logged immediately.
        """
        now = self.get_clock().now().nanoseconds
        prev_t, prev_msg = getattr(self, '_log_state', (0, ''))
        if msg != prev_msg or now - prev_t > 3_000_000_000:
            self.get_logger().info(msg)
            self._log_state = (now, msg)

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------

    def tick(self) -> None:
        """Decision loop body -- runs at tick_hz (default 2 Hz).

        Order matters:
          1. Telemetry first: dashboard stays live even if we return early
             (e.g. play_game=False or missing pose).
          2. Guard on play_game: brain is purely passive when False.
          3. Build snapshot: returns None if required data (pose, game_state)
             hasn't arrived yet.
          4. Drain events: atomically consume one-shot edge signals.
          5. step(): all decision logic, returns one Action.
          6. Apply action: publish goal / ready / log.
        """
        # Always publish telemetry so the dashboard doesn't go stale.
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
        """Package the latest cached ROS data into a ROS-free WorldSnapshot.

        Returns None if robot_pose or game_state haven't arrived yet (brain
        has nothing to work with).

        age_s: how stale the game_state message is. Subtracted from each
        ride's time_left so the solver sees live deadlines rather than the
        timestamp baked into the message. Skipped on cold-start (before the
        first cb_game fires) to avoid enormous ages from the epoch.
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
        """Atomically move pending edge events into an Events struct and clear them.

        This is the critical handoff between callbacks (which can fire at any
        time) and the tick loop (which runs at fixed frequency). After this
        call the pending fields are all reset, so events are guaranteed to
        reach logic.step() exactly once.

        If a callback fires BETWEEN _drain_events() and the next tick(), the
        new event will be picked up on the following tick -- never dropped.
        If TWO /picked_up scans arrive between ticks, only the second one's
        timestamp is kept (_pending_last_pickup_t_s is overwritten in cb_pickup).
        """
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
        """Execute the Action returned by logic.step().

        send_goal:      publish the goal pose to planner_goal_pose and
                        update the red target marker in RViz.
        publish_ready:  publish True on /ready (latched), gated on play_game.
        noop:           do nothing; log the reason if one was provided
                        (throttled so repeated noops don't spam the console).
        """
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
        """Publish a PoseStamped goal to the planner (autodrive node).

        The orientation encodes theta as a quaternion with only the Z and W
        components non-zero (pure yaw rotation in the map plane):
          qz = sin(theta/2),  qw = cos(theta/2),  qx = qy = 0.

        theta is chosen so the robot faces the true (unsnapped) passenger
        location from the PRM node, pointing the camera at the ArUco marker.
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
        """Publish a small red sphere in RViz at the current goal location."""
        mc = MarkersCreator(self)
        mc.add_sphere_list(
            [(x, y, 0.1)], ns='brain_target', color=RED, radius=0.04)
        mc.publish(self.pub_marker)

    def _publish_plan_markers(self) -> None:
        """Publish arrow markers in RViz tracing the current planned route.

        One arrow per consecutive (A→B) pair in the plan sequence, starting
        from the robot's current position. Color encodes the action type of
        the destination: green=pickup, orange=dropoff, white=abandon.
        """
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
        """Publish colored spheres at each known ride point showing occupancy.

        Color interpolates RED (free_factor=0, just blocked) → GREEN
        (free_factor=1, fully clear). Alpha is fixed at 0.7.
        """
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
        """Publish RViz markers for all known rides (pickups and dropoffs).

        Called from cb_game and cb_taxi (not just from tick) so markers
        update immediately when new game state arrives, without waiting for
        the next tick.

        Green dots = pickup locations (from game_state.rides).
        Orange dots = dropoff locations (game_state + taxi_state).
        Text labels are stacked vertically when multiple rides share the
        same ArUco anchor location (e.g. two passengers at the same corner).

        Labels:
          P{i} = ride i waiting for pickup (in game_state)
          D{i} = ride i's dropoff target (in game_state)
          C{i} = ride i's dropoff while in cab (in taxi_state, same i as P{i})

        The delete_all() call at the start wipes stale markers so rides that
        expire or get picked up vanish from RViz cleanly.
        """
        if not self.cfg_brain.play_game:
            return
        if self.game_state is None and self.taxi_state is None:
            return

        game_msg_rides = self.game_state.rides if self.game_state is not None else []
        cab_msg_rides  = self.taxi_state.rides if self.taxi_state is not None else []

        # Lift to Ride dataclasses and register IDs before reading them back.
        # cb_game / cb_taxi can fire before the first tick(), so we must be
        # able to assign IDs here outside of the step() call path.
        game_rides = [msg_to_ride(r) for r in game_msg_rides]
        cab_rides  = [msg_to_ride(r) for r in cab_msg_rides]
        self.logic.ensure_ride_ids(game_rides, cab_rides)

        mc = MarkersCreator(self)
        # Wipe all previous markers first. Without this, stale markers from
        # expired rides linger in RViz until they're explicitly deleted.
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

        # Build stacked text labels per anchor point.
        # Multiple rides at the same location (within 2 cm) share one anchor.
        # Each label is offset vertically by LABEL_DY so they don't overlap.
        LABEL_DY = LABEL_SIZE
        stacks: dict[tuple[float, float], list[tuple[str, str, int, tuple]]] = {}
        for r in game_rides:
            i = self.logic._ride_ids.get(r.key, -1)
            # Round to 2 cm grid to merge near-identical coordinates.
            ka = (round(r.start_point[0], 2), round(r.start_point[1], 2))
            kb = (round(r.end_point[0],   2), round(r.end_point[1],   2))
            stacks.setdefault(ka, []).append(
                ('rides_pickup_lbl',  f'P{i}', i, r.start_point))
            stacks.setdefault(kb, []).append(
                ('rides_dropoff_lbl', f'D{i}', i, r.end_point))
        for r in cab_rides:
            i = self.logic._ride_ids.get(r.key, -1)
            kb = (round(r.end_point[0], 2), round(r.end_point[1], 2))
            # Use id offset 10000+i so C{i} markers don't collide with D{i}
            # markers in the same namespace (same anchor, different label).
            stacks.setdefault(kb, []).append(
                ('rides_dropoff_lbl', f'C{i}', 10000 + i, r.end_point))
        for labels in stacks.values():
            for k, (ns, txt, idx, anchor) in enumerate(labels):
                color = GREEN if ns == 'rides_pickup_lbl' else ORANGE
                mc.add_text(
                    txt, anchor[0] + LABEL_OFFSET, anchor[1] + k * LABEL_DY,
                    ns=ns, id=idx, color=color, size=LABEL_SIZE)

        # Cyan dots at the PRM nodes the brain actually navigates to, plus
        # line segments from the raw ride point to the snapped node so the
        # offset is visually obvious. Skipped when the PRM isn't ready yet.
        # Uses standoff_map first (same lookup as planning) so the dots are
        # stable across PRM rebuilds rather than jumping to whatever random
        # sample happens to be nearest after each invalidate_prm().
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
        """Assemble and publish the /brain/status JSON string every tick.

        Called at the very top of tick() before any early-return gates, so
        the dashboard always gets fresh data even when the brain is idle.

        The payload is assembled in two parts:
          logic.telemetry() -- logic-owned fields (FSM state, plan, labels)
          build_wire_payload() -- merges in brain-side fields (game score,
                                  PRM counts, recent pickup history, etc.)

        JSON uses allow_nan=False so the encoder raises on any inf/-inf that
        slips through (logic.telemetry sanitises plan_score for this).
        """
        game_rides = ([msg_to_ride(r) for r in self.game_state.rides]
                      if self.game_state is not None else [])
        cab_rides  = ([msg_to_ride(r) for r in self.taxi_state.rides]
                      if self.taxi_state is not None else [])
        # Pass ride lists so logic can emit per-ride stable labels parallel
        # to /game_state.rides and /taxi_state.rides for dashboard tables.
        logic_tel = self.logic.telemetry(game_rides, cab_rides)
        brain_state = {
            'play_game':            self.cfg_brain.play_game,
            'initialpose_received': self.initialpose_received,
            'goal_sent_s':          self.logic.goal_sent_s,
            'game':                 self._build_game_telemetry(),
            'recent_pickups':       self._build_recent_pickups_payload(),
            'prm_node_count':       len(self.prm_adj),
            # Edge count: each undirected edge appears twice in prm_adj (both
            # directions), so divide by 2 to get the true edge count.
            'prm_edge_count':       sum(len(v) for v in self.prm_adj.values()) // 2,
        }
        now_ns  = self.get_clock().now().nanoseconds
        payload = build_wire_payload(logic_tel, brain_state, now_ns)
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.pub_status.publish(msg)

    def _build_game_telemetry(self) -> dict | None:
        """Build the 'game' sub-dict for the telemetry payload.

        Returns None if game_state hasn't arrived yet. score comes from
        taxi_state (the game server sends it there); time_left and
        rides_remaining come from game_state.
        """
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
            # Simple C{j} labels indexed by position in the rides array.
            # Not stable-id based here -- just for the dashboard's "in cab" list.
            cab_labels = [f'C{j}' for j in range(len(self.taxi_state.rides))]
        return {
            'score':           score,
            'rides_remaining': len(self.game_state.rides),
            'time_left_s':     time_left,
            'cab':             cab_labels,
        }

    def _build_recent_pickups_payload(self) -> list[dict]:
        """Serialize the recent-pickups ring buffer for the dashboard.

        Converts stored nanosecond timestamps to age_s (seconds since scan)
        for easier display. after_goal=True means the scan would have been
        valid to advance the cursor (arrived after goal_sent_s while DRIVING).
        """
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
