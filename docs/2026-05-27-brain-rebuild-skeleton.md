# Brain Rebuild — Slice 1: Skeleton (shape only, schema-identical wire)

Status: rev 3 (post-hostile-review 2026-05-27 round 3; cumulative
  22 BLOCK / 29 FLAG / 9 NIT addressed inline across rev 1 / 2 / 3)
Predecessor: `docs/superpowers/specs/2026-05-26-passenger-detection-design.md`
  (stale vs current code; this rebuild supersedes it but we will write a
  fresh design doc for slice 2+ separately).

## Scope

Split today's monolithic `src/project/project/nodes/brain.py` (718 lines)
into:

```
project/lowlevel/brain_logic.py  [NEW]  pure-python FSM + solver + wire-builder; no ROS imports
project/nodes/brain.py           [REWRITE] thin ROS shell around BrainLogic
project/config.py                [MOD]  + BrainLogicConfig
```

**This slice ports current behavior verbatim** with two specific
exceptions:

- (a) **`/ready` Bool publication is added.** Honest justification: spec
  line 167 + goals8 §5 require it; engine does NOT gate gameplay on it
  (`src/game/game/game_engine.py:43,92-99` — `bots_ready[bot_id]` is
  only forwarded to `TaxiState.ready` for scoreboard display). Ride
  generation / claim / complete / scoring all work without it. ~10
  lines, fold in now while we're touching brain.py.

- (b) **Wire payload is schema-identical, not byte-identical** — same
  keys, same types, same units. `_ns` ints may differ from today's by
  ≤1 ns due to float-seconds round-trip; no consumer cares
  (dashboard does `(t_ns - leg_state_since_ns) * 1e-9`).

Everything else stays. OCCUPIED-hang bug preserved (fixed in slice 2).

## What deliberately stays out of slice 1

| Slice | Feature |
|---|---|
| 2 | `/autodrive_status` sub + GAVE_UP cooldown + per-leg timeout. **Fixes unreachable-marker hang** (today's user-log symptom). |
| 3 | Plan invalidation on PRM rebuild abort + ETA / deadline filter + price-aware objective |
| 4 | PRM autopopulate in `plan.py` on map-load. **Fixes bootstrap chicken-and-egg.** |
| 5 | `world.py` += `segment_clear` + tier-A / tier-B vantage selection. Also: yaw extraction in `WorldSnapshot.pose` (slice 1 leaves pose as `tuple[float, float]` — yaw unused). |
| 6 | Pickup/dropoff abstraction (collapse states) + telemetry wire-schema cleanup (`leg_state → fsm` rename w/ coordinated `brain.js` panel diff) |

## Commit order

`src/project/` is a submodule; `misc/` and `docs/` are outer repo.
Required sequence (atomicity is w.r.t. outer-repo HEAD only; submodule
has its own history):

1. **User commits inside the submodule** (`cd src/project; git commit ...`):
   - `project/lowlevel/brain_logic.py` NEW
   - `project/nodes/brain.py` rewrite
   - `project/config.py` += `BrainLogicConfig`
2. **User stages submodule pointer bump** (`git add src/project` in
   outer repo) — DOES NOT commit yet.
3. **Claude stages outer-repo files**:
   - `misc/brain_smoke/test_brain_logic.py` NEW
   - This plan doc (rev 3)
4. **User creates ONE outer commit** containing pointer bump + outer
   files. CI/fresh-clone consistency preserved.

All commands below run from repo root (`/Users/firdavs/Documents/me169`).

## Task 1 — `config.py` add `BrainLogicConfig`

- [ ] Edit `src/project/project/config.py` — add next to `BrainNodeConfig`
  (currently at lines 348-366):

  ```python
  @dataclass
  class BrainLogicConfig:
      capacity:           int   = 2
      unreachable_cost:   float = 1_000_000.0
      goal_dedup_tol_m:   float = 0.05
  ```

- [ ] Module-level `BRAIN_LOGIC_CONFIG = BrainLogicConfig()`.
- [ ] Keep `BRAIN_CONFIG` / `BrainNodeConfig` unchanged.

## Task 2 — `lowlevel/brain_logic.py` NEW (pure python)

- [ ] Create `src/project/project/lowlevel/brain_logic.py`.
- [ ] Imports: stdlib only (`dataclasses`, `math`, `heapq`,
  `collections`, `typing`). NO `rclpy`, NO `geometry_msgs`, NO `nav_msgs`,
  NO `std_msgs`, NO `visualization_msgs`, NO `game_msgs`. `WorldSnapshot.world`
  uses string forward ref `'OccupancyGridWorld | None'`. Test 12 enforces.

- [ ] Public dataclasses:

  ```python
  Node = tuple[float, float]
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
      """now_s: float seconds, from BrainNode's get_clock(). NOT robot_pose.header.stamp.
      pose: (x, y); yaw not extracted in slice 1 (unused; slice 5 adds it)."""
      now_s:                float
      pose:                 tuple[float, float]
      world:                'OccupancyGridWorld | None'   # always None in slice 1
      prm_nodes:            list[Node]
      prm_adj:              dict[Node, list[tuple[Node, float]]]
      game_rides:           list[Ride]
      cab_rides:            list[Ride]
      initialpose_received: bool

  @dataclass
  class Events:
      new_initialpose:    bool = False
      last_pickup_t_s:    float | None = None
      last_pickup_id:     int | None   = None
      # slice 2 will add latched + edge fields for /autodrive_status.

  @dataclass
  class Action:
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
  ```

- [ ] `BrainLogic` class state:

  ```python
  class BrainLogic:
      def __init__(self, cfg: BrainLogicConfig):
          self.cfg = cfg
          self.fsm: str = 'INIT'
          self.fsm_since_s: float = 0.0
          # plan cache
          self.plan_seq:    list[tuple[str, int, Node]] | None = None
          self.plan_cost:   float = float('inf')
          self.plan_key:    tuple | None = None
          self.plan_cursor: int = 1
          self.plan_labels: dict[int, str] = {}
          self.true_pickups:  list[tuple[float, float]] = []
          self.true_dropoffs: list[tuple[float, float]] = []
          # leg
          self.last_goal_pt:  Node | None = None
          self.goal_sent_s:   float = 0.0    # PUBLIC; brain reads directly
          # one-shot
          self._ready_published: bool = False

      def _set_fsm(self, new_state: str, now_s: float) -> None:
          """Mutate fsm + bump fsm_since_s only on actual transition.
          Mirrors brain.py:181-186 _set_leg_state guard — dashboard's
          'time in state' counter shouldn't reset on no-op transitions."""
          if new_state == self.fsm:
              return
          self.fsm = new_state
          self.fsm_since_s = now_s
  ```

  `goal_sent_s` is a public attribute, intentionally NOT in
  `telemetry()`. Brain reads `self.logic.goal_sent_s` directly in
  `cb_pickup` (single source of truth — no mirror to drift).

- [ ] Public surface — three methods:

  ```python
  def step(self, w: WorldSnapshot, ev: Events) -> Action: ...
  def telemetry(self) -> dict: ...
  ```

  Plus one module-level function (rev 3 NEW):

  ```python
  def build_wire_payload(logic_tel: dict, brain_state: dict, now_ns: int) -> dict:
      """Pure: assemble the /brain/status JSON payload from
      logic.telemetry() output + brain-side state dict + the wall-clock
      nanoseconds. Test 13 imports this directly (no rclpy).

      brain_state keys (caller assembles):
        play_game:            bool
        initialpose_received: bool
        goal_sent_s:          float    (mirror of logic.goal_sent_s)
        game:                 dict | None    (per brain.py:600-617 shape)
        recent_pickups:       list[dict]
        prm_node_count:       int
        prm_edge_count:       int
      """
      goal_sent_age_s = (None if brain_state['goal_sent_s'] == 0.0
                         else max(0.0, now_ns * 1e-9 - brain_state['goal_sent_s']))
      payload = dict(logic_tel)               # leg_state, leg_state_since_ns, current_target, plan, (graph placeholder)
      payload['t_ns']                 = now_ns
      payload['play_game']            = bool(brain_state['play_game'])
      payload['initialpose_received'] = bool(brain_state['initialpose_received'])
      payload['goal_sent_age_s']      = goal_sent_age_s
      payload['game']                 = brain_state['game']
      payload['recent_pickups']       = brain_state['recent_pickups']
      payload['graph']                = {'prm_nodes': brain_state['prm_node_count'],
                                          'prm_edges': brain_state['prm_edge_count']}
      return payload
  ```

- [ ] FSM in `step()` — order: initialpose-edge → gates (initialpose,
  PRM) → /ready one-shot → DRIVING → IDLE branch. Explicit Python
  (rev 3: replaces pseudocode `within_tol` with inline L_infinity check;
  uses `_set_fsm` helper; dedup uses brain.py:247-248 L_infinity):

  ```python
  def step(self, w: WorldSnapshot, ev: Events) -> Action:
      cfg = self.cfg

      # --- initialpose edge ---
      if ev.new_initialpose:
          self._set_fsm('IDLE', w.now_s)
          self.plan_seq = None; self.plan_key = None
          self.last_goal_pt = None
          # _ready_published stays True (engine's bots_ready is monotonic;
          # game_engine.py:43,92-99 — re-pub would be harmless but noisy)

      # --- gates ---
      if not w.initialpose_received:
          return Action.noop()
      if not w.prm_adj:
          return Action.noop(log='no PRM yet; cannot plan')

      # --- /ready one-shot (after PRM gate; not "ready" without a map) ---
      if self.fsm == 'IDLE' and not self._ready_published:
          self._ready_published = True
          return Action.publish_ready(log='ready=True')

      # --- DRIVING ---
      if self.fsm == 'DRIVING':
          if ev.last_pickup_t_s is not None and ev.last_pickup_t_s > self.goal_sent_s:
              # advance; clear last_goal_pt so back-to-back same-snap legs
              # republish (brain.py:194 invariant; pinned by test 8)
              self.plan_cursor = min(self.plan_cursor + 1, len(self.plan_seq or []))
              self.last_goal_pt = None
              self._set_fsm('IDLE', w.now_s)
          return Action.noop()

      # --- IDLE branch ---
      inputs = self._plan_inputs(w)
      if inputs is None:
          return Action.noop(log='no rides')
      robot_snap, pending, carried, key = inputs
      if key != self.plan_key:
          self._replan(robot_snap, pending, carried, key)
      if self.plan_seq is None or self.plan_cursor >= len(self.plan_seq):
          return Action.noop()
      kind, idx, node = self.plan_seq[self.plan_cursor]

      # dedup against last_goal_pt — explicit L_infinity (brain.py:247-248)
      if self.last_goal_pt is not None:
          lx, ly = self.last_goal_pt
          tol = cfg.goal_dedup_tol_m
          if abs(node[0] - lx) < tol and abs(node[1] - ly) < tol:
              self.goal_sent_s = w.now_s
              self._set_fsm('DRIVING', w.now_s)
              return Action.noop(log='dedup; rearmed')

      true_pt = (self.true_pickups[idx]  if kind == 'pickup'
                 else self.true_dropoffs[idx] if kind == 'dropoff'
                 else None)
      theta = (math.atan2(true_pt[1] - node[1], true_pt[0] - node[0])
               if true_pt is not None else 0.0)
      self.last_goal_pt = node
      self.goal_sent_s  = w.now_s
      self._set_fsm('DRIVING', w.now_s)
      label = self.plan_labels.get(idx, f'#{idx}')
      return Action.send_goal(
          node[0], node[1], theta,
          log=f'step {self.plan_cursor}/{len(self.plan_seq) - 1}: '
              f'{kind} {label} @ ({node[0]:.2f}, {node[1]:.2f}) '
              f'theta={math.degrees(theta):.0f}deg')
  ```

- [ ] Port helpers verbatim from brain.py (line ranges refreshed):
  - `_snap_to_prm(pt, prm_nodes)` — brain.py:277-290 → free function
  - `_astar(src, dst, adj, unreachable_cost)` — brain.py:334-366 →
    free function (parameterize on unreachable_cost)
  - `_compute_dist_matrix(key_nodes, adj, unreachable_cost)` —
    brain.py:368-385 → free function
  - `_solve_sequence(...)` — brain.py:388-451 → free function
- [ ] Port `_plan_inputs(self, w)` + `_replan(self, robot_snap, pending,
  carried, key)` — brain.py:454-557 → private methods on `BrainLogic`.

- [ ] `telemetry()` returns ONLY today's logic-owned wire-payload subset:

  ```python
  def telemetry(self) -> dict:
      now_ns = int(self.fsm_since_s * 1e9)
      return {
          'leg_state':           self.fsm.lower(),       # 'init' | 'idle' | 'driving'
          'leg_state_since_ns':  now_ns,
          'current_target':      self._build_current_target(),    # port brain.py:592-598
          'plan':                self._build_plan_dict(),         # port brain.py:564-580
          'graph':               {'prm_nodes': 0, 'prm_edges': 0},
                                  # placeholder; brain overwrites
      }
  ```

  - `_build_current_target()`: returns dict `{kind, label, x, y, theta_deg}`
    iff `plan_seq is not None and 0 < plan_cursor < len(plan_seq)`,
    else `None`. Port brain.py:592-598.
  - `_build_plan_dict()`: returns dict `{cost, cursor, seq}` where seq is
    `[{kind, label, x, y, idx}, ...]`. `cost` is None if plan_cost is
    inf. Port brain.py:564-580.

## Task 3 — `nodes/brain.py` REWRITE (thin shell)

- [ ] Replace `src/project/project/nodes/brain.py` end-to-end. Target
  ~280 lines (down from 718). Structure:

  ```python
  import collections, json, math
  import rclpy
  from rclpy.node import Node
  from rclpy.qos import QoSProfile, DurabilityPolicy
  from std_msgs.msg import Bool, Int64, String
  from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
  from visualization_msgs.msg import MarkerArray
  from game_msgs.msg import GameState, TaxiState

  from project.config import BRAIN_CONFIG, BRAIN_LOGIC_CONFIG
  from project.lowlevel.brain_logic import (
      BrainLogic, Ride, WorldSnapshot, Events, Action, build_wire_payload)
  from project.nodes.util import GREEN, MarkersCreator, ORANGE, RED

  DOT_RADIUS, LABEL_SIZE, LABEL_OFFSET = 0.05, 0.22, 0.18    # rides markers

  class BrainNode(Node):
      def __init__(self):
          super().__init__('brain')
          self.cfg_brain = BRAIN_CONFIG
          self.logic     = BrainLogic(BRAIN_LOGIC_CONFIG)
          # latest-message caches
          self.game_state, self.taxi_state, self.robot_pose = None, None, None
          self.prm_nodes, self.prm_adj = [], {}
          self.initialpose_received = False
          # pending events
          self._pending_new_initialpose = False
          self._pending_last_pickup_t_s: float | None = None
          self._pending_last_pickup_id:  int | None   = None
          # telemetry ring (brain-owned)
          self._recent_pickups = collections.deque(maxlen=5)
          # subs
          self.create_subscription(GameState,  'game_state',  self.cb_game, 10)
          self.create_subscription(TaxiState,  'taxi_state',  self.cb_taxi, 10)
          self.create_subscription(PoseStamped,'pose_estimate', self.cb_pose, 10)
          self.create_subscription(MarkerArray,'/prm_samples_markers',
                                   self.cb_prm, 10)
          self.create_subscription(PoseWithCovarianceStamped, 'initialpose',
                                   self.cb_initialpose, 10)
          self.create_subscription(Int64, '/picked_up', self.cb_pickup, 10)
          # pubs
          self.pub_goal   = self.create_publisher(PoseStamped, 'planner_goal_pose', 10)
          self.pub_marker = self.create_publisher(MarkerArray, '/brain_target_marker', 10)
          self.pub_rides  = self.create_publisher(MarkerArray, '/brain_rides_marker', 10)
          self.pub_status = self.create_publisher(String, 'brain/status', 10)
          # /ready latched (TRANSIENT_LOCAL) — engine sub is VOLATILE so
          # latching only helps if bridge restarts. Acceptable for slice 1.
          self.pub_ready  = self.create_publisher(
              Bool, 'ready',
              QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1))
          # timer
          self.create_timer(1.0 / self.cfg_brain.tick_hz, self.tick)
          self.get_logger().info(
              f'brain up (play_game={self.cfg_brain.play_game}); '
              'waiting for /initialpose before issuing goals')
  ```

- [ ] Callback specs:

  ```python
  def cb_game(self, msg: GameState) -> None:
      self.game_state = msg
      # Rides markers stay brain-owned (not an FSM concern); port
      # publish_rides_markers verbatim from brain.py:662-693.
      self.publish_rides_markers()

  def cb_taxi(self, msg: TaxiState) -> None:
      self.taxi_state = msg

  def cb_pose(self, msg: PoseStamped) -> None:
      self.robot_pose = msg

  def cb_prm(self, msg: MarkerArray) -> None:
      # Port brain.py:140-158: parse prm_samples + prm_edges markers
      # into self.prm_nodes + self.prm_adj. On every rebuild, call
      # self.logic._rebuild_invalidate() to clear logic.plan_key — OR
      # just have logic detect via key mismatch on next tick (cleaner).
      # We pick the latter: logic.plan_key tracks |adj| as a version
      # proxy (see _plan_inputs port).
      ...

  def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
      # CRITICAL (rev 3): set BOTH the latched bool AND the pending edge
      # flag. The FSM's first gate is `if not w.initialpose_received`;
      # without latching the bool, the FSM never progresses past INIT.
      if not self.initialpose_received:
          self.get_logger().info('initialpose received; brain active')
      self.initialpose_received = True
      self._pending_new_initialpose = True

  def cb_pickup(self, msg: Int64) -> None:
      now_s = self.get_clock().now().nanoseconds * 1e-9
      self._pending_last_pickup_t_s = now_s
      self._pending_last_pickup_id  = int(msg.data)
      # Brain-owned ring; read logic.goal_sent_s DIRECTLY (no mirror).
      after_goal = now_s > self.logic.goal_sent_s
      self._recent_pickups.append({
          'id':         int(msg.data),
          't_ns':       int(now_s * 1e9),
          'after_goal': after_goal,
      })
      self.get_logger().info(
          f'/picked_up id={msg.data} (fsm={self.logic.fsm}, '
          f'after_goal={after_goal})')
  ```

- [ ] `tick()` — telemetry FIRST (rev 3: preserves brain.py:204-205
  invariant — dashboard stays live through all early-return gates):

  ```python
  def tick(self) -> None:
      self._publish_telemetry()        # FIRST — runs every tick
      if not self.cfg_brain.play_game:
          return
      snapshot = self._build_snapshot()
      if snapshot is None:             # early gate (matches brain.py:212-213)
          return
      events   = self._drain_events()
      action   = self.logic.step(snapshot, events)
      self._apply_action(action)
  ```

- [ ] `_build_snapshot()` (rev 3 spec):

  ```python
  def _build_snapshot(self) -> 'WorldSnapshot | None':
      # Preserves brain.py:212-213 "no pose, no game yet → skip" gate.
      if self.robot_pose is None or self.game_state is None:
          return None
      pose_xy = (self.robot_pose.pose.position.x,
                 self.robot_pose.pose.position.y)
      # Ride conversion: discard z (today's brain does the same at the
      # snap step). Build RideKey from (sx, sy, ex, ey).
      def _to_ride(r) -> Ride:
          sx, sy = r.start_point.x, r.start_point.y
          ex, ey = r.end_point.x,   r.end_point.y
          return Ride(key=(sx, sy, ex, ey),
                      start_point=(sx, sy), end_point=(ex, ey),
                      price=float(getattr(r, 'price', 0.0)),
                      time_left_s=float('inf'))   # slice 3 wires real value
      game_rides = [_to_ride(r) for r in self.game_state.rides]
      cab_rides  = ([_to_ride(r) for r in self.taxi_state.rides]
                    if self.taxi_state is not None else [])
      return WorldSnapshot(
          now_s                = self.get_clock().now().nanoseconds * 1e-9,
          pose                 = pose_xy,
          world                = None,    # slice 5 wires /map
          prm_nodes            = self.prm_nodes,
          prm_adj              = self.prm_adj,
          game_rides           = game_rides,
          cab_rides            = cab_rides,
          initialpose_received = self.initialpose_received)
  ```

- [ ] `_drain_events()` (rev 3 spec):

  ```python
  def _drain_events(self) -> Events:
      ev = Events(
          new_initialpose = self._pending_new_initialpose,
          last_pickup_t_s = self._pending_last_pickup_t_s,
          last_pickup_id  = self._pending_last_pickup_id)
      self._pending_new_initialpose = False
      self._pending_last_pickup_t_s = None
      self._pending_last_pickup_id  = None
      return ev
  ```

- [ ] `_apply_action(action)` — log policy (rev 3):

  ```python
  def _apply_action(self, action: Action) -> None:
      if action.kind == 'send_goal':
          self._publish_planner_goal(action.goal_x, action.goal_y, action.goal_theta)
          self._publish_brain_target_marker(action.goal_x, action.goal_y)
          if action.log: self.get_logger().info(action.log)
      elif action.kind == 'publish_ready':
          if self.cfg_brain.play_game:   # rev 2: gate on play_game
              self.pub_ready.publish(Bool(data=True))
          if action.log: self.get_logger().info(action.log)
      else:   # 'noop'
          if action.log:
              self._log_throttled(action.log)   # port brain.py:292-297
  ```

- [ ] `_publish_planner_goal(x, y, theta)` — port brain.py:649-660:

  ```python
  def _publish_planner_goal(self, x: float, y: float, theta: float) -> None:
      msg = PoseStamped()
      msg.header.stamp    = self.get_clock().now().to_msg()
      msg.header.frame_id = 'map'
      msg.pose.position.x = x
      msg.pose.position.y = y
      # position.z stays 0.0 (default)
      msg.pose.orientation.z = math.sin(0.5 * theta)
      msg.pose.orientation.w = math.cos(0.5 * theta)
      self.pub_goal.publish(msg)
  ```

- [ ] `_publish_brain_target_marker(x, y)` — port brain.py:695-701
  (RED sphere, radius=0.125, ns='brain_target', z=0.1):

  ```python
  def _publish_brain_target_marker(self, x: float, y: float) -> None:
      mc = MarkersCreator(self)
      mc.add_sphere_list([(x, y, 0.1)], ns='brain_target',
                          color=RED, radius=0.125)
      mc.publish(self.pub_marker)
  ```

- [ ] `publish_rides_markers()` — port brain.py:662-693 verbatim.

- [ ] `_build_game_telemetry()` — port brain.py:600-617 verbatim.
  Returns `None` if `self.game_state is None`; else dict with keys
  `{score, rides_remaining, time_left_s, cab}` where `score=None /
  cab=[]` if `self.taxi_state is None`, `time_left_s` from
  `game_state.game_time_left.sec + nanosec * 1e-9`.

- [ ] `_publish_telemetry()` (rev 3: uses `build_wire_payload` free fn):

  ```python
  def _publish_telemetry(self) -> None:
      logic_tel = self.logic.telemetry()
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
      msg = String(); msg.data = json.dumps(payload, allow_nan=False)
      self.pub_status.publish(msg)

  def _build_recent_pickups_payload(self) -> list[dict]:
      # Port brain.py:619-624: transform t_ns → age_s relative to now.
      now_ns = self.get_clock().now().nanoseconds
      return [{'id': p['id'],
               'age_s': max(0.0, (now_ns - p['t_ns']) * 1e-9),
               'after_goal': p['after_goal']}
              for p in self._recent_pickups]
  ```

- [ ] `_log_throttled(msg)` — port brain.py:292-297 onto BrainNode.

- [ ] Drop brain instance vars now BrainLogic-owned:
  `plan_seq, plan_cost, plan_key, plan_cursor, plan_labels,
  true_pickups, true_dropoffs, leg_state, last_goal_pt,
  last_pickup_seen_ns, goal_sent_ns, _leg_state_since_ns`.

- [ ] **NO `/map` subscription** in slice 1.
- [ ] **NO `last_goal_sent_s` brain mirror.**

## Task 4 — Smoke tests under `misc/brain_smoke/`

- [ ] Create `misc/brain_smoke/test_brain_logic.py`. Run command:
  `PYTHONPATH=src/project python misc/brain_smoke/test_brain_logic.py`
  from repo root.
- [ ] Test fixtures:

  ```python
  def make_prm(collision: bool = False):
      """Default 5-node connected fixture; collision=True returns 3-node
      same-snap geometry for test 8."""
      if collision:
          nodes = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]
      else:
          nodes = [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (1.0, 1.0), (0.5, 1.5)]
      adj = {n: [] for n in nodes}
      # Connect all pairs with Euclidean weights (slice 1 doesn't care
      # about realistic edges; tests just need reachability).
      for i, a in enumerate(nodes):
          for b in nodes[i+1:]:
              w = math.hypot(a[0]-b[0], a[1]-b[1])
              adj[a].append((b, w)); adj[b].append((a, w))
      return nodes, adj

  def make_ride(sx, sy, ex, ey, price=10.0, ttl=120.0) -> Ride:
      return Ride(key=(sx, sy, ex, ey), start_point=(sx, sy),
                  end_point=(ex, ey), price=price, time_left_s=ttl)

  def make_snapshot(pose=(0.0, 0.0), prm=None, game_rides=(), cab_rides=(),
                    initialpose_received=True, now_s=0.0) -> WorldSnapshot:
      nodes, adj = prm if prm is not None else make_prm()
      return WorldSnapshot(
          now_s=now_s, pose=pose, world=None,
          prm_nodes=nodes, prm_adj=adj,
          game_rides=list(game_rides), cab_rides=list(cab_rides),
          initialpose_received=initialpose_received)

  def make_events(new_initialpose=False, last_pickup_t_s=None,
                  last_pickup_id=None) -> Events:
      return Events(new_initialpose=new_initialpose,
                    last_pickup_t_s=last_pickup_t_s,
                    last_pickup_id=last_pickup_id)

  def make_idle_logic_post_ready(prm=None) -> BrainLogic:
      """Returns a BrainLogic in stable post-/ready IDLE state. If prm
      is None, defaults to make_prm() (the setup tick needs a populated
      PRM to pass the PRM gate). The PRM is used only during setup;
      tests supply their own PRM in subsequent snapshots."""
      if prm is None: prm = make_prm()
      logic = BrainLogic(BrainLogicConfig())
      action = logic.step(make_snapshot(prm=prm), make_events(new_initialpose=True))
      assert action.kind == 'publish_ready', f'helper setup expected publish_ready, got {action.kind}'
      return logic
  ```

- [ ] Tests (13 total; harness runs sequentially, exits nonzero on fail):

  1. `test_init_blocked_no_initialpose`: fresh logic + snapshot with
     `initialpose_received=False` → `action.kind == 'noop'`, `logic.fsm == 'INIT'`.

  2. `test_initialpose_with_prm_publishes_ready_same_tick`: fresh logic;
     `step(make_snapshot(prm=...), Events(new_initialpose=True))` →
     `action.kind == 'publish_ready'` AND `logic.fsm == 'IDLE'`.

  2b. `test_re_initialpose_does_not_re_publish_ready`: after test-2
      setup, second `step(make_snapshot(), Events(new_initialpose=True))`
      → `action.kind == 'noop'` (assert on `.kind` only, not `.log`).

  3. `test_idle_with_rides_but_empty_prm_is_noop`: `make_idle_logic_post_ready()`;
     snapshot with rides + `prm_adj == {}` → `action.kind == 'noop'`,
     `logic.fsm == 'IDLE'`.

  4. `test_idle_with_no_rides_is_noop`: post-ready logic + empty game +
     empty cab → `action.kind == 'noop'`, `action.log == 'no rides'`.

  5. `test_idle_with_rides_emits_send_goal`: post-ready logic + default
     PRM + 1 ride `make_ride(0.4, 0.4, 0.95, 0.05)`. Snap of `(0.4, 0.4)`
     against `make_prm()` is `(0.5, 0.5)`. Assertions:
     - `action.kind == 'send_goal'`
     - `(action.goal_x, action.goal_y) == (0.5, 0.5)` (exact)
     - `abs(action.goal_theta - math.atan2(0.4-0.5, 0.4-0.5)) < 1e-9`
     - `logic.fsm == 'DRIVING'`

  6. `test_driving_pickup_before_goal_does_not_advance`: tick to DRIVING;
     subsequent tick with `last_pickup_t_s = logic.goal_sent_s - 0.01`
     → cursor unchanged, fsm stays DRIVING.

  7. `test_driving_pickup_after_goal_advances`: same setup;
     `last_pickup_t_s = logic.goal_sent_s + 0.01` → cursor +1,
     fsm → IDLE.

  8. `test_advance_then_same_snap_node_republishes`: post-ready logic
     with `make_prm(collision=True)` (3 nodes); 1 ride
     `make_ride(0.95, 1.0, 1.05, 1.0)` (both snap to `(1, 1)`). Solver
     produces `[start@(0,0), pickup@(1,1), dropoff@(1,1)]`. Tick 1 →
     `send_goal` to `(1, 1)`. Tick 2 with pickup-after-goal event →
     `noop` (advance happens; fsm IDLE; cursor++). Tick 3 →
     `action.kind == 'send_goal'` with
     `(action.goal_x, action.goal_y) == (1.0, 1.0)` (NOT noop). Pins
     `last_goal_pt = None` invariant from brain.py:194.

  9. `test_solver_carry_aware`: 1 carried + 1 pending. Solver invariants:
     - `plan_seq[0] == ('start', -1, robot_snap)`
     - for each `i` in `carried_idxs`: no `('pickup', i, ...)` in
       `plan_seq` AND exactly one `('dropoff', i, ...)` somewhere in
       `plan_seq[1:]`
     - for pending ride `j`: index of `('pickup', j, ...)` <
       index of `('dropoff', j, ...)`

  10. `test_dedup_same_goal_doesnt_republish`: post-ready logic →
      DRIVING via send_goal; next tick (still DRIVING, no events) →
      `action.kind == 'noop'`.

  11. `test_logic_telemetry_keyset`:
      `set(logic.telemetry().keys()) ==
       {'leg_state', 'leg_state_since_ns', 'current_target', 'plan', 'graph'}`
      exactly. Also assert `'fsm' not in`, `'fsm_since_s' not in`,
      `'goal_sent_s' not in`.

  12. `test_no_ros_imports`:
      ```python
      import ast, subprocess, os, sys
      MODULE_PATH = 'src/project/project/lowlevel/brain_logic.py'
      BLACKLIST = {'rclpy', 'geometry_msgs', 'nav_msgs', 'std_msgs',
                   'visualization_msgs', 'game_msgs'}
      tree = ast.parse(open(MODULE_PATH).read())
      for node in ast.walk(tree):
          if isinstance(node, ast.Import):
              for alias in node.names:
                  root = alias.name.split('.')[0]
                  assert root not in BLACKLIST and not alias.name.startswith('project.nodes.'), \
                      f'forbidden import: {alias.name}'
          elif isinstance(node, ast.ImportFrom):
              if node.module is None: continue
              root = node.module.split('.')[0]
              assert root not in BLACKLIST and not node.module.startswith('project.nodes.'), \
                  f'forbidden from-import: {node.module}'
      # Subprocess: confirm import doesn't transitively pull rclpy.
      result = subprocess.run(
          [sys.executable, '-c',
           "import sys; import project.lowlevel.brain_logic; "
           "assert 'rclpy' not in sys.modules; "
           "assert 'geometry_msgs' not in sys.modules; "
           "assert 'std_msgs' not in sys.modules"],
          env={**os.environ, 'PYTHONPATH': os.path.abspath('src/project')},
          cwd=os.path.abspath('.'), check=False, capture_output=True, text=True)
      assert result.returncode == 0, f'subprocess import failed: {result.stderr}'
      ```

  13. `test_wire_payload_schema_byte_compatible` (rev 3 simplified —
      directly imports `build_wire_payload`):
      ```python
      from project.lowlevel.brain_logic import build_wire_payload, BrainLogic
      from project.config import BrainLogicConfig
      logic = BrainLogic(BrainLogicConfig())
      logic_tel = logic.telemetry()
      brain_state = {
          'play_game':            True,
          'initialpose_received': False,
          'goal_sent_s':          0.0,
          'game':                 None,
          'recent_pickups':       [],
          'prm_node_count':       0,
          'prm_edge_count':       0,
      }
      payload = build_wire_payload(logic_tel, brain_state, now_ns=1_000_000_000)
      EXPECTED_KEYS = {
          'leg_state', 'leg_state_since_ns', 't_ns', 'play_game',
          'initialpose_received', 'goal_sent_age_s', 'game',
          'recent_pickups', 'graph', 'current_target', 'plan'}
      assert set(payload.keys()) == EXPECTED_KEYS, \
          f'wire schema drift: got {set(payload.keys()) ^ EXPECTED_KEYS}'
      ```

- [ ] Harness:
  ```python
  TESTS = [test_init_blocked_no_initialpose, ..., test_wire_payload_schema_byte_compatible]
  def main():
      ok, fail = 0, []
      for t in TESTS:
          try:
              t(); ok += 1; print(f'  OK   {t.__name__}')
          except AssertionError as e:
              fail.append(t.__name__); print(f'  FAIL {t.__name__}: {e}')
      print(f'\n{ok}/{len(TESTS)} passed')
      sys.exit(0 if not fail else 1)
  if __name__ == '__main__': main()
  ```

## Task 5 — Verify no regressions

- [ ] `colcon build --packages-select project` clean.
- [ ] `PYTHONPATH=src/project python misc/replan_smoke/test_replan.py`
  still passes.
- [ ] Manual smoke (falsifiable checklist):
  1. Launch `drivesystem.launch.py`. Set initialpose in RViz.
  2. After PRM is built (currently lazy — slice 4 fixes), within 2 s
     `ros2 topic echo /ready --once` returns `data: true`.
  3. `ros2 topic echo /brain/status --once` payload has EXACTLY keys
     `{leg_state, leg_state_since_ns, t_ns, goal_sent_age_s, play_game,
     initialpose_received, current_target, plan, game, recent_pickups,
     graph}`. NOT `{fsm, fsm_since_s, goal_sent_s}`.
  4. Dashboard `brain.js` panel renders w/o console errors; state badge
     + "time in state" counter update.
  5. Set goal pose in RViz → brain logs `step 1/N: ...`;
     `/planner_goal_pose` pubbed once per leg; `/brain_target_marker`
     shows red dot at the target; `/brain_rides_marker` shows green
     pickup spheres + orange dropoff spheres with P{i}/D{i} text.
  6. `ros2 topic hz /brain/status` ≈ `BRAIN_CONFIG.tick_hz`.
  7. OCCUPIED-hang reproduction: load `churchsidemaze1.yaml`; generate
     a ride at an inflated/occupied cell; observe brain logs `step 1/N`
     then `goal_sent_age_s` growing without bound; no `/picked_up`
     events. Unchanged from today; slice 2 fixes.
- [ ] With `play_game=False` in `BRAIN_CONFIG`: launch brain;
  `ros2 topic echo /ready --once` blocks (no message). Confirms gate.

## Acceptance criteria (slice 1)

- All 13 brain_logic smoke tests pass.
- `colcon build --packages-select project` clean.
- `replan_smoke/test_replan.py` still passes.
- Manual smoke step 3 confirms wire schema matches today's brain.py:632-647.
- `brain.py` ≤ 280 lines (down from 718). `brain_logic.py` ≤ 500 lines
  (rev 3: budget raised from 450 to absorb `build_wire_payload` free fn).
- No ROS imports in `brain_logic.py` (test 12).
- `/ready` pubbed exactly once per `BrainNode` lifetime after initialpose
  + PRM available, only if `play_game=True`.

## Out-of-scope reminders

- OCCUPIED hang not fixed by slice 1 (slice 2 fixes unreachable-marker
  variant; slice 4 fixes bootstrap-no-PRM variant).
- Dashboard `brain.js` still reads `leg_state` / `leg_state_since_ns` /
  `t_ns` — preserved. Slice 6 ships rename with the panel diff.
- `WorldSnapshot.world` always `None` until slice 5. `WorldSnapshot.pose`
  is `(x, y)` only; yaw added in slice 5 with the conversion formula.
- `BrainLogic.goal_sent_s` is a public attribute; not in `telemetry()`.
- `build_wire_payload` is the canonical wire-format builder. Test 13
  pins its keyset; any future schema change must update both.
