# Brain Logic: How the Robot Decides What To Do

This document traces the full decision loop from incoming ROS messages to a
published goal pose, explains every state transition, and calls out exactly
where the current `/picked_up` deadlock lives.

---

## Architecture Overview

```
ROS world
  ├─ /game_state     (GameState)   ─┐
  ├─ /taxi_state     (TaxiState)    │  BrainNode (brain.py)
  ├─ /pose_estimate  (PoseStamped)  │  thin ROS shell
  ├─ /prm_samples_markers           │   • stores latest msgs
  ├─ /initialpose                   │   • builds WorldSnapshot + Events
  └─ /picked_up      (Int64)  ──────┘   • calls BrainLogic.step()
                                         • executes returned Action
                                              │
                                         BrainLogic (brain_logic.py)
                                         pure Python, no ROS
                                          • FSM (INIT / IDLE / DRIVING)
                                          • route solver
                                          • plan cache
```

The split keeps all testable logic in `brain_logic.py` and all ROS I/O in
`brain.py`. The two talk through three plain dataclasses:

| Dataclass | Direction | Purpose |
|---|---|---|
| `WorldSnapshot` | node → logic | current world state (pose, graph, rides) |
| `Events` | node → logic | edge-triggered inputs (initialpose, pickup scan) |
| `Action` | logic → node | what to do this tick (`noop` / `send_goal` / `publish_ready`) |

---

## Data Model

### Ride ([game_msgs/Ride.msg](../common/game_msgs/msg/Ride.msg))

```
geometry_msgs/Point  start_point   ← pickup location (map frame)
geometry_msgs/Point  end_point     ← dropoff location
int64                price         ← game score awarded on completion
builtin_interfaces/Duration  ride_time_left  ← countdown until ride expires
```

Rides appear in two places:

- **`/game_state`** (`GameState.rides`) — rides still available for pickup
- **`/taxi_state`** (`TaxiState.rides`) — rides currently in the cab

`msg_to_ride()` in [brain_logic.py:89](project/lowlevel/brain_logic.py#L89) lifts a raw msg into a `Ride`
dataclass and ages `time_left_s` by the message's receive-latency so the
solver works with live countdowns rather than stale stamps.

### Stable Ride IDs

Every unique ride gets a permanent integer ID (`P0`, `P1`, ...) assigned the
first time it is seen via `ensure_ride_ids()` at
[brain_logic.py:360](project/lowlevel/brain_logic.py#L360).

- First batch is sorted by `time_left_s` ascending so `P0` = soonest-to-expire.
- IDs survive re-planning and initialpose resets; they never change once
  assigned.
- When a ride moves from `game_state` (pending) into `taxi_state` (carried),
  its label changes from `P{i}` to `C{i}` using the **same** `i`.
- Used in RViz markers, dashboard tables, and the plan log.

---

## The PRM Graph

The brain doesn't plan over a pixel grid. It uses a **Probabilistic Roadmap**
(PRM) graph pre-built by the planner node and broadcast as a `MarkerArray` on
`/prm_samples_markers`.

`cb_prm()` at [brain.py:110](project/nodes/brain.py#L110) parses two marker namespaces:

| ns | content |
|---|---|
| `prm_samples` | list of node positions (x, y) |
| `prm_edges` | LINE_LIST — points come in pairs, each pair = one edge |

`_rebuild_graph()` at [brain.py:152](project/nodes/brain.py#L152) assembles an
adjacency dict `{node: [(neighbour, euclidean_weight), ...]}`.

All snapping (robot pose → nearest node, ride endpoint → nearest node) uses
`_snap_to_prm()` at [brain_logic.py:105](project/lowlevel/brain_logic.py#L105) — simple nearest-neighbour.

---

## The Main Loop: `tick()`

[brain.py:185](project/nodes/brain.py#L185) fires at `tick_hz = 2 Hz`.

```
tick()
  1. _publish_telemetry()       ← always, even if gated below
  2. guard: play_game?          ← config flag; if False, stop here
  3. _build_snapshot()          ← returns None if pose or game_state missing
  4. _drain_events()            ← atomically consume pending edge flags
  5. logic.step(snapshot, events) ← all decisions happen here
  6. _apply_action(action)      ← publish goal / ready / nothing
```

### `_build_snapshot()` — [brain.py:198](project/nodes/brain.py#L198)

Assembles `WorldSnapshot` from cached messages:

- `pose` — latest `(x, y)` from `/pose_estimate`
- `game_rides` — latest `GameState.rides` lifted to `Ride` dataclasses,
  aged by `(now - game_state_rx_s)` so time-left is fresh
- `cab_rides` — latest `TaxiState.rides` (or `[]` if no taxi state yet)
- `prm_nodes`, `prm_adj` — cached from last `cb_prm` call
- `initialpose_received` — latched bool

Returns `None` (skips the tick) if `robot_pose` or `game_state` is absent.

### `_drain_events()` — [brain.py:221](project/nodes/brain.py#L221)

Returns an `Events` struct and **clears** the pending fields so each event
fires exactly once:

| Event field | Set by | Cleared after |
|---|---|---|
| `new_initialpose` | `cb_initialpose()` | this tick |
| `last_pickup_t_s` | `cb_pickup()` | this tick |
| `last_pickup_id` | `cb_pickup()` | this tick |

---

## BrainLogic.step() — [brain_logic.py:408](project/lowlevel/brain_logic.py#L408)

This is where every decision is made. It runs synchronously inside `tick()`.

### Step 1 — Ride ID bookkeeping
```python
self.ensure_ride_ids(w.game_rides, w.cab_rides)
self._refresh_live_labels(w)
```
Registers any newly-seen rides and rebuilds the `RideKey → label` map.

### Step 2 — initialpose reset
```python
if ev.new_initialpose:
    self._set_fsm('IDLE', w.now_s)
    self.plan_seq = None
    self.plan_key = None
    self.last_goal_pt = None
```
Any new pose calibration wipes the plan and resets the FSM to IDLE, so the
robot starts fresh from its current position.

### Step 3 — Gate: prerequisites
```python
if not w.initialpose_received:   return noop
if not w.prm_adj:                return noop   # no map yet
```

### Step 4 — /ready one-shot
```python
if self.fsm == 'IDLE' and not self._ready_published:
    self._ready_published = True
    return Action.publish_ready()
```
Published once when the brain has pose + PRM and is ready to accept game
commands. Uses a latched (`TRANSIENT_LOCAL`) topic so late subscribers still
see it.

### Step 5 — **Pickup scan advance** ← the broken gate
```python
if (self.fsm == 'DRIVING'
        and ev.last_pickup_t_s is not None
        and ev.last_pickup_t_s > self.goal_sent_s):
    self.plan_cursor += 1
    self.last_goal_pt = None
    self._set_fsm('IDLE', w.now_s)
```
If the FSM is DRIVING **and** a `/picked_up` scan arrived *after* the current
goal was sent, advance the plan cursor by one and drop back to IDLE so the
next tick sends the following leg's goal.

**This is the deadlock.** No node publishes `/picked_up`, so `ev.last_pickup_t_s`
is always `None` while driving, and the cursor never advances past a pickup
leg. See [the fix section](#the-deadlock-and-how-to-fix-it) below.

### Step 6 — Replan if inputs changed
```python
inputs = self._plan_inputs(w)       # snap + hash
if key != self.plan_key:
    self._replan(...)               # runs the solver
```
`_plan_inputs()` at [brain_logic.py:499](project/lowlevel/brain_logic.py#L499) snaps robot pose and all ride
endpoints to the nearest PRM nodes, then builds a cache key from:

```python
key = (
    tuple((p[1], p[2]) for p in carried),   # carried snapped pu/do
    tuple((p[1], p[2]) for p in pending),   # pending snapped pu/do
    len(w.prm_adj),                         # forces replan on graph rebuild
    int(w.now_s // replan_period_s),        # periodic replan every 5s
)
```

A replan always resets `plan_cursor = 1` (skipping the synthetic `'start'`
entry at index 0) and rebuilds `plan_labels`, `plan_keys`, `true_pickups`,
`true_dropoffs`.

### Step 7 — Skip `abandon` entries
```python
while plan_seq[plan_cursor][0] == 'abandon':
    plan_cursor += 1
```
`abandon` steps are synthetic — the solver inserts them when it decides to
give up a carried passenger (never the best strategy under normal conditions,
but allowed by the solver). They are silently consumed.

### Step 8 — DRIVING dedup / preempt gate
When already DRIVING toward a goal, the brain checks the *new* plan's current
step against `last_goal_pt`:

- **Same target** → `noop` (don't spam republishes while navigating)
- **Different target and old goal still in the new plan** → only preempt if
  `(new_score - cached_score) >= preempt_min_gain` (default 1.0 pts). Prevents
  thrashing if a new ride appears that's only marginally better.
- **Old goal vanished from the plan** → always send the new goal immediately.

### Step 9 — Send goal
```python
true_pt = self.true_pickups[idx] or self.true_dropoffs[idx]
theta = atan2(true_pt[1] - node[1], true_pt[0] - node[0])
self.last_goal_pt = node
self.goal_sent_s  = w.now_s
self._set_fsm('DRIVING', w.now_s)
return Action.send_goal(node[0], node[1], theta, log=...)
```
The goal is sent to the **snapped PRM node** but the orientation (`theta`)
points toward the **true (unsnapped) passenger location** so the camera faces
the ArUco marker on arrival.

---

## The Route Solver

### `_replan()` — [brain_logic.py:554](project/lowlevel/brain_logic.py#L554)

Orchestrates the solve:

1. Concatenates `carried + pending` into `all_rides` — carried first so their
   indices `[0..len(carried)-1]` match `in_cab_init`.
2. Builds the distance matrix with `_compute_dist_matrix()` — all-pairs
   A* over the PRM graph for the key nodes (robot + all pickups + all dropoffs).
3. Calls `_solve_maxscore()`.

### `_solve_maxscore()` — [brain_logic.py:226](project/lowlevel/brain_logic.py#L226)

**Branch-and-bound DFS that maximises discounted score** (not minimises
distance). Key parameters from `BrainLogicConfig`:

| Config field | Default | Role |
|---|---|---|
| `gamma_per_s` | 0.98 | time-discount: score × 0.98^(seconds_elapsed) |
| `pickup_bonus_frac` | 0.5 | fraction of price awarded at pickup; rest at dropoff |
| `effective_speed_mps` | 0.3 m/s | used to convert PRM distance → travel time |
| `capacity` | 2 | max simultaneous passengers in cab |
| `preempt_min_gain` | 1.0 pts | min score improvement to preempt a running leg |

**State** at each DFS node:

```
(loc, in_cab, completed, abandoned, elapsed, score, seq)
```

**Pruning** — upper-bound estimate on remaining score:

```python
ub = score
   + sum(race_factor(i) * (pu_w + 1.0) * prices[i] * gamma^elapsed
         for i in pending_viable)
   + sum(race_factor(i) * 1.0 * prices[i] * gamma^elapsed
         for i in cab_dropoff_viable)
```
`pending_viable` = rides we can still complete before expiry.
`race_factor(i)` = `1.0` if already in the cab, else `(1 - p_other[i])` —
a placeholder for the probability another robot steals the ride (currently
always 1.0 because `p_other` is all zeros).

**Memo** — Pareto frontier per `(loc, in_cab, completed, abandoned)`:
a later state with `elapsed ≤ e2 AND score ≥ s2` dominates and prunes.

**Branches** at each node:
1. **Pickup** any pending ride that fits in the cab and is reachable before
   expiry. Awards `race_factor * pickup_bonus_frac * price * gamma^arrival_time`.
2. **Dropoff** any in-cab ride reachable before expiry. Awards
   `race_factor * price * gamma^arrival_time`.
3. **Abandon** any in-cab ride (drop without scoring) — allows the solver to
   cut losses on a ride that's blocking a more profitable path.

The output `best_seq` is a list of `(kind, ride_idx, prm_node)` tuples:

```python
[('start',   -1, robot_snap),
 ('pickup',   0, pu_node_0),
 ('dropoff',  0, do_node_0),
 ('pickup',   1, pu_node_1),
 ...]
```

`plan_cursor` starts at `1` (skips the `'start'` entry which just records
where the robot was when the plan was made).

---

## What Happens After Pickup (Intended Behavior)

When `plan_cursor` points at a `('pickup', idx, node)` entry:

1. Robot drives to `node` (the PRM node nearest the passenger's `start_point`).
2. The robot is oriented toward the **true** passenger location so the camera
   faces the ArUco marker.
3. **An ArUco detector node** (not yet implemented) scans the marker and
   publishes `Int64(data=marker_id)` on `/picked_up`.
4. `cb_pickup()` at [brain.py:136](project/nodes/brain.py#L136) timestamps the detection and stores it in
   `_pending_last_pickup_t_s`.
5. Next `tick()`, `_drain_events()` picks it up as `ev.last_pickup_t_s`.
6. **Step 5** of `BrainLogic.step()` fires: `cursor += 1`, FSM → IDLE.
7. Next entry in `plan_seq` is typically `('dropoff', idx, do_node)`.
8. Step 9 sends the dropoff goal — the robot drives to the passenger's
   `end_point` and the game server awards the score.

The **game server** (not this robot) is responsible for registering that the
passenger is in the cab — that's why `taxi_state.rides` populates after a
successful pickup. The brain trusts `TaxiState` to tell it what's carried.

---

## The Deadlock and How To Fix It

**Problem:** nothing publishes to `/picked_up`.

The `6b1508f` commit removed the `autodrive_status` subscription entirely.
Before that commit, the brain advanced the cursor when `autodrive` reported
`S_DONE`. Now the **only** advance mechanism is the `/picked_up` scan, but no
ArUco detector node exists in the system.

### Option A — Re-add autodrive_status coupling (quick fix)

Subscribe to `autodrive_status` (Int32MultiArray) as before. When it reports
`S_DONE` while at a pickup leg, advance the cursor. `/picked_up` can then
be added on top later as an optional confirmation gate.

The relevant state values (from `autodrive.py`):
```python
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4
```

### Option B — Implement an ArUco detector node (full solution)

Add a node that:
1. Subscribes to the camera image topic
2. Detects ArUco markers using OpenCV's `cv2.aruco`
3. Publishes `Int64(data=marker_id)` on `/picked_up` when a marker is seen

Wire it into [launch/drivesystem.launch.py](launch/drivesystem.launch.py)
alongside the other nodes. The brain is already written to handle this
correctly — it just needs the publisher side.

---

## FSM State Diagram

```
          ┌──────────────────────────────────────────┐
          │                                          │
          ▼                                          │
        INIT  ─── initialpose received ──►  IDLE ───┘
                                             │
                                  plan ready + goal computed
                                             │
                                             ▼
                                         DRIVING
                                             │
                              /picked_up arrives (after goal_sent_s)
                                             │
                                             ▼
                                           IDLE  ──► (next leg)
```

The only exit from `DRIVING` is a `/picked_up` scan. There is no timeout,
no fallback to `autodrive_status`, and no manual override (other than
republishing `/initialpose` to reset).

---

## Config Reference ([project/config.py](project/config.py))

| Field | Value | Description |
|---|---|---|
| `tick_hz` | 2.0 Hz | Decision loop rate |
| `capacity` | 2 | Max passengers in cab simultaneously |
| `goal_dedup_tol_m` | 0.05 m | Suppress republish if goal is within this distance |
| `unreachable_cost` | 1e6 | A* returns this if no path exists (heavily penalises disconnected nodes) |
| `effective_speed_mps` | 0.3 m/s | Used to convert PRM distance → travel time for the solver |
| `gamma_per_s` | 0.98 | Time-discount factor; score decays by 0.98 per second of travel |
| `pickup_bonus_frac` | 0.5 | 50% of price at pickup, 50% at dropoff |
| `replan_period_s` | 5.0 s | Force replan every N seconds even if nothing changed |
| `preempt_min_gain` | 1.0 pts | Min score improvement to interrupt a running drive leg |
