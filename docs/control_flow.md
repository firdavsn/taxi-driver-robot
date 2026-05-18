# System Control Flow

End-to-end documentation of the ROS2 autonomous driving stack in [src/project/](src/project/). This document traces every ROS topic, every node, every state machine, and the full pipeline from a user clicking a goal on the dashboard down to PWM signals reaching the motor driver.

---

## 1. High-Level Architecture

The system is split between an **onboard** Raspberry Pi (the robot) and an optional **offboard** laptop (for heavyweight MPC). The split is controlled by `OFFLOAD = True/False` in [launch/drivesystem.launch.py](src/project/launch/drivesystem.launch.py).

```
                          +-------------------+
                          |   USER (RViz UI)  |
                          |  - /goal_pose     |
                          |  - /initialpose   |
                          +---------+---------+
                                    |
                                    v
+-----------------------------------+------------------------------------+
|                            ONBOARD (Pi)                                |
|                                                                        |
|   detect ---/robot_detections--+                                       |
|     ^                          |                                       |
|     |  /scan                   v                                       |
|   (lidar)              +--------------+                                |
|     |                  |     plan     |---/path---+                    |
|     |                  +-----+--------+           |                    |
|     |                        ^                    v                    |
|     |  /pose_estimate        |              +-----------+              |
|     |    +-------------------+              | autodrive |--+           |
|     v    |                                  +-----+-----+  |           |
|   +----------+                                    ^        |           |
|   | localize |<-----/odom--------+ +/cmd_vel-->+--+--------+ /cmd_vel  |
|   +----------+                   | |                                   |
|       ^                          | v                                   |
|       | /scan              +-----------+                               |
|       |                    | odometry  |                               |
|       |                    +-----+-----+                               |
|       |                          ^                                     |
|       |       /wheel_state       | /wheel_command                      |
|       |             +------------+                                     |
|       |             |                                                  |
|       |     +--------------+                                           |
|       +---->| wheelcontrol |---PWM--> motors (I2C 0x5D)                |
|             +------+-------+                                           |
|                    ^                                                   |
|                    +--- encoders (GPIO quadrature) / gyro (I2C 0x68)   |
+------------------------------------------------------------------------+
                                    ^
                                    | /path, /odom, /pose_estimate, /obstacle_map
                                    v
+------------------------------------------------------------------------+
|                          OFFBOARD (Laptop, if OFFLOAD=True)            |
|                                                                        |
|     +---------+    +-----------+    +-------------------+              |
|     |  rviz2  |    |map_server |    |      trajopt      |              |
|     +---------+    +-----+-----+    +---------+---------+              |
|                          | /map               | /trajopt/*             |
|                          v                    v                        |
|                       (consumers)          (autodrive)                 |
+------------------------------------------------------------------------+
```

---

## 2. Launch Files

| Launch file | Purpose | Nodes started |
|---|---|---|
| [drivesystem.launch.py](src/project/launch/drivesystem.launch.py) | Main autonomy stack on the Pi. Branches on `OFFLOAD`. | `wheelcontrol`, `odometry`, `localize`, `plan`, `detect`, `autodrive`, `robot_state_publisher` — plus `trajopt`, `rviz2`, `map_server`, `lifecycle_manager` when `OFFLOAD=False` |
| [offload.launch.py](src/project/launch/offload.launch.py) | Companion stack for the laptop when `OFFLOAD=True`. | `rviz2`, `map_server`, `lifecycle_manager`, `trajopt` |
| [goals2_demo.launch.py](src/project/launch/goals2_demo.launch.py) | Manual velocity testdrive. | `wheelcontrol`, `testdrive` (in xterm) |
| [goals3_demo.launch.py](src/project/launch/goals3_demo.launch.py) | Teleop only (no autonomy), with gyro-fused odom. | `wheelcontrolplus`, `odometry`, `robot_state_publisher`, `rviz2` |
| [dashboard.launch.py](src/project/launch/dashboard.launch.py) | Web dashboard for live wheel data. | `dashboard` (FastAPI on port 8080) |

---

## 3. Nodes

Each node is a single Python file in [src/project/project/nodes/](src/project/project/nodes/).

### 3.1 `wheelcontrol` — [nodes/wheelcontrol.py](src/project/project/nodes/wheelcontrol.py)

Low-level motor servo loop. Talks directly to hardware via [lowlevel/driver.py](src/project/project/lowlevel/driver.py), [lowlevel/encoder.py](src/project/project/lowlevel/encoder.py), and (in the `plus` variant) [lowlevel/gyro.py](src/project/project/lowlevel/gyro.py).

- **Servo rate:** 200 Hz. **Publish rate:** 50 Hz (every 4th tick).
- **Subscribes:** `/wheel_command` (JointState: desired wheel velocities, rad/s).
- **Publishes:** `/wheel_state` (actual pos+vel from encoders), `/wheel_desired` (internal target + PWM effort), `/stationary` (Bool, `plus` variant only).
- **Per-tick loop:**
  1. Read encoder ticks → wheel positions.
  2. Differentiate (optionally LPF) → wheel velocities.
  3. Integrate desired velocity → desired position, clamped to `ERROR_MAX_RAD`.
  4. Saturate command by `V_MAX`, `A_MAX`; bail to zero on stale command timeout.
  5. PI-ish position-error feedback with time-constant `T_FBK_S`.
  6. Map velocity → PWM via per-motor calibration (`pwm_per_rads` slope + `pwm_offset` deadzone).
  7. `Driver.set_drive()` → I2C 0x5D motor controller.
- **`plus` variant adds:** gyro-fused heading (gated by `/stationary`), stationary detection (`|vel| < vel_thresh_rads` for `hold_sec`), and motor keepalive PWM during stops to defeat stiction.

### 3.2 `odometry` — [nodes/odometry.py](src/project/project/nodes/odometry.py)

Body-kinematics bridge. Converts twists ↔ wheel velocities and integrates pose in the odom frame.

- **Subscribes:** `/cmd_vel` (Twist), `/wheel_state` (JointState), `/stationary` (Bool).
- **Publishes:** `/wheel_command` (JointState), `/odom` (Odometry), and the **`odom → base` TF**.
- **Inverse kinematics:** `lψ̇ = (vx − wz·d)/R`, `rψ̇ = (vx + wz·d)/R`. **Forward kinematics** uses the same Jacobian, integrated over wheel-angle deltas to step the pose.
- **Heading source:** encoder by default; gyro when `use_gyro_for_heading=True`. The `zero_motion_gyro_gating` option freezes the gyro integration while `/stationary` is True.

### 3.3 `localize` — [nodes/localize.py](src/project/project/nodes/localize.py)

Lidar scan-to-map registration. Refines the dead-reckoned `odom → base` chain by emitting `map → odom`.

- **Subscribes:** `/odom` (fast group, 50 Hz), `/scan` (slow group, 1 Hz), `/initialpose` (RViz, debug), `/map` (TRANSIENT_LOCAL).
- **Publishes:** **`map → odom` TF**, static **`map → grid` TF**, `/pose_estimate` (PoseStamped, map frame), `/visualization_marker_array` (debug overlays).
- **Algorithm:**
  1. On `/map` arrival, precompute a sparse wall-cell set and a nearest-wall lookup grid (EDT) via [lowlevel/world.py](src/project/project/lowlevel/world.py).
  2. On each `/scan`: project points to map frame using the cached odom→lidar TF, stride for efficiency, match against the wall set with the lookup grid, run weighted least-squares (optionally weighted by range), and update `map → odom` via an exponential LPF with time-constant `t_localize_s`.
  3. When stationary + gyro heading, the `dtheta` update is gated to avoid drift.

### 3.4 `detect` — [nodes/detect.py](src/project/project/nodes/detect.py)

Other-robot detection from lidar. The other bots carry a thin tower (~3.5 cm radius) that produces a distinctive arc in the scan.

- **Subscribes:** `/pose_estimate`, `/scan` (slow group), `/map`.
- **Publishes:** `/robot_detections` (PoseArray, map frame), `/robot_detections_markers` (orange disks for RViz).
- **Pipeline:**
  1. Project the scan to a 2.5 m bot-centered mask at 5 cm resolution.
  2. Run `check_for_semicircles_kasa` from [lowlevel/robot_detect.py](src/project/project/lowlevel/robot_detect.py) (Kasa circle fit, RMS-gated).
  3. Drop detections whose center sits within `wall_filter_dist_m` of any static wall (EDT).
  4. Rolling-window debounce (`detection_ttl_s = 1.0 s`) and NMS merge at `nms_merge_dist_m = 0.10 m`.
  5. Inflate from tower radius (3.5 cm) to body radius (15 cm) before emission.

### 3.5 `plan` — [nodes/plan.py](src/project/project/nodes/plan.py)

Lazy-PRM global planner with dynamic obstacle accumulation. Drives replanning when autodrive reports it is blocked.

- **Subscribes:** `/pose_estimate`, `/planner_goal_pose`, `/map`, `/initialpose` (debug), `/autodrive_status` (Int32MultiArray = `[state_code, path_id]`), `/scan` (for obstacle accumulation).
- **Publishes:** `/path` (Path, TRANSIENT_LOCAL), `/obstacle_map` (OccupancyGrid, 1 Hz), `/obstacle_map_markers`, `/prm_samples_markers`.
- **Replan state machine** (described in §5.2): IDLE → COLLECTING → PLANNING → IDLE.
- **PRM core** (from [lowlevel/planner.py](src/project/project/lowlevel/planner.py)): 500 samples, 15 neighbors, 0.05 m local-planner step, clearance 0.20 m. Includes **alley-dense supplemental sampling** (200 extra in narrow corridors), **medial-axis bias** (sample on the EDT ridge), and **clearance-biased edge cost** to keep paths centered.
- **Postprocessing:** greedy shortcut + uniform arc-length resample at 0.40 m.

### 3.6 `autodrive` — [nodes/autodrive.py](src/project/project/nodes/autodrive.py)

The autonomous driving controller. Consumes `/path` and emits `/cmd_vel` at the `/odom` rate (~50 Hz). Supports three driving strategies and a reactive escape behavior.

- **Subscribes:** `/odom` (fast), `/scan` (slow), `/path` (TRANSIENT_LOCAL), `/robot_detections` (slow), and — only in trajopt strategy — `/trajopt/traj_states`, `/trajopt/traj_controls`, `/trajopt/qp_infeasible`.
- **Publishes:** `/cmd_vel`, `/autodrive_status`, `/autodrive/corridor_marker`, `/autodrive/goal_marker`.
- See §5.1 for the full 7-phase state machine.

### 3.7 `trajopt` — [nodes/trajopt.py](src/project/project/nodes/trajopt.py)

MPC trajectory optimizer. Solves an SQP over a 30-step, 0.25 s horizon (7.5 s lookahead) at 10 Hz. Lives offboard when `OFFLOAD=True`.

- **Subscribes:** `/odom`, `/pose_estimate`, `/path` (TRANSIENT_LOCAL), `/obstacle_map` (TRANSIENT_LOCAL).
- **Publishes:** `/trajopt/traj_states` (Path), `/trajopt/traj_controls` (Float64MultiArray = `[v0,w0,…,v_{N-1},w_{N-1}]`), `/trajopt/qp_infeasible` (Bool), `/trajopt/markers`, `/trajopt/ref_markers`.
- The math (kinematics + Jacobians + obstacle constraints + OSQP solve) lives in [lowlevel/trajopt_solver.py](src/project/project/lowlevel/trajopt_solver.py). See §5.3.

### 3.8 `util` — [nodes/util.py](src/project/project/nodes/util.py)

Small shared utilities used by other nodes (TF lookups, geometry helpers, etc.). Not a runtime node.

---

## 4. Lowlevel Modules

All in [src/project/project/lowlevel/](src/project/project/lowlevel/). These are pure libraries (no ROS) consumed by the nodes above.

| Module | Class / Purpose | Consumed by |
|---|---|---|
| [driver.py](src/project/project/lowlevel/driver.py) | `Driver`: I2C 0x5D motor PWM driver with `set_drive`, `enable`, `disable`. | `wheelcontrol` |
| [encoder.py](src/project/project/lowlevel/encoder.py) | `Encoder`: pigpio quadrature decoder (16 cnt/motor-rev, 780/wheel-rev). | `wheelcontrol` |
| [gyro.py](src/project/project/lowlevel/gyro.py) | `Gyro`: I2C 0x68 IMU with auto-calibration on startup. | `wheelcontrolplus` |
| [world.py](src/project/project/lowlevel/world.py) | `OccupancyGridWorld`: static+dynamic occupancy, EDT lookups, log-odds accumulation, robot-detection inflation. | `plan`, `trajopt`, `detect` |
| [planner.py](src/project/project/lowlevel/planner.py) | `Planner`: lazy-PRM with clearance/medial-axis bias and postprocessing. | `plan` |
| [trajopt_solver.py](src/project/project/lowlevel/trajopt_solver.py) | `robot_kinematics`, `kinematics_jacobians`, `obstacle_constraint`, `solve_sqp` (OSQP-based MPC). | `trajopt` |
| [robot_detect.py](src/project/project/lowlevel/robot_detect.py) | Three semicircle-fit detectors: `_simple` (CCs), `_kasa` (Kasa circle fit; default), `_hough` (OpenCV). | `detect` |

---

## 5. State Machines

### 5.1 `autodrive` — 7-Phase Controller

```
                       +------+
                       | IDLE |
                       +--+---+
                          |   new /path
                          v
                     +--------+
                     | ROTATE |  (|θ_err| > θ_close)
                     +---+----+
                         | θ_err ≤ θ_close
                         v
              +----------+----------+
              |        DRIVE         |<-----------+
              | vx = sat(d/t·cos θ)  |            |
              | wz = sat(θ_err/t)    | intermediate waypoint reached
              +----+--------+--------+  → pop deque, restart from DRIVE
                   |        |
   final waypoint  |        +----------------+
                   v                         |
              +--------+                     |
              | ALIGN  | |θ_err| > θ_done    |
              +---+----+                     |
                  | θ_err ≤ θ_done           |
                  v                          |
              +------+                       |
              | DONE | (terminal; zero cmd)  |
              +------+                       |
                                             |
   ANY non-trajopt phase ── /path empty ──→  GAVE_UP (latched until next /path)
   ANY phase ── path_blocked > trigger_after_s ──→  UNSTICK (reactive escape)
```

**Strategies** (selected by config `driving_strategy`):

1. `rotate_then_drive` — explicit ROTATE phase before driving straight.
2. `always_drive_cos_scale` — *(default)* skip ROTATE; `vx` scales by `cos(θ_err)` so the bot rolls through corners.
3. `trajopt` — follow `/trajopt/traj_states`. On `qp_infeasible` or trajectory timeout, fall back to `fallback_strategy` for at least `fallback_min_dwell_s = 1.5 s` before retrying.

**Corridor gate** — direction-aware lidar collision check using forward and reverse rectangles (half-width 0.15 m). Blocks `vx>0` if forward is occupied, `vx<0` if reverse is. `wz` is always allowed. Optional **proximity slowdown** ramps `vx` linearly from `slow_start_m = 0.20 m` down to a hard stop at `stop_dist_m`.

**UNSTICK phase** — entered when the corridor stays blocked beyond `unstick.trigger_after_s` (default 3 s). Computes a repulsion vector from in-corridor lidar hits (`−Σ hit/|hit|³`), rotates to face it (or away, whichever is closer), and creeps at `v_unstick = 0.05 m/s` with the corridor gate bypassed. Exits when both corridors clear, or distance/time budget is exhausted (→ GAVE_UP), or the repulsion vector is degenerate.

### 5.2 `plan` — Replan State Machine

```
        +------+
   +--->| IDLE |<---+
   |    +--+---+    |
   |       | /autodrive_status: state=S_BLOCKED on matching path_id
   |       v        |
   |  +------------+|
   |  | COLLECTING ||  accumulate obstacle.scan_count lidar scans
   |  +-----+------+|  via world.accumulate_scan_logodds(...)
   |        |       |
   |        v       |
   |  +----------+  |
   +--| PLANNING |--+
      +----------+
         |
         |  commit_obstacles(threshold) →
         |  augment_robot_detections(tower_r → body_r) →
         |  PRM (re-validates lazy edges against new EDT) →
         |  publish /path (or empty /path if max_attempts exceeded)
         v
       IDLE
```

Triggers:
- **Fresh `/planner_goal_pose`** — clear obstacle map (new episode), plan immediately.
- **Rising-edge `S_BLOCKED`** on the current `path_id` — enter COLLECTING.
- **`S_DONE` / `S_GAVE_UP`** — drop the goal, return to IDLE.
- **Plan failure ≥ `replan_max_attempts`** — publish empty `/path` (GAVE_UP signal to autodrive).

### 5.3 `trajopt` — Per-Tick MPC Solve (10 Hz)

```
1. Gate on (waypoints_received && pose_received).
2. Delay compensation: forward-predict (x, y, θ) by delay_s using current (v, w).
3. Warm-start sanity check: if predicted state diverges from prior x_nom[0]
   beyond threshold, discard warm start (pose discontinuity).
4. Build arc-length nominal trajectory: sample /path at v_max·dt spacing,
   producing a kinematically feasible seed.
5. SQP loop (sqp_iters = 4):
     a. Linearize f(x, u) at (x_nom, u_nom) → A_k, B_k, F_k.
     b. Sample EDT at each horizon point → obstacle linearization C_k, D_k.
     c. Build QP:
          min  Σ ‖x − x_ref‖²_Q + ‖u − u_ref‖²_R + obs_slack²
          s.t. x_{k+1} = A_k x_k + B_k u_k + F_k
               EDT_dist(x_k) ≥ dsafe_m  (soft via slack)
               v ∈ [-v_max, v_max], w ∈ [-wz_max, wz_max]
     d. OSQP solve. If solver fails → set qp_infeasible=True.
     e. Update (x_nom, u_nom).
6. Early exit if avg per-cell state delta < sqp_converge_tol.
7. Publish /trajopt/traj_states, /trajopt/traj_controls, /trajopt/qp_infeasible.
```

Discrete unicycle integrator (handles `w → 0` via `sinc`):

```
x_{k+1}     = x_k + v·dt·sinc(w·dt/2)·cos(θ_k + w·dt/2)
y_{k+1}     = y_k + v·dt·sinc(w·dt/2)·sin(θ_k + w·dt/2)
θ_{k+1}     = θ_k + w·dt
```

---

## 6. Topic Pub/Sub Graph

| Topic | Type | Publisher(s) | Subscriber(s) |
|---|---|---|---|
| `/wheel_command` | JointState | `odometry` | `wheelcontrol` |
| `/wheel_state` | JointState | `wheelcontrol` | `odometry`, `dashboard` |
| `/wheel_desired` | JointState | `wheelcontrol` | `dashboard` |
| `/stationary` | Bool | `wheelcontrol` (`plus`) | `odometry`, `localize` |
| `/cmd_vel` | Twist | `autodrive` | `odometry` |
| `/odom` | Odometry | `odometry` | `autodrive`, `plan`, `detect`, `trajopt`, `localize` |
| `/pose_estimate` | PoseStamped | `localize` | `autodrive`, `plan`, `detect`, `trajopt` |
| `/scan` | LaserScan | (lidar driver) | `autodrive`, `plan`, `localize`, `detect` |
| `/map` | OccupancyGrid | `map_server` | `plan`, `localize`, `detect`, `trajopt` |
| `/path` | Path | `plan` | `autodrive`, `trajopt` |
| `/obstacle_map` | OccupancyGrid | `plan` | `trajopt` |
| `/robot_detections` | PoseArray | `detect` | `autodrive`, `plan` |
| `/autodrive_status` | Int32MultiArray | `autodrive` | `plan` |
| `/planner_goal_pose` | PoseStamped | (RViz / dashboard) | `plan` |
| `/initialpose` | PoseWithCovarianceStamped | RViz | `plan`, `localize` |
| `/trajopt/traj_states` | Path | `trajopt` | `autodrive` |
| `/trajopt/traj_controls` | Float64MultiArray | `trajopt` | `autodrive` |
| `/trajopt/qp_infeasible` | Bool | `trajopt` | `autodrive` |
| `/trajopt/markers`, `/trajopt/ref_markers` | MarkerArray | `trajopt` | RViz |
| `/path_markers`, `/obstacle_map_markers`, `/prm_samples_markers`, `/robot_detections_markers`, `/autodrive/corridor_marker`, `/autodrive/goal_marker`, `/visualization_marker_array` | (Marker)Array | various | RViz |

**TF tree:**
- `map → grid` (static, by `localize`)
- `map → odom` (refined by `localize`)
- `odom → base` (by `odometry`)
- `base → lidar`, etc. (by `robot_state_publisher`)

---

## 7. End-to-End Pipeline

A single user-initiated goal walked through every layer of the stack:

1. **User clicks goal in RViz** → publishes `/planner_goal_pose` (map frame).
2. **`plan`** receives the goal, clears the dynamic obstacle map (new episode), and runs PRM from `/pose_estimate` to the goal. Publishes `/path`.
3. **`autodrive`** receives `/path`, queues the waypoints, and pops the first one into `self.goal`. Each `/odom` tick (~50 Hz):
   - Computes `(vx, wz)` toward `self.goal` via the configured strategy.
   - Runs the corridor gate against the latest `/scan`; zeros `vx` if blocked.
   - If blocked for more than the debounce window, publishes `/autodrive_status = S_BLOCKED`.
   - Publishes `/cmd_vel`.
4. **`plan` replan loop** (on rising-edge `S_BLOCKED` with matching `path_id`):
   - Enters COLLECTING, accumulates `obstacle.scan_count` lidar scans into log-odds.
   - Commits log-odds → dynamic mask, inflates detected robot towers to body radius.
   - Re-runs PRM (lazy edges re-validated against the new EDT), publishes a fresh `/path`.
5. **`odometry`** converts each `/cmd_vel` `(vx, wz)` to `/wheel_command` `[lψ̇, rψ̇]` via inverse kinematics.
6. **`wheelcontrol`** runs its 200 Hz servo loop: encoder read → velocity feedback → PWM → I2C motor driver. Reports `/wheel_state` at 50 Hz, closing the loop back to `odometry`.
7. **`localize`** continuously refines `map → odom` from `/scan` ↔ map matching, so all downstream consumers see a drift-corrected `/pose_estimate`.
8. **`detect`** reports nearby other-robot detections; `plan` inflates them into the obstacle map.
9. **`trajopt`** (if enabled) runs the SQP/MPC loop at 10 Hz and publishes `/trajopt/traj_states`, `/trajopt/traj_controls`, `/trajopt/qp_infeasible`. **`autodrive`** in `trajopt` strategy tracks the MPC trajectory; on `qp_infeasible=True` or trajectory timeout it falls back to the configured non-MPC strategy.
10. **Completion:** the final waypoint is reached within `d_close_m = 0.05 m`, ALIGN brings heading error inside `θ_done = 0.05 rad`, the phase becomes DONE, `/autodrive_status = S_DONE`, `/cmd_vel = (0, 0)`. **`plan`** sees the terminal status and drops the goal back to IDLE.

---

## 8. Configuration

[project/config.py](src/project/project/config.py) is a single file organizing all tunables as dataclasses. Categories:

- **Robot geometry & motor calibration** — `RobotConfig` (wheel radius, halfwidth, body halfwidth, per-motor `pwm_per_rads` slope and `pwm_offset` deadzone).
- **Map & localization** — `MapConfig`, `LocalizeNodeConfig` (`t_localize_s`, scan stride, dampening, outlier rejection).
- **Wheel control** — `WheelControlNodeConfig` (200 Hz servo, 50 Hz publish, feedback/filter time constants, PWM caps), `GyroCalibConfig`, `StationaryDetectConfig`.
- **Path planning** — `PlannerNodeConfig` (PRM topology, samplers, postprocessing), `ObstacleMapConfig` (log-odds hit/decay/threshold, wall margin, pub rate).
- **Autonomous driving** — `AutoDriveNodeConfig` (strategy selection, velocity/heading caps, closeness thresholds), `AutoDriveCorridorConfig`, `AutoDriveUnstickConfig`.
- **Trajectory optimization** — `TrajoptConfig` (horizon, dt, solve rate, SQP iters, cost weights `q_xy`/`q_theta`/`r_v`/`r_w`, `dsafe_m`, delay compensation), `TrajoptConsumerConfig` (timeouts and fallback dwell), `TrajoptNodeConfig`.
- **Detection** — `DetectorNodeConfig` (mask extent, tower/body radii, debounce TTL, NMS distance, wall filter).

---

## 9. Dashboard

[project/dashboard/server.py](src/project/project/dashboard/server.py) is a FastAPI server on port 8080.

- `GET /` serves the HTML UI from [project/dashboard/templates/](src/project/project/dashboard/templates/).
- `WS /ws` streams a delta of new `/wheel_command`, `/wheel_desired`, `/wheel_state` samples every 0.1 s.
- Internally, a `DashboardNode` subscribes to those three topics, buffers each into a 10 000-entry deque, and serves deltas based on per-client cursors. No ROS topics are published — the dashboard is a pure consumer.
