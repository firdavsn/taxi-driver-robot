# Trajectory Optimization MPC — Implementation Notes

This document maps each piece of the implementation to the corresponding section
of `trajopt_docs.pdf`.

---

## Files Created / Modified

| File | Role |
|------|------|
| `project/planning/trajopt/trajopt_solver.py` | Pure-math library (no ROS) |
| `project/planning/trajopt/trajopt_node.py`   | Offboard MPC ROS2 node |
| `project/drivesystem/autodrive.py`           | High-frequency tracking controller |
| `project/config.py`                          | All tunable `TRAJOPT_*` constants |
| `setup.py`                                   | Entry point registration |
| `launch/offload.launch.py`                   | Laptop-side launch |

---

## §1.1 — Tracking Cost Derivation

**Doc summary:** The full quadratic tracking cost `½(x−x_goal)ᵀQ(x−x_goal)` expands to
`½xᵀQx + qᵀx` (dropping the constant `½x_goal ᵀQx_goal`) where `q = −Qx_goal`.

**Implementation — `trajopt_solver.py` → `_build_and_solve_qp`:**

```python
# Linear cost vector: q_k = -Q @ x_refs[k]  for each step k
q_vec = np.zeros(nz)
for k in range(N + 1):
    q_vec[nx * k: nx * (k + 1)] = -Q @ x_refs[k]
```

The quadratic term `½xᵀQx` is encoded in the block-diagonal `P` matrix passed to
OSQP. Controls get a purely quadratic penalty `½uᵀRu` with no linear term (q=0 for
control blocks), satisfying the `R ≪ Q` requirement so the robot penalizes deviation
more than effort.

---

## §1.2 — Objective and Problem Formulation (Eq. 1)

**Doc summary:** Joint minimization over state sequence `x₀…xₙ` and control sequence
`u₀…u_{N-1}` subject to nonlinear dynamics, an initial condition, obstacle membership,
and control box constraints.

**Implementation — decision variable layout:**

```
z = [x₀, x₁, …, xₙ,  u₀, u₁, …, u_{N-1}]
     ←── nx*(N+1) ──→  ←──── nu*N ────→
```

All constraints from Eq. (1b–1e) are assembled into a single OSQP constraint matrix
`A` with corresponding lower/upper bound vectors `l`/`u` (see §1.5 below).

**Config knobs (`project/config.py`):**

| Constant | Default | Maps to |
|----------|---------|---------|
| `TRAJOPT_N` | 20 | Horizon length N |
| `TRAJOPT_DT` | 0.10 s | Timestep Δt |
| `TRAJOPT_Q_XY` | 10.0 | Q diagonal for x, y |
| `TRAJOPT_Q_THETA` | 2.0 | Q diagonal for θ |
| `TRAJOPT_R_V` | 0.05 | R diagonal for v |
| `TRAJOPT_R_W` | 0.05 | R diagonal for ω |

---

## §1.3 — Explicit Dynamics and Linearization (Eqs. 2, 3, 4)

### Kinematics with unnormalized sinc (Eq. 2)

**Doc:** To avoid division by zero when ω → 0, position is propagated using the
unnormalized sinc function `sin(z)/z` where `z = ωΔt/2`:

```
f(xk, uk) = [ x + v Δt cos(θ + ωΔt/2) sinc(ωΔt/2) ]
             [ y + v Δt sin(θ + ωΔt/2) sinc(ωΔt/2) ]
             [ θ + ωΔt                               ]
```

**Implementation — `trajopt_solver.py` → `robot_kinematics`:**

```python
def _sinc_unnorm(z):
    return float(np.sinc(z / pi))   # np.sinc is normalized; z/pi recovers sin(z)/z

def robot_kinematics(x, u, dt):
    half_dth = 0.5 * w * dt
    s        = _sinc_unnorm(half_dth)   # sin(half_dth)/half_dth
    mid_th   = th + half_dth
    return np.array([px + v*dt * cos(mid_th) * s,
                     py + v*dt * sin(mid_th) * s,
                     th + w*dt])
```

This function is reused identically in:
- `trajopt_solver.py` — inside the SQP to compute `Fk = f(x̄,ū) − Ak x̄ − Bk ū`
- `trajopt_node.py` — for delay compensation and dummy-controller rollout

### State Jacobian Ak (Eq. 3)

```
Ak = [ 1  0  −vΔt sin(θ+ωΔt/2) sinc(ωΔt/2) ]
     [ 0  1   vΔt cos(θ+ωΔt/2) sinc(ωΔt/2) ]
     [ 0  0   1                               ]
```

**Implementation — `trajopt_solver.py` → `kinematics_jacobians`:**

```python
Ak = np.array([
    [1.0,  0.0,  -d * sn * s],
    [0.0,  1.0,   d * cs * s],
    [0.0,  0.0,   1.0],
])
```

### Control Jacobian Bk (Eq. 4 + page-3 partials)

The ∂f/∂ω terms require differentiating through both `cos(mid_th)` and `sinc(half_dth)`.
The derivative of the unnormalized sinc is `d/dz[sin(z)/z] = (z cos z − sin z)/z²`,
implemented as `_dsinc_unnorm` with a safe fallback to 0 near z = 0:

```python
def _dsinc_unnorm(z):
    if abs(z) < 1e-8:
        return 0.0
    return (z * np.cos(z) - np.sin(z)) / (z * z)

# ∂fx/∂ω  (product rule on v Δt cos(mid_th) sinc(half_dth)):
dfx_dw = d * (-sn * (dt/2) * s  +  cs * ds * (dt/2))
dfy_dw = d * ( cs * (dt/2) * s  +  sn * ds * (dt/2))
```

### Affine offset Fk

```python
Fk = robot_kinematics(x, u, dt) - Ak @ x - Bk @ u
```

This converts the nonlinear dynamics into the affine time-varying form
`xk+1 = Ak xk + Bk uk + Fk` used in the QP equality constraints.

---

## §1.4 — Environmental Obstacle Constraints (Eqs. 5, 6, 7)

**Doc:** The Euclidean distance to the nearest obstacle `d(xk)` must stay above `d_safe`.
Because `d` is nonlinear and discrete, it is approximated around the nominal `x̄k` via
a first-order Taylor expansion:

```
d(xk) ≈ d(x̄k) + ∇d(x̄k)ᵀ (xk − x̄k)
```

The gradient is computed by central finite differences over the grid resolution R (Eq. 7).
The constraint is then rewritten as `Ck xk + Dk ≥ d_safe` where:
- `Ck = ∇d(x̄k)ᵀ`
- `Dk = d(x̄k) − ∇d(x̄k)ᵀ x̄k`

**Implementation — `trajopt_solver.py` → `obstacle_constraint`:**

```python
def obstacle_constraint(world, x_bar):
    R    = world.res
    d_c  = _d(0, 0)          # EDT distance at nominal
    d_xp = _d(R, 0);  d_xm = _d(-R, 0)
    d_yp = _d(0, R);  d_ym = _d(0, -R)
    grad = np.array([(d_xp - d_xm) / (2*R),
                     (d_yp - d_ym) / (2*R),
                     0.0])      # theta does not affect EDT
    Ck = grad
    Dk = d_c - grad @ x_bar
    return Ck, Dk
```

The `dist_at_batch` method of `OccupancyGridWorld` (from `project/planning/world.py`)
provides the precomputed EDT values. The θ component of `Ck` is always zero because
the occupancy grid distance depends only on (x, y).

**Config knob:** `TRAJOPT_DSAFE = 0.20 m` (same order as `PLANNER_CLEARANCE_M`).

---

## §1.5 — Quadratic Program Approximation (Eq. 8)

**Doc:** With linearized dynamics and constraints, the problem becomes a standard QP
solvable by OSQP:

```
min   Σ (xkᵀ Qk xk + qkᵀ xk) + ukᵀ Rk uk
s.t.  xk+1 = Ak xk + Bk uk + Fk      (8b, equality)
      Ck xk + Dk − d_safe ≥ 0         (8c, inequality)
      ū ≤ uk ≤ ū                       (8d, box)
      x0 = xinit                       (8e, equality)
```

**Implementation — `trajopt_solver.py` → `_build_and_solve_qp`:**

All constraints are stacked into a single sparse matrix `A` with bounds `l ≤ Az ≤ u`.
OSQP equality constraints are implemented by setting `l = u` for those rows.

Row layout of the constraint matrix:

| Block | Rows | Type | l = u? |
|-------|------|------|--------|
| Initial condition (8e) | 3 | equality | yes |
| Dynamics (8b), k=0..N-1 | 3N | equality | yes |
| Obstacle (8c), k=0..N | N+1 | inequality | no (u=+∞) |
| Control bounds (8d), k=0..N-1 | 2N | inequality | no |

```python
prob = osqp.OSQP()
prob.setup(P, q_vec, A_con, l_vec, u_vec,
           warm_starting=True, verbose=False,
           eps_abs=1e-4, eps_rel=1e-4, max_iter=2000)
res = prob.solve()
```

---

## §1.6 — MPC Execution (Receding Horizon)

**Doc:** Rather than running the optimizer open-loop, embed it in a receding-horizon
loop: (1) Measure state, (2) Optimize over N steps, (3) Apply only the first control,
(4) Recede and repeat. This provides closed-loop robustness to drift and new obstacles.

**Implementation — `trajopt_node.py` → `cb_solve` (called at `TRAJOPT_HZ = 10 Hz`):**

```python
def cb_solve(self):
    # Step 1: measure (with delay compensation, see §2.2)
    x_init = robot_kinematics([self.x, self.y, self.theta],
                               [self.v_cur, self.w_cur], TRAJOPT_DELAY_S)
    # Step 2: optimize (SQP → QP via OSQP)
    x_opt, u_opt = solve_sqp(x_init, x_refs, x_nom, u_nom, ...)
    # Step 3+4: publish full trajectory; autodrive applies u*[0] at current time
    self._publish_trajectory(x_opt, u_opt, t_gen)
```

The "apply only the first control" step happens implicitly in `autodrive.py`: the
temporal interpolation selects whichever control step brackets `t_now`, which is
`u*[0]` immediately after a fresh trajectory arrives.

---

## §1.7.1 — Greedy Waypoint Management

**Doc:** Maintain a single active waypoint. When `‖robot − Wi‖ ≤ r_accept`, advance
to `Wi+1`. No terminal state constraint in the QP ensures fly-through behavior.

**Implementation — `trajopt_node.py` → `cb_solve`:**

```python
while self.waypoints:
    wx, wy, _ = self.waypoints[0]
    if hypot(x_init[0] - wx, x_init[1] - wy) <= TRAJOPT_D_ACCEPT:
        self.waypoints.popleft()
    else:
        break
```

`TRAJOPT_D_ACCEPT = 0.15 m` is the acceptance radius `r_accept`.

---

## §1.7.3 — Generating Kinematically Feasible Reference Trajectories

**Doc:** Option 2 (Dummy Controller Rollout) — simulate a proportional controller
(`v ∝ distance`, `ω ∝ heading error`) integrating the exact kinematics f(xk, uk) for
N steps. The resulting sequence is kinematically feasible by construction and is passed
to the solver as `x_ref`.

**Implementation — `trajopt_node.py` → `_dummy_rollout`:**

```python
for k in range(N):
    v  = sat(d / T_DRIVE, v_max)          # proportional to distance
    wz = sat(wrap(th_tgt - x[2]) / T_DRIVE, wz_max)   # proportional to heading error
    u_refs[k] = [v, wz]
    x = robot_kinematics(x, [v, wz], dt)  # exact sinc kinematics
    x_refs[k+1] = x
```

The rollout spans multiple waypoints: once the simulated state enters a waypoint's
acceptance radius, the target advances to the next waypoint within the same rollout.

---

## §1.7.4 — Interaction with Environmental Constraints

**Doc:** The reference trajectory does not need to be collision-free. If it passes
through an obstacle, the QP will push the solution to the active constraint boundary
(skirt the obstacle at `d_safe`). The MPC acts as a local obstacle-avoidance system.

**Implementation:** This is handled entirely by the obstacle constraint rows in the
QP (§1.4 / §1.5). No special collision checking of `x_refs` is required in the code.
If the linearized EDT constraint forces a deviation, the SQP re-linearizes around the
new (collision-avoiding) nominal in subsequent iterations.

---

## §2.1 — Node Architecture (Distributed Multi-Rate)

**Doc:** Two nodes communicating over a network interface:
- `trajopt_node`: runs offboard (laptop) at < 50 Hz
- `autodrive`: runs onboard (robot) at high frequency

**Implementation:**

`trajopt_node` (laptop, `launch/offload.launch.py`):
- Timer at `TRAJOPT_HZ = 10 Hz` triggers `cb_solve`
- Publishes `/trajopt/traj_states` (nav_msgs/Path with per-pose timestamps)
  and `/trajopt/traj_controls` (Float64MultiArray: `[v0, w0, v1, w1, …]`)

`autodrive` (robot, `launch/drivesystem.launch.py`):
- `cb_odom` fires at the odometry rate and calls `compute_cmd_vel()`
- When `DRIVING_STRATEGY == 'trajopt'`, dispatches to `_compute_cmd_trajopt()`

Topic interface summary:

```
trajopt_node ──/trajopt/traj_states──► autodrive
              ──/trajopt/traj_controls─►
              ──/trajopt/markers──────► RViz
```

---

## §2.2 — Delay Compensation

**Doc:** Instead of using `x(t)` directly as `xinit`, forward-predict the state to
`t + Δt_delay` using the current velocities and kinematic model. The solver then
computes the optimal trajectory from this future state.

**Implementation — `trajopt_node.py` → `cb_solve`:**

```python
x_init = robot_kinematics(
    np.array([self.x, self.y, self.theta]),
    np.array([self.v_cur, self.w_cur]),   # from /odom.twist
    TRAJOPT_DELAY_S)                       # = 0.05 s
```

`self.v_cur` and `self.w_cur` are updated by `cb_odom` from the body-frame twist
of the nav_msgs/Odometry message. `self.x/y/theta` (map frame) come from
`cb_pose` via the `/pose_estimate` topic published by the localize node.

**Config knob:** `TRAJOPT_DELAY_S = 0.05 s` (50 ms accounts for typical ROS network
latency between robot and laptop).

---

## §2.3 — Temporal Interpolation and Local Tracking

**Doc:** The `trajopt_path` message is a time-parameterized sequence
`{(t₀, x₀, u₀), …, (tₙ, xₙ, uₙ)}`. At 200 Hz, autodrive finds the two timestamps
that bracket `t_now`, then linearly interpolates `x_ref` and applies the feedforward
`u_ff`. A fast closed-loop tracking controller applies corrective feedback on top.

**Implementation — `autodrive.py` → `_compute_cmd_trajopt`:**

```python
t_now = self.get_clock().now().nanoseconds * 1e-9
times = [s[0] for s in self.traj_states]   # absolute timestamps from PoseStamped headers

# Find bracketing index
i = next(j for j in range(len(times)-1) if times[j] <= t_now < times[j+1])

# Feedforward control for this interval
vx, wz = self.traj_controls[min(i, len(self.traj_controls)-1)]
```

**Note on feedback:** The doc specifies adding a corrective feedback term on top of
`u_ff`. In this implementation, that layer is intentionally omitted because
`wheelcontrolplus.py` already closes the loop at the motor level. The MPC
receding-horizon replanning provides higher-level robustness, and adding a second
feedback layer at the autodrive level would risk instability from compounded gains.

The per-pose timestamp is set by trajopt_node:

```python
t_k = Time(nanoseconds=t_gen.nanoseconds + int(k * TRAJOPT_DT * 1e9))
ps.header.stamp = t_k.to_msg()
```

---

## SQP Iteration

The SQP loop (`trajopt_solver.py` → `solve_sqp`) ties all of the above together:

```
for _ in range(TRAJOPT_SQP_ITERS):
    1. Linearize dynamics   at x_nom, u_nom  → Ak, Bk, Fk  (§1.3)
    2. Linearize obstacle   at x_nom         → Ck, Dk       (§1.4)
    3. Assemble + solve QP  (OSQP)           → x_opt, u_opt (§1.5)
    4. x_nom ← x_opt,  u_nom ← u_opt
```

The cost always penalizes deviation from `x_ref_traj` (the fixed dummy rollout).
The nominal used for linearization updates each iteration to the latest QP solution.

**Warm start:** Each MPC cycle, the previous solution is shifted forward by one step
and used as the initial nominal, reducing the number of SQP iterations needed to
converge:

```python
x_nom = np.concatenate([self.x_nom[1:], self.x_nom[-1:]], axis=0)
u_nom = np.concatenate([self.u_nom[1:], self.u_nom[-1:]], axis=0)
```

---

## RViz Visualization

`trajopt_node` publishes `/trajopt/markers` (visualization_msgs/MarkerArray):

| Marker | Type | Color | Meaning |
|--------|------|-------|---------|
| id=0 | LINE_STRIP | Green | Spatial path of optimized states |
| id=1 | SPHERE_LIST | Blue | One sphere per state position |
| id=2..N+2 | ARROW | Yellow | Heading θ at each state |
