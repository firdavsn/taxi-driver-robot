# Drivesystem Documentation

## Overview

The `drivesystem` module implements the low-level wheel control system for a differential-drive robot. It interfaces directly with hardware (motor driver via I2C, quadrature encoders via GPIO) and exposes a ROS2 node that accepts velocity commands and publishes wheel state for higher-level planners.

---

## Architecture

```
                         ┌─────────────────────────────────────────┐
                         │         WheelControlNode (ROS2)          │
                         │                                           │
  /wheel_command ────────►  cb_cmdmsg()                             │
  (JointState)           │     │ cmdvel[L/R]                        │
                         │     ▼                                     │
  GPIO Encoders ─────────►  encoder tick counts                     │
  (pigpio callbacks)     │                                           │
  SERVORATE timer ───────►  cb_timer():                             │
                         │    update_pos()                           │
                         │    update_vel()                           │
                         │    update_pos_des()                       │
                         │    update_vel_des()                       │
                         │    compute_feedback_vel()                 │
                         │    update_pwm_des(v_final)                │
                         │    driver.pwm(pwmL, pwmR)  ──► I2C Motor │
                         │                                           │
  /wheel_state   ◄────────  pubact  (actual pos/vel)                │
  /wheel_desired ◄────────  pubdes  (desired pos/vel + PWM effort)  │
  (JointState)           └─────────────────────────────────────────┘
```

### Modules

| File | Purpose |
|------|---------|
| `driver.py` | I2C motor driver interface. Sends PWM values to motors. |
| `encoder.py` | GPIO quadrature decoder. Counts encoder ticks via pigpio edge callbacks. |
| `wheelcontrol.py` | ROS2 node. Runs the full control loop at `SERVORATE`. |
| `../config.py` | Centralized tuning parameters (time constants, PWM slopes, limits, rates). |

---

## ROS2 Node: `/wheelcontrol`

### Subscriptions

| Topic | Type | Description |
|-------|------|-------------|
| `/wheel_command` | `sensor_msgs/JointState` | Desired wheel velocities (rad/s). `name` must contain `'leftwheel'` and/or `'rightwheel'`; matching `velocity` entries are the commanded rad/s values. |

### Publications

| Topic | Type | Rate | Description |
|-------|------|------|-------------|
| `/wheel_state` | `sensor_msgs/JointState` | `PUBLISHRATE` | Actual wheel state. `position` = rad (encoder-derived), `velocity` = rad/s (optionally filtered), `effort` = [] |
| `/wheel_desired` | `sensor_msgs/JointState` | `PUBLISHRATE` | Internal desired state. `position` = integrated desired rad, `velocity` = rate-limited desired rad/s, `effort` = [pwmL, pwmR] |

### Hardware I/O

| Interface | Details |
|-----------|---------|
| I2C (bus 1, addr `0x5D`) | Motor driver commands |
| GPIO `ENC_CHA_LEFT`, `ENC_CHB_LEFT` | Left encoder channels A, B |
| GPIO `ENC_CHA_RIGHT`, `ENC_CHB_RIGHT` | Right encoder channels A, B |

---

## Information Flow (per control cycle)

The timer fires at `SERVORATE`. Each cycle executes in order:

### 1. `update_pos()`
Reads raw encoder tick counts and converts to wheel shaft angle (radians):

```
pos[mtr] = encoder_count × (2π / (COUNTS_PER_REV × GEAR_RATIO))
```
- Previous position is saved to `pos_prev` before overwriting.

### 2. `update_vel()`
Differentiates position to get velocity, with optional low-pass filter:

```
raw_vel = (pos - pos_prev) / dt
vel     = vel_prev + (dt / T_FILTER) × (raw_vel - vel_prev)   [if FILTER_VEL]
```

### 3. `update_pos_des()`
Integrates `vel_des` to track a desired position trajectory (Euler step), then clamps so `pos_des` never drifts more than `ERROR_MAX` from the actual position:

```
pos_des += vel_des × dt
pos_des  = clamp(pos_des, pos − ERROR_MAX, pos + ERROR_MAX)
```

### 4. `update_vel_des()`
Converts the incoming command velocity into an internal rate-limited desired velocity:

1. **Timeout** — if the most recent command is older than `1 / EXPECTED_COMMAND_RATE`, the command is zeroed.
2. **Velocity clamp** — `v_des = clamp(cmdvel, ±V_MAX)`
3. **Acceleration clamp** — `dv = clamp(v_des − vel_des, ±A_MAX × dt)`, then `vel_des += dv`

### 5. `compute_feedback_vel()`
If `APPLY_FEEDBACK` is enabled, computes a corrective velocity from position error:

```
error  = clamp(pos_des − pos, ±ERROR_MAX)
v_fbk  = error / T_FBK
```
Final velocity sent to PWM conversion: `v_final = vel_des + v_fbk`

### 6. `update_pwm_des(v_final)`
Converts rad/s to PWM integers using per-motor calibrated slopes and deadzone offsets:

```
pwm_raw   = v_final × PWM_PER_RADS
pwm_final = pwm_raw + sign(pwm_raw) × PWM_OFFSET   [if |pwm_raw| > 1.0]
pwm_des   = clamp(pwm_final, ±PWM_MAX)
```
- `PWM_OFFSET` compensates for the motor's deadband (minimum PWM needed to overcome friction).
- If `FLIP_OVERFLOW` is enabled and one motor would exceed `PWM_MAX`, the excess is transferred to the other motor to preserve the relative difference.

### 7. `driver.pwm(pwmL, pwmR)`
Sends the final PWM values to the motors over I2C.

---

## Module Reference

### `driver.py` — `Driver`

Manages the I2C motor driver board. Translates PWM commands to hardware register writes. (Sends PWM Commands to motors via I2C)

**Public interface:**

| Method | Description |
|--------|-------------|
| `pwm(pwmL, pwmR)` | Set left and right motor PWM levels. Accepts floats; clamps to hardware-safe range before writing. |
| `shutdown()` | Zero both motors and disable the driver. |

**All methods:**

| Method | Description |
|--------|-------------|
| `__init__(i2cbus, ...)` | Verifies chip ID, zeros both motors, enables outputs. |
| `shutdown()` | Zeros both motors and disables the driver. |
| `pwm(pwmL, pwmR)` | Main interface. Accepts floats; clamps to hardware-safe range, applies motor direction, writes to driver registers. |
| `set_drive(channel, reverse, value)` | Low-level write. Scales `value` by ½, offsets by 128, writes to `REG_MOTORA` or `REG_MOTORB`. |
| `enable()` / `disable()` | Writes 1/0 to `REG_ENABLE`. |
| `readReg(reg)` / `writeReg(reg, byte)` | Raw I2C register read/write. |

---

### `encoder.py` — `Encoder`

Decodes quadrature encoder signals using pigpio edge-triggered GPIO callbacks.

**Public interface:**

| Method | Description |
|--------|-------------|
| `left()` | Current left-wheel tick count (signed, unbounded integer). |
| `right()` | Current right-wheel tick count (signed, unbounded integer). |
| `shutdown()` | Cancel all callbacks, wait for completion, stop pigpio. |

**All methods:**

| Method | Description |
|--------|-------------|
| `__init__(chLA, chLB, chRA, chRB)` | Sets GPIO inputs with pull-ups, reads initial channel states, registers 8 edge callbacks. |
| `shutdown()` | Cancels all callbacks, waits, stops pigpio. |
| `left()` / `right()` | Returns current tick count for left/right wheels (integer, unbounded, signed). |
| `save(caller)` | Appends a timestamped encoder state row to the log CSV (disabled by default — see Known Issues). |
| `LArise/LAfall/LBrise/LBfall` | Left-wheel quadrature decode callbacks. |
| `RArise/RAfall/RBrise/RBfall` | Right-wheel quadrature decode callbacks. |

**Quadrature decode** — each callback fires on one edge of one channel and increments or decrements the count based on the state of the *other* channel at that instant. The valid state cycle for forward motion is `(A=0,B=0) → (A=1,B=0) → (A=1,B=1) → (A=0,B=1)`.

| Callback | Fires on | Increments if | Decrements if |
|----------|---------|---------------|---------------|
| `LArise` | A ↑ | B = 0 | B = 1 |
| `LAfall` | A ↓ | B = 1 | B = 0 |
| `LBrise` | B ↑ | A = 1 | A = 0 |
| `LBfall` | B ↓ | A = 0 | A = 1 |
| (same pattern for RA/RB) | | | |

**Encoder characterization (measured):**
- `COUNTS_PER_REV` counts per motor shaft revolution (magnetic disk, 4 north poles)
- ~`COUNTS_PER_REV × L_GEAR_RATIO` counts per wheel shaft revolution
- Gear ratios: `L_GEAR_RATIO` (left), `R_GEAR_RATIO` (right) — not the labeled value

---

### `wheelcontrol.py` — `WheelControlNode`

ROS2 node class. See [Information Flow](#information-flow-per-control-cycle) above for the full per-cycle description.

**State variables:**

| Variable | Description |
|----------|-------------|
| `pos[L/R]` | Current wheel angle (rad) |
| `pos_prev[L/R]` | Previous iteration wheel angle (rad), used for velocity derivative |
| `pos_des[L/R]` | Integrated desired angle (rad) |
| `vel[L/R]` | Current wheel velocity (rad/s), optionally filtered |
| `vel_prev[L/R]` | Previous iteration velocity (rad/s) |
| `vel_des[L/R]` | Desired velocity — acceleration and magnitude limited (rad/s) |
| `pwm_des[L/R]` | Computed PWM command (float, clamped to `±PWM_MAX`) |
| `cmdvel[L/R]` | Most recent commanded velocity from `/wheel_command` |
| `cmdtime[L/R]` | Timestamp of most recent command, used for timeout |

---

## Configuration (`config.py`)

All tuning parameters are in `project/config.py`.

| Parameter | Units | Description |
|-----------|-------|-------------|
| `T_FBK` | s | Position feedback time constant (Time to correct error). `error / T_FBK` = corrective velocity. |
| `T_FILTER` | s | Velocity low-pass filter time constant. Larger = smoother but laggier. |
| `PWM_PER_RADS_LEFT` | PWM/(rad/s) | Calibrated slope, left motor. |
| `PWM_PER_RADS_RIGHT` | PWM/(rad/s) | Calibrated slope, right motor. |
| `PWM_OFFSET_LEFT` | PWM | Deadband offset, left motor. |
| `PWM_OFFSET_RIGHT` | PWM | Deadband offset, right motor. |
| `PWM_MAX` | PWM | Hard PWM saturation limit. |
| `PWM_MAX_V` | PWM | PWM ceiling for velocity commands (allows headroom for feedback corrections). |
| `V_MAX` | rad/s | Maximum commanded wheel velocity (derived from `PWM_MAX_V`). |
| `A_MAX` | rad/s² | Maximum acceleration. |
| `ERROR_MAX` | rad | Maximum position error used in feedback and `pos_des` clamping. |
| `FILTER_VEL` | — | Enable velocity low-pass filter. |
| `APPLY_FEEDBACK` | — | Enable position feedback correction. |
| `FLIP_OVERFLOW` | — | Enable PWM overflow redistribution. |
| `SERVORATE` | Hz | Control loop rate. |
| `PUBLISHRATE` | Hz | ROS topic publish rate. |
| `EXPECTED_COMMAND_RATE` | Hz | Commands older than `1/EXPECTED_COMMAND_RATE` s are zeroed (timeout). |

---
