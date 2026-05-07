"""
config.py

This file contains the configuration parameters for the project.

There are several sections in this file corresponding to different components of the project.
The sections are as follows:
1. Wheel Control: Parameters for the wheel control system, including time constants and settings
2. Odometry: Configuration settings for the odometry fusion
"""
# ---- LIDAR Parameters ------------------------------------------------

# T_SHIFT = 0.027 # Time shift to apply to lidar scans (s) -- hand-tuned to align with IMU (MUST SET IN LIDAR.LAUNCH.PY and )


# ---- Wheel Control Parameters ----------------------------------------

# Time constants for position feedback and velocity filtering (seconds)
T_FBK          = 0.05
T_FILTER       = 0.2

# Slopes and deadband offsets for converting from desired velocity to PWM
PWM_PER_RADS_LEFT   = 1/(0.02055*4)
PWM_PER_RADS_RIGHT  = 1/(0.0231*4)
# PWM_OFFSET_LEFT     = 74.675
PWM_OFFSET_LEFT     = 40
# PWM_OFFSET_RIGHT    = 67.575
PWM_OFFSET_RIGHT    = 40

# Limits imposed in desired velocity
PWM_MAX             = 250
PWM_MAX_V           = 225 # for velocity commands
V_MAX_LEFT          = (PWM_MAX_V-PWM_OFFSET_LEFT)/PWM_PER_RADS_LEFT # rad/s
V_MAX_RIGHT         = (PWM_MAX_V-PWM_OFFSET_RIGHT)/PWM_PER_RADS_RIGHT # rad/s
V_MAX               = min(V_MAX_LEFT, V_MAX_RIGHT) # rad/s
A_MAX               = V_MAX # going from 0 to v_max in 1 second (rad/s^2)
ERROR_MAX           = 1 # max position error for feedback (rad)
MOTOR_ALWAYS_ON     = True
PWM_KEEPALIVE       = 25 # |pwm| floor when MOTOR_ALWAYS_ON; below PWM_OFFSET so motor stays still, but high enough to draw current and keep the battery's BMS from auto-cutting

# Control settings
FILTER_VEL = True  # low-pass filter velocity 
APPLY_FEEDBACK = True  # apply position feedback
FLIP_OVERFLOW = False # manage overflows in commands by shifting the overflow to the other wheel

# Desired loop rates
SERVORATE    = 200.0 # wheel control loop  (Hz)
PUBLISHRATE  =  50.0 # wheel control node publishing (Hz)
PUBLISHCYCLE = int(SERVORATE / PUBLISHRATE) # num control cycles between publishes
EXPECTED_COMMAND_RATE = 4.0 # expected rate of incoming velocity commands (Hz) (used for timeout)


# ---- Odometry Parameters ---------------------------------------------

USE_GYRO_FOR_HEADING = True # True => only gyro heading; False => Ooly encoders

# Zero-motion gating: dtheta = 0 (not dphi_gyro) when stationary + USE_GYRO_FOR_HEADING
ZERO_MOTION_GYRO_GATING      = True

# EMA-reestimate gyro offset while stationary (in wheelcontrolplus)
STATIONARY_GYRO_OFFSET_RECAL = False

# Stationary detection
STATIONARY_VEL_THRESH        = 0.05   # per-wheel |vel| threshold (rad/s)
STATIONARY_HOLD_SEC          = 0.5    # dwell before "stationary" detected (s)

# EMA alpha for gyro offset update @ SERVORATE (200 Hz); ~5s time const
GYRO_OFFSET_ALPHA            = 0.001


# ---- Autonomous Driving Parameters -----------------------------------

# Strategy. 
# "always_drive_cos_scale" is a smooth scaling of the forward
#   velocity based on heading error (cosine function); 
# "rotate_then_drive" is a more discrete strategy that first rotates 
#   in place until facing the target, then drives straight.
# DRIVING_STRATEGY   = "always_drive_cos_scale"
DRIVING_STRATEGY = 'rotate_then_drive'

# Velocity caps.
V_MAX_AUTO         = 0.3    # fwd vel cap [m/s]
WZ_MAX_AUTO        = 1.5    # spin vel cap [rad/s]

# Control time constant (slow down as approaching target).
T_DRIVE            = 1.0    # [s]

# Phase thresholds.
THETA_CLOSE        = 0.10   # |theta_err| below which ROTATE -> DRIVE [rad, ~6 deg]
D_CLOSE = 0.05 # [m] -- switch DRIVE -> ALIGN
THETA_DONE = 0.05 # [rad, ~3 deg] -- at-goal heading tol (ALIGN -> DONE)

# Lidar corridor (front rect in lidar frame).
CORRIDOR_HALFWIDTH = 0.15 # [m] -- robot halfwidth + margin
CORRIDOR_STOP_DIST = 0.40 # [m] -- stop-margin ahead of bot

# ---- Localization -----------------------------------------------
# Occupancy threshold (0..100) above which a cell is considered a wall candidate.
WALL_THRESHOLD = 50    # %
OUTLIER_DIST_THRESHOLD_M = 0.3 # Outlier rejection distance threshold (m)
# The higher the T_LOCALIZE, the more smoothing (less aggressive updates) in the map2odom during localization.
T_LOCALIZE = 1.0 # Localization time constant to smooth map2odom updates (s) -- # dt ~ 0.13s typically
SCAN_STRIDE = 2 # Process every Nth scan point (decimation knob; (f) in goals5.pdf 7)
WEIGHTED_SCAN = True # If True, weight scan points in the localization optimization by their distance to the robot
DAMPEN_LOCALIZATION_WHEN_SPINNING = True # If True, increase T_LOCALIZE when angular velocity is high to dampen updates


# ---- Planner Parameters ----------------------------------------------

import math as _math

# Algorithm: 'astar' | 'prm' | 'rrt' | 'dualtree'.
PLANNER_ALGORITHM      = 'prm'

# Robot inflation [m]. Must exceed CORRIDOR_HALFWIDTH so the runtime fwd
# corridor gate doesn't trip on walls flanking a body-clear path.
PLANNER_CLEARANCE_M    = CORRIDOR_HALFWIDTH + 0.05

# Wall-repulsion edge-cost bias: factor = 1 + alpha*exp(-(d-clearance)/scale).
# alpha=0 disables. A*/PRM only.
PLANNER_CLEARANCE_BIAS_ALPHA = 1.5
PLANNER_CLEARANCE_BIAS_SCALE = 0.10  # [m]

# Motion primitives.
PLANNER_DSTEP          = 0.10           # arc len / primitive [m]
PLANNER_THETA_STEP     = _math.pi / 8   # turn step [rad]
PLANNER_ALLOW_REVERSE  = True

# A* grid.
PLANNER_ASTAR_XY_RES       = 0.10
PLANNER_ASTAR_THETA_LEVELS = 16

# PRM.
PLANNER_PRM_N_SAMPLES   = 500
PLANNER_PRM_K_NEIGHBORS = 15

# RRT / Dual Tree.
PLANNER_RRT_DSTEP       = 0.20
PLANNER_RRT_MAX_NODES   = 1500
PLANNER_RRT_GOAL_BIAS   = 0.10

# Local planner substep [m] + greedy shortcut.
PLANNER_CONNECT_STEP    = 0.05
PLANNER_POSTPROCESS     = True