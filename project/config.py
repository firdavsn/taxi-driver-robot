"""
config.py

Per-node + cross-cutting dataclass registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


# =============================================================================
# Planner config (moved from planner.py; planner.py re-exports for compat)
# =============================================================================

@dataclass
class PlannerConfig:
    """Lazy-PRM knobs. Defaults are project live values."""
    # PRM topology
    prm_n_samples:       int   = 500
    prm_k_neighbors:     int   = 15
    connect_step:        float = 0.05        # local-planner substep [m]
    # EDT cost bias: edge cost *= 1 + alpha*exp(-(dmin-clr)/scale). Pushes paths
    # off walls so autodrive's fwd-corridor gate doesn't trip. alpha=0 disables.
    clearance_m:               float = 0.15 + 0.05   # corridor hw + 0.05; must match world's clearance [m]
    clearance_bias_alpha:      float = 0.5
    clearance_bias_scale:      float = 0.1            # [m]
    # Stuck recovery: start in inflation buffer -> prepend escape waypt at
    # nearest cell w/ EDT >= escape_safety_dist_m.
    escape_when_stuck:         bool  = True
    escape_safety_dist_m:      float = 0.2            # EDT thresh [m]
    postprocess:         bool  = True                  # greedy-shortcut path
    # Strict-pass shortcut clearance: skip jumps whose segment min EDT <
    # clearance_m + shortcut_margin_m. Else greedy LOS cuts the A*'s EDT bias.
    # Falls back to free-only check if no strict candidate exists.
    shortcut_margin_m:   float = 0.05        # [m]
    resample_spacing_m:  float = 0            # uniform arc-length resample [m]; 0=off
    sampler_kind:        str   = 'uniform'   # 'uniform' | 'medial_axis'
    sampler_noise_m:     float = 0.10        # medial_axis: jitter std [m]
    sampler_bias_exponent: float = 2.0       # medial_axis: weight exponent on EDT
    seed: int | None = 42
    prm_max_nodes:       int   = 10_000        # hard cap on total PRM nodes

    # ---- Arrival-corridor edge filter ----
    # Extra _check_segment validity: samples robot's fwd corridor at dst node
    # along approach theta; rejects edges where corridor clips a wall (circle
    # is_free passes but robot can't actually arrive from that dir).
    check_arrival_corridor: bool  = False
    corridor_halfwidth_m:   float = 0.08        # lateral half-extent [m]
    corridor_stop_dist_m:   float = 0.4         # fwd extent [m]
    corridor_shape:         str   = 'ellipse'   # 'ellipse' | 'rectangle'

    # ---- Alley-dense supplementary sampling ----
    # Second pass after primary sampler: convolve static occ w/ disc kernel
    # (radius alley_density_radius_m), threshold -> alley mask, intersect w/
    # free_mask, draw extra samples there w/ gaussian jitter. Adds connectivity
    # in tight gaps where uniform/medial under-samples. Grid worlds only.
    alley_dense_sampling:   bool  = True
    alley_density_radius_m: float = 0.4     # ~half alley width in this arena; disc-kernel radius [m]
    alley_density_thresh:   float = 0.25    # frac-occupied thresh (0-1)
    alley_extra_samples:    int   = 50
    alley_jitter_m:         float = 0.1     # gaussian jitter std [m]

    # ---- Ride standoff approach -----
    # When inserting a ride pickup/dropoff as a PRM node, project this far
    # outward from the wall (along raw→nearest_free normal) so the camera
    # covers a wider swath of the wall face on arrival.
    # Set use_ride_standoff=False to fall back to plain nearest_free snapping
    # (the pre-standoff behavior), useful when the standoff point lands in a
    # dynamically occupied region and the planner keeps aborting.
    use_ride_standoff: bool  = True
    ride_standoff_m:   float = 0.05

    # ---- Cache load -----
    # Pre-built roadmap; None = build fresh on 1st plan().
    # Filename rel to pkgdir('project')/cache, or absolute path.
    # Regen: build_map_cache + colcon build. cb_map raises on drift.
    prm_cache_path: str | None = 'churchsidemaze2v4.prm.npz'   # must match map_file maze
    interior_mask_path: str = 'churchsidemaze2v4.interior.npz'  # NOT in HASH_PARAM_FIELDS: content fully determined by map_sha256 + interior_max_component_cells (both hashed)
    interior_max_component_cells: int = 200  # max cells/component to classify as movable interior (vs trusted perimeter)

    # Fresh samples appended (extend_prm) on a failed plan, not a full resample.
    # NOT a cache-hash field (prm_cache.py).
    retry_extra_samples: int = 150

    # ---- Dyn-diff surgical invalidation -----
    # On version bump w/ footprint: recheck only edges in flipped cells.
    # False = legacy wipe + lazy revalidate.
    use_surgical_dyn_diff:  bool  = True
    dyn_diff_fallback_frac: float = 0.05  # frac of cells -> legacy wipe


# =============================================================================
# Cross-cutting sub-configs
# =============================================================================

@dataclass
class RobotConfig:
    """Physical bot dims."""
    wheel_radius_m:    float = 0.0325                       # R [m]
    halfwidth_m:       float = (0.257 - 0.037) / 2          # wheel-track hw [m]; ~0.110
    body_halfwidth_m:  float = 0.15                         # outer hw + margin [m]


@dataclass
class MapConfig:
    """Static occupancy map. map_file rel to shared169 share/.../maps/."""
    map_file:           str = 'maps/churchsidemaze2.yaml'
    wall_threshold_pct: int = 50    # cell > this -> wall


@dataclass
class MotorCalibConfig:
    """Per-wheel desired-vel -> PWM calib."""
    pwm_per_rads: float
    pwm_offset:   float = 40.0


@dataclass
class StationaryDetectConfig:
    """Zero-motion detect (per-wheel |vel| thresh + dwell)."""
    vel_thresh_rads: float = 0.05
    hold_sec:        float = 0.5


@dataclass
class GyroCalibConfig:
    """L3GD20H gyro calib."""
    scale_adjustment:  float = 3600 / 3537      # mult scale
    cal_std_threshold: float = 0.01             # STD thresh for cal pass
    cal_samples:       int   = 400              # cal samples
    cal_dt_s:          float = 0.005            # sample dt (200 Hz)


@dataclass
class ObstacleMapConfig:
    """Dyn obstacle layer. use_logodds toggles lidar accum vs /robot_detections."""
    # ---- Source toggle ------------------------------------------------------
    use_logodds:          bool  = True    # log-odds accum path (else: detections)
    use_robot_detections: bool  = True    # inject /robot_detections before plans
    # ---- Log-odds path (used only when use_logodds) -------------------------
    scan_count:         int   = 5       # scans / replan window
    max_failed_replans: int   = 5       # consecutive replan failures before /force_restrategize
    logodds_hit:        float = 0.85    # per-beam increment
    logodds_decay:      float = 0.10    # per-beam decay (observed-free: beam swept through cell)
    logodds_time_decay: float = 0.03    # ambient decay applied to ALL cells/scan (fades unseen phantoms)
    logodds_threshold:  float = 1.70    # mark-blocked thresh
    logodds_seed:       float = 2.0     # initial log-odds for newly-seeded cells (threshold < seed <= max)
    logodds_min:        float = 0.0     # clamp floor: no "free credit" -> stays responsive
    logodds_max:        float = 4.0     # clamp ceil: cell clears in ~(max-thresh)/decay free sweeps
    wall_margin_m:      float = 0.05    # min EDT dist from static wall (reject loc noise)
    scan_max_range_m:   float = 1.5     # max lidar range
    pub_hz:             float = 1.0     # /obstacle_map pub rate
    # ---- Robot-detection layer (TTL-gated /robot_detections disks) ----------
    robot_layer_hz:     float = 5.0     # _robot_mask recompute rate (populate + TTL clear)

    def __post_init__(self) -> None:
        if not (self.logodds_min < self.logodds_threshold
                < self.logodds_seed <= self.logodds_max):
            raise ValueError(
                f"logodds_seed constraint violated: "
                f"logodds_min({self.logodds_min}) < "
                f"logodds_threshold({self.logodds_threshold}) < "
                f"logodds_seed({self.logodds_seed}) <= "
                f"logodds_max({self.logodds_max})"
            )


@dataclass
class TrajoptConfig:
    """MPC traj optimizer (trajopt_solver + plan-node MPC loop)."""
    # Horizon + rate
    horizon_n:        int   = 30
    dt_s:             float = 0.25      # s/step (also discretizes dynamics)
    solve_hz:         float = 10.0      # MPC re-solve rate
    sqp_iters:        int   = 4         # SQP linearizations / solve
    # Costs (Q diag = state, R diag = control)
    q_xy:             float = 10.0
    q_theta:          float = 2.0       # master value; low theta cost lets the
                                        # bot hold a reversed heading and arc
                                        # through corners w/o align-first.
    r_v:              float = 0.05
    r_w:              float = 0.07      # master value; removes 10x yaw over-damp.
    # Constraints
    # dsafe stacks on top of world.clearance_m (0.20m) -- bot center is
    # already kept >= 0.20m from raw walls. dsafe=0.10 = MPC plans up to 0.10m
    # closer to inflated obstacles when needed. dsafe=0.20 (the prior value)
    # caused slack to fire on every step when bot was on a tight-alley
    # centerline (centerline EDT - clearance ~= 0.10m) -- MPC fought itself
    # even with zero localization noise.
    dsafe_m:          float = 0.10      # was 0.20; see tight-alley diag
    d_accept_m:       float = 0.15      # waypt accept radius
    obstacle_slack_weight:    float = 1.0e3   # quadratic slack on (8c)
    # Other
    delay_s:          float = 0.05      # fwd-predict before each solve
    sqp_converge_tol: float = 1e-3      # avg per-cell state delta early-exit
    debug:            bool  = False     # per-solve x_init + QP-status log


@dataclass
class TrajoptConsumerConfig:
    """Autodrive-side knobs for /trajopt/* (NOT solver)."""
    max_traj_age_s: float = 0.5    # times[0] vs t_now max age before bail [s]
    prestart_tol_s: float = 0.05   # tol on t_now < times[0] before zero [s]
    timeout_s:      float = 1.0    # /trajopt/traj_states silence -> fallback [s]
    fallback_min_dwell_s: float = 1.5   # time-based to avoid <50ms bouncing


class CorridorShape(Enum):
    RECTANGLE = 'rectangle'
    ELLIPSE = 'ellipse'


@dataclass
class AutoDriveCorridorConfig:
    """Lidar corridor (lidar frame) for autodrive collision detect."""
    corridor_shape:   CorridorShape = CorridorShape.ELLIPSE
    halfwidth_m:      float = 0.15      # bot halfwidth + margin
    stop_dist_m:      float = 0.45       # stop margin ahead of bot
    stuck_debounce_s: float = 1.5       # corridor-suppress dwell -> S_BLOCKED
    # Inflate tower detections to body radius (raw scan only sees ~3.5cm tower).
    use_robot_detections:  bool  = True
    robot_detection_ttl_s: float = 0.5
    # ---- Proximity-scaled velocity reduction --------------------------------
    # Slow zone [slow_start_m .. stop_dist_m]: vx scales linearly 1.0 -> 0.0.
    # Stop zone [0 .. slow_start_m]: hard stop. slow_start_m=0 disables slow zone.
    proximity_slowdown: bool  = True
    slow_start_m:       float = 0.18   # Euclidean hard-stop threshold [m]


@dataclass
class RepulsionConfig:
    """Reactive Khatib bias on (vx, wz); mean-normalized over point sources."""
    # ---- Gain / shape ----
    enabled:                   bool  = True
    k_rep:                     float = 0.05      # FIRAS gain
    # R_inf > slow_start_m so repulsion has room above the hard-stop zone.
    R_inf_m:                   float = 0.30      # influence radius [m]
    d_min_m:                   float = 0.07      # singularity clamp [m]
    # FIRAS ~ k_rep / d^3 explodes near d_min: alpha_w=1.0 saturates wz_max
    # even at moderate d. 0.15 keeps mid-band deflection ~ O(1 rad/s).
    alpha_w:                   float = 0.15      # Fy -> wz scale (dimensionless)
    vx_eps_m_s:                float = 0.02      # |vx| below -> no yaw bias [m/s]
    include_robot_detections:  bool  = False
    skip_in_trajopt:           bool  = False
    # ---- Stuck detection ----
    no_progress_timeout_s:     float = 3.0
    no_progress_dist_thresh_m: float = 0.05


# =============================================================================
# Per-node configs
# =============================================================================

@dataclass
class EncoderNodeConfig:
    """Encoder GPIO + gear ratios (HW; Pi only)."""
    counts_per_rev: int   = 16          # magnetic disk (not wheel)
    l_gear_ratio:   float = 49.0
    r_gear_ratio:   float = 49.0
    enc_cha_left:   int = 23
    enc_chb_left:   int = 22
    enc_cha_right:  int = 24
    enc_chb_right:  int = 25


@dataclass
class DriverNodeConfig:
    """Motor driver pins / dirs (HW; Pi only)."""
    mtr_num_left:  int = 0
    mtr_num_right: int = 1
    mtr_dir_left:  int = 1
    mtr_dir_right: int = 1


@dataclass
class GyroNodeConfig:
    """L3GD20H gyro driver (HW; Pi only)."""
    calib: GyroCalibConfig = field(default_factory=GyroCalibConfig)


@dataclass
class WheelControlNodeConfig:
    """Wheel control loop. Covers wheelcontrol.py + wheelcontrolplus.py."""
    # Per-wheel calib
    left:  MotorCalibConfig = field(
        default_factory=lambda: MotorCalibConfig(pwm_per_rads=1 / (0.02055 * 4)))
    right: MotorCalibConfig = field(
        default_factory=lambda: MotorCalibConfig(pwm_per_rads=1 / (0.0231 * 4)))
    # Time consts
    t_fbk_s:    float = 0.05            # pos-fbk time const
    t_filter_s: float = 0.20            # vel LPF time const
    # Limits
    pwm_max:       int   = 250
    pwm_max_v:     int   = 225          # for vel cmds
    error_max_rad: float = 1.0          # max pos error for fbk
    # Switches
    filter_vel:     bool = True         # LPF vel
    apply_feedback: bool = True         # apply pos fbk
    flip_overflow:  bool = False        # spill PWM overflow to other wheel
    # Rates
    servo_rate_hz:        float = 200.0
    publish_rate_hz:      float = 50.0
    expected_cmd_rate_hz: float = 4.0   # for stale-cmd timeout

    # ---- Plus-only fields (ignored by legacy wheelcontrol.py) ---------------
    motor_always_on:              bool  = True
    pwm_keepalive:                int   = 25     # |pwm| floor when motor_always_on
    stationary:                   StationaryDetectConfig = field(
                                      default_factory=StationaryDetectConfig)
    stationary_gyro_offset_recal: bool  = False  # EMA-recal gyro offset stationary
    gyro_offset_alpha:            float = 0.001  # EMA alpha @ servo_rate_hz

    # Derived rates
    @property
    def publish_cycle(self) -> int:
        """Servo cycles btwn publishes."""
        return int(self.servo_rate_hz / self.publish_rate_hz)

    @property
    def v_max_left_rads(self) -> float:
        """Max L-wheel vel [rad/s]."""
        return (self.pwm_max_v - self.left.pwm_offset) / self.left.pwm_per_rads

    @property
    def v_max_right_rads(self) -> float:
        """Max R-wheel vel [rad/s]."""
        return (self.pwm_max_v - self.right.pwm_offset) / self.right.pwm_per_rads

    @property
    def v_max_rads(self) -> float:
        """Binding-wheel max vel [rad/s]."""
        return min(self.v_max_left_rads, self.v_max_right_rads)

    @property
    def a_max_rads2(self) -> float:
        """Max wheel accel: 0 -> v_max in 1 s."""
        return self.v_max_rads


@dataclass
class OdometryNodeConfig:
    """Odom fusion (pubs /odom + map<-odom TF source)."""
    robot:                   RobotConfig = field(default_factory=RobotConfig)
    use_gyro_for_heading:    bool = True   # True => gyro only; False => encoders
    zero_motion_gyro_gating: bool = True   # dtheta=0 when stationary + gyro head


@dataclass
class AutoDriveNodeConfig:
    """Autonomous goal-tracking node."""
    # Strategy: 'trajopt' | 'always_drive_cos_scale' | 'rotate_then_drive'.
    driving_strategy:  str = 'trajopt'
    # driving_strategy:  str = 'rotate_then_drive'
    # driving_strategy:  str = 'always_drive_cos_scale'
    # Fallback when trajopt is QP-infeasible. 'rotate_then_drive' | 'always_drive_cos_scale'.
    fallback_strategy: str = 'always_drive_cos_scale'
    # Vel caps -- mirrored in TrajoptNodeConfig; keep in sync.
    v_max_auto:  float = 0.3
    wz_max_auto: float = 2.5
    t_drive_s:        float = 1.0    # ctrl time const for final-goal arrival
    t_drive_s_waypt:  float = 0.3    # ctrl time const for intermediate waypts
                                     # (tight -> cruise at v_max thru pop radius)
    # Phase thresholds
    theta_close:        float = 0.10    # ROTATE -> DRIVE [rad]
    theta_done:         float = 0.05    # ALIGN  -> DONE  [rad]
    d_close_m:          float = 0.05    # final-goal arrival
    d_close_waypoint_m: float = 0.15    # = MPC d_accept_m; mismatch -> stale-waypt snap
    # Terminal approach: hand last N m to fallback_strategy
    terminal_approach_dist_m: float = 0.30
    # Subsystems
    corridor:         AutoDriveCorridorConfig = field(default_factory=AutoDriveCorridorConfig)
    trajopt_consumer: TrajoptConsumerConfig   = field(default_factory=TrajoptConsumerConfig)
    repulsion:        RepulsionConfig         = field(default_factory=RepulsionConfig)


@dataclass
class LocalizeNodeConfig:
    """Map-based scan-matching localize."""
    map: MapConfig = field(default_factory=MapConfig)
    outlier_dist_m:        float = 0.15      # outlier rejection [m]
    t_localize_s:          float = 1.0       # LPF time const on map->odom delta
    scan_stride:           int   = 5         # process every Nth scan pt
    weighted_scan:         bool  = True      # weight pts by range in LSQ
    dampen_when_spinning:  bool  = True      # scale t_localize *= (1+|w|)
    loc_err_ready_m:       float = 0.04      # mean scan-wall residual [m] to publish /loc_ready



@dataclass
class PlannerNodeConfig:
    """Path planner node (wraps decoupled planner lib)."""
    # Map + dyn obstacle layer
    map:      MapConfig         = field(default_factory=MapConfig)
    obstacle: ObstacleMapConfig = field(default_factory=ObstacleMapConfig)
    # Algorithm
    algorithm: str = 'prm'      # only 'prm' is supported
    # clearance_m must exceed AutoDriveCorridorConfig.halfwidth_m.
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    allow_replan: bool = True            # False => obstacle map stays static-only
    prm_viz_period_s: float = 10.0       # /prm_samples_markers re-broadcast [s]


@dataclass
class TrajoptNodeConfig:
    """Offboard traj opt node (MPC). Laptop-side."""
    map:     MapConfig     = field(default_factory=MapConfig)
    trajopt: TrajoptConfig = field(default_factory=TrajoptConfig)
    clearance_m: float = 0.15 + 0.05    # = planner clearance


@dataclass
class BrainNodeConfig:
    """Strategy / waypoint-selection node (brain.py).

    play_game = master switch. When False the brain is fully silent: no
    planner goals, no ride markers, no BrainTarget. Game state is still
    received but nothing is published. Set False when debugging
    localization / planner in isolation.
    """
    play_game:        bool  = True
    tick_hz:          float = 2.0       # decision-loop rate
    goal_dedup_tol_m: float = 0.05      # don't republish goal if within tol
    # Taxi cab capacity (max simultaneous passengers). Used by the DFS
    # route solver to enforce load <= capacity at every plan step.
    capacity:         int   = 2
    # Weight used in the distance matrix when A* cannot connect two key
    # nodes via the published PRM edges. Finite (not inf) so the solver
    # still produces a sequence; large so unreachable hops are strongly
    # de-prioritized.
    unreachable_cost: float = 1.0e6


@dataclass
class BrainLogicConfig:
    """Pure-logic params for BrainLogic (brain_logic.py). ROS-free.

    Split out of BrainNodeConfig so the FSM + solver can be constructed
    and tested without importing the ROS node. capacity / unreachable_cost
    mirror BrainNodeConfig; goal_dedup_tol_m too.
    """
    capacity:         int   = 2
    unreachable_cost: float = 1_000_000.0
    goal_dedup_tol_m: float = 0.05

    # max-score solver (rev 3 additions)
    effective_speed_mps:  float = 0.3
    gamma_per_s:          float = 0.98
    pickup_bonus_frac:    float = 0.5
    replan_period_s:      float = 5.0
    preempt_min_gain:     float = 1.0

    # Solver mode: use exact DFS when n <= threshold, beam search above it.
    exact_solver_max_rides: int = math.inf   # DFS is tractable up to ~10 rides
    heuristic_beam_width:   int = 8   # parallel partial sequences in beam search

    # ArUco detection timeout + recovery (DETECT FSM state)
    detect_window_s:   float = 5.0   # dwell time in DETECT before recovery [s]
    detect_rot_deg:    float = 15.0  # rotation sweep half-angle [degrees]
    detect_rot_wait_s: float = 3.0   # pause at each rotated heading [s]
    detect_arrival_m:  float = 0.30  # distance to goal that triggers DRIVING→DETECT

    # Ride filtering: other-robot collision avoidance (disabled for now)
    robot_exclusion_radius_m: float = 1.0  # blacklist rides within this distance of other robots [m]

    # Enemy proximity probability: distance at which enemy probability = 0.5
    robot_enemy_proximity_threshold_m: float = 5.0  # threshold distance for enemy probability calculation [m]

    # Point-blocking (free factor): tracks whether a pickup/dropoff node is occupied by an enemy.
    # free_factor = 1 - exp(-point_recovery_rate_per_s * dt) after last nearby detection.
    point_blocked_radius_m:    float = 0.5   # bot within this range marks the point as blocked [m]
    point_recovery_rate_per_s: float = 0.2   # recovery rate c [1/s]; as this increases, the solver is more willing to risk recently-blocked points.


BRAIN_LOGIC_CONFIG = BrainLogicConfig()


@dataclass
class DetectorNodeConfig:
    """Detector node. Scan -> /robot_detections."""
    mask_half_extent_m:       float = 2.5     # +/- m around bot
    mask_res_m:               float = 0.05    # cell size [m]
    robot_tower_radius_m:     float = 0.15
    robot_body_radius_m:      float = 0.15    # inflate-to-this for consumers
    wall_filter_dist_m:       float = 0.12    # min EDT from static wall [m]

    # ---- Per-track NMS association (rev 3 tracker) ----
    assoc_dist_m:             float = 0.15    # fresh<->track max match dist
                                              # = per-scan motion budget
                                              # @10Hz: 1.5 m/s, @5.5Hz: 0.83 m/s
    min_count:                int   = 3       # track needs N matches to publish
    max_gap_s:                float = 0.8     # max gap btwn matches AND max
                                              # staleness for emission
    track_history_window_s:   float = 1.5     # cap per-track history age
    track_drop_timeout_s:     float = 1.0     # drop track after this much silence
    max_tracked_robots:       int   = 3       # cap output PoseArray length

    # ---- Pre-filters ----
    scan_range_max_m:         float = 4.0     # drop lidar returns farther than this
    per_scan_nms_dist_m:      float = 0.10    # merge dets within one scan

    # ---- Turn gate (pose lags heading while rotating => FP bot dets) ----
    turn_skip_wz_thresh:      float = 0.5    # |wz| above this [rad/s] => skip scan
    turn_skip_cooldown_s:     float = 0.1     # keep skipping this long after wz settles

    # ---- Consumer-side (read by plan.py:487 only; decoupled from internal
    # track timeouts) ----
    detection_ttl_s:          float = 1.0     # plan.py cache staleness gate


@dataclass
class DashboardNodeConfig:
    """High-level dashboard visibility toggles + render knobs.

    Served as JSON via /api/config; the browser fetches at boot and filters
    panel registration accordingly. Defaults are all-on so a fresh install
    behaves the same as before this config existed.
    """
    # Per-node panels (rendered in hero or library row).
    show_node_planner:      bool = True
    show_node_autodrive:    bool = True
    show_node_localize:     bool = False
    show_node_brain:        bool = True
    show_node_odometry:     bool = False
    show_node_gyro:         bool = False
    show_node_wheelcontrol: bool = False
    show_node_detect:       bool = True
    # AllTopicsInspector (the raw-topics browser at the bottom of the page).
    show_topics:            bool = False
    # Map projection rotation [deg], CCW. 180 = flip so RViz "up" is panel "up".
    # Applied in planner.js + brain.js _project() helpers.
    map_rotation_deg:       int  = 180


# =============================================================================
# Registry -- import these; don't construct ad-hoc instances.
# =============================================================================

ENCODER_CONFIG            = EncoderNodeConfig()
DRIVER_CONFIG             = DriverNodeConfig()
GYRO_CONFIG               = GyroNodeConfig()
WHEEL_CONTROL_CONFIG      = WheelControlNodeConfig()    # legacy wheelcontrol.py
WHEEL_CONTROL_PLUS_CONFIG = WheelControlNodeConfig()    # wheelcontrolplus.py
ODOMETRY_CONFIG           = OdometryNodeConfig()
AUTODRIVE_CONFIG          = AutoDriveNodeConfig()
LOCALIZE_CONFIG           = LocalizeNodeConfig()
PLANNER_CONFIG            = PlannerNodeConfig()
TRAJOPT_CONFIG            = TrajoptNodeConfig()
DETECTOR_CONFIG           = DetectorNodeConfig()
BRAIN_CONFIG              = BrainNodeConfig()
DASHBOARD_CONFIG          = DashboardNodeConfig()
MAP_CONFIG                = LOCALIZE_CONFIG.map   # launch files use this alias
