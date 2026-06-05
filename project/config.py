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
    prm_n_samples:       int   = 1_000
    prm_k_neighbors:     int   = 15
    connect_step:        float = 0.05        # local-planner substep [m]
    # EDT cost bias: cost *= 1 + alpha*exp(-(dmin-clr)/scale); pushes paths off walls. alpha=0 disables.
    clearance_m:               float = 0.15 + 0.01  # corridor hw + 0.05; must match world clearance [m]
    clearance_bias_alpha:      float = 0.7
    clearance_bias_scale:      float = 0.1            # [m]
    # Replan escalation: each blocked replan scales alpha up (capped); reset on new goal.
    clearance_bias_replan_mult: float = 1.5          # alpha *= this per blocked replan
    clearance_bias_alpha_max:   float = 2.0          # ceiling on escalated alpha
    # Stuck recovery: prepend escape waypt at nearest cell w/ EDT >= escape_safety_dist_m.
    escape_when_stuck:         bool  = True
    escape_safety_dist_m:      float = 0.2            # EDT thresh [m]
    postprocess:         bool  = True                  # greedy-shortcut path
    # Shortcut: skip jumps w/ segment min EDT < clearance_m + shortcut_margin_m
    # (else greedy LOS cuts A*'s EDT bias); free-only fallback if none.
    shortcut_margin_m:   float = 0.05        # [m]
    resample_spacing_m:  float = 0            # uniform arc-length resample [m]; 0=off
    sampler_kind:        str   = 'medial_axis'   # 'uniform' | 'medial_axis' | 'hybrid' (medial cache build, uniform online extend)
    sampler_noise_m:     float = 0.10        # medial_axis: jitter std [m]
    sampler_bias_exponent: float = 2.0       # legacy/unused by FPS medial sampler; kept for cache-hash stability
    sampler_offaxis_frac:  float = 0.15      # medial_axis: frac of budget placed off-axis (room fill)
    seed: int | None = 42
    prm_max_nodes:       int   = 2_500        # hard cap on total PRM nodes

    # ---- Arrival-corridor edge filter ----
    # Extra _check_segment: sample fwd corridor at dst along approach theta;
    # reject edges where corridor clips a wall (circle is_free but can't arrive).
    check_arrival_corridor: bool  = False
    corridor_halfwidth_m:   float = 0.08        # lateral half-extent [m]
    corridor_stop_dist_m:   float = 0.4         # fwd extent [m]
    corridor_shape:         str   = 'hourglass'   # 'ellipse' | 'rectangle' | 'hourglass'
    corridor_waist_halfwidth_m: float = 0.135   # hourglass: half-width at node (x=0)
    corridor_outer_halfwidth_m: float = 0.15   # hourglass: half-width at x=stop_dist

    # ---- Alley-dense supplementary sampling ----
    # 2nd pass: disc-convolve occ -> alley mask, draw extra jittered samples there.
    # Adds connectivity in tight gaps where uniform/medial under-samples. Grid worlds only.
    alley_dense_sampling:   bool  = False   # FPS medial backbone covers alleys; on => re-clumps. Kept for 'uniform'.
    alley_density_radius_m: float = 0.4     # ~half alley width in this arena; disc-kernel radius [m]
    alley_density_thresh:   float = 0.25    # frac-occupied thresh (0-1)
    alley_extra_samples:    int   = 500
    alley_jitter_m:         float = 0.1     # gaussian jitter std [m]

    # ---- Ride standoff approach ----
    # Project ride node outward from wall (along raw->nearest_free normal) so
    # camera covers more wall face on arrival. False = plain nearest_free snap
    # (use when standoff lands in dyn-occupied region + planner keeps aborting).
    use_ride_standoff: bool  = True
    ride_standoff_m:   float = 0.1

    # ---- Cache load -----
    # Pre-built roadmap; None = build fresh on 1st plan().
    # Filename rel to pkgdir('project')/cache, or absolute path.
    # Regen: build_map_cache + colcon build. cb_map raises on drift.
    prm_cache_path: str | None = 'taxi.medial_axis3.prm.npz'   # must match map_file maze
    interior_mask_path: str = 'taxi.medial_axis3.interior.npz'  # not hashed: determined by map_sha256
    
    # extend_prm appends these on failed plan (not full resample). Not a cache-hash field.
    retry_extra_samples: int = 50

    # ---- Dyn-diff surgical invalidation ----
    # On version bump: recheck only edges in flipped cells. False = legacy wipe + lazy revalidate.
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
    map_file:           str = 'maps/taxi.yaml'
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
    max_failed_replans: int   = 3       # consecutive replan failures before /force_restrategize
    logodds_hit:        float = 0.60    # per-beam increment
    logodds_decay:      float = 0.20    # per-beam decay (observed-free: beam swept through cell)
    logodds_time_decay: float = 0.01    # ambient decay applied to non-semiperm cells/scan (fades unseen phantoms)
    logodds_time_decay_semiperm: float = 0.005  # slow ambient decay for SEMIPERM cells (unsticks occluded false semiperm)
    logodds_threshold:  float = 1.7    # mark-blocked thresh
    logodds_seed:       float = 3.0     # initial log-odds for newly-seeded cells (threshold < seed <= max)
    logodds_min:        float = 0.0     # clamp floor: no "free credit" -> stays responsive
    logodds_max:        float = 6.0     # clamp ceil: cell clears in ~(max-thresh)/decay free sweeps
    wall_margin_m:      float = 0.05    # min EDT dist from static wall (reject loc noise)
    scan_max_range_m:   float = 3.0     # max lidar range
    pub_hz:             float = 1.0     # /obstacle_map pub rate
    # ---- Three-tier promote/demote (semi-permanent obstacles) ---------------
    # Pi-tuned via §7 measurement gate (E1). Strict band ladder enforced below.
    l_promote:          float = 4.0     # log-odds band: dwell above -> promote to semiperm
    l_demote:           float = 0.8     # log-odds band: swept-free below -> demote off semiperm
    n_promote:          int   = 50      # consecutive non-robot scans above l_promote -> promote
    n_demote:           int   = 8       # consecutive swept-free scans below l_demote -> demote
    commit_hz:          float = 2.0     # commit_semiperm timer rate
    seed_reboost_period_s: float = 5.0  # re-stamp seeded inner walls to logodds_seed; <=0 disables. MUST exceed demote time (~(seed-l_demote)/logodds_decay + n_demote scans)
    # ---- Localization-quality gate + promote master toggle ------------------
    loc_gate_enabled:        bool  = True   # gate hits+promote on /loc_error (clear-only when pose bad)
    loc_gate_max_err_m:      float = 0.07   # /loc_error above => no hits, no promote (decay/demote stay)
    enable_semiperm_promote: bool  = True   # False => dyn never promotes to semiperm
    # ---- Robot-detection layer (TTL-gated /robot_detections disks) ----------
    robot_layer_hz:     float = 5.0     # _robot_mask recompute rate (populate + TTL clear)

    def __post_init__(self) -> None:
        if not (self.logodds_min < self.l_demote < self.logodds_threshold
                < self.logodds_seed < self.l_promote < self.logodds_max):
            raise ValueError(
                f"log-odds band-ladder violated, need: "
                f"logodds_min({self.logodds_min}) < "
                f"l_demote({self.l_demote}) < "
                f"logodds_threshold({self.logodds_threshold}) < "
                f"logodds_seed({self.logodds_seed}) < "
                f"l_promote({self.l_promote}) < "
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
    # dsafe stacks on world.clearance_m (0.20m): MPC plans up to dsafe closer to
    # inflated obstacles. 0.20 made slack fire every step on tight-alley centerline
    # (EDT-clearance ~= 0.10m) -- MPC fought itself even w/ zero loc noise.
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
    HOURGLASS = 'hourglass'   # two trapezoids, narrow waist on bot, wide ends


@dataclass
class AutoDriveCorridorConfig:
    """Lidar corridor (lidar frame) for autodrive collision detect."""
    corridor_shape:   CorridorShape = CorridorShape.HOURGLASS
    halfwidth_m:      float = 0.15      # bot halfwidth + margin
    stop_dist_m:      float = 0.45       # stop margin ahead of bot (hourglass: axial extent/trapezoid)
    waist_halfwidth_m: float = 0.125    # hourglass: half-width at bot (x=0)
    outer_halfwidth_m: float = 0.175    # hourglass: half-width at |x|=stop_dist
    stuck_debounce_s: float = 1.5       # corridor-suppress dwell -> S_BLOCKED
    # Inflate tower detections to body radius (raw scan only sees ~3.5cm tower).
    use_robot_detections:  bool  = True
    robot_detection_ttl_s: float = 0.5
    # ---- Proximity-scaled velocity reduction --------------------------------
    # Slow zone [slow_start_m .. stop_dist_m]: vx scales linearly 1.0 -> 0.0.
    # Stop zone [0 .. slow_start_m]: hard stop. slow_start_m=0 disables slow zone.
    proximity_slowdown: bool  = True
    slow_start_m:       float = 0.14   # axial extent of hard-stop zone [m]
    # Hard-stop zone shape (any hit inside -> fwd/rev_clear=False immediately).
    # slow_start_m is the axial extent; shape controls lateral boundary.
    hard_stop_shape:             CorridorShape = CorridorShape.HOURGLASS
    hard_stop_halfwidth_m:       float = 0.14   # rectangle/ellipse lateral half-width
    hard_stop_waist_halfwidth_m: float = 0.10   # hourglass: half-width at x=0
    hard_stop_outer_halfwidth_m: float = 0.14   # hourglass: half-width at x=slow_start_m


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
    # even at moderate d. ~0.15 keeps mid-band deflection ~ O(1 rad/s).
    alpha_w:                   float = 0.17      # Fy -> wz scale (dimensionless)
    vx_eps_m_s:                float = 0.02      # |vx| below -> no yaw bias [m/s]
    f_rep_tau_s:               float = 0.20      # EMA time-const on _F_rep [s]; <=0 off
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
    # 'trajopt' | 'always_drive_cos_scale' | 'rotate_then_drive'
    driving_strategy:  str = 'trajopt'
    fallback_strategy: str = 'always_drive_cos_scale'   # when trajopt QP-infeasible
    # Vel caps -- mirrored in TrajoptNodeConfig; keep in sync.
    v_max_auto:  float = 0.4
    wz_max_auto: float = 2.5
    t_drive_s:        float = 1.0    # ctrl time const for final-goal arrival
    t_drive_s_waypt:  float = 0.3    # ctrl time const for waypts (tight -> cruise thru pop radius)
    # Phase thresholds
    theta_close:        float = 0.10    # ROTATE -> DRIVE [rad]
    theta_done:         float = 0.05    # ALIGN  -> DONE  [rad]
    d_close_m:          float = 0.05    # final-goal arrival
    d_close_waypoint_m: float = 0.15    # = MPC d_accept_m; mismatch -> stale-waypt snap
    # Terminal approach: hand last N m to fallback_strategy
    terminal_approach_dist_m: float = 0.30
    # Loc-hold: freeze (vx=wz=0) until /loc_error good. None (no msg yet) also holds
    # -> stops latched-path drive on startup before localization converges.
    loc_hold_enabled:    bool  = True
    loc_hold_max_err_m:  float = 0.25   # /loc_error above this (or None) => hold
    # Subsystems
    corridor:         AutoDriveCorridorConfig = field(default_factory=AutoDriveCorridorConfig)
    trajopt_consumer: TrajoptConsumerConfig   = field(default_factory=TrajoptConsumerConfig)
    repulsion:        RepulsionConfig         = field(default_factory=RepulsionConfig)


@dataclass
class LocalizeNodeConfig:
    """Map-based scan-matching localize."""
    map: MapConfig = field(default_factory=MapConfig)
    outlier_dist_m:        float = 0.1      # outlier rejection [m]
    t_localize_s:          float = 0.5       # LPF time const on map->odom delta
    scan_stride:           int   = 3         # process every Nth scan pt
    weighted_scan:         bool  = True      # weight pts by range in LSQ
    dampen_when_spinning:  bool  = True      # scale t_localize *= (1 + dampen_spin_scale*|w|)
    dampen_spin_scale:     float = 2.0       # 0.0=no damping, 1.0=original, <1 softens
    loc_err_ready_m:       float = 0.06      # mean scan-wall residual [m] to publish /loc_ready
    # Inlier-fraction guard: a wrong pose can fit a few beams tightly -> low inlier
    # residual despite bad global pose. Below this frac, report loc as unreliable.
    min_inlier_frac:       float = 0.5       # n_inliers / n_total min to trust loc
    loc_bad_sentinel_m:    float = 1.0       # /loc_error published when inliers too sparse (> any gate thresh)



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
    prm_viz_period_s: float = 8.0       # /prm_samples_markers re-broadcast [s] -- negative will prevent publication entirely
    prm_data_period_s: float = 7.0       # /prm_graph (brain data) re-broadcast [s]


@dataclass
class TrajoptNodeConfig:
    """Offboard traj opt node (MPC). Laptop-side."""
    map:     MapConfig     = field(default_factory=MapConfig)
    trajopt: TrajoptConfig = field(default_factory=TrajoptConfig)
    clearance_m: float = 0.15 + 0.1    # = planner clearance


@dataclass
class BrainNodeConfig:
    """Strategy / waypoint-selection node (brain.py)."""
    play_game:        bool  = True      # master switch; False = brain silent (no goals/markers/target)
    tick_hz:          float = 2.0       # decision-loop rate
    goal_dedup_tol_m: float = 0.05      # don't republish goal if within tol
    capacity:         int   = 2         # max simultaneous passengers; DFS enforces load <= capacity
    # A* dist-matrix weight for unconnectable key-node pairs. Finite (not inf)
    # so solver still produces a sequence; large to de-prioritize.
    unreachable_cost: float = 1.0e6


@dataclass
class BrainLogicConfig:
    """Pure-logic params for BrainLogic (brain_logic.py); ROS-free.

    capacity / unreachable_cost / goal_dedup_tol_m mirror BrainNodeConfig.
    """
    capacity:         int   = 2
    unreachable_cost: float = 1_000_000.0
    goal_dedup_tol_m: float = 0.05

    # max-score solver (rev 3 additions)
    effective_speed_mps:  float = 0.25
    gamma_per_s:          float = 0.98
    pickup_bonus_frac:    float = 0.2
    replan_period_s:      float = 10.0
    preempt_min_gain:     float = 1.0

    # Late-dropoff grace: in-cab ride survives this long past its deadline (mirror
    # game_engine cancel_time); a dropoff in the window scores floor(price * frac).
    grace_time_s:         float = 15.0
    late_score_frac:      float = 0.5

    # Solver mode: use exact DFS when n <= threshold, beam search above it.
    exact_solver_max_rides: int = math.inf   # DFS is tractable up to ~10 rides
    heuristic_beam_width:   int = 8   # parallel partial sequences in beam search

    # ArUco detection timeout + recovery (DETECT FSM state)
    detect_window_s:   float = 5.0   # dwell time in DETECT before recovery [s]
    detect_rot_deg:    float = 15.0  # rotation sweep half-angle [degrees]
    detect_rot_wait_s: float = 3.0   # pause at each rotated heading [s]
    detect_arrival_m:  float = 0.30  # distance to goal that triggers DRIVING→DETECT

    # Blacklist cooldown: a ride sidelined by give-up/goal_unreachable is excluded
    # for this long, then retried -- transient (costmap glitch, broken-marker pass),
    # not permanent, so the fixed 16-stop route set never gets poisoned forever.
    blacklist_cooldown_s: float = 12.0  # route eligible again this long after blacklist [s]

    # Ride filtering: other-robot collision avoidance (disabled for now)
    robot_exclusion_radius_m: float = 1.0  # blacklist rides within this distance of other robots [m]

    # Enemy proximity probability: distance at which enemy probability = 0.5
    robot_enemy_proximity_threshold_m: float = 5.0  # threshold distance for enemy probability calculation [m]

    # Point-blocking (free factor): pickup/dropoff occupied by enemy.
    # free_factor = 1 - exp(-point_recovery_rate_per_s * dt) since last nearby det.
    point_blocked_radius_m:    float = 0.5   # bot within range marks point blocked [m]
    point_recovery_rate_per_s: float = 0.2   # recovery rate c [1/s]; higher = solver risks recently-blocked points more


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
    assoc_dist_m:             float = 0.15    # fresh<->track max match dist (per-scan motion budget; @10Hz=1.5m/s, @5.5Hz=0.83m/s)
    min_count:                int   = 3       # track needs N matches to publish
    max_gap_s:                float = 0.8     # max gap btwn matches; also emission staleness cap
    track_history_window_s:   float = 1.5     # cap per-track history age
    track_drop_timeout_s:     float = 1.0     # drop track after this much silence
    max_tracked_robots:       int   = 3       # cap output PoseArray length

    # ---- Pre-filters ----
    scan_range_max_m:         float = 4.0     # drop lidar returns farther than this
    per_scan_nms_dist_m:      float = 0.10    # merge dets within one scan

    # ---- Turn gate (pose lags heading while rotating => FP bot dets) ----
    turn_skip_wz_thresh:      float = 0.5    # |wz| above this [rad/s] => skip scan
    turn_skip_cooldown_s:     float = 0.1     # keep skipping this long after wz settles

    # ---- Consumer-side (plan.py only; decoupled from track timeouts) ----
    detection_ttl_s:          float = 1.0     # plan.py cache staleness gate


@dataclass
class DashboardNodeConfig:
    """Dashboard visibility toggles + render knobs.

    Served as JSON via /api/config (browser fetches at boot). Defaults all-on.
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
    show_topics:            bool = False   # AllTopicsInspector (raw-topics browser)
    # Map rotation [deg] CCW; 180 = RViz "up" -> panel "up" (planner.js + brain.js _project()).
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
