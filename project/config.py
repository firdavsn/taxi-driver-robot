"""
config.py

Modular project config. Each registered node has *NodeConfig dataclass;
big subsystems (planner lib, trajopt MPC, gyro calib, dyn obstacle map)
get own *Config dataclass embedded in matching *NodeConfig. Cross-cutting
facts (robot dims, map file + occupancy threshold) live in RobotConfig /
MapConfig, referenced wherever needed.

Usage:
    from project.config import WHEEL_CONTROL_PLUS_CONFIG
    t = WHEEL_CONTROL_PLUS_CONFIG.t_fbk_s
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from project.lowlevel.planner import PlannerConfig


# 0.17 for lidar timeshift

# =============================================================================
# Cross-cutting sub-configs
# =============================================================================

@dataclass
class RobotConfig:
    """Physical bot dims. Used by odometry, autodrive corridor, planner.

    halfwidth_m = wheel-track halfwidth (encoder math).
    body_halfwidth_m = outer halfwidth for clearance + corridor sizing.
    """
    wheel_radius_m:    float = 0.0325                       # R [m]
    halfwidth_m:       float = (0.257 - 0.037) / 2          # d [m]; ~0.110
    body_halfwidth_m:  float = 0.15                         # outer hw + margin [m]


@dataclass
class MapConfig:
    """Static occupancy map: file + interp threshold.

    map_file rel to shared169 `share/.../maps/`; launch files resolve via
    pkgdir('shared169'). Single source of truth -- both
    drivesystem.launch.py + offload.launch.py read it.
    """
    map_file:           str = 'maps/churchsidemaze1.yaml'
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
    """Dyn log-odds obstacle layer (planner_node)."""
    scan_count:         int   = 5       # scans / replan window
    logodds_hit:        float = 0.85    # per-beam increment
    logodds_decay:      float = 0.10    # per-beam decay
    logodds_threshold:  float = 1.70    # mark-blocked thresh
    # Rejects lidar hits sitting on static walls (localization noise) before
    # log-odds accumulation. 1 cell @ 0.05 m/cell map; raise if static map
    # is noisier than the lidar.
    wall_margin_m:      float = 0.05    # min EDT dist from static wall
    scan_max_range_m:   float = 1.5     # max lidar range
    pub_hz:             float = 1.0     # /obstacle_map pub rate


@dataclass
class TrajoptConfig:
    """MPC traj optimizer (trajopt_solver + trajopt_node)."""
    # Horizon + rate
    horizon_n:        int   = 30
    dt_s:             float = 0.25      # s/step (also discretizes dynamics)
    solve_hz:         float = 10.0      # MPC re-solve rate
    sqp_iters:        int   = 4         # SQP linearizations / solve
    # Costs (Q diag = state, R diag = control)
    q_xy:             float = 10.0
    q_theta:          float = 2.0
    r_v:              float = 0.05
    r_w:              float = 0.07
    # Constraints
    dsafe_m:          float = 0.20      # min EDT dist for dist constraint
    d_accept_m:       float = 0.15      # waypt accept radius
    # Quadratic penalty on (8c) per-step slack: makes obstacle constraint
    # soft so violated linearization points no longer break OSQP.
    obstacle_slack_weight: float = 1.0e3
    # Other
    delay_s:          float = 0.05      # fwd-predict before each solve
    sqp_converge_tol: float = 1e-3      # avg per-cell state delta early-exit
    debug:            bool  = True      # extra logging


@dataclass
class TrajoptConsumerConfig:
    """Autodrive-side knobs for /trajopt/* (NOT solver)."""
    max_traj_age_s: float = 0.5    # times[0] vs t_now max age before bail [s]
    prestart_tol_s: float = 0.05   # tol on t_now < times[0] before zero [s]
    timeout_s:      float = 1.0    # /trajopt/traj_states silence -> fallback [s]
    # Min dwell time in fallback before letting a QP-feasible-again edge
    # exit. Time-based (vs waypt-count) so snap-on-enter + dense waypts
    # don't make the fallback episode last <50ms before bouncing back to
    # trajopt. Force-exit on new /path or /goal_pose still wins immediately.
    fallback_min_dwell_s: float = 1.5


class CorridorShape(Enum):
    """Collision corridor shape enum for autodrive."""
    RECTANGLE = 'rectangle'
    ELLIPSE = 'ellipse'


@dataclass
class AutoDriveCorridorConfig:
    """Lidar corridor (lidar frame) used by autodrive for detecting collisions."""
    corridor_shape:   CorridorShape = CorridorShape.ELLIPSE
    halfwidth_m:      float = 0.15      # bot halfwidth + margin
    stop_dist_m:      float = 0.4      # stop margin ahead of bot
    stuck_debounce_s: float = 1.5       # corridor-suppress dwell -> S_BLOCKED
    # /robot_detections gate: inflate each tower detection to body radius
    # + test vs corridor. Raw scan sees only the other bot's ~3.5cm tower,
    # which can sit outside the corridor while the 30cm chassis is inside;
    # mirrors planner.world.augment_robot_detections.
    use_robot_detections:  bool  = True
    robot_detection_ttl_s: float = 0.5
    # ---- Proximity-scaled velocity reduction --------------------------------
    #
    # When True, the corridor check no longer applies a hard binary stop the
    # moment any lidar hit enters the full corridor region. Instead, vx is
    # multiplied by a scale factor that ramps linearly from 1.0 to 0.0 as
    # the closest in-corridor hit (measured by Euclidean distance) approaches
    # from stop_dist_m down to slow_start_m. Below slow_start_m the hard stop
    # is enforced (fwd_clear = False), so the robot cannot physically collide.
    #
    # Two-zone model:
    #   slow zone  [slow_start_m .. stop_dist_m] : scale ramps 1.0 -> 0.0.
    #     Robot slows progressively; useful for entering tight alleys without
    #     stopping at the alley mouth just because the walls are in the corridor.
    #   stop zone  [0 .. slow_start_m]           : fwd_clear = False, vx = 0.
    #     Hard stop; equivalent to the old behaviour, but with a tighter
    #     threshold so the robot can nose into an alley before halting.
    #
    # Set slow_start_m = 0 to collapse the slow zone entirely and restore the
    # original hard-binary-stop-at-stop_dist_m behaviour.
    # Set proximity_slowdown = False to disable this feature completely.
    proximity_slowdown: bool  = True   # enable proximity-scaled slowdown
    slow_start_m:       float = 0.20   # Euclidean hard-stop threshold [m]


@dataclass
class AutoDriveUnstickConfig:
    """Lidar-reactive escape when corridor-gating loops with replan.

    Trigger: path_blocked has been continuously True > trigger_after_s.
    Behavior: compute repulsion vec from in-corridor hits (1/r^3 weighted);
    rotate to point away from / face away (whichever needs less spin), then
    creep at v_unstick. Corridor gate is bypassed in this phase; exit when
    both fwd+rev clear or distance budget exhausted.
    """
    enable:          bool  = True
    trigger_after_s: float = 3.0    # path_blocked dwell -> UNSTICK [s]
    v_unstick:       float = 0.05   # creep speed [m/s]
    wz_unstick:      float = 0.5    # rotate-toward-escape spin [rad/s]
    heading_tol:     float = 0.10   # rotate -> creep heading tol [rad]
    max_dist_m:      float = 0.16   # total pose-delta budget [m]
    max_time_s:      float = 5.0
    r_min_m:         float = 0.05   # 1/r^3 weight floor (avoid blowup) [m]
    vec_eps:         float = 0.1    # min |repulsion| else degenerate (bail)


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
    """Wheel control loop. Covers BOTH wheelcontrol.py + wheelcontrolplus.py.

    Fields below `# ---- Plus-only` divider used only by wheelcontrolplus
    (gyro fusion + stationary detect + battery-keepalive). Legacy
    wheelcontrol ignores them; one config covers both.
    """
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
    # Strategy
    # driving_strategy: str = 'trajopt'
    driving_strategy: str = 'always_drive_cos_scale'
    # driving_strategy: str = 'rotate_then_drive'
    # ^ 'always_drive_cos_scale' (vx scales by cos(theta_err))
    #   'rotate_then_drive'      (rotate-in-place, then drive straight)
    #   'trajopt'                (MPC tracking)
    fallback_strategy: str = 'always_drive_cos_scale'
    # ^ Used when driving_strategy == 'trajopt' AND qp_infeasible is True.
    #   Allowed: 'rotate_then_drive' | 'always_drive_cos_scale'.
    # Vel caps (mirrored in TrajoptNodeConfig so solver respects same
    # envelope; keep in sync)
    v_max_auto:  float = 0.3
    wz_max_auto: float = 2.5
    t_drive_s:   float = 1.0    # control time const (slow down near goal)
    # Phase thresholds
    theta_close:        float = 0.10    # ROTATE -> DRIVE [rad]
    theta_done:         float = 0.05    # ALIGN  -> DONE  [rad]
    d_close_m:          float = 0.05    # final-goal arrival
    d_close_waypoint_m: float = 0.10    # intermediate-waypt advance
    # Subsystems
    corridor:         AutoDriveCorridorConfig = field(default_factory=AutoDriveCorridorConfig)
    unstick:          AutoDriveUnstickConfig  = field(default_factory=AutoDriveUnstickConfig)
    trajopt_consumer: TrajoptConsumerConfig   = field(default_factory=TrajoptConsumerConfig)


@dataclass
class LocalizeNodeConfig:
    """Map-based scan-matching localize."""
    map: MapConfig = field(default_factory=MapConfig)
    outlier_dist_m:        float = 0.15      # outlier rejection [m]
    t_localize_s:          float = 1.0       # LPF time const on map->odom delta
    scan_stride:           int   = 5         # process every Nth scan pt
    weighted_scan:         bool  = True      # weight pts by range in LSQ
    dampen_when_spinning:  bool  = True      # scale t_localize *= (1+|w|)


@dataclass
class PlannerNodeConfig:
    """Path planner node (wraps decoupled planner lib)."""
    # Map + dyn obstacle layer
    map:      MapConfig         = field(default_factory=MapConfig)
    obstacle: ObstacleMapConfig = field(default_factory=ObstacleMapConfig)
    # Algorithm
    algorithm: str = 'prm'      # only 'prm' is supported
    # Decoupled lib config (project.planning.planner.PlannerConfig).
    # clearance_m must exceed AutoDriveCorridorConfig.halfwidth_m so
    # autodrive fwd corridor doesn't trip on walls flanking body-clear path.
    planner: PlannerConfig = field(default_factory=lambda: PlannerConfig(
        prm_n_samples        = 500,
        prm_k_neighbors      = 15,
        connect_step         = 0.05,
        clearance_m          = 0.15 + 0.05,   # AutoDriveCorridorConfig.halfwidth_m + 0.05
        clearance_bias_alpha = 0.5,
        clearance_bias_scale = 0.1,
        escape_when_stuck    = False,
        escape_safety_dist_m = 0.2,
        postprocess          = True,
        resample_spacing_m   = 0.40,
        # Sampler: 'uniform' (default) or 'medial_axis' (EDT-ridge biased).
        sampler_kind         = 'uniform',
        sampler_noise_m      = 0.10,
        seed                 = None,
        # Arrival-corridor edge filter: reject PRM edges whose destination node
        # has a wall inside the robot's forward collision corridor. Mirrors
        # AutoDriveCorridorConfig so the planner and autodrive agree on what
        # is reachable. See PlannerConfig.check_arrival_corridor for full docs.
        check_arrival_corridor = False,
        corridor_halfwidth_m   = 0.1,
        corridor_stop_dist_m   = 0.3,
        corridor_shape         = 'ellipse',
        # Alley-dense supplementary sampling: after the primary sampler runs,
        # concentrate extra nodes in tight corridors and doorways where the
        # primary sampler places too few. See PlannerConfig.alley_dense_sampling.
        alley_dense_sampling   = True,
        alley_extra_samples    = 200,
        alley_density_radius_m = 0.4,   # ~half expected alley width in this arena
        alley_density_thresh   = 0.25,
        alley_jitter_m         = 0.04,
    ))
    # Master toggle for replan + dyn obstacle accum. False => autodrive
    # still reports S_BLOCKED via /autodrive_status, but planner_node
    # ignores the trigger; obstacle map stays static-only.
    allow_replan: bool = True
    # /prm_samples_markers pub period [s]. Periodic re-broadcast of the
    # roadmap node set for RVIZ debug coverage.
    prm_viz_period_s: float = 10.0
    # After K consecutive (commit -> plan -> clear -> plan) failures, planner
    # gives up: pubs empty Path, clears last_goal_msg, returns to IDLE.
    replan_max_attempts: int   = 3


@dataclass
class TrajoptNodeConfig:
    """Offboard traj opt node (MPC). Laptop-side."""
    map:     MapConfig     = field(default_factory=MapConfig)
    trajopt: TrajoptConfig = field(default_factory=TrajoptConfig)
    # Mirror autodrive caps so MPC respects same envelope.
    v_max_auto:  float = 0.3
    wz_max_auto: float = 2.5
    t_drive_s:   float = 2.0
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
class DetectorNodeConfig:
    """Detector node. Scan -> /robot_detections; future: camera -> ArUco.

    Our lidar only hits the other bot's small lidar tower (~3.5 cm cyl);
    body chassis is invisible. Detector projects scan -> bot-centered
    mask + runs lowlevel/robot_detect; consumers inflate detections to
    body_radius_m. Rolling-window debounce stabilizes across scan jitter.
    """
    # Bot-centered scratch mask for detection.
    mask_half_extent_m:   float = 2.5     # +/- m around bot
    mask_res_m:           float = 0.05    # cell size [m]
    # Robot lidar-tower geom.
    robot_tower_radius_m: float = 0.035
    robot_body_radius_m:  float = 0.15    # inflate-to-this for consumers
    # Rolling window debounce.
    detection_ttl_s:      float = 1.0     # drop dets older than this [s]
    nms_merge_dist_m:     float = 0.10    # fresh dets w/in this refresh existing
    # Static-wall false-positive filter: drop any detection whose center
    # sits within this dist of a static wall (EDT from /map). Real-robot
    # centers can't be that close to a wall (chassis would intersect it);
    # corners + edges of walls are the common false-positive source.
    wall_filter_dist_m:   float = 0.12    # min EDT from static wall [m]


# =============================================================================
# Registry: module-level instances at current defaults.
# Import from node files; don't construct ad-hoc instances.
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
# Cross-cutting MapConfig alias (launch files use this).
MAP_CONFIG                = LOCALIZE_CONFIG.map
