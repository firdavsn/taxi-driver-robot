"""
plan.py

PRM planner + replan loop + MPC tracker node. Logic in lowlevel/.

Node:        /planner
Subscribe:   /pose_estimate, /planner_goal_pose, /map, /autodrive_status,
             /scan, /odom, /robot_detections, /initialpose
Publish:     /path, /obstacle_map, /trajopt/*
"""
import csv
import os
import statistics
import time
import traceback
import math
from collections import deque
from math import atan2, sin, cos
from typing import Any

from ament_index_python.packages import get_package_share_directory

import numpy as np

import rclpy
import tf2_ros
from tf2_ros                      import TransformException
from rclpy.callback_groups        import MutuallyExclusiveCallbackGroup
from rclpy.executors               import MultiThreadedExecutor
from rclpy.node                   import Node as RclpyNode
from rclpy.time                   import Time
from rclpy.qos                    import QoSProfile, DurabilityPolicy

from geometry_msgs.msg            import (PoseArray, PoseStamped,
                                          PoseWithCovarianceStamped, Quaternion)
from nav_msgs.msg                 import OccupancyGrid, Odometry, Path
from sensor_msgs.msg              import LaserScan
from std_msgs.msg                 import (Bool, Float32, Float64MultiArray,
                                          Int32MultiArray, MultiArrayDimension,
                                          String)
from visualization_msgs.msg       import MarkerArray

from game_msgs.msg                import GameState

from shared169.planartransform    import PlanarTransform

from project.lowlevel.planner     import Node as PNode, Planner
from project.lowlevel              import prm_cache
from project.lowlevel.world       import OccupancyGridWorld
from project.lowlevel.mpc         import MpcController
from project.config import (PLANNER_CONFIG, DETECTOR_CONFIG, TRAJOPT_CONFIG,
                            AUTODRIVE_CONFIG)
from project.nodes.util           import (MarkersCreator, BLUE, GREEN, MAGENTA,
                                          YELLOW, ORANGE, RED)


# /autodrive_status state enum (mirrors autodrive.py).
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4


def _standoff_point(
    raw: tuple[float, float],
    world: 'OccupancyGridWorld',
    standoff_m: float,
) -> tuple[float, float] | None:
    """Standoff_m outward from raw along nearest_free(raw) normal.

    Falls back to nearest_free if projected pt is occupied or raw is
    already free (zero normal). None if nearest_free returns None (>1m).
    """
    nf = world.nearest_free(raw[0], raw[1], max_radius_m=1.0)
    if nf is None:
        return None
    dx, dy = nf[0] - raw[0], nf[1] - raw[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return nf
    nx, ny = dx / dist, dy / dist
    sp = (nf[0] + nx * standoff_m, nf[1] + ny * standoff_m)
    return sp if world.is_free(sp[0], sp[1]) else nf


class PlannerNode(RclpyNode):
    """ROS2 planner node: subs/pubs/TF + Planner library + obstacle map."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

        # MT executor cb groups: mpc=solo (no PRM starvation), plan=world+PRM,
        # io=pose/odom/map, viz=MarkerArray. Mutex within, parallel across.
        self._cg_mpc  = MutuallyExclusiveCallbackGroup()
        self._cg_plan = MutuallyExclusiveCallbackGroup()
        self._cg_io   = MutuallyExclusiveCallbackGroup()
        self._cg_viz  = MutuallyExclusiveCallbackGroup()

        self.world: OccupancyGridWorld | None = None
        self.planner: Planner | None = None
        self.start_pt: PlanarTransform | None = None
        self.last_goal_msg: PoseStamped | None = None
        self.map_origin: tuple[float, float] = (0.0, 0.0)
        self.map_resolution: float = 0.0
        
        self.logger = self.get_logger()

        # TTL-gated detection cache; stale -> _robot_dets_map() returns [].
        self._robot_dets: list[tuple[float, float]] = []
        self._robot_dets_frame: str = 'map'
        self._robot_dets_t: float = 0.0     # monotonic stamp of last cache write

        # Dedup: last path_id responded to. Bumped on EVERY _do_replan exit
        # so scan-count gate engages -- else BLOCKED at 50 Hz burns budget.
        self._responded_blocked_path_id: int = -1

        # Consecutive replan failures this goal; reset on new goal / success.
        # >= max_failed_replans -> pub /force_restrategize.
        self._failed_replans_this_goal: int = 0

        # Scans since last _do_replan; gates enough_new_info branch.
        self._scans_since_last_replan: int = 0

        # Initial cb_goal may fail on TF/no-pose race; consumed by 1 Hz retry.
        self._pending_initial_plan: bool = False

        # Path-ID gate: ignore BLOCKED until status ack's the path_id we pubbed.
        self._pub_path_id: int = 0
        self._status_path_id: int = 0

        self.cfg = PLANNER_CONFIG.planner
        self.algorithm = PLANNER_CONFIG.algorithm
        # Base to restore on new goal; replans escalate it (more wall clearance).
        self._clearance_bias_alpha_base = self.cfg.clearance_bias_alpha

        self.v_cur = 0.0           # body-frame vels from /odom (delay comp)
        self.w_cur = 0.0
        self.mpc = MpcController(
            TRAJOPT_CONFIG.trajopt, AUTODRIVE_CONFIG.v_max_auto,
            AUTODRIVE_CONFIG.wz_max_auto, AUTODRIVE_CONFIG.t_drive_s,
            self.logger)

        # MPC jitter telemetry.
        self._mpc_last_tick:    float | None = None
        self._mpc_dt_window:    deque[float] = deque(maxlen=100)   # tick-to-tick [s]
        self._mpc_solve_window: deque[float] = deque(maxlen=100)   # solve dur [s]
        self._mpc_skip_count:   int = 0
        self._mpc_tick_count:   int = 0
        self._mpc_consec_infeasible: int = 0  # reset on first feasible solve

        # raw_pt -> standoff_pt; pub'd as /ride_standoff_map for brain.py snap.
        # Cleared on cb_map; see cb_game_state for re-insert logic.
        self._standoff_map: dict[tuple[float, float], tuple[float, float]] = {}

        # Aruco taxi (x, y) coords loaded once from cache/taxi_locations.csv;
        # seeded into cb_game_state's live_set so they're treated as present.
        self._taxi_locations: set[tuple[float, float]] = self._load_taxi_locations()

        # Publish-on-change gates (TRANSIENT_LOCAL latches handle late subs).
        self._last_pub_world_version_obstacle: int = -1
        self._last_pub_world_version_dyn:      int = -1
        self._last_pub_graph_epoch:            int = -1
        self._last_pub_graph_epoch_data:       int = -1

        # Loc-quality gate: latest /loc_error + edge-trigger for one-shot logging.
        self._loc_error:      float | None = None
        self._loc_gate_active: bool        = False


        latched_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

        # MUST match autodrive.subpath's QoS -- silently dropped on mismatch.
        # Latched: late-join autodrive sees give-up halt, parks in GAVE_UP.
        self.pubpath = self.create_publisher(Path, 'path', latched_qos)
        self.pub_force_restrategize = self.create_publisher(
            String, '/force_restrategize', 1)
        self.pub_standoff = self.create_publisher(
            Float64MultiArray, '/ride_standoff_map', latched_qos)
        self.pubmarker = self.create_publisher(MarkerArray, '/path_markers', 1)
        self.pubobsmap = self.create_publisher(
            OccupancyGrid, 'obstacle_map', latched_qos)
        self.pub_dyn_markers = self.create_publisher(
            MarkerArray, '/dynamic_obstacles_markers', 1)
        self.pub_static_occ = self.create_publisher(
            OccupancyGrid, '/static_occ', latched_qos)
        self.pub_prm_samples = self.create_publisher(
            MarkerArray, '/prm_samples_markers', latched_qos)
        self.pub_prm_graph = self.create_publisher(
            Float64MultiArray, '/prm_graph', latched_qos)
        self.pub_traj_states   = self.create_publisher(Path,              'trajopt/traj_states',   1)
        self.pub_traj_controls = self.create_publisher(Float64MultiArray, 'trajopt/traj_controls', 1)
        self.pub_qp_infeasible = self.create_publisher(Bool,              'trajopt/qp_infeasible',  1)
        self.pub_traj_markers  = self.create_publisher(MarkerArray,       'trajopt/markers',        1)
        self.pub_ref_markers   = self.create_publisher(MarkerArray,       'trajopt/ref_markers',    1)
        # MPC diagnostics for dashboard. Float64MultiArray field order:
        #   [solve_ms_mean, solve_ms_max, tick_dt_ms_mean, tick_dt_ms_std,
        #    nominal_dt_ms, skips_since_log, warm_invalidations_cumulative,
        #    waypts_remaining, consec_infeasible_solves, slack_active(0/1),
        #    tick_count_cumulative]
        self.pub_mpc_diag      = self.create_publisher(Float64MultiArray, 'trajopt/diag',          10)

        self.create_subscription(OccupancyGrid, 'map', self.cb_map, latched_qos,
                                 callback_group=self._cg_io)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10,
                                 callback_group=self._cg_io)
        self.create_subscription(PoseStamped, 'planner_goal_pose', self.cb_goal, 10,
                                 callback_group=self._cg_plan)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10,
            callback_group=self._cg_io)
        self.create_subscription(
            Int32MultiArray, 'autodrive_status', self.cb_autodrive_status, 1,
            callback_group=self._cg_plan)
        self.create_subscription(LaserScan, 'scan', self.cb_scan, 1,
                                 callback_group=self._cg_plan)
        self.create_subscription(Float32, 'loc_error', self.cb_loc_error, 10,
                                 callback_group=self._cg_io)
        self.create_subscription(Odometry, 'odom', self.cb_odom, 10,
                                 callback_group=self._cg_io)
        self.create_subscription(
            PoseArray, 'robot_detections', self.cb_robot_detections, 10,
            callback_group=self._cg_plan)
        self.create_subscription(
            GameState, 'game_state', self.cb_game_state, 10,
            callback_group=self._cg_plan)

        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.pub_hz),
                          self.cb_pub_obstacle_map,
                          callback_group=self._cg_viz)
        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.pub_hz),
                          self.cb_pub_dyn_obstacle_markers,
                          callback_group=self._cg_viz)
        if PLANNER_CONFIG.prm_viz_period_s > 0.0:
            self.logger.info(f"PRM visualization enabled: publishing samples every {PLANNER_CONFIG.prm_viz_period_s:.2f}s")
            self.create_timer(float(PLANNER_CONFIG.prm_viz_period_s),
                            self.cb_pub_prm_samples,
                            callback_group=self._cg_viz)
        else:
            self.logger.info("PRM visualization disabled (set PLANNER_CONFIG.prm_viz_period_s > 0 to enable)")
        self.create_timer(float(PLANNER_CONFIG.prm_data_period_s),
                          self.cb_pub_prm_graph,
                          callback_group=self._cg_viz)
        self.create_timer(1.0 / float(TRAJOPT_CONFIG.trajopt.solve_hz),
                          self.cb_mpc_solve,
                          callback_group=self._cg_mpc)
        self.create_timer(1.0, self.cb_initial_plan_retry,
                          callback_group=self._cg_plan)
        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.robot_layer_hz),
                          self.cb_update_robot_layer,
                          callback_group=self._cg_plan)
        self.create_timer(1.0 / float(PLANNER_CONFIG.obstacle.commit_hz),
                          self.cb_commit_belief,
                          callback_group=self._cg_plan)
        if PLANNER_CONFIG.obstacle.seed_reboost_period_s > 0.0:
            self.create_timer(float(PLANNER_CONFIG.obstacle.seed_reboost_period_s),
                              self.cb_reboost_seed,
                              callback_group=self._cg_plan)

        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        self.logger.info(
            f"Planner running (algorithm={self.algorithm!r}, "
            f"clearance={self.cfg.clearance_m:.2f}m, "
            f"obstacle scans={PLANNER_CONFIG.obstacle.scan_count})")

    def shutdown(self) -> None:
        self.destroy_node()

    # ---- Map -----------------------------------------------------------

    @staticmethod
    def _load_interior_mask(
        npz_path: str,
        occupied: np.ndarray,
        info: Any,
        map_yaml: str,
    ) -> np.ndarray:
        """Load + validate interior mask from a .interior.npz (build_map_cache).

        Returns: (H, W bool) -- movable interior boxes.
        Raises:  PRMCacheMismatchError on shape/res/origin/sha mismatch or
                 interior cells outside occupied.
        """
        data = np.load(npz_path, allow_pickle=False)
        interior_mask = data['interior_mask'].astype(bool)
        map_sha256    = str(data['map_sha256'])
        resolution_m  = float(data['resolution_m'])
        origin_xy     = data['origin_xy']
        shape         = tuple(int(x) for x in data['shape'])

        H, W = int(info.height), int(info.width)
        if interior_mask.shape != (H, W):
            raise prm_cache.PRMCacheMismatchError(
                f"interior mask shape {interior_mask.shape} != map ({H}, {W})")
        if shape != (H, W):
            raise prm_cache.PRMCacheMismatchError(
                f"interior .npz shape key {shape} != map ({H}, {W})")
        if not math.isclose(resolution_m, float(info.resolution), rel_tol=1e-5):
            raise prm_cache.PRMCacheMismatchError(
                f"interior resolution {resolution_m} != map {info.resolution}")
        ox = float(info.origin.position.x)
        oy = float(info.origin.position.y)
        if not (np.isclose(float(origin_xy[0]), ox, atol=1e-5)
                and np.isclose(float(origin_xy[1]), oy, atol=1e-5)):
            raise prm_cache.PRMCacheMismatchError(
                f"interior origin ({origin_xy[0]:.4f}, {origin_xy[1]:.4f}) "
                f"!= map ({ox:.4f}, {oy:.4f})")
        # Re-hash the pgm to detect map file drift.
        img, cur_sha = prm_cache.resolve_and_hash_pgm(map_yaml)
        if cur_sha != map_sha256:
            raise prm_cache.PRMCacheMismatchError(
                f"interior map_sha256 mismatch: cache={map_sha256!r} "
                f"vs current={cur_sha!r} (pgm {img!r} changed?)")
        # interior must be a subset of full occupied (no free cell is interior).
        if (interior_mask & ~occupied).any():
            raise prm_cache.PRMCacheMismatchError(
                "interior_mask contains cells not in full occupied map; "
                "rebuild required")
        return interior_mask

    def cb_map(self, msg: OccupancyGrid) -> None:
        """Build world + Planner from latched /map; cache origin/res."""
        info = msg.info
        H, W = info.height, info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(H, W)
        # Treat unknown (-1) as occupied; >= wall_threshold_pct is wall.
        occupied = (data < 0) | (data >= PLANNER_CONFIG.map.wall_threshold_pct)
        self.map_origin = (info.origin.position.x, info.origin.position.y)
        self.map_resolution = info.resolution

        # Resolve interior mask path (same rel-path convention as prm_cache_path).
        ipath = self.cfg.interior_mask_path
        if not os.path.isabs(ipath):
            ipath = os.path.join(
                get_package_share_directory('project'), 'cache', ipath)
        map_yaml = os.path.join(get_package_share_directory('shared169'),
                                PLANNER_CONFIG.map.map_file)
        interior_mask = self._load_interior_mask(ipath, occupied, info, map_yaml)
        perimeter = occupied & ~interior_mask

        obs = PLANNER_CONFIG.obstacle
        world = OccupancyGridWorld.build(
            occupied=perimeter, resolution=info.resolution,
            origin_xy=self.map_origin, clearance_m=self.cfg.clearance_m,
            commit_threshold=obs.logodds_threshold,
            l_promote=obs.l_promote, l_demote=obs.l_demote,
            n_promote=obs.n_promote, n_demote=obs.n_demote,
            logodds_min=obs.logodds_min)
        # Do not publish a half-loaded cache-backed planner to cg_plan.
        self.planner = None
        planner = Planner(world, self.logger, self.cfg)
        self._standoff_map.clear()
        self.logger.info(
            f"Map loaded: {W}x{H} @ {info.resolution:.4f} m/cell, "
            f"origin=({self.map_origin[0]:.2f}, {self.map_origin[1]:.2f})")
        # Opt-in cache load; rel paths resolve to pkgdir('project')/cache.
        if self.cfg.prm_cache_path:
            cpath = self.cfg.prm_cache_path
            if not os.path.isabs(cpath):
                cpath = os.path.join(
                    get_package_share_directory('project'), 'cache', cpath)
            try:
                planner.load_prm_cache(cpath, map_yaml=map_yaml)
            except prm_cache.PRMCacheMismatchError as e:
                self.logger.error(
                    f"PRM cache mismatch -- rebuild required:\n{e}")
                raise
        # Seed interior boxes -> dyn layer starts blocked; commit -> _dyn_mask.
        world.seed_interior(interior_mask, obs.logodds_seed,
                            obs.logodds_min, obs.logodds_max)
        world.commit_belief()
        self.world = world
        self.planner = planner
        # Publish static occupancy once for debugging (latched).
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = float(self.map_resolution)
        msg.info.width = int(world.W)
        msg.info.height = int(world.H)
        msg.info.origin.position.x = float(self.map_origin[0])
        msg.info.origin.position.y = float(self.map_origin[1])
        msg.info.origin.orientation.w = 1.0
        msg.data = np.where(world._static_occ, np.int8(100), np.int8(0)).reshape(-1).tolist()
        self.pub_static_occ.publish(msg)
        if PLANNER_CONFIG.prm_viz_period_s > 0.0:
            self.cb_pub_prm_samples()

    # ---- Pose stash ----------------------------------------------------

    def cb_pose(self, msg: PoseStamped) -> None:
        self.start_pt = PlanarTransform.fromPose(msg.pose)

    def cb_odom(self, msg: Odometry) -> None:
        """Body-frame vels for MPC delay compensation."""
        self.v_cur = msg.twist.twist.linear.x
        self.w_cur = msg.twist.twist.angular.z

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """Debug: log if clicked pose is free in world."""
        if self.world is None:
            self.logger.warn("initialpose before /map; ignoring")
            return
        base_in_map = self._to_map(msg.pose, frame=msg.header.frame_id)
        if base_in_map is None:
            return
        x, y = base_in_map.x(), base_in_map.y()
        is_free = self.world.is_free(x, y)
        self.logger.debug(
            f"Initial pose at ({x:.2f}, {y:.2f}) is "
            f"{'FREE' if is_free else 'OCCUPIED'} in the world"
        )

    # ---- Goal / planning ----------------------------------------------

    def cb_goal(self, msg: PoseStamped) -> None:
        """Plan from /pose to msg, pub /path. Fresh goal clears dyn obstacle map."""
        # Snapshot world/planner: cb_map (cg_io) can rebind these mid-call.
        world, planner = self.world, self.planner
        if planner is None or self.start_pt is None:
            self.logger.warn("Goal before /map or /pose; ignoring")
            return

        # Content equality, NOT identity -- ROS delivers fresh objects each time.
        new_goal = self._is_new_goal(msg)
        if new_goal or self._pending_initial_plan:
            # New goal: full reset. Retry: reset_dyn_mask only -- 1Hz retries
            # must NOT wipe log-odds accumulating btwn attempts.
            if PLANNER_CONFIG.allow_replan and world is not None:
                if new_goal:
                    world.clear_obstacle_map()
                else:
                    world.reset_dyn_mask()
            self._responded_blocked_path_id = -1
            self._scans_since_last_replan = 0
            self._pending_initial_plan = False     # line 258/264 re-sets on fail
        if new_goal:
            self._prm_augments_this_goal = 0       # reset failure-augment budget
            self._failed_replans_this_goal = 0     # reset restrategize counter
            self.cfg.clearance_bias_alpha = self._clearance_bias_alpha_base
        self.last_goal_msg = msg

        # Refresh robot layer; no invalidate -- version bump -> surgical diff.
        if world is not None and PLANNER_CONFIG.obstacle.use_robot_detections:
            world.set_robot_detections(
                self._robot_dets_map(), DETECTOR_CONFIG.robot_body_radius_m)
        path = self._try_plan(msg, planner=planner)
        if path is None or len(path) < 2:
            self.logger.warn(
                f"No path ({self.algorithm!r}); empty Path, will retry in 1s")
            self._augment_prm_on_failure(planner)
            self._publish_empty_path(msg.header.stamp)
            self._pending_initial_plan = True
            return

        goal_pt = self._to_map(msg, msg.header.frame_id)
        if goal_pt is None:
            self._publish_empty_path(msg.header.stamp)
            self._pending_initial_plan = True
            return
        self._pending_initial_plan = False
        self._publish_and_finalize_path(path, goal_pt, msg.header.stamp)

    def _is_new_goal(self, msg: PoseStamped) -> bool:
        """True iff pose differs from last_goal_msg (1e-3 tol on x/y/qz/qw)."""
        if self.last_goal_msg is None:
            return True
        a, b = self.last_goal_msg.pose.position, msg.pose.position
        if abs(a.x - b.x) > 1e-3 or abs(a.y - b.y) > 1e-3:
            return True
        qa, qb = self.last_goal_msg.pose.orientation, msg.pose.orientation
        return abs(qa.z - qb.z) > 1e-3 or abs(qa.w - qb.w) > 1e-3

    def cb_initial_plan_retry(self) -> None:
        """1 Hz: retry initial plan if it failed; no S_BLOCKED arrives w/o a path."""
        if not self._pending_initial_plan:
            return
        if self.last_goal_msg is None or self.world is None or self.start_pt is None:
            return
        self.logger.info("[replan] retrying initial plan")
        self.cb_goal(self.last_goal_msg)

    # ---- Replan flow --------------------------------------------------

    def cb_autodrive_status(self, msg: Int32MultiArray) -> None:
        """Trigger replan on BLOCKED w/ fresh_path | enough_new_info gate."""
        if len(msg.data) < 2:
            return
        new_state = int(msg.data[0])
        new_path_id = int(msg.data[1])
        self._status_path_id = new_path_id

        # Terminal: drop goal once autodrive ack's our latest pubbed path.
        if (new_path_id == self._pub_path_id
                and new_state in (S_DONE, S_GAVE_UP)):
            if self._pending_initial_plan:
                return
            self.last_goal_msg = None
            return

        if not PLANNER_CONFIG.allow_replan:
            return
        if new_state != S_BLOCKED:
            return
        if new_path_id != self._pub_path_id:
            return                          # stale status, in-flight
        if self.last_goal_msg is None or self.world is None:
            return

        fresh_path = new_path_id != self._responded_blocked_path_id
        enough_new_info = (
            not fresh_path
            and self._scans_since_last_replan >= PLANNER_CONFIG.obstacle.scan_count)
        if fresh_path or enough_new_info:
            self._do_replan()

    def cb_robot_detections(self, msg: PoseArray) -> None:
        """Cache detections; baked into _robot_mask by cb_update_robot_layer."""
        self._robot_dets_frame = msg.header.frame_id or 'map'
        self._robot_dets = [(p.position.x, p.position.y) for p in msg.poses]
        self._robot_dets_t = time.monotonic()

    def cb_update_robot_layer(self) -> None:
        """robot_layer_hz timer: refresh _robot_mask from TTL-gated detections."""
        world = self.world
        if world is None or not PLANNER_CONFIG.obstacle.use_robot_detections:
            return
        world.set_robot_detections(
            self._robot_dets_map(), DETECTOR_CONFIG.robot_body_radius_m)

    def _load_taxi_locations(self) -> set[tuple[float, float]]:
        """Load (x, y) from cache/taxi_locations.csv; warn + empty on failure.

        Row format: x,y,z (header tolerated). z unused.
        """
        path = os.path.join(
            get_package_share_directory('project'), 'cache', 'taxi_locations.csv')
        locs: set[tuple[float, float]] = set()
        try:
            with open(path, newline='') as f:
                for row in csv.reader(f):
                    if len(row) < 2:
                        continue
                    try:
                        locs.add((float(row[0]), float(row[1])))
                    except ValueError:
                        continue   # header / non-numeric row
        except OSError as e:
            self.logger.warn(f"[taxi_locations] load failed ({path}): {e}")
            return set()
        self.logger.info(f"[taxi_locations] loaded {len(locs)} coord(s) from cache")
        return locs

    def cb_game_state(self, msg: GameState) -> None:
        """Pin ride pickup/dropoff standoff nodes into the PRM."""
        # _standoff_map cleared only on cb_map (new Planner), NOT on
        # invalidate_prm -- insert_node on stale graph causes unbounded growth.
        # Re-insert only when node genuinely lost (graph rebuilt from scratch).
        if self.world is None or self.planner is None:
            return
        # prm_nodes() returns None before first plan; treat as empty.
        live_nodes = self.planner.prm_nodes()
        live_set: set[tuple[float, float]] = (
            {(n.x, n.y) for n in live_nodes} if live_nodes else set())
        live_set |= self._taxi_locations

        new_entries = False
        for ride in msg.rides:
            for pt in ((ride.start_point.x, ride.start_point.y),
                       (ride.end_point.x,   ride.end_point.y)):
                sp = self._standoff_map.get(pt)
                if sp is not None:
                    # Re-insert only if PRM was rebuilt and node is gone.
                    if sp in live_set:
                        continue
                else:
                    if self.cfg.use_ride_standoff:
                        sp = _standoff_point(pt, self.world, self.cfg.ride_standoff_m)
                    else:
                        sp = self.world.nearest_free(pt[0], pt[1], max_radius_m=1.0)
                    if sp is None:
                        self.logger.warn(
                            f"[ride_pin] no free cell near "
                            f"({pt[0]:.2f}, {pt[1]:.2f}); skipping")
                        continue
                    self._standoff_map[pt] = sp
                inserted = self.planner.insert_node(sp[0], sp[1])
                self.logger.debug(
                    f"[ride_pin] {'inserted' if inserted else 'skipped'} "
                    f"standoff ({sp[0]:.2f}, {sp[1]:.2f}) "
                    f"for ride pt ({pt[0]:.2f}, {pt[1]:.2f})")
                new_entries = True
        if new_entries:
            self._publish_standoff_map()

    def _publish_standoff_map(self) -> None:
        """Publish the raw→standoff mapping as a latched Float64MultiArray."""
        msg = Float64MultiArray()
        data = []
        for (rx, ry), (sx, sy) in self._standoff_map.items():
            data.extend([rx, ry, sx, sy])
        msg.data = data
        self.pub_standoff.publish(msg)

    def cb_scan(self, msg: LaserScan) -> None:
        """Continuous log-odds accum + scan-rate proxy counter."""
        self._scans_since_last_replan += 1
        if not PLANNER_CONFIG.obstacle.use_logodds:
            return
        if self.world is None or self.start_pt is None:
            return
        self._accumulate_scan(msg)

    def cb_loc_error(self, msg: Float32) -> None:
        """Latch latest mean scan-wall residual [m] for the loc-quality gate."""
        self._loc_error = float(msg.data)

    def cb_reboost_seed(self) -> None:
        """seed_reboost_period_s timer: heal rarely-seen seeded inner walls back to seed."""
        if self.world is None or not PLANNER_CONFIG.obstacle.use_logodds:
            return
        n_total = int(self.world._seed_mask.sum()) if self.world._seed_mask is not None else 0
        n_healed = self.world.reboost_seed()
        self.logger.info(
            f"[seed-reboost] healed {n_healed}/{n_total} seeded cell(s) back to "
            f"logodds_seed={PLANNER_CONFIG.obstacle.logodds_seed:.2f}")

    def cb_commit_belief(self) -> None:
        """commit_hz timer: propagate promote/demote to _dyn_mask remove-only.

        Remove-only (commit_semiperm) so fresh dynamic evidence enters only via
        the _do_replan path (Q2). Reconnects the roadmap on a demote.
        """
        world, planner = self.world, self.planner   # cb_map (_cg_io) rebinds these
        if world is None or planner is None:         # planner published post load-commit
            return
        if not PLANNER_CONFIG.obstacle.use_logodds:
            return
        if world.commit_semiperm():
            planner.ensure_prm_cached()              # Q1: immediate dyn-diff

    def _do_replan(self) -> None:
        """Commit log-odds, re-seed PRM, replan; bump dedup on every exit."""
        # Snapshot world/planner/stamp; cb_map (cg_io) can rebind mid-call.
        world, planner = self.world, self.planner
        if self.last_goal_msg is None or world is None or planner is None:
            return
        stamp = self.last_goal_msg.header.stamp
        try:
            # TF up-front: no counter / dedup churn on TF flakes.
            goal_pt = self._to_map(
                self.last_goal_msg, self.last_goal_msg.header.frame_id)
            if goal_pt is None:
                self.logger.warn("[replan] goal TF unavailable; aborting")
                # Bump dedup so we don't 50 Hz loop on TF outage.
                self._responded_blocked_path_id = self._status_path_id
                return

            self._scans_since_last_replan = 0
            obs = PLANNER_CONFIG.obstacle

            # Refresh TTL-gated robot layer (stale detections cleared).
            if obs.use_robot_detections:
                robots = world.set_robot_detections(
                    self._robot_dets_map(), DETECTOR_CONFIG.robot_body_radius_m)
            else:
                robots = 0

            # commit_belief wholesale-replaces _dyn_mask; stale evidence drops.
            if obs.use_logodds:
                blocked = world.commit_belief()
                self.logger.debug(
                    f"[replan] {blocked} cells committed, {robots} robot cell(s)")
            else:
                self.logger.debug(
                    f"[replan] replanning ({robots} robot cell(s))")

            self._escalate_clearance_bias()
            # No invalidate: roadmap persists; committed version bump -> surgical diff.
            path = self._try_plan(self.last_goal_msg, planner=planner)

            if path is not None:
                self._failed_replans_this_goal = 0
                self._responded_blocked_path_id = self._status_path_id
                self._publish_and_finalize_path(path, goal_pt, stamp)
                return

            self._augment_prm_on_failure(planner)   # fresh samples (escape hatch)
            # No clear-dyn fallback -- erasing dyn layer routes through obstacle.
            self._failed_replans_this_goal += 1
            obs = PLANNER_CONFIG.obstacle
            if self._failed_replans_this_goal >= obs.max_failed_replans:
                self.logger.warn(
                    f"[replan] {self._failed_replans_this_goal} consecutive failures; "
                    f"publishing force_restrategize")
                self.pub_force_restrategize.publish(
                    String(data='goal_unreachable|True'))
                self._failed_replans_this_goal = 0
            self.logger.warn(
                f"[replan] failed; awaiting "
                f"{PLANNER_CONFIG.obstacle.scan_count} new scans before retry")
            # Bump dedup on every non-success exit; else fresh_path=True -> 50 Hz.
            self._responded_blocked_path_id = self._status_path_id
        except Exception as ex:
            self.logger.error(f"[replan] unexpected exception: {ex}")
            traceback.print_exc()
            self._responded_blocked_path_id = self._status_path_id  # prevent 50 Hz loop

    def _escalate_clearance_bias(self) -> None:
        """Blocked replan -> scale wall-avoidance cost bias up, capped."""
        cfg = self.cfg
        new = min(cfg.clearance_bias_alpha * cfg.clearance_bias_replan_mult,
                  cfg.clearance_bias_alpha_max)
        if new != cfg.clearance_bias_alpha:
            self.logger.info(
                f"[replan] clearance_bias_alpha "
                f"{cfg.clearance_bias_alpha:.3f} -> {new:.3f}")
        cfg.clearance_bias_alpha = new

    def _augment_prm_on_failure(self, planner) -> None:
        """Append fresh PRM samples on plan failure; bounded per goal."""
        extra = int(getattr(self.cfg, 'retry_extra_samples', 0))
        if extra <= 0:
            return
        done = getattr(self, '_prm_augments_this_goal', 0)
        if done >= 5:                     # cap: <= 5*extra new nodes per goal
            return
        self._prm_augments_this_goal = done + 1
        if self.cfg.seed is not None:
            planner.set_seed(int(time.monotonic() * 1000) & 0xFFFFFF)
        planner.extend_prm(extra)

    def _robot_dets_map(self) -> list[tuple[float, float]]:
        """Latest detection centers in map frame (TF-convert iff frame != map)."""
        # TTL gate: stale centers would haunt replans as phantom obstacles.
        ttl = DETECTOR_CONFIG.detection_ttl_s
        if self._robot_dets_t == 0.0 or (time.monotonic() - self._robot_dets_t) > ttl:
            return []
        if self._robot_dets_frame == 'map' or not self._robot_dets:
            return self._robot_dets
        try:
            tf = self.tfBuffer.lookup_transform(
                'map', self._robot_dets_frame, Time())
        except TransformException as ex:
            self.logger.warn(
                f"robot_detections frame {self._robot_dets_frame!r} -> map "
                f"TF unavailable ({ex}); using raw coords")
            return self._robot_dets
        m = PlanarTransform.fromTransform(tf.transform)
        return [m.inParent(x, y) for x, y in self._robot_dets]

    def _accumulate_scan(self, scan: LaserScan) -> int:
        """Project scan -> map; log-odds-decay free cells, hit at obstacles."""
        if self.start_pt is None or self.world is None:
            return 0
        r = np.asarray(scan.ranges, dtype=np.float32)
        phi = scan.angle_min + np.arange(r.size, dtype=np.float32) * scan.angle_increment
        valid = (np.isfinite(r) & (r >= scan.range_min)
                 & (r <= scan.range_max)
                 & (r < PLANNER_CONFIG.obstacle.scan_max_range_m))
        xb = r[valid] * np.cos(phi[valid])
        yb = r[valid] * np.sin(phi[valid])
        c, s = np.cos(self.start_pt.theta()), np.sin(self.start_pt.theta())
        xm = self.start_pt.x() + c * xb - s * yb
        ym = self.start_pt.y() + s * xb + c * yb
        # Filter out perimeter hits; reinforce interior box hits only.
        # wall_dist=0 for perimeter cells, >margin in open/interior space.
        wall_dist = self.world.static_wall_dist_batch(xm, ym)
        keep = self.world.in_bounds_batch(xm, ym) & (
            wall_dist >= PLANNER_CONFIG.obstacle.wall_margin_m)

        obs = PLANNER_CONFIG.obstacle
        # Loc-quality gate: when pose is unreliable, suppress additive evidence
        # (hits + promote) but keep decay/demote -> clear-only. Missing /loc_error
        # (None) is treated as bad-loc (fail-safe). Edge-log on state change.
        loc_ok = (not obs.loc_gate_enabled) or (
            self._loc_error is not None
            and self._loc_error <= obs.loc_gate_max_err_m)
        gate_engaged = not loc_ok
        if gate_engaged != self._loc_gate_active:         # edge-trigger: log once
            self._loc_gate_active = gate_engaged
            if gate_engaged:
                e = self._loc_error if self._loc_error is not None else float('nan')
                self.logger.warn(
                    f"[loc-gate] ACTIVE (loc_error={e:.3f} > "
                    f"{obs.loc_gate_max_err_m:.3f}): clear-only")
            else:
                self.logger.info(
                    f"[loc-gate] cleared (loc_error={self._loc_error:.3f})")
        # Ambient decay: fade ALL cells each scan; occluded phantoms can't get
        # a ray so this is the only mechanism that clears them.
        self.world.decay_logodds(obs.logodds_time_decay,
                                 semiperm_step=obs.logodds_time_decay_semiperm,
                                 lo=obs.logodds_min, hi=obs.logodds_max)

        ou = int((self.start_pt.x() - self.world.ox) / self.world.res)
        ov = int((self.start_pt.y() - self.world.oy) / self.world.res)
        # Decay along EVERY beam (not just dyn returns) -- else a phantom cell
        # w/ nothing dynamic beyond never gets a ray. [:-1] skips return cell.
        hu_all = ((xm - self.world.ox) / self.world.res).astype(np.intp)
        hv_all = ((ym - self.world.oy) / self.world.res).astype(np.intp)
        free_arrays: list[np.ndarray] = []
        free_uv = np.empty((0, 2), np.intp)     # pre-init: empty-scan branch reads it
        for hu_i, hv_i in zip(hu_all, hv_all):
            cells = self.world._bresenham(ou, ov, int(hu_i), int(hv_i))[:-1]
            if cells:
                free_arrays.append(np.asarray(cells, dtype=np.intp))
        if free_arrays:
            free_uv = np.concatenate(free_arrays, axis=0)
            free_xs = free_uv[:, 0] * self.world.res + self.world.ox
            free_ys = free_uv[:, 1] * self.world.res + self.world.oy
        else:
            free_xs = np.array([]) * self.world.res + self.world.ox
            free_ys = np.array([]) * self.world.res + self.world.oy
        self.world.accumulate_scan_logodds(
            free_xs, free_ys, -obs.logodds_decay,
            lo=obs.logodds_min, hi=obs.logodds_max)
        if free_uv.size and self.world._semiperm is not None:
            fu, fv = free_uv[:, 0], free_uv[:, 1]
            ib = ((fu >= 0) & (fu < self.world.W) & (fv >= 0) & (fv < self.world.H))
        # +hit only at dyn hits (free, away from static walls) -- walls must not
        # pollute _dyn_mask. Drop hits under _robot_mask so a TTL-cleared but
        # still-present robot can't self-promote into a phantom (mandatory guard).
        # Reuse hu_all/hv_all[keep] (already computed above), not a re-divide.
        hx, hy = xm[keep], ym[keep]
        hu_k, hv_k = hu_all[keep], hv_all[keep]
        in_b = ((hu_k >= 0) & (hu_k < self.world.W)
                & (hv_k >= 0) & (hv_k < self.world.H))
        not_robot = np.ones(hx.shape, dtype=bool)
        not_robot[in_b] = ~self.world._robot_mask[hv_k[in_b], hu_k[in_b]]
        # Loc-gate: skip additive hits when pose unreliable (decay above stays).
        if loc_ok:
            n_hit = self.world.accumulate_scan_logodds(
                hx[not_robot], hy[not_robot], obs.logodds_hit,
                lo=obs.logodds_min, hi=obs.logodds_max)
        else:
            n_hit = 0

        # Promote/demote FSM AFTER hit+decay accumulation (spec §5.3): a cell hit
        # this scan reflects in promote, and a swept-free cell also reinforced
        # this scan won't spuriously increment demote. swept_free from the
        # ray-free (u,v) cells -- bresenham can step OOB if the hit target is off
        # the grid, so clip before indexing.
        swept_free = np.zeros((self.world.H, self.world.W), dtype=bool)
        if free_uv.size:
            fu, fv = free_uv[:, 0], free_uv[:, 1]
            ib = ((fu >= 0) & (fu < self.world.W)
                  & (fv >= 0) & (fv < self.world.H))
            swept_free[fv[ib], fu[ib]] = True             # [v, u] -> [row, col]
        self.world.update_tiers(
            swept_free,
            allow_promote=(loc_ok and obs.enable_semiperm_promote))
        return n_hit

    def _try_plan(self, goal_msg: PoseStamped,
                  planner: Planner | None = None) -> list[PNode] | None:
        """Plan start->goal. None on TF fail / planner crash.

        Explicit planner param lets callers pin a snapshot before cb_map
        (cg_io) might rebind self.planner.
        """
        planner = planner if planner is not None else self.planner
        start_pt = self.start_pt                    # single snapshot vs cb_pose
        if planner is None or start_pt is None:
            return None
        goal_pt = self._to_map(goal_msg, goal_msg.header.frame_id)
        if goal_pt is None:
            self.logger.warn("Goal TF failed in _try_plan; cannot plan")
            return None
        s = PNode(start_pt.x(), start_pt.y(), start_pt.theta())
        g = PNode(goal_pt.x(), goal_pt.y(), goal_pt.theta())
        self.logger.info(
            f"[plan] ({s.x:.2f},{s.y:.2f}) -> ({g.x:.2f},{g.y:.2f})"
            f" alg={self.algorithm}")
        try:
            return planner.plan(s, g, algorithm=self.algorithm)
        except Exception as ex:
            self.logger.error(f"Planner crashed in _try_plan: {ex}")
            traceback.print_exc()
            return None

    def _publish_and_finalize_path(self, path: list[PNode], goal_pt: PlanarTransform, stamp) -> None:
        """Align orientations + pub /path."""
        self._fix_orientations(path, goal_pt.theta())
        self._publish_path(path, stamp)
        self.logger.debug(f"Path published: {len(path)} waypoints")

    # ---- Obstacle-map publish ------------------------------------------

    def cb_pub_obstacle_map(self) -> None:
        """1 Hz timer: pub /obstacle_map (static | dyn | robot) for RVIZ."""
        if self.world is None:
            return
        v = self.world.version()
        if v == self._last_pub_world_version_obstacle:
            return
        self._last_pub_world_version_obstacle = v
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = float(self.map_resolution)
        msg.info.width = int(self.world.W)
        msg.info.height = int(self.world.H)
        msg.info.origin.position.x = float(self.map_origin[0])
        msg.info.origin.position.y = float(self.map_origin[1])
        msg.info.origin.orientation.w = 1.0
        msg.data = self.world.occupancy_grid().reshape(-1).tolist()
        self.pubobsmap.publish(msg)

    def cb_pub_prm_samples(self) -> None:
        """Pub PRM nodes (magenta) + edges (blue); gated on graph_epoch()
        (id(_prm_nodes) goes stale once rebuilds stop -- in-place extend/insert).
        """
        if self.planner is None:
            return
        nodes = self.planner.prm_nodes()
        if nodes is None:
            return
        epoch = self.planner.graph_epoch()
        if epoch == self._last_pub_graph_epoch:
            return
        self._last_pub_graph_epoch = epoch
        mc = MarkersCreator(self)
        mc.add_points([(n.x, n.y) for n in nodes],
                      ns='prm_samples', frame_id='map',
                      color=MAGENTA, size=0.05)
        edges = self.planner.prm_edges()
        n_edges = len(edges) if edges else 0
        self.logger.info(f"RVIZ PRM graph: {len(nodes)} nodes, {n_edges} edges")
        if edges:
            mc.add_line_list(
                [(a.x, a.y) for a, _ in edges],
                [(b.x, b.y) for _, b in edges],
                ns='prm_edges', frame_id='map',
                color=BLUE, width=0.01)
        mc.publish(self.pub_prm_samples)

    def cb_pub_prm_graph(self) -> None:
        """prm_data_period_s timer: pub /prm_graph (Float64MultiArray) for brain; gated on graph_epoch()."""
        if self.planner is None:
            return
        nodes = self.planner.prm_nodes()
        if nodes is None:
            return
        epoch = self.planner.graph_epoch()
        if epoch == self._last_pub_graph_epoch_data:
            return
        self._last_pub_graph_epoch_data = epoch
        edges = self.planner.prm_edges()
        self.logger.info(f"Publishing PRM graph: {len(nodes)} nodes, {len(edges) if edges else 0} edges")
        self._publish_prm_graph(nodes, edges or [])

    def _publish_prm_graph(self, nodes: list, edges: list) -> None:
        """Encode PRM topology as flat Float64MultiArray and publish on /prm_graph.

        Format: [n_nodes, x0, y0, ..., x_{n-1}, y_{n-1},
                 n_edges, ax0, ay0, bx0, by0, ..., ax_{e-1}, ay_{e-1}, bx_{e-1}, by_{e-1}]
        """
        data: list[float] = [float(len(nodes))]
        for n in nodes:
            data.append(n.x)
            data.append(n.y)
        data.append(float(len(edges)))
        for a, b in edges:
            data.append(a.x)
            data.append(a.y)
            data.append(b.x)
            data.append(b.y)
        msg = Float64MultiArray()
        msg.data = data
        self.pub_prm_graph.publish(msg)

    def cb_pub_dyn_obstacle_markers(self) -> None:
        """1 Hz timer: pub dyn (log-odds | robot) cells as MarkerArray for RVIZ."""
        if self.world is None:
            return
        v = self.world.version()
        if v == self._last_pub_world_version_dyn:
            return
        self._last_pub_world_version_dyn = v

        dyn_cells = np.where(self.world._dyn_mask | self.world._robot_mask)
        semiperm_cells = np.where(self.world._semiperm)
        if len(dyn_cells[0]) == 0 and len(semiperm_cells[0]) == 0:
            self.pub_dyn_markers.publish(MarkerArray())   # clears prev markers
            return

        stamp = self.get_clock().now().to_msg()
        res   = self.map_resolution
        mc    = MarkersCreator(self)
        for idx, (v, u) in enumerate(zip(dyn_cells[0], dyn_cells[1])):
            x = self.map_origin[0] + (u + 0.5) * res
            y = self.map_origin[1] + (v + 0.5) * res
            mc.add_cube(x, y, ns='dynamic_obstacles', id=int(idx),
                        stamp=stamp, size=(res, res, 0.01),
                        color=(1.0, 0.5, 0.0, 0.6))   # orange, semi-trans
        for idx, (v, u) in enumerate(zip(semiperm_cells[0], semiperm_cells[1])):
            x = self.map_origin[0] + (u + 0.5) * res
            y = self.map_origin[1] + (v + 0.5) * res
            mc.add_cube(x, y, ns='semiperm_cells', id=int(idx),
                        stamp=stamp, size=(res, res, 0.02),
                        color=(1.0, 0.0, 0.0, 0.5))   # red, semi-trans
        mc.publish(self.pub_dyn_markers)

    # ---- MPC (merged trajopt) -----------------------------------------

    def cb_mpc_solve(self) -> None:
        """solve_hz timer: MPC solve -> /trajopt/*. Gated on trajopt strategy."""
        t_enter = time.monotonic()
        if self._mpc_last_tick is not None:
            self._mpc_dt_window.append(t_enter - self._mpc_last_tick)
        self._mpc_last_tick = t_enter
        self._mpc_tick_count += 1

        if AUTODRIVE_CONFIG.driving_strategy != 'trajopt':
            self._mpc_skip_count += 1
            self._log_mpc_jitter_if_due()
            self._publish_mpc_diag()
            return
        if self.world is None or self.start_pt is None:
            self._mpc_skip_count += 1
            self._log_mpc_jitter_if_due()
            self._publish_mpc_diag()
            return

        # t_gen = solve_start + delay_s (= when x_init is valid). Sampling post-
        # solve would bias by solve_duration (~20-80 ms).
        t_solve_start_ros = self.get_clock().now()
        delay_ns = int(TRAJOPT_CONFIG.trajopt.delay_s * 1e9)
        t_gen = Time(nanoseconds=t_solve_start_ros.nanoseconds + delay_ns)

        # Single snapshot: cb_pose/cb_odom (cg_io) can rebind concurrently.
        start_pt_local = self.start_pt
        if start_pt_local is None:
            self._mpc_skip_count += 1
            self._log_mpc_jitter_if_due()
            self._publish_mpc_diag()
            return
        v_cur_local = self.v_cur
        w_cur_local = self.w_cur

        t_solve_start_mono = time.monotonic()
        sol = self.mpc.solve(
            start_pt_local.x(), start_pt_local.y(), start_pt_local.theta(),
            v_cur_local, w_cur_local, self.world)
        self._mpc_solve_window.append(time.monotonic() - t_solve_start_mono)

        if sol is None:
            # MPC idle (no waypts / all reached); signal with empty traj.
            self._publish_empty_trajectory(t_gen)
            self._mpc_skip_count += 1
            self._log_mpc_jitter_if_due()
            self._publish_mpc_diag()
            return
        if sol.infeasible:
            self._mpc_consec_infeasible += 1
            self.pub_qp_infeasible.publish(Bool(data=True))
            self._publish_ref_markers(sol.x_refs, t_gen, infeasible=True)
            self._log_mpc_jitter_if_due()
            self._publish_mpc_diag()
            return
        self._mpc_consec_infeasible = 0
        self.pub_qp_infeasible.publish(Bool(data=False))
        self._publish_ref_markers(sol.x_refs, t_gen, infeasible=False)
        self._publish_trajectory(sol.x_opt, sol.u_opt, t_gen)
        self._publish_traj_markers(sol.x_opt, t_gen)
        self._log_mpc_jitter_if_due()
        self._publish_mpc_diag()

    def _publish_mpc_diag(self) -> None:
        """Publish /trajopt/diag once per tick. See pub_mpc_diag header for fields."""
        dts = list(self._mpc_dt_window)
        slv = list(self._mpc_solve_window)
        dt_mean = 1000.0 * statistics.mean(dts) if len(dts) >= 2 else 0.0
        dt_std  = 1000.0 * statistics.stdev(dts) if len(dts) >= 2 else 0.0
        slv_mean = 1000.0 * statistics.mean(slv) if slv else 0.0
        slv_max  = 1000.0 * max(slv) if slv else 0.0
        nominal_ms = 1000.0 / float(TRAJOPT_CONFIG.trajopt.solve_hz)
        slack_active = 1.0 if (
            self.mpc._qp_solver is not None
            and getattr(self.mpc._qp_solver, '_slack_active', False)
        ) else 0.0
        msg = Float64MultiArray()
        msg.data = [
            slv_mean, slv_max,
            dt_mean, dt_std,
            nominal_ms,
            float(self._mpc_skip_count),
            float(self.mpc._warm_invalidations),
            float(len(self.mpc.waypoints)),
            float(self._mpc_consec_infeasible),
            slack_active,
            float(self._mpc_tick_count),
        ]
        self.pub_mpc_diag.publish(msg)

    def _log_mpc_jitter_if_due(self) -> None:
        """One-line jitter summary every 100 ticks (~10s @ 10Hz)."""
        if self._mpc_tick_count % 100 != 0:
            return
        dts = list(self._mpc_dt_window)
        slv = list(self._mpc_solve_window)
        if len(dts) < 10:
            return
        nominal_ms = 1000.0 / float(TRAJOPT_CONFIG.trajopt.solve_hz)
        dt_mean   = 1000 * statistics.mean(dts)
        dt_stdev  = 1000 * (statistics.stdev(dts) if len(dts) > 1 else 0.0)
        dt_min    = 1000 * min(dts)
        dt_max    = 1000 * max(dts)
        slv_mean  = 1000 * statistics.mean(slv) if slv else 0.0
        slv_max   = 1000 * max(slv) if slv else 0.0
        self.logger.info(
            f"[mpc-jitter] N={len(dts)} "
            f"dt(ms): mean={dt_mean:.1f} std={dt_stdev:.1f} "
            f"min={dt_min:.1f} max={dt_max:.1f} (nominal={nominal_ms:.0f}); "
            f"solve(ms): mean={slv_mean:.1f} max={slv_max:.1f}; "
            f"skips={self._mpc_skip_count} "
            f"warm_invalidations={self.mpc._warm_invalidations}"
        )
        self._mpc_skip_count = 0   # warm_invalidations stays cumulative

    def _publish_empty_trajectory(self, t_gen) -> None:
        """Empty /trajopt/traj_states + zero-len controls = MPC idle signal."""
        path_msg = Path()
        path_msg.header.stamp    = t_gen.to_msg()
        path_msg.header.frame_id = f'map#{self._pub_path_id}'
        self.pub_traj_states.publish(path_msg)

        ctrl_msg = Float64MultiArray()
        ctrl_msg.data = []
        self.pub_traj_controls.publish(ctrl_msg)

    def _publish_trajectory(self, x_opt: np.ndarray, u_opt: np.ndarray, t_gen) -> None:
        """Pub /trajopt/traj_states (Path, stamp t_gen+k*dt) + traj_controls."""
        N  = TRAJOPT_CONFIG.trajopt.horizon_n
        dt = TRAJOPT_CONFIG.trajopt.dt_s
        path_msg = Path()
        path_msg.header.stamp    = t_gen.to_msg()
        # "map#N" tags traj w/ path_id; autodrive discards on mismatch.
        path_msg.header.frame_id = f'map#{self._pub_path_id}'
        for k in range(N + 1):
            t_k = Time(nanoseconds=t_gen.nanoseconds + int(k * dt * 1e9))
            ps = PoseStamped()
            ps.header.stamp    = t_k.to_msg()
            ps.header.frame_id = 'map'
            th = float(x_opt[k, 2])
            ps.pose.position.x = float(x_opt[k, 0])
            ps.pose.position.y = float(x_opt[k, 1])
            ps.pose.orientation = Quaternion(
                x=0.0, y=0.0, z=float(sin(0.5 * th)), w=float(cos(0.5 * th)))
            path_msg.poses.append(ps)
        self.pub_traj_states.publish(path_msg)

        ctrl_msg = Float64MultiArray()
        ctrl_msg.layout.dim.append(MultiArrayDimension(
            label='vw', size=2 * N, stride=2 * N))
        ctrl_msg.data = u_opt.flatten().tolist()
        self.pub_traj_controls.publish(ctrl_msg)

    def _publish_traj_markers(self, x_opt: np.ndarray, t_gen) -> None:
        """Pub MPC traj on /trajopt/markers: green strip + blue states + yellow hdg."""
        stamp = t_gen.to_msg()
        N     = TRAJOPT_CONFIG.trajopt.horizon_n
        pts   = [(float(x_opt[k, 0]), float(x_opt[k, 1])) for k in range(N + 1)]
        mc = MarkersCreator(self)
        mc.add_line_strip(pts, ns='trajopt', id=0, stamp=stamp,
                          color=(0.0, 1.0, 0.0, 0.9), width=0.025)
        mc.add_sphere_list(pts, ns='trajopt', id=1, stamp=stamp,
                           color=(0.0, 0.4, 1.0, 0.8), radius=0.02)
        for k in range(N + 1):
            mc.add_arrow(float(x_opt[k, 0]), float(x_opt[k, 1]), float(x_opt[k, 2]),
                         ns='trajopt_heading', id=k, stamp=stamp,
                         shaft_len=0.08, shaft_dia=0.015, head_dia=0.015,
                         color=(*YELLOW[:3], 0.7))
        mc.publish(self.pub_traj_markers)

    def _publish_ref_markers(self, x_refs: np.ndarray, t_gen, *,
                             infeasible: bool = False) -> None:
        """Pub MPC reference on /trajopt/ref_markers (orange; red if infeasible)."""
        stamp = t_gen.to_msg()
        N     = TRAJOPT_CONFIG.trajopt.horizon_n
        pts   = [(float(x_refs[k, 0]), float(x_refs[k, 1])) for k in range(N + 1)]
        base  = RED if infeasible else ORANGE
        mc = MarkersCreator(self)
        mc.add_line_strip(pts, ns='ref', id=0, stamp=stamp,
                          color=(*base[:3], 0.8), width=0.025)
        mc.add_sphere_list(pts, ns='ref', id=1, stamp=stamp,
                           color=(*base[:3], 0.7), radius=0.02)
        mc.publish(self.pub_ref_markers)

    # ---- Helpers ------------------------------------------------------

    def _to_map(self, msg: PoseStamped, frame: str = None) -> PlanarTransform | None:
        """PoseStamped -> PlanarTransform in 'map'. None on TF fail (warn)."""
        if not frame:
            frame = msg.header.frame_id
        if not frame:
            return None
        if frame == 'map':
            return PlanarTransform.fromPose(msg.pose)
        try:
            tf = self.tfBuffer.lookup_transform(
                'map', frame, Time())
        except TransformException as ex:
            self.logger.warn(
                f"Pose frame {frame!r} -> 'map' TF unavailable: {ex}")
            return None
        map_from_frame = PlanarTransform.fromTransform(tf.transform)
        return map_from_frame * PlanarTransform.fromPose(msg.pose)

    
    def _fix_orientations(self, path: list[PNode], goal_theta: float) -> None:
        """Intermediate waypt thetas <- bearing-to-next; last keeps goal_theta."""
        for i in range(len(path) - 1):
            dx = path[i + 1].x - path[i].x
            dy = path[i + 1].y - path[i].y
            if dx * dx + dy * dy > 1e-9:
                path[i].theta = atan2(dy, dx)
        path[-1].theta = goal_theta

    def _publish_path(self, path: list[PNode], stamp) -> None:
        self._pub_path_id += 1
        # ORDER MATTERS: MPC loaded BEFORE pubbing /path -- else cb_mpc_solve
        # may emit /trajopt/* w/ old waypts after autodrive adopts new path.
        self.mpc.set_path([(n.x, n.y, n.theta) for n in path])   # resets warm start
        msg = Path()
        msg.header.stamp = stamp
        # "map#N" carries path_id to autodrive; echoed via /autodrive_status.
        msg.header.frame_id = f'map#{self._pub_path_id}'
        for n in path:
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'map'
            ps.pose.position.x = n.x
            ps.pose.position.y = n.y
            ps.pose.orientation = Quaternion(
                x=0.0, y=0.0,
                z=sin(0.5 * n.theta), w=cos(0.5 * n.theta))
            msg.poses.append(ps)
        self.pubpath.publish(msg)
        self._publish_path_markers(path, stamp)

    def _publish_path_markers(self, path: list[PNode], stamp) -> None:
        pts = [(n.x, n.y) for n in path]
        mc  = MarkersCreator(self)
        mc.add_line_strip(pts, ns='planner_path', id=0, stamp=stamp,
                          color=GREEN, width=0.03)
        mc.add_points(pts, ns='planner_path', id=1, stamp=stamp,
                      color=BLUE, size=0.06)
        mc.publish(self.pubmarker)

    def _publish_empty_path(self, stamp) -> None:
        """Pub empty /path = autodrive halt; latched so late-join parks in GAVE_UP.

        ORDER MATTERS: mpc.set_path([]) BEFORE pubpath.publish -- prevents
        cb_mpc_solve emitting /trajopt/* w/ new path_id but old waypts.
        """
        self._pub_path_id += 1
        self.mpc.set_path([])      # halt MPC on give-up; LOCK serializes
        msg = Path()
        msg.header.stamp = stamp
        msg.header.frame_id = f'map#{self._pub_path_id}'
        self.pubpath.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PlannerNode('planner')
    # 4 threads = 1 per cb group (mutex within each).
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
