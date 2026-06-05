"""
controls.py

Autonomous drive ctrl: goal/path -> (vx, wz) w/ corridor gate + optional
trajopt MPC tracking. Pure lib (no rclpy).
"""
from __future__ import annotations

import bisect
import threading
from collections import deque
from math import atan2, exp, hypot, isfinite

import numpy as np

from shared169.planartransform import PlanarTransform

from project.config import AutoDriveNodeConfig, DetectorNodeConfig, CorridorShape
from project.lowlevel.planartransform import inParent_batch
from project.lowlevel.corridor_geom import hourglass_halfwidth, hard_stop_hit


# DONE/GAVE_UP terminal until next set_path. GAVE_UP set on empty /path.
IDLE, ROTATE, DRIVE, ALIGN, DONE, GAVE_UP = (
    'IDLE', 'ROTATE', 'DRIVE', 'ALIGN', 'DONE', 'GAVE_UP')

# /autodrive_status enum (goals7 §2.2); coarser than phase.
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4


def wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2 * np.pi * round(a / (2 * np.pi))


def sat(v: float, lim: float) -> float:
    """Symmetric saturation: clip v to [-lim, lim]."""
    return max(-lim, min(lim, v))


def compute_repulsion_vec(xL: np.ndarray, yL: np.ndarray, valid: np.ndarray,
                          k_rep: float, R_inf: float,
                          d_min: float) -> tuple[float, float]:
    """FIRAS repulsion; mean over hits w/ 0 < d < R_inf.

    Args:
      xL, yL, valid       -- bot-frame coords + validity (lidar/dets).
      k_rep, R_inf, d_min -- gain, influence radius [m], singularity clamp [m].
    Returns: (Fx, Fy) bot-frame force.
    """
    if xL.size == 0:
        return (0.0, 0.0)
    d = np.hypot(xL, yL)
    in_band = valid & (d < R_inf) & (d > 0.0)
    n = int(in_band.sum())
    if n == 0:
        return (0.0, 0.0)
    d_c = np.maximum(d[in_band], d_min)
    scale = d_c / d[in_band]
    xC = xL[in_band] * scale
    yC = yL[in_band] * scale
    coeff = -k_rep * (1.0 / d_c - 1.0 / R_inf) / (d_c ** 3)
    Fx = float((coeff * xC).sum() / n)
    Fy = float((coeff * yC).sum() / n)
    return (Fx, Fy)


class DriveController:
    """Goal/path -> (vx, wz) FSM + corridor gate + trajopt tracking."""

    def __init__(self, cfg: AutoDriveNodeConfig,
                 detector_cfg: DetectorNodeConfig, logger: object) -> None:
        self.cfg = cfg
        self.detector_cfg = detector_cfg
        self.log = logger

        assert cfg.driving_strategy in (
            "rotate_then_drive", "always_drive_cos_scale", "trajopt"
        ), f"driving_strategy '{cfg.driving_strategy}' not supported"
        assert cfg.fallback_strategy in (
            "rotate_then_drive", "always_drive_cos_scale"
        ), f"fallback_strategy '{cfg.fallback_strategy}' not supported"

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.vx_des = 0.0
        self.wz_des = 0.0

        self.goal: PlanarTransform | None = None
        self.phase: str = IDLE

        # Waypts kept in /path frame; lazy-conv on pop via _odom_from_path.
        self.path: deque[PlanarTransform] = deque()

        self._odom_from_path = PlanarTransform.identity()
        self._odom_from_dets = PlanarTransform.identity()

        # traj_states: [(t_abs_s, x, y, theta)] N+1; traj_controls: [(v, w)] N.
        self.traj_states:   list[tuple[float, float, float, float]] | None = None
        self.traj_controls: list[tuple[float, float]] | None = None
        self.qp_infeasible: bool = False
        self._brain_in_detect: bool = False
        # Min-dwell deadline -- prevents churn when trajopt oscillates.
        self._fallback_until: float | None = None
        self._in_terminal_approach: bool = False
        self._traj_last_t: float | None = None
        self._traj_timeout_warned: bool = False
        self._prestart_since: float | None = None

        # Dir-aware corridor: fwd gates vx>0, rev gates vx<0.
        self.fwd_clear = True
        self.rev_clear = True
        # Proximity scale [0,1]: 1=no threat, 0=at slow_start_m.
        self._fwd_scale = 1.0
        self._rev_scale = 1.0

        self._robot_dets: list[tuple[float, float]] = []
        self._robot_dets_t: float | None = None

        # path_blocked: gate-driven, rewrites every tick.
        # gave_up_no_progress: watchdog sticky latch (separate to avoid servorate flap).
        self.blocked_since: float | None = None
        self.path_blocked: bool = False
        self.gave_up_no_progress: bool = False
        # Rising-edge gate-fire flag for diag log (collision postmortem).
        self._gate_blocked_prev: bool = False

        # Loc-hold gate: latest /loc_error (None until first msg) + edge-trigger.
        self._loc_error: float | None = None
        self._loc_hold_prev: bool = False

        # Bumps on set_path/giveup; planner gates BLOCKED-trigger on match.
        self.path_id: int = 0

        # Mirrors _compute_cmd_vel last tick; may differ from cfg.driving_strategy on fallback.
        self.active_strategy: str = self.cfg.driving_strategy

        # Lock-guarded vs concurrent scan-cb writer + odom-cb reader (diff MTE cb groups).
        self._F_rep: tuple[float, float] = (0.0, 0.0)
        self._F_rep_lock = threading.Lock()
        self._F_rep_t: float | None = None

        # Monotonic counter -- id(goal) reusable post-GC churn.
        self._np_since: float | None = None
        self._np_dist: float | None = None
        self._np_goal_id: int | None = None
        self._goal_seq: int = 0

    # ---- Inputs from node ----------------------------------------------

    def set_path(self, waypts: list[PlanarTransform],
                 odom_from_path: PlanarTransform,
                 path_id: int | None = None) -> None:
        """Load /path waypts (lazy-conv on pop).

        path_id: adopt if provided (keeps planner + autodrive in sync across
        restarts/drops); else +=1 (legacy).
        """
        if path_id is not None:
            self.path_id = int(path_id)
        else:
            self.path_id += 1
        self._odom_from_path = odom_from_path
        self.path.clear()
        self.path.extend(waypts)
        # Clear block latch -- else planner's rising-edge replan never re-arms.
        self.path_blocked = False
        self.blocked_since = None
        self.gave_up_no_progress = False
        # Old MPC traj targets the prior goal; consumer would replay it for ~1
        # MPC tick before fresh /trajopt arrives -> bot fixates on stale waypt.
        # Drop traj so _compute_cmd_trajopt zeroes until new traj lands.
        self.traj_states = None
        self.traj_controls = None
        # Do NOT null _traj_last_t: "is None -> grace" branch would force fallback
        # on every new path. Stale value at most triggers one entry; first
        # cb_traj_states refreshes it.
        self._traj_timeout_warned = False
        if self.phase in (DONE, GAVE_UP):
            self._set_phase(IDLE)
        self._exit_fallback("new path", force=True)
        self._in_terminal_approach = False
        self.log.info(f"Received path with {len(self.path)} waypoint(s) "
                      f"(path_id={self.path_id})")
        self._pop_path()

    def giveup(self, path_id: int | None = None) -> None:
        """Empty /path = planner give-up: halt, GAVE_UP."""
        if path_id is not None:
            self.path_id = int(path_id)
        else:
            self.path_id += 1
        self.log.warn(f"Empty path -- halting; GAVE_UP (path_id={self.path_id})")
        self.path.clear()
        self.goal = None
        self._goal_seq += 1
        self.gave_up_no_progress = False
        self._in_terminal_approach = False
        self._set_phase(GAVE_UP)

    def set_goal(self, goal_odom: PlanarTransform) -> None:
        """Single goal (odom frame); clears path."""
        self.goal = goal_odom
        self._goal_seq += 1
        # Watchdog early-returns while latched, so goal-seq rebaseline never
        # runs. Explicit reset here re-arms it for the new goal.
        self.gave_up_no_progress = False
        self.path.clear()
        self._exit_fallback("new goal_pose", force=True)
        self._in_terminal_approach = False
        self.log.info(f"New goal: x={goal_odom.x():.3f}, y={goal_odom.y():.3f}, "
                      f"theta={goal_odom.theta():.3f}")

    def set_robot_detections(self, dets: list[tuple[float, float]],
                             now_s: float) -> None:
        self._robot_dets = dets
        self._robot_dets_t = now_s

    def set_traj_states(self, states: list[tuple[float, float, float, float]],
                        now_s: float) -> None:
        # Drop stale controls if len skew vs new states-1 -- avoids bad index.
        if (self.traj_controls is not None
                and len(self.traj_controls) != len(states) - 1):
            self.traj_controls = None
        self.traj_states = states
        self._traj_last_t = now_s
        self._traj_timeout_warned = False

    def set_traj_controls(self, controls: list[tuple[float, float]]) -> None:
        """Drop on len skew vs states-1."""
        if (self.traj_states is not None
                and len(controls) != len(self.traj_states) - 1):
            self.log.debug(
                f"traj_controls len={len(controls)} != traj_states-1="
                f"{len(self.traj_states) - 1}; ignoring this msg")
            return
        self.traj_controls = controls

    def refresh_traj_watchdog(self, now_s: float) -> None:
        """Bump _traj_last_t (liveness only); call on discarded-but-received traj msgs."""
        self._traj_last_t = now_s

    def set_qp_infeasible(self, flag: bool, now_s: float) -> None:
        # Don't refresh _traj_last_t -- watchdog tracks traj_states freshness,
        # not solver liveness; mixing would mask starvation.
        self._traj_timeout_warned = False
        if flag:
            if not self.qp_infeasible:
                self.traj_states = None
                self.traj_controls = None
                self._enter_fallback("QP infeasible", now_s)
        else:
            if self.qp_infeasible:
                self._exit_fallback("QP feasible again", now_s)

    # ---- Main tick -----------------------------------------------------

    def step(self, now_s: float, x: float, y: float, theta: float,
             odom_from_path: PlanarTransform) -> tuple[float, float]:
        """Pose + TF -> (vx, wz) post proximity-scale + corridor gate."""
        self.x, self.y, self.theta = x, y, theta
        self._odom_from_path = odom_from_path

        # Loc-hold: freeze before any cmd/gate/watchdog so a deliberate hold isn't
        # mistaken for no-progress; full freeze (wz too) -- no spin while unlocalized.
        if self._loc_hold_active():
            self.vx_des = self.wz_des = 0.0
            if not self._loc_hold_prev:
                self.log.warn(f"[loc-hold] holding: loc_error={self._loc_error} "
                              f"> {self.cfg.loc_hold_max_err_m} (or None); vx=wz=0")
            self._loc_hold_prev = True
            return (0.0, 0.0)
        if self._loc_hold_prev:
            self.log.info("[loc-hold] released; loc good")
        self._loc_hold_prev = False

        vx, wz = self._compute_cmd_vel(now_s)
        self.vx_des = vx
        self.wz_des = wz

        # Before proximity scale + gate -- gate stays last-resort safety.
        vx, wz = self._apply_repulsion(vx, wz)

        # Proximity ramp 1->0 from stop_dist_m to slow_start_m.
        if vx > 0.0:
            vx *= self._fwd_scale
        elif vx < 0.0:
            vx *= self._rev_scale

        # Dir-aware gate. Spin always allowed; cos_scale can cmd vx<0.
        vx_pre_gate = vx
        gate_blocked = False
        if vx > 0.0 and not self.fwd_clear:
            vx = 0.0
            gate_blocked = True
        elif vx < 0.0 and not self.rev_clear:
            vx = 0.0
            gate_blocked = True

        # Rising-edge only (not per-tick). If still collides: check scan_age (TF lag), Fy, scale.
        if gate_blocked and not self._gate_blocked_prev:
            with self._F_rep_lock:
                _, Fy_diag = self._F_rep
            scan_age = (now_s - self._F_rep_t
                        if self._F_rep_t is not None else float('nan'))
            scale = self._fwd_scale if vx_pre_gate > 0.0 else self._rev_scale
            self.log.warn(
                f"[gate-fire] vx_des={self.vx_des:+.2f} vx_pre_gate={vx_pre_gate:+.2f} "
                f"scale={scale:.2f} Fy={Fy_diag:+.2f} scan_age={scan_age:.3f}s "
                f"fwd={int(self.fwd_clear)} rev={int(self.rev_clear)}")
        self._gate_blocked_prev = gate_blocked

        # Latch S_BLOCKED iff gate suppresses vx_des > stuck_debounce_s.
        if gate_blocked and abs(self.vx_des) > 0.0:
            if self.blocked_since is None:
                self.blocked_since = now_s
            new_blocked = (now_s - self.blocked_since
                           > self.cfg.corridor.stuck_debounce_s)
        else:
            self.blocked_since = None
            new_blocked = False
        if new_blocked != self.path_blocked:
            self.log.warn(f"[blocked] {self.path_blocked} -> {new_blocked}")
            self.path_blocked = new_blocked

        self._update_no_progress_watchdog(now_s)
        return (vx, wz)

    def repulsion_force(self) -> tuple[float, float]:
        """Cached bot-frame repulsion (Fx, Fy); lock-guarded for cross-cb reads."""
        with self._F_rep_lock:
            return self._F_rep

    def set_brain_in_detect(self, v: bool) -> None:
        self._brain_in_detect = v

    def set_loc_error(self, err: float) -> None:
        self._loc_error = err

    def _loc_hold_active(self) -> bool:
        """Freeze motion while loc unreliable; None (no msg yet) => hold."""
        c = self.cfg
        if not c.loc_hold_enabled:
            return False
        return self._loc_error is None or self._loc_error > c.loc_hold_max_err_m

    def _apply_repulsion(self, vx: float, wz: float) -> tuple[float, float]:
        """Bias wz via bot-frame Fy: Δwz = sign(vx)*alpha_w*Fy.

        vx untouched -- touching it fights MPC speed plan and stalls in clutter
        (corridor gate is the hard-stop floor).
        """
        rep = self.cfg.repulsion
        if not rep.enabled:
            return (vx, wz)
        if self._brain_in_detect:
            return (vx, wz)
        if (rep.skip_in_trajopt
                and self.cfg.driving_strategy == 'trajopt'
                and not self.qp_infeasible):
            return (vx, wz)

        with self._F_rep_lock:
            _, Fy = self._F_rep

        # |vx| < eps: sign ambiguous + no path to deflect; suppress yaw bias.
        if abs(vx) > rep.vx_eps_m_s:
            sign = 1.0 if vx > 0.0 else -1.0
            wz = sat(wz + rep.alpha_w * Fy * sign, self.cfg.wz_max_auto)
        return (vx, wz)

    def _update_no_progress_watchdog(self, now_s: float) -> None:
        """Latch gave_up_no_progress when rep-active bot fails to close goal dist.

        Separate from path_blocked: gate rewrites path_blocked every tick,
        sharing one bool caused True/False flap at servorate.
        """
        rep = self.cfg.repulsion
        if not rep.enabled or self.goal is None or self.gave_up_no_progress:
            self._np_since = None
            self._np_dist = None
            self._np_goal_id = None
            return
        # _goal_seq replaces id(goal) -- CPython id reusable post-GC.
        if self._goal_seq != self._np_goal_id:
            self._np_goal_id = self._goal_seq
            self._np_since = None
            self._np_dist = None
        d = hypot(self.goal.x() - self.x, self.goal.y() - self.y)
        if self._np_since is None or self._np_dist is None:
            self._np_since, self._np_dist = now_s, d
            return
        # vx=wz=0: bot idle (ROTATE/ALIGN/hold), not no-progress; rebaseline.
        if abs(self.vx_des) < 1e-3 and abs(self.wz_des) < 1e-3:
            self._np_since = now_s
            return
        if (self._np_dist - d) > rep.no_progress_dist_thresh_m:
            self._np_since, self._np_dist = now_s, d
            return
        if (now_s - self._np_since) > rep.no_progress_timeout_s:
            with self._F_rep_lock:
                _, Fy = self._F_rep
            self.log.warn(
                f"[no-progress] {now_s - self._np_since:.1f}s w/o closure "
                f"(d={d:.2f}m, vx_des={self.vx_des:+.2f}, "
                f"fwd={int(self.fwd_clear)}, rev={int(self.rev_clear)}, "
                f"Fy={Fy:+.2f}); GAVE_UP")
            self.gave_up_no_progress = True

    def update_corridor(self, xL: np.ndarray, yL: np.ndarray, valid: np.ndarray,
                        now_s: float, odom_from_dets: PlanarTransform) -> None:
        """Recompute fwd/rev clear + proximity scales from one scan."""
        self._odom_from_dets = odom_from_dets
        fwd_prev, rev_prev = self.fwd_clear, self.rev_clear

        scan_fwd, scan_rev, fwd_scale, rev_scale = \
            self._check_collision_corridor(xL, yL, valid)
        self._fwd_scale = fwd_scale
        self._rev_scale = rev_scale
        # /robot_detections gate catches chassis when scan sees only tower.
        det_fwd, det_rev = self._check_robot_corridor(now_s)
        self.fwd_clear = scan_fwd and det_fwd
        self.rev_clear = scan_rev and det_rev

        # Log transitions only on active side.
        vxd = self.vx_des
        if vxd > 0.0 and self.fwd_clear != fwd_prev:
            self.log.info(f"[corridor fwd] {'CLEAR' if self.fwd_clear else 'BLOCKED'}")
        elif vxd < 0.0 and self.rev_clear != rev_prev:
            self.log.info(f"[corridor rev] {'CLEAR' if self.rev_clear else 'BLOCKED'}")

        rep = self.cfg.repulsion
        if rep.enabled:
            xs_list = [xL]
            ys_list = [yL]
            valid_list = [valid]

            # Project robot dets to bot frame (mirrors _check_robot_corridor).
            if (rep.include_robot_detections
                    and self._robot_dets_t is not None
                    and self._robot_dets
                    and (now_s - self._robot_dets_t
                         <= self.cfg.corridor.robot_detection_ttl_s)):
                c_, s_ = np.cos(self.theta), np.sin(self.theta)
                dets = np.asarray(self._robot_dets, dtype=float)  # (N, 2)
                ox, oy = inParent_batch(odom_from_dets,
                                        dets[:, 0], dets[:, 1])
                dx, dy = ox - self.x, oy - self.y
                det_x = c_ * dx + s_ * dy
                det_y = -s_ * dx + c_ * dy
                xs_list.append(det_x)
                ys_list.append(det_y)
                valid_list.append(np.ones(det_x.shape[0], dtype=bool))

            xs_all = np.concatenate(xs_list)
            ys_all = np.concatenate(ys_list)
            va_all = np.concatenate(valid_list)
            F = compute_repulsion_vec(
                xs_all, ys_all, va_all,
                k_rep=rep.k_rep, R_inf=rep.R_inf_m, d_min=rep.d_min_m)
        else:
            F = (0.0, 0.0)
        # Time-based EMA on the cached force: damps scan-rate hit-set-flip
        # swings + the ZOH staircase the 50 Hz consumer would otherwise twitch on.
        tau = rep.f_rep_tau_s
        with self._F_rep_lock:
            dt = (now_s - self._F_rep_t) if self._F_rep_t is not None else None
            if (self._F_rep_t is None or tau <= 0.0
                    or dt is None or not isfinite(dt) or dt <= 0.0):
                self._F_rep = F
            else:
                a = 1.0 - exp(-dt / tau)
                px, py = self._F_rep
                self._F_rep = (px + a * (F[0] - px), py + a * (F[1] - py))
            self._F_rep_t = now_s

    # ---- Status query --------------------------------------------------

    def status_code(self) -> int:
        """/autodrive_status code from phase + block latches + goal."""
        if self.phase == DONE:
            return S_DONE
        if self.phase == GAVE_UP or self.gave_up_no_progress: # NOTE: replace S_GAVE_UP  with S_BLOCKED
            # return S_GAVE_UP
            return S_BLOCKED
        if self.path_blocked:
            return S_BLOCKED
        if self.goal is None:
            return S_IDLE
        return S_DRIVING

    # ---- Phase / fallback ----------------------------------------------

    def _set_phase(self, new: str) -> None:
        """Log phase transitions; no-op if unchanged."""
        if new != self.phase:
            self.log.info(f"[phase] {self.phase} -> {new}")
            self.phase = new

    def _enter_fallback(self, reason: str, now_s: float) -> None:
        """Flip qp_infeasible -> True; arm min-dwell; snap goal fwd."""
        # Snap to closest waypt -- fallback must drive toward current pos, not MPC start.
        if self.qp_infeasible:
            return
        self.qp_infeasible = True
        dwell_s = self.cfg.trajopt_consumer.fallback_min_dwell_s
        self._fallback_until = now_s + dwell_s
        self._snap_to_closest_waypoint()
        self.log.warn(
            f"[fallback] entered ({reason}) -> {self.cfg.fallback_strategy}; "
            f"min dwell {dwell_s:.1f}s before retrying trajopt")

    def _exit_fallback(self, reason: str, now_s: float = 0.0, *,
                       force: bool = False) -> None:
        """Clear qp_infeasible if past min-dwell. force= bypasses dwell."""
        if not self.qp_infeasible:
            return
        if (not force) and self._fallback_until is not None:
            if now_s < self._fallback_until:
                return      # still inside min-dwell; don't spam log
        self.qp_infeasible = False
        self._fallback_until = None
        # Refresh watchdog only if real now_s passed. Force-exit (now_s=0) must
        # leave _traj_last_t alone -- nulling it trips watchdog on next tick.
        if now_s > 0.0:
            self._traj_last_t = now_s
        self._traj_timeout_warned = False
        self.log.info(f"[fallback] exited ({reason}) -- resuming trajopt")

    def _snap_to_closest_waypoint(self) -> None:
        """Snap self.goal to closest waypt in (goal + path) to bot pose."""
        # MPC can glide past waypts w/o hitting d_close_waypoint_m; pops
        # directly (not _pop_path) to skip phase bookkeeping.
        if self.goal is None:
            return
        odom_from_path = self._odom_from_path

        def d2_xy(x: float, y: float) -> float:
            dx, dy = x - self.x, y - self.y
            return dx * dx + dy * dy

        best_d2 = d2_xy(self.goal.x(), self.goal.y())
        best_i = -1
        best_g = self.goal
        if self.path:
            # Batch transform path waypts to odom; argmin on squared dist.
            n = len(self.path)
            xs = np.fromiter((wp.px for wp in self.path),
                             dtype=float, count=n)
            ys = np.fromiter((wp.py for wp in self.path),
                             dtype=float, count=n)
            gxs, gys = inParent_batch(odom_from_path, xs, ys)
            dxs = gxs - self.x
            dys = gys - self.y
            d2s = dxs * dxs + dys * dys
            i = int(np.argmin(d2s))
            if d2s[i] < best_d2:
                best_d2 = float(d2s[i])
                best_i = i
                best_g = odom_from_path * self.path[i]
        if best_i < 0:
            return      # current goal already closest

        for _ in range(best_i + 1):
            self.path.popleft()
        self.goal = best_g
        self._goal_seq += 1
        self.log.info(
            f"[snap] advanced {best_i + 1} waypt(s) -> "
            f"({best_g.x():.2f}, {best_g.y():.2f}) d={best_d2 ** 0.5:.2f}m")

    # ---- Driving strategies --------------------------------------------

    def _compute_cmd_w(self, theta_err: float) -> float:
        """Sat angular cmd from heading err."""
        return sat(theta_err / self.cfg.t_drive_s, self.cfg.wz_max_auto)

    def _compute_cmd_rotate_first(self, d: float,
                                  theta_err: float) -> tuple[float, float]:
        """(d, theta_err) -> (vx, wz); rotate-in-place then drive."""
        if abs(theta_err) > self.cfg.theta_close:
            self._set_phase(ROTATE)
            return (0.0, self._compute_cmd_w(theta_err))
        self._set_phase(DRIVE)
        vx = sat(d / self.cfg.t_drive_s, self.cfg.v_max_auto)
        return (vx, self._compute_cmd_w(theta_err))

    def _compute_cmd_always_drive(self, d: float, theta_err: float,
                                  t_drive_s: float) -> tuple[float, float]:
        """(d, theta_err) -> (vx, wz); vx scales by cos(theta_err)."""
        self._set_phase(DRIVE)
        vx = sat(d / t_drive_s * np.cos(theta_err), self.cfg.v_max_auto)
        return (vx, self._compute_cmd_w(theta_err))

    def _compute_cmd_vel(self, now_s: float) -> tuple[float, float]:
        """Pick (vx, wz) from (pose, goal). Zero if no goal."""
        # DONE/GAVE_UP: hold zero -- odom drift past d_close_m would re-trigger DRIVE.
        if self.phase in (DONE, GAVE_UP):
            return (0.0, 0.0)

        # Terminal-approach latch: trajopt spirals on horizon-end residual near
        # final goal; hand off to fallback once within threshold (path empty).
        ta_dist = self.cfg.terminal_approach_dist_m
        if (self.cfg.driving_strategy == 'trajopt'
                and not self.qp_infeasible
                and not self._in_terminal_approach
                and ta_dist > 0.0
                and self.goal is not None
                and not self.path
                and hypot(self.goal.x() - self.x,
                          self.goal.y() - self.y) < ta_dist):
            self._in_terminal_approach = True
            self.log.info(
                f"[terminal] within {ta_dist:.2f}m of final goal; "
                f"handing off to {self.cfg.fallback_strategy}")

        if (self.cfg.driving_strategy == 'trajopt'
                and not self.qp_infeasible
                and not self._in_terminal_approach):
            self.active_strategy = 'trajopt'
            return self._compute_cmd_trajopt(now_s)

        if self.goal is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        # Swap in fallback_strategy when trajopt is QP-infeasible OR latched
        # into terminal approach.
        active_strategy = (
            self.cfg.fallback_strategy
            if (self.cfg.driving_strategy == 'trajopt'
                and (self.qp_infeasible or self._in_terminal_approach))
            else self.cfg.driving_strategy)
        self.active_strategy = active_strategy

        dx = self.goal.x() - self.x
        dy = self.goal.y() - self.y
        d = hypot(dx, dy)

        # Looser tol on intermediate waypts (roll through corners); tight on final.
        d_arrive = (self.cfg.d_close_waypoint_m
                    if self.path else self.cfg.d_close_m)

        if d > d_arrive:
            theta_err = wrap(atan2(dy, dx) - self.theta)
            if active_strategy == "always_drive_cos_scale":
                # Aggressive ramp on intermediate waypts; gentle on final goal.
                t_drive_s = (self.cfg.t_drive_s_waypt if self.path
                             else self.cfg.t_drive_s)
                vx, wz = self._compute_cmd_always_drive(d, theta_err, t_drive_s)
            else:
                vx, wz = self._compute_cmd_rotate_first(d, theta_err)
        else:
            # cos_scale skips intermediate ALIGN: theta_err fbk rolls through
            # corners. rotate_then_drive keeps ALIGN. Final waypt always ALIGNs.
            if active_strategy == "always_drive_cos_scale" and self.path:
                self._pop_path()
                vx, wz = 0.0, 0.0
            else:
                theta_err = wrap(self.goal.theta() - self.theta)
                if abs(theta_err) > self.cfg.theta_done:
                    self._set_phase(ALIGN)
                    vx, wz = 0.0, self._compute_cmd_w(theta_err)
                elif self.path:
                    self._pop_path()
                    vx, wz = 0.0, 0.0
                else:
                    self._set_phase(DONE)
                    vx, wz = 0.0, 0.0
        return (vx, wz)

    def _compute_cmd_trajopt(self, now_s: float) -> tuple[float, float]:
        """Track MPC traj via temporal interp; fallback on guard fails."""
        # Guards: solver silence, stale traj, prestart drift (transient->zero, persistent->fallback).
        tc = self.cfg.trajopt_consumer
        timeout_s = tc.timeout_s
        # None = boot/post-set_path; grace until first cb_traj_states.
        # Entering fallback here forces ~1.5s degraded driving on every new /path.
        if self._traj_last_t is None:
            return (0.0, 0.0)
        if now_s - self._traj_last_t > timeout_s:
            if not self._traj_timeout_warned:
                self.log.warn(f"No /trajopt/traj_states for >{timeout_s:.1f}s")
                self._traj_timeout_warned = True
            self._enter_fallback("traj_states watchdog timeout", now_s)
            return (0.0, 0.0)

        # Sync self.goal w/ bot progress so fallback uses a fresh waypt.
        while (self.path and self.goal is not None
               and hypot(self.goal.x() - self.x, self.goal.y() - self.y)
               <= self.cfg.d_close_waypoint_m):
            self._pop_path()
            if self.goal is None:
                break

        if self.traj_states is None or self.traj_controls is None:
            self._set_phase(IDLE)
            return (0.0, 0.0)

        times = [s[0] for s in self.traj_states]

        # Bail if entire traj is too old (trajopt hung mid-pub).
        if now_s - times[0] > tc.max_traj_age_s:
            self.log.warn(
                f"trajopt traj stale: age={now_s - times[0]:.2f}s "
                f"> {tc.max_traj_age_s:.2f}s; holding zero",
                throttle_duration_sec=1.0)
            self._set_phase(IDLE)
            return (0.0, 0.0)

        if times[0] - now_s > tc.prestart_tol_s:
            # Traj starts too far ahead. Transient => zero; persistent => fallback.
            drift_s = times[0] - now_s
            if self._prestart_since is None:
                self._prestart_since = now_s
                self.log.warn(
                    f"trajopt prestart drift={drift_s:.3f}s "
                    f"> tol={tc.prestart_tol_s:.3f}s; holding zero")
            elif now_s - self._prestart_since > timeout_s:
                self.log.warn(f"persistent prestart drift ({drift_s:.3f}s)")
                self._enter_fallback("persistent prestart drift", now_s)
                self._prestart_since = None
            self._set_phase(IDLE)
            return (0.0, 0.0)
        self._prestart_since = None

        if now_s < times[0]:
            i = 0
        elif now_s >= times[-1]:
            self._set_phase(DONE)
            return (0.0, 0.0)
        else:
            i = bisect.bisect_right(times, now_s) - 1

        # max(0, ...): float-precision near times[0] can yield i=-1; would
        # else index the terminal control (wrong) instead of the first.
        ci = max(0, min(i, len(self.traj_controls) - 1))
        vx, wz = self.traj_controls[ci]
        self._set_phase(DRIVE)
        return (sat(vx, self.cfg.v_max_auto), sat(wz, self.cfg.wz_max_auto))

    # ---- Path / corridor helpers ---------------------------------------

    def _pop_path(self) -> None:
        """Advance to next waypt -> self.goal (odom via TF); DONE when empty."""
        if self.path:
            self.goal = self._odom_from_path * self.path.popleft()
            self._goal_seq += 1
            return
        self.log.info("Path completed -- no more waypoints")
        self.goal = None
        self._goal_seq += 1
        self._set_phase(DONE)

    def _check_collision_corridor(
            self, xL: np.ndarray, yL: np.ndarray,
            valid: np.ndarray) -> tuple[bool, bool, float, float]:
        """Per-scan dir-aware corridor check (lidar frame).

        Returns (fwd_clear, rev_clear, fwd_scale, rev_scale).
        Scales [0,1]: 1=no threat, ramps to 0 at slow_start_m.
        W/o proximity_slowdown: binary clear/blocked, scales=1.
        """
        cfg = self.cfg.corridor
        stop_dist = cfg.stop_dist_m
        halfwidth = cfg.halfwidth_m

        if cfg.corridor_shape == CorridorShape.ELLIPSE:
            within = (xL / stop_dist) ** 2 + (yL / halfwidth) ** 2 < 1
            fwd_hit = valid & within & (xL > 0.0)
            rev_hit = valid & within & (xL < 0.0)
        elif cfg.corridor_shape == CorridorShape.HOURGLASS:
            hw = hourglass_halfwidth(
                xL, cfg.waist_halfwidth_m, cfg.outer_halfwidth_m, stop_dist)
            within = (np.abs(yL) < hw) & (np.abs(xL) < stop_dist)
            fwd_hit = valid & within & (xL > 0.0)
            rev_hit = valid & within & (xL < 0.0)
        else:
            within_width = np.abs(yL) < halfwidth
            fwd_hit = valid & within_width & (xL > 0.0) & (xL < stop_dist)
            rev_hit = valid & within_width & (xL < 0.0) & (xL > -stop_dist)

        # Hard-stop zone: shape-aware, independent of proximity_slowdown.
        slow = cfg.slow_start_m
        hs_fwd, hs_rev = hard_stop_hit(
            xL, yL, valid, cfg.hard_stop_shape.value, slow,
            cfg.hard_stop_halfwidth_m, cfg.hard_stop_waist_halfwidth_m,
            cfg.hard_stop_outer_halfwidth_m)
        fwd_clear = not bool(hs_fwd.any())
        rev_clear = not bool(hs_rev.any())

        if cfg.proximity_slowdown:
            span = stop_dist - slow      # ramp width [m]; 0 if slow==stop_dist
            fwd_dist = np.where(fwd_hit, np.hypot(xL, yL), np.inf)
            rev_dist = np.where(rev_hit, np.hypot(xL, yL), np.inf)
            if span > 0.0:
                min_fwd = float(fwd_dist.min()) if fwd_hit.any() else np.inf
                min_rev = float(rev_dist.min()) if rev_hit.any() else np.inf
                fwd_scale = float(np.clip((min_fwd - slow) / span, 0.0, 1.0))
                rev_scale = float(np.clip((min_rev - slow) / span, 0.0, 1.0))
            else:
                # slow_start_m >= stop_dist: full corridor is stop zone, no ramp.
                fwd_scale = 1.0 if fwd_clear else 0.0
                rev_scale = 1.0 if rev_clear else 0.0
        else:
            fwd_scale = rev_scale = 1.0

        return fwd_clear, rev_clear, fwd_scale, rev_scale

    def _check_robot_corridor(self, now_s: float) -> tuple[bool, bool]:
        """Inflate /robot_detections to body radius + test vs corridor."""
        # Body-radius disks -- same envelope planner routes around.
        cfg = self.cfg.corridor
        if not cfg.use_robot_detections:
            return True, True
        if self._robot_dets_t is None or not self._robot_dets:
            return True, True
        if now_s - self._robot_dets_t > cfg.robot_detection_ttl_s:
            return True, True

        odom_from_world = self._odom_from_dets
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = self.detector_cfg.robot_body_radius_m
        halfwidth = cfg.halfwidth_m
        stop_dist = cfg.stop_dist_m
        hourglass = cfg.corridor_shape == CorridorShape.HOURGLASS
        max_hw = cfg.outer_halfwidth_m if hourglass else halfwidth
        fwd_clear = rev_clear = True
        for mx, my in self._robot_dets:
            # det -> odom -> bot frame (R(-theta) * (p_odom - bot)).
            ox, oy = odom_from_world.inParent(mx, my)
            dx, dy = ox - self.x, oy - self.y
            xd = c * dx + s * dy
            yd = -s * dx + c * dy
            if abs(yd) >= max_hw + R:
                continue            # disk fully outside corridor width
            if cfg.corridor_shape == CorridorShape.ELLIPSE:
                if (xd / (stop_dist + R)) ** 2 + (yd / (halfwidth + R)) ** 2 >= 1.0:
                    continue
                if xd + R > 0.0:
                    fwd_clear = False
                if xd - R < 0.0:
                    rev_clear = False
            elif hourglass:
                # widest hw the disk can reach (|x|+R, clamped) -> conservative.
                hw_local = hourglass_halfwidth(
                    abs(xd) + R, cfg.waist_halfwidth_m, cfg.outer_halfwidth_m,
                    stop_dist)
                if abs(yd) - R >= hw_local:
                    continue
                if xd + R > 0.0 and xd - R < stop_dist:
                    fwd_clear = False
                if xd - R < 0.0 and xd + R > -stop_dist:
                    rev_clear = False
            else:
                if xd + R > 0.0 and xd - R < stop_dist:
                    fwd_clear = False
                if xd - R < 0.0 and xd + R > -stop_dist:
                    rev_clear = False
            if not fwd_clear and not rev_clear:
                break
        return fwd_clear, rev_clear
