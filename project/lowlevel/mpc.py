"""
mpc.py

MPC traj optimizer orchestration. Pure lib: warm-start + SQP setup over
global waypts -> (x_opt, u_opt). QP math lives in trajopt_solver.
"""
from __future__ import annotations

import threading
import traceback
from collections import deque
from dataclasses import dataclass
from math import atan2, copysign, hypot, pi

import numpy as np

from project.config import TrajoptConfig
from project.lowlevel.trajopt_solver import QpSolver, robot_kinematics, solve_sqp


def _wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return a - 2 * pi * round(a / (2 * pi))


def _sat(v: float, lim: float) -> float:
    """Symmetric saturation: clip v to [-lim, lim]."""
    return max(-lim, min(lim, v))


def _path_arc_states(x_init: np.ndarray, waypoints: list, N: int, dt: float,
                     v_max: float, wz_max: float) -> np.ndarray:
    """Arc-length sample (x_init -> waypts) polyline at v_max*dt/step.

    Returns (N+1, 3) x_nom seed for SQP lin. Theta slews from x_init[2] toward
    segment bearing at wz_max*dt per step; snapping caused a heading
    discontinuity at k=1 -> SQP linearizes about a teleporting reference ->
    bang-bang u_opt in tight passages.
    """
    pts = np.empty((len(waypoints) + 1, 2), dtype=float)
    pts[0] = (x_init[0], x_init[1])
    for i, w in enumerate(waypoints):
        pts[i + 1] = (w[0], w[1])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(cum[-1])
    step = v_max * dt
    dth_max = wz_max * dt

    x_nom = np.zeros((N + 1, 3))
    x_nom[0] = x_init
    ref_th = float(x_init[2])
    seg_th = ref_th
    for k in range(1, N + 1):
        s = min(k * step, total)
        i = max(0, min(int(np.searchsorted(cum, s)) - 1, len(seg) - 1))
        alpha = (s - cum[i]) / seg[i] if seg[i] > 1e-9 else 0.0
        px = pts[i, 0] + alpha * (pts[i + 1, 0] - pts[i, 0])
        py = pts[i, 1] + alpha * (pts[i + 1, 1] - pts[i, 1])
        dx, dy = pts[i + 1, 0] - pts[i, 0], pts[i + 1, 1] - pts[i, 1]
        if dx * dx + dy * dy > 1e-12:
            seg_th = atan2(dy, dx)
        # Slew toward seg bearing at wz_max*dt/step (matches _dummy_rollout).
        ref_th += _sat(_wrap(seg_th - ref_th), dth_max)
        x_nom[k] = (px, py, ref_th)
    return x_nom


def _dummy_rollout(x_init: np.ndarray, waypoints: list, N: int, dt: float,
                   v_max: float, wz_max: float, d_accept: float,
                   t_drive: float,
                   align_thresh: float = 0.10,
                   align_exp: float = 4.0,
                   v_cur: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length x_refs along (x_init -> waypts) polyline.

    Rotate-in-place prefix when starting from rest (v_cur < v_moving_thresh)
    AND |heading_err| >= align_thresh (kills alley-entry swing). Once moving
    (or if already moving on entry), s advances at v_max regardless of heading
    -- bot turns through corners without stalling x_refs. d_accept + align_exp
    kept in signature for compat.
    """
    if not waypoints:
        return np.tile(x_init, (N + 1, 1)), np.zeros((N, 2))

    pts = np.empty((len(waypoints) + 1, 2))
    pts[0] = (x_init[0], x_init[1])
    for i, w in enumerate(waypoints):
        pts[i + 1] = (w[0], w[1])
    segs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_len[-1])

    seg_tangents = np.empty(len(segs))
    last_t = float(x_init[2])
    for i, seg in enumerate(segs):
        if seg[0] * seg[0] + seg[1] * seg[1] > 1e-12:
            last_t = atan2(seg[1], seg[0])
        seg_tangents[i] = last_t

    x_refs = np.zeros((N + 1, 3))
    u_refs = np.zeros((N, 2))
    x_refs[0] = x_init

    s = 0.0
    theta = float(x_init[2])
    moving = abs(v_cur) > 0.05    # 5cm/s threshold: already-rolling bot skips rotate prefix
    n_seg = len(seg_lens)
    ref_th = float(x_init[2])                     # slewed reference yaw
    dth_max = wz_max * dt                          # per-step yaw slew bound

    for k in range(N):
        i = max(0, min(int(np.searchsorted(cum_len, s, side='right')) - 1, n_seg - 1))
        heading_err = _wrap(seg_tangents[i] - theta)

        if not moving and abs(heading_err) >= align_thresh:
            v = 0.0
            wz = _sat(heading_err / 0.3, wz_max)
        else:
            moving = True
            v = v_max
            wz = _sat(heading_err / t_drive, wz_max)
            s = min(s + v * dt, total_len)
        theta += wz * dt

        ip = max(0, min(int(np.searchsorted(cum_len, s, side='right')) - 1, n_seg - 1))
        if seg_lens[ip] > 1e-9:
            alpha = (s - cum_len[ip]) / seg_lens[ip]
        else:
            alpha = 0.0
        px = pts[ip, 0] + alpha * segs[ip, 0]
        py = pts[ip, 1] + alpha * segs[ip, 1]
        # Slew x_refs.theta toward seg tangent; snap caused MPC to chase a step
        # input at every corner -> wz saturation + sign-flip + circling.
        ref_th += _sat(_wrap(seg_tangents[ip] - ref_th), dth_max)
        x_refs[k + 1] = (px, py, ref_th)
        u_refs[k] = (v, wz)

    return x_refs, u_refs


@dataclass
class MpcSolution:
    """One MPC solve result. x_opt/u_opt None when infeasible."""
    x_opt:      np.ndarray | None
    u_opt:      np.ndarray | None
    x_refs:     np.ndarray
    infeasible: bool


class MpcController:
    """Warm-started SQP MPC over global waypts. Owns waypt deque + warm start."""

    def __init__(self, traj_cfg: TrajoptConfig, v_max: float, wz_max: float,
                 t_drive_s: float, logger: object) -> None:
        self.cfg = traj_cfg
        self.v_max = v_max
        self.wz_max = wz_max
        self.t_drive_s = t_drive_s
        self.log = logger

        self.waypoints: deque[tuple[float, float, float]] = deque()
        self.x_nom: np.ndarray | None = None     # warm-start states
        self.u_nom: np.ndarray | None = None      # warm-start controls
        self._warned_no_world = False
        self._warm_invalidations: int = 0     # ticks when sanity check nuked warm start
        # Edge flags so per-tick log lines fire once per state transition.
        self._reached_logged: bool = False
        self._was_infeasible: bool = False
        # Lazy: built on 1st solve so Q/R are known.
        self._qp_solver: QpSolver | None = None
        # Latched once bot starts moving under current path; prevents corridor-
        # stall (v_cur drops below 5cm/s) from re-engaging rotate-in-place
        # mid-drive -> self-sustaining circle.
        self._moving_latched: bool = False
        # Anchors wz rate-limit row across solves; reset on set_path.
        self._w_prev: float = 0.0
        # set_path (cg_plan) vs solve (cg_mpc) race on waypts deque under MT
        # executor; OSQP time_limit bounds hold time.
        self._lock = threading.Lock()

    def set_path(self, waypts: list[tuple[float, float, float]]) -> None:
        """Replace waypt deque (map frame); invalidate warm start. []=halt."""
        with self._lock:
            self.waypoints.clear()
            self.waypoints.extend(waypts)
            self.x_nom = None
            self.u_nom = None
            self._reached_logged = False
            self._was_infeasible = False
            self._moving_latched = False
            self._w_prev = 0.0

    def solve(self, x: float, y: float, theta: float, v_cur: float,
              w_cur: float, world: object | None) -> MpcSolution | None:
        """One SQP MPC solve. None when idle; MpcSolution else (.infeasible on QP fail)."""
        with self._lock:
            # After a hard reset (set_path) _w_prev=0 but bot may still be
            # rotating at w_cur. Use w_cur as the anchor on the first tick
            # post-reset so the rate row reflects physical continuity.
            if self._w_prev == 0.0 and abs(w_cur) > 1e-6:
                self._w_prev = float(w_cur)
            return self._solve_locked(x, y, theta, v_cur, w_cur, world)

    def _solve_locked(self, x: float, y: float, theta: float, v_cur: float,
                      w_cur: float, world: object | None) -> MpcSolution | None:
        """solve() body; assumes self._lock is held."""
        if not self.waypoints:
            return None
        tcfg = self.cfg
        v_max, wz_max = self.v_max, self.wz_max

        # 1. Delay comp.
        x_init = robot_kinematics(
            np.array([x, y, theta]), np.array([v_cur, w_cur]), tcfg.delay_s)

        # Invalidate warm start on pose discontinuity (prev lin pt vs x_init).
        if self.x_nom is not None:
            dxy = float(np.linalg.norm(x_init[:2] - self.x_nom[0, :2]))
            dth = abs(_wrap(float(x_init[2] - self.x_nom[0, 2])))
            if dxy > 0.10 or dth > 0.30:
                self._warm_invalidations += 1
                self.log.warn(
                    f"pose discontinuity: dxy={dxy:.3f}m dth={dth:.3f}rad; "
                    "invalidating warm start")
                self.x_nom = None
                self.u_nom = None

        # 2. Greedy waypt advance. Cap 3/tick so dense waypts don't race-skip.
        max_pops = 3
        while self.waypoints and max_pops > 0:
            wx, wy, _ = self.waypoints[0]
            if hypot(x_init[0] - wx, x_init[1] - wy) <= tcfg.d_accept_m:
                self.waypoints.popleft()
                max_pops -= 1
            else:
                break
        if not self.waypoints:
            if not self._reached_logged:
                self.log.info("All trajopt waypoints reached")
                self._reached_logged = True
            return None

        # 3. Arc-length reference. Latched moving flag + v_cur skip the rotate-
        # in-place prefix once bot has started under this path (corridor stalls
        # would otherwise re-engage rotate -> self-sustaining circle).
        wp_list = list(self.waypoints)
        effective_v = max(abs(v_cur), 1.0 if self._moving_latched else 0.0)
        x_refs, u_refs = _dummy_rollout(
            x_init, wp_list, tcfg.horizon_n, tcfg.dt_s,
            v_max, wz_max, tcfg.d_accept_m, self.t_drive_s,
            align_thresh=0.10, align_exp=4.0, v_cur=effective_v)
        if not self._moving_latched and abs(v_cur) > 0.05:
            self._moving_latched = True

        # 4. Warm start: shift prev fwd 1 step; else arc-length seed.
        if self.x_nom is not None and self.u_nom is not None:
            x_nom = np.concatenate([self.x_nom[1:], self.x_nom[-1:]], axis=0)
            u_nom = np.concatenate([self.u_nom[1:], self.u_nom[-1:]], axis=0)
        else:
            x_nom = _path_arc_states(
                x_init, wp_list, tcfg.horizon_n, tcfg.dt_s, v_max, wz_max)
            u_nom = u_refs.copy()

        # 5. SQP solve.
        Q      = np.diag([tcfg.q_xy, tcfg.q_xy, tcfg.q_theta])
        R_ctrl = np.diag([tcfg.r_v,  tcfg.r_w])
        if self._qp_solver is None:
            self._qp_solver = QpSolver(
                N=tcfg.horizon_n, Q=Q, R_ctrl=R_ctrl,
                dsafe=tcfg.dsafe_m, v_max=v_max, wz_max=wz_max,
                slack_weight=tcfg.obstacle_slack_weight,
                slack_l1_weight=tcfg.obstacle_slack_l1_weight,
                solve_hz=tcfg.solve_hz, logger=self.log,
                dt=tcfg.dt_s, dwz_max_rad_s2=tcfg.dwz_max_rad_s2)
        if tcfg.debug:
            self.log.info(
                f'Solving SQP with x_init={x_init}, x_ref[0]={x_refs[0]}, '
                f'u_ref[0]={u_refs[0]}')
        if world is None and not self._warned_no_world:
            self.log.warn(
                "Obstacle constraints DISABLED (no world yet); "
                "trajectory may clip walls until map arrives")
            self._warned_no_world = True
        try:
            x_opt, u_opt = solve_sqp(
                x_init, x_refs, x_nom, u_nom, world,
                tcfg.horizon_n, tcfg.dt_s, Q, R_ctrl,
                tcfg.dsafe_m, v_max, wz_max,
                tcfg.sqp_iters, logger=self.log,
                qp_solver=self._qp_solver,
                w_prev=self._w_prev)
        except Exception as ex:
            self.log.error(f"SQP solve error: {ex}")
            traceback.print_exc()
            return None

        if x_opt is None or u_opt is None:
            if not self._was_infeasible:
                self.log.warn("QP infeasible -- flagging qp_infeasible")
                self._was_infeasible = True
            return MpcSolution(None, None, x_refs, True)

        if self._was_infeasible:
            self.log.info("QP feasible again")
            self._was_infeasible = False
        self.x_nom = x_opt
        self.u_nom = u_opt
        self._w_prev = float(u_opt[0, 1])
        return MpcSolution(x_opt, u_opt, x_refs, False)
