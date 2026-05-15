"""
trajopt_solver.py

Pure-Python trajectory optimization math for the MPC-based driving strategy.
No ROS dependencies -- only numpy, scipy.sparse, and osqp.

Public API:
    robot_kinematics(x, u, dt)              -> next state (Eq. 2)
    kinematics_jacobians(x, u, dt)          -> (Ak, Bk, Fk) (Eqs. 3, 4)
    obstacle_constraint(world, x_bar)       -> (Ck, Dk)     (Eqs. 6, 7)
    solve_sqp(x_init, x_ref_traj, x_nom, u_nom, world, ...)
                                            -> (x_opt, u_opt)
"""
from math import pi

import numpy as np
import scipy.sparse as sp
import osqp

from project.config import TRAJOPT_CONFIG


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------

def _sinc_unnorm(z: float) -> float:
    """Unnormalized sinc: sin(z)/z, equals 1 at z=0 (numerically stable).

    np.sinc is the normalized sinc: sinc(x) = sin(pi*x)/(pi*x).
    Passing z/pi recovers the unnormalized sinc sin(z)/z.
    """
    return float(np.sinc(z / pi))


def _dsinc_unnorm(z: float) -> float:
    """Derivative of unnormalized sinc w.r.t. z: (z*cos(z)-sin(z))/z^2.
    Approaches 0 as z -> 0 (L'Hopital).

    For |z| < 1e-3 use the Taylor expansion -z/3 + z^3/30 to avoid
    catastrophic cancellation in (z*cos(z) - sin(z)).
    """
    if abs(z) < 1e-3:
        z2 = z * z
        return -z / 3.0 + z * z2 / 30.0
    return (z * np.cos(z) - np.sin(z)) / (z * z)


def robot_kinematics(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Discrete-time unicycle (Eq. 2). Sinc handles omega -> 0.

    Args:    x [px,py,theta]; u [v,omega]; dt [s].
    Returns: next state (3,).
    """
    px, py, th = float(x[0]), float(x[1]), float(x[2])
    v,  w      = float(u[0]), float(u[1])
    half_dth   = 0.5 * w * dt
    s          = _sinc_unnorm(half_dth)   # sin(half_dth)/half_dth
    d          = v * dt
    mid_th     = th + half_dth
    return np.array([
        px + d * np.cos(mid_th) * s,
        py + d * np.sin(mid_th) * s,
        th + w * dt,
    ])


# ---------------------------------------------------------------------------
# Jacobians
# ---------------------------------------------------------------------------

def kinematics_jacobians(
        x: np.ndarray, u: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order Taylor lin of f(x, u) at (x, u).

    Returns: Ak (3,3) state jac (Eq. 3); Bk (3,2) ctrl jac (Eq. 4);
             Fk (3,) affine offset = f(x,u) - Ak@x - Bk@u
             s.t. xk+1 = Ak*xk + Bk*uk + Fk at lin point.
    """
    th        = float(x[2])
    v, w      = float(u[0]), float(u[1])
    half_dth  = 0.5 * w * dt
    mid_th    = th + half_dth
    s         = _sinc_unnorm(half_dth)
    ds        = _dsinc_unnorm(half_dth)
    d         = v * dt
    cs        = np.cos(mid_th)
    sn        = np.sin(mid_th)

    # --- State Jacobian (Eq. 3) ---
    Ak = np.array([
        [1.0,  0.0,  -d * sn * s],
        [0.0,  1.0,   d * cs * s],
        [0.0,  0.0,   1.0],
    ])

    # --- Control Jacobian (Eq. 4 + page-3 partials) ---
    dfx_dv = dt * cs * s
    dfy_dv = dt * sn * s
    # Product rule: d/dw [v*dt * cos(mid_th) * sinc(half_dth)]
    # mid_th differentiates to dt/2, half_dth also to dt/2
    dfx_dw = d * (-sn * (dt / 2.0) * s  +  cs * ds * (dt / 2.0))
    dfy_dw = d * ( cs * (dt / 2.0) * s  +  sn * ds * (dt / 2.0))
    Bk = np.array([
        [dfx_dv, dfx_dw],
        [dfy_dv, dfy_dw],
        [0.0,    dt],
    ])

    fx = robot_kinematics(x, u, dt)
    Fk = fx - Ak @ np.asarray(x, dtype=float) - Bk @ np.asarray(u, dtype=float)
    return Ak, Bk, Fk


# ---------------------------------------------------------------------------
# Obstacle constraint
# ---------------------------------------------------------------------------

def obstacle_constraint(
        world, x_bar: np.ndarray
) -> tuple[np.ndarray, float]:
    """Linearize EDT dist constraint at x_bar (Eqs. 6, 7).
    Ck @ x + Dk >= dsafe. Grad via central finite diffs over world.res.

    Args: world (provides dist_at_batch); x_bar (3,) [px, py, theta].
    """
    px, py = float(x_bar[0]), float(x_bar[1])
    R = world.res

    # One batched EDT call over 5 stacked stencil pts (center + 4 neighbors).
    xs = np.array([px, px + R, px - R, px,     px    ], dtype=np.float32)
    ys = np.array([py, py,     py,     py + R, py - R], dtype=np.float32)
    d_arr = world.dist_at_batch(xs, ys)
    d_c, d_xp, d_xm, d_yp, d_ym = (float(v) for v in d_arr)

    grad = np.array([
        (d_xp - d_xm) / (2.0 * R),
        (d_yp - d_ym) / (2.0 * R),
        0.0,
    ])
    Ck = grad
    Dk = d_c - grad @ np.asarray(x_bar, dtype=float)
    return Ck, float(Dk)


# ---------------------------------------------------------------------------
# QP assembly and solve
# ---------------------------------------------------------------------------

def _build_and_solve_qp(
        x_init:   np.ndarray,
        x_refs:   np.ndarray,
        Aks: list, Bks: list, Fks: list,
        Cks: list, Dks: list,
        N: int,
        Q:       np.ndarray,
        R_ctrl:  np.ndarray,
        dsafe:   float,
        v_max:   float,
        wz_max:  float,
        logger,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Assemble + solve linearized QP via OSQP (Eq. 8) w/ obstacle slack.

    z = [x0, ..., xN, u0, ..., u_{N-1}, s0, ..., sN]
    min  sum_k (1/2 xk'Qxk + qk'xk) + sum_k (1/2 uk'Ruk) + sum_k lambda*sk^2,
                                                          qk = -Q @ x_refs[k]
    s.t. (8b) Ak*xk + Bk*uk - x_{k+1} = -Fk        [dyn, eq]
         (8c) Ck @ xk + Dk + sk >= dsafe           [obs, soft ineq]
         (8c') sk >= 0                             [slack bound]
         (8d) -[v_max, wz_max] <= uk <= [v_max, wz_max]
         (8e) x0 = x_init                          [IC, eq]

    Slack makes (8c) always-feasible; lambda (TrajoptConfig.obstacle_slack_
    weight) prices a violation. Was hard ineq -> if x_nom drifted past walls,
    OSQP returned infeasible; now bad x_nom = high-cost solution that SQP
    can drive back inside dsafe over its iterations.

    Returns (x_opt (N+1,3), u_opt (N,2)) or (None, None) on solver failure
    (status != 'solved'/'solved_inaccurate'; e.g. max_iter, primal_infeas).
    """
    nx, nu, ns = 3, 2, 1
    nz_xu  = nx * (N + 1) + nu * N
    nz     = nz_xu + ns * (N + 1)
    s_base = nz_xu                      # col offset of slack vars
    INF    = 1e9
    slack_weight = float(TRAJOPT_CONFIG.trajopt.obstacle_slack_weight)

    # --- Objective: P (quadratic) and q (linear) ---
    P = sp.block_diag(
        [Q] * (N + 1) + [R_ctrl] * N
        + [slack_weight * sp.eye(N + 1, format='csc')],
        format='csc')

    q_vec = np.zeros(nz)
    for k in range(N + 1):
        q_vec[nx * k: nx * (k + 1)] = -Q @ x_refs[k]
    # No linear cost on slack: just the quadratic penalty above.

    # --- Constraint matrix A ---
    # Rows: [IC | dynamics | obstacle (w/ slack) | control_bounds | slack>=0]
    n_ic    = nx            # 3
    n_dyn   = N * nx        # 3N
    n_obs   = N + 1         # N+1
    n_ctrl  = N * nu        # 2N
    n_slack = N + 1         # N+1  (s_k >= 0 bound rows)
    n_con   = n_ic + n_dyn + n_obs + n_ctrl + n_slack

    row_l, col_l, val_l = [], [], []
    l_vec = np.full(n_con, -INF)
    u_vec = np.full(n_con,  INF)
    row = 0

    # (8e) Initial condition: x0 = x_init (equality -> l = u = x_init)
    for i in range(nx):
        row_l.append(row + i); col_l.append(i); val_l.append(1.0)
    l_vec[row: row + nx] = x_init
    u_vec[row: row + nx] = x_init
    row += nx

    # (8b) Dynamics equalities: Ak*xk + Bk*uk - x_{k+1} = -Fk
    for k in range(N):
        Ak, Bk, Fk = Aks[k], Bks[k], Fks[k]
        bx_k  = nx * k
        bx_k1 = nx * (k + 1)
        bu_k  = nx * (N + 1) + nu * k

        for i in range(nx):
            for j in range(nx):
                v = float(Ak[i, j])
                if v != 0.0:
                    row_l.append(row + i); col_l.append(bx_k + j)
                    val_l.append(v)
        for i in range(nx):
            for j in range(nu):
                v = float(Bk[i, j])
                if v != 0.0:
                    row_l.append(row + i); col_l.append(bu_k + j)
                    val_l.append(v)
        for i in range(nx):
            row_l.append(row + i); col_l.append(bx_k1 + i)
            val_l.append(-1.0)

        l_vec[row: row + nx] = -Fk
        u_vec[row: row + nx] = -Fk
        row += nx

    # (8c) Soft obstacle: Ck @ xk + s_k >= dsafe - Dk
    for k in range(N + 1):
        Ck, Dk = Cks[k], Dks[k]
        bx_k = nx * k
        for j in range(nx):
            v = float(Ck[j])
            if v != 0.0:
                row_l.append(row); col_l.append(bx_k + j); val_l.append(v)
        # Slack: +1 * s_k
        row_l.append(row); col_l.append(s_base + k); val_l.append(1.0)
        l_vec[row] = dsafe - Dk   # lower bound
        u_vec[row] = INF          # no upper bound
        row += 1

    # (8d) Control bounds
    for k in range(N):
        bu_k = nx * (N + 1) + nu * k
        row_l.append(row);     col_l.append(bu_k);     val_l.append(1.0)
        row_l.append(row + 1); col_l.append(bu_k + 1); val_l.append(1.0)
        l_vec[row]     = -v_max
        u_vec[row]     =  v_max
        l_vec[row + 1] = -wz_max
        u_vec[row + 1] =  wz_max
        row += nu

    # (8c') Slack lower bound: s_k >= 0
    for k in range(N + 1):
        row_l.append(row); col_l.append(s_base + k); val_l.append(1.0)
        l_vec[row] = 0.0
        u_vec[row] = INF
        row += 1

    A_con = sp.csc_matrix((val_l, (row_l, col_l)), shape=(n_con, nz))

    # --- OSQP solve ---
    prob = osqp.OSQP()
    prob.setup(
        P, q_vec, A_con, l_vec, u_vec,
        verbose=False,
        eps_abs=1e-4, eps_rel=1e-4,
        max_iter=2000,
        polish=False,
        adaptive_rho=True,
    )
    res = prob.solve()

    status = res.info.status
    # OSQP status triage:
    #   solved, solved_inaccurate  -> accept
    #   max_iter_reached           -> accept iff dyn residual ok
    #   primal_infeasible*, dual_infeasible*, non_convex, unsolved -> None
    if status in ('solved', 'solved_inaccurate'):
        pass  # accept
    elif status == 'max_iter_reached':
        z_chk = res.x
        x_chk = z_chk[: nx * (N + 1)].reshape(N + 1, nx)
        u_chk = z_chk[nx * (N + 1): nz_xu].reshape(N, nu)
        max_res = 0.0
        for k in range(N):
            x_next_pred = Aks[k] @ x_chk[k] + Bks[k] @ u_chk[k] + Fks[k]
            step_res = float(np.linalg.norm(x_chk[k + 1] - x_next_pred))
            if step_res > max_res:
                max_res = step_res
        if max_res > 0.02:
            logger.warn(
                f"QP max_iter_reached + dyn residual={max_res:.4f}m > 0.02m; "
                "rejecting")
            return None, None
        logger.warn(
            f"QP max_iter_reached (iter={res.info.iter}) accepted: "
            f"max dyn residual={max_res:.4f}m")
    else:
        logger.warn(f"QP solve failed w/ status {status}; returning None")
        return None, None

    if status == 'solved_inaccurate':
        logger.warn(
            f"QP solved_inaccurate (iter={res.info.iter}, "
            f"obj={res.info.obj_val:.3f}); accepting")

    if TRAJOPT_CONFIG.trajopt.debug:
        logger.info(
            f"QP status: {status}, iter: {res.info.iter}, "
            f"obj: {res.info.obj_val:.3f}, "
            f"time: {res.info.solve_time:.3f}s")

    z = res.x
    x_opt = z[: nx * (N + 1)].reshape(N + 1, nx)
    u_opt = z[nx * (N + 1): nz_xu].reshape(N, nu)
    s_opt = z[nz_xu:]
    # Slack diagnostic: report max obstacle violation when nonzero so we
    # know when the path's hugging walls badly enough to ride on slack.
    s_max = float(s_opt.max()) if s_opt.size else 0.0
    if s_max > 1e-3:
        logger.warn(
            f"obstacle slack: max={s_max:.3f}m (constraint relaxed; "
            f"path hugging walls within dsafe)")
    return x_opt, u_opt


# ---------------------------------------------------------------------------
# SQP loop
# ---------------------------------------------------------------------------

def solve_sqp(
        x_init:     np.ndarray,
        x_ref_traj: np.ndarray,
        x_nom:      np.ndarray,
        u_nom:      np.ndarray,
        world,
        N:          int,
        dt:         float,
        Q:          np.ndarray,
        R_ctrl:     np.ndarray,
        dsafe:      float,
        v_max:      float,
        wz_max:     float,
        n_iters:    int,
        logger,
) -> tuple[np.ndarray, np.ndarray]:
    """SQP loop: linearize dyn + obs at (x_nom, u_nom), solve QP, update nom.
    Cost always tracks x_ref_traj.

    Args:
        x_init      (3,)      delay-comp initial state (hard x0 = x_init)
        x_ref_traj  (N+1, 3)  kin-feasible ref from dummy rollout
        x_nom       (N+1, 3)  warm-start nominal for lin
        u_nom       (N, 2)    warm-start ctrl nominal
        world                 OccupancyGridWorld or None (no-obs if None)
        n_iters               SQP iters
    Returns: (x_opt, u_opt) -- last successful QP solution.
        Inner QP fail => last good if any, else (None, None).
    """
    last_good: tuple[np.ndarray, np.ndarray] | None = None
    converge_thresh = TRAJOPT_CONFIG.trajopt.sqp_converge_tol * np.sqrt(N + 1)

    for _ in range(n_iters):
        prev_x_nom = x_nom

        # Linearize dynamics at each step of the current nominal
        Aks, Bks, Fks = [], [], []
        for k in range(N):
            A, B, F = kinematics_jacobians(x_nom[k], u_nom[k], dt)
            Aks.append(A); Bks.append(B); Fks.append(F)

        # Linearize obstacle constraints at each nominal state
        Cks, Dks = [], []
        for k in range(N + 1):
            if world is not None:
                C, D = obstacle_constraint(world, x_nom[k])
            else:
                # No map yet: disable obstacle constraint (very loose lower bound)
                C = np.zeros(3)
                D = -1e9
            Cks.append(C); Dks.append(float(D))

        x_opt, u_opt = _build_and_solve_qp(
            x_init, x_ref_traj,
            Aks, Bks, Fks,
            Cks, Dks,
            N, Q, R_ctrl, dsafe, v_max, wz_max, logger
        )

        if x_opt is None:
            # Inner QP failed -- fall back to last successful iter if any.
            if last_good is not None:
                return last_good
            return None, None

        last_good = (x_opt, u_opt)
        x_nom, u_nom = x_opt, u_opt

        # Early-exit: avg per-cell change btwn nominals below tol.
        if float(np.linalg.norm(x_nom - prev_x_nom)) < converge_thresh:
            break

    return x_nom, u_nom
