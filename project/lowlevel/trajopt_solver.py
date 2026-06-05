"""
trajopt_solver.py

QP/SQP math for MPC: kinematics, jacobians, obstacle lin, OSQP solve.
"""
from math import pi

import numpy as np
import scipy.sparse as sp
import osqp

from project.config import TRAJOPT_CONFIG


# ---- Kinematics ----------------------------------------------------------

def _sinc_unnorm(z: float) -> float:
    """Unnormalized sinc sin(z)/z; np.sinc is normalized so pass z/pi."""
    return float(np.sinc(z / pi))


def _dsinc_unnorm(z: float) -> float:
    """d/dz sin(z)/z = (z*cos(z)-sin(z))/z^2. Taylor for |z|<1e-3 (cancellation)."""
    if abs(z) < 1e-3:
        z2 = z * z
        return -z / 3.0 + z * z2 / 30.0
    return (z * np.cos(z) - np.sin(z)) / (z * z)


def robot_kinematics(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Discrete-time unicycle (Eq. 2). x=[px,py,th]; u=[v,w]."""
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


# ---- Jacobians -----------------------------------------------------------

def kinematics_jacobians(
        x: np.ndarray, u: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1st-order Taylor lin -> (Ak (3,3), Bk (3,2), Fk (3,))."""
    # xk+1 = Ak*xk + Bk*uk + Fk at lin pt. Fk = f - Ak@x - Bk@u.
    th        = float(x[2])
    v, w      = float(u[0]), float(u[1])
    half_dth  = 0.5 * w * dt
    mid_th    = th + half_dth
    s         = _sinc_unnorm(half_dth)
    ds        = _dsinc_unnorm(half_dth)
    d         = v * dt
    cs        = np.cos(mid_th)
    sn        = np.sin(mid_th)

    Ak = np.array([
        [1.0,  0.0,  -d * sn * s],
        [0.0,  1.0,   d * cs * s],
        [0.0,  0.0,   1.0],
    ])

    dfx_dv = dt * cs * s
    dfy_dv = dt * sn * s
    # Product rule d/dw [v*dt * cos(mid_th) * sinc(half_dth)]; mid_th and
    # half_dth each differentiate to dt/2.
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


# ---- Obstacle constraint -------------------------------------------------

def obstacle_constraint(
        world, x_bar: np.ndarray
) -> tuple[np.ndarray, float]:
    """Lin EDT dist constraint at x_bar -> (Ck, Dk); Ck@x + Dk >= dsafe."""
    px, py = float(x_bar[0]), float(x_bar[1])
    R = world.res
    xmin, xmax, ymin, ymax = world.bounds()

    if not (xmin <= px <= xmax and ymin <= py <= ymax):
        return np.zeros(3), 1e9       # bot center literally off map

    # Cardinal 5-sample central diff; one-sided at the bound.
    xp_ok = (px + R) <= xmax
    xm_ok = (px - R) >= xmin
    yp_ok = (py + R) <= ymax
    ym_ok = (py - R) >= ymin

    xs = np.array([px, px + R, px - R, px,     px    ], dtype=np.float32)
    ys = np.array([py, py,     py,     py + R, py - R], dtype=np.float32)
    d_arr = world.dist_at_batch(xs, ys)
    d_c, d_xp, d_xm, d_yp, d_ym = (float(v) for v in d_arr)

    if   xp_ok and xm_ok: gx = (d_xp - d_xm) / (2.0 * R)
    elif xp_ok:           gx = (d_xp - d_c) / R
    elif xm_ok:           gx = (d_c - d_xm) / R
    else:                 gx = 0.0
    if   yp_ok and ym_ok: gy = (d_yp - d_ym) / (2.0 * R)
    elif yp_ok:           gy = (d_yp - d_c) / R
    elif ym_ok:           gy = (d_c - d_ym) / R
    else:                 gy = 0.0

    grad = np.array([gx, gy, 0.0])
    Ck = grad
    Dk = d_c - grad @ np.asarray(x_bar, dtype=float)
    return Ck, float(Dk)


# ---- QP assembly + solve -------------------------------------------------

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

    z = [x0..xN, u0..u_{N-1}, s0..sN]
    (8b) dyn eq; (8c) Ck@xk + Dk + sk >= dsafe (soft); (8c') sk>=0;
    (8d) ctrl bounds; (8e) x0 = x_init.

    Soft (8c) avoids OSQP infeas when x_nom strays past walls; SQP iters
    drive it back inside dsafe.
    """
    nx, nu, ns = 3, 2, 1
    nz_xu  = nx * (N + 1) + nu * N
    nz     = nz_xu + ns * (N + 1)
    s_base = nz_xu                      # col offset of slack vars
    INF    = 1e9
    slack_weight = float(TRAJOPT_CONFIG.trajopt.obstacle_slack_weight)

    P = sp.block_diag(
        [Q] * (N + 1) + [R_ctrl] * N
        + [slack_weight * sp.eye(N + 1, format='csc')],
        format='csc')

    q_vec = np.zeros(nz)
    for k in range(N + 1):
        q_vec[nx * k: nx * (k + 1)] = -Q @ x_refs[k]

    # Rows: [IC | dyn | obs (w/ slack) | ctrl bounds | slack>=0]
    n_ic    = nx
    n_dyn   = N * nx
    n_obs   = N + 1
    n_ctrl  = N * nu
    n_slack = N + 1
    n_con   = n_ic + n_dyn + n_obs + n_ctrl + n_slack

    row_l, col_l, val_l = [], [], []
    l_vec = np.full(n_con, -INF)
    u_vec = np.full(n_con,  INF)
    row = 0

    # (8e) IC: x0 = x_init
    for i in range(nx):
        row_l.append(row + i); col_l.append(i); val_l.append(1.0)
    l_vec[row: row + nx] = x_init
    u_vec[row: row + nx] = x_init
    row += nx

    # (8b) Dyn eq: Ak*xk + Bk*uk - x_{k+1} = -Fk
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

    # (8c) Soft obstacle: Ck@xk + s_k >= dsafe - Dk
    for k in range(N + 1):
        Ck, Dk = Cks[k], Dks[k]
        bx_k = nx * k
        for j in range(nx):
            v = float(Ck[j])
            if v != 0.0:
                row_l.append(row); col_l.append(bx_k + j); val_l.append(v)
        row_l.append(row); col_l.append(s_base + k); val_l.append(1.0)
        l_vec[row] = dsafe - Dk
        u_vec[row] = INF
        row += 1

    # (8d) Ctrl bounds
    for k in range(N):
        bu_k = nx * (N + 1) + nu * k
        row_l.append(row);     col_l.append(bu_k);     val_l.append(1.0)
        row_l.append(row + 1); col_l.append(bu_k + 1); val_l.append(1.0)
        l_vec[row]     = -v_max
        u_vec[row]     =  v_max
        l_vec[row + 1] = -wz_max
        u_vec[row + 1] =  wz_max
        row += nu

    # (8c') s_k >= 0
    for k in range(N + 1):
        row_l.append(row); col_l.append(s_base + k); val_l.append(1.0)
        l_vec[row] = 0.0
        u_vec[row] = INF
        row += 1

    A_con = sp.csc_matrix((val_l, (row_l, col_l)), shape=(n_con, nz))

    prob = osqp.OSQP()
    prob.setup(
        P, q_vec, A_con, l_vec, u_vec,
        verbose=False,
        eps_abs=1e-4, eps_rel=1e-4,
        max_iter=2000,
        polish=False,
        adaptive_rho=True,
        time_limit=0.5 / float(TRAJOPT_CONFIG.trajopt.solve_hz),   # half-tick
    )
    res = prob.solve()

    status = res.info.status
    # OSQP 1.x status strings (note spaces, not underscores).
    if status in ('solved', 'solved inaccurate'):
        pass
    elif status == 'maximum iterations reached':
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
                f"QP max-iter + dyn residual={max_res:.4f}m > 0.02m; rejecting")
            return None, None
        logger.warn(
            f"QP max-iter (iter={res.info.iter}) accepted: "
            f"max dyn residual={max_res:.4f}m")
    elif status == 'run time limit reached':
        logger.warn(f"QP time-limit; rejecting")
        return None, None
    else:
        logger.warn(f"QP solve failed w/ status {status}; returning None")
        return None, None

    if status == 'solved inaccurate':
        logger.warn(
            f"QP solved-inaccurate (iter={res.info.iter}, "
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
    # Diagnostic: report when path hugs walls badly enough to ride on slack.
    s_max = float(s_opt.max()) if s_opt.size else 0.0
    # if s_max > 1e-3:
    #     logger.warn(
    #         f"obstacle slack: max={s_max:.3f}m (constraint relaxed; "
            # f"path hugging walls within dsafe)")
    return x_opt, u_opt

# ---- SQP loop ------------------------------------------------------------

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
    """SQP loop: lin dyn+obs at (x_nom, u_nom), solve QP, update nom.

    Returns last successful QP solution (None,None if all iters fail).
    world=None disables obs constraint.
    """
    last_good: tuple[np.ndarray, np.ndarray] | None = None
    converge_thresh = TRAJOPT_CONFIG.trajopt.sqp_converge_tol * np.sqrt(N + 1)

    for _ in range(n_iters):
        prev_x_nom = x_nom

        Aks, Bks, Fks = [], [], []
        for k in range(N):
            A, B, F = kinematics_jacobians(x_nom[k], u_nom[k], dt)
            Aks.append(A); Bks.append(B); Fks.append(F)

        Cks, Dks = [], []
        for k in range(N + 1):
            if world is not None:
                C, D = obstacle_constraint(world, x_nom[k])
            else:
                # Disable obs row. D large +ve so lower bound = dsafe - D
                # stays well below; -ve D blows past +INF -> OSQP rejects.
                C = np.zeros(3)
                D = 1e9
            Cks.append(C); Dks.append(float(D))

        x_opt, u_opt = _build_and_solve_qp(
            x_init, x_ref_traj,
            Aks, Bks, Fks,
            Cks, Dks,
            N, Q, R_ctrl, dsafe, v_max, wz_max, logger
        )

        if x_opt is None:
            if last_good is not None:
                return last_good
            return None, None

        last_good = (x_opt, u_opt)
        x_nom, u_nom = x_opt, u_opt

        if float(np.linalg.norm(x_nom - prev_x_nom)) < converge_thresh:
            break

    return x_nom, u_nom
