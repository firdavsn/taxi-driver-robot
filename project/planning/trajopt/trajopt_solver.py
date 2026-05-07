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

from project.config import TRAJOPT_DEBUG_MODE

import time
prev_t = time.time()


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
    """
    if abs(z) < 1e-8:
        return 0.0
    return (z * np.cos(z) - np.sin(z)) / (z * z)


def robot_kinematics(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Discrete-time unicycle kinematics using unnormalized sinc (Eq. 2).

    Avoids division-by-zero when omega -> 0.

    Args:
        x:  State  [px, py, theta]
        u:  Control [v, omega]
        dt: Timestep [s]
    Returns:
        Next state [px', py', theta']  (shape (3,))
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
    """First-order Taylor linearization of f(x, u) around (x, u).

    Returns:
        Ak: (3, 3) state Jacobian   (Eq. 3)
        Bk: (3, 2) control Jacobian (Eq. 4 + page-3 partials)
        Fk: (3,)   affine offset = f(x,u) - Ak@x - Bk@u
            so that xk+1 = Ak*xk + Bk*uk + Fk  exactly at the linearization point.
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
    """Linearize the EDT distance constraint around nominal state x_bar (Eqs. 6, 7).

    Returns (Ck, Dk) such that  Ck @ x + Dk >= dsafe  is the linearized constraint.
    The gradient is computed via central finite differences over world.res.

    Args:
        world: OccupancyGridWorld (provides dist_at_batch)
        x_bar: (3,) nominal state [px, py, theta]
    """
    px, py = float(x_bar[0]), float(x_bar[1])
    R = world.res

    def _d(ex: float, ey: float) -> float:
        return float(world.dist_at_batch(np.array([px + ex]),
                                         np.array([py + ey]))[0])

    d_c  = _d(0,  0)
    d_xp = _d(R,  0)
    d_xm = _d(-R, 0)
    d_yp = _d(0,  R)
    d_ym = _d(0, -R)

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
        logger = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Assemble and solve the linearized QP via OSQP (Eq. 8).

    Decision variable: z = [x0, x1, ..., xN, u0, ..., u_{N-1}]
    Objective:         minimize  sum_k (1/2 xk'Qxk + qk'xk) + sum_k (1/2 uk'Ruk)
                       where qk = -Q @ x_refs[k]  (tracking cost derivation, Eq. 1a)
    Constraints:
        (8b) Dynamics:  Ak*xk + Bk*uk - x_{k+1} = -Fk  (equality)
        (8c) Obstacle:  Ck @ xk + Dk >= dsafe           (inequality)
        (8d) Control:   -[v_max, wz_max] <= uk <= [v_max, wz_max]
        (8e) IC:        x0 = x_init                     (equality)

    Returns (x_opt (N+1,3), u_opt (N,2)) or (None, None) on solver failure.
    """
    nx, nu = 3, 2
    nz     = nx * (N + 1) + nu * N
    INF    = 1e9

    # --- Objective: P (quadratic) and q (linear) ---
    P = sp.block_diag([Q] * (N + 1) + [R_ctrl] * N, format='csc')

    q_vec = np.zeros(nz)
    for k in range(N + 1):
        q_vec[nx * k: nx * (k + 1)] = -Q @ x_refs[k]

    # --- Constraint matrix A ---
    # Rows: [initial_condition | dynamics | obstacle | control_bounds]
    n_ic   = nx            # 3
    n_dyn  = N * nx        # 3N
    n_obs  = N + 1         # N+1
    n_ctrl = N * nu        # 2N
    n_con  = n_ic + n_dyn + n_obs + n_ctrl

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

    # (8c) Obstacle inequalities: Ck @ xk >= dsafe - Dk
    for k in range(N + 1):
        Ck, Dk = Cks[k], Dks[k]
        bx_k = nx * k
        for j in range(nx):
            v = float(Ck[j])
            if v != 0.0:
                row_l.append(row); col_l.append(bx_k + j); val_l.append(v)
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

    A_con = sp.csc_matrix((val_l, (row_l, col_l)), shape=(n_con, nz))

    # --- OSQP solve ---
    prob = osqp.OSQP()
    prob.setup(
        P, q_vec, A_con, l_vec, u_vec,
        warm_starting=True,
        verbose=False,
        eps_abs=1e-4, eps_rel=1e-4,
        max_iter=2000,
        polish=False,
        adaptive_rho=True,
    )
    res = prob.solve()

    if res.info.status not in ('solved', 'solved_inaccurate'):
        logger.warn(f"QP solve failed with status {res.info.status}; keeping nominal")
        return None, None

    # Print osqp solve info for debugging
    if TRAJOPT_DEBUG_MODE:
        dt = prev_t - time.time()
        prev_t = time.time()
        logger.info(f"QP solve status: {res.info.status}, iter: {res.info.iter}, obj: {res.info.obj_val:.3f}, rho: {res.info.rho}, dt: {dt:.3f}s")

    z = res.x
    x_opt = z[: nx * (N + 1)].reshape(N + 1, nx)
    u_opt = z[nx * (N + 1):].reshape(N, nu)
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
        logger = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential Quadratic Programming loop.

    At each iteration: linearize dynamics and obstacle constraints around
    the current nominal trajectory (x_nom, u_nom), solve the resulting QP,
    then update the nominal with the QP solution. The cost always tracks
    x_ref_traj (fixed reference from dummy-controller rollout).

    Args:
        x_init:     (3,)      delay-compensated initial state (hard constraint x0=x_init)
        x_ref_traj: (N+1, 3)  kinematically feasible reference from dummy rollout
        x_nom:      (N+1, 3)  initial nominal for linearization (warm start)
        u_nom:      (N, 2)    initial control nominal (warm start)
        world:      OccupancyGridWorld or None (obstacle constraints omitted if None)
        n_iters:    number of SQP iterations

    Returns:
        (x_opt (N+1,3), u_opt (N,2)) -- last successful QP solution,
        or (x_nom, u_nom) unchanged if all solves fail.
    """
    for _ in range(n_iters):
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
            N, Q, R_ctrl, dsafe, v_max, wz_max,
        )

        if x_opt is None:
            break  # solver failed; keep current nominal

        x_nom, u_nom = x_opt, u_opt

    return x_nom, u_nom
