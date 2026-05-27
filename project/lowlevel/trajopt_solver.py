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

    if TRAJOPT_CONFIG.trajopt.use_sobel_stencil:
        # 9-sample 3x3 stencil; clip OOB neighbors to bounds (graceful degrade).
        # Order: C, E, W, N, S, NE, NW, SE, SW
        xs = np.array([px, px+R, px-R, px,   px,   px+R, px-R, px+R, px-R],
                      dtype=np.float32)
        ys = np.array([py, py,   py,   py+R, py-R, py+R, py+R, py-R, py-R],
                      dtype=np.float32)
        # Pre-clip world coords so dist_at_batch's OOB-zero mask stays False;
        # we want real boundary EDT, not 0.
        xs = np.clip(xs, xmin, xmax)
        ys = np.clip(ys, ymin, ymax)
        d = world.dist_at_batch(xs, ys)
        d_C, d_E, d_W, d_N, d_S, d_NE, d_NW, d_SE, d_SW = (float(v) for v in d)
        gx = (2.0*(d_E - d_W) + (d_NE - d_NW) + (d_SE - d_SW)) / (8.0 * R)
        gy = (2.0*(d_N - d_S) + (d_NW - d_SW) + (d_NE - d_SE)) / (8.0 * R)
        grad = np.array([gx, gy, 0.0])
        Ck = grad
        Dk = d_C - grad @ np.asarray(x_bar, dtype=float)
        return Ck, float(Dk)

    # Cardinal stencil w/ one-sided diff at the bound (Fix 2 fallback path).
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
    # L1 slack = exact-penalty (Kerrigan-Maciejowski); else sub-mm violations
    # ~free, QP grazes walls vs detour.
    q_vec[s_base:] = float(TRAJOPT_CONFIG.trajopt.obstacle_slack_l1_weight)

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
    if s_max > 1e-3:
        logger.warn(
            f"obstacle slack: max={s_max:.3f}m (constraint relaxed; "
            f"path hugging walls within dsafe)")
    return x_opt, u_opt


# ---- Persistent OSQP workspace -------------------------------------------

class QpSolver:
    """Persistent OSQP workspace. Setup once; per-solve Ax/l/u/q update."""
    # Unicycle Ak/Bk/Ck have fixed sparsity -> OSQP keeps factorization
    # across update() calls (vs setup-each-solve).

    def __init__(self, N: int, Q: np.ndarray, R_ctrl: np.ndarray,
                 dsafe: float, v_max: float, wz_max: float,
                 slack_weight: float, slack_l1_weight: float,
                 solve_hz: float, logger: object,
                 dt: float = 0.25,
                 dwz_max_rad_s2: float = 5.0) -> None:
        self.N = N
        self.dsafe = dsafe
        self.v_max = v_max
        self.wz_max = wz_max
        self.slack_l1_weight = slack_l1_weight
        self.log = logger
        self.INF = 1e9
        self._slack_active: bool = False        # edge-tracker for slack warn

        # wz-rate limit: |w[k+1] - w[k]| <= dwz_step, plus anchor |w[0] - w_prev|
        # <= dwz_step. dwz_step = dwz_max_rad_s2 * dt; per-step delta cap.
        self._dwz_step = float(dwz_max_rad_s2) * float(dt)

        self.nx, self.nu, self.ns = 3, 2, 1
        nz_xu = self.nx * (N + 1) + self.nu * N
        self.nz = nz_xu + self.ns * (N + 1)
        self.s_base = nz_xu

        # ---- Row layout ----
        self.n_ic    = self.nx
        self.n_dyn   = N * self.nx
        self.n_obs   = N + 1
        self.n_ctrl  = N * self.nu
        # Rate rows: row 0 = anchor (w[0] - w_prev), rows 1..N-1 = w[k]-w[k-1].
        self.n_rate  = N
        self.n_slack = N + 1
        self.n_con   = (self.n_ic + self.n_dyn + self.n_obs
                        + self.n_ctrl + self.n_rate + self.n_slack)
        self._row_ic    = 0
        self._row_dyn   = self.n_ic
        self._row_obs   = self.n_ic + self.n_dyn
        self._row_ctrl  = self._row_obs + self.n_obs
        self._row_rate  = self._row_ctrl + self.n_ctrl
        self._row_slack = self._row_rate + self.n_rate

        # P: block-diag constants. L2 slack here; L1 lives in q.
        P = sp.block_diag(
            [Q] * (N + 1) + [R_ctrl] * N
            + [slack_weight * sp.eye(N + 1, format='csc')],
            format='csc')

        A_con, l_vec, u_vec, idx = self._build_A_with_placeholders()

        q_vec = np.zeros(self.nz)
        q_vec[self.s_base:] = slack_l1_weight

        self._prob = osqp.OSQP()
        self._prob.setup(
            P, q_vec, A_con, l_vec, u_vec,
            verbose=False,
            eps_abs=1e-4, eps_rel=1e-4,
            max_iter=2000,
            polish=False,
            adaptive_rho=False,                 # deterministic per-tick
            time_limit=0.5 / float(solve_hz),
        )

        # Px never changes after setup; only Ax/l/u/q refilled per solve.
        self._Ax = A_con.data.copy()
        self._l_vec = l_vec.copy()
        self._u_vec = u_vec.copy()
        self._q_vec = q_vec.copy()
        self._idx = idx

    def _build_A_with_placeholders(self) -> tuple:
        """A_con CSC w/ 1.0 placeholders at every always-nonzero (row,col).

        Returns (A_csc, l, u, idx); idx maps each Ak/Bk/Ck cell to .data idx.
        Nonzero patterns (skipped entries are always 0):
          Ak: (0,0), (0,2), (1,1), (1,2), (2,2)
          Bk: (0,0), (0,1), (1,0), (1,1), (2,1)   -- skip (2,0)
          Ck: (0), (1) per obs row                -- skip theta col
        """
        N = self.N
        nx, nu = self.nx, self.nu
        INF = self.INF

        rows, cols, vals = [], [], []
        l_vec = np.full(self.n_con, -INF)
        u_vec = np.full(self.n_con,  INF)

        # Resolve (row, col) -> .data idx after CSC.
        ak_pos = [None] * N
        bk_pos = [None] * N
        ck_pos = [None] * (N + 1)

        # (8e) IC: I on x_0
        for i in range(nx):
            r = self._row_ic + i
            rows.append(r); cols.append(i); vals.append(1.0)

        # (8b) Dyn: Ak | Bk | -I per step
        ak_nz = [(0, 0), (0, 2), (1, 1), (1, 2), (2, 2)]
        bk_nz = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)]
        for k in range(N):
            bx_k  = nx * k
            bx_k1 = nx * (k + 1)
            bu_k  = nx * (N + 1) + nu * k
            r0 = self._row_dyn + nx * k
            ak_entries = []
            for (i, j) in ak_nz:
                rows.append(r0 + i); cols.append(bx_k + j); vals.append(1.0)
                ak_entries.append((r0 + i, bx_k + j))
            ak_pos[k] = ak_entries
            bk_entries = []
            for (i, j) in bk_nz:
                rows.append(r0 + i); cols.append(bu_k + j); vals.append(1.0)
                bk_entries.append((r0 + i, bu_k + j))
            bk_pos[k] = bk_entries
            for i in range(nx):
                rows.append(r0 + i); cols.append(bx_k1 + i); vals.append(-1.0)

        # (8c) Obs: Ck on x_k + slack
        for k in range(N + 1):
            r = self._row_obs + k
            bx_k = nx * k
            ck_entries = []
            for j in (0, 1):
                rows.append(r); cols.append(bx_k + j); vals.append(1.0)
                ck_entries.append((r, bx_k + j))
            ck_pos[k] = ck_entries
            rows.append(r); cols.append(self.s_base + k); vals.append(1.0)
            u_vec[r] = INF

        # (8d) Ctrl bounds: I on u_k
        for k in range(N):
            bu_k = nx * (N + 1) + nu * k
            r = self._row_ctrl + nu * k
            rows.append(r);     cols.append(bu_k);     vals.append(1.0)
            rows.append(r + 1); cols.append(bu_k + 1); vals.append(1.0)
            l_vec[r]     = -self.v_max
            u_vec[r]     =  self.v_max
            l_vec[r + 1] = -self.wz_max
            u_vec[r + 1] =  self.wz_max

        # wz rate: row 0 = anchor on w[0] (bounds updated per solve via w_prev);
        # rows 1..N-1 = w[k] - w[k-1] in +/-dwz_step (constant bounds).
        dwz_step = self._dwz_step
        # Anchor row: +1 on col bu_0+1; bounds set in solve() w/ w_prev.
        bu_0_w = nx * (N + 1) + 1
        rows.append(self._row_rate); cols.append(bu_0_w); vals.append(1.0)
        # Placeholder bounds; overwritten each solve.
        l_vec[self._row_rate] = -self.wz_max
        u_vec[self._row_rate] =  self.wz_max
        for k in range(1, N):
            r = self._row_rate + k
            bu_km1_w = nx * (N + 1) + nu * (k - 1) + 1
            bu_k_w   = nx * (N + 1) + nu *  k      + 1
            rows.append(r); cols.append(bu_k_w);   vals.append( 1.0)
            rows.append(r); cols.append(bu_km1_w); vals.append(-1.0)
            l_vec[r] = -dwz_step
            u_vec[r] =  dwz_step

        # (8c') s_k >= 0
        for k in range(N + 1):
            r = self._row_slack + k
            rows.append(r); cols.append(self.s_base + k); vals.append(1.0)
            l_vec[r] = 0.0
            u_vec[r] = INF

        A_con = sp.csc_matrix((vals, (rows, cols)),
                              shape=(self.n_con, self.nz))

        # (row, col) -> .data index. No dup (row, col) entries.
        rc_to_di: dict[tuple[int, int], int] = {}
        indptr  = A_con.indptr
        indices = A_con.indices
        for col in range(A_con.shape[1]):
            for di in range(indptr[col], indptr[col + 1]):
                rc_to_di[(int(indices[di]), col)] = di

        idx = {
            'Ak': [[rc_to_di[rc] for rc in entries] for entries in ak_pos],
            'Bk': [[rc_to_di[rc] for rc in entries] for entries in bk_pos],
            'Ck': [[rc_to_di[rc] for rc in entries] for entries in ck_pos],
        }
        return A_con, l_vec, u_vec, idx

    def solve(self, x_init: np.ndarray, x_refs: np.ndarray,
              Aks: list, Bks: list, Fks: list,
              Cks: list, Dks: list, Q: np.ndarray,
              w_prev: float = 0.0,
              ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """One QP solve. Updates Ax/l/u/q in place; sparsity fixed.

        w_prev anchors the rate-limit row: |w[0] - w_prev| <= dwz_max*dt.
        """
        N, nx, nu = self.N, self.nx, self.nu
        nz_xu = nx * (N + 1) + nu * N
        ak_nz = ((0, 0), (0, 2), (1, 1), (1, 2), (2, 2))
        bk_nz = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 1))

        for k in range(N):
            Ak, Bk = Aks[k], Bks[k]
            ak_di = self._idx['Ak'][k]
            bk_di = self._idx['Bk'][k]
            for m, (i, j) in enumerate(ak_nz):
                self._Ax[ak_di[m]] = float(Ak[i, j])
            for m, (i, j) in enumerate(bk_nz):
                self._Ax[bk_di[m]] = float(Bk[i, j])
        for k in range(N + 1):
            Ck = Cks[k]
            ck_di = self._idx['Ck'][k]
            self._Ax[ck_di[0]] = float(Ck[0])
            self._Ax[ck_di[1]] = float(Ck[1])

        self._l_vec[self._row_ic: self._row_ic + nx] = x_init
        self._u_vec[self._row_ic: self._row_ic + nx] = x_init
        for k in range(N):
            r = self._row_dyn + nx * k
            self._l_vec[r: r + nx] = -Fks[k]
            self._u_vec[r: r + nx] = -Fks[k]
        for k in range(N + 1):
            self._l_vec[self._row_obs + k] = self.dsafe - float(Dks[k])

        # Anchor row: w[0] in [w_prev - dwz_step, w_prev + dwz_step]. Clamp
        # to abs wz_max so anchor never widens the hard wz bound -- and clamp
        # wp itself, else a corrupt caller (wp > wz_max) yields l > u and OSQP
        # reports infeasible.
        dwz_step = self._dwz_step
        wp = max(-self.wz_max, min(self.wz_max, float(w_prev)))
        anchor_l = max(-self.wz_max, wp - dwz_step)
        anchor_u = min( self.wz_max, wp + dwz_step)
        self._l_vec[self._row_rate] = anchor_l
        self._u_vec[self._row_rate] = anchor_u

        # q: tracking only; slack L1 stays at init.
        self._q_vec[: nx * (N + 1)] = 0.0
        for k in range(N + 1):
            self._q_vec[nx * k: nx * (k + 1)] = -Q @ x_refs[k]

        # Px omitted -- P weights never change after setup.
        self._prob.update(Ax=self._Ax, l=self._l_vec, u=self._u_vec,
                          q=self._q_vec)
        res = self._prob.solve()

        status = res.info.status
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
                self.log.warn(
                    f"QP max-iter + dyn residual={max_res:.4f}m > 0.02m; rejecting")
                return None, None
            self.log.warn(
                f"QP max-iter (iter={res.info.iter}) accepted: "
                f"max dyn residual={max_res:.4f}m")
        elif status == 'run time limit reached':
            self.log.warn(f"QP time-limit; rejecting")
            return None, None
        else:
            self.log.warn(f"QP solve failed w/ status {status}; returning None")
            return None, None

        if status == 'solved inaccurate':
            self.log.warn(
                f"QP solved-inaccurate (iter={res.info.iter}, "
                f"obj={res.info.obj_val:.3f}); accepting")

        if TRAJOPT_CONFIG.trajopt.debug:
            self.log.info(
                f"QP status: {status}, iter: {res.info.iter}, "
                f"obj: {res.info.obj_val:.3f}, "
                f"time: {res.info.solve_time:.3f}s")

        z = res.x
        x_opt = z[: nx * (N + 1)].reshape(N + 1, nx)
        u_opt = z[nx * (N + 1): nz_xu].reshape(N, nu)
        s_opt = z[nz_xu:]
        s_max = float(s_opt.max()) if s_opt.size else 0.0
        # Edge-trigger else SQP inner loop spams ~4 lines/tick @ 10Hz in tight corridors.
        if s_max > 1e-3:
            if not self._slack_active:
                self.log.warn(
                    f"obstacle slack engaged: max={s_max:.3f}m "
                    "(path hugging walls within dsafe)")
                self._slack_active = True
        else:
            if self._slack_active:
                self.log.info("obstacle slack cleared")
                self._slack_active = False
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
        qp_solver:  QpSolver | None = None,
        w_prev:     float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """SQP loop: lin dyn+obs at (x_nom, u_nom), solve QP, update nom.

    Returns last successful QP solution (None,None if all iters fail).
    world=None disables obs constraint. w_prev anchors wz rate-limit row.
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

        if qp_solver is not None:
            x_opt, u_opt = qp_solver.solve(
                x_init, x_ref_traj, Aks, Bks, Fks, Cks, Dks, Q,
                w_prev=w_prev)
        else:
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
