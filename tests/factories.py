"""
factories.py

Builders + fakes shared across the lowlevel/ suite. Pure (numpy only) so any
test file can import directly.
"""
from __future__ import annotations

from math import cos, pi, sin

import numpy as np

from project.lowlevel.world import OccupancyGridWorld


# ---- World builders -----------------------------------------------------
def occ_from_ascii(rows: list[str]) -> np.ndarray:
    """ASCII map -> bool occupancy (H, W). '#' = occupied, else free.

    rows[0] is grid row v=0 (y near origin); rows[v][u] -> occ[v, u].
    """
    assert rows, "empty map"
    w = len(rows[0])
    assert all(len(r) == w for r in rows), "ragged map rows"
    return np.array([[c == "#" for c in r] for r in rows], dtype=bool)


def world_from_ascii(rows: list[str], res: float = 0.10,
                     origin: tuple[float, float] = (0.0, 0.0),
                     clearance_m: float | None = None) -> OccupancyGridWorld:
    """OccupancyGridWorld from an ASCII map (see occ_from_ascii).

    clearance_m default = 0.4*res -> only the wall cells themselves block
    (dist=0), adjacent free cells (dist=res) stay free. Pass a larger value
    to inflate walls like a real robot radius.
    """
    occ = occ_from_ascii(rows)
    if clearance_m is None:
        clearance_m = 0.4 * res
    return OccupancyGridWorld.build(occ, res, origin, clearance_m)


def empty_world(h_cells: int = 20, w_cells: int = 20, res: float = 0.10,
                origin: tuple[float, float] = (0.0, 0.0),
                clearance_m: float | None = None) -> OccupancyGridWorld:
    """Walled-border, otherwise-free world of (h_cells x w_cells)."""
    rows = ["#" * w_cells]
    rows += ["#" + "." * (w_cells - 2) + "#" for _ in range(h_cells - 2)]
    rows += ["#" * w_cells]
    return world_from_ascii(rows, res, origin, clearance_m)


# ---- Synthetic geometry -------------------------------------------------
def circle_points(cx: float, cy: float, r: float, n: int,
                  arc: float = 2 * pi, start: float = 0.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """n points sampled on a circle/arc. Returns (xs, ys) world coords [m]."""
    a = start + np.linspace(0.0, arc, n, endpoint=(arc < 2 * pi))
    return cx + r * np.cos(a), cy + r * np.sin(a)


def disk_mask(h: int, w: int, cu: float, cv: float, r_cells: float) -> np.ndarray:
    """Filled-disk bool mask (h, w) centered at grid (cu, cv)."""
    yy, xx = np.ogrid[:h, :w]
    return (xx - cu) ** 2 + (yy - cv) ** 2 <= r_cells ** 2


# ---- Fakes --------------------------------------------------------------
class RecordingLogger:
    """Captures rclpy-style logger calls. .info/.warn/.error/.debug -> lists."""

    def __init__(self) -> None:
        self.info_msgs: list[str] = []
        self.warn_msgs: list[str] = []
        self.error_msgs: list[str] = []
        self.debug_msgs: list[str] = []

    # kwargs absorb rclpy logger extras (e.g. throttle_duration_sec=).
    def info(self, m: str, **_: object) -> None:
        self.info_msgs.append(str(m))

    def warn(self, m: str, **_: object) -> None:
        self.warn_msgs.append(str(m))

    def warning(self, m: str, **_: object) -> None:
        self.warn_msgs.append(str(m))

    def error(self, m: str, **_: object) -> None:
        self.error_msgs.append(str(m))

    def debug(self, m: str, **_: object) -> None:
        self.debug_msgs.append(str(m))

    @property
    def all_msgs(self) -> list[str]:
        return self.info_msgs + self.warn_msgs + self.error_msgs + self.debug_msgs


__all__ = [
    "occ_from_ascii", "world_from_ascii", "empty_world",
    "circle_points", "disk_mask", "RecordingLogger",
    "make_planner_node", "make_goal_msg", "make_status_msg",
]


# ---- ROS-free PlannerNode harness ---------------------------------------
# All helpers below import lazily so existing tests that don't touch
# project.nodes.plan don't pay the stub-install cost.
from types import SimpleNamespace as _NS


def make_goal_msg(x: float = 2.0, y: float = 2.0, theta: float = 0.0,
                  frame: str = 'map') -> object:
    """Build a PoseStamped-shaped msg consumable by PlannerNode._to_map."""
    from math import sin, cos
    return _NS(
        pose=_NS(
            position=_NS(x=float(x), y=float(y), z=0.0),
            orientation=_NS(x=0.0, y=0.0,
                            z=sin(0.5 * theta), w=cos(0.5 * theta))),
        header=_NS(frame_id=frame, stamp=_NS(sec=0, nanosec=0)))


def make_status_msg(state: int, path_id: int) -> object:
    """Build an Int32MultiArray-shaped msg with .data = [state, path_id]."""
    return _NS(data=[int(state), int(path_id)])


def make_planner_node(world=None, *, start_xy=(1.0, 1.0), start_theta=0.0,
                      planner_cfg=None, algorithm='prm',
                      replan_max_attempts: int = 3,
                      scan_count: int = 5,
                      allow_replan: bool = True):
    """PlannerNode wired w/o ROS plumbing (object.__new__ bypass of __init__).

    Real `self.world` + `self.planner` are attached so `_do_replan` actually
    runs against a live Planner. All publishers replaced with recorders so
    `_publish_*` paths can be asserted via `.publish_calls`.

    Returns the PlannerNode instance with extra test attrs:
      .publish_calls -- list of ('full' | 'empty', stamp, [extras...])
      .replan_calls  -- list of int (attempts at time of _do_replan entry)
      ._test_logger  -- the RecordingLogger
    """
    from project.nodes.plan import PlannerNode
    from project.lowlevel.planner import Planner, PlannerConfig
    from project.config import PLANNER_CONFIG
    from shared169.planartransform import PlanarTransform

    w = world if world is not None else empty_world(40, 40, res=0.1)
    cfg = planner_cfg if planner_cfg is not None else PlannerConfig(
        seed=42, prm_n_samples=120, prm_k_neighbors=8, clearance_m=0.05)

    log = RecordingLogger()
    n = object.__new__(PlannerNode)
    # ---- minimal state mirror of PlannerNode.__init__ ----
    n.world = w
    n.planner = Planner(w, log, cfg)
    n.start_pt = PlanarTransform.basic(*start_xy, start_theta)
    n.last_goal_msg = None
    n.map_origin = (float(w.ox), float(w.oy))
    n.map_resolution = float(w.res)
    n._robot_dets: list = []
    n._robot_dets_frame: str = 'map'
    n._replan_attempts: int = 0
    n._responded_blocked_path_id: int = -1
    n._scans_since_last_replan: int = 0
    n._pending_initial_plan: bool = False
    n._pub_path_id: int = 0
    n._status_path_id: int = 0
    n.cfg = cfg
    n.algorithm = algorithm
    n.v_cur = 0.0
    n.w_cur = 0.0
    n._test_logger = log
    n.get_logger = lambda: log                                # type: ignore[method-assign]
    # Stub config overrides: replan_max_attempts, scan_count, allow_replan
    # are read from the global PLANNER_CONFIG; tests that need a different
    # value should monkeypatch PLANNER_CONFIG.replan_max_attempts directly.
    # MPC + tfBuffer: minimal stubs.
    n.mpc = _NS(set_path=lambda *a, **k: None,
                solve=lambda *a, **k: None,
                _warm_invalidations=0)
    import tf2_ros
    n.tfBuffer = tf2_ros.Buffer()
    # ---- publish recorders ----
    n.publish_calls: list[tuple] = []
    def _pub_full(path, gpt, stamp):
        n._pub_path_id += 1
        n.publish_calls.append(('full', stamp, list(path), gpt))
    def _pub_empty(stamp):
        n._pub_path_id += 1
        n.publish_calls.append(('empty', stamp))
    n._publish_and_finalize_path = _pub_full                  # type: ignore[method-assign]
    n._publish_empty_path = _pub_empty                        # type: ignore[method-assign]
    # ---- _do_replan entry recorder (set by test if needed) ----
    n.replan_calls: list[int] = []
    return n
