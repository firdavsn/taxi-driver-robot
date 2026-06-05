"""
conftest.py

Test bootstrap for the project/lowlevel/ + project/nodes/ suites. Runs on a
bare laptop with no ROS sourcing:
  - puts package root (src/project) + shared169 pkg dir on sys.path
  - stubs geometry_msgs.msg so the real shared169.planartransform imports
  - stubs rclpy / tf2_ros / nav_msgs / sensor_msgs / std_msgs /
    visualization_msgs / builtin_interfaces so project.nodes.plan imports
    off-Pi (only state-machine + helper methods are under test; subs/pubs
    and TF buffers are never actually exercised).
"""
import sys
import types
from pathlib import Path

import pytest

from factories import RecordingLogger

# ---- sys.path -----------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]          # .../src/project
_SRC          = _PROJECT_ROOT.parent                          # .../src
_SHARED169    = _SRC / "common" / "shared169"                 # holds shared169/ pkg

for _p in (_PROJECT_ROOT, _SHARED169):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)


# ---- msg stubs ----------------------------------------------------------
class _Msg:
    """Generic msg surrogate: any kwargs become attrs (matches genpy gen).

    Lazy-attr access creates a nested _Msg on first read so that real
    production code can do `msg.header.stamp = x` without explicit
    pre-construction (real ROS msgs auto-init nested fields).
    """

    def __init__(self, **kw: object) -> None:
        self.__dict__.update(kw)

    def __getattr__(self, name: str) -> object:
        # Only called when name is NOT in __dict__. Lazy-create + cache.
        if name.startswith('_'):
            raise AttributeError(name)
        val = _Msg()
        object.__setattr__(self, name, val)
        return val


class _Vec3:
    """Numeric Vector3 surrogate: .x/.y/.z default 0.0 (real floats)."""

    def __init__(self, **kw: object) -> None:
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.__dict__.update(kw)


def _install_msg_pkg(pkg_name: str, msg_names: tuple[str, ...]) -> None:
    """Install <pkg_name>.msg with each name in msg_names = class(_Msg)."""
    if f"{pkg_name}.msg" in sys.modules:
        return
    pkg = types.ModuleType(pkg_name)
    msg = types.ModuleType(f"{pkg_name}.msg")
    # Names that hold a list of nested msgs in real ROS -- pre-init to [].
    LIST_FIELDS = {
        "Path": ("poses",),
        "PoseArray": ("poses",),
        "MarkerArray": ("markers",),
        "Float64MultiArray": ("data",),
        "Int32MultiArray": ("data",),
    }
    # Names whose fields are numeric (need real 0.0, not lazy nested _Msg) so
    # production arithmetic (e.g. msg.twist.twist.linear.x) works off-Pi.
    VEC3_FIELDS = ("x", "y", "z")               # Vector3, Point
    NUMERIC_FIELDS = {
        "Vector3": VEC3_FIELDS,
        "Point": VEC3_FIELDS,
        "Pose2D": ("x", "y", "theta"),
    }
    # Names holding nested numeric Vector3 sub-msgs (Twist.linear/.angular).
    VEC3_SUBMSG_FIELDS = {
        "Twist": ("linear", "angular"),
        "Accel": ("linear", "angular"),
    }
    for n in msg_names:
        list_fields = LIST_FIELDS.get(n, ())
        numeric_fields = NUMERIC_FIELDS.get(n, ())
        vec3_submsgs = VEC3_SUBMSG_FIELDS.get(n, ())

        def _make_init(_fields=list_fields, _nums=numeric_fields,
                       _vec3s=vec3_submsgs):
            def __init__(self, **kw):
                for f in _fields:
                    setattr(self, f, [])
                for f in _nums:
                    setattr(self, f, 0.0)
                for f in _vec3s:
                    setattr(self, f, _Vec3())
                self.__dict__.update(kw)
            return __init__
        setattr(msg, n, type(n, (_Msg,), {"__init__": _make_init()}))
    pkg.msg = msg                                             # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg
    sys.modules[f"{pkg_name}.msg"] = msg


def install_msg_stubs() -> None:
    """Install all ROS msg-pkg stubs (idempotent). Re-callable after the
    integration conftest purges sys.modules, so misc collection still resolves
    geometry_msgs et al. regardless of conftest load order."""
    _install_msg_pkg("geometry_msgs",
                     ("Pose", "Point", "Quaternion", "Transform", "Vector3",
                      "Twist", "Pose2D",
                      "PoseArray", "PoseStamped", "PoseWithCovarianceStamped"))
    _install_msg_pkg("nav_msgs", ("OccupancyGrid", "Odometry", "Path"))
    _install_msg_pkg("sensor_msgs", ("LaserScan", "JointState"))
    _install_msg_pkg("std_msgs",
                     ("Bool", "Int64", "String",
                      "Float64MultiArray", "Int32MultiArray",
                      "MultiArrayDimension", "ColorRGBA"))
    _install_msg_pkg("visualization_msgs", ("Marker", "MarkerArray"))
    _install_msg_pkg("builtin_interfaces", ("Time",))
    _install_msg_pkg("game_msgs", ("GameState", "Ride", "TaxiState"))


install_msg_stubs()


def _install_ament_stub() -> None:
    if "ament_index_python" in sys.modules:
        return
    ament = types.ModuleType("ament_index_python")
    pkgs  = types.ModuleType("ament_index_python.packages")
    pkgs.get_package_share_directory = lambda name: f"/tmp/_stub_share/{name}"
    ament.packages = pkgs                                     # type: ignore[attr-defined]
    sys.modules["ament_index_python"] = ament
    sys.modules["ament_index_python.packages"] = pkgs


# ---- rclpy stub ---------------------------------------------------------
def _install_rclpy_stub() -> None:
    if "rclpy" in sys.modules:
        return
    rclpy = types.ModuleType("rclpy")
    cb_grp = types.ModuleType("rclpy.callback_groups")
    execs  = types.ModuleType("rclpy.executors")
    rnode  = types.ModuleType("rclpy.node")
    rtime  = types.ModuleType("rclpy.time")
    rqos   = types.ModuleType("rclpy.qos")

    class _CallbackGroup:
        pass

    class _Node:
        def __init__(self, *a, **k) -> None: ...
        def create_publisher(self, *a, **k): return _Pub()
        def create_subscription(self, *a, **k): return None
        def create_timer(self, *a, **k): return None
        def destroy_node(self) -> None: ...
        def get_logger(self) -> RecordingLogger:
            if not hasattr(self, "_test_logger"):
                self._test_logger = RecordingLogger()
            return self._test_logger
        def get_clock(self):
            class _Clk:
                def now(self_inner):
                    class _T:
                        nanoseconds = 0
                        def to_msg(self_t): return _Msg(sec=0, nanosec=0)
                    return _T()
            return _Clk()

    class _Pub:
        def publish(self, msg) -> None:
            # Tests that care about publish side-effects override the pub
            # attr on the node directly (e.g. with a Mock or list-appender).
            pass

    class _Time:
        def __init__(self, *, nanoseconds: int = 0) -> None:
            self.nanoseconds = int(nanoseconds)
        def to_msg(self): return _Msg(sec=0, nanosec=int(self.nanoseconds))

    class _DurabilityPolicy:
        TRANSIENT_LOCAL = "TRANSIENT_LOCAL"
        VOLATILE = "VOLATILE"

    class _QoSProfile:
        def __init__(self, **k) -> None: self.__dict__.update(k)

    cb_grp.MutuallyExclusiveCallbackGroup = type(
        "MutuallyExclusiveCallbackGroup", (_CallbackGroup,), {})
    cb_grp.ReentrantCallbackGroup = type(
        "ReentrantCallbackGroup", (_CallbackGroup,), {})
    execs.MultiThreadedExecutor = type(
        "MultiThreadedExecutor", (object,),
        {"__init__": lambda self, **k: None,
         "add_node": lambda self, n: None,
         "spin": lambda self: None})
    rnode.Node = _Node
    rtime.Time = _Time
    rqos.QoSProfile = _QoSProfile
    rqos.DurabilityPolicy = _DurabilityPolicy
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.callback_groups = cb_grp                             # type: ignore[attr-defined]
    rclpy.executors = execs                                    # type: ignore[attr-defined]
    rclpy.node = rnode                                         # type: ignore[attr-defined]
    rclpy.time = rtime                                         # type: ignore[attr-defined]
    rclpy.qos = rqos                                           # type: ignore[attr-defined]

    sys.modules["rclpy"] = rclpy
    sys.modules["rclpy.callback_groups"] = cb_grp
    sys.modules["rclpy.executors"] = execs
    sys.modules["rclpy.node"] = rnode
    sys.modules["rclpy.time"] = rtime
    sys.modules["rclpy.qos"] = rqos


def _install_tf2_ros_stub() -> None:
    if "tf2_ros" in sys.modules:
        return
    tf2 = types.ModuleType("tf2_ros")

    class TransformException(Exception):
        pass

    class Buffer:
        def __init__(self, *a, **k) -> None:
            self._fixed: dict = {}
        def lookup_transform(self, target, source, time, *a, **k):
            raise TransformException(f"no tf {source!r} -> {target!r}")

    class TransformListener:
        def __init__(self, *a, **k) -> None: ...

    tf2.TransformException = TransformException
    tf2.Buffer = Buffer
    tf2.TransformListener = TransformListener
    sys.modules["tf2_ros"] = tf2


_install_rclpy_stub()
_install_tf2_ros_stub()
_install_ament_stub()


# ---- shared fixtures ----------------------------------------------------
@pytest.fixture
def logger() -> RecordingLogger:
    return RecordingLogger()
