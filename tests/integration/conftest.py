"""conftest.py for integration tests: purge the parent conftest's stubs.

Pytest loads conftests top-down from rootdir, so by the time this file runs
the parent (`tests/conftest.py`) has already installed stub modules for
rclpy, geometry_msgs, nav_msgs, etc. We forcibly delete those from
`sys.modules` so subsequent `import rclpy` in test files resolves to the
real package (on Pi w/ ROS sourced) or fails ImportError cleanly (off-Pi,
in which case `pytestmark.skipif(not _rclpy_is_real())` skips the tests).
"""
import sys
from pathlib import Path

# --- sys.path -----------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]    # .../src/project
_SRC          = _PROJECT_ROOT.parent
_SHARED169    = _SRC / "common" / "shared169"

for _p in (_PROJECT_ROOT, _SHARED169):
    s = str(_p)
    if s not in sys.path:
        sys.path.insert(0, s)

# --- purge parent's stub modules so real ROS imports take precedence ----
_STUB_PREFIXES = (
    'rclpy', 'geometry_msgs', 'nav_msgs', 'sensor_msgs', 'std_msgs',
    'visualization_msgs', 'builtin_interfaces', 'tf2_ros',
)
for _k in list(sys.modules):
    if _k in _STUB_PREFIXES or any(_k.startswith(p + '.') for p in _STUB_PREFIXES):
        del sys.modules[_k]
