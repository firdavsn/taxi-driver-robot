"""
util.py

MarkersCreator: builder for RVIZ visualization_msgs Markers + MarkerArray.

Shapes: POINTS, SPHERE_LIST, LINE_STRIP, LINE_LIST, CUBE, CYLINDER, ARROW.
Each `add_*` method appends a Marker to an internal list; call `build()`
for a MarkerArray, `publish(pub)` to send + clear in one step.
"""
from __future__ import annotations

from math import cos, sin
from typing import Iterable, Sequence

import numpy as np

from builtin_interfaces.msg   import Time as TimeMsg
from geometry_msgs.msg        import Point, Pose, Quaternion, Vector3
from rclpy.time               import Time as RclpyTime
from std_msgs.msg             import ColorRGBA
from visualization_msgs.msg   import Marker, MarkerArray


# ---- Color presets (r, g, b, a) -------------------------------------------
RED          = (1.0, 0.0, 0.0, 1.0)
GREEN        = (0.0, 1.0, 0.0, 1.0)
BLUE         = (0.0, 0.0, 1.0, 1.0)
YELLOW       = (1.0, 0.9, 0.0, 1.0)
ORANGE       = (1.0, 0.5, 0.0, 1.0)
MAGENTA      = (1.0, 0.0, 1.0, 1.0)
WHITE        = (1.0, 1.0, 1.0, 1.0)
TRANSLUCENT  = 0.3          # alpha for fill regions (corridor, dyn obstacles)
SEMI         = 0.6          # alpha for moderate-emphasis overlays


# ---- Type aliases ----------------------------------------------------------

Color    = tuple[float, float, float, float]           # (r, g, b, a)
Pt2or3   = Sequence[float]                             # (x, y) or (x, y, z)
PtsLike  = Iterable[Pt2or3] | np.ndarray | Sequence[Point]
Stamp    = RclpyTime | TimeMsg | None


# ---- Helpers ---------------------------------------------------------------

def _stamp_msg(stamp: Stamp, node) -> TimeMsg:
    """Normalize stamp -> builtin Time msg. None => node.now()."""
    if stamp is None:
        return node.get_clock().now().to_msg()
    if isinstance(stamp, RclpyTime):
        return stamp.to_msg()
    return stamp  # already a TimeMsg


def _to_points(pts: PtsLike) -> list[Point]:
    """Iterable of (x,y[,z]) | Points | Nx{2,3} array -> list[Point]."""
    out: list[Point] = []
    if isinstance(pts, np.ndarray):
        pts = pts.tolist()
    for p in pts:
        if isinstance(p, Point):
            out.append(p)
            continue
        z = float(p[2]) if len(p) > 2 else 0.0
        out.append(Point(x=float(p[0]), y=float(p[1]), z=z))
    return out


def _yaw_quat(theta: float) -> Quaternion:
    """2D yaw -> 3D quaternion (about +z)."""
    return Quaternion(x=0.0, y=0.0,
                      z=float(sin(0.5 * theta)),
                      w=float(cos(0.5 * theta)))


def _rgba(c: Color | ColorRGBA) -> ColorRGBA:
    if isinstance(c, ColorRGBA):
        return c
    return ColorRGBA(r=float(c[0]), g=float(c[1]),
                     b=float(c[2]), a=float(c[3]))


# ---- MarkersCreator --------------------------------------------------------

class MarkersCreator:
    """Builder for a batch of RVIZ Markers tied to one publisher.

    Typical use:
        mc = MarkersCreator(self)
        mc.add_line_strip(pts, ns='path', color=GREEN, width=0.03)
        mc.add_points(pts, ns='path', id=1, color=BLUE, size=0.06)
        mc.publish(self.pubmarker)        # sends MarkerArray + clears buf

    Header fields (ns, id, frame_id, stamp) are explicit kwargs on every
    `add_*`. Shape-specific kwargs (points, pose, size, color) are typed
    rather than stuffed into a generic dict so missing args fail at the
    call site, not inside a dispatcher.
    """

    def __init__(self, node) -> None:
        self.node = node
        self.markers: list[Marker] = []

    # ---- Lifecycle --------------------------------------------------------

    def clear(self) -> None:
        """Drop all buffered markers."""
        self.markers.clear()

    def add(self, marker: Marker) -> Marker:
        """Append a pre-built Marker (e.g. a cached one) to the buffer."""
        self.markers.append(marker)
        return marker

    def build(self) -> MarkerArray:
        """Wrap buffered markers in a MarkerArray (does not clear)."""
        return MarkerArray(markers=list(self.markers))

    def publish(self, pub) -> MarkerArray:
        """Pub buffered markers as MarkerArray, then clear. Returns the arr sent."""
        arr = self.build()
        pub.publish(arr)
        self.clear()
        return arr

    @staticmethod
    def delete_all(frame_id: str = 'map', ns: str = '') -> MarkerArray:
        """One-shot MarkerArray that clears existing markers in RVIZ."""
        m = Marker()
        m.header.frame_id = frame_id
        m.ns = ns
        m.action = Marker.DELETEALL
        return MarkerArray(markers=[m])

    # ---- Shape adders -----------------------------------------------------

    def add_points(self, points: PtsLike, *,
                   ns: str, id: int = 0, frame_id: str = 'map',
                   stamp: Stamp = None,
                   color: Color | ColorRGBA = WHITE,
                   size: float = 0.03) -> Marker:
        """POINTS marker. `size` = pt diameter [m]. scale.x=scale.y honored."""
        m = self._base(Marker.POINTS, ns, id, frame_id, stamp)
        m.scale = Vector3(x=size, y=size, z=size)
        m.color = _rgba(color)
        m.points = _to_points(points)
        return self._push(m)

    def add_sphere_list(self, points: PtsLike, *,
                        ns: str, id: int = 0, frame_id: str = 'map',
                        stamp: Stamp = None,
                        color: Color | ColorRGBA = BLUE,
                        radius: float = 0.04) -> Marker:
        """SPHERE_LIST. `radius` -> scale.x=y=z = diameter."""
        d = 2.0 * radius
        m = self._base(Marker.SPHERE_LIST, ns, id, frame_id, stamp)
        m.scale = Vector3(x=d, y=d, z=d)
        m.color = _rgba(color)
        m.points = _to_points(points)
        return self._push(m)

    def add_line_strip(self, points: PtsLike, *,
                       ns: str, id: int = 0, frame_id: str = 'map',
                       stamp: Stamp = None,
                       color: Color | ColorRGBA = GREEN,
                       width: float = 0.03) -> Marker:
        """LINE_STRIP (polyline). Only scale.x (line width) is honored."""
        m = self._base(Marker.LINE_STRIP, ns, id, frame_id, stamp)
        m.scale = Vector3(x=width, y=0.0, z=0.0)
        m.color = _rgba(color)
        m.points = _to_points(points)
        return self._push(m)

    def add_line_list(self, p1s: PtsLike, p2s: PtsLike, *,
                      ns: str, id: int = 0, frame_id: str = 'map',
                      stamp: Stamp = None,
                      color: Color | ColorRGBA = GREEN,
                      width: float = 0.01) -> Marker:
        """LINE_LIST (disconnected segments). p1s[i]--p2s[i] paired."""
        m = self._base(Marker.LINE_LIST, ns, id, frame_id, stamp)
        m.scale = Vector3(x=width, y=0.0, z=0.0)
        m.color = _rgba(color)
        a, b = _to_points(p1s), _to_points(p2s)
        # Interleave starts/ends as RVIZ expects.
        pts: list[Point] = []
        for s, e in zip(a, b):
            pts.append(s); pts.append(e)
        m.points = pts
        return self._push(m)

    def add_cube(self, x: float, y: float, *,
                 ns: str, id: int = 0, frame_id: str = 'map',
                 stamp: Stamp = None,
                 z: float = 0.0, theta: float = 0.0,
                 size: tuple[float, float, float] = (0.1, 0.1, 0.01),
                 color: Color | ColorRGBA = WHITE) -> Marker:
        """CUBE at (x,y,z) yaw=theta. `size` = (sx, sy, sz) edge lengths [m]."""
        m = self._base(Marker.CUBE, ns, id, frame_id, stamp)
        m.pose = _pose(x, y, z, theta)
        m.scale = Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))
        m.color = _rgba(color)
        return self._push(m)

    def add_cylinder(self, x: float, y: float, *,
                     ns: str, id: int = 0, frame_id: str = 'map',
                     stamp: Stamp = None,
                     z: float = 0.0,
                     size: tuple[float, float, float] = (0.1, 0.1, 0.01),
                     color: Color | ColorRGBA = WHITE) -> Marker:
        """CYLINDER at (x,y,z). size=(dia_x, dia_y, height). dia_x=dia_y => circle."""
        m = self._base(Marker.CYLINDER, ns, id, frame_id, stamp)
        m.pose = _pose(x, y, z, 0.0)
        m.scale = Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))
        m.color = _rgba(color)
        return self._push(m)

    def add_text(self, text: str, x: float, y: float, *,
                 ns: str, id: int = 0, frame_id: str = 'map',
                 stamp: Stamp = None,
                 z: float = 0.0,
                 color: Color | ColorRGBA = WHITE,
                 size: float = 0.18) -> Marker:
        """TEXT_VIEW_FACING at (x,y,z). `size` = text height [m]; only scale.z is honored."""
        m = self._base(Marker.TEXT_VIEW_FACING, ns, id, frame_id, stamp)
        m.pose = _pose(x, y, z, 0.0)
        m.scale = Vector3(x=0.0, y=0.0, z=float(size))
        m.color = _rgba(color)
        m.text = text
        return self._push(m)

    def add_arrow(self, x: float, y: float, theta: float, *,
                  ns: str, id: int = 0, frame_id: str = 'map',
                  stamp: Stamp = None,
                  z: float = 0.0,
                  shaft_len: float = 0.3, shaft_dia: float = 0.05,
                  head_dia: float = 0.05,
                  color: Color | ColorRGBA = GREEN,
                  frame_locked: bool = False) -> Marker:
        """ARROW pose-form: (x,y,z) + yaw theta. scale=(shaft_len, shaft_dia, head_dia)."""
        m = self._base(Marker.ARROW, ns, id, frame_id, stamp)
        m.pose = _pose(x, y, z, theta)
        m.scale = Vector3(x=shaft_len, y=shaft_dia, z=head_dia)
        m.color = _rgba(color)
        m.frame_locked = frame_locked
        return self._push(m)

    # ---- Internals --------------------------------------------------------

    def _base(self, mtype: int, ns: str, id: int,
              frame_id: str, stamp: Stamp) -> Marker:
        m = Marker()
        m.header.stamp    = _stamp_msg(stamp, self.node)
        m.header.frame_id = frame_id
        m.ns     = ns
        m.id     = int(id)
        m.type   = mtype
        m.action = Marker.ADD
        m.pose   = Pose()                       # identity; overridden by adders
        m.pose.orientation.w = 1.0
        return m

    def _push(self, m: Marker) -> Marker:
        self.markers.append(m)
        return m


def _pose(x: float, y: float, z: float, theta: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation = _yaw_quat(theta)
    return p
