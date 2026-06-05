"""
planartransform.py

Project-local copy of shared169.planartransform.PlanarTransform plus a
vectorized `inParent_batch(pt, xs, ys)` helper.

Why a copy: shared169 is TA-owned (read-only submodule), so the batch
helper lives here. The helper is duck-typed on .px/.py/.sin()/.cos(), so
it works on PlanarTransforms produced by either copy.
"""
from math import pi, sin, cos, atan2

import numpy as np
from geometry_msgs.msg import Pose, Point, Quaternion
from geometry_msgs.msg import Transform, Vector3


class PlanarTransform:
    def __init__(self, px, py, qz, qw):
        self.px = px
        self.py = py
        self.qz = qz
        self.qw = qw

    def inParent(self, x, y):
        (s, c) = (self.sin(), self.cos())
        return (self.px + c * x - s * y,
                self.py + s * x + c * y)

    def inParent_batch(self, xs, ys):
        """Batch inParent: arrays in, arrays out. Same math, vectorized."""
        s, c = self.sin(), self.cos()
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        return (self.px + c * xs - s * ys,
                self.py + s * xs + c * ys)

    def __mul__(self, next):
        (x, y) = self.inParent(next.px, next.py)
        return PlanarTransform(x, y,
                               self.qz * next.qw + self.qw * next.qz,
                               self.qw * next.qw - self.qz * next.qz)

    def inv(self):
        (s, c) = (self.sin(), self.cos())
        return PlanarTransform(-c * self.px - s * self.py,
                               s * self.px - c * self.py,
                               -self.qz, self.qw)

    def scale(self, scale):
        return self.__pow__(scale)

    def __pow__(self, scale):
        if self.qz == 0.0:
            return PlanarTransform(self.px * scale, self.py * scale, 0.0, 1.0)
        theta = self.theta()
        u = 0.5 * (self.qz + sin(theta * (scale - 0.5))) / self.qz
        v = 0.5 * (self.qw - cos(theta * (scale - 0.5))) / self.qz
        return PlanarTransform.basic(self.px * u - self.py * v,
                                     self.py * u + self.px * v,
                                     theta * scale)

    def x(self):
        return self.px

    def y(self):
        return self.py

    def sin(self):
        return 2.0 * self.qz * self.qw

    def cos(self):
        return self.qw ** 2 - self.qz ** 2

    def theta(self):
        return atan2(self.sin(), self.cos())

    def __repr__(self):
        return ("<px:%6.3f, py:%6.3f, qz:%6.3f, qw:%6.3f>"
                % (self.px, self.py, self.qz, self.qw))

    def __str__(self):
        return ("x %6.3fm, y %6.3fm, theta %7.2fdeg"
                % (self.px, self.py, self.theta() * 180.0 / pi))

    def toPose(self):
        return Pose(
            position=Point(x=self.px, y=self.py, z=0.0),
            orientation=Quaternion(x=0.0, y=0.0, z=self.qz, w=self.qw))

    def toTransform(self):
        return Transform(
            translation=Vector3(x=self.px, y=self.py, z=0.0),
            rotation=Quaternion(x=0.0, y=0.0, z=self.qz, w=self.qw))

    @classmethod
    def unity(cls):
        return cls(0.0, 0.0, 0.0, 1.0)

    @classmethod
    def identity(cls):
        return cls(0.0, 0.0, 0.0, 1.0)

    @classmethod
    def basic(cls, x, y, theta):
        return cls(x, y, sin(0.5 * theta), cos(0.5 * theta))

    @classmethod
    def fromPose(cls, pose):
        assert ((abs(pose.orientation.x) < 1e-9) and
                (abs(pose.orientation.y) < 1e-9)), "Pose not planar"
        return cls(pose.position.x, pose.position.y,
                   pose.orientation.z, pose.orientation.w)

    @classmethod
    def fromTransform(cls, transform):
        assert ((abs(transform.rotation.x) < 1e-9) and
                (abs(transform.rotation.y) < 1e-9)), "Transform not planar"
        return cls(transform.translation.x, transform.translation.y,
                   transform.rotation.z, transform.rotation.w)


def inParent_batch(pt, xs, ys):
    """Vectorized inParent for any PlanarTransform (shared169 or local).

    Duck-typed: pt only needs .px, .py, .sin(), .cos(). Returns (Xs, Ys)
    ndarrays of the same shape as the inputs.
    """
    s, c = pt.sin(), pt.cos()
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    return (pt.px + c * xs - s * ys,
            pt.py + s * xs + c * ys)
