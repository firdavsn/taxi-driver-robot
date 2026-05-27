import sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from project.dashboard.msg_to_dict import msg_to_dict


class FakeStamp:
    def __init__(self, sec, nsec): self.sec, self.nanosec = sec, nsec
    __slots__ = ['sec', 'nanosec']


class FakeHeader:
    __slots__ = ['stamp', 'frame_id']
    def __init__(self, sec=0, nsec=0, frame='odom'):
        self.stamp = FakeStamp(sec, nsec); self.frame_id = frame


class FakeJointState:
    __slots__ = ['header', 'name', 'position', 'velocity', 'effort']
    def __init__(self):
        self.header = FakeHeader(1, 500_000_000)
        self.name = ['lwheel', 'rwheel', 'gyro']
        self.position = [0.1, 0.2, 0.3]; self.velocity = [1.0, 2.0, 3.0]; self.effort = []


def test_basic_jointstate_roundtrip():
    d = msg_to_dict(FakeJointState())
    assert d['name'] == ['lwheel', 'rwheel', 'gyro']
    assert d['position'] == [0.1, 0.2, 0.3]
    assert d['header']['stamp']['sec'] == 1
    assert d['header']['frame_id'] == 'odom'


def test_long_array_truncated():
    class Big:
        __slots__ = ['data']
        def __init__(self): self.data = list(range(10_000))
    d = msg_to_dict(Big(), max_array_len=256)
    assert d['data']['_truncated'] is True
    assert d['data']['_len'] == 10_000
    assert d['data']['first'] == list(range(64))
    assert d['data']['last']  == list(range(10_000 - 64, 10_000))


def test_short_array_passes_through():
    class Small:
        __slots__ = ['data']
        def __init__(self): self.data = [1, 2, 3]
    d = msg_to_dict(Small())
    assert d['data'] == [1, 2, 3]


def test_bytes_field_repr():
    class WithBytes:
        __slots__ = ['blob']
        def __init__(self): self.blob = b'\x00\xff'
    d = msg_to_dict(WithBytes())
    assert isinstance(d['blob'], str)
    assert 'xff' in d['blob']


def test_none_field_kept_as_none():
    class WithNone:
        __slots__ = ['x']
        def __init__(self): self.x = None
    assert msg_to_dict(WithNone()) == {'x': None}


def test_numpy_array_tolist():
    import numpy as np
    class WithNp:
        __slots__ = ['arr']
        def __init__(self): self.arr = np.array([1.0, 2.0, 3.0])
    d = msg_to_dict(WithNp())
    assert d['arr'] == [1.0, 2.0, 3.0]


def test_unknown_object_repr_fallback():
    class Weird: pass
    class Outer:
        __slots__ = ['w']
        def __init__(self): self.w = Weird()
    d = msg_to_dict(Outer())
    assert isinstance(d['w'], str)


# --- rev 1 additions ---

def test_rclpy_style_underscored_slots_yields_public_keys():
    """Real rclpy msgs have __slots__=['_header', '_pose'] + property accessors.
    msg_to_dict must return {'header': ..., 'pose': ...} not {'_header': ...}."""
    class FakeRclpyMsg:
        __slots__ = ['_header', '_pose']
        def __init__(self):
            self._header = FakeHeader(2, 0)
            self._pose   = {'x': 1.0}
        @property
        def header(self): return self._header
        @property
        def pose(self):   return self._pose
    d = msg_to_dict(FakeRclpyMsg())
    assert 'header' in d and '_header' not in d
    assert 'pose' in d   and '_pose'   not in d


def test_fields_and_field_types_preferred_over_slots():
    """When both exist, prefer the dict (matches rclpy generated code)."""
    class FakeRclpyMsg:
        __slots__ = ['_a', '_b', '_legacy_only_in_slots']
        _fields_and_field_types = {'a': 'int32', 'b': 'string'}
        def __init__(self):
            self._a = 1; self._b = 'x'; self._legacy_only_in_slots = 99
        @property
        def a(self): return self._a
        @property
        def b(self): return self._b
    d = msg_to_dict(FakeRclpyMsg())
    assert set(d.keys()) == {'a', 'b'}


def test_empty_list_passes_through():
    class WithEmpty:
        __slots__ = ['xs']
        def __init__(self): self.xs = []
    assert msg_to_dict(WithEmpty()) == {'xs': []}


def test_nested_list_of_msgs_recurses_not_repred():
    """Path.poses = [PoseStamped, ...] must descend, not repr each elt."""
    class Pose:
        __slots__ = ['position']
        def __init__(self, x): self.position = {'x': x}
    class Path:
        __slots__ = ['poses']
        def __init__(self): self.poses = [Pose(1.0), Pose(2.0)]
    d = msg_to_dict(Path())
    assert d['poses'][0]['position']['x'] == 1.0
    assert d['poses'][1]['position']['x'] == 2.0
