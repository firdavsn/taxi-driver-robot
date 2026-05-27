"""msg_to_dict.py: ROS msg -> JSON-safe dict; truncates long arrays."""
import math
from typing import Any


_DEFAULT_TRUNC = 256
_KEEP_EDGE = 64


def _resolve_field_names(obj: Any) -> list[str] | None:
    """Return public field-name list for a ROS msg, or None for non-msg."""
    # rclpy-generated msgs expose this dict mapping field_name -> type_str.
    fft = getattr(obj, 'get_fields_and_field_types', None)
    if callable(fft):
        try: return list(fft().keys())
        except Exception: pass
    fft_attr = getattr(obj, '_fields_and_field_types', None)
    if isinstance(fft_attr, dict):
        return list(fft_attr.keys())
    # Fallback: walk __slots__, strip leading underscore if the public
    # attribute resolves. Handles fakes in tests AND raw rclpy msgs.
    slots = getattr(obj, '__slots__', None)
    if slots:
        names = []
        for s in slots:
            pub = s.lstrip('_')
            if pub != s and hasattr(obj, pub):
                names.append(pub)
            elif hasattr(obj, s):
                names.append(s)
        return names if names else None
    return None


def msg_to_dict(obj: Any, max_array_len: int = _DEFAULT_TRUNC) -> Any:
    """ROS msg / dict / list / scalar -> JSON-safe value. Never raises.

    Non-finite floats (NaN, +/-Inf) -> None: Starlette's JSONResponse uses
    allow_nan=False, so an uninitialized covariance / sensor hiccup would
    otherwise 500 every /api/* endpoint that touches the message.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, bytes):
        return repr(obj)
    # numpy fast path
    if hasattr(obj, 'tolist') and not isinstance(obj, (list, tuple)):
        try:
            return msg_to_dict(obj.tolist(), max_array_len)
        except Exception:
            pass
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_array_len:
            return {
                '_truncated': True,
                '_len': len(obj),
                'first': [msg_to_dict(x, max_array_len) for x in obj[:_KEEP_EDGE]],
                'last':  [msg_to_dict(x, max_array_len) for x in obj[-_KEEP_EDGE:]],
            }
        return [msg_to_dict(x, max_array_len) for x in obj]
    if isinstance(obj, dict):
        return {k: msg_to_dict(v, max_array_len) for k, v in obj.items()}
    # ROS msg / arbitrary obj
    field_names = _resolve_field_names(obj)
    if field_names:
        out = {}
        for name in field_names:
            try:
                out[name] = msg_to_dict(getattr(obj, name), max_array_len)
            except Exception as e:
                out[name] = f'<unreadable: {e!r}>'
        return out
    if hasattr(obj, '__dict__') and obj.__dict__:
        return {k: msg_to_dict(v, max_array_len) for k, v in obj.__dict__.items()}
    return repr(obj)
