"""
prm_cache.py

PRM cache .npz I/O + hashing. Pure lib; no ROS, no Planner imports.
Load refuses on schema/map/param mismatch -> rebuild required.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np


SCHEMA_VERSION = 3      # +sampler_offaxis_frac; FPS medial sampler => rebuild v1..v6

# Param fields snapshot'd into meta + compared exactly on load.
# Anything affecting roadmap geometry or edge validity belongs here.
HASH_PARAM_FIELDS = (
    'clearance_m',
    'sampler_kind',
    'prm_n_samples',
    'prm_k_neighbors',
    'connect_step',
    'sampler_noise_m',
    'sampler_bias_exponent',
    'sampler_offaxis_frac',
    'alley_dense_sampling',
    'alley_density_radius_m',
    'alley_density_thresh',
    'alley_extra_samples',
    'alley_jitter_m',
    'check_arrival_corridor',
    'corridor_halfwidth_m',
    'corridor_stop_dist_m',
    'corridor_shape',
    'corridor_waist_halfwidth_m',
    'corridor_outer_halfwidth_m',
    'seed',
    'interior_max_component_cells',
)


class PRMCacheMismatchError(RuntimeError):
    """Cache header doesn't match current map / config / schema."""


@dataclass
class PRMCacheBlob:
    xs: np.ndarray              # float32 [N]
    ys: np.ndarray              # float32 [N]
    thetas: np.ndarray          # float32 [N]
    edges_ij: np.ndarray        # int32 [E, 2], i<j -- validated free
    edge_min_edt: np.ndarray    # float32 [E]
    knn_blocked_ij: np.ndarray  # int32 [B, 2], i<j -- KNN candidates rejected
    meta: dict[str, Any]


def sha256_file(path: str) -> str:
    """SHA-256 hex of raw file bytes."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_and_hash_pgm(map_yaml: str) -> tuple[str, str]:
    """Resolve pgm from yaml 'image' (rel->abs vs yaml dir); return (abs_pgm, sha256)."""
    import yaml as _yaml
    with open(map_yaml) as f:
        img = _yaml.safe_load(f)['image']
    if not os.path.isabs(img):
        img = os.path.join(os.path.dirname(map_yaml), img)
    return img, sha256_file(img)


def cache_meta(map_yaml: str, map_pgm: str, map_sha: str, cfg: Any,
               resolution: float, origin_xy: tuple[float, float]
               ) -> dict[str, Any]:
    """Snapshot params + identifiers; consumed by save + load (validation)."""
    out: dict[str, Any] = {
        'schema_version':  SCHEMA_VERSION,
        'map_sha256':      map_sha,
        'map_yaml_path':   os.fspath(map_yaml),
        'map_pgm_path':    os.fspath(map_pgm),
        'resolution_m':    float(resolution),
        'origin_xy':       [float(origin_xy[0]), float(origin_xy[1])],
        'created_utc':     datetime.now(timezone.utc).isoformat(),
        'occupancy_mode':  'perimeter_only',  # breadcrumb: schema_version gates v1; documents build mode for future modes
    }
    for field in HASH_PARAM_FIELDS:
        out[field] = _coerce(getattr(cfg, field))
    return out


def _coerce(v: Any) -> Any:
    """Coerce to JSON/npz-safe + comparable scalar."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, np.generic):
        return v.item()
    return v


def save(path: str, blob: PRMCacheBlob) -> None:
    """Atomic .npz write (tmp + rename). Creates parent dir."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    np.savez_compressed(
        tmp,
        xs=blob.xs.astype(np.float32),
        ys=blob.ys.astype(np.float32),
        thetas=blob.thetas.astype(np.float32),
        edges_ij=blob.edges_ij.astype(np.int32),
        edge_min_edt=blob.edge_min_edt.astype(np.float32),
        knn_blocked_ij=blob.knn_blocked_ij.astype(np.int32),
        # 0-d object array carrying the header dict.
        meta=np.array(blob.meta, dtype=object),
    )
    # np.savez_compressed appends .npz iff missing; honor that.
    if not tmp.endswith('.npz') and os.path.exists(tmp + '.npz'):
        tmp = tmp + '.npz'
    os.replace(tmp, path)


def load(path: str, expected_cfg: Any, map_yaml: str) -> PRMCacheBlob:
    """Read .npz; raise PRMCacheMismatchError on schema/map/param mismatch.

    map_yaml: current path; its .pgm is re-hashed vs cache's map_sha256.
    """
    if not os.path.exists(path):
        raise PRMCacheMismatchError(f"cache not found: {path}")
    with np.load(path, allow_pickle=True) as f:
        meta = f['meta'].item()
        blob = PRMCacheBlob(
            xs=np.asarray(f['xs']),
            ys=np.asarray(f['ys']),
            thetas=np.asarray(f['thetas']),
            edges_ij=np.asarray(f['edges_ij']),
            edge_min_edt=np.asarray(f['edge_min_edt']),
            knn_blocked_ij=np.asarray(f['knn_blocked_ij']),
            meta=meta,
        )
    _check_compat(blob.meta, expected_cfg, map_yaml)
    return blob


def _check_compat(meta: dict[str, Any], cfg: Any, map_yaml: str) -> None:
    """Raise PRMCacheMismatchError w/ diff on any disagreement."""
    diffs: list[str] = []
    if int(meta.get('schema_version', -1)) != SCHEMA_VERSION:
        diffs.append(f"schema_version: cache={meta.get('schema_version')!r} "
                     f"vs code={SCHEMA_VERSION}")
    # Re-resolve current pgm path from current yaml; hash it.
    img, cur_sha = resolve_and_hash_pgm(map_yaml)
    if cur_sha != meta.get('map_sha256'):
        diffs.append(f"map_sha256: cache={meta.get('map_sha256')!r} "
                     f"vs current={cur_sha!r} (map {img!r} changed?)")
    for field in HASH_PARAM_FIELDS:
        want = _coerce(getattr(cfg, field))
        got = meta.get(field, '<missing>')
        if want != got:
            diffs.append(f"{field}: cache={got!r} vs cfg={want!r}")
    if diffs:
        raise PRMCacheMismatchError(
            "PRM cache header mismatch:\n  - " + "\n  - ".join(diffs))
