"""
build_prm_cache.py

Offline PRM cache builder: yaml -> samples + validated edges -> .npz.
Consumed at runtime by Planner.load_prm_cache.

Usage: ros2 run project build_prm_cache <map.yaml> [--out PATH] [--force] [--seed N]
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

from project.config import PLANNER_CONFIG
from project.lowlevel import prm_cache
from project.lowlevel.planner import Planner, _PrintLogger
from project.lowlevel.world import OccupancyGridWorld


def _default_out(map_yaml: str) -> str:
    """src/project/cache/<stem>.prm.npz, located via the workspace source tree.

    Resolved by walking up from CWD for src/project/ -- NOT rel to __file__,
    which under `ros2 run` is the installed copy => would land in
    install/.../site-packages/cache (a file no node ever reads). Errors if no
    source tree is found; pass --out explicitly in that case.
    """
    stem = os.path.splitext(os.path.basename(map_yaml))[0]
    d = os.getcwd()
    while True:
        src_pkg = os.path.join(d, 'src', 'project')
        if os.path.isdir(src_pkg):
            out = os.path.join(src_pkg, 'cache', f"{stem}.prm.npz")
            break
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(
                "error: cannot locate src/project/ from CWD; run from the "
                "workspace root or pass --out explicitly.")
        d = parent
    # Belt-and-suspenders: never write a default into an install tree.
    if 'site-packages' in out.split(os.sep):
        raise SystemExit(f"error: refusing default output into install: {out}")
    return out


def _resolve_pgm(map_yaml: str) -> str:
    """Yaml -> abs pgm path."""
    import yaml
    with open(map_yaml) as f:
        meta = yaml.safe_load(f)
    img = meta['image']
    if not os.path.isabs(img):
        img = os.path.join(os.path.dirname(map_yaml), img)
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Build PRM cache (.npz) for a map yaml.')
    parser.add_argument('map_yaml', type=str,
                        help='Path to ROS map yaml (image + resolution + origin).')
    parser.add_argument('--out', type=str, default=None,
                        help='Output .npz path (default: src/project/cache/<stem>.prm.npz).')
    parser.add_argument('--force', action='store_true',
                        help='Overwrite an existing .npz at --out.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override cfg.seed for this build only.')
    args = parser.parse_args(argv)

    map_yaml = os.path.abspath(args.map_yaml)
    if not os.path.exists(map_yaml):
        print(f"error: map yaml not found: {map_yaml}", file=sys.stderr)
        return 2
    out_path = os.path.abspath(args.out) if args.out else _default_out(map_yaml)
    if os.path.exists(out_path) and not args.force:
        print(f"error: {out_path} exists (use --force to overwrite)",
              file=sys.stderr)
        return 2

    cfg = PLANNER_CONFIG.planner
    if args.seed is not None:
        cfg = replace(cfg, seed=int(args.seed))
    log = _PrintLogger()

    pgm = _resolve_pgm(map_yaml)
    log.info(f"map yaml:  {map_yaml}")
    log.info(f"map image: {pgm}")
    log.info(f"output:    {out_path}")
    log.info(f"sampler={cfg.sampler_kind!r} N={cfg.prm_n_samples} "
             f"K={cfg.prm_k_neighbors} clearance={cfg.clearance_m:.3f}m "
             f"seed={cfg.seed!r}")

    log.info("building world from yaml ...")
    world = OccupancyGridWorld.from_map_yaml(map_yaml,
                                             clearance_m=cfg.clearance_m)
    log.info(f"world: {world.W}x{world.H} @ {world.res:.4f} m/cell, "
             f"origin=({world.ox:.2f}, {world.oy:.2f}), "
             f"free frac={float(world.free_mask.mean()):.3f}")

    planner = Planner(world, log, cfg)
    log.info("sampling + KNN topology ...")
    planner.build_prm_topology()
    n_samples = len(planner.prm_nodes() or [])
    log.info(f"sampled {n_samples} nodes")
    if n_samples == 0:
        print("error: sampler returned 0 nodes (no free space?)",
              file=sys.stderr)
        return 3

    log.info("validating all KNN candidate edges ...")
    n_free, n_blocked, edges_ij, edge_min_edt, blocked_ij = (
        planner.validate_all_edges())

    nodes = planner.prm_nodes() or []
    import numpy as np
    xs = np.fromiter((p.x for p in nodes), dtype=np.float32, count=n_samples)
    ys = np.fromiter((p.y for p in nodes), dtype=np.float32, count=n_samples)
    thetas = np.fromiter((p.theta for p in nodes),
                         dtype=np.float32, count=n_samples)

    map_sha = prm_cache.sha256_file(pgm)
    meta = prm_cache.cache_meta(
        map_yaml=map_yaml, map_pgm=pgm, map_sha=map_sha, cfg=cfg,
        resolution=world.res, origin_xy=(world.ox, world.oy))
    blob = prm_cache.PRMCacheBlob(
        xs=xs, ys=ys, thetas=thetas,
        edges_ij=edges_ij, edge_min_edt=edge_min_edt,
        knn_blocked_ij=blocked_ij, meta=meta)
    prm_cache.save(out_path, blob)
    size_kb = os.path.getsize(out_path) / 1024.0
    log.info(
        f"DONE  N={n_samples}  E_free={n_free}  E_blocked={n_blocked}  "
        f"file={size_kb:.1f} KB")
    log.info(f"sha256(pgm)={map_sha}")
    log.info(f"wrote {out_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
