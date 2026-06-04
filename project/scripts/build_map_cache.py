"""
build_map_cache.py

Offline map-cache builder: yaml -> perimeter-only PRM (.prm.npz) +
interior-box mask (.interior.npz + .interior.png).

Usage:
    ros2 run project build_map_cache <map.yaml> [--out PATH] [--force]
        [--allow-ambiguous] [--seed N]

Outputs (given --out foo.prm.npz):
    foo.prm.npz       -- PRM roadmap (perimeter-only occupancy)
    foo.interior.npz  -- interior box mask + map metadata
    foo.interior.png  -- RGB overlay for human review (north-up)
    foo.graph.png     -- sampled PRM nodes + free edges over map (north-up)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

from project.config import PLANNER_CONFIG
from project.lowlevel import prm_cache
from project.lowlevel.planner import Planner, _PrintLogger
from project.lowlevel.world import OccupancyGridWorld

_log = logging.getLogger(__name__)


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


def classify_interior(walls_only: np.ndarray, max_cells: int
                      ) -> tuple[np.ndarray, list[int]]:
    """Connected-component classifier: mask of movable interior walls + ambiguous areas.

    8-connected labeling; components with area < max_cells are interior (boxes).
    Components within ±20% of max_cells are ambiguous (WARN logged + area collected).

    Args:
        walls_only -- walls-only occupancy (p>=oth, no unknown band), row0=bottom.
        max_cells  -- area threshold; components strictly below this = interior.
    Returns:
        (mask, ambiguous) -- bool mask (True = interior cell) + ambiguous areas [cells].
    """
    lbl, n = label(walls_only, structure=np.ones((3, 3), dtype=bool))
    interior = np.zeros_like(walls_only, dtype=bool)
    ambiguous: list[int] = []
    ambig_lo = int(max_cells * 0.80)
    ambig_hi = int(max_cells * 1.20)
    for comp in range(1, n + 1):
        area = int((lbl == comp).sum())
        if ambig_lo <= area <= ambig_hi and area != max_cells:  # area==max_cells is the hard boundary, not ambiguous
            ambiguous.append(area)
            _log.warning(
                f"classify_interior: component {comp} area={area} is within "
                f"±20% of max_cells={max_cells} -- ambiguous; review .interior.png")
        if area < max_cells:
            interior |= (lbl == comp)
    return interior, ambiguous


def medial_axis(free: np.ndarray) -> np.ndarray:
    """EDT-ridge medial axis of free space (no skimage dep).

    A free cell sits on the axis when an adjacent free cell's nearest-obstacle
    feature jumps to a different boundary arc -- i.e. the cell is ~equidistant
    from >=2 boundary points (the medial-axis definition). This is the ridge
    the MedialAxisSampler biases toward.

    Args:    free -- bool navigable mask (True=free), row0=bottom.
    Returns: bool mask, same shape; True = on medial axis.
    """
    _, inds = distance_transform_edt(free, return_indices=True)
    fy, fx = inds.astype(np.int32)
    axis = np.zeros(free.shape, dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):        # 4 unique adjacencies
        sfy = np.roll(fy, (-dy, -dx), axis=(0, 1))
        sfx = np.roll(fx, (-dy, -dx), axis=(0, 1))
        gap = np.hypot((fy - sfy).astype(np.float64), (fx - sfx).astype(np.float64))
        both = free & np.roll(free, (-dy, -dx), axis=(0, 1))
        axis |= both & (gap > 2.0)                          # >sqrt2 px => features on opposite walls
    return axis


def _derive_stem(out: str) -> str:
    """Stem path from .prm.npz output path."""
    if out.endswith('.prm.npz'):
        return out[:-len('.prm.npz')]
    return os.path.splitext(out)[0]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')  # surfaces classify_interior WARNs (tool otherwise uses _PrintLogger)
    parser = argparse.ArgumentParser(
        description='Build map cache (.prm.npz + .interior.npz) for a map yaml.')
    parser.add_argument('map_yaml', type=str,
                        help='Path to ROS map yaml (image + resolution + origin).')
    parser.add_argument('--out', type=str, default=None,
                        help='Output .prm.npz path (default: src/project/cache/<stem>.prm.npz).')
    parser.add_argument('--force', action='store_true',
                        help='Overwrite existing output files.')
    parser.add_argument('--allow-ambiguous', action='store_true',
                        help='accept components within ±20%% of the cutoff (else hard-fail)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override cfg.seed for this build only.')
    args = parser.parse_args(argv)

    map_yaml = os.path.abspath(args.map_yaml)
    if not os.path.exists(map_yaml):
        print(f"error: map yaml not found: {map_yaml}", file=sys.stderr)
        return 2
    out_path = os.path.abspath(args.out) if args.out else _default_out(map_yaml)
    stem = _derive_stem(out_path)
    interior_npz = stem + '.interior.npz'
    interior_png = stem + '.interior.png'
    graph_png = stem + '.graph.png'

    outputs = [out_path, interior_npz, interior_png, graph_png]
    existing = [p for p in outputs if os.path.exists(p)]
    if existing and not args.force:
        print(f"error: refusing to overwrite {existing} (use --force)", file=sys.stderr)
        return 2

    # Assert output name matches what the runtime expects.
    expected_mask_name = PLANNER_CONFIG.planner.interior_mask_path
    actual_mask_name = os.path.basename(interior_npz)
    assert actual_mask_name == expected_mask_name, (
        f"interior mask name mismatch: tool would emit {actual_mask_name!r} "
        f"but PLANNER_CONFIG.planner.interior_mask_path={expected_mask_name!r}; "
        f"update --out or the config.")

    cfg = PLANNER_CONFIG.planner
    if args.seed is not None:
        cfg = replace(cfg, seed=int(args.seed))
    plog = _PrintLogger()

    pgm = _resolve_pgm(map_yaml)
    plog.info(f"map yaml:  {map_yaml}")
    plog.info(f"map image: {pgm}")
    plog.info(f"output:    {out_path}")
    plog.info(f"interior:  {interior_npz}")
    plog.info(f"sampler={cfg.sampler_kind!r} N={cfg.prm_n_samples} "
              f"K={cfg.prm_k_neighbors} clearance={cfg.clearance_m:.3f}m "
              f"seed={cfg.seed!r} max_component={cfg.interior_max_component_cells}")

    plog.info("loading occupancy from yaml ...")
    full_occupied, res, origin = OccupancyGridWorld.load_occupancy_from_yaml(
        map_yaml, walls_only=False)
    walls_only_occ, _, _ = OccupancyGridWorld.load_occupancy_from_yaml(
        map_yaml, walls_only=True)

    plog.info("classifying interior components ...")
    interior_mask, ambiguous = classify_interior(
        walls_only_occ, cfg.interior_max_component_cells)
    n_interior = int(interior_mask.sum())
    plog.info(f"interior cells: {n_interior} / {int(walls_only_occ.sum())} walls-only")

    if ambiguous and not args.allow_ambiguous:
        print(f"error: ambiguous component(s) {ambiguous} within ±20% of cutoff "
              f"{cfg.interior_max_component_cells}; rerun with --allow-ambiguous",
              file=sys.stderr)
        return 2

    # Interior must be a subset of full occupancy (no free cell is interior).
    assert not (interior_mask & ~full_occupied).any(), (
        "BUG: interior_mask contains cells not in full_occupied; "
        "check occupancy thresholds.")

    perimeter = full_occupied & ~interior_mask

    plog.info("building world from perimeter-only occupancy ...")
    world = OccupancyGridWorld.build(
        occupied=perimeter,
        resolution=res,
        origin_xy=origin,
        clearance_m=cfg.clearance_m,
        commit_threshold=PLANNER_CONFIG.obstacle.logodds_threshold,
    )
    plog.info(f"world: {world.W}x{world.H} @ {world.res:.4f} m/cell, "
              f"origin=({world.ox:.2f}, {world.oy:.2f}), "
              f"free frac={float(world.free_mask.mean()):.3f}")

    planner = Planner(world, plog, cfg)
    plog.info("sampling + KNN topology ...")
    planner.build_prm_topology()
    n_samples = len(planner.prm_nodes() or [])
    plog.info(f"sampled {n_samples} nodes")
    if n_samples == 0:
        print("error: sampler returned 0 nodes (no free space?)", file=sys.stderr)
        return 3

    plog.info("validating all KNN candidate edges ...")
    n_free, n_blocked, edges_ij, edge_min_edt, blocked_ij = planner.validate_all_edges()

    nodes = planner.prm_nodes() or []
    xs = np.fromiter((p.x for p in nodes), dtype=np.float32, count=n_samples)
    ys = np.fromiter((p.y for p in nodes), dtype=np.float32, count=n_samples)
    thetas = np.fromiter((p.theta for p in nodes), dtype=np.float32, count=n_samples)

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
    plog.info(f"DONE  N={n_samples}  E_free={n_free}  E_blocked={n_blocked}  "
              f"file={size_kb:.1f} KB")

    # ---- Write .interior.npz -----------------------------------------------
    plog.info(f"writing {interior_npz} ...")
    os.makedirs(os.path.dirname(os.path.abspath(interior_npz)), exist_ok=True)
    np.savez_compressed(
        interior_npz,
        interior_mask=interior_mask,
        map_sha256=np.array(map_sha),
        resolution_m=np.float32(res),
        origin_xy=np.array(list(origin), dtype=np.float64),
        shape=np.array(interior_mask.shape, dtype=np.int64),
        occupancy_mode=np.array('perimeter_only'),
        component_cutoff=np.int64(cfg.interior_max_component_cells),
    )

    # ---- Write .interior.png (north-up overlay) ----------------------------
    plog.info(f"writing {interior_png} ...")
    H, W = full_occupied.shape
    rgb = np.full((H, W, 3), 255, dtype=np.uint8)          # free = white
    rgb[perimeter] = (160, 160, 160)                        # trusted perimeter = gray
    rgb[interior_mask] = (220, 40, 40)                      # interior boxes = red
    # Masks are row0=bottom; flip so PNG is north-up.
    Image.fromarray(np.flipud(rgb)).save(interior_png)

    # ---- Write .graph.png (sampled nodes + free edges over map) ------------
    plog.info(f"writing {graph_png} ...")
    import matplotlib
    matplotlib.use('Agg')                                   # headless under `ros2 run`
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    extent = (world.ox, world.ox + W * world.res,           # world meters; origin='lower' => north-up
              world.oy, world.oy + H * world.res)
    fig_w = min(30.0, max(8.0, W / 50.0))                   # ~2x prior size, clamped sane
    fig_h = fig_w * H / W
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    ax.imshow(rgb, origin='lower', extent=extent, interpolation='nearest', zorder=0)
    title = f"PRM nodes N={n_samples}  free edges={n_free}"
    if cfg.sampler_kind == 'medial_axis':                   # overlay the actual axis the sampler targets
        axis_mask = medial_axis(world.free_mask)
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[axis_mask] = (20, 160, 40, 255)                # medial axis = green
        ax.imshow(rgba, origin='lower', extent=extent, interpolation='nearest', zorder=1)
        title += f"  medial-axis cells={int(axis_mask.sum())}"
    if len(edges_ij):                                       # free edges as thin blue segments
        segs = np.stack([np.column_stack((xs[edges_ij[:, 0]], ys[edges_ij[:, 0]])),
                         np.column_stack((xs[edges_ij[:, 1]], ys[edges_ij[:, 1]]))], axis=1)
        ax.add_collection(LineCollection(segs, colors=(0.10, 0.45, 0.90),
                                         linewidths=0.4, alpha=0.6, zorder=2))
    ax.scatter(xs, ys, s=3.0, c='#0a2e6e', marker='o', linewidths=0, zorder=3)   # sampled nodes
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('x [m]', fontsize=7)
    ax.set_ylabel('y [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(graph_png)
    plt.close(fig)

    plog.info(f"sha256(pgm)={map_sha}")
    plog.info(f"wrote {out_path}")
    plog.info(f"wrote {interior_npz}")
    plog.info(f"wrote {interior_png}")
    plog.info(f"wrote {graph_png}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
