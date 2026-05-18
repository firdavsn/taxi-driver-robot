"""
tune_robot_detect.py

Bench + tune the three semicircle detectors against synthetic lidar scans
of a 3.5 cm-radius tower at varying distances + noise levels.

Lidar model: 720 beams, full 2*pi, range [0.5, 12] m (RPLidar A1). Tower
is a vertical cylinder centered at (d, 0) in lidar frame; rays hitting
the cylinder return range = closest intersection + Gaussian noise.

Run (laptop, no ROS):
    python -m project.scripts.tune_robot_detect
    python -m project.scripts.tune_robot_detect --plot    # writes PNGs
    python -m project.scripts.tune_robot_detect --sweep   # grid-search params
"""
from __future__ import annotations

import argparse
import os
from math import pi

import numpy as np

from project.lowlevel import robot_detect as rd


# ---- Synthetic lidar ----------------------------------------------------

N_BEAMS:     int   = 720
ANGLE_INC:   float = 2.0 * pi / N_BEAMS
RANGE_MIN:   float = 0.5
RANGE_MAX:   float = 12.0
TOWER_R_M:   float = 0.035

MAP_RES:     float = 0.05
MAP_HALF_M:  float = 5.0       # mask covers +/- this around bot
MAP_HW:      int   = int(round(MAP_HALF_M / MAP_RES))    # cells from center
MAP_W:       int   = 2 * MAP_HW                          # 200 @ 5cm

# Bot at center of the mask; origin world-coord => bot is at (0, 0).
ORIGIN:      tuple[float, float] = (-MAP_HALF_M, -MAP_HALF_M)


def simulate_scan(d: float, sigma_r: float,
                  tower_r: float = TOWER_R_M) -> np.ndarray:
    """Cast 720 beams from origin (bot) at a tower centered at (d, 0).

    Returns (N, 2) array of world-frame hit (x, y) points. Beams that
    miss the cylinder, fall outside [RANGE_MIN, RANGE_MAX], or fail the
    quadratic are dropped.
    """
    angles = np.arange(N_BEAMS) * ANGLE_INC
    # Ray-circle intersect: |t * dir - center|^2 = tower_r^2.
    # t^2 - 2*(dir . center)*t + |center|^2 - r^2 = 0.
    cx, cy = d, 0.0
    dx = np.cos(angles)
    dy = np.sin(angles)
    b = -(dx * cx + dy * cy)
    c = cx * cx + cy * cy - tower_r * tower_r
    disc = b * b - c
    hit = disc >= 0.0
    t = np.full(N_BEAMS, np.inf)
    sqdisc = np.sqrt(np.maximum(0.0, disc[hit]))
    t[hit] = -b[hit] - sqdisc
    # Noise on the range; reject those falling out of lidar bounds.
    t[hit] += np.random.normal(0.0, sigma_r, hit.sum())
    in_range = np.isfinite(t) & (t >= RANGE_MIN) & (t <= RANGE_MAX)
    return np.column_stack([t[in_range] * dx[in_range],
                            t[in_range] * dy[in_range]])


def rasterize(points: np.ndarray) -> np.ndarray:
    """(N, 2) world points -> bool MAP_W x MAP_W mask.

    Cells outside the window are clipped (silently). Bot is at the center.
    """
    mask = np.zeros((MAP_W, MAP_W), dtype=bool)
    if points.size == 0:
        return mask
    us = ((points[:, 0] - ORIGIN[0]) / MAP_RES).astype(np.intp)
    vs = ((points[:, 1] - ORIGIN[1]) / MAP_RES).astype(np.intp)
    in_b = (us >= 0) & (us < MAP_W) & (vs >= 0) & (vs < MAP_W)
    mask[vs[in_b], us[in_b]] = True
    return mask


def accumulated_mask(d: float, sigma_r: float, n_scans: int) -> np.ndarray:
    """N_scans independent noisy scans of the tower, OR'd into one mask."""
    mask = np.zeros((MAP_W, MAP_W), dtype=bool)
    for _ in range(n_scans):
        mask |= rasterize(simulate_scan(d, sigma_r))
    return mask


# ---- Per-method evaluation ---------------------------------------------

METHODS = {
    'simple': rd.check_for_semicircles_simple,
    'kasa':   rd.check_for_semicircles_kasa,
    'hough':  rd.check_for_semicircles_hough,
}


def evaluate(method_name: str, d: float, sigma_r: float, n_scans: int,
             trials: int) -> tuple[float, float]:
    """Run trials independent (d, sigma, n_scans) experiments.

    Returns (detect_rate, mean_center_err_m). Center error is computed for
    detections within 0.30 m of the true center (other detections are
    treated as misses for rate purposes).
    """
    fn = METHODS[method_name]
    detected = 0
    errs: list[float] = []
    for _ in range(trials):
        mask = accumulated_mask(d, sigma_r, n_scans)
        dets = fn(mask, MAP_RES, ORIGIN, TOWER_R_M)
        # Pick the detection closest to true center.
        closest = None
        closest_e = np.inf
        for cx, cy, _r in dets:
            e = float(np.hypot(cx - d, cy - 0.0))
            if e < closest_e:
                closest_e = e
                closest = (cx, cy, e)
        if closest is not None and closest_e <= 0.30:
            detected += 1
            errs.append(closest_e)
    rate = detected / trials
    mean_err = float(np.mean(errs)) if errs else float('nan')
    return rate, mean_err


# ---- Param sweep --------------------------------------------------------

def sweep(trials: int = 20) -> None:
    """Grid-search per-method tunables; print best (closest detect, lowest err)."""
    sigma_r = 0.01
    n_scans = 5
    distances = (0.5, 1.0, 2.0, 3.0)

    print("\n=== sweep: distances 0.5-3.0m, sigma_r=0.01, n_scans=5 ===\n")

    # _simple: kernel
    print("--- _simple: kernel_px ---")
    best = (None, -1.0, np.inf)
    for k in (1, 3, 5, 7):
        rd._SIMPLE_KERNEL_PX = k
        rates, errs = [], []
        for d in distances:
            r, e = evaluate('simple', d, sigma_r, n_scans, trials)
            rates.append(r)
            errs.append(e if np.isfinite(e) else 1.0)
        r_mean = float(np.mean(rates))
        e_mean = float(np.mean(errs))
        print(f"  k={k}: rate={r_mean:.2f}, err={e_mean*100:.1f}cm")
        if r_mean > best[1] or (r_mean == best[1] and e_mean < best[2]):
            best = (k, r_mean, e_mean)
    print(f"  -> best k = {best[0]}")
    rd._SIMPLE_KERNEL_PX = 3  # restore default

    # _kasa: RMS threshold
    print("\n--- _kasa: rms_max_m ---")
    best = (None, -1.0, np.inf)
    for rms in (0.010, 0.020, 0.025, 0.040, 0.060):
        rd._KASA_RMS_MAX_M = rms
        rates, errs = [], []
        for d in distances:
            r, e = evaluate('kasa', d, sigma_r, n_scans, trials)
            rates.append(r)
            errs.append(e if np.isfinite(e) else 1.0)
        r_mean = float(np.mean(rates))
        e_mean = float(np.mean(errs))
        print(f"  rms={rms:.3f}: rate={r_mean:.2f}, err={e_mean*100:.1f}cm")
        if r_mean > best[1] or (r_mean == best[1] and e_mean < best[2]):
            best = (rms, r_mean, e_mean)
    print(f"  -> best rms = {best[0]}")
    rd._KASA_RMS_MAX_M = 0.025  # restore default

    # _hough: param2 (accumulator threshold)
    print("\n--- _hough: param2 ---")
    best = (None, -1.0, np.inf)
    for p2 in (5, 8, 12, 18, 25):
        rd._HOUGH_PARAM2 = p2
        rates, errs = [], []
        for d in distances:
            r, e = evaluate('hough', d, sigma_r, n_scans, trials)
            rates.append(r)
            errs.append(e if np.isfinite(e) else 1.0)
        r_mean = float(np.mean(rates))
        e_mean = float(np.mean(errs))
        print(f"  p2={p2}: rate={r_mean:.2f}, err={e_mean*100:.1f}cm")
        if r_mean > best[1] or (r_mean == best[1] and e_mean < best[2]):
            best = (p2, r_mean, e_mean)
    print(f"  -> best p2 = {best[0]}")
    rd._HOUGH_PARAM2 = 12  # restore default


# ---- Benchmark table ----------------------------------------------------

def benchmark(trials: int = 30) -> None:
    """Print a Markdown table: detect rate per (method, distance, sigma)."""
    distances = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    sigmas    = (0.005, 0.01, 0.02)
    n_scans   = 5

    for method in METHODS:
        print(f"\n## Method `{method}` (N_scans={n_scans}, trials={trials})\n")
        print(f"| d (m) | " + " | ".join(
            f"sigma={s}" for s in sigmas) + " |")
        print("|-------|" + "|".join("-------" for _ in sigmas) + "|")
        for d in distances:
            row = [f"{d:.1f}"]
            for s in sigmas:
                rate, err = evaluate(method, d, s, n_scans, trials)
                if np.isfinite(err):
                    row.append(f"{rate:.2f} ({err*100:.1f}cm)")
                else:
                    row.append(f"{rate:.2f} (--)")
            print("| " + " | ".join(row) + " |")


# ---- Plot ---------------------------------------------------------------

def plot_all(out_dir: str = "/tmp") -> None:
    """Render mask + each detector's circles at a few distances."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    distances = (0.5, 1.0, 2.0, 3.0)
    for d in distances:
        mask = accumulated_mask(d, sigma_r=0.01, n_scans=5)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (name, fn) in zip(axes, METHODS.items()):
            ax.imshow(mask, origin='lower',
                      extent=(ORIGIN[0], ORIGIN[0] + MAP_W * MAP_RES,
                              ORIGIN[1], ORIGIN[1] + MAP_W * MAP_RES),
                      cmap='gray_r')
            ax.plot(d, 0.0, 'rx', ms=10, label='true')
            dets = fn(mask, MAP_RES, ORIGIN, TOWER_R_M)
            for cx, cy, r in dets:
                ax.add_patch(plt.Circle((cx, cy), r, fill=False, color='lime'))
                ax.plot(cx, cy, 'g+')
            ax.set_xlim(-0.2, d + 0.5)
            ax.set_ylim(-0.5, 0.5)
            ax.set_title(f"{name} @ d={d}m, n={len(dets)}")
            ax.set_aspect('equal')
        out = os.path.join(out_dir, f"robot_detect_d{d:.1f}m.png")
        fig.tight_layout()
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print(f"wrote {out}")


# ---- CLI ----------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sweep', action='store_true',
                    help='grid-search per-method tunables')
    ap.add_argument('--plot', action='store_true',
                    help='write PNG mosaics to /tmp')
    ap.add_argument('--trials', type=int, default=30,
                    help='trials per (method, d, sigma) cell')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    if args.sweep:
        sweep(trials=args.trials)
    benchmark(trials=args.trials)
    if args.plot:
        plot_all()


if __name__ == "__main__":
    main()
