"""
cache_taxi_locations.py

Listen to /game_state, accumulate the union of unique taxi stop points
(ride start_point + end_point), write x,y,z rows to cache on Ctrl-C.

Node:        /taxi_location_cacher
Subscribe:   /game_state    game_msgs/GameState
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import rclpy
from rclpy.node import Node

from game_msgs.msg import GameState

DEDUP_TOL: float = 0.05    # m -- two points within this are the same stop


def _out_csv() -> Path:
    """src/project/cache/taxi_locations.csv, located via the source tree.

    Walks up from CWD for src/project/ -- NOT rel to __file__, which under
    `ros2 run` is the installed copy => would land in install/.../cache.
    """
    d = os.getcwd()
    while True:
        src_pkg = os.path.join(d, 'src', 'project')
        if os.path.isdir(src_pkg):
            return Path(src_pkg) / 'cache' / 'taxi_locations.csv'
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(
                "error: cannot locate src/project/ from CWD; run from the "
                "workspace root.")
        d = parent


OUT_CSV: Path = _out_csv()


class TaxiLocationCacher(Node):
    """Collect unique ride endpoints from /game_state."""

    def __init__(self) -> None:
        super().__init__('taxi_location_cacher')
        self.points: list[tuple[float, float, float]] = self._load()
        self.n_existing: int = len(self.points)
        self.create_subscription(GameState, 'game_state', self.game_state_cb, 10)
        self.get_logger().info(
            f'listening on /game_state ({self.n_existing} existing stops) -> {OUT_CSV}')

    # ---- Callbacks ----------------------------------------------------

    def game_state_cb(self, msg: GameState) -> None:
        for ride in msg.rides:
            self._add(ride.start_point)
            self._add(ride.end_point)
        self.get_logger().info(f'{len(self.points)} unique stops', throttle_duration_sec=2.0)

    # ---- Helpers ------------------------------------------------------

    def _add(self, p) -> None:
        for x, y, _ in self.points:
            if abs(x - p.x) < DEDUP_TOL and abs(y - p.y) < DEDUP_TOL:
                return
        self.points.append((p.x, p.y, p.z))

    def _load(self) -> list[tuple[float, float, float]]:
        if not OUT_CSV.exists():
            return []
        with open(OUT_CSV, newline='') as f:
            return [(float(r['x']), float(r['y']), float(r['z']))
                    for r in csv.DictReader(f)]

    def save(self) -> None:
        new = self.points[self.n_existing:]
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = not OUT_CSV.exists()
        with open(OUT_CSV, 'a', newline='') as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(['x', 'y', 'z'])
            w.writerows(new)
        self.get_logger().info(
            f'appended {len(new)} new stops ({len(self.points)} total) -> {OUT_CSV}')


def main() -> None:
    rclpy.init()
    node = TaxiLocationCacher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
