#!/usr/bin/env python3
"""brain.py -- high-level strategy node.

Picks the next ride to serve and hands a single goal pose to the planner.
Waits for /autodrive_status DONE/GAVE_UP before sending another goal, so
the planner finishes one waypoint before getting the next one.

Stays idle until the user has set an initial pose in RViz (i.e. until a
/initialpose message arrives), so we don't fire off goals from a default
robot-at-origin pose estimate.
"""
import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Int32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from game_msgs.msg import GameState, TaxiState

from project.config import BRAIN_CONFIG

# /autodrive_status state enum (mirrors autodrive.py:66).
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4

# Ride viz: same color for all arrows; label distinguishes passengers.
ARROW_LEN = 0.4    # m -- arrow shaft length above/below ground
RIDE_COLOR = (1.0, 1.0, 1.0)   # white; readable against the map
LABEL_HEIGHT = 0.5 # m -- text floats above the arrow tip
LABEL_SIZE   = 0.18  # m -- text height


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain')

        # Latest-message state.
        self.game_state: GameState | None = None
        self.taxi_state: TaxiState | None = None
        self.robot_pose: PoseStamped | None = None
        self.prm_node_positions: list[tuple[float, float]] = []
        self.initialpose_received: bool = False
        self.goal_in_flight: bool = False
        # Last goal position actually published (x, y). Used to suppress
        # republishing the same goal each tick -- the planner needs time
        # to plan and the autodrive_status flapping was making us spam.
        self.last_goal_pt: tuple[float, float] | None = None

        # Subscriptions.
        self.create_subscription(GameState, 'game_state', self.cb_game, 10)
        self.create_subscription(TaxiState, 'taxi_state', self.cb_taxi, 10)
        self.create_subscription(PoseStamped, 'pose_estimate', self.cb_pose, 10)
        self.create_subscription(
            MarkerArray, '/prm_samples_markers', self.cb_prm, 10)
        self.create_subscription(
            Int32MultiArray, 'autodrive_status', self.cb_status, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10)

        # Publishers.
        self.pub_goal = self.create_publisher(
            PoseStamped, 'planner_goal_pose', 10)
        self.pub_marker = self.create_publisher(
            Marker, '/brain_target_marker', 10)
        self.pub_rides = self.create_publisher(
            MarkerArray, '/brain_rides_marker', 10)

        self.create_timer(1.0 / BRAIN_CONFIG.tick_hz, self.tick)
        self.get_logger().info(
            f'brain up (play_game={BRAIN_CONFIG.play_game}); '
            'waiting for /initialpose before issuing goals')

    # --- callbacks: stash latest ---
    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg
        self.publish_rides_markers()
        self.publish_rides_markers()

    def cb_taxi(self, msg: TaxiState) -> None:
        self.taxi_state = msg

    def cb_pose(self, msg: PoseStamped) -> None:
        self.robot_pose = msg

    def cb_prm(self, msg: MarkerArray) -> None:
        for m in msg.markers:
            if m.ns == 'prm_samples':
                self.prm_node_positions = [(p.x, p.y) for p in m.points]
                return

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        # Brain unlocks once the user has calibrated localization in RViz.
        if not self.initialpose_received:
            self.get_logger().info('initialpose received; brain active')
        self.initialpose_received = True
        # Cancel any in-flight goal so a fresh calibration starts clean.
        self.goal_in_flight = False

    def cb_status(self, msg: Int32MultiArray) -> None:
        if not msg.data:
            return
        state = int(msg.data[0])
        if self.goal_in_flight and state in (S_DONE, S_GAVE_UP):
            self.goal_in_flight = False
            self.get_logger().info(
                f'arrived (state={state}); picking next ride')

    # --- main loop ---
    def tick(self) -> None:
        if not BRAIN_CONFIG.play_game:
            # Game-play disabled: ride markers still publish from cb_game,
            # but the brain doesn't pick passengers or send planner goals.
            return
        if not self.initialpose_received:
            return
        if self.game_state is None or self.robot_pose is None:
            return
        if self.goal_in_flight:
            return

        target = self.pick_passenger()
        if target is None:
            return

        raw = target.start_point
        if self._same_as_last_goal(raw):
            # Same ride as last time -- don't re-publish; let the planner
            # work on the goal it already has. Mark in-flight so we don't
            # re-pick on the next tick.
            self.goal_in_flight = True
            return

        # Snap to the nearest PRM node so we never command a goal inside
        # a wall or off the roadmap (which the planner silently rejects).
        snapped = self._snap_to_prm(raw)
        if snapped is None:
            # PRM not received yet -- skip this tick; we'll try again.
            self._log_throttled('no PRM yet; cannot snap goal, waiting')
            return

        send_pt = Point(x=snapped[0], y=snapped[1], z=0.0)
        self.publish_goal(send_pt)
        self.publish_marker(send_pt)
        self.last_goal_pt = (raw.x, raw.y)   # dedup on the raw ride pt
        self.goal_in_flight = True
        self.get_logger().info(
            f'snapped pickup ({raw.x:.2f}, {raw.y:.2f}) -> '
            f'({snapped[0]:.2f}, {snapped[1]:.2f})')

    def _same_as_last_goal(self, pt: Point) -> bool:
        if self.last_goal_pt is None:
            return False
        lx, ly = self.last_goal_pt
        tol = BRAIN_CONFIG.goal_dedup_tol_m
        return abs(pt.x - lx) < tol and abs(pt.y - ly) < tol

    def _snap_to_prm(self, pt: Point) -> tuple[float, float] | None:
        """Return the nearest PRM node to pt, or None if no PRM yet."""
        if not self.prm_node_positions:
            return None
        return min(self.prm_node_positions,
                   key=lambda n: (n[0] - pt.x) ** 2 + (n[1] - pt.y) ** 2)

    def _log_throttled(self, msg: str) -> None:
        now = self.get_clock().now().nanoseconds
        prev_t, prev_msg = getattr(self, '_log_state', (0, ''))
        if msg != prev_msg or now - prev_t > 3_000_000_000:
            self.get_logger().info(msg)
            self._log_state = (now, msg)

    # --- strategy ---
    def pick_passenger(self):
        rides = self.game_state.rides
        if not rides:
            return None
        rx = self.robot_pose.pose.position.x
        ry = self.robot_pose.pose.position.y

        def score(r):
            dx = r.start_point.x - rx
            dy = r.start_point.y - ry
            return r.price / max(math.hypot(dx, dy), 1e-3)

        return max(rides, key=score)

    # --- publishing ---
    def publish_goal(self, pt: Point) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = pt.x
        msg.pose.position.y = pt.y
        msg.pose.orientation.w = 1.0
        self.pub_goal.publish(msg)
        self.get_logger().info(f'sent goal: ({pt.x:.2f}, {pt.y:.2f})')

    def publish_rides_markers(self) -> None:
        """Pub a MarkerArray showing every ride: up-arrow at pickup,
        down-arrow at dropoff, numbered text label for each. All markers
        share a color; the number distinguishes passengers.
        """
        if not BRAIN_CONFIG.play_game:
            return
        if self.game_state is None:
            return

        arr = MarkerArray()
        now = self.get_clock().now().to_msg()

        # Wipe previous markers first so vanished rides disappear.
        clear = Marker()
        clear.header.stamp = now
        clear.header.frame_id = 'map'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        for i, ride in enumerate(self.game_state.rides):
            arr.markers.append(self._arrow_marker(
                ns='rides_pickup',  mid=i, pt=ride.start_point, up=True,  now=now))
            arr.markers.append(self._arrow_marker(
                ns='rides_dropoff', mid=i, pt=ride.end_point,   up=False, now=now))
            arr.markers.append(self._label_marker(
                ns='rides_pickup_lbl',  mid=i, pt=ride.start_point,
                text=f'P{i}', now=now))
            arr.markers.append(self._label_marker(
                ns='rides_dropoff_lbl', mid=i, pt=ride.end_point,
                text=f'D{i}', now=now))

        self.pub_rides.publish(arr)

    def _arrow_marker(self, ns: str, mid: int, pt: Point,
                      up: bool, now) -> Marker:
        m = Marker()
        m.header.stamp = now
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.ARROW
        m.action = Marker.ADD
        # Two-point form: tail -> tip. Tip always at ground (z=0) so the
        # arrow's point marks the exact ride location.
        if up:
            tail = Point(x=pt.x, y=pt.y, z=ARROW_LEN)
            tip  = Point(x=pt.x, y=pt.y, z=0.0)
        else:
            tail = Point(x=pt.x, y=pt.y, z=-ARROW_LEN)
            tip  = Point(x=pt.x, y=pt.y, z=0.0)
        m.points = [tail, tip]
        # scale.x = shaft diameter, scale.y = head diameter, scale.z = head len.
        m.scale.x = 0.04
        m.scale.y = 0.10
        m.scale.z = 0.10
        m.color.r, m.color.g, m.color.b = RIDE_COLOR
        m.color.a = 1.0
        return m

    def _label_marker(self, ns: str, mid: int, pt: Point,
                      text: str, now) -> Marker:
        m = Marker()
        m.header.stamp = now
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = pt.x
        m.pose.position.y = pt.y
        m.pose.position.z = LABEL_HEIGHT
        m.pose.orientation.w = 1.0
        m.scale.z = LABEL_SIZE
        m.color.r, m.color.g, m.color.b = RIDE_COLOR
        m.color.a = 1.0
        m.text = text
        return m

    def publish_marker(self, pt: Point) -> None:
        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.ns = 'brain_target'
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = pt.x
        m.pose.position.y = pt.y
        m.pose.position.z = 0.1
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.25
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 1.0
        self.pub_marker.publish(m)


def main():
    rclpy.init()
    node = BrainNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
