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

# /autodrive_status state enum (mirrors autodrive.py:66).
S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP = 0, 1, 2, 3, 4

TICK_HZ = 2.0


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

        self.create_timer(1.0 / TICK_HZ, self.tick)
        self.get_logger().info(
            'brain up; waiting for /initialpose before issuing goals')

    # --- callbacks: stash latest ---
    def cb_game(self, msg: GameState) -> None:
        self.game_state = msg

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
        if not self.initialpose_received:
            return
        if self.game_state is None or self.robot_pose is None:
            return
        if self.goal_in_flight:
            return

        target = self.pick_passenger()
        if target is None:
            return

        self.publish_goal(target.start_point)
        self.publish_marker(target.start_point)
        self.goal_in_flight = True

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
