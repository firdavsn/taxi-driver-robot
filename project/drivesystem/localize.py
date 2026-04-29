#!/usr/bin/env python3
"""
localize.py

Localization ROS2 node. Broadcasts the map->odom frame transform.
Currently keeps this transform constant (identity), but it will eventually
adjust based on lidar scan matching or other localization methods.

Node:         /localize
Subscribe:    /odom                          nav_msgs/Odometry
              /scan                          sensor_msgs/LaserScan
TF Listen:    <any_frame> -> odom                                         (for reference frames)
TF Broadcast: map -> odom                    geometry_msgs/TransformStamped

The /odom and /scan subscribers are organized into callback groups:
  - fastgroup (MutuallyExclusive): /odom (50 Hz, time-critical)
  - slowgroup (MutuallyExclusive): /scan (sparse, allow separate thread)
"""
import traceback
from math import sin, cos

import rclpy
import tf2_ros

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.executors            import MultiThreadedExecutor
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup

from geometry_msgs.msg          import TransformStamped
from nav_msgs.msg               import Odometry
from sensor_msgs.msg            import LaserScan

from shared169.planartransform  import PlanarTransform


class LocalizeNode(Node):
    """Localize: /odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener & broadcaster, callback groups, and state."""
        super().__init__(name)

        # Map-to-odom transform. TODO: adjust over time.
        self.map2odom = PlanarTransform()  # identity by default

        # Callback groups: fast for /odom; slow for /scan.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()

        # Subscribers.
        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)

        # TF listener (own thread) for any frame conversions we may need later.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)

        # TF broadcaster for map->odom transform.
        self.tfbroadcaster = tf2_ros.TransformBroadcaster(self)

        self.get_logger().info("Localize running")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    def cb_odom(self, msg: Odometry) -> None:
        """/odom cb: extract pose (for now, just logging/placeholder)."""
        # Extract pose from odometry message.
        pose = msg.pose.pose
        x = pose.position.x
        y = pose.position.y
        theta = 2.0 * (
            __import__('math').atan2(pose.orientation.z, pose.orientation.w)
        )

        # For now, we just receive the odometry. Later, we might use it
        # to update map2odom based on scan matching or other localization methods.
        # Currently the map->odom transform is constant (identity).

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: broadcast map->odom transform using the scan timestamp."""
        # Create a TransformStamped message for map -> odom.
        trans = TransformStamped()
        trans.header.stamp = msg.header.stamp  # Use scan timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id = 'odom'

        # Convert the PlanarTransform to a ROS Transform message.
        # For now, map2odom is identity, so translation is (0, 0, 0) and rotation is 0.
        x, y, theta = self.map2odom.x(), self.map2odom.y(), self.map2odom.theta()

        trans.transform.translation.x = float(x)
        trans.transform.translation.y = float(y)
        trans.transform.translation.z = 0.0

        # Convert theta to quaternion (same pattern as in odometry.py).
        trans.transform.rotation.x = 0.0
        trans.transform.rotation.y = 0.0
        trans.transform.rotation.z = sin(0.5 * theta)
        trans.transform.rotation.w = cos(0.5 * theta)

        # Broadcast the transform.
        self.tfbroadcaster.sendTransform(trans)


def main(args: list[str] | None = None) -> None:
    """Init ROS, spin LocalizeNode on a MultiThreadedExecutor, clean up."""
    rclpy.init(args=args)
    node = LocalizeNode('localize')

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    finally:
        node.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
