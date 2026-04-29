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

import rclpy
import tf2_ros
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from rclpy.node                 import Node
from rclpy.time                 import Time
from rclpy.executors            import MultiThreadedExecutor
from rclpy.callback_groups      import MutuallyExclusiveCallbackGroup
from rclpy.qos                  import QoSProfile, DurabilityPolicy

from geometry_msgs.msg          import TransformStamped, PoseWithCovarianceStamped
from nav_msgs.msg               import Odometry, OccupancyGrid
from sensor_msgs.msg            import LaserScan

from shared169.planartransform  import PlanarTransform


class LocalizeNode(Node):
    """Localize: /odom + /scan -> map->odom TF broadcast."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF listener & broadcaster, callback groups, and state."""
        super().__init__(name)

        # Map-to-odom transform. TODO: adjust over time.
        self.map2odom = PlanarTransform.unity()

        # Callback groups: fast for /odom; slow for /scan.
        fastgroup = MutuallyExclusiveCallbackGroup()
        slowgroup = MutuallyExclusiveCallbackGroup()
        
        # TF broadcasters for map->odom (non-static) and map -> grid (static) transform.
        self.tfbroadcaster = tf2_ros.TransformBroadcaster(self)
        self.statictfbroadcaster = StaticTransformBroadcaster(self)
        
        # Subscribers.
        self.subodom = self.create_subscription(
            Odometry, 'odom', self.cb_odom, 10,
            callback_group=fastgroup)
        self.subscan = self.create_subscription(
            LaserScan, 'scan', self.cb_scan, 1,
            callback_group=slowgroup)
        self.subinitialpose = self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.cb_initialpose, 10,
            callback_group=slowgroup)
        
        # Create a subscriber for the map data.  Note this topic uses
        # a quality of service with durability TRANSIENT_LOCAL
        # allowing new subscribers to get the last sent message.
        quality = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             depth=1)
        self.create_subscription(
            OccupancyGrid, 'map', self.cb_map, quality)

        # TF listener (own thread) for any frame conversions we may need later.
        self.tfBuffer = tf2_ros.Buffer()
        self.tflisten = tf2_ros.TransformListener(
            self.tfBuffer, self, spin_thread=True)


        self.get_logger().info("Localize running")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    def cb_odom(self, msg: Odometry) -> None:
        """/odom cb: stub for now (pose republish lands here in Step 9)."""
        pass

    def _broadcast_map2odom(self, timestamp: Time):
        trans = TransformStamped()
        trans.header.stamp    = timestamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'odom'
        trans.transform       = self.map2odom.toTransform()
        self.tfbroadcaster.sendTransform(trans)

    def cb_scan(self, msg: LaserScan) -> None:
        """/scan cb: broadcast map->odom TF, reusing the scan timestamp."""
        self._broadcast_map2odom(msg.header.stamp)

    def cb_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        """/initialpose cb: reset map2odom so base in map matches the desired pose.

        Incoming pose may be in any frame (header.frame_id) — convert to map
        first (identity when frame == 'map'). Then back out map2odom from the
        current odom->base:
            base_in_map = map2odom * odom2base
            => map2odom = base_in_map * odom2base.inv()
        """
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn("Initial pose has empty frame_id — dropping")
            return

        try:
            map_from_frame = PlanarTransform.fromTransform(
                self.tfBuffer.lookup_transform('map',  frame,  Time()).transform)
            odom2base = PlanarTransform.fromTransform(
                self.tfBuffer.lookup_transform('odom', 'base', Time()).transform)
        except TransformException as ex:
            self.get_logger().warn(f"Initial pose TF unavailable: {ex}")
            return

        base_in_map   = map_from_frame * PlanarTransform.fromPose(msg.pose.pose)
        self.map2odom = base_in_map * odom2base.inv()
        self._broadcast_map2odom(msg.header.stamp)

        self.get_logger().info(
            f"Initial pose (given in '{frame}'): "
            f"base_in_map={base_in_map} -> map2odom={self.map2odom}"
        )
    
    def cb_map(self, mapmsg: OccupancyGrid) -> None:
        """/map cb: placeholder for future map processing."""
        
        # Grab the map info.
        width    = mapmsg.info.width
        height   = mapmsg.info.height
        res      = mapmsg.info.resolution
        map2grid = PlanarTransform.fromPose(mapmsg.info.origin)
        
        # Print:
        # (i) What is the size of the provided map in grid elements (pixels)?
        # (ii) What is the resolution of the map?
        # (iii) What are the physical dimensions of the map in meters?
        # (iv) At what pixel coordinates is the map frame located?
        # origin_x = mapmsg.info.origin.position.x
        # origin_y = mapmsg.info.origin.position.y
        # map_width_m = width * res
        # map_height_m = height * res
        # self.get_logger().info(
        #     f"Received map: size={width}x{height} = {width*height} pixels, "
        #     f"resolution={res} m/pixel, "
        #     f"dimensions={map_width_m:.2f}x{map_height_m:.2f} m, "
        #     f"origin=({origin_x:.2f}, {origin_y:.2f}) m")

        # Broadcast the static map2grid transform.
        trans = TransformStamped()
        trans.header.stamp    = mapmsg.header.stamp
        trans.header.frame_id = 'map'
        trans.child_frame_id  = 'grid'
        trans.transform       = map2grid.toTransform()
        self.statictfbroadcaster.sendTransform(trans)

        # Report.
        self.get_logger().info(
            "Received %dx%d map at resolution %4.3fm -> %5.3fm x %5.3fm" %
            (width, height, res, res * width, res * height))
        self.get_logger().info("Broadcast the map2grid TF of %s" % map2grid)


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
