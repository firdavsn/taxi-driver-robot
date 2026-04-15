#!/usr/bin/env python3
#
#   odometry_skeleton.py
#
#   THIS IS A SKELETON ONLY.  PLEASE COPY/RENAME AND THEN EDIT!
#
#   Odometry node.  This
#   (a) converts both a body velocity command to wheel velocity commands.
#   (b) estimates the body velocity and pose from the wheel motions
#       and the gyroscope.
#
#   Node:       /odometry
#   Subscribe:      /cmd_vel            geometry_msgs/Twist
#                   /wheel_state        sensor_msgs/JointState
#   Publish:        /wheel_command      sensor_msgs/JointState
#                   /odom               nav_msgs/Odometry
#   TF Broadcast:   odom -> base        geometry_msgs/TransformStamped
#
import rclpy
import traceback

from math import pi, sin, cos

from rclpy.node         import Node
from tf2_ros            import TransformBroadcaster
from geometry_msgs.msg  import Point, Quaternion, Twist
from geometry_msgs.msg  import TransformStamped, Vector3
from nav_msgs.msg       import Odometry
from sensor_msgs.msg    import JointState


#
#   Constants
#
# TODO: replace these palceholders
R = 0.033    # Wheel radius (meters)
d = 0.0675   # Halfwidth between wheels (meters)


#
#   Odometry Node Class
#
class OdometryNode(Node):
    # Initialization.
    def __init__(self, name):
        # Initialize the node, naming it as specified
        super().__init__(name)

        # Set the initial pose to zero.
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        # Create the publishers for the wheel commands and the
        # odometry information.
        self.pubwcmd = self.create_publisher(JointState, 'wheel_command', 3)
        self.pubodom = self.create_publisher(Odometry, 'odom', 10)

        # Initialize the transform broadcaster
        self.tfbroadcaster = TransformBroadcaster(self)

        # Create the subscribers to listen to wheel state and twist
        # comamnds.
        self.subwact = self.create_subscription(
            JointState, 'wheel_state', self.cb_wheelmsg, 10)
        self.subvcmd = self.create_subscription(
            Twist, 'cmd_vel', self.cb_vcmdmsg, 10)

        # Report and return.
        self.get_logger().info("Odometry running")

    # Shutdown
    def shutdown(self):
        # Nothing to do except shut down the node.
        self.destroy_node()


    # Inverse kinematics: body (vx, wz) -> (left, right) wheel angular velocities.
    def inv_kin(self, vx, wz):
        lpsi_dot = (vx - wz * d) / R
        rpsi_dot = (vx + wz * d) / R
        return lpsi_dot, rpsi_dot

    # Forward kinematics: (left, right) wheel angular rates -> body (vx, wz).
    def fwd_kin(self, lpsi_dot, rpsi_dot):
        pass
        #TODO

    # Velocity Command Message Callback
    def cb_vcmdmsg(self, msg):
        # Grab the forward and spin (velocity) commands.
        vxcmd = msg.linear.x
        wzcmd = msg.angular.z

        # Convert body-frame velocity command into wheel-velocity commands.
        lpsi_dot_cmd, rpsi_dot_cmd = self.inv_kin(vxcmd, wzcmd)

        # Create the wheel command msg and publish.  Note the incoming
        # message does not have a time stamp, so generate one here.
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name     = ['leftwheel', 'rightwheel']
        msg.velocity = [lpsi_dot_cmd, rpsi_dot_cmd]
        self.pubwcmd.publish(msg)


    # Wheel State Message Callback
    def cb_wheelmsg(self, msg):
        # Grab the timestamp, wheel and gyro position/velocities.
        try:
            timestamp = msg.header.stamp
            lpsi      = msg.position[msg.name.index('leftwheel')]
            lpsi_dot  = msg.velocity[msg.name.index('leftwheel')]
            rpsi      = msg.position[msg.name.index('rightwheel')]
            rpsi_dot  = msg.velocity[msg.name.index('rightwheel')]
            # Once you have updated to wheelcontrolplus:
            # phi       = msg.position[msg.name.index('gyro')]
            # phi_dot   = msg.velocity[msg.name.index('gyro')]
        except:
            self.get_logger().error("Ill-formed /wheel_state message!")
            return

        FIXME: Convert to get a forward distance and heading change.

        FIXME: Update the robot pose.

        self.x     = SOMETHING
        self.y     = SOMETHING
        self.theta = SOMETHING

        FIXME: Also compute the actual forward and spin velocities.

        vxact = SOMETHING
        wzact = SOMETHING

        # Create the odometry msg and publish (reuse the time stamp).
        msg = Odometry()
        msg.header.stamp            = timestamp
        msg.header.frame_id         = 'odom'
        msg.child_frame_id          = 'base'
        msg.pose.pose.position.x    = SOMETHING
        msg.pose.pose.position.y    = SOMETHING
        msg.pose.pose.orientation.z = SOMETHING
        msg.pose.pose.orientation.w = SOMETHING
        msg.twist.twist.linear.x    = vxact
        msg.twist.twist.angular.z   = wzact
        self.pubodom.publish(msg)

        # Create the transform and broadcast (reuse the time stamp).
        trans = TransformStamped()
        trans.header.stamp            = timestamp
        trans.header.frame_id         = 'odom'
        trans.child_frame_id          = 'base'
        trans.transform.translation.x = SOMETHING
        trans.transform.translation.y = SOMETHING
        trans.transform.rotation.z    = SOMETHING
        trans.transform.rotation.w    = SOMETHING
        self.tfbroadcaster.sendTransform(trans)


#
#   Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Instantiate the DEMO node.
    node = OdometryNode('odometry')

    # Spin the node until interrupted.
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()

    # Shutdown the node and ROS.
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
