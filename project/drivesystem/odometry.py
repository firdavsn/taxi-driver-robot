#!/usr/bin/env python3
"""
odometry.py

Odometry ROS2 node.
(a) Body vel cmd -> wheel vel cmd (inv kin).
(b) Wheel state -> body pose/vel (fwd kin + arc integration).

Node:         /odometry
Subscribe:    /cmd_vel         geometry_msgs/Twist
              /wheel_state     sensor_msgs/JointState
Publish:      /wheel_command   sensor_msgs/JointState
              /odom            nav_msgs/Odometry
TF Broadcast: odom -> base     geometry_msgs/TransformStamped
"""
import rclpy
import traceback

from math import pi, sin, cos
import numpy as np

from rclpy.node              import Node
from tf2_ros                 import TransformBroadcaster
from builtin_interfaces.msg  import Time
from geometry_msgs.msg       import Point, Quaternion, Twist
from geometry_msgs.msg       import TransformStamped, Vector3
from nav_msgs.msg            import Odometry
from sensor_msgs.msg         import JointState
from std_msgs.msg            import Bool

from project.config import ODOMETRY_CONFIG


class OdometryNode(Node):
    """Odometry node: /cmd_vel + /wheel_state -> /wheel_command + /odom + TF."""

    def __init__(self, name: str) -> None:
        """Init pubs/subs, TF broadcaster, and pose state."""
        super().__init__(name)

        # Pose in odom frame.
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        # Prev wheel/gyro angles for delta; seeded on 1st /wheel_state msg.
        self.lpsi_prev = 0.0
        self.rpsi_prev = 0.0
        self.phi_prev  = 0.0
        self.first_wheelmsg = True

        # Detected stationary flag from /stationary topic.
        self.stationary      = False
        self.stationary_prev = False   # for logging

        # Publishers.
        self.pubwcmd = self.create_publisher(JointState, 'wheel_command', 3)
        self.pubodom = self.create_publisher(Odometry, 'odom', 10)

        # TF broadcaster.
        self.tfbroadcaster = TransformBroadcaster(self)

        # Subscribers.
        self.subwact = self.create_subscription(
            JointState, 'wheel_state', self.cb_wheelmsg, 10)
        self.subvcmd = self.create_subscription(
            Twist, 'cmd_vel', self.cb_vcmdmsg, 10)
        self.substat = self.create_subscription(
            Bool, 'stationary', self.cb_stationary, 10)

        self.get_logger().info("Odometry running")
        src = ("gyro (gated by /stationary)"
               if ODOMETRY_CONFIG.use_gyro_for_heading and ODOMETRY_CONFIG.zero_motion_gyro_gating
               else "gyro (always)" if ODOMETRY_CONFIG.use_gyro_for_heading
               else "encoders only")
        self.get_logger().info(f"Heading source: {src}")

    def shutdown(self) -> None:
        """Shut down the node."""
        self.destroy_node()

    def inv_kin(self, vx: float, wz: float) -> tuple[float, float]:
        """Inv kin: body vel -> wheel vels.

        Args: vx, wz -- body fwd/spin vel [m/s, rad/s].
        Returns: (lpsi_dot, rpsi_dot) -- wheel rates [rad/s].
        """
        R, d = ODOMETRY_CONFIG.robot.wheel_radius_m, ODOMETRY_CONFIG.robot.halfwidth_m
        lpsi_dot = (vx - wz * d) / R
        rpsi_dot = (vx + wz * d) / R
        return lpsi_dot, rpsi_dot

    def fwd_kin(self, lpsi_dot: float, rpsi_dot: float) -> tuple[float, float]:
        """Fwd kin: wheel vels -> body vel.

        [ vx ]   [  R/2     R/2   ] [ lpsi_dot ]
        [    ] = [                ] [          ]
        [ wz ]   [ -R/(2d)  R/(2d)] [ rpsi_dot ]

        Args: lpsi_dot, rpsi_dot -- wheel rates [rad/s].
        Returns: (vx, wz) -- body fwd/spin vel [m/s, rad/s].
        """
        R, d = ODOMETRY_CONFIG.robot.wheel_radius_m, ODOMETRY_CONFIG.robot.halfwidth_m
        vx = R/2 * (lpsi_dot + rpsi_dot)
        wz = R/(2*d) * (rpsi_dot - lpsi_dot)
        return vx, wz

    def wheel_deltas_to_body(self, dlpsi: float, drpsi: float) -> tuple[float, float]:
        """Wheel angle deltas -> body deltas (same Jacobian on positions).

        [ dp     ]   [  R/2     R/2   ] [ dlpsi ]
        [        ] = [                ] [       ]
        [ dtheta ]   [ -R/(2d)  R/(2d)] [ drpsi ]

        Args: dlpsi, drpsi -- wheel angle deltas [rad].
        Returns: (dp, dtheta) -- fwd dist [m], heading change [rad].
        """
        R, d = ODOMETRY_CONFIG.robot.wheel_radius_m, ODOMETRY_CONFIG.robot.halfwidth_m
        dp     = R/2 * (dlpsi + drpsi)
        dtheta = R/(2*d) * (drpsi - dlpsi)
        return dp, dtheta

    def integrate_pose(self, dp: float, dtheta: float) -> None:
        """Integrate (dp, dtheta) into (x, y, theta) via full-arc (case #4).

        dx     = dp * cos(theta + dtheta/2) * sinc(dtheta/2)
        dy     = dp * sin(theta + dtheta/2) * sinc(dtheta/2)
        dtheta = dtheta

        np.sinc is normalized: np.sinc(x) = sin(pi*x) / (pi*x). The unnormalized
        sinc(alpha) = sin(alpha) / alpha is therefore np.sinc(alpha / pi).

        Args: dp [m]; dtheta [rad].
        """
        half = dtheta / 2
        sinc_half = np.sinc(half / pi)
        theta_mid = self.theta + half
        self.x     += dp * cos(theta_mid) * sinc_half
        self.y     += dp * sin(theta_mid) * sinc_half
        self.theta += dtheta

    def publish_odom(self, timestamp: Time, vxact: float, wzact: float) -> None:
        """Publish /odom (pose + twist) w/ given stamp.

        Args: timestamp -- hdr stamp; vxact, wzact -- body fwd/spin vel [m/s, rad/s].
        """
        msg = Odometry()
        msg.header.stamp            = timestamp
        msg.header.frame_id         = 'odom'
        msg.child_frame_id          = 'base'
        msg.pose.pose.position.x    = self.x
        msg.pose.pose.position.y    = self.y
        msg.pose.pose.orientation.z = sin(0.5 * self.theta)
        msg.pose.pose.orientation.w = cos(0.5 * self.theta)
        msg.twist.twist.linear.x    = vxact
        msg.twist.twist.angular.z   = wzact
        self.pubodom.publish(msg)

    def broadcast_tf(self, timestamp: Time) -> None:
        """Broadcast odom->base TF via TF2 (routed to /tf internally).

        Args: timestamp -- hdr stamp.
        """
        trans = TransformStamped()
        trans.header.stamp            = timestamp
        trans.header.frame_id         = 'odom'
        trans.child_frame_id          = 'base'
        trans.transform.translation.x = self.x
        trans.transform.translation.y = self.y
        trans.transform.rotation.z    = sin(0.5 * self.theta)
        trans.transform.rotation.w    = cos(0.5 * self.theta)
        self.tfbroadcaster.sendTransform(trans)

    def cb_vcmdmsg(self, msg: Twist) -> None:
        """/cmd_vel cb: Twist -> /wheel_command JointState via inv_kin."""
        vxcmd = msg.linear.x
        wzcmd = msg.angular.z

        lpsi_dot_cmd, rpsi_dot_cmd = self.inv_kin(vxcmd, wzcmd)

        # Incoming Twist has no stamp; generate one here.
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name     = ['leftwheel', 'rightwheel']
        msg.velocity = [lpsi_dot_cmd, rpsi_dot_cmd]
        self.pubwcmd.publish(msg)

    def cb_stationary(self, msg: Bool) -> None:
        """Detect /stationary flag from wheelcontrol."""
        self.stationary = msg.data
        if self.stationary != self.stationary_prev:
            if self.stationary:
                gated = (ODOMETRY_CONFIG.use_gyro_for_heading
                         and ODOMETRY_CONFIG.zero_motion_gyro_gating)
                note = "dtheta=0 (gyro gated)" if gated else "gyro still active"
                self.get_logger().debug(
                    f"[stationary] theta={self.theta:.4f} rad -- {note}"
                )
            else:
                self.get_logger().debug(
                    f"[moving] theta={self.theta:.4f} rad -- heading from "
                    f"{'gyro' if ODOMETRY_CONFIG.use_gyro_for_heading else 'encoders'}"
                )
            self.stationary_prev = self.stationary

    def cb_wheelmsg(self, msg: JointState) -> None:
        """/wheel_state cb: update pose/vel, publish /odom + TF."""
        try:
            timestamp = msg.header.stamp
            lpsi      = msg.position[msg.name.index('leftwheel')]
            lpsi_dot  = msg.velocity[msg.name.index('leftwheel')]
            rpsi      = msg.position[msg.name.index('rightwheel')]
            rpsi_dot  = msg.velocity[msg.name.index('rightwheel')]
            phi       = msg.position[msg.name.index('gyro')]
            phi_dot   = msg.velocity[msg.name.index('gyro')]
        except:
            self.get_logger().error("Ill-formed /wheel_state message!")
            return

        # 1st msg: seed prev, skip integration.
        if self.first_wheelmsg:
            self.lpsi_prev = lpsi
            self.rpsi_prev = rpsi
            self.phi_prev  = phi
            self.first_wheelmsg = False
            return

        # Wheel deltas -> body deltas (encoder-only fallback).
        dlpsi = lpsi - self.lpsi_prev
        drpsi = rpsi - self.rpsi_prev
        dp, dtheta_enc = self.wheel_deltas_to_body(dlpsi, drpsi)

        # Pick heading source. 5(a) zeroes dtheta when stationary + gyro on.
        if ODOMETRY_CONFIG.use_gyro_for_heading:
            dphi = phi - self.phi_prev
            if ODOMETRY_CONFIG.zero_motion_gyro_gating and self.stationary:
                dtheta = 0.0
            else:
                dtheta = dphi
        else:
            dtheta = dtheta_enc

        self.integrate_pose(dp, dtheta)

        # Body vel from instantaneous wheel vel.
        vxact, _ = self.fwd_kin(lpsi_dot, rpsi_dot)
        
        # trust gyro for both angular position (phi) and angular vel (phi_dot)
        wzact = phi_dot

        # Publish /odom + TF (reuse incoming stamp).
        self.publish_odom(timestamp, vxact, wzact)
        self.broadcast_tf(timestamp)

        # Stash prev for next delta.
        self.lpsi_prev = lpsi
        self.rpsi_prev = rpsi
        self.phi_prev  = phi
        
        # Print encoder-based vs gyro-based headings
        # self.get_logger().info(f"Encoder theta: {self.theta:.3f} rad\nGyro theta: {phi:.3f} rad\nDifference: {self.theta - phi:.3f} rad\n\n")


def main(args: list[str] | None = None) -> None:
    """Init ROS, spin OdometryNode, clean up."""
    rclpy.init(args=args)
    node = OdometryNode('odometry')
    try:
        rclpy.spin(node)
    except BaseException as ex:
        print("Ending due to exception: %s" % repr(ex))
        traceback.print_exc()
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
