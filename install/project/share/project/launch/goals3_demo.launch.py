"""
Frozen Goals #3 demo config: teleop-driven system w/ odometry + RViz, no
autonomy or lidar. Kept runnable for regressions and checkoff replays.

  ros2 launch project goals3_demo.launch.py
  # in a separate terminal:
  ros2 run manual teleop <FWD> <SPIN>

Starts wheelcontrolplus + odometry + robot_state_publisher + rviz2 (viewbot.rviz).
The current drive system (w/ autodrive) lives in drivesystem.launch.py.

URDF is loaded from the common bot_description package.
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch             import LaunchDescription
from launch.actions     import Shutdown
from launch_ros.actions import Node


def generate_launch_description():

    # Locate the URDF (from bot_description) and RViz config (from this pkg).
    urdf    = os.path.join(pkgdir('bot_description'), 'urdf/round169bot.urdf')
    rvizcfg = os.path.join(pkgdir('project'),         'rviz/viewbot.rviz')

    with open(urdf, 'r') as file:
        robot_description = file.read()

    node_wheelcontrol = Node(
        name       = 'wheelcontrolplus',
        package    = 'project',
        executable = 'wheelcontrolplus',
        output     = 'screen',
        on_exit    = Shutdown())

    node_odometry = Node(
        name       = 'odometry',
        package    = 'project',
        executable = 'odometry',
        output     = 'screen',
        on_exit    = Shutdown())

    node_robot_state_publisher = Node(
        name       = 'robot_state_publisher',
        package    = 'robot_state_publisher',
        executable = 'robot_state_publisher',
        output     = 'screen',
        parameters = [{'robot_description': robot_description}])

    node_rviz = Node(
        name       = 'rviz',
        package    = 'rviz2',
        executable = 'rviz2',
        output     = 'screen',
        arguments  = ['-d', rvizcfg],
        on_exit    = Shutdown())

    return LaunchDescription([
        node_wheelcontrol,
        node_odometry,
        node_robot_state_publisher,
        node_rviz,
    ])
