"""
Launch the full drive system including autonomous driving:
  - wheelcontrolplus  (low-level wheel loop + /stationary)
  - odometry          (/cmd_vel -> /wheel_command; /wheel_state -> /odom + TF)
  - autodrive         (/odom + /goal_pose + /scan -> /cmd_vel)
  - robot_state_publisher (URDF -> TF)
  - rviz2             (viewbot.rviz)

    ros2 launch project drivesystem.launch.py

Lidar: NOT launched here. Per Goals4 1.3 Option 3 (preferred), start once
after boot with `ros2 launch shared169 lidar.launch.py` — it autostarts/stops
with subscribers and waits for IMU calibration before spinning.
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch             import LaunchDescription
from launch.actions     import Shutdown
from launch_ros.actions import Node

LAUNCH_RVIZ = False # Whether to launch rviz (false when offloading)


def generate_launch_description():

    # URDF (from bot_description) + RViz config (from this pkg).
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

    node_autodrive = Node(
        name       = 'autodrive',
        package    = 'project',
        executable = 'autodrive',
        output     = 'screen',
        on_exit    = Shutdown())

    node_localize = Node(
        name       = 'localize',
        package    = 'project',
        executable = 'localize',
        output     = 'screen',
        on_exit    = Shutdown())

    node_robot_state_publisher = Node(
        name       = 'robot_state_publisher',
        package    = 'robot_state_publisher',
        executable = 'robot_state_publisher',
        output     = 'screen',
        parameters = [{'robot_description': robot_description}])

    nodes = [
        node_wheelcontrol,
        node_odometry,
        node_localize,
        node_autodrive,
        node_robot_state_publisher
    ]

    if LAUNCH_RVIZ:

        node_rviz = Node(
            name       = 'rviz',
            package    = 'rviz2',
            executable = 'rviz2',
            output     = 'screen',
            arguments  = ['-d', rvizcfg],
            on_exit    = Shutdown())
        nodes.append(node_rviz)

    return LaunchDescription(nodes)
