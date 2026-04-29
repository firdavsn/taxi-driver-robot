"""
Launch all nodes to be offloaded onto an external laptop:
  - rviz2             (viewbot.rviz)

    ros2 launch project offload.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch             import LaunchDescription
from launch.actions     import Shutdown
from launch_ros.actions import Node


def generate_launch_description():

    # URDF (from bot_description) + RViz config (from this pkg).
    urdf    = os.path.join(pkgdir('bot_description'), 'urdf/round169bot.urdf')
    rvizcfg = os.path.join(pkgdir('project'),         'rviz/viewbot.rviz')

    with open(urdf, 'r') as file:
        robot_description = file.read()

    node_rviz = Node(
        name       = 'rviz',
        package    = 'rviz2',
        executable = 'rviz2',
        output     = 'screen',
        arguments  = ['-d', rvizcfg],
        on_exit    = Shutdown())

    return LaunchDescription([
        node_rviz,
    ])
