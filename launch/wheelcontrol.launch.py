"""
Launch the wheelcontrol node.
"""

from launch                 import LaunchDescription
from launch.actions         import Shutdown
from launch_ros.actions     import Node


def generate_launch_description():

    node_wheelcontrol = Node(
        name       = 'wheelcontrol',
        package    = 'project',
        executable = 'wheelcontrol',
        output     = 'screen',
        on_exit    = Shutdown())

    return LaunchDescription([
        node_wheelcontrol,
    ])
