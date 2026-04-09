"""
Launch the dashboard server node.
"""

from launch                 import LaunchDescription
from launch_ros.actions     import Node


def generate_launch_description():

    node_dashboard = Node(
        name       = 'dashboard',
        package    = 'project',
        executable = 'dashboard',
        output     = 'screen')

    return LaunchDescription([
        node_dashboard,
    ])
