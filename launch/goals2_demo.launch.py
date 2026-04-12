"""
Launch wheelcontrol and testdrive together.

Testdrive opens in an xterm window on the VNC display (:1).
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

    node_testdrive = Node(
        package    = 'manual',
        executable = 'testdrive',
        output     = 'screen',
        prefix     = 'xterm -e',
        additional_env = {'DISPLAY': ':1'})

    return LaunchDescription([
        node_wheelcontrol,
        node_testdrive,
    ])
