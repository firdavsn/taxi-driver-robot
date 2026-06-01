"""
Launch the full drive system including autonomous driving:
  - wheelcontrolplus  (low-level wheel loop + /stationary)
  - odometry          (/cmd_vel -> /wheel_command; /wheel_state -> /odom + TF)
  - autodrive         (/odom + /goal_pose + /scan -> /cmd_vel)
  - localize, detect
  - robot_state_publisher (URDF -> TF)

The planning brain (plan = planner + merged MPC) is offboarded -- launched by
offload.launch.py when OFFLOAD, or added below when OFFLOAD=False.

    ros2 launch project drivesystem.launch.py

Lidar: NOT launched here. Per Goals4 1.3 Option 3 (preferred), start once
after boot with ros2 launch shared169 lidar.launch.py -- it autostarts/stops
with subscribers and waits for IMU calibration before spinning.
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch             import LaunchDescription
from launch.actions     import Shutdown
from launch_ros.actions import Node

from project.config import MAP_CONFIG

OFFLOAD = True # Whether to offload to external laptop
# Additional nodes launched when not offloading (else see offload.launch.py):
#   - rviz2
#   - nav2_map_server
#   - nav2_lifecycle_manager
#   - plan (planner + merged MPC)


def generate_launch_description():

    # URDF (from bot_description) + RViz config (from this pkg).
    urdf    = os.path.join(pkgdir('bot_description'), 'urdf/round169bot.urdf')
    rvizcfg = os.path.join(pkgdir('project'),         'rviz/viewbot.rviz')

    with open(urdf, 'r') as file:
        robot_description = file.read()

    node_wheelcontrol = Node(
        name       = 'wheelcontrol',
        package    = 'project',
        executable = 'wheelcontrol',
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

    node_detect = Node(
        name       = 'detect',
        package    = 'project',
        executable = 'detect',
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
        node_detect,
        node_autodrive,
        node_robot_state_publisher
    ]

    if not OFFLOAD:
        node_rviz = Node(
            name       = 'rviz',
            package    = 'rviz2',
            executable = 'rviz2',
            output     = 'screen',
            arguments  = ['-d', rvizcfg],
            on_exit    = Shutdown())
        
        node_plan = Node(
            name       = 'plan',
            package    = 'project',
            executable = 'plan',
            output     = 'screen',
            on_exit    = Shutdown())

        node_brain = Node(
            name       = 'brain',
            package    = 'project',
            executable = 'brain',
            output     = 'screen',
            on_exit    = Shutdown())
        
        ####### Map Server and Lifecycle Manager #############################

        # Single source of truth: edit MAP_CONFIG.map_file in project/config.py.
        mapfile = os.path.join(pkgdir('shared169'), MAP_CONFIG.map_file)

        # The map server publishes an existing map.  It is part of the
        # navigation stack, which requires a lifecycle manager to start.
        node_map_server = Node(
            name       = 'map_server',
            package    = 'nav2_map_server',
            executable = 'map_server',
            output     = 'screen',
            parameters = [{'yaml_filename': mapfile},
                        {'topic_name':    "map"},
                        {'frame_id':      "map"}])

        # The Lifecycle manager allows for a smooth bring-up and shutdown
        # of many components, in this case just the map server.
        node_lifecycle = Node(
            name       = 'lifecycle_manager_localization',
            package    = 'nav2_lifecycle_manager',
            executable = 'lifecycle_manager',
            output     = 'screen',
            parameters = [{'autostart':    True},
                        {'node_names':   ['map_server']}])
        
        ###############################################################
        nodes += [node_rviz, node_map_server, node_lifecycle, node_plan]

    return LaunchDescription(nodes)
