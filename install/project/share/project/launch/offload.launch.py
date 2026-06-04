"""
Launch all nodes offloaded onto an external laptop:
  - rviz2             (viewbot.rviz)
  - brain             (strategy / waypoint selection)
  - map_server + lifecycle_manager
  - plan              (planner + merged MPC -- the planning brain)
  - dashboard         (FastAPI + WS on :9876 -- live telemetry browser UI)

    ros2 launch project offload.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch             import LaunchDescription
from launch.actions     import Shutdown
from launch_ros.actions import Node

from project.config import MAP_CONFIG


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
        arguments  = ['-d', rvizcfg, '--ros-args', '--log-level', 'rviz:=WARN'],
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


    # Merged planning brain (PRM planner + MPC). Was a separate trajopt node
    # + a plan node on the Pi; now one node, offboarded here.
    node_plan = Node(
        name       = 'plan',
        package    = 'project',
        executable = 'plan',
        output     = 'screen',
        on_exit    = Shutdown())

    # Dashboard: FastAPI + WS on :9876. Lives offboard (laptop) so the browser
    # UI runs without paying for HTTP I/O on the Pi.
    node_dashboard = Node(
        name       = 'dashboard',
        package    = 'project',
        executable = 'dashboard',
        output     = 'screen',
        on_exit    = Shutdown())

    node_brain = Node(
        name       = 'brain',
        package    = 'project',
        executable = 'brain',
        output     = 'screen',
        on_exit    = Shutdown())

    return LaunchDescription([
        node_rviz,
        node_map_server,
        node_lifecycle,
        node_brain,
        node_plan,
        node_dashboard,
    ])
