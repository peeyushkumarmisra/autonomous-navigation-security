# patrol.launch.py: steps C3 and C4; starts everything and sends the robot on its patrol.
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from navigate.maps.build import MAPS_DIR
from patrol_showcase.settings import load_sim_settings, read_section

SHARE = Path(get_package_share_directory("patrol_showcase"))


def start(context):
    """Purpose: gives both nodes the same map file and their numbers from params.yaml."""
    map_file = {"map_file": str(MAPS_DIR / f"{LaunchConfiguration('map').perform(context)}.yaml")}
    visits = read_section("inspector")
    visits.pop("grade_rounds")
    return [
        Node(
            package="patrol_showcase",
            executable="inspect_node.py",
            parameters=[map_file, visits],
            output="screen",
        ),
        Node(
            package="patrol_drive",
            executable="planner_node",
            parameters=[map_file, read_section("planner"), {"use_sim_time": True}],
            output="screen",
        ),
    ]


def generate_launch_description():
    """Purpose: what "ros2 launch" calls."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("map", default_value=load_sim_settings().map_name),
            DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("sensor_prefix", default_value=""),
            IncludeLaunchDescription(str(SHARE / "launch" / "nav.launch.py")),
            OpaqueFunction(function=start),
        ]
    )
