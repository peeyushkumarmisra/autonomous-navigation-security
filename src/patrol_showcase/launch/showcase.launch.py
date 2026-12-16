# showcase.launch.py: step C5; the whole showcase: the patrol, a trickster that can fake the wheels
# or the gyro, and a monitor that stops the robot when it notices.
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from core.config import RESULTS_DIR
from patrol_showcase.settings import load_sim_settings, read_section

SHARE = Path(get_package_share_directory("patrol_showcase"))
CLOCK = {"use_sim_time": True}
ATTACKS = ["none", "wheel_drift", "wheel_freeze", "gyro_drift", "gyro_freeze"]


def generate_launch_description():
    """Purpose: what "ros2 launch" calls."""
    trickster = Node(
        package="patrol_drive",
        executable="trickster_node",
        parameters=[CLOCK, read_section("trickster"), {"attack": LaunchConfiguration("attack")}],
        output="screen",
    )
    monitor = Node(
        package="patrol_drive",
        executable="monitor_node",
        parameters=[
            CLOCK,
            read_section("monitor"),
            {"log_file": str(RESULTS_DIR / "c5_scores.csv")},
        ],
        output="screen",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("map", default_value=load_sim_settings().map_name),
            DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("attack", default_value="none", choices=ATTACKS),
            # Gazebo's wheels and gyro now go to the trickster, and only it talks to the robot
            IncludeLaunchDescription(
                str(SHARE / "launch" / "patrol.launch.py"),
                launch_arguments={"sensor_prefix": "raw/"}.items(),
            ),
            trickster,
            monitor,
        ]
    )
