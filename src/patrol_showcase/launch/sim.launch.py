# sim.launch.py: step C1; opens Gazebo with the world of one map and puts the TurtleBot3 in it.
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from navigate.maps.build import MAPS_DIR
from patrol_showcase.settings import load_sim_settings
from patrol_showcase.world import make_world

# --- Robot ---
ROBOT = "turtlebot3_burger"
TURTLEBOT = Path(get_package_share_directory("turtlebot3_gazebo"))
GAZEBO_LAUNCH = Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py"
# these two go through the trickster in step C5, so it can fake them
FAKEABLE = ("odom", "imu")


def start(context):
    """Purpose: needs the map's name, which is only known once launch has read the arguments."""
    settings = load_sim_settings()
    world_file, (x_m, y_m, yaw) = make_world(
        MAPS_DIR / f"{LaunchConfiguration('map').perform(context)}.yaml"
    )
    gui = LaunchConfiguration("gui").perform(context) == "true"
    prefix = LaunchConfiguration("sensor_prefix").perform(context)
    urdf = (TURTLEBOT / "urdf" / f"{ROBOT}.urdf").read_text(encoding="utf-8")
    # --- Gazebo ---
    flags = "-r" if gui else "-r -s --headless-rendering"
    gazebo = IncludeLaunchDescription(
        str(GAZEBO_LAUNCH),
        launch_arguments={"gz_args": f"{flags} {world_file}", "on_exit_shutdown": "true"}.items(),
    )
    robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-name", ROBOT, "-file", str(TURTLEBOT / "models" / ROBOT / "model.sdf")]
        + ["-x", str(x_m), "-y", str(y_m), "-z", str(settings.spawn_height_m), "-Y", str(yaw)],
    )
    # --- Gazebo topics to ROS topics ---
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": str(TURTLEBOT / "params" / f"{ROBOT}_bridge.yaml")}],
        # Gazebo's own position from the wheels is put aside; nav.launch.py makes a better one
        remappings=[("tf", "gazebo_tf"), *((topic, f"{prefix}{topic}") for topic in FAKEABLE)],
    )
    # --- Where the robot's parts are ---
    body = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"use_sim_time": True, "robot_description": urdf}],
    )
    return [gazebo, robot, bridge, body]


def generate_launch_description():
    """Purpose: what "ros2 launch" calls."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("map", default_value=load_sim_settings().map_name),
            DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("sensor_prefix", default_value=""),
            AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(TURTLEBOT / "models")),
            OpaqueFunction(function=start),
        ]
    )
