# nav.launch.py: step C2; starts the simulator, the motion filter and the six Nav2 nodes the patrol
# needs. Nav2's own launch file starts four more, for docking and other jobs it doesn't have here.
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

from navigate.maps.build import MAPS_DIR
from navigate.maps.mapfile import load_map
from navigate.params import load_map_params
from patrol_showcase.settings import load_sim_settings
from patrol_showcase.world import start_pose

SHARE = Path(get_package_share_directory("patrol_showcase"))
CLOCK = {"use_sim_time": True}
GYRO_FRAME = "turtlebot3_burger/imu_link/tb3_imu"

# --- Package and class of each node, in the order Nav2 wakes them up ---
NODES = {
    "map_server": ("nav2_map_server", "nav2_map_server::MapServer"),
    "amcl": ("nav2_amcl", "nav2_amcl::AmclNode"),
    "planner_server": ("nav2_planner", "nav2_planner::PlannerServer"),
    "controller_server": ("nav2_controller", "nav2_controller::ControllerServer"),
    "behavior_server": ("nav2_behaviors", "behavior_server::BehaviorServer"),
    "bt_navigator": ("nav2_bt_navigator", "nav2_bt_navigator::BtNavigator"),
}


def start(context):
    """Purpose: the robot's start position comes from the map file, so nobody types it twice."""
    map_file = MAPS_DIR / f"{LaunchConfiguration('map').perform(context)}.yaml"
    x_m, y_m, yaw = start_pose(load_map(map_file), load_map_params().cell_size_m)
    own = {
        "map_server": {"yaml_filename": str(map_file)},
        "amcl": {"initial_pose.x": x_m, "initial_pose.y": y_m, "initial_pose.yaw": yaw},
    }
    settings = str(SHARE / "config" / "nav2.yaml")
    manager = {"autostart": True, "node_names": list(NODES)}
    # --- All of Nav2 in one process. As separate programs they sometimes miss each other's answers
    # --- on a busy computer, and then the robot never starts
    nav2 = ComposableNodeContainer(
        package="rclcpp_components",
        executable="component_container_isolated",
        name="nav2",
        namespace="",
        parameters=[settings, CLOCK],
        composable_node_descriptions=[
            *(
                ComposableNode(
                    package=package,
                    plugin=plugin,
                    name=name,
                    parameters=[settings, CLOCK, own.get(name, {})],
                )
                for name, (package, plugin) in NODES.items()
            ),
            ComposableNode(
                package="nav2_lifecycle_manager",
                plugin="nav2_lifecycle_manager::LifecycleManager",
                name="lifecycle_manager",
                parameters=[CLOCK, manager],
            ),
        ],
    )
    # --- Wheels and gyro together; Gazebo calls the gyro's frame by a name ROS doesn't know ---
    motion = [
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            parameters=[str(SHARE / "config" / "ekf.yaml"), CLOCK],
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=["--frame-id", "imu_link", "--child-frame-id", GYRO_FRAME],
            parameters=[CLOCK],
        ),
    ]
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", str(SHARE / "config" / "patrol.rviz")],
        parameters=[CLOCK],
    )
    return [
        *motion,
        nav2,
        *([rviz] if LaunchConfiguration("gui").perform(context) == "true" else []),
    ]


def generate_launch_description():
    """Purpose: what "ros2 launch" calls."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("map", default_value=load_sim_settings().map_name),
            DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("sensor_prefix", default_value=""),
            IncludeLaunchDescription(str(SHARE / "launch" / "sim.launch.py")),
            OpaqueFunction(function=start),
        ]
    )
