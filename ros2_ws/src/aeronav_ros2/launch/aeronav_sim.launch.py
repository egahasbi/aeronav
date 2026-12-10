"""ROS 2 Humble launch file starting VIO EKF, A* planner, and PX4 offboard bridge nodes."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    inflation_arg = DeclareLaunchArgument("inflation_radius", default_value="1")
    watchdog_arg = DeclareLaunchArgument("offboard_watchdog_sec", default_value="0.5")
    cruise_alt_arg = DeclareLaunchArgument("cruise_altitude_m", default_value="2.5")

    vio_ekf_node = Node(
        package="aeronav_ros2",
        executable="vio_ekf_node",
        name="vio_ekf_node",
        output="screen",
        parameters=[
            {"imu_accel_std": 0.25},
            {"imu_gyro_std": 0.03},
            {"vio_vel_std": 0.14},
            {"odom_frame": "odom"},
            {"base_frame": "base_link"},
        ],
    )

    planner_node = Node(
        package="aeronav_ros2",
        executable="a_star_planner_node",
        name="a_star_planner_node",
        output="screen",
        parameters=[
            {
                "inflation_radius": ParameterValue(
                    LaunchConfiguration("inflation_radius"), value_type=int
                )
            },
            {"goal_x_m": 22.0},
            {"goal_y_m": 22.0},
            {"map_frame": "odom"},
        ],
    )

    px4_bridge_node = Node(
        package="aeronav_ros2",
        executable="px4_offboard_bridge",
        name="px4_offboard_bridge",
        output="screen",
        parameters=[
            {
                "offboard_watchdog_sec": ParameterValue(
                    LaunchConfiguration("offboard_watchdog_sec"), value_type=float
                )
            },
            {
                "cruise_altitude_m": ParameterValue(
                    LaunchConfiguration("cruise_altitude_m"), value_type=float
                )
            },
            {"setpoint_rate_hz": 20.0},
            {"waypoint_acceptance_m": 0.45},
        ],
    )

    return LaunchDescription(
        [
            inflation_arg,
            watchdog_arg,
            cruise_alt_arg,
            vio_ekf_node,
            planner_node,
            px4_bridge_node,
        ]
    )
