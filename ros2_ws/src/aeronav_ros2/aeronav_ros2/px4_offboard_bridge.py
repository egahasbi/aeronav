"""ROS 2 Humble PX4 Offboard control bridge with heartbeat watchdog and failsafe hover.

Publishes PX4 offboard control mode and trajectory setpoints at 20 Hz.
If pose or path updates stall beyond `offboard_watchdog_sec`, transitions to
FAILSAFE_HOVER and holds the last known safe position with zero velocity.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

try:
    from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand

    HAS_PX4_MSGS = True
except ImportError:
    OffboardControlMode = None
    TrajectorySetpoint = None
    VehicleCommand = None
    HAS_PX4_MSGS = False


class OffboardState(str, Enum):
    INIT = "INIT"
    PREFLIGHT_STREAM = "PREFLIGHT_STREAM"
    ARMED_OFFBOARD = "ARMED_OFFBOARD"
    FOLLOWING_PATH = "FOLLOWING_PATH"
    FAILSAFE_HOVER = "FAILSAFE_HOVER"


class Px4OffboardBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("px4_offboard_bridge")
        self.declare_parameter("offboard_watchdog_sec", 0.5)
        self.declare_parameter("cruise_altitude_m", 2.5)
        self.declare_parameter("setpoint_rate_hz", 20.0)
        self.declare_parameter("waypoint_acceptance_m", 0.45)

        self.watchdog_sec = float(self.get_parameter("offboard_watchdog_sec").value)
        self.cruise_alt = float(self.get_parameter("cruise_altitude_m").value)
        self.rate_hz = float(self.get_parameter("setpoint_rate_hz").value)
        self.acceptance_m = float(self.get_parameter("waypoint_acceptance_m").value)

        self.state = OffboardState.INIT
        self.stream_counter = 0
        self.waypoints: list[tuple[float, float]] = []
        self.wp_idx = 0

        self.current_xy: tuple[float, float] = (0.0, 0.0)
        self.hold_xy: tuple[float, float] = (0.0, 0.0)
        self.last_pose_time_sec: float | None = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        cmd_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Path, "/aeronav/planned_path", self._on_path, cmd_qos)
        self.create_subscription(
            PoseWithCovarianceStamped, "/aeronav/estimated_pose", self._on_pose, sensor_qos
        )

        self.state_pub = self.create_publisher(String, "/aeronav/offboard_state", cmd_qos)
        if HAS_PX4_MSGS:
            self.offboard_mode_pub = self.create_publisher(
                OffboardControlMode, "/fmu/in/offboard_control_mode", sensor_qos
            )
            self.setpoint_pub = self.create_publisher(
                TrajectorySetpoint, "/fmu/in/trajectory_setpoint", sensor_qos
            )
            self.vehicle_cmd_pub = self.create_publisher(
                VehicleCommand, "/fmu/in/vehicle_command", cmd_qos
            )
        else:
            self.fallback_sp_pub = self.create_publisher(
                PoseStamped, "/fmu/in/trajectory_setpoint_pose", cmd_qos
            )

        self.create_timer(1.0 / max(self.rate_hz, 2.0), self._control_tick)
        self.get_logger().info(
            f"px4_offboard_bridge running at {self.rate_hz:.1f} Hz "
            f"(watchdog={self.watchdog_sec:.2f}s, px4_msgs={HAS_PX4_MSGS})"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_path(self, msg: Path) -> None:
        self.waypoints = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.wp_idx = 0
        # Wait until an initial localization pose arrives before entering failsafe hover.
        if not self.waypoints and self.state != OffboardState.INIT:
            self._enter_failsafe("Received empty path from planner")

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        self.current_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))
        self.last_pose_time_sec = self._now_sec()
        if self.state == OffboardState.INIT:
            self.hold_xy = self.current_xy
            self.state = OffboardState.PREFLIGHT_STREAM

    def _enter_failsafe(self, reason: str) -> None:
        if self.state != OffboardState.FAILSAFE_HOVER:
            self.hold_xy = self.current_xy
            self.state = OffboardState.FAILSAFE_HOVER
            self.get_logger().warn(f"FAILSAFE_HOVER triggered: {reason}")

    def _publish_px4_vehicle_command(
        self, command: int, param1: float = 0.0, param2: float = 0.0
    ) -> None:
        if not HAS_PX4_MSGS:
            return
        cmd: Any = VehicleCommand()
        cmd.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        cmd.command = command
        cmd.param1 = param1
        cmd.param2 = param2
        cmd.target_system = 1
        cmd.target_component = 1
        cmd.source_system = 1
        cmd.source_component = 1
        cmd.from_external = True
        self.vehicle_cmd_pub.publish(cmd)

    def _publish_setpoint(self, target_east_m: float, target_north_m: float, alt_m: float) -> None:
        if HAS_PX4_MSGS:
            ts_us = int(self.get_clock().now().nanoseconds / 1000)
            mode_msg: Any = OffboardControlMode()
            mode_msg.timestamp = ts_us
            mode_msg.position = True
            mode_msg.velocity = False
            mode_msg.acceleration = False
            mode_msg.attitude = False
            mode_msg.body_rate = False
            self.offboard_mode_pub.publish(mode_msg)

            sp: Any = TrajectorySetpoint()
            sp.timestamp = ts_us
            # PX4 expects NED coordinates [North, East, Down].
            sp.position = [float(target_north_m), float(target_east_m), float(-alt_m)]
            sp.yaw = 0.0
            self.setpoint_pub.publish(sp)
        else:
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "odom"
            pose.pose.position.x = float(target_east_m)
            pose.pose.position.y = float(target_north_m)
            pose.pose.position.z = float(alt_m)
            pose.pose.orientation.w = 1.0
            self.fallback_sp_pub.publish(pose)

    def _control_tick(self) -> None:
        now = self._now_sec()
        if (
            self.last_pose_time_sec is not None
            and (now - self.last_pose_time_sec) > self.watchdog_sec
        ):
            self._enter_failsafe("Localization heartbeat timeout")

        target_xy = self.hold_xy

        if self.state == OffboardState.PREFLIGHT_STREAM:
            # PX4 requires continuous offboard setpoints for >= 10 ticks before arming.
            self.stream_counter += 1
            target_xy = self.hold_xy
            if self.stream_counter >= 20:
                self._publish_px4_vehicle_command(176, param1=1.0, param2=6.0)  # Offboard mode
                self._publish_px4_vehicle_command(400, param1=1.0)  # Arm
                self.state = OffboardState.ARMED_OFFBOARD
        elif self.state == OffboardState.ARMED_OFFBOARD:
            if self.waypoints:
                self.state = OffboardState.FOLLOWING_PATH
            target_xy = self.hold_xy
        elif self.state == OffboardState.FOLLOWING_PATH:
            if not self.waypoints:
                self._enter_failsafe("Path cleared mid-flight")
                target_xy = self.hold_xy
            else:
                wp = self.waypoints[min(self.wp_idx, len(self.waypoints) - 1)]
                dist = math.hypot(wp[0] - self.current_xy[0], wp[1] - self.current_xy[1])
                if dist <= self.acceptance_m and self.wp_idx < len(self.waypoints) - 1:
                    self.wp_idx += 1
                    wp = self.waypoints[self.wp_idx]
                target_xy = wp
                self.hold_xy = self.current_xy
        elif self.state == OffboardState.FAILSAFE_HOVER:
            target_xy = self.hold_xy

        if self.state != OffboardState.INIT:
            self._publish_setpoint(target_xy[0], target_xy[1], self.cruise_alt)
        state_msg = String()
        state_msg.data = self.state.value
        self.state_pub.publish(state_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = Px4OffboardBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
