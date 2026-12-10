"""ROS 2 Humble GPS-denied 2D EKF fusion node for IMU + VIO odometry.

Subscribes:
  - /imu/data (sensor_msgs/Imu, Best Effort QoS)
  - /vio/odom (nav_msgs/Odometry, Best Effort QoS)

Publishes:
  - /aeronav/estimated_pose (geometry_msgs/PoseWithCovarianceStamped)
  - TF2 dynamic transform: odom -> base_link
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class VioEkfNode(Node):
    def __init__(self) -> None:
        super().__init__("vio_ekf_node")
        self.declare_parameter("imu_accel_std", 0.25)
        self.declare_parameter("imu_gyro_std", 0.03)
        self.declare_parameter("vio_vel_std", 0.14)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")

        self.accel_std = float(self.get_parameter("imu_accel_std").value)
        self.gyro_std = float(self.get_parameter("imu_gyro_std").value)
        self.vio_std = float(self.get_parameter("vio_vel_std").value)
        self.odom_frame = str(self.get_parameter("odom_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)

        # State [x, y, vx, vy, yaw] and covariance P.
        self.x = np.zeros(5, dtype=np.float64)
        self.P = np.diag([0.04, 0.04, 0.05, 0.05, 0.01]).astype(np.float64)
        self.eye5 = np.eye(5, dtype=np.float64)
        self.last_imu_sec: float | None = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
        )

        self.create_subscription(Imu, "/imu/data", self._on_imu, sensor_qos)
        self.create_subscription(Odometry, "/vio/odom", self._on_vio, sensor_qos)

        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, "/aeronav/estimated_pose", sensor_qos
        )
        self.tf_broadcaster = TransformBroadcaster(self)
        self.get_logger().info("vio_ekf_node started (fusing /imu/data + /vio/odom)")

    def _on_imu(self, msg: Imu) -> None:
        now_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        if self.last_imu_sec is None:
            self.last_imu_sec = now_sec
            return
        dt = now_sec - self.last_imu_sec
        self.last_imu_sec = now_sec
        if dt <= 0.0 or dt > 0.5:
            return

        ax_b = float(msg.linear_acceleration.x)
        ay_b = float(msg.linear_acceleration.y)
        gyro_z = float(msg.angular_velocity.z)

        yaw = float(self.x[4])
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        ax_w = ax_b * cos_y - ay_b * sin_y
        ay_w = ax_b * sin_y + ay_b * cos_y
        half_dt2 = 0.5 * dt * dt

        self.x[0] += self.x[2] * dt + half_dt2 * ax_w
        self.x[1] += self.x[3] * dt + half_dt2 * ay_w
        self.x[2] += ax_w * dt
        self.x[3] += ay_w * dt
        self.x[4] = wrap_angle(yaw + gyro_z * dt)

        F = np.eye(5, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        F[0, 4] = -half_dt2 * ay_w
        F[1, 4] = half_dt2 * ax_w
        F[2, 4] = -dt * ay_w
        F[3, 4] = dt * ax_w

        G = np.zeros((5, 3), dtype=np.float64)
        G[0, 0], G[0, 1] = half_dt2 * cos_y, -half_dt2 * sin_y
        G[1, 0], G[1, 1] = half_dt2 * sin_y, half_dt2 * cos_y
        G[2, 0], G[2, 1] = dt * cos_y, -dt * sin_y
        G[3, 0], G[3, 1] = dt * sin_y, dt * cos_y
        G[4, 2] = dt

        accel_var = max(self.accel_std, 1e-3) ** 2
        gyro_var = max(self.gyro_std, 1e-4) ** 2
        Q = G @ np.diag([accel_var, accel_var, gyro_var]) @ G.T
        P_next = F @ self.P @ F.T + Q + np.diag([1e-5, 1e-5, 1e-4, 1e-4, 1e-6]) * dt
        self.P = 0.5 * (P_next + P_next.T)
        self._publish_pose_and_tf()

    def _on_vio(self, msg: Odometry) -> None:
        z_vx_b = float(msg.twist.twist.linear.x)
        z_vy_b = float(msg.twist.twist.linear.y)

        vx, vy, yaw = float(self.x[2]), float(self.x[3]), float(self.x[4])
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        pred_vx_b = vx * cos_y + vy * sin_y
        pred_vy_b = -vx * sin_y + vy * cos_y

        H = np.zeros((2, 5), dtype=np.float64)
        H[0, 2], H[0, 3], H[0, 4] = cos_y, sin_y, pred_vy_b
        H[1, 2], H[1, 3], H[1, 4] = -sin_y, cos_y, -pred_vx_b

        vio_var = max(self.vio_std, 1e-3) ** 2
        R = np.diag([vio_var, vio_var])
        innov = np.array([z_vx_b - pred_vx_b, z_vy_b - pred_vy_b], dtype=np.float64)
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T

        self.x = self.x + K @ innov
        self.x[4] = wrap_angle(float(self.x[4]))
        ikh = self.eye5 - K @ H
        P_new = ikh @ self.P @ ikh.T + K @ R @ K.T
        self.P = 0.5 * (P_new + P_new.T)
        self._publish_pose_and_tf()

    def _publish_pose_and_tf(self) -> None:
        stamp = self.get_clock().now().to_msg()
        yaw = float(self.x[4])
        qz = math.sin(yaw * 0.5)
        qw = math.cos(yaw * 0.5)

        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = self.odom_frame
        pose_msg.pose.pose.position.x = float(self.x[0])
        pose_msg.pose.pose.position.y = float(self.x[1])
        pose_msg.pose.pose.position.z = 2.5
        pose_msg.pose.pose.orientation.z = qz
        pose_msg.pose.pose.orientation.w = qw

        cov = [0.0] * 36
        cov[0] = float(self.P[0, 0])
        cov[1] = float(self.P[0, 1])
        cov[6] = float(self.P[1, 0])
        cov[7] = float(self.P[1, 1])
        cov[35] = float(self.P[4, 4])
        pose_msg.pose.covariance = cov
        self.pose_pub.publish(pose_msg)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = self.odom_frame
        tf_msg.child_frame_id = self.base_frame
        tf_msg.transform.translation.x = float(self.x[0])
        tf_msg.transform.translation.y = float(self.x[1])
        tf_msg.transform.translation.z = 2.5
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(tf_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VioEkfNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
