from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

CHI2_95_2DOF = 5.991464547107979


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class NoiseConfig:
    """Sensor noise standard deviations for IMU, GPS, VIO, and visual landmarks."""

    imu_accel_std: float = 0.25  # m/s^2
    imu_gyro_std: float = 0.03  # rad/s
    gps_pos_std: float = 0.35  # m
    gps_yaw_std: float = 0.05  # rad
    vio_vel_std: float = 0.14  # m/s
    landmark_range_std: float = 0.15  # m
    landmark_bearing_std: float = 0.04  # rad


@dataclass(frozen=True)
class EllipseMetrics:
    rx: float
    ry: float
    angle_rad: float


@dataclass(frozen=True)
class EkfStateSnapshot:
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    position_error_m: float
    covariance_ellipse: EllipseMetrics


class EkfLocaliser2D:
    """2D Extended Kalman Filter over state [x, y, vx, vy, yaw] for GPS vs VIO localisation."""

    def __init__(
        self,
        initial_state: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
        noise: NoiseConfig | None = None,
    ) -> None:
        self.noise = noise or NoiseConfig()
        self.x: npt.NDArray[np.float64] = np.array(initial_state, dtype=np.float64)
        self.x[4] = wrap_angle(float(self.x[4]))
        self.P: npt.NDArray[np.float64] = np.diag([0.04, 0.04, 0.05, 0.05, 0.01]).astype(
            np.float64
        )
        self._eye5: npt.NDArray[np.float64] = np.eye(5, dtype=np.float64)

    def reset(
        self,
        initial_state: tuple[float, float, float, float, float],
        noise: NoiseConfig | None = None,
    ) -> None:
        if noise is not None:
            self.noise = noise
        self.x = np.array(initial_state, dtype=np.float64)
        self.x[4] = wrap_angle(float(self.x[4]))
        self.P = np.diag([0.04, 0.04, 0.05, 0.05, 0.01]).astype(np.float64)

    def set_noise(self, noise: NoiseConfig) -> None:
        self.noise = noise

    def predict(self, ax_body: float, ay_body: float, gyro_z: float, dt: float) -> None:
        """Propagate state and covariance using body-frame IMU accelerations and yaw rate."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        x, y, vx, vy, yaw = (
            float(self.x[0]),
            float(self.x[1]),
            float(self.x[2]),
            float(self.x[3]),
            float(self.x[4]),
        )
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        ax_w = ax_body * cos_y - ay_body * sin_y
        ay_w = ax_body * sin_y + ay_body * cos_y
        half_dt2 = 0.5 * dt * dt

        self.x[0] = x + vx * dt + half_dt2 * ax_w
        self.x[1] = y + vy * dt + half_dt2 * ay_w
        self.x[2] = vx + ax_w * dt
        self.x[3] = vy + ay_w * dt
        self.x[4] = wrap_angle(yaw + gyro_z * dt)

        F = np.eye(5, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        F[0, 4] = -half_dt2 * ay_w
        F[1, 4] = half_dt2 * ax_w
        F[2, 4] = -dt * ay_w
        F[3, 4] = dt * ax_w

        # Input noise Jacobian maps body IMU noise into world-frame state uncertainty.
        G = np.zeros((5, 3), dtype=np.float64)
        G[0, 0] = half_dt2 * cos_y
        G[0, 1] = -half_dt2 * sin_y
        G[1, 0] = half_dt2 * sin_y
        G[1, 1] = half_dt2 * cos_y
        G[2, 0] = dt * cos_y
        G[2, 1] = -dt * sin_y
        G[3, 0] = dt * sin_y
        G[3, 1] = dt * cos_y
        G[4, 2] = dt

        accel_var = max(self.noise.imu_accel_std, 1e-3) ** 2
        gyro_var = max(self.noise.imu_gyro_std, 1e-4) ** 2
        u_cov = np.diag([accel_var, accel_var, gyro_var])

        # Small floor accounts for unmodeled vibration and discretization drag.
        q_floor = np.diag([1e-5, 1e-5, 1e-4, 1e-4, 1e-6]) * dt
        Q = G @ u_cov @ G.T + q_floor

        P_next = F @ self.P @ F.T + Q
        self.P = 0.5 * (P_next + P_next.T)

    def _joseph_update(
        self,
        innovation: npt.NDArray[np.float64],
        H: npt.NDArray[np.float64],
        R: npt.NDArray[np.float64],
    ) -> None:
        S = H @ self.P @ H.T + R
        # Solve S * K^T = H * P for numerical stability without explicit matrix inversion.
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ innovation
        self.x[4] = wrap_angle(float(self.x[4]))
        ikh = self._eye5 - K @ H
        P_new = ikh @ self.P @ ikh.T + K @ R @ K.T
        self.P = 0.5 * (P_new + P_new.T)

    def update_gps(
        self,
        z_x: float,
        z_y: float,
        z_yaw: float | None = None,
    ) -> None:
        """Fuse absolute GPS position (and optional compass yaw) keeping covariance bounded."""
        pos_var = max(self.noise.gps_pos_std, 1e-3) ** 2
        if z_yaw is None:
            H = np.zeros((2, 5), dtype=np.float64)
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            R = np.diag([pos_var, pos_var])
            innovation = np.array([z_x - self.x[0], z_y - self.x[1]], dtype=np.float64)
        else:
            yaw_var = max(self.noise.gps_yaw_std, 1e-3) ** 2
            H = np.zeros((3, 5), dtype=np.float64)
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            H[2, 4] = 1.0
            R = np.diag([pos_var, pos_var, yaw_var])
            innovation = np.array(
                [z_x - self.x[0], z_y - self.x[1], wrap_angle(z_yaw - float(self.x[4]))],
                dtype=np.float64,
            )
        self._joseph_update(innovation, H, R)

    def update_vio(self, z_vx_body: float, z_vy_body: float) -> None:
        """Fuse body-frame VIO velocity; global (x, y) remains unobservable and drifts."""
        vx = float(self.x[2])
        vy = float(self.x[3])
        yaw = float(self.x[4])
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        pred_vx_b = vx * cos_y + vy * sin_y
        pred_vy_b = -vx * sin_y + vy * cos_y

        H = np.zeros((2, 5), dtype=np.float64)
        H[0, 2] = cos_y
        H[0, 3] = sin_y
        H[0, 4] = pred_vy_b
        H[1, 2] = -sin_y
        H[1, 3] = cos_y
        H[1, 4] = -pred_vx_b

        vel_var = max(self.noise.vio_vel_std, 1e-3) ** 2
        R = np.diag([vel_var, vel_var])
        innovation = np.array([z_vx_body - pred_vx_b, z_vy_body - pred_vy_b], dtype=np.float64)
        self._joseph_update(innovation, H, R)

    def update_landmark_loop_closure(
        self,
        landmark_x: float,
        landmark_y: float,
        measured_range: float,
        measured_bearing: float,
    ) -> bool:
        """Correct accumulated VIO drift via a nonlinear range-bearing visual landmark fix."""
        dx = landmark_x - float(self.x[0])
        dy = landmark_y - float(self.x[1])
        q = dx * dx + dy * dy
        if q < 1e-4 or measured_range <= 0.0:
            return False

        pred_range = math.sqrt(q)
        pred_bearing = wrap_angle(math.atan2(dy, dx) - float(self.x[4]))

        H = np.zeros((2, 5), dtype=np.float64)
        H[0, 0] = -dx / pred_range
        H[0, 1] = -dy / pred_range
        H[1, 0] = dy / q
        H[1, 1] = -dx / q
        H[1, 4] = -1.0

        R = np.diag(
            [
                max(self.noise.landmark_range_std, 1e-3) ** 2,
                max(self.noise.landmark_bearing_std, 1e-3) ** 2,
            ]
        )
        innovation = np.array(
            [measured_range - pred_range, wrap_angle(measured_bearing - pred_bearing)],
            dtype=np.float64,
        )
        self._joseph_update(innovation, H, R)
        return True

    def covariance_ellipse(self) -> EllipseMetrics:
        """Compute 95% confidence ellipse semi-axes (rx, ry) and orientation from P[0:2, 0:2]."""
        cov_xy = 0.5 * (self.P[0:2, 0:2] + self.P[0:2, 0:2].T)
        eigvals, eigvecs = np.linalg.eigh(cov_xy)
        # eigh returns eigenvalues in ascending order; swap so index 0 is the major axis.
        major_val = max(float(eigvals[1]), 1e-9)
        minor_val = max(float(eigvals[0]), 1e-9)
        major_vec = eigvecs[:, 1]
        angle = math.atan2(float(major_vec[1]), float(major_vec[0]))
        return EllipseMetrics(
            rx=math.sqrt(CHI2_95_2DOF * major_val),
            ry=math.sqrt(CHI2_95_2DOF * minor_val),
            angle_rad=angle,
        )

    def position_error(self, true_x: float, true_y: float) -> float:
        return math.hypot(float(self.x[0]) - true_x, float(self.x[1]) - true_y)

    def snapshot(self, true_x: float, true_y: float) -> EkfStateSnapshot:
        return EkfStateSnapshot(
            x=float(self.x[0]),
            y=float(self.x[1]),
            vx=float(self.x[2]),
            vy=float(self.x[3]),
            yaw=float(self.x[4]),
            position_error_m=self.position_error(true_x, true_y),
            covariance_ellipse=self.covariance_ellipse(),
        )


def simulate_sensor_measurements(
    rng: np.random.Generator,
    true_state: tuple[float, float, float, float, float],
    true_ax_body: float,
    true_ay_body: float,
    true_gyro_z: float,
    noise: NoiseConfig,
    gyro_bias: float = 0.008,
    accel_bias_x: float = 0.04,
    accel_bias_y: float = -0.03,
) -> dict[str, float]:
    """Generate noisy IMU, GPS, and body-frame VIO readings from ground truth kinematics."""
    tx, ty, tvx, tvy, tyaw = true_state
    cos_y = math.cos(tyaw)
    sin_y = math.sin(tyaw)
    true_vx_body = tvx * cos_y + tvy * sin_y
    true_vy_body = -tvx * sin_y + tvy * cos_y

    return {
        "imu_ax": true_ax_body + accel_bias_x + float(rng.normal(0.0, noise.imu_accel_std)),
        "imu_ay": true_ay_body + accel_bias_y + float(rng.normal(0.0, noise.imu_accel_std)),
        "imu_gyro_z": true_gyro_z + gyro_bias + float(rng.normal(0.0, noise.imu_gyro_std)),
        "gps_x": tx + float(rng.normal(0.0, noise.gps_pos_std)),
        "gps_y": ty + float(rng.normal(0.0, noise.gps_pos_std)),
        "gps_yaw": wrap_angle(tyaw + float(rng.normal(0.0, noise.gps_yaw_std))),
        "vio_vx_body": true_vx_body + float(rng.normal(0.0, noise.vio_vel_std)),
        "vio_vy_body": true_vy_body + float(rng.normal(0.0, noise.vio_vel_std)),
    }
