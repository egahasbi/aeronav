from __future__ import annotations

import math

import numpy as np
import pytest
from app.localisation import (
    EkfLocaliser2D,
    NoiseConfig,
    simulate_sensor_measurements,
    wrap_angle,
)


def _run_trajectory(
    gps_denied: bool, steps: int = 160, seed: int = 7
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    noise = NoiseConfig(imu_accel_std=0.3, imu_gyro_std=0.04, gps_pos_std=0.35, vio_vel_std=0.18)
    ekf = EkfLocaliser2D(initial_state=(0.0, 0.0, 1.5, 0.0, 0.0), noise=noise)

    dt = 0.1
    tx, ty, tvx, tvy, tyaw = 0.0, 0.0, 1.5, 0.0, 0.0
    errors: list[float] = []
    major_axes: list[float] = []

    for i in range(steps):
        # Gentle figure-S maneuver with non-zero acceleration and yaw rate.
        true_gyro = 0.25 * math.sin(i * 0.06)
        true_ax_b = 0.2 * math.cos(i * 0.05)
        true_ay_b = 0.0

        cos_y = math.cos(tyaw)
        sin_y = math.sin(tyaw)
        ax_w = true_ax_b * cos_y - true_ay_b * sin_y
        ay_w = true_ax_b * sin_y + true_ay_b * cos_y

        tx += tvx * dt + 0.5 * ax_w * dt * dt
        ty += tvy * dt + 0.5 * ay_w * dt * dt
        tvx += ax_w * dt
        tvy += ay_w * dt
        tyaw = wrap_angle(tyaw + true_gyro * dt)

        meas = simulate_sensor_measurements(
            rng=rng,
            true_state=(tx, ty, tvx, tvy, tyaw),
            true_ax_body=true_ax_b,
            true_ay_body=true_ay_b,
            true_gyro_z=true_gyro,
            noise=noise,
        )
        ekf.predict(meas["imu_ax"], meas["imu_ay"], meas["imu_gyro_z"], dt)
        if gps_denied:
            ekf.update_vio(meas["vio_vx_body"], meas["vio_vy_body"])
        else:
            ekf.update_gps(meas["gps_x"], meas["gps_y"], meas["gps_yaw"])

        snap = ekf.snapshot(tx, ty)
        errors.append(snap.position_error_m)
        major_axes.append(snap.covariance_ellipse.rx)

    return errors, major_axes


def test_ekf_gps_mode_keeps_error_and_covariance_bounded() -> None:
    gps_errors, gps_rx = _run_trajectory(gps_denied=False, steps=180, seed=11)
    rmse = math.sqrt(sum(e * e for e in gps_errors) / len(gps_errors))
    assert rmse < 0.45
    # Covariance reaches steady state and remains tightly bounded under GPS updates.
    assert gps_rx[-1] < 0.75


def test_ekf_gps_denied_vio_accumulates_drift_and_grows_covariance() -> None:
    gps_errors, gps_rx = _run_trajectory(gps_denied=False, steps=180, seed=11)
    vio_errors, vio_rx = _run_trajectory(gps_denied=True, steps=180, seed=11)

    # Unobservable global position causes monotonic covariance growth in GPS-denied VIO mode.
    assert vio_rx[-1] > vio_rx[10] * 2.0
    assert vio_rx[-1] > gps_rx[-1] * 2.0
    gps_rmse = math.sqrt(sum(e * e for e in gps_errors) / len(gps_errors))
    vio_rmse = math.sqrt(sum(e * e for e in vio_errors) / len(vio_errors))
    assert vio_rmse > gps_rmse


def test_landmark_loop_closure_reduces_position_error_and_uncertainty() -> None:
    ekf = EkfLocaliser2D(initial_state=(0.0, 0.0, 0.0, 0.0, 0.0))
    # Simulate dead-reckoning drift and uncertainty inflation.
    for _ in range(40):
        ekf.predict(0.15, -0.05, 0.02, 0.1)
        ekf.update_vio(0.2, 0.0)

    true_x, true_y, true_yaw = 2.0, 1.5, 0.3
    ekf.x[0] = true_x + 1.8
    ekf.x[1] = true_y - 1.2
    ekf.x[4] = true_yaw + 0.15

    err_before = ekf.position_error(true_x, true_y)
    ell_before = ekf.covariance_ellipse()

    # Observe two non-collinear landmarks so both x and y become fully observable.
    lm1 = (5.0, 1.5)
    lm2 = (2.0, 4.5)
    for lx, ly in (lm1, lm2):
        r = math.hypot(lx - true_x, ly - true_y)
        b = wrap_angle(math.atan2(ly - true_y, lx - true_x) - true_yaw)
        assert ekf.update_landmark_loop_closure(lx, ly, r, b) is True

    err_after = ekf.position_error(true_x, true_y)
    ell_after = ekf.covariance_ellipse()
    assert err_after < err_before * 0.5
    assert ell_after.rx < ell_before.rx


def test_ekf_validation_and_ellipse_ordering() -> None:
    ekf = EkfLocaliser2D()
    with pytest.raises(ValueError):
        ekf.predict(0.0, 0.0, 0.0, dt=0.0)

    ell = ekf.covariance_ellipse()
    assert ell.rx >= ell.ry > 0.0
    assert -math.pi <= ell.angle_rad <= math.pi
    assert wrap_angle(3.0 * math.pi) == pytest.approx(-math.pi, abs=1e-9)

    # Yaw wrap continuity across +-pi boundary.
    ekf_wrap = EkfLocaliser2D(initial_state=(0.0, 0.0, 0.0, 0.0, 3.10))
    ekf_wrap.update_gps(0.0, 0.0, -3.10)
    assert abs(abs(float(ekf_wrap.x[4])) - math.pi) < 0.1

    # Non-positive landmark range must be rejected cleanly.
    assert ekf.update_landmark_loop_closure(5.0, 5.0, -1.0, 0.0) is False
