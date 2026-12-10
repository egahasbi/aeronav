from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from pymavlink.dialects.v20 import common as mavlink2

from app.config import settings
from app.localisation import EkfLocaliser2D, NoiseConfig, simulate_sensor_measurements, wrap_angle
from app.mavlink_codec import MavlinkPacketRecord, MavlinkV2Codec, build_qgc_plan, local_xy_to_wgs84
from app.planner import CellCoord, OccupancyGridPlanner, PlanResult
from app.schemas import (
    CovarianceEllipse,
    FlightState,
    GridCell,
    Landmark2D,
    MavlinkPacketOut,
    MissionConfigUpdate,
    Pose2D,
    SimulationSnapshot,
)


@dataclass
class VisualLandmark:
    id: str
    x: float
    y: float
    active: bool = False


class MissionSimulator:
    """Closed-loop autonomous aerial navigation simulator with A*, EKF, and MAVLink v2."""

    def __init__(
        self,
        grid_width: int = settings.grid_width,
        grid_height: int = settings.grid_height,
        cell_size_m: float = settings.cell_size_m,
        seed: int = 42,
    ) -> None:
        self._lock = threading.RLock()
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self.planner = OccupancyGridPlanner(
            width=grid_width,
            height=grid_height,
            cell_size_m=cell_size_m,
            inflation_radius=settings.default_inflation_cells,
            heuristic="octile",
        )
        self.codec = MavlinkV2Codec(sysid=1, compid=1)

        self.start_cell: CellCoord = (4, 4)
        self.goal_cell: CellCoord = (grid_width - 5, grid_height - 5)

        self.gps_denied: bool = False
        self.loop_closure_enabled: bool = True
        self.noise = NoiseConfig()

        self.tick: int = 0
        self._state_version: int = 0
        self.sim_time_sec: float = 0.0
        self.flight_state: FlightState = "IDLE"
        self.status_message: str = "Ready. Press Start Mission or place obstacles on the map."

        self.raw_path: list[CellCoord] = []
        self.smoothed_path: list[CellCoord] = []
        self.active_waypoint_idx: int = 0
        self.replan_ms: float = 0.0
        self.replan_count: int = 0
        self.nodes_expanded: int = 0
        self.path_length_m: float = 0.0
        self.path_reachable: bool = True
        self._escape_mode: bool = False

        # Ground truth drone kinematics [x, y, vx, vy, yaw] in meters / m/s / rad.
        sx, sy = self.planner.grid_to_world(self.start_cell)
        self.true_x = sx
        self.true_y = sy
        self.true_vx = 0.0
        self.true_vy = 0.0
        self.true_yaw = math.atan2(
            (self.goal_cell[1] - self.start_cell[1]), (self.goal_cell[0] - self.start_cell[0])
        )

        self.ekf = EkfLocaliser2D(
            initial_state=(self.true_x, self.true_y, 0.0, 0.0, self.true_yaw),
            noise=self.noise,
        )

        self.gt_trail: deque[list[float]] = deque(maxlen=400)
        self.est_trail: deque[list[float]] = deque(maxlen=400)
        self.recent_mavlink: deque[MavlinkPacketRecord] = deque(maxlen=48)

        # Fixed visual fiducial landmarks used for optional GPS-denied loop closure.
        max_x = grid_width * cell_size_m
        max_y = grid_height * cell_size_m
        self.landmarks: list[VisualLandmark] = [
            VisualLandmark(id="TAG-A1", x=round(max_x * 0.28, 2), y=round(max_y * 0.34, 2)),
            VisualLandmark(id="TAG-B2", x=round(max_x * 0.56, 2), y=round(max_y * 0.62, 2)),
            VisualLandmark(id="TAG-C3", x=round(max_x * 0.78, 2), y=round(max_y * 0.38, 2)),
        ]

        self._seed_default_obstacles()
        self.reset(keep_obstacles=True)

    def _seed_default_obstacles(self) -> None:
        """Create a realistic starter obstacle layout with a navigable corridor."""
        self.planner.clear_obstacles()
        w = self.planner.width
        h = self.planner.height
        cells: list[CellCoord] = []
        # Two staggered structural walls forcing an S-curve trajectory.
        wall1_x = int(w * 0.36)
        for y in range(int(h * 0.14), int(h * 0.66)):
            cells.append((wall1_x, y))
            cells.append((wall1_x + 1, y))

        wall2_x = int(w * 0.66)
        for y in range(int(h * 0.34), int(h * 0.86)):
            cells.append((wall2_x, y))
            cells.append((wall2_x + 1, y))

        # Central pillar block near midpoint.
        cx, cy = int(w * 0.50), int(h * 0.50)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                cells.append((cx + dx, cy + dy))

        self.planner.set_obstacles_batch(cells, occupied=True)

    def _timestamp_ms(self) -> int:
        return int(round(self.sim_time_sec * 1000.0))

    def _record_packet(self, packet: MavlinkPacketRecord) -> None:
        self.recent_mavlink.appendleft(packet)

    def _apply_plan_result(self, result: PlanResult, emit_status: bool = True) -> None:
        self.replan_ms = round(result.replan_ms, 3)
        self.nodes_expanded = result.nodes_expanded
        self.path_reachable = result.reachable
        if result.replanned:
            self.replan_count += 1

        if result.reachable:
            self.raw_path = result.raw_path
            self.smoothed_path = result.smoothed_path
            self.path_length_m = round(result.path_length_m, 3)
            self.active_waypoint_idx = 1 if len(self.smoothed_path) > 1 else 0
            if self.flight_state == "FAILSAFE_HOVER":
                self.flight_state = "PAUSED"
            if emit_status and result.replanned:
                self.status_message = (
                    f"Planned {len(self.smoothed_path)} waypoints ({self.path_length_m:.1f} m) "
                    f"in {self.replan_ms:.2f} ms."
                )
                self._record_packet(
                    self.codec.emit_statustext(
                        self._timestamp_ms(),
                        f"ASTAR REPLAN OK {self.replan_ms:.2f}ms WPT={len(self.smoothed_path)}",
                        severity=mavlink2.MAV_SEVERITY_INFO,
                    )
                )
                # Emit first waypoint as MISSION_ITEM_INT for protocol inspection.
                wp_idx = min(self.active_waypoint_idx, len(self.smoothed_path) - 1)
                target_cell = self.smoothed_path[wp_idx]
                wx, wy = self.planner.grid_to_world(target_cell)
                lat, lon = local_xy_to_wgs84(wx, wy, settings.home_lat_deg, settings.home_lon_deg)
                self._record_packet(
                    self.codec.emit_mission_item_int(
                        self._timestamp_ms(),
                        seq=self.active_waypoint_idx,
                        lat_deg=lat,
                        lon_deg=lon,
                        altitude_m=settings.cruise_altitude_m,
                        current=1,
                    )
                )
        else:
            self.raw_path = []
            self.smoothed_path = []
            self.path_length_m = 0.0
            self.active_waypoint_idx = 0
            self.status_message = f"Failsafe Hover: {result.reason}"
            if self.flight_state == "RUNNING":
                self.flight_state = "FAILSAFE_HOVER"
            self.true_vx = 0.0
            self.true_vy = 0.0
            if emit_status:
                self._record_packet(
                    self.codec.emit_statustext(
                        self._timestamp_ms(),
                        "FAILSAFE HOVER: PATH BLOCKED",
                        severity=mavlink2.MAV_SEVERITY_CRITICAL,
                    )
                )

    def _is_in_safety_halo(self, cell: CellCoord) -> bool:
        """True when cell itself is obstacle-free but lies inside another obstacle's safety halo."""
        return (
            self.planner.inflation_radius > 0
            and self.planner.in_bounds(cell[0], cell[1])
            and self.planner.raw_grid[cell[1], cell[0]] == 0
            and not self.planner.is_free(cell[0], cell[1], use_inflation=True)
        )

    def _plan_from(
        self,
        origin: CellCoord,
        prefer_keep_existing: bool = False,
        emit_status: bool = True,
    ) -> PlanResult:
        """Plan or preserve trajectory from origin, handling dynamic safety-halo escape cleanly."""
        in_halo = self._is_in_safety_halo(origin)
        if in_halo:
            use_inflation = False
            force_replan = not self._escape_mode
            self._escape_mode = True
        else:
            use_inflation = True
            force_replan = self._escape_mode
            self._escape_mode = False

        if prefer_keep_existing and not force_replan and self.smoothed_path:
            result = self.planner.replan_if_obstructed(
                origin,
                self.goal_cell,
                self.smoothed_path,
                self.active_waypoint_idx,
                use_inflation=use_inflation,
            )
            if not result.replanned and result.reachable:
                return result
        else:
            result = self.planner.plan(origin, self.goal_cell, use_inflation=use_inflation)

        self._apply_plan_result(result, emit_status=emit_status)
        return result

    def reset(self, keep_obstacles: bool = True, seed: int | None = None) -> SimulationSnapshot:
        with self._lock:
            if seed is not None:
                self._seed = seed
            self._rng = np.random.default_rng(self._seed)
            if not keep_obstacles:
                self._seed_default_obstacles()

            self.tick = 0
            self.sim_time_sec = 0.0
            self.flight_state = "IDLE"
            self.replan_count = 0
            self._escape_mode = False

            sx, sy = self.planner.grid_to_world(self.start_cell)
            gx, gy = self.planner.grid_to_world(self.goal_cell)
            self.true_x = sx
            self.true_y = sy
            self.true_vx = 0.0
            self.true_vy = 0.0
            self.true_yaw = math.atan2(gy - sy, gx - sx)

            self.ekf.reset(
                (self.true_x, self.true_y, 0.0, 0.0, self.true_yaw),
                noise=self.noise,
            )
            for lm in self.landmarks:
                lm.active = False

            self.gt_trail.clear()
            self.est_trail.clear()
            self.gt_trail.append([round(self.true_x, 3), round(self.true_y, 3)])
            self.est_trail.append([round(self.true_x, 3), round(self.true_y, 3)])
            self.recent_mavlink.clear()

            plan_res = self._plan_from(
                self.start_cell, prefer_keep_existing=False, emit_status=True
            )
            self._record_packet(
                self.codec.emit_heartbeat(
                    timestamp_ms=0,
                    armed=False,
                    offboard=False,
                    failsafe=not plan_res.reachable,
                )
            )
            self._record_packet(
                self.codec.emit_local_position_ned(
                    timestamp_ms=0,
                    x_east_m=self.true_x,
                    y_north_m=self.true_y,
                    altitude_m=0.0,
                    vx_east_mps=0.0,
                    vy_north_mps=0.0,
                )
            )
            self._state_version += 1
            return self.snapshot()

    def start(self) -> SimulationSnapshot:
        with self._lock:
            if self.flight_state == "REACHED":
                self.reset(keep_obstacles=True)
            current_cell = self.planner.world_to_grid(self.true_x, self.true_y)
            self._plan_from(current_cell, prefer_keep_existing=True, emit_status=True)

            if self.path_reachable:
                self.flight_state = "RUNNING"
                self.status_message = (
                    "GPS-Denied VIO Offboard Flight Active"
                    if self.gps_denied
                    else "GPS + IMU Offboard Flight Active"
                )
                self._record_packet(
                    self.codec.emit_statustext(
                        self._timestamp_ms(),
                        "OFFBOARD ARMED: MISSION START",
                        severity=mavlink2.MAV_SEVERITY_INFO,
                    )
                )
            else:
                self.flight_state = "FAILSAFE_HOVER"
            self._state_version += 1
            return self.snapshot()

    def pause(self) -> SimulationSnapshot:
        with self._lock:
            if self.flight_state == "RUNNING":
                self.flight_state = "PAUSED"
                self.true_vx = 0.0
                self.true_vy = 0.0
                self.status_message = "Mission paused (holding station)."
                self._record_packet(
                    self.codec.emit_statustext(
                        self._timestamp_ms(),
                        "MISSION PAUSED: HOLD POSITION",
                        severity=mavlink2.MAV_SEVERITY_INFO,
                    )
                )
                self._state_version += 1
            return self.snapshot()

    def update_config(self, cfg: MissionConfigUpdate) -> SimulationSnapshot:
        with self._lock:
            needs_replan = False
            if cfg.gps_denied is not None and cfg.gps_denied != self.gps_denied:
                self.gps_denied = cfg.gps_denied
                msg = (
                    "GPS LOST: SWITCHED TO VIO+IMU"
                    if self.gps_denied
                    else "GPS RECOVERED: FUSING ABS POS"
                )
                sev = (
                    mavlink2.MAV_SEVERITY_WARNING
                    if self.gps_denied
                    else mavlink2.MAV_SEVERITY_INFO
                )
                self.status_message = (
                    "GPS-Denied mode enabled: EKF now fusing body-frame VIO velocity + IMU."
                    if self.gps_denied
                    else "GPS + IMU mode enabled: EKF fusing absolute position fixes."
                )
                self._record_packet(self.codec.emit_statustext(self._timestamp_ms(), msg, sev))

            if cfg.loop_closure_enabled is not None:
                self.loop_closure_enabled = cfg.loop_closure_enabled

            if cfg.inflation_radius is not None:
                self.planner.set_inflation_radius(cfg.inflation_radius)
                needs_replan = True

            if cfg.heuristic is not None:
                self.planner.set_heuristic(cfg.heuristic)
                needs_replan = True

            new_noise = NoiseConfig(
                imu_accel_std=(
                    cfg.imu_accel_noise
                    if cfg.imu_accel_noise is not None
                    else self.noise.imu_accel_std
                ),
                imu_gyro_std=(
                    cfg.imu_gyro_noise
                    if cfg.imu_gyro_noise is not None
                    else self.noise.imu_gyro_std
                ),
                gps_pos_std=(
                    cfg.gps_pos_noise
                    if cfg.gps_pos_noise is not None
                    else self.noise.gps_pos_std
                ),
                gps_yaw_std=self.noise.gps_yaw_std,
                vio_vel_std=(
                    cfg.vio_vel_noise
                    if cfg.vio_vel_noise is not None
                    else self.noise.vio_vel_std
                ),
                landmark_range_std=self.noise.landmark_range_std,
                landmark_bearing_std=self.noise.landmark_bearing_std,
            )
            self.noise = new_noise
            self.ekf.set_noise(new_noise)

            if needs_replan:
                origin = (
                    self.start_cell
                    if self.flight_state == "IDLE"
                    else self.planner.world_to_grid(self.true_x, self.true_y)
                )
                self._plan_from(origin, prefer_keep_existing=False, emit_status=True)

            self._state_version += 1
            return self.snapshot()

    def update_waypoints(
        self, start: CellCoord | None = None, goal: CellCoord | None = None
    ) -> SimulationSnapshot:
        with self._lock:
            start_changed = False
            goal_changed = False
            if start is not None and self.planner.in_bounds(start[0], start[1]):
                start_changed = start != self.start_cell
                self.start_cell = start
                self.planner.set_obstacle(start[0], start[1], occupied=False)
                if self.flight_state in ("IDLE", "REACHED"):
                    sx, sy = self.planner.grid_to_world(self.start_cell)
                    self.true_x = sx
                    self.true_y = sy
                    self.true_vx = 0.0
                    self.true_vy = 0.0
                    self.ekf.reset((sx, sy, 0.0, 0.0, self.true_yaw), noise=self.noise)
                    self.gt_trail.clear()
                    self.est_trail.clear()
                    self.gt_trail.append([round(sx, 3), round(sy, 3)])
                    self.est_trail.append([round(sx, 3), round(sy, 3)])
                    if self.flight_state == "REACHED" and start_changed:
                        self.flight_state = "IDLE"

            if goal is not None and self.planner.in_bounds(goal[0], goal[1]):
                goal_changed = goal != self.goal_cell
                self.goal_cell = goal
                self.planner.set_obstacle(goal[0], goal[1], occupied=False)
                if self.flight_state == "REACHED" and goal_changed:
                    self.flight_state = "PAUSED"

            origin = (
                self.start_cell
                if self.flight_state == "IDLE"
                else self.planner.world_to_grid(self.true_x, self.true_y)
            )
            self._plan_from(origin, prefer_keep_existing=False, emit_status=True)
            self._state_version += 1
            return self.snapshot()

    def update_obstacles(
        self,
        cells: Iterable[CellCoord],
        occupied: bool = True,
        source_label: str = "operator",
    ) -> SimulationSnapshot:
        with self._lock:
            drone_cell = self.planner.world_to_grid(self.true_x, self.true_y)
            protected = {self.start_cell, self.goal_cell, drone_cell}
            filtered = [c for c in cells if not (occupied and c in protected)]
            changed = self.planner.set_obstacles_batch(filtered, occupied=occupied)

            if changed > 0:
                origin = (
                    self.start_cell
                    if self.flight_state == "IDLE"
                    else drone_cell
                )
                self._plan_from(
                    origin,
                    prefer_keep_existing=occupied,
                    emit_status=True,
                )
                if source_label != "operator":
                    self._record_packet(
                        self.codec.emit_statustext(
                            self._timestamp_ms(),
                            f"VISION INJECTED {changed} CELLS ({source_label})",
                            severity=mavlink2.MAV_SEVERITY_WARNING,
                        )
                    )
                self._state_version += 1
            return self.snapshot()

    def clear_all_obstacles(self) -> SimulationSnapshot:
        with self._lock:
            self.planner.clear_obstacles()
            origin = (
                self.start_cell
                if self.flight_state == "IDLE"
                else self.planner.world_to_grid(self.true_x, self.true_y)
            )
            self._plan_from(origin, prefer_keep_existing=False, emit_status=True)
            self._state_version += 1
            return self.snapshot()

    def step(self, force_step: bool = False) -> SimulationSnapshot:
        """Advance simulation by one dt tick: kinematics, sensors, EKF, and MAVLink."""
        with self._lock:
            if self.flight_state == "REACHED":
                return self.snapshot()
            if not force_step and self.flight_state != "RUNNING":
                return self.snapshot()

            if force_step and self.flight_state in ("IDLE", "PAUSED"):
                if not self.path_reachable:
                    self.flight_state = "FAILSAFE_HOVER"
                    self._state_version += 1
                    return self.snapshot()
                self.flight_state = "PAUSED"

            dt = settings.sim_dt_sec
            self.tick += 1
            self._state_version += 1
            self.sim_time_sec = round(self.sim_time_sec + dt, 3)

            if not self.smoothed_path or not self.path_reachable:
                self.flight_state = "FAILSAFE_HOVER"
                self.true_vx = 0.0
                self.true_vy = 0.0
                self._record_packet(
                    self.codec.emit_heartbeat(
                        self._timestamp_ms(), armed=True, offboard=False, failsafe=True
                    )
                )
                return self.snapshot()

            # Check whether active trajectory became obstructed or exited a safety-halo escape.
            current_cell = self.planner.world_to_grid(self.true_x, self.true_y)
            self._plan_from(current_cell, prefer_keep_existing=True, emit_status=True)
            if not self.path_reachable:
                return self.snapshot()

            wp_idx = min(self.active_waypoint_idx, len(self.smoothed_path) - 1)
            target_x, target_y = self.planner.grid_to_world(self.smoothed_path[wp_idx])
            dx = target_x - self.true_x
            dy = target_y - self.true_y
            dist = math.hypot(dx, dy)

            if dist < self.planner.cell_size_m * 0.55:
                if wp_idx < len(self.smoothed_path) - 1:
                    self.active_waypoint_idx += 1
                    wp_idx = self.active_waypoint_idx
                    target_x, target_y = self.planner.grid_to_world(self.smoothed_path[wp_idx])
                    dx = target_x - self.true_x
                    dy = target_y - self.true_y
                    dist = math.hypot(dx, dy)
                else:
                    self.true_x = target_x
                    self.true_y = target_y
                    self.true_vx = 0.0
                    self.true_vy = 0.0
                    self.flight_state = "REACHED"
                    self.status_message = (
                        f"Goal reached in {self.sim_time_sec:.1f}s "
                        f"(EKF error {self.ekf.position_error(self.true_x, self.true_y):.2f} m)."
                    )
                    self._record_packet(
                        self.codec.emit_statustext(
                            self._timestamp_ms(),
                            "MISSION COMPLETE: GOAL REACHED",
                            severity=mavlink2.MAV_SEVERITY_INFO,
                        )
                    )

            # Smooth proportional-velocity guidance controller towards active waypoint.
            if self.flight_state == "REACHED":
                des_vx = 0.0
                des_vy = 0.0
                des_yaw = self.true_yaw
            else:
                speed = min(settings.cruise_speed_mps, max(0.35, dist * 1.8))
                inv_d = 1.0 / max(dist, 1e-6)
                des_vx = dx * inv_d * speed
                des_vy = dy * inv_d * speed
                des_yaw = math.atan2(dy, dx)

            tau_v = 0.25
            ax_world = (des_vx - self.true_vx) / tau_v
            ay_world = (des_vy - self.true_vy) / tau_v
            # Clamp physical quadrotor lateral acceleration to 6 m/s^2.
            a_mag = math.hypot(ax_world, ay_world)
            if a_mag > 6.0:
                ax_world *= 6.0 / a_mag
                ay_world *= 6.0 / a_mag

            yaw_err = wrap_angle(des_yaw - self.true_yaw)
            true_gyro_z = max(-2.2, min(2.2, yaw_err * 3.0))

            cos_y = math.cos(self.true_yaw)
            sin_y = math.sin(self.true_yaw)
            true_ax_body = ax_world * cos_y + ay_world * sin_y
            true_ay_body = -ax_world * sin_y + ay_world * cos_y

            # Integrate ground truth kinematics.
            self.true_x += self.true_vx * dt + 0.5 * ax_world * dt * dt
            self.true_y += self.true_vy * dt + 0.5 * ay_world * dt * dt
            self.true_vx += ax_world * dt
            self.true_vy += ay_world * dt
            self.true_yaw = wrap_angle(self.true_yaw + true_gyro_z * dt)

            max_world_x = self.planner.width * self.planner.cell_size_m - 0.1
            max_world_y = self.planner.height * self.planner.cell_size_m - 0.1
            self.true_x = max(0.1, min(max_world_x, self.true_x))
            self.true_y = max(0.1, min(max_world_y, self.true_y))

            # Sensor simulation + EKF prediction and GPS/VIO update.
            meas = simulate_sensor_measurements(
                rng=self._rng,
                true_state=(
                    self.true_x,
                    self.true_y,
                    self.true_vx,
                    self.true_vy,
                    self.true_yaw,
                ),
                true_ax_body=true_ax_body,
                true_ay_body=true_ay_body,
                true_gyro_z=true_gyro_z,
                noise=self.noise,
            )

            self.ekf.predict(meas["imu_ax"], meas["imu_ay"], meas["imu_gyro_z"], dt)

            for lm in self.landmarks:
                lm.active = False

            if self.gps_denied:
                self.ekf.update_vio(meas["vio_vx_body"], meas["vio_vy_body"])
                if self.loop_closure_enabled:
                    for lm in self.landmarks:
                        true_r = math.hypot(lm.x - self.true_x, lm.y - self.true_y)
                        if true_r <= 3.6:
                            lm.active = True
                            true_b = wrap_angle(
                                math.atan2(lm.y - self.true_y, lm.x - self.true_x) - self.true_yaw
                            )
                            r_noise = float(
                                self._rng.normal(0.0, self.noise.landmark_range_std)
                            )
                            meas_r = max(0.05, true_r + r_noise)
                            meas_b = wrap_angle(
                                true_b
                                + float(self._rng.normal(0.0, self.noise.landmark_bearing_std))
                            )
                            self.ekf.update_landmark_loop_closure(lm.x, lm.y, meas_r, meas_b)
                            if self.tick % 8 == 0:
                                self._record_packet(
                                    self.codec.emit_statustext(
                                        self._timestamp_ms(),
                                        f"VIO LOOP CLOSURE {lm.id} r={meas_r:.1f}m",
                                        severity=mavlink2.MAV_SEVERITY_INFO,
                                    )
                                )
            else:
                self.ekf.update_gps(meas["gps_x"], meas["gps_y"], meas["gps_yaw"])

            ekf_snap = self.ekf.snapshot(self.true_x, self.true_y)
            self.gt_trail.append([round(self.true_x, 3), round(self.true_y, 3)])
            self.est_trail.append([round(ekf_snap.x, 3), round(ekf_snap.y, 3)])

            # Emit real pymavlink v2 packets for this simulation tick.
            ts = self._timestamp_ms()
            self._record_packet(
                self.codec.emit_local_position_ned(
                    timestamp_ms=ts,
                    x_east_m=ekf_snap.x,
                    y_north_m=ekf_snap.y,
                    altitude_m=settings.cruise_altitude_m,
                    vx_east_mps=ekf_snap.vx,
                    vy_north_mps=ekf_snap.vy,
                )
            )
            self._record_packet(
                self.codec.emit_set_position_target_local_ned(
                    timestamp_ms=ts,
                    target_east_m=target_x,
                    target_north_m=target_y,
                    target_alt_m=settings.cruise_altitude_m,
                    target_vx_east=des_vx,
                    target_vy_north=des_vy,
                    target_yaw_rad=des_yaw,
                )
            )
            if self.tick % 5 == 0:
                self._record_packet(
                    self.codec.emit_heartbeat(
                        timestamp_ms=ts,
                        armed=self.flight_state != "IDLE",
                        offboard=self.flight_state == "RUNNING",
                        failsafe=self.flight_state == "FAILSAFE_HOVER",
                    )
                )

            return self.snapshot()

    def protected_cells(self) -> set[tuple[int, int]]:
        with self._lock:
            return {
                self.start_cell,
                self.goal_cell,
                self.planner.world_to_grid(self.true_x, self.true_y),
            }

    def export_qgc_plan(self) -> dict[str, object]:
        with self._lock:
            path = self.smoothed_path if self.smoothed_path else [self.start_cell, self.goal_cell]
            waypoints_xy = [self.planner.grid_to_world(cell) for cell in path]
            return build_qgc_plan(
                waypoints_xy_m=waypoints_xy,
                origin_lat_deg=settings.home_lat_deg,
                origin_lon_deg=settings.home_lon_deg,
                home_alt_m=settings.home_alt_m,
                cruise_alt_m=settings.cruise_altitude_m,
                cruise_speed_mps=settings.cruise_speed_mps,
            )

    def snapshot(self) -> SimulationSnapshot:
        with self._lock:
            ekf_snap = self.ekf.snapshot(self.true_x, self.true_y)
            return SimulationSnapshot(
                state_version=self._state_version,
                tick=self.tick,
                sim_time_sec=self.sim_time_sec,
                flight_state=self.flight_state,
                gps_denied=self.gps_denied,
                loop_closure_enabled=self.loop_closure_enabled,
                grid_width=self.planner.width,
                grid_height=self.planner.height,
                cell_size_m=self.planner.cell_size_m,
                inflation_radius=self.planner.inflation_radius,
                heuristic=self.planner.heuristic,
                start_cell=GridCell(x=self.start_cell[0], y=self.start_cell[1]),
                goal_cell=GridCell(x=self.goal_cell[0], y=self.goal_cell[1]),
                obstacles=self.planner.obstacle_cells(),
                inflated_cells=self.planner.inflated_only_cells(),
                landmarks=[
                    Landmark2D(id=lm.id, x=lm.x, y=lm.y, active=lm.active)
                    for lm in self.landmarks
                ],
                raw_path=[[c[0], c[1]] for c in self.raw_path],
                smoothed_path=[[c[0], c[1]] for c in self.smoothed_path],
                active_waypoint_idx=self.active_waypoint_idx,
                replan_ms=self.replan_ms,
                replan_count=self.replan_count,
                nodes_expanded=self.nodes_expanded,
                path_length_m=self.path_length_m,
                path_reachable=self.path_reachable,
                status_message=self.status_message,
                ground_truth=Pose2D(
                    x=round(self.true_x, 3),
                    y=round(self.true_y, 3),
                    vx=round(self.true_vx, 3),
                    vy=round(self.true_vy, 3),
                    yaw=round(self.true_yaw, 4),
                ),
                estimated_pose=Pose2D(
                    x=round(ekf_snap.x, 3),
                    y=round(ekf_snap.y, 3),
                    vx=round(ekf_snap.vx, 3),
                    vy=round(ekf_snap.vy, 3),
                    yaw=round(ekf_snap.yaw, 4),
                ),
                position_error_m=round(ekf_snap.position_error_m, 3),
                covariance_ellipse=CovarianceEllipse(
                    rx=round(ekf_snap.covariance_ellipse.rx, 3),
                    ry=round(ekf_snap.covariance_ellipse.ry, 3),
                    angle_rad=round(ekf_snap.covariance_ellipse.angle_rad, 4),
                ),
                ground_truth_trail=list(self.gt_trail),
                estimated_trail=list(self.est_trail),
                imu_accel_noise=self.noise.imu_accel_std,
                imu_gyro_noise=self.noise.imu_gyro_std,
                vio_vel_noise=self.noise.vio_vel_std,
                gps_pos_noise=self.noise.gps_pos_std,
                recent_mavlink=[
                    MavlinkPacketOut(
                        timestamp_ms=p.timestamp_ms,
                        msgid=p.msgid,
                        name=p.name,
                        seq=p.seq,
                        sysid=p.sysid,
                        compid=p.compid,
                        frame_size_bytes=p.frame_size_bytes,
                        magic_hex=p.magic_hex,
                        raw_hex=p.raw_hex,
                        fields=p.fields,
                    )
                    for p in self.recent_mavlink
                ],
            )
