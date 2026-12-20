from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

HeuristicType = Literal["octile", "euclidean"]
PerceptionMode = Literal["opencv_contour", "yolo_onnx"]
FlightState = Literal["IDLE", "RUNNING", "PAUSED", "REACHED", "FAILSAFE_HOVER"]


class GridCell(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class Pose2D(BaseModel):
    x: float
    y: float
    vx: float
    vy: float
    yaw: float


class CovarianceEllipse(BaseModel):
    rx: float
    ry: float
    angle_rad: float


class Landmark2D(BaseModel):
    id: str
    x: float
    y: float
    active: bool = False


class MavlinkPacketOut(BaseModel):
    timestamp_ms: int
    msgid: int
    name: str
    seq: int
    sysid: int
    compid: int
    frame_size_bytes: int
    magic_hex: str
    raw_hex: str
    fields: dict[str, Any]


class PlanSummary(BaseModel):
    reachable: bool
    replanned: bool
    replan_ms: float
    nodes_expanded: int
    path_length_m: float
    heuristic: HeuristicType
    inflation_radius: int
    raw_path: list[GridCell]
    smoothed_path: list[GridCell]
    reason: str = ""


class MissionConfigUpdate(BaseModel):
    gps_denied: bool | None = None
    loop_closure_enabled: bool | None = None
    inflation_radius: int | None = Field(default=None, ge=0, le=5)
    heuristic: HeuristicType | None = None
    imu_accel_noise: float | None = Field(default=None, ge=0.0, le=2.0)
    imu_gyro_noise: float | None = Field(default=None, ge=0.0, le=0.5)
    vio_vel_noise: float | None = Field(default=None, ge=0.01, le=1.5)
    gps_pos_noise: float | None = Field(default=None, ge=0.01, le=2.0)


class ObstacleBatchRequest(BaseModel):
    cells: list[GridCell] = Field(max_length=10000)
    occupied: bool = True


class WaypointsUpdateRequest(BaseModel):
    start: GridCell | None = None
    goal: GridCell | None = None


class SimulationSnapshot(BaseModel):
    state_version: int = 0
    tick: int
    sim_time_sec: float
    flight_state: FlightState
    gps_denied: bool
    loop_closure_enabled: bool
    grid_width: int
    grid_height: int
    cell_size_m: float
    inflation_radius: int
    heuristic: HeuristicType
    start_cell: GridCell
    goal_cell: GridCell
    obstacles: list[list[int]]
    inflated_cells: list[list[int]]
    landmarks: list[Landmark2D]
    raw_path: list[list[int]]
    smoothed_path: list[list[int]]
    active_waypoint_idx: int
    replan_ms: float
    replan_count: int
    nodes_expanded: int
    path_length_m: float
    path_reachable: bool
    status_message: str
    ground_truth: Pose2D
    estimated_pose: Pose2D
    position_error_m: float
    covariance_ellipse: CovarianceEllipse
    ground_truth_trail: list[list[float]]
    estimated_trail: list[list[float]]
    imu_accel_noise: float
    imu_gyro_noise: float
    vio_vel_noise: float
    gps_pos_noise: float
    recent_mavlink: list[MavlinkPacketOut]


class DetectionBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float
    area_ratio: float


class PerceptionSampleInfo(BaseModel):
    id: str
    title: str
    description: str
    filename: str
    width: int
    height: int


class PerceptionSamplesResponse(BaseModel):
    samples: list[PerceptionSampleInfo]
    yolo_model_available: bool
    yolo_model_path: str
    max_upload_bytes: int


class PerceptionDetectResponse(BaseModel):
    mode: PerceptionMode
    model_available: bool
    source_name: str
    image_width: int
    image_height: int
    inference_ms: float
    detections: list[DetectionBox]
    projected_cells: list[GridCell]
    annotated_image_base64: str
    note: str = ""


class InjectObstaclesRequest(BaseModel):
    cells: list[GridCell] = Field(max_length=10000)
    source_label: str = "perception"


class HealthResponse(BaseModel):
    status: Literal["ok"]
    yolo_model_available: bool
    sim_tick: int
    flight_state: FlightState
    rss_mb: float | None = None
    planner_backend: Literal["python", "cpp"] = "python"
