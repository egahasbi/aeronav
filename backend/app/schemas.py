from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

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
    arm_planner_available: bool = False


# --------------------------------------------------------------------- planar arm (RRT-Connect)

Finite = Annotated[float, Field(allow_inf_nan=False)]
Vec2 = Annotated[list[Finite], Field(min_length=2, max_length=2)]
Vec3 = Annotated[list[Finite], Field(min_length=3, max_length=3)]
ArmStatus = Literal[
    "success", "invalid_input", "start_in_collision", "goal_in_collision", "max_iterations"
]


class ArmCircle(BaseModel):
    x: Finite
    y: Finite
    radius: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)


class ArmRect(BaseModel):
    x_min: Finite
    y_min: Finite
    x_max: Finite
    y_max: Finite

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError("rect requires x_min <= x_max and y_min <= y_max")
        return self


class ArmPlanRequest(BaseModel):
    """A planar 3-link arm scene plus a joint-space start/goal (radians)."""

    link_lengths: Vec3 = Field(default_factory=lambda: [1.0, 0.8, 0.5])
    base: Vec2 = Field(default_factory=lambda: [0.0, 0.0])
    link_radius: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    joint_min: Vec3 = Field(default_factory=lambda: [-math.pi] * 3)
    joint_max: Vec3 = Field(default_factory=lambda: [math.pi] * 3)
    circles: list[ArmCircle] = Field(default_factory=list, max_length=64)
    rects: list[ArmRect] = Field(default_factory=list, max_length=64)
    start: Vec3
    goal: Vec3
    seed: int = Field(default=1, ge=0, le=2**32 - 1)
    max_iterations: int = Field(default=5000, ge=0, le=20000)
    step_size: float = Field(default=0.3, gt=0.0, le=1.0, allow_inf_nan=False)
    edge_resolution: float = Field(default=0.02, ge=0.005, le=0.2, allow_inf_nan=False)
    smoothing_iterations: int = Field(default=200, ge=0, le=2000)

    @field_validator("link_lengths")
    @classmethod
    def _positive_lengths(cls, v: list[float]) -> list[float]:
        if any(length <= 0.0 or length > 10.0 for length in v):
            raise ValueError("each link length must be in (0, 10]")
        return v


class ArmPlanResponse(BaseModel):
    found: bool
    status: ArmStatus
    path: list[list[float]]  # joint-space waypoints (radians), start .. goal
    link_points: list[list[list[float]]]  # per waypoint: base, joint 1, joint 2, tip as [x, y]
    iterations: int
    tree_nodes: int
    plan_ms: float
    path_length_rad: float  # Euclidean joint-space length of the returned path
