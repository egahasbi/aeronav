export type HeuristicType = "octile" | "euclidean";
export type PerceptionMode = "opencv_contour" | "yolo_onnx";
export type FlightState = "IDLE" | "RUNNING" | "PAUSED" | "REACHED" | "FAILSAFE_HOVER";
export type CanvasTool = "add_obstacle" | "erase_obstacle" | "set_start" | "set_goal";
export type ActiveTab = "mission" | "perception" | "ros2" | "arm";

export interface GridCell {
  x: number;
  y: number;
}

export interface Pose2D {
  x: number;
  y: number;
  vx: number;
  vy: number;
  yaw: number;
}

export interface CovarianceEllipse {
  rx: number;
  ry: number;
  angle_rad: number;
}

export interface Landmark2D {
  id: string;
  x: number;
  y: number;
  active: boolean;
}

export interface MavlinkPacket {
  timestamp_ms: number;
  msgid: number;
  name: string;
  seq: number;
  sysid: number;
  compid: number;
  frame_size_bytes: number;
  magic_hex: string;
  raw_hex: string;
  fields: Record<string, string | number | boolean | null>;
}

export interface SimulationSnapshot {
  state_version: number;
  tick: number;
  sim_time_sec: number;
  flight_state: FlightState;
  gps_denied: boolean;
  loop_closure_enabled: boolean;
  grid_width: number;
  grid_height: number;
  cell_size_m: number;
  inflation_radius: number;
  heuristic: HeuristicType;
  start_cell: GridCell;
  goal_cell: GridCell;
  obstacles: [number, number][];
  inflated_cells: [number, number][];
  landmarks: Landmark2D[];
  raw_path: [number, number][];
  smoothed_path: [number, number][];
  active_waypoint_idx: number;
  replan_ms: number;
  replan_count: number;
  nodes_expanded: number;
  path_length_m: number;
  path_reachable: boolean;
  status_message: string;
  ground_truth: Pose2D;
  estimated_pose: Pose2D;
  position_error_m: number;
  covariance_ellipse: CovarianceEllipse;
  ground_truth_trail: [number, number][];
  estimated_trail: [number, number][];
  imu_accel_noise: number;
  imu_gyro_noise: number;
  vio_vel_noise: number;
  gps_pos_noise: number;
  recent_mavlink: MavlinkPacket[];
}

export interface MissionConfigPatch {
  gps_denied?: boolean;
  loop_closure_enabled?: boolean;
  inflation_radius?: number;
  heuristic?: HeuristicType;
  imu_accel_noise?: number;
  imu_gyro_noise?: number;
  vio_vel_noise?: number;
  gps_pos_noise?: number;
}

export interface DetectionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  label: string;
  confidence: number;
  area_ratio: number;
}

export interface PerceptionSampleInfo {
  id: string;
  title: string;
  description: string;
  filename: string;
  width: number;
  height: number;
}

export interface PerceptionSamplesResponse {
  samples: PerceptionSampleInfo[];
  yolo_model_available: boolean;
  yolo_model_path: string;
  max_upload_bytes: number;
}

export interface PerceptionDetectResponse {
  mode: PerceptionMode;
  model_available: boolean;
  source_name: string;
  image_width: number;
  image_height: number;
  inference_ms: number;
  detections: DetectionBox[];
  projected_cells: GridCell[];
  annotated_image_base64: string;
  note: string;
}

export interface HealthResponse {
  status: "ok";
  yolo_model_available: boolean;
  sim_tick: number;
  flight_state: FlightState;
  rss_mb: number | null;
  planner_backend: "python" | "cpp";
  arm_planner_available: boolean;
}

// ---- Planar 3-link arm (RRT-Connect, C++ aeronav_core) ----

export interface ArmCircle {
  x: number;
  y: number;
  radius: number;
}

export interface ArmRect {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

/** Scene + joint-space start/goal in radians, as accepted by POST /api/arm/plan. */
export interface ArmPlanRequest {
  link_lengths: number[];
  base: number[];
  link_radius: number;
  joint_min: number[];
  joint_max: number[];
  circles: ArmCircle[];
  rects: ArmRect[];
  start: number[];
  goal: number[];
  seed: number;
  max_iterations: number;
  step_size: number;
  edge_resolution: number;
  smoothing_iterations: number;
}

export type ArmStatus =
  | "success"
  | "invalid_input"
  | "start_in_collision"
  | "goal_in_collision"
  | "max_iterations";

export interface ArmPlanResponse {
  found: boolean;
  status: ArmStatus;
  path: number[][];
  /** Per waypoint: base, joint 1, joint 2 and tip as [x, y]. */
  link_points: number[][][];
  iterations: number;
  tree_nodes: number;
  plan_ms: number;
  path_length_rad: number;
}
