from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings tuned for a single-worker 1 GB RAM VPS container."""

    grid_width: int = int(os.getenv("AERONAV_GRID_WIDTH", "50"))
    grid_height: int = int(os.getenv("AERONAV_GRID_HEIGHT", "50"))
    cell_size_m: float = float(os.getenv("AERONAV_CELL_SIZE_M", "0.5"))
    default_inflation_cells: int = int(os.getenv("AERONAV_INFLATION_CELLS", "1"))
    sim_dt_sec: float = float(os.getenv("AERONAV_SIM_DT", "0.1"))
    cruise_speed_mps: float = float(os.getenv("AERONAV_CRUISE_SPEED", "2.0"))
    cruise_altitude_m: float = float(os.getenv("AERONAV_CRUISE_ALT", "2.5"))
    max_upload_bytes: int = int(os.getenv("AERONAV_MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
    perception_max_dim: int = int(os.getenv("AERONAV_PERCEPTION_MAX_DIM", "640"))
    yolo_input_size: int = int(os.getenv("AERONAV_YOLO_INPUT_SIZE", "320"))
    opencv_num_threads: int = int(os.getenv("OPENCV_NUM_THREADS", "1"))
    yolo_model_path: Path = Path(
        os.getenv("AERONAV_YOLO_MODEL_PATH", str(BACKEND_DIR / "models" / "yolov8n.onnx"))
    )
    assets_dir: Path = Path(os.getenv("AERONAV_ASSETS_DIR", str(BACKEND_DIR / "assets")))
    frontend_dist_dir: Path = Path(
        os.getenv("AERONAV_FRONTEND_DIST", str(PROJECT_ROOT / "frontend" / "dist"))
    )
    # Reference geodetic origin for QGroundControl .plan local-to-WGS84 conversion.
    home_lat_deg: float = float(os.getenv("AERONAV_HOME_LAT", "-6.891480"))
    home_lon_deg: float = float(os.getenv("AERONAV_HOME_LON", "107.610659"))
    home_alt_m: float = float(os.getenv("AERONAV_HOME_ALT", "768.0"))


settings = Settings()
