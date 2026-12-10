# AeroNav

**GPS-Denied Autonomous Aerial Navigation, 2D A* Dynamic Obstacle Avoidance, OpenCV/YOLO Perception, and MAVLink v2 / ROS 2 Console**

Live Demo Target: [https://aeronav.ehrdev.my.id](https://aeronav.ehrdev.my.id)

## Problem Statement

Unmanned Aerial Vehicles (UAVs) operating indoors, inside warehouses, under bridges, or near urban structures cannot rely on GPS locks. When satellite navigation drops, the flight controller must fuse inertial measurements (IMU) with visual-inertial odometry (VIO), track growing localisation uncertainty, detect unexpected obstacles from onboard camera frames, replan safe collision-free trajectories in milliseconds, and communicate over standard flight protocols (MAVLink v2 and ROS 2).

AeroNav implements this end-to-end autonomy stack with real algorithms and zero mocked telemetry, packaged to run live inside a single slim Docker container within a 1 GB RAM Linux VPS budget (`256 MB` container memory limit).

## What Runs Live vs Local SITL (Honest Scope Boundary)

| Capability | Live on 1 GB RAM CPU VPS (Docker) | Local Linux / WSL2 Workstation (`docker-compose.ros2.yml`) |
| --- | --- | --- |
| 2D Occupancy Grid + 8-connected A* + Euclidean Inflation + LOS Smoothing | Yes, live interactive replanning (`backend/app/planner.py`) | Yes, ROS 2 node (`a_star_planner_node.py`) |
| 2D Extended Kalman Filter (GPS+IMU vs GPS-Denied VIO+IMU + Landmark Loop Closure) | Yes, real-time state & 95% covariance ellipse (`backend/app/localisation.py`) | Yes, ROS 2 node + TF2 `odom -> base_link` (`vio_ekf_node.py`) |
| MAVLink v2 Wire Framing (`pymavlink`) & QGroundControl `.plan` Export | Yes, real binary `0xFD` encode/decode per tick (`backend/app/mavlink_codec.py`) | Yes, live UDP 14540 bridge to PX4 SITL (`px4_bridge/mavlink_offboard_sitl.py`) |
| Obstacle Perception (`opencv-python-headless` Contour Mask + `cv2.dnn` YOLOv8 ONNX) | Yes, CPU-only with `Semaphore(1)` & 640 px cap, zero PyTorch (`backend/app/perception.py`) | Same pipeline, feeds `/aeronav/occupancy_grid` |
| 3D Physics / Flight Controller Firmware | Not run on VPS (exceeds 1 GB RAM) | PX4 SITL + Gazebo + QGroundControl desktop |

Note: AeroNav is validated in deterministic software simulation and automated tests. No physical outdoor hardware flight hours are claimed.

## Architecture

```text
+-------------------------------------------------------------------------+
|                    Single Slim Docker Container (256m)                  |
|                                                                         |
|  [React + TypeScript + Vite UI (dist/)] <--- StaticFiles + WebSocket    |
|                        |                                                |
|                        v                                                |
|  [FastAPI + Uvicorn (1 worker)]                                         |
|    |-- planner.py       : 8-conn A*, disk inflation, LOS smoothing      |
|    |-- localisation.py  : 2D EKF [x,y,vx,vy,yaw], GPS/VIO, loop closure |
|    |-- mavlink_codec.py : pymavlink v20 binary encode/decode + .plan    |
|    +-- perception.py    : cv2 contour + cv2.dnn ONNX (Semaphore(1))     |
+-------------------------------------------------------------------------+
                                   |
                   QGC .plan export & shared algorithms
                                   v
+-------------------------------------------------------------------------+
|        Optional Local ROS 2 Humble Stack (docker-compose.ros2.yml)      |
|  vio_ekf_node -> a_star_planner_node -> px4_offboard_bridge -> PX4 SITL |
+-------------------------------------------------------------------------+
```

## Measured Benchmarks

All figures below were measured directly by running `python scripts/benchmark.py` (Python 3.12.10, `opencv-python-headless 4.10`, `pymavlink 2.4.43`, `numpy 2.1.3`, single process):

| Subsystem | Metric | Measured Result |
| --- | --- | --- |
| A* Planner (50x50, inflation r=1) | Full plan p50 / p95 | 2.848 ms / 3.399 ms |
| A* Planner (50x50, inflation r=1) | Dynamic replan p50 / p95 | 2.834 ms / 3.580 ms |
| A* Planner (100x100, inflation r=1) | Full plan p50 / p95 | 11.770 ms / 13.229 ms |
| A* Planner (100x100, inflation r=1) | Dynamic replan p50 / p95 | 11.927 ms / 14.452 ms |
| 2D EKF Localiser | Predict + update throughput | 22,401.6 steps/sec |
| 2D EKF Localiser | 30 s flight RMSE: GPS+IMU vs GPS-Denied VIO | 0.180 m vs 2.065 m |
| MAVLink v2 (`pymavlink`) | Binary `0xFD` encode + CRC decode throughput | 23,329.4 msg/sec (42.86 us/msg) |
| OpenCV Perception (480x360, 1 thread) | Contour obstacle pipeline p50 / p95 | 10.239 ms / 10.788 ms |
| YOLOv8n ONNX (`cv2.dnn`, 640x640, 1 thread) | CPU forward pass / peak process RSS | ~215 ms / 154.37 MB |
| FastAPI `/health` (under perception load) | Responsiveness p50 / p95 (100 requests) | 0.650 ms / 2.207 ms |
| Runtime Memory (RSS, Contour Mode) | Python + OpenCV + pymavlink + FastAPI + NumPy | 85.07 MB |

## Quick Start (Local Development)

### 1. Backend

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev       # Dev server with proxy to :8000
npm run build     # Outputs static bundle to frontend/dist/ served by FastAPI
```

### 3. Optional YOLOv8n ONNX Model (~12 MB, Zero PyTorch in Production)

AeroNav works out of the box with zero external downloads via OpenCV Contour Mode. To enable live `cv2.dnn` YOLOv8 ONNX detection alongside classical OpenCV mode:

```bash
python scripts/fetch_model.py
```

Or export offline on a workstation and copy `yolov8n.onnx` to `backend/models/yolov8n.onnx`:

```bash
pip install ultralytics onnx
yolo export model=yolov8n.pt format=onnx imgsz=320 opset=12 simplify=True
mv yolov8n.onnx backend/models/yolov8n.onnx
```

## 1 GB RAM VPS Deployment (Docker Compose + Reverse Proxy)

```bash
git clone https://github.com/egahasbi/aeronav.git aeronav
cd aeronav
# Optional: fetch yolov8n.onnx before starting
python3 scripts/fetch_model.py
docker compose up -d --build
```

`docker-compose.yml` enforces `mem_limit: 256m`, `memswap_limit: 512m`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, single `uvicorn --workers 1`, and binds `8085:8000` (configurable via `AERONAV_PORT`).

### Example Caddy Reverse Proxy (`https://aeronav.ehrdev.my.id`)

```caddyfile
aeronav.ehrdev.my.id {
    reverse_proxy 127.0.0.1:8085
}
```

### Example Nginx Reverse Proxy (WebSocket Enabled)

```nginx
server {
    listen 80;
    server_name aeronav.ehrdev.my.id;

    client_max_body_size 3M;

    location / {
        proxy_pass http://127.0.0.1:8085;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Optional Local ROS 2 Humble & PX4 SITL Stack

On a local Linux or WSL2 machine (not on the 1 GB VPS):

```bash
docker compose -f docker-compose.ros2.yml up
```

To stream an exported QGroundControl `.plan` mission directly to PX4 SITL over UDP:

```bash
python px4_bridge/mavlink_offboard_sitl.py --connect udp:127.0.0.1:14540 --plan aeronav_mission.plan
```

## Verification Commands

```bash
# Backend lint, strict typing, unit & integration tests
cd backend
ruff check .
mypy app tests
pytest -v

# Reproducible performance benchmark
cd ..
python scripts/benchmark.py

# Frontend typecheck & production build
cd frontend
npm run typecheck
npm run build
```

## Further Documentation

- [Architecture & Engineering Tradeoffs](docs/ARCHITECTURE_TRADEOFFS.md)
