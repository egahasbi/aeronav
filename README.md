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
|    |     `-- aeronav_core (C++17, optional): grid A* via pybind11       |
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

## C++ Core (`cpp/`, optional)

`cpp/` holds `aeronav_core`, a C++17 library exposed to Python with pybind11. It contains a port of the grid A* hot path (8-connected search, supercover line of sight, string-pulling smoothing) and a planar-arm motion planner (below). `backend/app/planner.py` uses it automatically when `import aeronav_core` succeeds and falls back to the original pure-Python search otherwise. Force a backend with `AERONAV_PLANNER_BACKEND=auto|cpp|python` (`cpp` fails loudly if the extension is not built). `/health` reports the active `planner_backend`.

The port is exact, not approximate: with the octile heuristic the C++ and Python planners return identical raw paths, smoothed paths and node counts (checked on 200 seeded random grids in `backend/tests/test_planner_backends.py` and again by the benchmark before it times anything). Obstacle inflation stays in OpenCV (`cv2.dilate`).

```bash
# Python extension (needs a C++17 compiler; scikit-build-core pulls in CMake, Ninja, pybind11;
# CMake downloads header-only Eigen 3.4.0 unless a system Eigen is found)
pip install ./cpp

# C++ unit tests (GoogleTest) and native micro-benchmark
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAERONAV_BUILD_TESTS=ON
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

On Windows run those from an "x64 Native Tools" / `vcvars64.bat` shell. The Docker image builds the extension in a separate stage and installs only the finished wheel, so no compiler is present in the runtime image.

### Measured: Python vs C++ A* (`python scripts/benchmark.py`)

Measured on one Windows 11 machine (Intel64 Family 6 Model 140), Python 3.12.10, numpy 2.1.3, MSVC 14.44 toolset (VS 2022 Build Tools) in Release, single process, inflation radius 1, two staggered walls. Latencies are `plan()` wall-clock including smoothing; the replan row runs `replan_if_obstructed` after a single obstacle is dropped on the active path. Absolute numbers move with hardware and load; the Python figures here are slower than the older table above, which was captured in an earlier run.

| Grid | Backend | Full plan p50 / p95 | Dynamic replan p50 / p95 |
| --- | --- | --- | --- |
| 50x50 | Python | 4.087 ms / 6.013 ms | 4.173 ms / 5.346 ms |
| 50x50 | C++ (`aeronav_core`) | 0.204 ms / 0.278 ms | 0.165 ms / 0.205 ms |
| 100x100 | Python | 15.138 ms / 19.163 ms | 15.799 ms / 19.148 ms |
| 100x100 | C++ (`aeronav_core`) | 0.729 ms / 0.908 ms | 0.708 ms / 0.760 ms |

Speedup at p50 (plan / replan): 20.0x / 25.3x on 50x50 and 20.8x / 22.3x on 100x100, with identical paths. Runtime RSS of the benchmark process with the extension loaded was 85.5 MB on this machine. The 256 MB container check runs in CI (`docker-smoke` job: builds the multi-stage image, confirms no compiler is in the runtime image, runs it with `--memory=256m`, exercises replanning and the three OpenCV perception samples, and fails if `/health` RSS reaches 256 MB). On the GitHub-hosted runner (run 50575181853) the container reported `planner_backend=cpp`, `/health` RSS 111.65 MB (process RSS from `/proc`), `docker stats` 68.32 MiB / 256 MiB, and was not OOM-killed. The two memory figures measure different things (process RSS includes shared mapped pages; cgroup usage does not), and neither includes the optional YOLO ONNX model.

### Planar 3-link arm: RRT-Connect in joint space (Stage 2)

The same extension also plans motion for a **planar 3-link arm** in joint space (`cpp/include/aeronav/arm.hpp`): Eigen forward kinematics, capsule links checked against circular and rectangular obstacles (plus link 0 vs link 2 self-collision), RRT-Connect with random-shortcut smoothing, and a seeded RNG (`std::mt19937_64` with our own uniform mapping, so a seed reproduces the same path across compilers). It is exposed as `aeronav_core.ArmScene`, as `POST /api/arm/plan` and `GET /api/arm/demo-scene?seed=N` (HTTP 503 when the extension is not built; there is no Python fallback for the arm), and as the **Arm Planner** tab in the console, which animates the planned motion with the arm, obstacles, start/goal poses and end-effector trace.

Collision checking is sampled: every edge of the returned path is checked at a fixed joint-space spacing (`edge_resolution`, default 0.02 rad), and the tests re-check paths with an independent interpolation loop at that spacing. Clipping smaller than that spacing can go undetected; see the benchmark table.

Measured on the same machine and build as above, over 100 seeded random scenes (`seed` 0-99, `generate_demo_scene` in `backend/app/arm.py`: 2-4 circles and 1-2 rectangles placed beyond the first link's sweep, random collision-free start and goal at least 1 rad apart, 5000-iteration budget, step 0.3 rad):

| Metric | Result |
| --- | --- |
| Scenes solved | 84 / 100 |
| Plan time, solved scenes, p50 / p95 | 5.617 ms / 17.312 ms |
| Plan time, all scenes (failures spend the full budget), p50 / p95 | 6.770 ms / 34.514 ms |
| Mean RRT iterations / waypoints (solved) | 114.7 / 3.31 |
| Solved paths collision-free at the planner's sampling | 84 / 84 (independent Python re-check) |
| Solved paths that clip when sampled 2x more densely | 1 / 84 (0.18 mm overlap against a 50 mm link radius) |

The 16 unsolved scenes were retried with 4x the iterations and three different planner seeds and none were solved, which is consistent with those scenes being infeasible for this joint-limited arm (for example, joint 1 cannot wrap past +/-pi), but that was not proven. Timings vary run to run (a second run gave 5.197 ms / 18.526 ms for solved scenes).

The Linux CI runner (GitHub-hosted, run 50576560834) reproduced the same 84 / 100 solved scenes and the same single 2x-density clip, with solved-scene p50 / p95 of 4.560 ms / 13.053 ms. In the `docker-smoke` job the 256 MB container also solved the seed-3 demo scene through `POST /api/arm/plan` and then reported `/health` RSS 111.48 MB and `docker stats` 69.23 MiB / 256 MiB, with no OOM kill.

Everything above is software simulation; no real robot or flight hardware is involved.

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

# Optional C++ core: build, unit tests, then pytest with the extension
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
pip install ./cpp && (cd backend && pytest -v)

# Frontend typecheck & production build
cd frontend
npm run typecheck
npm run build
```

## Further Documentation

- [Architecture & Engineering Tradeoffs](docs/ARCHITECTURE_TRADEOFFS.md)
