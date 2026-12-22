# AeroNav

A browser console that simulates a drone finding a path around obstacles, and shows how its position estimate drifts when GPS is lost.

**[Try the live demo](https://aeronav.ehrdev.my.id)**

![A simulated flight: a block drops on the path, the drone takes a new route, then GPS is cut and the estimated position drifts away from the real one](docs/flight.gif)

*The dark solid line is where the drone really is. The dashed line is where it thinks it is. After GPS is cut, the two drift apart.*

## What it shows

| Part | What it does |
|---|---|
| **Path planning** | Finds a route with A* and replans when an obstacle appears. The C++17 version returns the same paths as the Python version about 20x faster (0.204 ms vs 4.087 ms on a 50x50 grid) |
| **Position estimation** | Combines simulated motion sensors with GPS, or with camera-based motion (VIO) when GPS is off, using an extended Kalman filter |
| **Obstacle detection** | Finds obstacles in images with OpenCV or YOLOv8 and adds them to the map |
| **Drone messages** | Encodes real MAVLink v2 packets and exports missions for QGroundControl |
| **Robot arm** | Plans collision-free motion for a flat 3-link arm with RRT-Connect in C++ |

Built with Python, C++17, FastAPI, OpenCV, React, and TypeScript. A ROS 2 Humble package and a PX4 simulator bridge are included for local use.

## What is simulated

- Everything runs in software. No real drone or robot arm has been moved with it.
- The simulated drone steers by its true position. The estimated position runs next to it so you can compare the two, but it does not control the flight in this console.
- Sensor data is generated with adjustable noise.

## Try it in 2 minutes

The demo is shared, so you may see changes made by another visitor. To start clean, click **Default Obstacles**, then **Reset Flight**, and **Restore GPS** if GPS is off.

1. Click **Start Mission** to begin the flight.
2. Click **Drop Block on Path**. The drone switches to a new route.
3. Click **Cut GPS** and watch **EKF Position Error** grow.
4. Open **Vision & Obstacles** to detect obstacles in a sample image, or **Arm Planner** to see the robot arm.

## What runs where

| Capability | Live on 1 GB RAM CPU VPS (Docker) | Local Linux / WSL2 Workstation (`docker-compose.ros2.yml`) |
| --- | --- | --- |
| 2D Occupancy Grid + 8-connected A* + Euclidean Inflation + LOS Smoothing | Yes, live interactive replanning (`backend/app/planner.py`) | Yes, ROS 2 node (`a_star_planner_node.py`) |
| 2D Extended Kalman Filter (GPS+IMU vs GPS-Denied VIO+IMU + Landmark Loop Closure) | Yes, real-time state & 95% covariance ellipse (`backend/app/localisation.py`) | Yes, ROS 2 node + TF2 `odom -> base_link` (`vio_ekf_node.py`) |
| MAVLink v2 Wire Framing (`pymavlink`) & QGroundControl `.plan` Export | Yes, real binary `0xFD` encode/decode per tick (`backend/app/mavlink_codec.py`) | Yes, live UDP 14540 bridge to PX4 SITL (`px4_bridge/mavlink_offboard_sitl.py`) |
| Obstacle Perception (`opencv-python-headless` Contour Mask + `cv2.dnn` YOLOv8 ONNX) | Yes, CPU-only with `Semaphore(1)` & 640 px cap, zero PyTorch (`backend/app/perception.py`) | Same pipeline, feeds `/aeronav/occupancy_grid` |
| 3D Physics / Flight Controller Firmware | Not run on VPS (exceeds 1 GB RAM) | PX4 SITL + Gazebo + QGroundControl desktop |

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

## Run it locally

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

## Tests and checks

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

## More documentation

- [Benchmarks and the C++ core](docs/BENCHMARKS.md)
- [Deployment and the ROS 2 / PX4 setup](docs/DEPLOYMENT.md)
- [Architecture and trade-offs](docs/ARCHITECTURE_TRADEOFFS.md)
