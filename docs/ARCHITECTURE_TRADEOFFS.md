# AeroNav Architecture & Engineering Tradeoffs

This document records why AeroNav uses specific algorithms, protocols, runtimes, and QoS policies rather than heavier or less deterministic alternatives.

## 1. Path Planning: 8-Connected A* + Euclidean Inflation + LOS Smoothing vs RRT*

### Why A* on an Occupancy Grid
For 2D planar UAV obstacle avoidance over structured corridors (25 m x 25 m at 0.5 m resolution, or 50 m x 50 m at 100x100 cells), grid-based A* with an admissible Octile heuristic gives three critical engineering advantages over sampling-based planners like RRT*:

1. **Determinism:** Given identical obstacles, start, and goal, A* returns the exact same optimal path every time. RRT* is stochastic; in automated regression tests and flight safety audits, deterministic replanning avoids flaky behavior.
2. **Hard latency bounds on CPU:** On a 50x50 grid, our Python A* planner completes full planning and dynamic replanning in ~2.8 ms p50 (~3.4 to 3.6 ms p95), and ~11.7 to 11.9 ms p50 (~13.2 to 14.5 ms p95) on a 100x100 grid. That leaves generous headroom inside a 10 Hz to 20 Hz flight control loop.
3. **Explicit safety margin via configuration-space (C-space) inflation:** Dilating raw obstacle cells with an exact Euclidean disk (`dx^2 + dy^2 <= r^2`) transforms the drone from a body of radius `R` into a point robot. Narrow 1-cell gaps that would clip propellers automatically close when `inflation_radius >= 1`.

### Handling Grid Staircasing
Standard 8-connected A* restricts heading angles to multiples of 45 degrees. AeroNav eliminates unnecessary zig-zags with **line-of-sight (LOS) string-pulling** backed by **supercover Bresenham line traversal**. Unlike naive Bresenham, supercover visits both orthogonal cells whenever a ray crosses a grid corner, guaranteeing the smoothed trajectory never shaves an obstacle corner.

### When RRT* / Hybrid A* Would Win
In high-dimensional continuous spaces (6-DoF manipulator arms, 3D multi-floor flight with strict kinodynamic curvature constraints, or huge sparse outdoor maps > 1 km^2 where dense grids blow up RAM), RRT* or Kinodynamic MPPI/Spline trajectory optimizers become superior.

## 2. Localisation: 2D EKF Fusing VIO / External Vision in GPS-Denied Flight

### Why GPS-Denied Flight Drifts Mathematically
AeroNav implements a 5-state nonlinear Extended Kalman Filter (`x = [x, y, vx, vy, yaw]^T`) modeled after the core principles of PX4's `EKF2`:

- **Prediction (IMU):** Rotates body-frame accelerations `(ax, ay)` into world frame by current `yaw`, integrates kinematics, and propagates covariance `P = F P F^T + Q` using the exact analytical Jacobians `F` and `G`.
- **GPS + IMU Update:** Directly observes `[x, y, yaw]`. Because position is directly observable, the covariance `P[0:2, 0:2]` converges to a tight steady-state ellipse (~0.18 m RMSE over 30 s).
- **GPS-Denied (VIO + IMU) Update:** Observes body-frame velocity `[vx_b, vy_b]` (analogous to optical flow or visual odometry twist). Crucially, the measurement Jacobian `H_vio` has **zero columns for global `(x, y)`**. Velocity stays tightly bounded, preventing quadratic IMU integration blow-up, while global position exhibits realistic linear random-walk drift and monotonic 95% confidence ellipse growth (~2.07 m RMSE over 30 s without loop closure).
- **Visual Landmark Loop Closure:** When a known fiducial landmark (e.g. AprilTag) enters camera range (3.6 m), a nonlinear range-bearing update observes `(r, bearing)` which directly couples into `(x, y, yaw)`, immediately shrinking both position error and the covariance ellipse.

### Numerical Stability: Joseph Form Covariance Update
Naive EKF code writes `P = (I - K H) P`, which can lose symmetry or positive semi-definiteness under floating-point rounding. AeroNav uses the **Joseph stabilized form**:

`P = (I - K H) P (I - K H)^T + K R K^T`

followed by explicit symmetrization `P = 0.5 * (P + P^T)`, guaranteeing valid real eigenvalues when computing the 95% confidence ellipse (`chi^2_{2, 0.95} = 5.9915`).

## 3. Flight Protocol: MAVLink v2 (`pymavlink`) & QGroundControl `.plan`

### Why Real `pymavlink` v2 Wire Framing
Instead of emitting fake JSON dictionaries that only resemble telemetry, AeroNav serializes actual binary MAVLink v2 packets (`0xFD` start byte, 24-bit message ID, payload zero-trimming, CRC-16/X.25 with `CRC_EXTRA`) via `pymavlink.dialects.v20.common`, then parses those raw bytes back through a second `MAVLink` receiver instance.

Key MAVLink v2 advantages over MAVLink v1 (`0xFE`):
- Supports message IDs > 255 and extension fields without breaking backward compatibility.
- Truncates trailing zero bytes from payloads to save radio telemetry bandwidth.
- Supports optional 13-byte SHA-256 packet signing for authenticated command links.

### Why QGroundControl `.plan` Export
Exporting the smoothed A* waypoints into QGroundControl's JSON `.plan` schema (`MAV_CMD_NAV_TAKEOFF` -> `MAV_CMD_NAV_WAYPOINT` -> `MAV_CMD_NAV_LAND`) bridges the web simulator directly to industry-standard GCS tooling. Local planar East/North coordinates convert to WGS84 `(lat, lon)` using a local tangent-plane Earth radius projection (`R = 6,378,137 m`), which stays accurate to sub-centimeter error across kilometer-scale arenas.

## 4. Perception: `cv2.dnn` ONNX + Classical OpenCV vs PyTorch on a 1 GB RAM VPS

### Memory Math on a 1 GB VPS
Installing `torch` + `ultralytics` adds ~1.5 GB to 2.5 GB of container image size and ~450 MB to 800 MB of runtime RSS memory at startup, causing immediate Linux OOM kills inside a `256 MB` container limit on a shared 1 GB VPS.

AeroNav eliminates PyTorch and Ultralytics from production completely:
- Runtime image uses `python:3.12-slim` + `opencv-python-headless` + `numpy` + `pymavlink` + `fastapi` + `uvicorn` (`--workers 1`).
- Measured process RSS in OpenCV Contour mode with all libraries loaded and active is **~85 MB** (85.07 MB measured, leaving >170 MB headroom inside the `256m` container limit).
- Deep learning inference runs via `cv2.dnn.readNetFromONNX("yolov8n.onnx")` (~12 MB external weights) when present, using automatic ONNX input-size probing in `(configured, 640, 320)` order so both pre-exported `640x640` models and custom `320x320` exports execute cleanly without graph shape failures. On single-threaded CPU with the verified `640x640` YOLOv8n ONNX model, inference runs in **~215 ms** at **154.37 MB** peak process RSS (still comfortably below `256m`), alongside the zero-weight classical OpenCV Canny + Lab Otsu obstacle segmentation pipeline (**~10.3 ms** p50 on CPU).
- `asyncio.Semaphore(1)`, `asyncio.to_thread`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, a `2 MB` upload ceiling, and a `640 px` image dimension cap ensure concurrent requests queue cleanly without thread-pool thrashing or RAM spikes, keeping `/health` at **~0.65 to 0.69 ms p50** (**~2.0 to 2.2 ms p95**) under perception load.

## 5. ROS 2 Humble DDS QoS & PX4 Offboard Safety

In `ros2_ws/src/aeronav_ros2/`, DDS Quality of Service policies match real PX4 `uXRCE-DDS` conventions:

| Topic | Message Type | Reliability | Durability | Rationale |
| --- | --- | --- | --- | --- |
| `/imu/data`, `/vio/odom`, `/fmu/out/vehicle_local_position` | Sensor / Odometry streams | `BEST_EFFORT` | `VOLATILE` | High-rate telemetry must never stall on stale packet retransmission; dropping an old IMU frame is strictly better than delaying the newest state. |
| `/aeronav/occupancy_grid` | `nav_msgs/OccupancyGrid` | `RELIABLE` | `TRANSIENT_LOCAL` | Late-joining planner nodes immediately receive the latest map without waiting for a new scan. |
| `/aeronav/planned_path`, `/fmu/in/vehicle_command` | Waypoints & Arm/Mode commands | `RELIABLE` | `VOLATILE` | Command and path delivery must not silently drop packets. |

### PX4 Offboard Failsafe Design
PX4 refuses to enter or remain in Offboard mode unless an external companion computer streams `OffboardControlMode` + `TrajectorySetpoint` faster than 2 Hz. Both `px4_offboard_bridge.py` and `px4_bridge/mavlink_offboard_sitl.py`:
1. Stream 20 continuous setpoints at 20 Hz (`PREFLIGHT_STREAM`) before requesting Offboard mode and Arming.
2. Monitor a strict localization/heartbeat watchdog (`0.5 s` in ROS 2, `1.0 s` in UDP SITL).
3. Immediately transition to `FAILSAFE_HOVER` holding the last known safe position if pose updates time out or the A* planner reports a completely blocked corridor.

## 6. C++ Core (`cpp/`): pybind11, Memory Layout, Exact Parity

### What moved to C++ and what did not
Only the work that dominates `plan()` moved: the A* search loop, supercover line-of-sight, and string-pulling smoothing. Obstacle inflation stays in `cv2.dilate` (already native SIMD code), and bounds/occupied pre-checks plus the human-readable failure `reason` strings stay in Python, so `PlanResult` and every API response are unchanged. The pure-Python search is kept as a fallback and as the reference implementation the tests compare against.

### Why pybind11 (vs ctypes, Cython, nanobind)
- **ctypes** needs a hand-written C ABI and manual buffer/lifetime handling; a C++ API with `std::vector` and enums would be flattened to raw pointers.
- **Cython** would add a third language and a generated-C step for what is a thin wrapper.
- **nanobind** is smaller and faster to import, but pybind11 is a mature, familiar choice, has first-class NumPy support, and its CMake integration is trivial. The binding surface here is three functions, so the extra nanobind benefit is negligible.
- Packaging uses **scikit-build-core** so `pip install ./cpp` drives the same CMake project that builds the GoogleTest suite; there is one build definition, not two.

### Memory layout and allocation
- The occupancy grid is a row-major `uint8` buffer (`y * width + x`). From Python it is passed as a C-contiguous NumPy array and read in place (zero copy); NumPy's default layout for `(height, width)` already matches.
- `g`, `came_from` (`int32`) and `closed` are flat arrays indexed by cell, not per-node objects. The open list is a `std::vector` of 24-byte `{f, g, idx}` nodes used with `push_heap`/`pop_heap` (a binary heap with lazy deletion, as in the Python version).
- All of that lives in a reusable `AStarWorkspace` (one per thread). Buffers are re-initialised per search but only ever grow, so after warm-up there is **no allocation inside the search loop**. Per-search initialisation is O(cells), the same as the Python reference; a generation-stamped array would remove it but is not worth the complexity at these grid sizes.
- The search releases the GIL, so a threaded server is not blocked while a plan runs.

### Exact parity as a design goal
The C++ search copies the Python heap ordering `(f, g, cell index)`, the neighbour order, the corner-cutting rule and the IEEE-754 arithmetic (`sqrt(2) - 2` octile constant, same operation order). `-ffp-contract=off` stops GCC/Clang from fusing multiply-adds on hardware that has FMA. With the octile heuristic this yields identical expansion order, so raw path, smoothed path and `nodes_expanded` match bit for bit, which makes regressions easy to see. The Euclidean heuristic uses `hypot`, whose last bit can differ between CPython and the platform libm; for it, the tests assert equal optimal cost rather than an identical path.

### What this does not claim
The speedup is a software-simulation measurement on a grid planner; it says nothing about real vehicle or robot-arm performance. Stage 2 additions (Eigen for kinematics, RRT-Connect for joint-space arm planning) will get their own rationale here when they are built.
