"""Reproducible AeroNav performance benchmark (prints JSON + Markdown table).

Measures real, verified performance of:
  1. 2D A* path planning and dynamic obstacle replanning (50x50 and 100x100 grids, p50/p95 ms)
  2. 2D EKF prediction/update throughput (steps/sec) and GPS vs GPS-Denied VIO RMSE (meters)
  3. Real pymavlink MAVLink v2 binary encode+decode round-trip throughput (msg/sec)
  4. OpenCV classical perception inference latency (ms/frame) across built-in scenes
  5. FastAPI /health responsiveness under concurrent load and process RSS memory (MB)
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import arm as arm_service  # noqa: E402
from app.config import settings  # noqa: E402
from app.localisation import (  # noqa: E402
    EkfLocaliser2D,
    NoiseConfig,
    simulate_sensor_measurements,
    wrap_angle,
)
from app.main import app  # noqa: E402
from app.mavlink_codec import MavlinkV2Codec  # noqa: E402
from app.perception import PerceptionPipeline  # noqa: E402
from app.planner import CPP_AVAILABLE, OccupancyGridPlanner  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def build_astar_planner(grid_size: int, backend: str) -> OccupancyGridPlanner:
    planner = OccupancyGridPlanner(
        width=grid_size,
        height=grid_size,
        cell_size_m=0.5,
        inflation_radius=1,
        heuristic="octile",
        backend=backend,
    )
    # Build two staggered walls forcing multi-turn detours.
    wall1 = int(grid_size * 0.35)
    wall2 = int(grid_size * 0.68)
    for y in range(int(grid_size * 0.12), int(grid_size * 0.72)):
        planner.set_obstacle(wall1, y, True)
    for y in range(int(grid_size * 0.28), int(grid_size * 0.88)):
        planner.set_obstacle(wall2, y, True)
    return planner


def bench_astar(grid_size: int, iterations: int = 80, backend: str = "python") -> dict[str, float]:
    planner = build_astar_planner(grid_size, backend)

    start = (2, 2)
    goal = (grid_size - 3, grid_size - 3)

    plan_times: list[float] = []
    replan_times: list[float] = []
    nodes_list: list[int] = []

    base_res = planner.plan(start, goal)
    assert base_res.reachable, f"Benchmark grid {grid_size}x{grid_size} must be reachable"

    for i in range(iterations):
        # Full A* plan latency.
        res = planner.plan(start, goal)
        plan_times.append(res.replan_ms)
        nodes_list.append(res.nodes_expanded)

        # Dynamic obstacle dropped mid-corridor + deterministic replan latency.
        mid = base_res.smoothed_path[len(base_res.smoothed_path) // 2]
        dy = (i % 3) - 1
        block_y = max(2, min(grid_size - 3, mid[1] + dy))
        planner.set_obstacle(mid[0], block_y, True)
        rep = planner.replan_if_obstructed(start, goal, base_res.smoothed_path, 0)
        replan_times.append(rep.replan_ms)
        planner.set_obstacle(mid[0], block_y, False)

    return {
        "grid_size": float(grid_size),
        "plan_p50_ms": round(percentile(plan_times, 50), 3),
        "plan_p95_ms": round(percentile(plan_times, 95), 3),
        "dynamic_replan_p50_ms": round(percentile(replan_times, 50), 3),
        "dynamic_replan_p95_ms": round(percentile(replan_times, 95), 3),
        "mean_nodes_expanded": round(statistics.mean(nodes_list), 1),
    }


def bench_astar_backends(grid_size: int, iterations: int) -> dict[str, Any]:
    """Run the Python and C++ planners on the identical grid; C++ is None if not built."""
    result: dict[str, Any] = {
        "python": bench_astar(grid_size, iterations, "python"),
        "cpp": None,
        "paths_identical": None,
        "plan_p50_speedup": None,
        "dynamic_replan_p50_speedup": None,
    }
    if not CPP_AVAILABLE:
        return result

    # The two backends must agree on the result before their timings are comparable.
    start, goal = (2, 2), (grid_size - 3, grid_size - 3)
    ref = build_astar_planner(grid_size, "python").plan(start, goal)
    got = build_astar_planner(grid_size, "cpp").plan(start, goal)
    identical = (
        ref.raw_path == got.raw_path
        and ref.smoothed_path == got.smoothed_path
        and ref.nodes_expanded == got.nodes_expanded
    )
    assert identical, f"C++ and Python planners disagree on the {grid_size}x{grid_size} benchmark"

    cpp = bench_astar(grid_size, iterations, "cpp")
    py = result["python"]
    result["cpp"] = cpp
    result["paths_identical"] = identical
    result["plan_p50_speedup"] = round(py["plan_p50_ms"] / max(cpp["plan_p50_ms"], 1e-9), 1)
    result["dynamic_replan_p50_speedup"] = round(
        py["dynamic_replan_p50_ms"] / max(cpp["dynamic_replan_p50_ms"], 1e-9), 1
    )
    return result


def bench_arm(scenes: int = 100) -> dict[str, Any]:
    """RRT-Connect on seeded random planar 3-link arm scenes (C++ only; None if not built)."""
    if not arm_service.ARM_AVAILABLE:
        return {"available": False}

    solved_ms: list[float] = []
    all_ms: list[float] = []
    waypoints: list[int] = []
    iterations: list[int] = []
    invalid = 0
    clipped_when_finer = 0
    for seed in range(scenes):
        req = arm_service.generate_demo_scene(seed)
        scene = arm_service.build_scene(req)
        res = arm_service.plan_arm(req, scene)
        all_ms.append(res.plan_ms)
        if not res.found:
            continue
        solved_ms.append(res.plan_ms)
        waypoints.append(len(res.path))
        iterations.append(res.iterations)
        # Independent Python interpolation at the planner's resolution: this is the guarantee.
        for a, b in zip(res.path[:-1], res.path[1:], strict=True):
            steps = max(1, math.ceil(math.dist(a, b) / req.edge_resolution))
            for i in range(steps + 1):
                q = [x + (y - x) * i / steps for x, y in zip(a, b, strict=True)]
                if scene.in_collision(q):
                    invalid += 1
        # Informational: sub-sample clipping shows up when sampling twice as densely.
        if not all(
            scene.edge_free(a, b, req.edge_resolution / 2)
            for a, b in zip(res.path[:-1], res.path[1:], strict=True)
        ):
            clipped_when_finer += 1
    assert invalid == 0, f"{invalid} sampled arm configurations were in collision"

    return {
        "available": True,
        "scenes": scenes,
        "solved": len(solved_ms),
        "paths_verified_at_planner_resolution": len(solved_ms),
        "paths_clipping_at_half_spacing": clipped_when_finer,
        "solved_p50_ms": round(percentile(solved_ms, 50), 3),
        "solved_p95_ms": round(percentile(solved_ms, 95), 3),
        "all_p50_ms": round(percentile(all_ms, 50), 3),
        "all_p95_ms": round(percentile(all_ms, 95), 3),
        "mean_waypoints": round(statistics.mean(waypoints), 2) if waypoints else 0.0,
        "mean_iterations": round(statistics.mean(iterations), 1) if iterations else 0.0,
    }


def bench_ekf(steps: int = 2000) -> dict[str, float]:
    noise = NoiseConfig(imu_accel_std=0.25, imu_gyro_std=0.03, gps_pos_std=0.35, vio_vel_std=0.14)
    dt = 0.1

    def run_mode(gps_denied: bool, n_steps: int) -> tuple[float, float]:
        rng = np.random.default_rng(123)
        ekf = EkfLocaliser2D((0.0, 0.0, 1.5, 0.0, 0.0), noise=noise)
        tx, ty, tvx, tvy, tyaw = 0.0, 0.0, 1.5, 0.0, 0.0
        sq_errors: list[float] = []

        t0 = time.perf_counter()
        for k in range(n_steps):
            true_gyro = 0.2 * math.sin(k * 0.05)
            true_ax = 0.15 * math.cos(k * 0.04)
            cos_y, sin_y = math.cos(tyaw), math.sin(tyaw)
            ax_w = true_ax * cos_y
            ay_w = true_ax * sin_y
            tx += tvx * dt + 0.5 * ax_w * dt * dt
            ty += tvy * dt + 0.5 * ay_w * dt * dt
            tvx += ax_w * dt
            tvy += ay_w * dt
            tyaw = wrap_angle(tyaw + true_gyro * dt)

            meas = simulate_sensor_measurements(
                rng, (tx, ty, tvx, tvy, tyaw), true_ax, 0.0, true_gyro, noise
            )
            ekf.predict(meas["imu_ax"], meas["imu_ay"], meas["imu_gyro_z"], dt)
            if gps_denied:
                ekf.update_vio(meas["vio_vx_body"], meas["vio_vy_body"])
            else:
                ekf.update_gps(meas["gps_x"], meas["gps_y"], meas["gps_yaw"])

            err = ekf.position_error(tx, ty)
            sq_errors.append(err * err)
        elapsed = time.perf_counter() - t0
        rmse = math.sqrt(sum(sq_errors) / len(sq_errors))
        return n_steps / max(elapsed, 1e-9), rmse

    # Measure RMSE over a realistic 30-second flight (300 steps at 10 Hz).
    _, gps_rmse = run_mode(gps_denied=False, n_steps=300)
    _, vio_rmse = run_mode(gps_denied=True, n_steps=300)

    # Measure raw EKF step throughput (predict + update only) over `steps` iterations.
    ekf_fast = EkfLocaliser2D((0.0, 0.0, 1.5, 0.0, 0.0), noise=noise)
    t0 = time.perf_counter()
    for i in range(steps):
        ekf_fast.predict(0.1, 0.0, 0.02, dt)
        if i % 2 == 0:
            ekf_fast.update_gps(float(i) * 0.15, 0.0, 0.0)
        else:
            ekf_fast.update_vio(1.5, 0.0)
    elapsed = time.perf_counter() - t0

    return {
        "ekf_steps_per_sec": round(steps / max(elapsed, 1e-9), 1),
        "gps_30s_rmse_m": round(gps_rmse, 3),
        "gps_denied_vio_30s_rmse_m": round(vio_rmse, 3),
    }


def bench_mavlink(messages: int = 2000) -> dict[str, float]:
    codec = MavlinkV2Codec(sysid=1, compid=1)
    t0 = time.perf_counter()
    for i in range(messages):
        mod = i % 4
        if mod == 0:
            codec.emit_heartbeat(i * 10)
        elif mod == 1:
            codec.emit_local_position_ned(i * 10, 5.0, 10.0, 2.5, 1.0, 0.5)
        elif mod == 2:
            codec.emit_set_position_target_local_ned(i * 10, 8.0, 12.0, 2.5, 1.0, 0.5, 0.2)
        else:
            codec.emit_statustext(i * 10, "BENCHMARK STATUS OK")
    elapsed = time.perf_counter() - t0
    return {
        "roundtrip_messages": float(messages),
        "throughput_msg_per_sec": round(messages / max(elapsed, 1e-9), 1),
        "mean_latency_us": round((elapsed / messages) * 1e6, 2),
    }


def bench_perception(repeats: int = 10) -> dict[str, float]:
    pipeline = PerceptionPipeline(settings.yolo_model_path, settings.assets_dir)
    samples = pipeline.list_samples()
    loaded = [pipeline.load_sample_image(s["id"]) for s in samples]

    async def _run() -> tuple[list[float], int]:
        # Warm up OpenCV thread pool once before timing.
        warm_img, warm_title = loaded[0]
        await pipeline.detect(warm_img, "opencv_contour", warm_title, 50, 50, set())

        latencies: list[float] = []
        total_dets = 0
        for _ in range(repeats):
            for img, title in loaded:
                res = await pipeline.detect(img, "opencv_contour", title, 50, 50, set())
                latencies.append(res.inference_ms)
                total_dets += len(res.detections)
        return latencies, total_dets

    latencies, total_dets = asyncio.run(_run())
    return {
        "frames_evaluated": float(len(latencies)),
        "opencv_p50_ms": round(percentile(latencies, 50), 3),
        "opencv_p95_ms": round(percentile(latencies, 95), 3),
        "mean_detections_per_frame": round(total_dets / max(len(latencies), 1), 2),
    }


def bench_api_health(requests_count: int = 100) -> dict[str, float]:
    latencies_ms: list[float] = []
    rss_mb = 0.0
    with TestClient(app) as client:
        # Run concurrent OpenCV perception work in background threads while polling /health.
        def _perception_worker() -> None:
            for sample_id in ("warehouse_corridor", "urban_rooftop", "forest_canopy"):
                r = client.post(
                    "/api/perception/detect",
                    data={"mode": "opencv_contour", "sample_id": sample_id},
                )
                assert r.status_code == 200

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg_future = pool.submit(_perception_worker)
            for _ in range(requests_count):
                t0 = time.perf_counter()
                r = client.get("/health")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 200
                data = r.json()
                if data.get("rss_mb"):
                    rss_mb = float(data["rss_mb"])
            bg_future.result()

    return {
        "requests": float(requests_count),
        "health_p50_ms": round(percentile(latencies_ms, 50), 3),
        "health_p95_ms": round(percentile(latencies_ms, 95), 3),
        "process_rss_mb": round(rss_mb, 2),
    }


def render_markdown(report: dict[str, Any]) -> str:
    a50 = report["astar_50x50"]
    a100 = report["astar_100x100"]
    ekf = report["ekf"]
    mav = report["mavlink_v2"]
    perc = report["perception_opencv"]
    api = report["api_health"]

    rows = [
        "| Subsystem | Metric | Measured Result |",
        "| --- | --- | --- |",
    ]
    for label, grid in (("50x50", a50), ("100x100", a100)):
        for backend in ("python", "cpp"):
            data = grid[backend]
            name = "Python" if backend == "python" else "C++ (aeronav_core)"
            if data is None:
                rows.append(f"| A* Planner {label}, r=1, {name} | Full plan / replan | not built |")
                continue
            rows.append(
                f"| A* Planner {label}, r=1, {name} | Full plan p50 / p95 | "
                f"{data['plan_p50_ms']} ms / {data['plan_p95_ms']} ms |"
            )
            rows.append(
                f"| A* Planner {label}, r=1, {name} | Dynamic replan p50 / p95 | "
                f"{data['dynamic_replan_p50_ms']} ms / {data['dynamic_replan_p95_ms']} ms |"
            )
        if grid["cpp"] is not None:
            rows.append(
                f"| A* Planner {label}, r=1 | C++ speedup at p50 (plan / replan) | "
                f"{grid['plan_p50_speedup']}x / {grid['dynamic_replan_p50_speedup']}x "
                f"(paths identical: {grid['paths_identical']}) |"
            )
    arm = report["arm_rrt_connect"]
    if arm["available"]:
        rows.append(
            f"| Planar 3-link arm RRT-Connect (C++, {arm['scenes']} seeded scenes) | "
            f"Solved scenes (paths re-checked by independent sampling) | "
            f"{arm['solved']}/{arm['scenes']} "
            f"({arm['paths_verified_at_planner_resolution']} verified, "
            f"{arm['paths_clipping_at_half_spacing']} clip at 2x denser sampling) |"
        )
        rows.append(
            f"| Planar 3-link arm RRT-Connect (C++) | Plan time, solved scenes p50 / p95 | "
            f"{arm['solved_p50_ms']} ms / {arm['solved_p95_ms']} ms |"
        )
        rows.append(
            f"| Planar 3-link arm RRT-Connect (C++) | Plan time, all scenes p50 / p95 | "
            f"{arm['all_p50_ms']} ms / {arm['all_p95_ms']} ms |"
        )
    else:
        rows.append("| Planar 3-link arm RRT-Connect | Plan time | not built |")
    rows += [
        (
            f"| 2D EKF Localiser | Predict + update throughput | "
            f"{ekf['ekf_steps_per_sec']:.1f} steps/sec |"
        ),
        (
            f"| 2D EKF Localiser | 30s GPS+IMU vs GPS-Denied VIO RMSE | "
            f"{ekf['gps_30s_rmse_m']} m vs {ekf['gps_denied_vio_30s_rmse_m']} m |"
        ),
        (
            f"| MAVLink v2 (pymavlink) | Binary encode + decode throughput | "
            f"{mav['throughput_msg_per_sec']:.1f} msg/sec ({mav['mean_latency_us']} us/msg) |"
        ),
        (
            f"| OpenCV Perception (480x360) | Contour obstacle pipeline p50 / p95 | "
            f"{perc['opencv_p50_ms']} ms / {perc['opencv_p95_ms']} ms |"
        ),
        (
            f"| FastAPI /health (under load) | "
            f"Responsiveness p50 / p95 ({int(api['requests'])} reqs) | "
            f"{api['health_p50_ms']} ms / {api['health_p95_ms']} ms |"
        ),
        (
            f"| Runtime Memory | Python + OpenCV + pymavlink + FastAPI RSS | "
            f"{api['process_rss_mb']} MB |"
        ),
    ]
    return "\n".join(rows)


def main() -> None:
    report: dict[str, Any] = {
        "astar_50x50": bench_astar_backends(50, iterations=80),
        "astar_100x100": bench_astar_backends(100, iterations=40),
        "arm_rrt_connect": bench_arm(scenes=100),
        "ekf": bench_ekf(steps=2000),
        "mavlink_v2": bench_mavlink(messages=2000),
        "perception_opencv": bench_perception(repeats=10),
        "api_health": bench_api_health(requests_count=100),
    }

    print("=== AERONAV BENCHMARK JSON ===")
    print(json.dumps(report, indent=2))
    print("\n=== AERONAV BENCHMARK MARKDOWN ===")
    print(render_markdown(report))


if __name__ == "__main__":
    main()
