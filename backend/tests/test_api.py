from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from app.main import app, simulator
from fastapi.testclient import TestClient


def _strict_json_loads(raw: str) -> dict[str, object]:
    """Reject non-RFC-8259 constants (NaN, Infinity) that crash browser JSON.parse."""

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant not allowed: {token}")

    parsed = json.loads(raw, parse_constant=_reject_constant)
    assert isinstance(parsed, dict)
    return parsed


def test_health_and_mission_lifecycle() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h_data = r_health.json()
        assert h_data["status"] == "ok"

        r_reset = client.post("/api/mission/reset?keep_obstacles=false")
        assert r_reset.status_code == 200
        snap0 = r_reset.json()
        assert snap0["flight_state"] == "IDLE"
        assert snap0["path_reachable"] is True
        assert len(snap0["smoothed_path"]) >= 2

        # Toggle GPS-denied mid-mission and advance ticks.
        r_cfg = client.patch(
            "/api/mission/config",
            json={"gps_denied": True, "loop_closure_enabled": False, "inflation_radius": 1},
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["gps_denied"] is True

        r_step = client.post("/api/mission/step")
        assert r_step.status_code == 200
        snap1 = r_step.json()
        assert snap1["tick"] == 1
        assert len(snap1["recent_mavlink"]) >= 3
        assert any(pkt["magic_hex"] == "0xFD" for pkt in snap1["recent_mavlink"])

        # Add obstacle and verify replan executes.
        r_obs = client.post(
            "/api/mission/obstacles",
            json={"cells": [{"x": 10, "y": 10}, {"x": 10, "y": 11}], "occupied": True},
        )
        assert r_obs.status_code == 200
        assert [10, 10] in r_obs.json()["obstacles"]

        # Export QGroundControl .plan JSON.
        r_plan = client.get("/api/mission/qgc-plan")
        assert r_plan.status_code == 200
        assert "aeronav_mission.plan" in r_plan.headers.get("content-disposition", "")
        plan_json = r_plan.json()
        assert plan_json["fileType"] == "Plan"
        assert len(plan_json["mission"]["items"]) >= 3


def test_perception_endpoints_and_upload_guards() -> None:
    with TestClient(app) as client:
        r_samples = client.get("/api/perception/samples")
        assert r_samples.status_code == 200
        samples = r_samples.json()["samples"]
        assert len(samples) == 3

        r_detect = client.post(
            "/api/perception/detect",
            data={"mode": "opencv_contour", "sample_id": "urban_rooftop"},
        )
        assert r_detect.status_code == 200
        det_data = r_detect.json()
        assert len(det_data["detections"]) >= 3
        assert len(det_data["projected_cells"]) > 0

        # Inject detected obstacles into the live A* grid.
        r_inject = client.post(
            "/api/perception/inject",
            json={
                "cells": det_data["projected_cells"][:12],
                "source_label": "urban_rooftop",
            },
        )
        assert r_inject.status_code == 200
        assert r_inject.json()["replan_ms"] >= 0.0

        # Upload a synthetic valid PNG image.
        img = np.full((240, 320, 3), 210, dtype=np.uint8)
        cv2.rectangle(img, (100, 70), (220, 170), (35, 55, 110), -1)
        ok, png_buf = cv2.imencode(".png", img)
        assert ok
        r_upload = client.post(
            "/api/perception/detect",
            data={"mode": "opencv_contour"},
            files={"file": ("test_frame.png", png_buf.tobytes(), "image/png")},
        )
        assert r_upload.status_code == 200
        assert len(r_upload.json()["detections"]) >= 1

        # Reject invalid image bytes with HTTP 400.
        r_bad = client.post(
            "/api/perception/detect",
            data={"mode": "opencv_contour"},
            files={"file": ("bad.png", b"corrupt-bytes", "image/png")},
        )
        assert r_bad.status_code == 400

        # Reject oversized payload (> 2 MB) with HTTP 413.
        oversized = b"\x00" * (2 * 1024 * 1024 + 128)
        r_big = client.post(
            "/api/perception/detect",
            data={"mode": "opencv_contour"},
            files={"file": ("huge.png", oversized, "image/png")},
        )
        assert r_big.status_code == 413


def test_websocket_telemetry_stream() -> None:
    with TestClient(app) as client:
        client.post("/api/mission/reset?keep_obstacles=false")
        with client.websocket_connect("/ws/telemetry") as ws:
            raw_initial = ws.receive_text()
            initial = _strict_json_loads(raw_initial)
            assert "ground_truth" in initial
            assert "covariance_ellipse" in initial
            # Ensure MISSION_ITEM_INT (param4=NaN on wire) was sanitized to valid RFC 8259 JSON.
            packets = initial["recent_mavlink"]
            assert isinstance(packets, list)
            assert any(pkt["name"] == "MISSION_ITEM_INT" for pkt in packets)
            ws.send_text("ping")
            assert ws.receive_text() == "pong"


def test_midflight_offpath_obstacle_halo_escape_and_goal_update() -> None:
    simulator.reset(keep_obstacles=False)
    simulator.start()
    while simulator.active_waypoint_idx < 2 and simulator.tick < 300:
        simulator.step()
    assert simulator.active_waypoint_idx >= 2
    saved_wp_idx = simulator.active_waypoint_idx
    saved_raw_len = len(simulator.raw_path)
    saved_nodes = simulator.nodes_expanded

    # Placing an obstacle far off-corridor must NOT reset waypoint index or wipe raw_path.
    simulator.update_obstacles([(0, 49)], occupied=True)
    assert simulator.active_waypoint_idx == saved_wp_idx
    assert len(simulator.raw_path) == saved_raw_len
    assert simulator.nodes_expanded == saved_nodes

    # Placing an obstacle 1 cell next to the drone puts it in the safety halo; escape must hold.
    dc = simulator.planner.world_to_grid(simulator.true_x, simulator.true_y)
    adj = (dc[0] + 1, dc[1])
    snap_obs = simulator.update_obstacles([adj], occupied=True)
    assert snap_obs.flight_state == "RUNNING"
    assert snap_obs.path_reachable is True
    for _ in range(5):
        snap_tick = simulator.step()
        assert snap_tick.flight_state in ("RUNNING", "REACHED")
        assert snap_tick.path_reachable is True

    # Complete flight to REACHED, then move goal; UAV must continue from current pose, not reset.
    while simulator.flight_state == "RUNNING" and simulator.tick < 600:
        simulator.step()
    assert simulator.flight_state == "REACHED"
    reached_tick = simulator.tick
    # Stepping after REACHED is a no-op.
    simulator.step(force_step=True)
    assert simulator.tick == reached_tick

    reached_x, reached_y = simulator.true_x, simulator.true_y
    snap_new_goal = simulator.update_waypoints(goal=(10, 40))
    assert snap_new_goal.flight_state == "PAUSED"
    snap_resumed = simulator.start()
    assert snap_resumed.flight_state == "RUNNING"
    assert simulator.true_x == pytest.approx(reached_x, abs=0.05)
    assert simulator.true_y == pytest.approx(reached_y, abs=0.05)


def test_state_version_monotonic_and_reset_halo_consistency() -> None:
    with TestClient(app) as client:
        v0 = client.post("/api/mission/reset?keep_obstacles=false").json()["state_version"]
        v1 = client.patch("/api/mission/config", json={"imu_accel_noise": 0.4}).json()[
            "state_version"
        ]
        v2 = client.post("/api/mission/step").json()["state_version"]
        v3 = client.post(
            "/api/mission/obstacles",
            json={"cells": [{"x": 12, "y": 12}], "occupied": True},
        ).json()["state_version"]
        assert v0 < v1 < v2 < v3

        # Place start adjacent to an obstacle (inside its safety halo) and verify reset matches.
        wp_snap = client.post("/api/mission/waypoints", json={"start": {"x": 11, "y": 12}}).json()
        assert wp_snap["path_reachable"] is True
        reset_snap = client.post("/api/mission/reset?keep_obstacles=true").json()
        assert reset_snap["path_reachable"] is True
        assert reset_snap["state_version"] > wp_snap["state_version"]
