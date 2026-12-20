"""Planar 3-link arm: demo scenes, REST endpoints and RRT-Connect path validity.

Tests that need the compiled extension are skipped when it is not built; the 503 behaviour is
checked either way.
"""

from __future__ import annotations

import math

import pytest
from app import arm
from app.main import app
from app.schemas import ArmPlanRequest
from fastapi.testclient import TestClient

needs_arm = pytest.mark.skipif(not arm.ARM_AVAILABLE, reason="aeronav_core extension not built")

HALF_PI = math.pi / 2


def free_request(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {"start": [0.0, 0.0, 0.0], "goal": [HALF_PI, 0.0, 0.0]}
    body.update(overrides)
    return body


# ------------------------------------------------------------------------- availability


def test_arm_endpoints_report_503_without_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arm, "ARM_AVAILABLE", False)
    with TestClient(app) as client:
        assert client.post("/api/arm/plan", json=free_request()).status_code == 503
        assert client.get("/api/arm/demo-scene").status_code == 503
        assert client.get("/health").json()["arm_planner_available"] is False


@needs_arm
def test_health_advertises_arm_planner() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json()["arm_planner_available"] is True


# ----------------------------------------------------------------------- request validation


@needs_arm
@pytest.mark.parametrize(
    "overrides",
    [
        {"start": [0.0, 0.0]},
        {"link_lengths": [1.0, -0.5, 0.5]},
        {"rects": [{"x_min": 1.0, "y_min": 0.0, "x_max": 0.0, "y_max": 1.0}]},
        {"circles": [{"x": 0.0, "y": 0.0, "radius": -1.0}]},
        {"step_size": 0.0},
        {"max_iterations": 10**9},
        {"seed": -1},
    ],
)
def test_invalid_requests_are_rejected(overrides: dict[str, object]) -> None:
    with TestClient(app) as client:
        assert client.post("/api/arm/plan", json=free_request(**overrides)).status_code == 422


@needs_arm
def test_out_of_limit_goal_reports_invalid_input() -> None:
    with TestClient(app) as client:
        res = client.post("/api/arm/plan", json=free_request(goal=[10.0, 0.0, 0.0]))
    assert res.status_code == 200
    assert res.json()["status"] == "invalid_input"
    assert res.json()["found"] is False


# ------------------------------------------------------------------------------ planning


@needs_arm
def test_free_space_plan_matches_hand_computed_forward_kinematics() -> None:
    with TestClient(app) as client:
        body = client.post("/api/arm/plan", json=free_request()).json()
    assert body["found"] is True
    # Default links 1.0 + 0.8 + 0.5 = 2.3: straight along +x, then straight along +y.
    first, last = body["link_points"][0], body["link_points"][-1]
    assert first[0] == pytest.approx([0.0, 0.0])
    assert first[3] == pytest.approx([2.3, 0.0])
    assert last[3] == pytest.approx([0.0, 2.3], abs=1e-9)
    assert body["path_length_rad"] == pytest.approx(HALF_PI)


@needs_arm
def test_colliding_start_is_reported_not_raised() -> None:
    body = free_request(circles=[{"x": 1.5, "y": 0.0, "radius": 0.3}])
    with TestClient(app) as client:
        res = client.post("/api/arm/plan", json=body).json()
    assert res["status"] == "start_in_collision"
    assert res["path"] == []


@needs_arm
def test_demo_scene_is_deterministic_and_endpoints_are_free() -> None:
    a = arm.generate_demo_scene(5)
    b = arm.generate_demo_scene(5)
    assert a == b
    assert arm.generate_demo_scene(6) != a
    scene = arm.build_scene(a)
    assert not scene.in_collision(a.start)
    assert not scene.in_collision(a.goal)
    assert math.dist(a.start, a.goal) >= 1.0


@needs_arm
def test_seeded_requests_reproduce_the_same_path() -> None:
    req = arm.generate_demo_scene(3)
    first = arm.plan_arm(req)
    second = arm.plan_arm(req)
    assert first.path == second.path
    assert first.iterations == second.iterations


def check_path_is_valid(req: ArmPlanRequest, path: list[list[float]]) -> None:
    scene = arm.build_scene(req)
    assert path[0] == pytest.approx(req.start, abs=0.0)
    assert path[-1] == pytest.approx(req.goal, abs=0.0)
    for q in path:
        assert scene.within_limits(q)
        assert not scene.in_collision(q)
    # The guarantee is collision-free at the planner's interpolation resolution. This loop
    # re-implements that sampling in Python instead of calling edge_free().
    for a, b in zip(path[:-1], path[1:], strict=True):
        steps = max(1, math.ceil(math.dist(a, b) / req.edge_resolution))
        for i in range(steps + 1):
            q = [x + (y - x) * i / steps for x, y in zip(a, b, strict=True)]
            assert not scene.in_collision(q)


@needs_arm
def test_returned_paths_are_collision_free_over_seeded_scenes() -> None:
    solved = 0
    for seed in range(20):
        req = arm.generate_demo_scene(seed)
        res = arm.plan_arm(req)
        if res.found:
            solved += 1
            check_path_is_valid(req, res.path)
            assert len(res.link_points) == len(res.path)
        else:
            assert res.status == "max_iterations"
    # Random scenes are not guaranteed solvable, but the vast majority should be.
    assert solved >= 14, f"only {solved}/20 seeded scenes solved"


@needs_arm
def test_endpoint_round_trip_on_a_demo_scene() -> None:
    with TestClient(app) as client:
        scene = client.get("/api/arm/demo-scene", params={"seed": 2}).json()
        res = client.post("/api/arm/plan", json=scene).json()
    assert res["status"] in ("success", "max_iterations")
    if res["found"]:
        check_path_is_valid(ArmPlanRequest.model_validate(scene), res["path"])
