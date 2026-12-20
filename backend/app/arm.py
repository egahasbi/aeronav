"""Planar 3-link arm motion planning (RRT-Connect) backed by the C++ ``aeronav_core`` extension.

Unlike the grid A* planner there is no pure-Python fallback: without the extension the arm
endpoints report 503 and the rest of the app is unaffected. Everything here is a software
simulation of an idealised planar arm.
"""

from __future__ import annotations

import math
import time

import numpy as np

from app.planner import CPP_AVAILABLE, aeronav_core
from app.schemas import ArmCircle, ArmPlanRequest, ArmPlanResponse, ArmRect

ARM_AVAILABLE: bool = CPP_AVAILABLE and hasattr(aeronav_core, "ArmScene")

UNAVAILABLE_MESSAGE = (
    "The arm planner needs the aeronav_core C++ extension (build it with `pip install ./cpp`)."
)


def build_scene(req: ArmPlanRequest) -> aeronav_core.ArmScene:
    """Construct the C++ scene; raises ValueError for geometrically invalid input."""
    return aeronav_core.ArmScene(
        link_lengths=req.link_lengths,
        base=(req.base[0], req.base[1]),
        link_radius=req.link_radius,
        joint_min=req.joint_min,
        joint_max=req.joint_max,
        circles=[(c.x, c.y, c.radius) for c in req.circles],
        rects=[(r.x_min, r.y_min, r.x_max, r.y_max) for r in req.rects],
    )


def joint_path_length(path: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:], strict=False))


def plan_arm(req: ArmPlanRequest, scene: aeronav_core.ArmScene | None = None) -> ArmPlanResponse:
    scene = scene or build_scene(req)
    t0 = time.perf_counter()
    status, path, iterations, tree_nodes = scene.plan(
        req.start,
        req.goal,
        seed=req.seed,
        max_iterations=req.max_iterations,
        step_size=req.step_size,
        edge_resolution=req.edge_resolution,
        smoothing_iterations=req.smoothing_iterations,
    )
    plan_ms = (time.perf_counter() - t0) * 1000.0
    return ArmPlanResponse(
        found=status == "success",
        status=status,
        path=path,
        link_points=[[[x, y] for x, y in scene.forward_kinematics(q)] for q in path],
        iterations=iterations,
        tree_nodes=tree_nodes,
        plan_ms=plan_ms,
        path_length_rad=joint_path_length(path),
    )


def generate_demo_scene(seed: int) -> ArmPlanRequest:
    """Deterministic random scene: a few circles/rectangles plus a free start and goal.

    The same seed always yields the same scene and the same planner seed, so UI runs and the
    benchmark are reproducible. Scenes are not guaranteed solvable.
    """
    rng = np.random.default_rng(seed)
    base_req = ArmPlanRequest(start=[0.0, 0.0, 0.0], goal=[0.0, 0.0, 0.0], seed=seed)
    reach = sum(base_req.link_lengths)

    # Obstacles sit beyond the first link's sweep. Link 1 is rigid, so an obstacle inside its
    # sweep radius splits joint 1's range into disconnected pieces and most scenes become
    # unsolvable by construction (seen empirically with obstacles from 0.6 m out).
    inner = base_req.link_lengths[0] + 0.15

    def sample_center(margin: float) -> tuple[float, float]:
        dist = float(rng.uniform(inner, reach - margin))
        ang = float(rng.uniform(-math.pi, math.pi))
        return dist * math.cos(ang), dist * math.sin(ang)

    for _ in range(50):
        circles = []
        for _ in range(int(rng.integers(2, 5))):
            radius = float(rng.uniform(0.1, 0.25))
            cx, cy = sample_center(0.2)
            circles.append(ArmCircle(x=cx, y=cy, radius=radius))
        rects = []
        for _ in range(int(rng.integers(1, 3))):
            w = float(rng.uniform(0.2, 0.5))
            h = float(rng.uniform(0.2, 0.5))
            cx, cy = sample_center(0.3)
            rects.append(
                ArmRect(x_min=cx - w / 2, y_min=cy - h / 2, x_max=cx + w / 2, y_max=cy + h / 2)
            )
        scene_req = base_req.model_copy(update={"circles": circles, "rects": rects})
        scene = build_scene(scene_req)

        def sample_free(scene: aeronav_core.ArmScene = scene) -> list[float] | None:
            for _ in range(500):
                q = [float(rng.uniform(-math.pi, math.pi)) for _ in range(3)]
                if not scene.in_collision(q):
                    return q
            return None

        start = sample_free()
        goal = sample_free()
        for _ in range(200):
            if start is None or goal is None or math.dist(start, goal) >= 1.0:
                break
            goal = sample_free()
        if start is not None and goal is not None and math.dist(start, goal) >= 1.0:
            return scene_req.model_copy(update={"start": start, "goal": goal})
    raise RuntimeError(f"could not generate a demo arm scene for seed {seed}")
