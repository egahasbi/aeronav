from __future__ import annotations

import math

import pytest
from app.planner import OccupancyGridPlanner, supercover_line


def test_astar_optimal_straight_and_diagonal_cost() -> None:
    planner = OccupancyGridPlanner(width=20, height=20, cell_size_m=1.0, inflation_radius=0)
    res_octile = planner.plan((1, 1), (11, 6), heuristic="octile")
    res_euclid = planner.plan((1, 1), (11, 6), heuristic="euclidean")

    assert res_octile.reachable is True
    assert res_euclid.reachable is True
    # Exact 8-connected raw path cost for dx=10, dy=5 is 5*sqrt(2) + 5.
    expected_raw = 5.0 * math.sqrt(2.0) + 5.0
    assert planner.path_length_meters(res_octile.raw_path) == pytest.approx(expected_raw, rel=1e-6)
    assert planner.path_length_meters(res_euclid.raw_path) == pytest.approx(expected_raw, rel=1e-6)
    # Line-of-sight smoothing collapses an unobstructed path to [start, goal].
    assert res_octile.smoothed_path == [(1, 1), (11, 6)]
    assert res_octile.replan_ms >= 0.0


def test_obstacle_inflation_blocks_narrow_corridor() -> None:
    planner = OccupancyGridPlanner(width=20, height=20, cell_size_m=0.5, inflation_radius=0)
    # Build vertical wall at x=10 with a 1-cell gap at y=10.
    for y in range(20):
        if y != 10:
            planner.set_obstacle(10, y, occupied=True)

    res_no_margin = planner.plan((2, 10), (17, 10))
    assert res_no_margin.reachable is True
    assert (10, 10) in res_no_margin.raw_path

    # With inflation_radius=1, obstacles at (10, 9) and (10, 11) inflate over (10, 10).
    planner.set_inflation_radius(1)
    res_inflated = planner.plan((2, 10), (17, 10))
    assert res_inflated.reachable is False
    assert "No collision-free path" in res_inflated.reason


def test_no_diagonal_corner_cutting() -> None:
    planner = OccupancyGridPlanner(width=10, height=10, cell_size_m=1.0, inflation_radius=0)
    # Checkerboard pinch at (4, 5) and (5, 4) blocks diagonal (4, 4) -> (5, 5).
    planner.set_obstacle(4, 5, True)
    planner.set_obstacle(5, 4, True)
    res = planner.plan((4, 4), (5, 5))
    assert res.reachable is True
    for (x0, y0), (x1, y1) in zip(res.raw_path[:-1], res.raw_path[1:], strict=True):
        if x0 != x1 and y0 != y1:
            assert planner.is_free(x1, y0, use_inflation=False)
            assert planner.is_free(x0, y1, use_inflation=False)


def test_path_smoothing_preserves_safety_margin() -> None:
    planner = OccupancyGridPlanner(width=30, height=30, cell_size_m=0.5, inflation_radius=1)
    for y in range(4, 22):
        planner.set_obstacle(14, y, True)

    res = planner.plan((3, 12), (26, 12))
    assert res.reachable is True
    assert len(res.smoothed_path) < len(res.raw_path)
    assert res.smoothed_path[0] == (3, 12)
    assert res.smoothed_path[-1] == (26, 12)
    for a, b in zip(res.smoothed_path[:-1], res.smoothed_path[1:], strict=True):
        assert planner.has_line_of_sight(a, b, use_inflation=True)


def test_dynamic_replanning_triggers_only_when_obstructed() -> None:
    planner = OccupancyGridPlanner(width=25, height=25, cell_size_m=0.5, inflation_radius=1)
    initial = planner.plan((2, 12), (22, 12))
    assert initial.reachable is True

    # Placing a distant obstacle off the corridor should NOT trigger replanning.
    planner.set_obstacle(12, 2, True)
    unchanged = planner.replan_if_obstructed((2, 12), (22, 12), initial.smoothed_path, 0)
    assert unchanged.reachable is True
    assert unchanged.replanned is False

    # Dropping a barrier directly on the active corridor MUST trigger deterministic replanning.
    for y in range(10, 15):
        planner.set_obstacle(12, y, True)
    replanned_a = planner.replan_if_obstructed((2, 12), (22, 12), initial.smoothed_path, 0)
    replanned_b = planner.replan_if_obstructed((2, 12), (22, 12), initial.smoothed_path, 0)
    assert replanned_a.reachable is True
    assert replanned_a.replanned is True
    assert replanned_a.smoothed_path == replanned_b.smoothed_path
    assert replanned_a.replan_ms >= 0.0


def test_edge_cases_bounds_and_same_cell() -> None:
    planner = OccupancyGridPlanner(width=12, height=12, cell_size_m=0.5, inflation_radius=1)
    same = planner.plan((3, 3), (3, 3))
    assert same.reachable is True
    assert same.smoothed_path == [(3, 3)]
    assert same.path_length_m == 0.0

    oob = planner.plan((-1, 0), (5, 5))
    assert oob.reachable is False
    assert "out of grid bounds" in oob.reason

    planner.set_obstacle(5, 5, True)
    blocked_goal = planner.plan((1, 1), (5, 5))
    assert blocked_goal.reachable is False
    assert "occupied" in blocked_goal.reason

    line = supercover_line((0, 0), (2, 2))
    assert (0, 0) in line and (2, 2) in line
    assert (1, 0) in line and (0, 1) in line

    # Replan must trigger when goal_cell changed or active_waypoint_idx is past path end.
    p = planner.plan((1, 1), (9, 9))
    assert p.reachable is True
    changed_goal = planner.replan_if_obstructed((1, 1), (10, 9), p.smoothed_path, 0)
    assert changed_goal.replanned is True
    assert changed_goal.smoothed_path[-1] == (10, 9)

    past_end = planner.replan_if_obstructed((1, 1), (9, 9), p.smoothed_path, len(p.smoothed_path))
    assert past_end.replanned is True
