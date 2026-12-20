"""Backend selection, C++/Python parity and backend-parametrised planner behaviour.

Tests that need the compiled ``aeronav_core`` extension are skipped when it is not built, so the
suite passes both with and without the extension.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from app import planner as planner_module
from app.main import app
from app.planner import (
    BACKEND_ENV_VAR,
    CPP_AVAILABLE,
    HeuristicName,
    OccupancyGridPlanner,
    resolve_backend,
)
from fastapi.testclient import TestClient

needs_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason="aeronav_core extension not built")

BACKENDS = [
    pytest.param("python", id="python"),
    pytest.param("cpp", id="cpp", marks=needs_cpp),
]


# --------------------------------------------------------------------------- backend selection


def test_env_var_forces_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BACKEND_ENV_VAR, "python")
    assert resolve_backend() == "python"
    assert OccupancyGridPlanner().backend == "python"


def test_auto_follows_extension_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(BACKEND_ENV_VAR, raising=False)
    assert resolve_backend() == ("cpp" if CPP_AVAILABLE else "python")
    monkeypatch.setenv(BACKEND_ENV_VAR, "auto")
    assert resolve_backend() == ("cpp" if CPP_AVAILABLE else "python")


def test_explicit_argument_beats_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BACKEND_ENV_VAR, "cpp")
    assert resolve_backend("python") == "python"


def test_forced_cpp_without_extension_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner_module, "CPP_AVAILABLE", False)
    with pytest.raises(ImportError, match="not built"):
        resolve_backend("cpp")


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown planner backend"):
        resolve_backend("fortran")


def test_health_reports_active_backend() -> None:
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["planner_backend"] in ("python", "cpp")


def test_installed_stub_matches_backend_stub() -> None:
    root = Path(__file__).resolve().parents[2]
    shipped = (root / "cpp" / "python" / "aeronav_core.pyi").read_text().splitlines()
    typed = (root / "backend" / "stubs" / "aeronav_core.pyi").read_text().splitlines()
    assert shipped == typed


# ------------------------------------------------------- behaviour, parametrised over backends


@pytest.mark.parametrize("backend", BACKENDS)
def test_diagonal_cost_and_smoothing(backend: str) -> None:
    planner = OccupancyGridPlanner(20, 20, 1.0, inflation_radius=0, backend=backend)
    res = planner.plan((1, 1), (11, 6))
    assert res.reachable
    assert planner.path_length_meters(res.raw_path) == pytest.approx(5.0 * math.sqrt(2.0) + 5.0)
    assert res.smoothed_path == [(1, 1), (11, 6)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_inflation_closes_one_cell_gap(backend: str) -> None:
    planner = OccupancyGridPlanner(20, 20, 0.5, inflation_radius=0, backend=backend)
    for y in range(20):
        if y != 10:
            planner.set_obstacle(10, y)
    assert planner.plan((2, 10), (17, 10)).reachable
    planner.set_inflation_radius(1)
    blocked = planner.plan((2, 10), (17, 10))
    assert not blocked.reachable
    assert blocked.nodes_expanded > 0
    assert "No collision-free path" in blocked.reason


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_corner_cutting_and_smoothed_los(backend: str) -> None:
    planner = OccupancyGridPlanner(30, 30, 0.5, inflation_radius=1, backend=backend)
    for y in range(4, 22):
        planner.set_obstacle(14, y)
    res = planner.plan((3, 12), (26, 12))
    assert res.reachable
    assert len(res.smoothed_path) < len(res.raw_path)
    for a, b in zip(res.smoothed_path[:-1], res.smoothed_path[1:], strict=True):
        assert planner.has_line_of_sight(a, b)
    for (x0, y0), (x1, y1) in zip(res.raw_path[:-1], res.raw_path[1:], strict=True):
        if x0 != x1 and y0 != y1:
            assert planner.is_free(x1, y0) and planner.is_free(x0, y1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_replanning_is_deterministic(backend: str) -> None:
    planner = OccupancyGridPlanner(25, 25, 0.5, inflation_radius=1, backend=backend)
    initial = planner.plan((2, 12), (22, 12))
    for y in range(10, 15):
        planner.set_obstacle(12, y)
    a = planner.replan_if_obstructed((2, 12), (22, 12), initial.smoothed_path, 0)
    b = planner.replan_if_obstructed((2, 12), (22, 12), initial.smoothed_path, 0)
    assert a.replanned and a.reachable
    assert a.smoothed_path == b.smoothed_path and a.raw_path == b.raw_path


# --------------------------------------------------------------------------------- parity

PARITY_SEED = 20240607
PARITY_GRIDS = 200
HEURISTICS: tuple[HeuristicName, HeuristicName] = ("octile", "euclidean")


@needs_cpp
def test_python_and_cpp_planners_agree_on_randomised_grids() -> None:
    rng = np.random.default_rng(PARITY_SEED)
    compared = 0
    for _ in range(PARITY_GRIDS):
        size = int(rng.integers(20, 101))
        density = float(rng.uniform(0.0, 0.35))
        inflation = int(rng.integers(0, 3))
        mask = rng.random((size, size)) < density
        cells = [(int(x), int(y)) for y, x in np.argwhere(mask)]

        py = OccupancyGridPlanner(size, size, 0.5, inflation, backend="python")
        cpp = OccupancyGridPlanner(size, size, 0.5, inflation, backend="cpp")
        py.set_obstacles_batch(cells)
        cpp.set_obstacles_batch(cells)

        free = np.argwhere(py.inflated_grid == 0)
        if len(free) < 2:
            continue
        sy, sx = free[int(rng.integers(len(free)))]
        gy, gx = free[int(rng.integers(len(free)))]
        start, goal = (int(sx), int(sy)), (int(gx), int(gy))

        for h in HEURISTICS:
            a = py.plan(start, goal, heuristic=h)
            b = cpp.plan(start, goal, heuristic=h)
            assert a.reachable == b.reachable
            if not a.reachable:
                if h == "octile":
                    assert a.nodes_expanded == b.nodes_expanded
                continue
            compared += 1
            # Equal optimal cost on both backends for both heuristics.
            assert py.path_length_meters(a.raw_path) == pytest.approx(
                cpp.path_length_meters(b.raw_path), rel=1e-9, abs=1e-9
            )
            if h == "octile":
                # Octile arithmetic is exact IEEE-754 on both sides, so expansion order,
                # tie-breaking and therefore the full result match bit for bit.
                assert a.raw_path == b.raw_path
                assert a.smoothed_path == b.smoothed_path
                assert a.nodes_expanded == b.nodes_expanded
                assert a.path_length_m == b.path_length_m
            else:
                # math.hypot (CPython) and std::hypot (libm/UCRT) may differ in the last ulp,
                # which can flip an f-score tie; only the optimal cost is guaranteed to match.
                assert cpp.path_length_meters(b.smoothed_path) <= (
                    cpp.path_length_meters(b.raw_path) + 1e-9
                )
    assert compared > PARITY_GRIDS  # the sweep actually exercised reachable cases


@needs_cpp
def test_cpp_smoothing_and_los_match_python_reference() -> None:
    rng = np.random.default_rng(PARITY_SEED + 1)
    py = OccupancyGridPlanner(60, 60, 0.5, 1, backend="python")
    cpp = OccupancyGridPlanner(60, 60, 0.5, 1, backend="cpp")
    cells = [(int(x), int(y)) for y, x in np.argwhere(rng.random((60, 60)) < 0.2)]
    py.set_obstacles_batch(cells)
    cpp.set_obstacles_batch(cells)
    for _ in range(500):
        a = (int(rng.integers(-3, 63)), int(rng.integers(-3, 63)))
        b = (int(rng.integers(-3, 63)), int(rng.integers(-3, 63)))
        assert py.has_line_of_sight(a, b) == cpp.has_line_of_sight(a, b), (a, b)
