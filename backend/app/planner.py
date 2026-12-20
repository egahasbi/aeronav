from __future__ import annotations

import heapq
import math
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

try:  # Optional C++17 core (cpp/); the pure-Python planner below is the fallback.
    import aeronav_core as aeronav_core  # explicit re-export (used by app.arm)

    CPP_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when the extension is not built
    aeronav_core = None  # type: ignore[assignment]
    CPP_AVAILABLE = False

HeuristicName = Literal["octile", "euclidean"]
BackendName = Literal["python", "cpp"]
CellCoord = tuple[int, int]

BACKEND_ENV_VAR = "AERONAV_PLANNER_BACKEND"

SQRT2 = math.sqrt(2.0)
OCTILE_DIAG_DELTA = SQRT2 - 2.0

# 8-connected neighbor offsets: (dx, dy, step_cost)
NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


@dataclass(frozen=True)
class PlanResult:
    reachable: bool
    replanned: bool
    replan_ms: float
    nodes_expanded: int
    path_length_m: float
    raw_path: list[CellCoord]
    smoothed_path: list[CellCoord]
    heuristic: HeuristicName
    inflation_radius: int
    reason: str = ""


def resolve_backend(requested: str | None = None) -> BackendName:
    """Pick the search backend: explicit argument, else $AERONAV_PLANNER_BACKEND, else auto.

    ``auto`` uses the C++ core when ``import aeronav_core`` succeeded and Python otherwise.
    ``cpp`` raises ImportError when the extension is not built; ``python`` always works.
    """
    choice = (requested or os.environ.get(BACKEND_ENV_VAR) or "auto").strip().lower()
    if choice == "python":
        return "python"
    if choice == "cpp":
        if not CPP_AVAILABLE:
            raise ImportError(
                f"{BACKEND_ENV_VAR}=cpp but the aeronav_core extension is not built "
                "(pip install ./cpp)"
            )
        return "cpp"
    if choice == "auto":
        return "cpp" if CPP_AVAILABLE else "python"
    raise ValueError(f"Unknown planner backend {choice!r}; expected auto, cpp or python")


def _disk_kernel(radius: int) -> npt.NDArray[np.uint8]:
    """Exact Euclidean disk structuring element for obstacle inflation."""
    if radius <= 0:
        return np.ones((1, 1), dtype=np.uint8)
    coords = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(coords, coords)
    mask: npt.NDArray[np.uint8] = np.asarray((xx * xx + yy * yy) <= radius * radius, dtype=np.uint8)
    return mask


def supercover_line(start: CellCoord, end: CellCoord) -> list[CellCoord]:
    """Return every grid cell touched by the continuous segment between cell centers."""
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0
    nx = abs(dx)
    ny = abs(dy)
    sign_x = 1 if dx > 0 else -1
    sign_y = 1 if dy > 0 else -1

    px, py = x0, y0
    cells: list[CellCoord] = [(px, py)]
    ix = 0
    iy = 0
    while ix < nx or iy < ny:
        decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
        if decision == 0:
            # Segment passes directly through a grid corner; include both adjacent cells.
            cells.append((px + sign_x, py))
            cells.append((px, py + sign_y))
            px += sign_x
            py += sign_y
            ix += 1
            iy += 1
        elif decision < 0:
            px += sign_x
            ix += 1
        else:
            py += sign_y
            iy += 1
        cells.append((px, py))
    return cells


class OccupancyGridPlanner:
    """2D occupancy grid with Euclidean safety inflation, 8-connected A*, and LOS smoothing."""

    def __init__(
        self,
        width: int = 50,
        height: int = 50,
        cell_size_m: float = 0.5,
        inflation_radius: int = 1,
        heuristic: HeuristicName = "octile",
        backend: str | None = None,
    ) -> None:
        if width < 4 or height < 4:
            raise ValueError("Grid dimensions must be at least 4x4")
        if cell_size_m <= 0.0:
            raise ValueError("cell_size_m must be positive")
        if inflation_radius < 0:
            raise ValueError("inflation_radius must be non-negative")

        self.width = width
        self.height = height
        self.cell_size_m = cell_size_m
        self.inflation_radius = inflation_radius
        self.heuristic: HeuristicName = heuristic
        self.backend: BackendName = resolve_backend(backend)

        self._raw_grid: npt.NDArray[np.uint8] = np.zeros((height, width), dtype=np.uint8)
        self._inflated_grid: npt.NDArray[np.uint8] = np.zeros((height, width), dtype=np.uint8)
        self._inflation_dirty = False

    @property
    def raw_grid(self) -> npt.NDArray[np.uint8]:
        return self._raw_grid

    @property
    def inflated_grid(self) -> npt.NDArray[np.uint8]:
        if self._inflation_dirty:
            self._rebuild_inflation()
        return self._inflated_grid

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def world_to_grid(self, x_m: float, y_m: float) -> CellCoord:
        gx = int(math.floor(x_m / self.cell_size_m))
        gy = int(math.floor(y_m / self.cell_size_m))
        gx = max(0, min(self.width - 1, gx))
        gy = max(0, min(self.height - 1, gy))
        return (gx, gy)

    def grid_to_world(self, cell: CellCoord) -> tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_size_m, (cell[1] + 0.5) * self.cell_size_m)

    def set_inflation_radius(self, radius: int) -> None:
        if radius < 0:
            raise ValueError("inflation_radius must be non-negative")
        if radius != self.inflation_radius:
            self.inflation_radius = radius
            self._inflation_dirty = True

    def set_heuristic(self, heuristic: HeuristicName) -> None:
        self.heuristic = heuristic

    def set_obstacle(self, x: int, y: int, occupied: bool = True) -> bool:
        if not self.in_bounds(x, y):
            return False
        val = np.uint8(1 if occupied else 0)
        if self._raw_grid[y, x] == val:
            return False
        self._raw_grid[y, x] = val
        self._inflation_dirty = True
        return True

    def set_obstacles_batch(self, cells: Iterable[CellCoord], occupied: bool = True) -> int:
        changed = 0
        val = np.uint8(1 if occupied else 0)
        for x, y in cells:
            if self.in_bounds(x, y) and self._raw_grid[y, x] != val:
                self._raw_grid[y, x] = val
                changed += 1
        if changed > 0:
            self._inflation_dirty = True
        return changed

    def clear_obstacles(self) -> None:
        self._raw_grid.fill(0)
        self._inflated_grid.fill(0)
        self._inflation_dirty = False

    def obstacle_cells(self) -> list[list[int]]:
        ys, xs = np.nonzero(self._raw_grid)
        return [[int(x), int(y)] for x, y in zip(xs.tolist(), ys.tolist(), strict=True)]

    def inflated_only_cells(self) -> list[list[int]]:
        inflated = self.inflated_grid
        halo = (inflated > 0) & (self._raw_grid == 0)
        ys, xs = np.nonzero(halo)
        return [[int(x), int(y)] for x, y in zip(xs.tolist(), ys.tolist(), strict=True)]

    def _rebuild_inflation(self) -> None:
        if self.inflation_radius == 0:
            np.copyto(self._inflated_grid, self._raw_grid)
        else:
            kernel = _disk_kernel(self.inflation_radius)
            dilated = cv2.dilate(self._raw_grid, kernel, iterations=1)
            np.copyto(self._inflated_grid, (dilated > 0).astype(np.uint8))
        self._inflation_dirty = False

    def is_free(self, x: int, y: int, use_inflation: bool = True) -> bool:
        if not self.in_bounds(x, y):
            return False
        grid = self.inflated_grid if use_inflation else self._raw_grid
        return bool(grid[y, x] == 0)

    def has_line_of_sight(
        self, start: CellCoord, end: CellCoord, use_inflation: bool = True
    ) -> bool:
        grid = self.inflated_grid if use_inflation else self._raw_grid
        if self.backend == "cpp":
            return bool(aeronav_core.has_line_of_sight(grid, start, end))
        for cx, cy in supercover_line(start, end):
            if not (0 <= cx < self.width and 0 <= cy < self.height):
                return False
            if grid[cy, cx] != 0:
                return False
        return True

    def smooth_path(self, raw_path: list[CellCoord], use_inflation: bool = True) -> list[CellCoord]:
        """Prune redundant waypoints while preserving obstacle clearance along each segment."""
        if len(raw_path) <= 2:
            return list(raw_path)
        if self.backend == "cpp":
            grid = self.inflated_grid if use_inflation else self._raw_grid
            return aeronav_core.smooth_path(grid, raw_path)

        smoothed: list[CellCoord] = [raw_path[0]]
        anchor_idx = 0
        last_idx = len(raw_path) - 1

        while anchor_idx < last_idx:
            # Scan backward from goal so greedy string-pulling finds the farthest visible node.
            next_idx = anchor_idx + 1
            for probe in range(last_idx, anchor_idx + 1, -1):
                if self.has_line_of_sight(raw_path[anchor_idx], raw_path[probe], use_inflation):
                    next_idx = probe
                    break
            smoothed.append(raw_path[next_idx])
            anchor_idx = next_idx

        return smoothed

    def path_length_meters(self, path: list[CellCoord]) -> float:
        if len(path) < 2:
            return 0.0
        total_cells = 0.0
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:], strict=True):
            total_cells += math.hypot(x1 - x0, y1 - y0)
        return total_cells * self.cell_size_m

    def is_path_obstructed(
        self,
        path: list[CellCoord],
        start_segment_idx: int = 0,
        use_inflation: bool = True,
    ) -> bool:
        if not path:
            return True
        clamped_idx = max(0, min(start_segment_idx, len(path) - 1))
        if len(path) == 1:
            return not self.is_free(path[0][0], path[0][1], use_inflation=use_inflation)
        for i in range(clamped_idx, len(path) - 1):
            if not self.has_line_of_sight(path[i], path[i + 1], use_inflation=use_inflation):
                return True
        return False

    def _search(
        self,
        grid: npt.NDArray[np.uint8],
        start: CellCoord,
        goal: CellCoord,
        heuristic: HeuristicName,
    ) -> tuple[bool, list[CellCoord], int]:
        """Run A* on the active backend. Returns (found, raw_path, nodes_expanded)."""
        if self.backend == "cpp":
            found, path, _cost, nodes = aeronav_core.astar(grid, start, goal, heuristic)
            return found, path, nodes
        return self._search_python(grid, start, goal, heuristic)

    def _search_python(
        self,
        grid: npt.NDArray[np.uint8],
        start: CellCoord,
        goal: CellCoord,
        heuristic: HeuristicName,
    ) -> tuple[bool, list[CellCoord], int]:
        sx, sy = start
        gx, gy = goal
        w = self.width
        h = self.height
        total_cells = w * h
        blocked = grid.ravel().tolist()

        start_idx = sy * w + sx
        goal_idx = gy * w + gx

        inf = float("inf")
        g_score = [inf] * total_cells
        came_from = [-1] * total_cells
        closed = bytearray(total_cells)

        g_score[start_idx] = 0.0
        use_octile = heuristic == "octile"
        hypot = math.hypot

        if use_octile:
            dx0 = abs(gx - sx)
            dy0 = abs(gy - sy)
            h0 = (dx0 + dy0) + OCTILE_DIAG_DELTA * (dx0 if dx0 < dy0 else dy0)
        else:
            h0 = hypot(gx - sx, gy - sy)

        # Tie-break on deterministic cell index so replanning stays reproducible.
        open_heap: list[tuple[float, float, int]] = [(h0, 0.0, start_idx)]
        heappush = heapq.heappush
        heappop = heapq.heappop

        nodes_expanded = 0
        found = False

        while open_heap:
            _, cur_g, cur_idx = heappop(open_heap)
            if closed[cur_idx]:
                continue
            closed[cur_idx] = 1
            nodes_expanded += 1

            if cur_idx == goal_idx:
                found = True
                break

            cx = cur_idx % w
            cy = cur_idx // w

            for dx, dy, step_cost in NEIGHBORS_8:
                nx = cx + dx
                ny = cy + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                n_idx = ny * w + nx
                if closed[n_idx] or blocked[n_idx]:
                    continue
                # Prevent diagonal moves from cutting across obstacle corners.
                if dx != 0 and dy != 0 and (blocked[cy * w + nx] or blocked[ny * w + cx]):
                    continue

                tentative_g = cur_g + step_cost
                if tentative_g < g_score[n_idx]:
                    g_score[n_idx] = tentative_g
                    came_from[n_idx] = cur_idx
                    if use_octile:
                        adx = gx - nx if gx >= nx else nx - gx
                        ady = gy - ny if gy >= ny else ny - gy
                        h_val = (adx + ady) + OCTILE_DIAG_DELTA * (adx if adx < ady else ady)
                    else:
                        h_val = hypot(gx - nx, gy - ny)
                    heappush(open_heap, (tentative_g + h_val, tentative_g, n_idx))

        raw_path: list[CellCoord] = []
        if found:
            trace = goal_idx
            while trace != -1:
                raw_path.append((trace % w, trace // w))
                trace = came_from[trace]
        raw_path.reverse()
        return found, raw_path, nodes_expanded

    def plan(
        self,
        start: CellCoord,
        goal: CellCoord,
        heuristic: HeuristicName | None = None,
        use_inflation: bool = True,
    ) -> PlanResult:
        """Compute an optimal 8-connected A* path and smoothed waypoints, measuring replan_ms."""
        t0 = time.perf_counter()
        active_heuristic = heuristic or self.heuristic
        effective_radius = self.inflation_radius if use_inflation else 0

        sx, sy = start
        gx, gy = goal

        if not self.in_bounds(sx, sy):
            return PlanResult(
                reachable=False,
                replanned=True,
                replan_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                path_length_m=0.0,
                raw_path=[],
                smoothed_path=[],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason="Start cell is out of grid bounds",
            )
        if not self.in_bounds(gx, gy):
            return PlanResult(
                reachable=False,
                replanned=True,
                replan_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                path_length_m=0.0,
                raw_path=[],
                smoothed_path=[],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason="Goal cell is out of grid bounds",
            )

        grid = self.inflated_grid if use_inflation else self._raw_grid
        if grid[sy, sx] != 0:
            reason = (
                "Start cell is occupied by an obstacle"
                if self._raw_grid[sy, sx] != 0
                else "Start cell lies inside obstacle safety margin"
            )
            return PlanResult(
                reachable=False,
                replanned=True,
                replan_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                path_length_m=0.0,
                raw_path=[],
                smoothed_path=[],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason=reason,
            )
        if grid[gy, gx] != 0:
            reason = (
                "Goal cell is occupied by an obstacle"
                if self._raw_grid[gy, gx] != 0
                else "Goal cell lies inside obstacle safety margin"
            )
            return PlanResult(
                reachable=False,
                replanned=True,
                replan_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                path_length_m=0.0,
                raw_path=[],
                smoothed_path=[],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason=reason,
            )

        if start == goal:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PlanResult(
                reachable=True,
                replanned=True,
                replan_ms=elapsed_ms,
                nodes_expanded=1,
                path_length_m=0.0,
                raw_path=[start],
                smoothed_path=[start],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason="",
            )

        found, raw_path, nodes_expanded = self._search(grid, start, goal, active_heuristic)

        if not found:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PlanResult(
                reachable=False,
                replanned=True,
                replan_ms=elapsed_ms,
                nodes_expanded=nodes_expanded,
                path_length_m=0.0,
                raw_path=[],
                smoothed_path=[],
                heuristic=active_heuristic,
                inflation_radius=effective_radius,
                reason="No collision-free path exists between start and goal",
            )

        smoothed_path = self.smooth_path(raw_path, use_inflation=use_inflation)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PlanResult(
            reachable=True,
            replanned=True,
            replan_ms=elapsed_ms,
            nodes_expanded=nodes_expanded,
            path_length_m=self.path_length_meters(smoothed_path),
            raw_path=raw_path,
            smoothed_path=smoothed_path,
            heuristic=active_heuristic,
            inflation_radius=effective_radius,
            reason="",
        )

    def replan_if_obstructed(
        self,
        current_cell: CellCoord,
        goal_cell: CellCoord,
        active_smoothed_path: list[CellCoord],
        active_waypoint_idx: int = 0,
        use_inflation: bool = True,
    ) -> PlanResult:
        """Replan deterministically only if the remaining trajectory is blocked."""
        t0 = time.perf_counter()
        if (
            active_smoothed_path
            and active_smoothed_path[-1] == goal_cell
            and 0 <= active_waypoint_idx < len(active_smoothed_path)
        ):
            remaining = [current_cell, *active_smoothed_path[active_waypoint_idx:]]
            obstructed = self.is_path_obstructed(
                remaining, start_segment_idx=0, use_inflation=use_inflation
            )
            if not obstructed:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return PlanResult(
                    reachable=True,
                    replanned=False,
                    replan_ms=elapsed_ms,
                    nodes_expanded=0,
                    path_length_m=self.path_length_meters(active_smoothed_path),
                    raw_path=list(active_smoothed_path),
                    smoothed_path=list(active_smoothed_path),
                    heuristic=self.heuristic,
                    inflation_radius=self.inflation_radius if use_inflation else 0,
                    reason="",
                )
        return self.plan(current_cell, goal_cell, use_inflation=use_inflation)
