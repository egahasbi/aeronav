from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

__version__: str

def astar(
    grid: npt.NDArray[np.uint8],
    start: tuple[int, int],
    goal: tuple[int, int],
    heuristic: Literal["octile", "euclidean"] = "octile",
) -> tuple[bool, list[tuple[int, int]], float, int]: ...
def smooth_path(
    grid: npt.NDArray[np.uint8], path: list[tuple[int, int]]
) -> list[tuple[int, int]]: ...
def has_line_of_sight(
    grid: npt.NDArray[np.uint8], start: tuple[int, int], end: tuple[int, int]
) -> bool: ...

ArmPlanStatus = Literal[
    "success", "invalid_input", "start_in_collision", "goal_in_collision", "max_iterations"
]

class ArmScene:
    def __init__(
        self,
        link_lengths: Sequence[float],
        base: tuple[float, float],
        link_radius: float,
        joint_min: Sequence[float],
        joint_max: Sequence[float],
        circles: Sequence[Sequence[float]],
        rects: Sequence[Sequence[float]],
    ) -> None: ...
    def forward_kinematics(self, q: Sequence[float]) -> list[tuple[float, float]]: ...
    def in_collision(self, q: Sequence[float]) -> bool: ...
    def within_limits(self, q: Sequence[float]) -> bool: ...
    def edge_free(self, a: Sequence[float], b: Sequence[float], resolution: float) -> bool: ...
    def plan(
        self,
        start: Sequence[float],
        goal: Sequence[float],
        seed: int = 1,
        max_iterations: int = 5000,
        step_size: float = 0.3,
        edge_resolution: float = 0.02,
        smoothing_iterations: int = 200,
    ) -> tuple[ArmPlanStatus, list[list[float]], int, int]: ...
