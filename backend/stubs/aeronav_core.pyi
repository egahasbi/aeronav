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
