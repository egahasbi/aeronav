"""ROS 2 Humble 2D A* dynamic obstacle avoidance planner node.

Subscribes:
  - /aeronav/occupancy_grid (nav_msgs/OccupancyGrid, Reliable + Transient Local)
  - /fmu/out/vehicle_local_position (px4_msgs/VehicleLocalPosition or
    geometry_msgs/PoseStamped, Best Effort)
  - /aeronav/goal_pose (geometry_msgs/PoseStamped, Reliable)

Publishes:
  - /aeronav/planned_path (nav_msgs/Path, Reliable)
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

try:
    from px4_msgs.msg import VehicleLocalPosition

    HAS_PX4_MSGS = True
except ImportError:
    VehicleLocalPosition = None
    HAS_PX4_MSGS = False

SQRT2 = math.sqrt(2.0)
OCTILE_DELTA = SQRT2 - 2.0
NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def inflate_grid(raw: np.ndarray, radius: int) -> np.ndarray:
    """Inflate binary obstacle cells using an exact Euclidean disk radius."""
    if radius <= 0:
        return raw.copy()
    h, w = raw.shape
    inflated = raw.copy()
    ys, xs = np.nonzero(raw)
    offsets = [
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]
    for cx, cy in zip(xs.tolist(), ys.tolist(), strict=True):
        for dx, dy in offsets:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h:
                inflated[ny, nx] = 1
    return inflated


def run_astar(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    """8-connected A* with octile heuristic and no corner cutting."""
    h, w = grid.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return []
    if grid[sy, sx] != 0 or grid[gy, gx] != 0:
        return []
    if start == goal:
        return [start]

    total = w * h
    blocked = grid.ravel().tolist()
    start_idx = sy * w + sx
    goal_idx = gy * w + gx
    g_score = [float("inf")] * total
    came_from = [-1] * total
    closed = bytearray(total)
    g_score[start_idx] = 0.0

    dx0, dy0 = abs(gx - sx), abs(gy - sy)
    h0 = (dx0 + dy0) + OCTILE_DELTA * min(dx0, dy0)
    heap: list[tuple[float, float, int]] = [(h0, 0.0, start_idx)]

    while heap:
        _, cur_g, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        closed[cur] = 1
        if cur == goal_idx:
            path: list[tuple[int, int]] = []
            node = goal_idx
            while node != -1:
                path.append((node % w, node // w))
                node = came_from[node]
            path.reverse()
            return path

        cx, cy = cur % w, cur // w
        for dx, dy, cost in NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= w or ny < 0 or ny >= h:
                continue
            n_idx = ny * w + nx
            if closed[n_idx] or blocked[n_idx]:
                continue
            if dx != 0 and dy != 0 and (blocked[cy * w + nx] or blocked[ny * w + cx]):
                continue
            cand_g = cur_g + cost
            if cand_g < g_score[n_idx]:
                g_score[n_idx] = cand_g
                came_from[n_idx] = cur
                adx, ady = abs(gx - nx), abs(gy - ny)
                h_val = (adx + ady) + OCTILE_DELTA * min(adx, ady)
                heapq.heappush(heap, (cand_g + h_val, cand_g, n_idx))
    return []


class AStarPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("a_star_planner_node")
        self.declare_parameter("inflation_radius", 1)
        self.declare_parameter("goal_x_m", 22.0)
        self.declare_parameter("goal_y_m", 22.0)
        self.declare_parameter("map_frame", "odom")

        self.inflation_radius = int(self.get_parameter("inflation_radius").value)
        self.goal_xy = (
            float(self.get_parameter("goal_x_m").value),
            float(self.get_parameter("goal_y_m").value),
        )
        self.map_frame = str(self.get_parameter("map_frame").value)

        self.grid_meta: dict[str, float | int] | None = None
        self.inflated_grid: np.ndarray | None = None
        self.vehicle_xy: tuple[float, float] = (2.0, 2.0)

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        cmd_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(OccupancyGrid, "/aeronav/occupancy_grid", self._on_grid, map_qos)
        self.create_subscription(PoseStamped, "/aeronav/goal_pose", self._on_goal, cmd_qos)
        if HAS_PX4_MSGS:
            self.create_subscription(
                VehicleLocalPosition,
                "/fmu/out/vehicle_local_position",
                self._on_px4_local_pos,
                sensor_qos,
            )
        else:
            self.create_subscription(
                PoseStamped,
                "/fmu/out/vehicle_local_position",
                self._on_pose_local_pos,
                sensor_qos,
            )

        self.path_pub = self.create_publisher(Path, "/aeronav/planned_path", cmd_qos)
        self.get_logger().info(
            f"a_star_planner_node ready "
            f"(inflation={self.inflation_radius}, px4_msgs={HAS_PX4_MSGS})"
        )

    def _on_grid(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        res = float(msg.info.resolution)
        if w <= 0 or h <= 0 or res <= 0.0 or len(msg.data) != w * h:
            self.get_logger().warn(
                f"Ignoring malformed OccupancyGrid (w={w}, h={h}, res={res}, len={len(msg.data)})"
            )
            return
        raw = (np.array(msg.data, dtype=np.int16).reshape((h, w)) >= 50).astype(np.uint8)
        self.inflated_grid = inflate_grid(raw, self.inflation_radius)
        self.grid_meta = {
            "width": w,
            "height": h,
            "resolution": res,
            "origin_x": float(msg.info.origin.position.x),
            "origin_y": float(msg.info.origin.position.y),
        }
        self._replan_and_publish()

    def _on_px4_local_pos(self, msg: Any) -> None:
        # PX4 VehicleLocalPosition uses NED (x=North, y=East); convert to ENU (x=East, y=North).
        self.vehicle_xy = (float(msg.y), float(msg.x))

    def _on_pose_local_pos(self, msg: PoseStamped) -> None:
        self.vehicle_xy = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _on_goal(self, msg: PoseStamped) -> None:
        self.goal_xy = (float(msg.pose.position.x), float(msg.pose.position.y))
        self._replan_and_publish()

    def _world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        assert self.grid_meta is not None
        res = float(self.grid_meta["resolution"])
        ox = float(self.grid_meta["origin_x"])
        oy = float(self.grid_meta["origin_y"])
        w = int(self.grid_meta["width"])
        h = int(self.grid_meta["height"])
        gx = max(0, min(w - 1, int(math.floor((x_m - ox) / res))))
        gy = max(0, min(h - 1, int(math.floor((y_m - oy) / res))))
        return (gx, gy)

    def _replan_and_publish(self) -> None:
        if self.inflated_grid is None or self.grid_meta is None:
            return
        t0 = time.perf_counter()
        start = self._world_to_cell(self.vehicle_xy[0], self.vehicle_xy[1])
        goal = self._world_to_cell(self.goal_xy[0], self.goal_xy[1])
        cells = run_astar(self.inflated_grid, start, goal)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.map_frame

        res = float(self.grid_meta["resolution"])
        ox = float(self.grid_meta["origin_x"])
        oy = float(self.grid_meta["origin_y"])
        for cx, cy in cells:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = ox + (cx + 0.5) * res
            pose.pose.position.y = oy + (cy + 0.5) * res
            pose.pose.position.z = 2.5
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)
        self.get_logger().info(
            f"Published /aeronav/planned_path ({len(cells)} waypoints) in {elapsed_ms:.2f} ms"
        )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = AStarPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
