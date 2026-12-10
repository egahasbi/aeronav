from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from app.localisation import EkfLocaliser2D, NoiseConfig
from app.mavlink_codec import build_qgc_plan

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_ros2_package_structure_and_python_syntax() -> None:
    ros2_pkg = PROJECT_ROOT / "ros2_ws" / "src" / "aeronav_ros2"
    pkg_xml = ros2_pkg / "package.xml"
    assert pkg_xml.is_file()

    tree = ET.parse(pkg_xml)
    root = tree.getroot()
    name_el = root.find("name")
    assert name_el is not None and name_el.text == "aeronav_ros2"

    expected_py = [
        ros2_pkg / "setup.py",
        ros2_pkg / "launch" / "aeronav_sim.launch.py",
        ros2_pkg / "aeronav_ros2" / "a_star_planner_node.py",
        ros2_pkg / "aeronav_ros2" / "px4_offboard_bridge.py",
        ros2_pkg / "aeronav_ros2" / "vio_ekf_node.py",
        PROJECT_ROOT / "px4_bridge" / "mavlink_offboard_sitl.py",
    ]
    for path in expected_py:
        assert path.is_file(), f"Missing expected file {path}"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_px4_bridge_parses_exported_qgc_plan(tmp_path: Path) -> None:
    bridge_path = PROJECT_ROOT / "px4_bridge" / "mavlink_offboard_sitl.py"
    spec = importlib.util.spec_from_file_location("mavlink_offboard_sitl", bridge_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    plan = build_qgc_plan(
        waypoints_xy_m=[(4.0, 6.0), (12.0, 18.0)],
        origin_lat_deg=-6.891480,
        origin_lon_deg=107.610659,
        cruise_alt_m=3.0,
    )
    plan_file = tmp_path / "mission.plan"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")

    ned_waypoints = mod.load_local_waypoints_from_plan(plan_file)
    assert len(ned_waypoints) == 2
    # Local (East=4, North=6, Alt=3) -> NED (North=6, East=4, Down=-3).
    assert ned_waypoints[0][0] == pytest.approx(6.0, abs=0.05)
    assert ned_waypoints[0][1] == pytest.approx(4.0, abs=0.05)
    assert ned_waypoints[0][2] == pytest.approx(-3.0, abs=1e-3)
    assert ned_waypoints[1][0] == pytest.approx(18.0, abs=0.05)
    assert ned_waypoints[1][1] == pytest.approx(12.0, abs=0.05)


def _install_fake_ros2_modules() -> dict[str, types.ModuleType | None]:
    """Install minimal in-memory rclpy/ROS2 message stubs so node logic can be unit-tested."""
    saved: dict[str, types.ModuleType | None] = {}
    fake_now_ns = [0]

    class FakeStamp:
        def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
            self.sec = sec
            self.nanosec = nanosec

    class FakeClock:
        def now(self) -> Any:
            ns = fake_now_ns[0]

            class _Time:
                nanoseconds = ns

                @staticmethod
                def to_msg() -> FakeStamp:
                    return FakeStamp(ns // 1_000_000_000, ns % 1_000_000_000)

            return _Time()

    class FakeParam:
        def __init__(self, value: Any) -> None:
            self.value = value

    class FakeLogger:
        def info(self, _msg: str) -> None:
            pass

        def warn(self, _msg: str) -> None:
            pass

    class FakePublisher:
        def __init__(self) -> None:
            self.messages: list[Any] = []

        def publish(self, msg: Any) -> None:
            self.messages.append(msg)

    class FakeNode:
        def __init__(self, _name: str) -> None:
            self._params: dict[str, Any] = {}
            self._clock = FakeClock()
            self._logger = FakeLogger()

        def declare_parameter(self, name: str, value: Any) -> None:
            self._params[name] = value

        def get_parameter(self, name: str) -> FakeParam:
            return FakeParam(self._params[name])

        def create_subscription(self, *_args: Any, **_kwargs: Any) -> Any:
            return None

        def create_publisher(self, *_args: Any, **_kwargs: Any) -> FakePublisher:
            return FakePublisher()

        def create_timer(self, *_args: Any, **_kwargs: Any) -> Any:
            return None

        def get_clock(self) -> FakeClock:
            return self._clock

        def get_logger(self) -> FakeLogger:
            return self._logger

    class FakeTfBroadcaster:
        def __init__(self, _node: Any) -> None:
            self.transforms: list[Any] = []

        def sendTransform(self, msg: Any) -> None:
            self.transforms.append(msg)

    class SimpleStruct:
        def __init__(self) -> None:
            self.header = types.SimpleNamespace(stamp=FakeStamp(), frame_id="")
            self.child_frame_id = ""
            self.pose = types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                covariance=[0.0] * 36,
            )
            self.transform = types.SimpleNamespace(
                translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
            self.poses: list[Any] = []
            self.data: Any = ""

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod._fake_now_ns = fake_now_ns  # type: ignore[attr-defined]
    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = FakeNode  # type: ignore[attr-defined]
    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.DurabilityPolicy = types.SimpleNamespace(VOLATILE=0, TRANSIENT_LOCAL=1)  # type: ignore[attr-defined]
    rclpy_qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=0)  # type: ignore[attr-defined]
    rclpy_qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=0, RELIABLE=1)  # type: ignore[attr-defined]
    rclpy_qos_mod.QoSProfile = lambda **_kw: None  # type: ignore[attr-defined]

    geom_mod = types.ModuleType("geometry_msgs.msg")
    geom_mod.PoseStamped = SimpleStruct  # type: ignore[attr-defined]
    geom_mod.PoseWithCovarianceStamped = SimpleStruct  # type: ignore[attr-defined]
    geom_mod.TransformStamped = SimpleStruct  # type: ignore[attr-defined]

    nav_mod = types.ModuleType("nav_msgs.msg")
    nav_mod.OccupancyGrid = SimpleStruct  # type: ignore[attr-defined]
    nav_mod.Odometry = SimpleStruct  # type: ignore[attr-defined]
    nav_mod.Path = SimpleStruct  # type: ignore[attr-defined]

    sensor_mod = types.ModuleType("sensor_msgs.msg")
    sensor_mod.Imu = SimpleStruct  # type: ignore[attr-defined]

    std_mod = types.ModuleType("std_msgs.msg")
    std_mod.String = SimpleStruct  # type: ignore[attr-defined]

    tf2_mod = types.ModuleType("tf2_ros")
    tf2_mod.TransformBroadcaster = FakeTfBroadcaster  # type: ignore[attr-defined]

    modules: dict[str, types.ModuleType] = {
        "rclpy": rclpy_mod,
        "rclpy.node": rclpy_node_mod,
        "rclpy.qos": rclpy_qos_mod,
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": geom_mod,
        "nav_msgs": types.ModuleType("nav_msgs"),
        "nav_msgs.msg": nav_mod,
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": sensor_mod,
        "std_msgs": types.ModuleType("std_msgs"),
        "std_msgs.msg": std_mod,
        "tf2_ros": tf2_mod,
    }
    for name, mod in modules.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    return saved


def _restore_modules(saved: dict[str, types.ModuleType | None]) -> None:
    for name, orig in saved.items():
        if orig is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = orig


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ros2_nodes_runtime_logic_under_stubbed_rclpy() -> None:
    ros2_pkg = PROJECT_ROOT / "ros2_ws" / "src" / "aeronav_ros2" / "aeronav_ros2"
    saved = _install_fake_ros2_modules()
    try:
        planner_mod = _load_module("test_ros2_planner", ros2_pkg / "a_star_planner_node.py")
        ekf_mod = _load_module("test_ros2_ekf", ros2_pkg / "vio_ekf_node.py")
        bridge_mod = _load_module("test_ros2_bridge", ros2_pkg / "px4_offboard_bridge.py")

        # 1. ROS 2 A* node inflation + pathfinding + no-corner-cutting.
        raw = np.zeros((12, 12), dtype=np.uint8)
        for y in range(12):
            if y != 6:
                raw[y, 6] = 1
        assert len(planner_mod.run_astar(raw, (1, 6), (10, 6))) > 0
        inflated = planner_mod.inflate_grid(raw, 1)
        assert planner_mod.run_astar(inflated, (1, 6), (10, 6)) == []

        # 2. ROS 2 VIO EKF node matches backend EkfLocaliser2D predict + VIO update exactly.
        ros_ekf = ekf_mod.VioEkfNode()
        ref_ekf = EkfLocaliser2D((0.0, 0.0, 0.0, 0.0, 0.0), noise=NoiseConfig())

        imu0 = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1, nanosec=0)),
            linear_acceleration=types.SimpleNamespace(x=0.0, y=0.0),
            angular_velocity=types.SimpleNamespace(z=0.0),
        )
        imu1 = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1, nanosec=100_000_000)),
            linear_acceleration=types.SimpleNamespace(x=0.8, y=-0.2),
            angular_velocity=types.SimpleNamespace(z=0.15),
        )
        vio1 = types.SimpleNamespace(
            twist=types.SimpleNamespace(
                twist=types.SimpleNamespace(linear=types.SimpleNamespace(x=0.45, y=-0.05))
            )
        )
        ros_ekf._on_imu(imu0)
        ros_ekf._on_imu(imu1)
        ros_ekf._on_vio(vio1)

        ref_ekf.predict(0.8, -0.2, 0.15, 0.1)
        ref_ekf.update_vio(0.45, -0.05)

        assert np.allclose(ros_ekf.x, ref_ekf.x, atol=1e-12)
        assert np.allclose(ros_ekf.P, ref_ekf.P, atol=1e-12)
        assert len(ros_ekf.pose_pub.messages) == 2
        assert len(ros_ekf.tf_broadcaster.transforms) == 2

        # Zero-noise override must not raise LinAlgError.
        ros_ekf.vio_std = 0.0
        ros_ekf._on_vio(vio1)

        # 3. ROS 2 PX4 Offboard bridge FSM + INIT empty-path guard + watchdog failsafe.
        fake_now_ns = sys.modules["rclpy"]._fake_now_ns
        fake_now_ns[0] = 1_000_000_000
        bridge = bridge_mod.Px4OffboardBridgeNode()

        empty_path = types.SimpleNamespace(poses=[])
        bridge._on_path(empty_path)
        bridge._control_tick()
        assert bridge.state == bridge_mod.OffboardState.INIT
        assert len(bridge.fallback_sp_pub.messages) == 0

        pose_msg = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(position=types.SimpleNamespace(x=3.0, y=4.0))
            )
        )
        bridge._on_pose(pose_msg)
        assert bridge.state == bridge_mod.OffboardState.PREFLIGHT_STREAM

        for step in range(20):
            fake_now_ns[0] += 50_000_000
            bridge._on_pose(pose_msg)
            bridge._control_tick()
            if step < 19:
                assert bridge.state == bridge_mod.OffboardState.PREFLIGHT_STREAM
        assert bridge.state == bridge_mod.OffboardState.ARMED_OFFBOARD

        valid_path = types.SimpleNamespace(
            poses=[
                types.SimpleNamespace(
                    pose=types.SimpleNamespace(position=types.SimpleNamespace(x=5.0, y=6.0))
                )
            ]
        )
        bridge._on_path(valid_path)
        fake_now_ns[0] += 50_000_000
        bridge._on_pose(pose_msg)
        bridge._control_tick()
        assert bridge.state == bridge_mod.OffboardState.FOLLOWING_PATH

        # Watchdog timeout (> 0.5 s without pose) transitions to FAILSAFE_HOVER.
        fake_now_ns[0] += 600_000_000
        bridge._control_tick()
        assert bridge.state == bridge_mod.OffboardState.FAILSAFE_HOVER
    finally:
        _restore_modules(saved)
