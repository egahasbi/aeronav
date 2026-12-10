"""PX4 SITL MAVLink v2 Offboard UDP bridge with heartbeat watchdog and failsafe hover.

Connects to a local PX4 SITL instance (`udp:127.0.0.1:14540`), streams 20 Hz
`SET_POSITION_TARGET_LOCAL_NED` waypoints, and automatically switches to hold
position if PX4 heartbeat telemetry drops beyond `watchdog_sec`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402


def load_local_waypoints_from_plan(plan_path: Path) -> list[tuple[float, float, float]]:
    """Parse a QGroundControl .plan JSON exported by AeroNav into NED (N, E, D) tuples."""
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    mission = data["mission"]
    home_lat, home_lon, _ = mission["plannedHomePosition"]
    earth_r = 6378137.0
    cos_lat = math.cos(math.radians(home_lat))

    waypoints: list[tuple[float, float, float]] = []
    for item in mission["items"]:
        if item.get("command") == 16:  # MAV_CMD_NAV_WAYPOINT
            params = item["params"]
            lat, lon, alt = float(params[4]), float(params[5]), float(params[6])
            north = math.radians(lat - home_lat) * earth_r
            east = math.radians(lon - home_lon) * earth_r * cos_lat
            waypoints.append((north, east, -alt))
    return waypoints


def run_offboard_bridge(
    connection_url: str,
    waypoints_ned: list[tuple[float, float, float]],
    rate_hz: float = 20.0,
    watchdog_sec: float = 1.0,
) -> None:
    conn = mavutil.mavlink_connection(connection_url, source_system=255, source_component=190)
    print(f"Waiting for PX4 SITL heartbeat on {connection_url}...")
    hb = conn.wait_heartbeat(timeout=15)
    if hb is None:
        raise TimeoutError(f"No PX4 SITL heartbeat received on {connection_url} within 15s")
    print(
        f"Connected to sysid={conn.target_system} compid={conn.target_component}. "
        f"Loaded {len(waypoints_ned)} waypoints."
    )

    boot_t0 = time.monotonic()
    last_hb = time.monotonic()
    period = 1.0 / max(rate_hz, 2.0)
    wp_idx = 0
    hold_ned = waypoints_ned[0] if waypoints_ned else (0.0, 0.0, -2.5)
    cur_ned = hold_ned
    # Ignore velocity, acceleration, yaw, and yaw_rate while keeping FORCE_SET (bit 9) clear.
    type_mask = 0b0000_1101_1111_1000

    # Stream 20 setpoints before requesting Offboard mode + Arm (PX4 safety precondition).
    for _ in range(20):
        ms = int((time.monotonic() - boot_t0) * 1000)
        conn.mav.set_position_target_local_ned_send(
            ms,
            conn.target_system,
            conn.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            type_mask,
            hold_ned[0],
            hold_ned[1],
            hold_ned[2],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        time.sleep(period)

    conn.mav.command_long_send(
        conn.target_system,
        conn.target_component,
        mavutil.mavlink.MAV_CMD_DO_SET_MODE,
        0,
        1,
        6,
        0,
        0,
        0,
        0,
        0,
    )
    conn.mav.command_long_send(
        conn.target_system,
        conn.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    try:
        while True:
            msg = conn.recv_match(blocking=False)
            while msg is not None:
                mtype = msg.get_type()
                if mtype == "HEARTBEAT":
                    last_hb = time.monotonic()
                elif mtype == "LOCAL_POSITION_NED":
                    cur_ned = (float(msg.x), float(msg.y), float(msg.z))
                msg = conn.recv_match(blocking=False)

            now = time.monotonic()
            if (now - last_hb) > watchdog_sec:
                print("WARNING: PX4 heartbeat timeout, commanding FAILSAFE_HOVER at last safe pose")
                target = hold_ned
            elif not waypoints_ned:
                target = hold_ned
            else:
                target = waypoints_ned[min(wp_idx, len(waypoints_ned) - 1)]
                dist = math.dist(cur_ned, target)
                if dist < 0.5 and wp_idx < len(waypoints_ned) - 1:
                    wp_idx += 1
                    print(f"Advancing to waypoint {wp_idx + 1}/{len(waypoints_ned)}")
                hold_ned = cur_ned

            ms = int((now - boot_t0) * 1000)
            conn.mav.set_position_target_local_ned_send(
                ms,
                conn.target_system,
                conn.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                type_mask,
                target[0],
                target[1],
                target[2],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )
            time.sleep(period)
    except KeyboardInterrupt:
        print("Offboard bridge stopped by operator.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroNav PX4 SITL MAVLink v2 Offboard Bridge")
    parser.add_argument("--connect", default="udp:127.0.0.1:14540", help="MAVLink UDP endpoint")
    parser.add_argument("--plan", type=Path, help="Optional AeroNav QGC .plan mission file")
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--watchdog-sec", type=float, default=1.0)
    args = parser.parse_args()

    if args.plan is not None:
        if not args.plan.is_file():
            raise FileNotFoundError(f"Mission plan file not found: {args.plan}")
        waypoints = load_local_waypoints_from_plan(args.plan)
    else:
        waypoints = [(0.0, 0.0, -2.5), (8.0, 0.0, -2.5), (8.0, 8.0, -2.5), (0.0, 0.0, -2.5)]

    run_offboard_bridge(
        args.connect,
        waypoints,
        rate_hz=args.rate_hz,
        watchdog_sec=args.watchdog_sec,
    )


if __name__ == "__main__":
    main()
