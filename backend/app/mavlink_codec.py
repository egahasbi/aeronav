from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

# Force MAVLink v2 wire framing (0xFD header) before importing dialect classes.
os.environ.setdefault("MAVLINK20", "1")

from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

EARTH_RADIUS_M = 6378137.0


@dataclass(frozen=True)
class MavlinkPacketRecord:
    timestamp_ms: int
    msgid: int
    name: str
    seq: int
    sysid: int
    compid: int
    frame_size_bytes: int
    magic_hex: str
    raw_hex: str
    fields: dict[str, Any]


def local_xy_to_wgs84(
    x_east_m: float,
    y_north_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
) -> tuple[float, float]:
    """Convert local planar East/North meters to WGS84 (lat, lon) via tangent plane projection."""
    lat_rad = math.radians(origin_lat_deg)
    d_lat = y_north_m / EARTH_RADIUS_M
    cos_lat = max(math.cos(lat_rad), 1e-6)
    d_lon = x_east_m / (EARTH_RADIUS_M * cos_lat)
    return (
        origin_lat_deg + math.degrees(d_lat),
        origin_lon_deg + math.degrees(d_lon),
    )


class MavlinkV2Codec:
    """Real pymavlink v2 binary frame serializer and CRC-checked parser."""

    def __init__(self, sysid: int = 1, compid: int = 1) -> None:
        self.sysid = sysid
        self.compid = compid
        self._tx = mavlink2.MAVLink(file=None, srcSystem=sysid, srcComponent=compid)
        self._tx.robust_parsing = True
        self._rx = mavlink2.MAVLink(file=None, srcSystem=255, srcComponent=190)
        self._rx.robust_parsing = True

    def _roundtrip(self, msg: Any, timestamp_ms: int) -> MavlinkPacketRecord:
        raw_bytes: bytes = msg.pack(self._tx, force_mavlink1=False)
        # msg.pack() reads self._tx.seq without advancing it; increment mod 256 per MAVLink spec.
        self._tx.seq = (self._tx.seq + 1) % 256
        decoded_msgs = self._rx.parse_buffer(raw_bytes)
        if not decoded_msgs:
            raise RuntimeError(f"MAVLink v2 parser failed to decode frame for {msg.get_type()}")
        decoded = decoded_msgs[-1]
        raw_dict = decoded.to_dict()
        clean_fields: dict[str, Any] = {}
        for key, value in raw_dict.items():
            if key == "mavpackettype":
                continue
            if isinstance(value, bytes):
                clean_fields[key] = value.decode("ascii", errors="replace").rstrip("\x00")
            elif isinstance(value, float):
                # Convert IEEE 754 NaN/Inf (e.g. MISSION_ITEM_INT param4=NaN) to JSON-safe None.
                clean_fields[key] = round(value, 4) if math.isfinite(value) else None
            else:
                clean_fields[key] = value

        header = decoded.get_header()
        magic_byte = raw_bytes[0]
        return MavlinkPacketRecord(
            timestamp_ms=timestamp_ms,
            msgid=int(decoded.get_msgId()),
            name=str(decoded.get_type()),
            seq=int(header.seq),
            sysid=int(header.srcSystem),
            compid=int(header.srcComponent),
            frame_size_bytes=len(raw_bytes),
            magic_hex=f"0x{magic_byte:02X}",
            raw_hex=raw_bytes.hex().upper(),
            fields=clean_fields,
        )

    def encode_decode_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        """Parse arbitrary MAVLink v2 wire bytes into decoded message dictionaries."""
        rx = mavlink2.MAVLink(file=None, srcSystem=255, srcComponent=190)
        rx.robust_parsing = True
        parsed = rx.parse_buffer(raw_bytes) or []
        return [m.to_dict() for m in parsed]

    def emit_heartbeat(
        self,
        timestamp_ms: int,
        armed: bool = True,
        offboard: bool = True,
        failsafe: bool = False,
    ) -> MavlinkPacketRecord:
        base_mode = mavlink2.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        if armed:
            base_mode |= mavlink2.MAV_MODE_FLAG_SAFETY_ARMED
        if offboard:
            base_mode |= mavlink2.MAV_MODE_FLAG_GUIDED_ENABLED
        # PX4 main mode 6 = OFFBOARD, main mode 4 = AUTO.LOITER (failsafe hover).
        custom_mode = (4 << 16) if failsafe else ((6 << 16) if offboard else (1 << 16))
        system_status = (
            mavlink2.MAV_STATE_CRITICAL
            if failsafe
            else (mavlink2.MAV_STATE_ACTIVE if armed else mavlink2.MAV_STATE_STANDBY)
        )
        msg = self._tx.heartbeat_encode(
            type=mavlink2.MAV_TYPE_QUADROTOR,
            autopilot=mavlink2.MAV_AUTOPILOT_PX4,
            base_mode=base_mode,
            custom_mode=custom_mode,
            system_status=system_status,
            mavlink_version=3,
        )
        return self._roundtrip(msg, timestamp_ms)

    def emit_local_position_ned(
        self,
        timestamp_ms: int,
        x_east_m: float,
        y_north_m: float,
        altitude_m: float,
        vx_east_mps: float,
        vy_north_mps: float,
        vz_up_mps: float = 0.0,
    ) -> MavlinkPacketRecord:
        # Map local simulation ENU (x=East, y=North, alt=Up) to MAVLink NED (North, East, Down).
        msg = self._tx.local_position_ned_encode(
            time_boot_ms=timestamp_ms,
            x=float(y_north_m),
            y=float(x_east_m),
            z=float(-altitude_m),
            vx=float(vy_north_mps),
            vy=float(vx_east_mps),
            vz=float(-vz_up_mps),
        )
        return self._roundtrip(msg, timestamp_ms)

    def emit_set_position_target_local_ned(
        self,
        timestamp_ms: int,
        target_east_m: float,
        target_north_m: float,
        target_alt_m: float,
        target_vx_east: float = 0.0,
        target_vy_north: float = 0.0,
        target_yaw_rad: float = 0.0,
    ) -> MavlinkPacketRecord:
        # Mask out acceleration + yaw_rate so PX4 tracks position + feedforward velocity + yaw.
        type_mask = 0b0000_1001_1100_0000
        # Convert ENU yaw (CCW from East) to wrapped NED yaw (CW from North) in [-pi, pi].
        ned_yaw = ((math.pi * 0.5) - target_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        msg = self._tx.set_position_target_local_ned_encode(
            time_boot_ms=timestamp_ms,
            target_system=self.sysid,
            target_component=self.compid,
            coordinate_frame=mavlink2.MAV_FRAME_LOCAL_NED,
            type_mask=type_mask,
            x=float(target_north_m),
            y=float(target_east_m),
            z=float(-target_alt_m),
            vx=float(target_vy_north),
            vy=float(target_vx_east),
            vz=0.0,
            afx=0.0,
            afy=0.0,
            afz=0.0,
            yaw=float(ned_yaw),
            yaw_rate=0.0,
        )
        return self._roundtrip(msg, timestamp_ms)

    def emit_statustext(
        self,
        timestamp_ms: int,
        text: str,
        severity: int = mavlink2.MAV_SEVERITY_INFO,
    ) -> MavlinkPacketRecord:
        encoded_text = text.encode("ascii", errors="replace")[:50]
        msg = self._tx.statustext_encode(
            severity=severity,
            text=encoded_text,
            id=0,
            chunk_seq=0,
        )
        return self._roundtrip(msg, timestamp_ms)

    def emit_mission_item_int(
        self,
        timestamp_ms: int,
        seq: int,
        lat_deg: float,
        lon_deg: float,
        altitude_m: float,
        current: int = 0,
    ) -> MavlinkPacketRecord:
        msg = self._tx.mission_item_int_encode(
            target_system=self.sysid,
            target_component=self.compid,
            seq=seq,
            frame=mavlink2.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            command=mavlink2.MAV_CMD_NAV_WAYPOINT,
            current=current,
            autocontinue=1,
            param1=0.0,
            param2=0.5,
            param3=0.0,
            param4=float("nan"),
            x=int(round(lat_deg * 1e7)),
            y=int(round(lon_deg * 1e7)),
            z=float(altitude_m),
            mission_type=mavlink2.MAV_MISSION_TYPE_MISSION,
        )
        return self._roundtrip(msg, timestamp_ms)


def build_qgc_plan(
    waypoints_xy_m: list[tuple[float, float]],
    origin_lat_deg: float,
    origin_lon_deg: float,
    home_alt_m: float = 768.0,
    cruise_alt_m: float = 2.5,
    cruise_speed_mps: float = 2.0,
) -> dict[str, Any]:
    """Export planned A* waypoints into a QGroundControl .plan JSON mission file."""
    items: list[dict[str, Any]] = []
    if not waypoints_xy_m:
        waypoints_xy_m = [(0.0, 0.0)]

    start_lat, start_lon = local_xy_to_wgs84(
        waypoints_xy_m[0][0], waypoints_xy_m[0][1], origin_lat_deg, origin_lon_deg
    )

    # Item 1: Takeoff from the start coordinate.
    items.append(
        {
            "AMSLAltAboveTerrain": None,
            "Altitude": cruise_alt_m,
            "AltitudeMode": 1,
            "autoContinue": True,
            "command": int(mavlink2.MAV_CMD_NAV_TAKEOFF),
            "doJumpId": 1,
            "frame": int(mavlink2.MAV_FRAME_GLOBAL_RELATIVE_ALT),
            "params": [15.0, 0.0, 0.0, None, start_lat, start_lon, cruise_alt_m],
            "type": "SimpleItem",
        }
    )

    jump_id = 2
    for wx, wy in waypoints_xy_m:
        lat, lon = local_xy_to_wgs84(wx, wy, origin_lat_deg, origin_lon_deg)
        items.append(
            {
                "AMSLAltAboveTerrain": None,
                "Altitude": cruise_alt_m,
                "AltitudeMode": 1,
                "autoContinue": True,
                "command": int(mavlink2.MAV_CMD_NAV_WAYPOINT),
                "doJumpId": jump_id,
                "frame": int(mavlink2.MAV_FRAME_GLOBAL_RELATIVE_ALT),
                "params": [0.0, 0.5, 0.0, None, lat, lon, cruise_alt_m],
                "type": "SimpleItem",
            }
        )
        jump_id += 1

    end_lat, end_lon = local_xy_to_wgs84(
        waypoints_xy_m[-1][0], waypoints_xy_m[-1][1], origin_lat_deg, origin_lon_deg
    )
    items.append(
        {
            "AMSLAltAboveTerrain": None,
            "Altitude": 0.0,
            "AltitudeMode": 1,
            "autoContinue": True,
            "command": int(mavlink2.MAV_CMD_NAV_LAND),
            "doJumpId": jump_id,
            "frame": int(mavlink2.MAV_FRAME_GLOBAL_RELATIVE_ALT),
            "params": [0.0, 0.0, 0.0, None, end_lat, end_lon, 0.0],
            "type": "SimpleItem",
        }
    )

    return {
        "fileType": "Plan",
        "geoFence": {"circles": [], "polygons": [], "version": 2},
        "groundStation": "AeroNav GCS",
        "mission": {
            "cruiseSpeed": cruise_speed_mps,
            "firmwareType": 12,
            "globalPlanAltitudeMode": 1,
            "hoverSpeed": 1.5,
            "items": items,
            "plannedHomePosition": [origin_lat_deg, origin_lon_deg, home_alt_m],
            "vehicleType": 2,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},
        "version": 1,
    }
