from __future__ import annotations

import pytest
from app.mavlink_codec import MavlinkV2Codec, build_qgc_plan, local_xy_to_wgs84
from pymavlink.dialects.v20 import common as mavlink2


def test_mavlink_v2_roundtrip_all_five_message_types() -> None:
    codec = MavlinkV2Codec(sysid=1, compid=1)

    hb = codec.emit_heartbeat(timestamp_ms=1000, armed=True, offboard=True, failsafe=False)
    assert hb.magic_hex == "0xFD"
    assert hb.name == "HEARTBEAT"
    assert hb.msgid == 0
    assert hb.fields["type"] == mavlink2.MAV_TYPE_QUADROTOR
    assert hb.fields["autopilot"] == mavlink2.MAV_AUTOPILOT_PX4

    loc = codec.emit_local_position_ned(
        timestamp_ms=1100,
        x_east_m=6.5,
        y_north_m=12.25,
        altitude_m=2.5,
        vx_east_mps=1.2,
        vy_north_mps=-0.4,
    )
    assert loc.magic_hex == "0xFD"
    assert loc.name == "LOCAL_POSITION_NED"
    assert loc.msgid == 32
    # NED x=North, y=East, z=-Altitude.
    assert loc.fields["x"] == pytest.approx(12.25, abs=1e-3)
    assert loc.fields["y"] == pytest.approx(6.5, abs=1e-3)
    assert loc.fields["z"] == pytest.approx(-2.5, abs=1e-3)

    sp = codec.emit_set_position_target_local_ned(
        timestamp_ms=1200,
        target_east_m=8.0,
        target_north_m=15.0,
        target_alt_m=3.0,
        target_vx_east=1.5,
        target_vy_north=0.5,
        target_yaw_rad=0.2,
    )
    assert sp.magic_hex == "0xFD"
    assert sp.name == "SET_POSITION_TARGET_LOCAL_NED"
    assert sp.msgid == 84
    assert sp.fields["x"] == pytest.approx(15.0, abs=1e-3)
    assert sp.fields["y"] == pytest.approx(8.0, abs=1e-3)
    assert sp.fields["z"] == pytest.approx(-3.0, abs=1e-3)

    st = codec.emit_statustext(
        timestamp_ms=1300,
        text="GPS LOST: SWITCHED TO VIO+IMU",
        severity=mavlink2.MAV_SEVERITY_WARNING,
    )
    assert st.magic_hex == "0xFD"
    assert st.name == "STATUSTEXT"
    assert st.msgid == 253
    assert st.fields["text"] == "GPS LOST: SWITCHED TO VIO+IMU"
    assert st.fields["severity"] == mavlink2.MAV_SEVERITY_WARNING

    lat, lon = local_xy_to_wgs84(10.0, 20.0, -6.891480, 107.610659)
    mi = codec.emit_mission_item_int(
        timestamp_ms=1400, seq=2, lat_deg=lat, lon_deg=lon, altitude_m=2.5, current=1
    )
    assert mi.magic_hex == "0xFD"
    assert mi.name == "MISSION_ITEM_INT"
    assert mi.msgid == 73
    assert mi.fields["seq"] == 2
    assert mi.fields["x"] == int(round(lat * 1e7))
    assert mi.fields["y"] == int(round(lon * 1e7))
    # NaN wire field must be sanitized to JSON-safe None.
    assert mi.fields["param4"] is None

    # Extreme ENU yaw wraps cleanly into [-pi, pi] in NED coordinates.
    sp_wrap = codec.emit_set_position_target_local_ned(
        timestamp_ms=1450,
        target_east_m=2.0,
        target_north_m=3.0,
        target_alt_m=2.5,
        target_yaw_rad=-3.0,
    )
    assert -3.1416 <= float(sp_wrap.fields["yaw"]) <= 3.1416

    # Sequence counters advance monotonically per packed packet.
    seqs = [hb.seq, loc.seq, sp.seq, st.seq, mi.seq, sp_wrap.seq]
    assert seqs == [0, 1, 2, 3, 4, 5]

    # Independent raw wire byte parse matches decoded message.
    re_parsed = codec.encode_decode_raw(bytes.fromhex(loc.raw_hex))
    assert len(re_parsed) == 1
    assert re_parsed[0]["mavpackettype"] == "LOCAL_POSITION_NED"


def test_qgc_plan_schema_valid() -> None:
    plan = build_qgc_plan(
        waypoints_xy_m=[(2.0, 2.0), (10.0, 12.0), (22.0, 20.0)],
        origin_lat_deg=-6.891480,
        origin_lon_deg=107.610659,
        home_alt_m=768.0,
        cruise_alt_m=2.5,
        cruise_speed_mps=2.0,
    )
    assert plan["fileType"] == "Plan"
    assert plan["version"] == 1
    assert plan["groundStation"] == "AeroNav GCS"
    mission = plan["mission"]
    assert mission["firmwareType"] == 12
    assert mission["vehicleType"] == 2
    items = mission["items"]
    # Takeoff + 3 waypoints + Land = 5 items.
    assert len(items) == 5
    assert items[0]["command"] == int(mavlink2.MAV_CMD_NAV_TAKEOFF)
    assert all(item["command"] == int(mavlink2.MAV_CMD_NAV_WAYPOINT) for item in items[1:4])
    assert items[-1]["command"] == int(mavlink2.MAV_CMD_NAV_LAND)
    # Coordinates move north-east from home origin.
    assert items[3]["params"][4] > items[1]["params"][4]
    assert items[3]["params"][5] > items[1]["params"][5]
