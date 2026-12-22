#!/usr/bin/env python3
"""
tests/test_stop_and_scan.py - Unit, Integration & UI Tests for Phase A Cluster Stop-and-Scan
============================================================================================
Run:  python tests/test_stop_and_scan.py
"""

from __future__ import annotations

import ast
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "pipeline",
    ROOT / "module_a",
    ROOT / "module_b",
    ROOT / "module_c",
    ROOT / "module_d",
    ROOT / "dashboard",
    ROOT / "dashboard" / "components",
    ROOT / "dashboard" / "services",
    ROOT / "dashboard" / "views",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import drone_hal as DH
import mission_db as MDB
import mission_planner_adapter as MPA
import module_b_edge as mod_b
import stop_and_scan_controller as SSC


class _FakeMavMsg:
    def __init__(self, mtype: str, **fields: Any) -> None:
        self._mtype = mtype
        for k, v in fields.items():
            setattr(self, k, v)

    def get_type(self) -> str:
        return self._mtype


def test_1_stdlib_purity_and_rdk_x5_profile() -> None:
    print("[1/5] Checking drone_hal.py stdlib purity, RDK_X5_SOLAR_SCOUT profile & router config...")
    hal_src = (ROOT / "module_c" / "drone_hal.py").read_text(encoding="utf-8")
    tree = ast.parse(hal_src)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    non_stdlib = top_imports - sys.stdlib_module_names
    assert not non_stdlib, f"Top-level non-stdlib imports in drone_hal.py: {non_stdlib}"

    prof = DH.get_default_profile("RDK_X5_SOLAR_SCOUT")
    assert prof is not None, "RDK_X5_SOLAR_SCOUT missing from DEFAULT_DRONE_PROFILES"
    assert prof.protocol == "mavlink_v2"
    assert prof.export_format == "qgc_plan"
    assert prof.video_source == "usb_uvc"
    assert prof.has_thermal is False, "Never claim thermal capability on RGB UVC webcam"
    assert "PLACEHOLDER" in prof.notes.upper()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tdb = Path(td) / "rdk_seed.db"
        MDB.init_db(tdb)
        seeded_ids = {d["drone_id"] for d in MDB.list_drones(tdb)}
        assert "RDK_X5_SOLAR_SCOUT" in seeded_ids
        assert len(seeded_ids) >= 12

    router_conf = (ROOT / "pipeline" / "rdk_x5_mavlink_router.conf.example").read_text(encoding="utf-8")
    assert "DeDuplicationPeriod" in router_conf
    assert "Group = gcs_bonded" in router_conf
    assert "106" in router_conf and "132" in router_conf
    print("       PASS")


def test_2_firmware_agnostic_telemetry_and_safety_gates() -> None:
    print("[2/5] Checking ArduPilot/PX4 HEARTBEAT, downward DISTANCE_SENSOR AGL, OPTICAL_FLOW_RAD & safety gates...")
    tr = DH.MavlinkTransport("udp:127.0.0.1:14550", auto_start=False)
    now = time.time()

    # ArduPilot HEARTBEAT -> ARDUPILOT; GCS HEARTBEAT (type=6, autopilot=8) must be ignored
    tr._handle_mavlink_message(_FakeMavMsg("HEARTBEAT", type=2, autopilot=3, base_mode=128), now=now)
    assert tr.latest_telemetry().autopilot_type == "ARDUPILOT"
    assert tr.latest_telemetry().armed is True

    tr._handle_mavlink_message(_FakeMavMsg("HEARTBEAT", type=6, autopilot=8, base_mode=0), now=now + 0.1)
    assert tr.latest_telemetry().autopilot_type == "ARDUPILOT"
    assert tr.latest_telemetry().armed is True, "GCS heartbeat must not overwrite vehicle armed state"

    # PX4 HEARTBEAT -> PX4
    tr._handle_mavlink_message(_FakeMavMsg("HEARTBEAT", type=2, autopilot=12, base_mode=128), now=now + 0.2)
    assert tr.latest_telemetry().autopilot_type == "PX4"

    # Barometric GLOBAL_POSITION_INT at 15.2 m AGL, speed = hypot(0.08, 0.06) = 0.10 m/s
    tr._handle_mavlink_message(
        _FakeMavMsg(
            "GLOBAL_POSITION_INT",
            lat=int(2.2000 * 1e7),
            lon=int(102.2500 * 1e7),
            relative_alt=15200,
            vx=8,
            vy=6,
            vz=-2,
            hdg=18000,
        ),
        now=now + 0.3,
    )
    pose_baro = tr.latest_pose()
    assert pose_baro is not None and abs(pose_baro["altitude_m"] - 15.2) < 1e-6
    assert abs(tr.latest_telemetry().ground_speed_mps - 0.10) < 1e-6

    # Valid downward DISTANCE_SENSOR (orientation=25, 8.45 m) must override barometer in to_module_b_pose()
    tr._handle_mavlink_message(
        _FakeMavMsg(
            "DISTANCE_SENSOR",
            orientation=25,
            current_distance=845,
            min_distance=20,
            max_distance=4000,
            signal_quality=0,  # MAVLink 0 = unset extension field -> valid when within sensor min/max
        ),
        now=now + 0.4,
    )
    pose_rf = tr.latest_pose()
    assert pose_rf is not None and abs(pose_rf["altitude_m"] - 8.45) < 1e-6, pose_rf

    # Forward proximity DISTANCE_SENSOR (orientation=0, 2.10 m) must NEVER overwrite downward AGL
    tr._handle_mavlink_message(
        _FakeMavMsg("DISTANCE_SENSOR", orientation=0, current_distance=210, min_distance=20, max_distance=4000),
        now=now + 0.5,
    )
    pose_after_fwd = tr.latest_pose()
    assert pose_after_fwd is not None and abs(pose_after_fwd["altitude_m"] - 8.45) < 1e-6

    # MAVLink signal_quality=1 (explicit invalid signal) must fall back cleanly to barometric 15.2 m
    tr._handle_mavlink_message(
        _FakeMavMsg(
            "DISTANCE_SENSOR",
            orientation=25,
            current_distance=845,
            min_distance=20,
            max_distance=4000,
            signal_quality=1,
        ),
        now=now + 0.6,
    )
    pose_fallback_invalid = tr.latest_pose()
    assert pose_fallback_invalid is not None and abs(pose_fallback_invalid["altitude_m"] - 15.2) < 1e-6

    # Out-of-window rangefinder reading (55.0 m > 40.0 m) must also fall back to barometric 15.2 m
    tr._handle_mavlink_message(
        _FakeMavMsg(
            "DISTANCE_SENSOR",
            orientation=25,
            current_distance=5500,
            min_distance=20,
            max_distance=6000,
            signal_quality=90,
        ),
        now=now + 0.7,
    )
    pose_fallback_oor = tr.latest_pose()
    assert pose_fallback_oor is not None and abs(pose_fallback_oor["altitude_m"] - 15.2) < 1e-6

    # OPTICAL_FLOW_RAD & gimbal mode detection
    tr._handle_mavlink_message(
        _FakeMavMsg("OPTICAL_FLOW_RAD", quality=218, integrated_x=0.015, integrated_y=-0.008),
        now=now + 0.8,
    )
    tr._handle_mavlink_message(_FakeMavMsg("MOUNT_ORIENTATION", roll=0.0, pitch=-5.0, yaw=0.0), now=now + 0.8)
    tel_snap = tr.latest_telemetry()
    assert tel_snap.optical_flow_quality == 218
    assert tel_snap.camera_mode == "FRONT"

    # Double safety gate checks (disarmed vs disconnected)
    assert tr.send_roi_location(2.2, 102.25)[0] is False
    assert tr.send_roi_none()[0] is False
    assert tr.set_gps_global_origin(2.2, 102.25)[0] is False
    assert tr.set_camera_mode("NADIR")[0] is False

    tr_disconnected = DH.MavlinkTransport("udp:127.0.0.1:14550", live_commands_armed=True, auto_start=False)
    assert tr_disconnected.send_roi_location(2.2, 102.25)[0] is False
    assert tr_disconnected.send_roi_none()[0] is False
    print("       PASS")


def test_3_cluster_stop_and_scan_routes_endurance_and_qgc_plan() -> None:
    print("[3/5] Checking Cluster Grid & Target Stop-and-Scan routes, endurance advisories & QGC .plan ROI...")
    # Compact ~22m x 22m solar sub-block AOI around (2.2000, 102.2500)
    sub_poly = [
        [2.19990, 102.24990],
        [2.19990, 102.25010],
        [2.20010, 102.25010],
        [2.20010, 102.24990],
    ]
    mission_in = {
        "mission_id": "STOP_SCAN_SUBBLOCK",
        "aoi": {"polygon": sub_poly, "grid_heading_deg": 0.0},
        "survey": {"altitude_m": 12.0, "drone_speed_mps": 2.5, "forward_overlap": 0.75, "side_overlap": 0.65},
        "camera": {
            "focal_length_mm": 3.6,
            "sensor_width_mm": 4.8,
            "sensor_height_mm": 2.7,
            "image_w": 1920,
            "image_h": 1080,
        },
    }

    res_2x2 = MPA.generate_route_from_constraints(
        mission_in,
        mission_pattern="stop_and_scan_grid",
        hold_time_s=3.5,
        accept_radius_m=0.45,
        panels_per_stop=4,
        enable_roi=True,
        max_flight_time_min=3.0,  # Tight 3 min battery to verify endurance warning triggers
    )
    res_3x3 = MPA.generate_route_from_constraints(
        mission_in,
        mission_pattern="stop_and_scan_grid",
        hold_time_s=3.5,
        accept_radius_m=0.45,
        panels_per_stop=9,
        enable_roi=True,
        max_flight_time_min=22.0,
    )
    assert res_2x2["ok"] is True and res_3x3["ok"] is True
    stops_2x2 = res_2x2["metrics"]["hover_stop_count"]
    stops_3x3 = res_3x3["metrics"]["hover_stop_count"]
    assert stops_2x2 > stops_3x3 > 0, f"Expected 3x3 ({stops_3x3}) < 2x2 ({stops_2x2}) hover stops"
    assert res_3x3["metrics"]["estimated_duration_s"] < res_2x2["metrics"]["estimated_duration_s"]
    assert any(w["code"] == "battery_endurance_exceeded" for w in res_2x2["warnings"]), res_2x2["warnings"]
    assert not any(w["code"] == "battery_endurance_exceeded" for w in res_3x3["warnings"]), res_3x3["warnings"]

    # First waypoint is TAKEOFF, intermediate waypoints are HOVER_SCAN, last is RTH_LAND
    wps_3x3 = res_3x3["waypoints"]
    assert wps_3x3[0]["action"] == "TAKEOFF"
    assert wps_3x3[-1]["action"] == "RTH_LAND"
    assert sum(1 for w in wps_3x3 if w["action"] == "HOVER_SCAN") == stops_3x3

    # Verify QGC .plan export preserves param1 (hold_time_s), param2 (accept_radius_m), 195 (ROI) & 197 (ROI_NONE)
    qgc = MPA.export_qgc_plan("STOP_SCAN_SUBBLOCK", wps_3x3, speed_mps=2.5)
    items = qgc["mission"]["items"]
    cmds = [it["command"] for it in items]
    assert cmds[0] == 22, "Expected TAKEOFF (22) first"
    assert 195 in cmds, "Expected MAV_CMD_DO_SET_ROI_LOCATION (195)"
    assert 197 in cmds and cmds[-1] == 20, "Expected ROI_NONE (197) before RTL (20)"
    assert cmds.index(197) < len(cmds) - 1
    hover_qgc = [it for it in items if it["command"] == 16]
    assert len(hover_qgc) == stops_3x3
    assert all(it["params"][0] == 3.5 and it["params"][1] == 0.45 for it in hover_qgc)
    assert [it["doJumpId"] for it in items] == list(range(1, len(items) + 1))

    # Targeted Stop-and-Scan: 3 closely spaced panels (1 cluster) + 1 distant panel (2nd cluster) -> 2 hover stops
    lf = mod_b.LocalFrame(2.2000, 102.2500)
    t_ll = [
        lf.to_ll(0.0, 0.0),
        lf.to_ll(0.8, 0.5),
        lf.to_ll(-0.6, -0.4),
        lf.to_ll(8.0, 7.0),
    ]
    res_tgt = MPA.generate_route_from_constraints(
        mission_in,
        mission_pattern="stop_and_scan_targets",
        panels_per_stop=4,
        hold_time_s=2.5,
        target_points=[{"lat": la, "lon": lo} for la, lo in t_ll],
    )
    assert res_tgt["ok"] is True, res_tgt
    assert res_tgt["metrics"]["hover_stop_count"] == 2, res_tgt["metrics"]
    assert len(res_tgt["waypoints"]) == 4  # TAKEOFF + 2 HOVER_SCAN + RTH_LAND
    print("       PASS")


class _ScriptedHoverTransport(DH.DroneTransport):
    """Deterministic telemetry script stepping through transit, settling, and hover phases."""

    def __init__(self, script: List[DH.DroneTelemetry]) -> None:
        super().__init__(live_commands_armed=False)
        self._script = list(script)
        self._cursor = 0

    def latest_telemetry(self) -> DH.DroneTelemetry:
        row = self._script[min(self._cursor, len(self._script) - 1)]
        if self._cursor < len(self._script) - 1:
            self._cursor += 1
        return row


def test_4_stop_and_scan_controller_zero_transit_ingestion() -> None:
    print("[4/5] Checking StopAndScanController state machine & strict zero-transit-ingestion invariant...")
    lf = mod_b.LocalFrame(2.2000, 102.2500)
    st1_lat, st1_lon = lf.to_ll(-4.0, -4.0)
    st2_lat, st2_lon = lf.to_ll(4.0, 4.0)
    far_lat, far_lon = lf.to_ll(-15.0, -15.0)
    mid_lat, mid_lon = lf.to_ll(0.0, 0.0)

    waypoints = [
        {"wp_index": 1, "lat": st1_lat, "lon": st1_lon, "altitude_m": 10.0, "action": "TAKEOFF"},
        {
            "wp_index": 2,
            "lat": st1_lat,
            "lon": st1_lon,
            "altitude_m": 10.0,
            "action": "HOVER_SCAN",
            "hold_time_s": 3.0,
            "accept_radius_m": 0.5,
        },
        {
            "wp_index": 3,
            "lat": st2_lat,
            "lon": st2_lon,
            "altitude_m": 10.0,
            "action": "HOVER_SCAN",
            "hold_time_s": 3.0,
            "accept_radius_m": 0.5,
        },
        {"wp_index": 4, "lat": st1_lat, "lon": st1_lon, "altitude_m": 10.0, "action": "RTH_LAND"},
    ]
    mission_cfg = {
        "mission_id": "CTRL_UNIT_TEST",
        "aoi": {
            "polygon": [
                [2.19975, 102.24975],
                [2.19975, 102.25025],
                [2.20025, 102.25025],
                [2.20025, 102.24975],
            ],
            "grid_heading_deg": 0.0,
        },
        "survey": {"altitude_m": 10.0, "drone_speed_mps": 3.0},
        "camera": {
            "focal_length_mm": 10.0,
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 8.8,
            "image_w": 1920,
            "image_h": 1080,
        },
    }

    t0 = 1_700_000_100.0

    def _mk_tel(
        dt_s: float,
        lat: float,
        lon: float,
        speed: float,
        *,
        baro_alt: float = 14.8,
        rf_agl: float = 10.2,
        pitch_g: float = 0.0,
    ) -> DH.DroneTelemetry:
        return DH.DroneTelemetry(
            latitude=lat,
            longitude=lon,
            altitude_m=baro_alt,
            rangefinder_agl_m=rf_agl,
            rangefinder_quality=95,
            optical_flow_quality=220,
            ground_speed_mps=speed,
            gimbal_pitch=pitch_g,
            camera_mode="NADIR" if pitch_g <= -65.0 else "FRONT",
            timestamp=t0 + dt_s,
            heartbeat_ts=time.time(),
            autopilot_type="ARDUPILOT",
            protocol="mavlink_v2",
        )

    # Telemetry timeline:
    # - 2 transit ticks far from Station 1
    # - 1 arrival tick at Station 1 (triggers TRANSIT -> SETTLING)
    # - 1 fast-moving tick inside radius (speed=0.40 m/s > 0.15 -> stays in SETTLING)
    # - 2 settled hover ticks at Station 1 (speed=0.04 m/s -> triggers SETTLING -> SCANNING)
    # - 3 burst scan reads at Station 1 (SCANNING)
    # - 2 transit ticks toward Station 2
    # - 1 arrival tick at Station 2 (TRANSIT -> SETTLING)
    # - 2 settled hover ticks at Station 2 (SETTLING -> SCANNING)
    # - 3 burst scan reads at Station 2 (SCANNING)
    script = [
        _mk_tel(1.0, far_lat, far_lon, 4.0),
        _mk_tel(2.0, mid_lat, mid_lon, 2.5),
        _mk_tel(3.0, st1_lat, st1_lon, 0.60),
        _mk_tel(3.5, st1_lat, st1_lon, 0.40),
        _mk_tel(4.0, st1_lat, st1_lon, 0.04),
        _mk_tel(4.5, st1_lat, st1_lon, 0.03),
        _mk_tel(5.0, st1_lat, st1_lon, 0.02, pitch_g=-90.0),
        _mk_tel(5.2, st1_lat, st1_lon, 0.02, pitch_g=-90.0),
        _mk_tel(5.4, st1_lat, st1_lon, 0.02, pitch_g=-90.0),
        _mk_tel(7.0, mid_lat, mid_lon, 3.2),
        _mk_tel(8.0, mid_lat, mid_lon, 2.0),
        _mk_tel(9.0, st2_lat, st2_lon, 0.50),
        _mk_tel(9.5, st2_lat, st2_lon, 0.05),
        _mk_tel(10.0, st2_lat, st2_lon, 0.03),
        _mk_tel(10.5, st2_lat, st2_lon, 0.02, pitch_g=-90.0),
        _mk_tel(10.7, st2_lat, st2_lon, 0.02, pitch_g=-90.0),
        _mk_tel(10.9, st2_lat, st2_lon, 0.02, pitch_g=-90.0),
    ]

    transport = _ScriptedHoverTransport(script)
    dummy_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frames_captured: List[str] = []
    infer_states_observed: List[Tuple[str, str]] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out_dir = Path(td) / "scan_out"
        ctrl_ref: List[SSC.StopAndScanController] = []

        def _provide_frame() -> Optional[Tuple[str, Any]]:
            c = ctrl_ref[0]
            assert c.state == SSC.StopScanState.SCANNING, f"Frame captured outside SCANNING: {c.state}"
            assert c.camera_mode == "NADIR", f"Frame captured while camera_mode={c.camera_mode}"
            fname = f"uvc_{len(frames_captured) + 1:02d}"
            frames_captured.append(fname)
            return fname, dummy_img

        def _mock_infer(_bgr: Any, *, image_id: str, conf: float, condition_conf: float) -> Dict[str, Any]:
            c = ctrl_ref[0]
            infer_states_observed.append((c.state.value, c.camera_mode))
            return {
                "image_id": image_id,
                "image_size": [1920, 1080],
                "detections": [
                    {
                        "panel_id": "P001",
                        "condition": "Damaged",
                        "status": "Classified",
                        "confidence": 0.91,
                        "model1_confidence": 0.94,
                        "condition_detail": "Defective",
                        "bounding_box": [860, 440, 1060, 640],
                    }
                ],
                "thresholds": {"model1_conf": conf, "condition_conf": condition_conf},
            }

        ctrl = SSC.StopAndScanController(
            mission_cfg,
            waypoints,
            transport=transport,
            frame_provider=_provide_frame,
            backend=SSC.CallableBackend(_mock_infer, name="unit_mock_yolo"),
            frame_size=(1920, 1080),
            out_dir=out_dir,
            frames_per_stop=3,
            max_hover_speed_mps=0.15,
            settle_samples=2,
        )
        ctrl_ref.append(ctrl)

        for _ in range(40):
            if ctrl.state == SSC.StopScanState.COMPLETED:
                break
            info = ctrl.step()
            if info["state"] != SSC.StopScanState.NEXT_STATION.value:
                # Whenever not leaving SCANNING, non-scanning ticks must ingest 0 frames
                assert info["ingested"] == 0

        assert ctrl.state == SSC.StopScanState.COMPLETED, ctrl.state_history
        assert ctrl.camera_mode == "FRONT"
        assert ctrl.stations_completed == 2
        assert ctrl.transit_ticks_skipped >= 5
        assert ctrl.settling_ticks_skipped >= 5
        assert len(frames_captured) == 6, f"Expected 2 stops * 3 frames = 6 captures, got {len(frames_captured)}"
        assert ctrl.scan_frames_inferred == 6
        assert all(st == ("SCANNING", "NADIR") for st in infer_states_observed)
        assert all(abs(p["altitude_m"] - 10.2) < 1e-6 for p in ctrl.poses_used), "Must use rangefinder 10.2m AGL"

        geojson_out = json.loads((out_dir / "module_b_inventory.geojson").read_text(encoding="utf-8"))
        assert mod_b.validate_geojson(geojson_out) == []
        assert len(geojson_out["features"]) == 2, f"Expected 2 georeferenced panels, got {len(geojson_out['features'])}"
    print("       PASS")


def test_5_streamlit_plan_mission_stop_and_scan_ui() -> None:
    print("[5/5] Checking Streamlit Plan Mission UI with RDK_X5_SOLAR_SCOUT & Stop-and-Scan controls...")
    at = AppTest.from_file(str(ROOT / "dashboard" / "dashboard.py"), default_timeout=45).run()
    assert not at.exception, at.exception

    at.radio(key="nav_page").set_value("Plan Mission").run()
    assert not at.exception, at.exception

    at.selectbox(key="plan_drone_select").set_value("RDK_X5_SOLAR_SCOUT").run()
    assert not at.exception, at.exception

    at.segmented_control(key="plan_mission_pattern").set_value("stop_and_scan_grid").run()
    assert not at.exception, at.exception

    at.selectbox(key="plan_panels_per_stop").set_value(9).run()
    at.toggle(key="plan_enable_roi").set_value(True).run()
    at.button(key="plan_generate_route_btn").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    pr = at.session_state["plan_result"]
    assert pr is not None and pr["ok"] is True, pr
    assert pr["mission_pattern"] == "stop_and_scan_grid"
    assert pr["metrics"]["hover_stop_count"] > 0
    assert pr["metrics"]["battery_usage_pct"] is not None
    print("       PASS")


def test_6_live_telemetry_map_mode() -> None:
    print("[6/6] Checking Live Drone Telemetry Map mode (staleness, Home anchor, clear_track, HUD & AppTest)...")
    import time
    import pandas as pd
    import live_link_service as LLS
    from views.design_system import MODE_LIVE_TELEMETRY
    from views.state_manager import build_hud_payload

    # 1. Heartbeat freshness classification
    now = 1_700_000_500.0
    assert LLS.classify_link_state(False, now, now=now)[0] == "OFFLINE"
    assert LLS.classify_link_state(True, 0.0, now=now)[0] == "AWAITING_HEARTBEAT"
    assert LLS.classify_link_state(True, now - 1.2, now=now)[0] == "LIVE"
    assert LLS.classify_link_state(True, now - 5.5, now=now)[0] == "STALE"
    assert LLS.classify_link_state(True, now - 14.0, now=now)[0] == "LINK_LOST"

    # 2. _LiveLinkManager track accumulation, Home anchor, clear_track & stale command lock
    class _FakeLiveTransport(DH.DroneTransport):
        def __init__(self) -> None:
            super().__init__(live_commands_armed=True)
            self.tel = DH.DroneTelemetry(
                autopilot_type="ARDUPILOT",
                flight_mode="GUIDED",
                latitude=2.200000,
                longitude=102.250000,
                altitude_m=15.0,
                rangefinder_agl_m=14.6,
                yaw=90.0,
                ground_speed_mps=3.2,
                battery_pct=84.0,
                battery_voltage_v=22.8,
                satellites_visible=14,
                gps_fix_type=3,
                camera_mode="FRONT",
                heartbeat_ts=time.time(),
            )

        def latest_telemetry(self) -> DH.DroneTelemetry:
            return self.tel

        def send_pause(self):
            return True, "PAUSED"

    mgr = LLS._LiveLinkManager()
    ft = _FakeLiveTransport()
    mgr._transport = ft
    mgr._protocol = "mavlink_v2"
    mgr._endpoint = "udp:0.0.0.0:14550"
    mgr._connected_since = time.time() - 12.0
    mgr._live_commands_armed = True

    s1 = mgr.snapshot()
    assert s1["link_state"] == "LIVE"
    assert s1["has_gps_fix"] is True
    assert s1["home_latlon"] == [2.2, 102.25]
    assert abs(s1["effective_agl_m"] - 14.6) < 1e-6
    assert len(s1["track_latlon"]) == 1

    # Move ~11 m north
    ft.tel.latitude = 2.200100
    s2 = mgr.snapshot()
    assert len(s2["track_latlon"]) == 2
    assert s2["distance_flown_m"] > 10.0

    # Clear track keeps link alive
    mgr.clear_track()
    s3 = mgr.snapshot()
    assert s3["active"] is True
    assert len(s3["track_latlon"]) == 1  # re-seeded with current point
    assert s3["distance_flown_m"] == 0.0

    # Stale link locks commands
    ft.tel.heartbeat_ts = time.time() - 6.0
    s_stale = mgr.snapshot()
    assert s_stale["link_state"] == "STALE"
    ok_cmd, msg_cmd = mgr.send_pause()
    assert ok_cmd is False and "STALE" in msg_cmd

    # 3. build_hud_payload live_only suppresses (0, 0) when no GPS fix & renders live track when LIVE
    no_fix_snap = {
        "active": True,
        "connected": True,
        "link_state": "LIVE",
        "heartbeat_age_s": 0.4,
        "protocol": "mavlink_v2",
        "endpoint": "udp:0.0.0.0:14550",
        "live_commands_armed": False,
        "has_gps_fix": False,
        "telemetry": {"autopilot_type": "PX4", "flight_mode": "HOLD", "satellites_visible": 4},
        "track_lonlat": [],
        "track_alt_m": [],
        "distance_flown_m": 0.0,
        "session_elapsed_s": 5.0,
        "effective_agl_m": 0.0,
    }
    hud_nofix = build_hud_payload(
        mode=MODE_LIVE_TELEMETRY,
        tel_df=pd.DataFrame(),
        current_tel=pd.Series(dtype="float64"),
        row_pos=0,
        view_frame=0,
        min_frame=0,
        max_frame=0,
        t_now=0.0,
        t_end=0.0,
        progress_pct=0.0,
        playing=False,
        drone_connected=True,
        route_dist={"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0},
        targets=[],
        defect_cnt=0,
        selected_target_id=None,
        aoi_poly_latlon=[],
        restricted_zones_latlon=[],
        planned_waypoints=[],
        live_snapshot=no_fix_snap,
        live_only=True,
        fallback_center=(2.3138, 102.3190),
    )
    assert hud_nofix["drone"]["valid"] is False
    assert abs(hud_nofix["drone"]["lat"] - 2.3138) < 1e-6
    assert hud_nofix["mode_badge"]["label"] == "NO GPS FIX"

    hud_live = build_hud_payload(
        mode=MODE_LIVE_TELEMETRY,
        tel_df=pd.DataFrame(),
        current_tel=pd.Series(dtype="float64"),
        row_pos=0,
        view_frame=0,
        min_frame=0,
        max_frame=0,
        t_now=0.0,
        t_end=0.0,
        progress_pct=100.0,
        playing=False,
        drone_connected=True,
        route_dist={"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0},
        targets=[],
        defect_cnt=0,
        selected_target_id=None,
        aoi_poly_latlon=[],
        restricted_zones_latlon=[],
        planned_waypoints=[],
        live_snapshot=s2,
        live_only=True,
        fallback_center=(2.3138, 102.3190),
    )
    assert hud_live["drone"]["valid"] is True
    assert abs(hud_live["drone"]["alt"] - 14.6) < 1e-6
    assert len(hud_live["completed_path"]) == 2
    assert hud_live["remaining_path"] == []

    # 4. Streamlit AppTest renders Live Telemetry mode in both 3D HUD & Classic 2D with zero exceptions
    at = AppTest.from_file(str(ROOT / "dashboard" / "dashboard.py"), default_timeout=45).run()
    assert not at.exception, at.exception
    at.radio(key="nav_page").set_value("Mission Control").run()
    assert not at.exception, at.exception
    at.radio(key="data_source_mode").set_value(MODE_LIVE_TELEMETRY).run()
    assert not at.exception, at.exception
    assert any(b.key == "mc_live_clear_track_btn" for b in at.button), "Expected Clear track button in Live mode"
    assert any(b.key == "live_qc_connect_btn" for b in at.button), "Expected inline Quick-Connect button in Live mode"

    at.segmented_control(key="mc_view_mode").set_value("Classic 2D Operations").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    print("       PASS")


if __name__ == "__main__":
    test_1_stdlib_purity_and_rdk_x5_profile()
    test_2_firmware_agnostic_telemetry_and_safety_gates()
    test_3_cluster_stop_and_scan_routes_endurance_and_qgc_plan()
    test_4_stop_and_scan_controller_zero_transit_ingestion()
    test_5_streamlit_plan_mission_stop_and_scan_ui()
    test_6_live_telemetry_map_mode()
    print("\nALL_STOP_AND_SCAN_TESTS_PASSED")
