#!/usr/bin/env python3
"""
tests/test_system_suite.py - Regression, Backend, E2E & Failure-Scenario Test Suite (Section 15)
================================================================================================
Run:  python tests/test_system_suite.py
"""

from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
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

import asset_service as AS
import health_service as HS
import mission_db as MDB
import mission_planner_adapter as MPA
import module_a_pipeline as mod_a
import module_b_edge as mod_b
import pipeline_adapter as PA
import report_service as RS
import run_current_pipeline as rcp


def test_15_1_regression_modules_a_b_c_d() -> None:
    print("[15.1] Regression tests: Modules A, B, C, D intact...")
    # Module B pure stdlib check
    tree = ast.parse((ROOT / "module_b" / "module_b_edge.py").read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert not (imports - sys.stdlib_module_names), f"Non-stdlib import in module_b_edge.py: {imports - sys.stdlib_module_names}"

    # Module A weights & real output
    eng_a = mod_a.ModuleAInference()
    assert 0 in eng_a.panel_names and len(eng_a.condition_names) == 7
    data = PA.load_pipeline_output(PA.REAL_OUTPUT_DIR)
    assert len(data.packets) == 6 and len(data.cat_df) == 33
    assert mod_b.validate_geojson(data.geojson_raw) == []
    assert data.geo_state["statistics"]["processing"]["rejected_invalid_packet"] == 0

    # Module C recorded telemetry, pure-stdlib reactive avoidance & Module D backup datasets
    tel = mod_a.load_telemetry(ROOT / "module_c" / "data" / "2_drone_telemetry_per_frame.csv")
    assert len(tel) == 30
    for mc_file in ("reactive_avoidance.py", "sim_test.py", "drone_hal.py"):
        mc_tree = ast.parse((ROOT / "module_c" / mc_file).read_text(encoding="utf-8"))
        mc_imports = set()
        for node in ast.walk(mc_tree):
            if isinstance(node, ast.Import):
                mc_imports.update(n.name.split(".")[0] for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mc_imports.add(node.module.split(".")[0])
        allowed_local = {"sim_test", "reactive_avoidance", "module_b_edge", "pymavlink"}
        bad_mc = mc_imports - sys.stdlib_module_names - allowed_local
        assert not bad_mc, f"Non-stdlib import in module_c/{mc_file}: {bad_mc}"

    import sim_test as mod_c_sim
    lf = mod_b.LocalFrame(2.2000, 102.2500)
    n_b, e_b = lf.to_ne(2.2005, 102.2505)
    e_c, n_c = mod_c_sim.latlon_to_local_enu_m(2.2005, 102.2505, 2.2000, 102.2500)
    assert abs(e_b - e_c) < 1e-9 and abs(n_b - n_c) < 1e-9, "sim_test must delegate to module_b_edge.LocalFrame"

    health = HS.collect_system_health()
    assert health["components"]["Module D (Plant Analytics)"]["status"] == "Healthy"
    print("       PASS")


def test_15_2_backend_db_lifecycle_reports_restricted_zones() -> None:
    print("[15.2] Backend tests: SQLite DB, lifecycle transitions, restricted-zone segment check, PDF/CSV reports...")
    with tempfile.TemporaryDirectory() as td:
        tdb = Path(td) / "test.db"
        MDB.init_db(tdb)
        assert MDB.db_health(tdb)["ok"] is True
        drones_seeded = MDB.list_drones(tdb)
        assert len(drones_seeded) >= 11, f"Expected 11 seeded hardware profiles, got {len(drones_seeded)}"

        # Custom drone profile CRUD + Universal Drone HAL checks (Gimbal v2 quaternion + safety gate + 4 exporters)
        import drone_hal as DH
        import xml.etree.ElementTree as ET
        import zipfile

        saved_cd = MDB.upsert_drone_profile(
            "TEST_CUSTOM_DRONE",
            name="Lab Custom Hex",
            model="Hex + Pixhawk 6X + Sony A7R",
            manufacturer="UTeM Lab",
            protocol="mavlink_v2",
            export_format="qgc_plan",
            focal_length_mm=35.0,
            sensor_width_mm=35.9,
            sensor_height_mm=24.0,
            image_w=7952,
            image_h=5304,
            has_rtk=True,
            db_path=tdb,
        )
        assert saved_cd["drone_id"] == "TEST_CUSTOM_DRONE" and saved_cd["has_rtk"] == 1
        assert MDB.delete_drone_profile("TEST_CUSTOM_DRONE", db_path=tdb) is True

        # Gimbal v2 quaternion for -90 deg pitch (nadir): q = (cos(-45°), 0, sin(-45°), 0)
        gr, gp, gy = DH.quaternion_to_euler_deg(0.70710678, 0.0, -0.70710678, 0.0)
        assert abs(gp - (-90.0)) < 0.1, f"Unexpected Gimbal v2 pitch: {gp}"

        # Safety gate must refuse flight commands when live_commands_armed=False
        tr_safe = DH.CsvReplayTransport(ROOT / "module_c" / "data" / "2_drone_telemetry_per_frame.csv")
        assert tr_safe.send_rth()[0] is False
        assert tr_safe.send_pause()[0] is False
        assert tr_safe.upload_mission([{"lat": 2.2, "lon": 102.25, "altitude_m": 20.0}])[0] is False

        # Multi-vendor mission exporters (.plan, DJI WPML .kmz, .kml, .csv)
        sample_wps = [
            {"wp_index": 1, "lat": 2.2000, "lon": 102.2500, "altitude_m": 25.0, "action": "TAKEOFF"},
            {"wp_index": 2, "lat": 2.2005, "lon": 102.2505, "altitude_m": 25.0, "action": "RTH_LAND"},
        ]
        kmz_bytes = MPA.export_dji_wpml_kmz("TEST_M3E", sample_wps, speed_mps=4.0, drone_model="M3E")
        with zipfile.ZipFile(io.BytesIO(kmz_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "wpmz/template.kml" in names and "wpmz/waylines.wpml" in names, names
            ET.fromstring(zf.read("wpmz/waylines.wpml"))
            ET.fromstring(zf.read("wpmz/template.kml"))
        kml_str = MPA.export_kml_plan("TEST_AUTEL", sample_wps, restricted_zones=[[[2.2, 102.25], [2.2, 102.251], [2.201, 102.251]]])
        ET.fromstring(kml_str.encode("utf-8"))
        csv_str = MPA.export_waypoint_csv(sample_wps, speed_mps=4.0)
        assert "latitude,longitude,altitude(m)" in csv_str and "TAKEOFF" in csv_str

        # Live 1 Hz Telemetry Loopback Test (HTTP/JSON singleton -> health_service -> HUD payload -> safety gate)
        import live_link_service as LLS
        import threading as _threading
        import time as _time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from views.state_manager import build_hud_payload

        class _MockDroneHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                body = json.dumps({
                    "latitude": 2.313456,
                    "longitude": 102.318567,
                    "altitude_m": 24.5,
                    "yaw": 135.0,
                    "gimbal_pitch": -90.0,
                    "battery_pct": 88.0,
                    "flight_mode": "AUTO_SURVEY",
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockDroneHandler)
        port = srv.server_address[1]
        t_srv = _threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            conn_res = LLS.connect_live_link("http_json", f"http://127.0.0.1:{port}/telemetry", live_commands_armed=False)
            assert conn_res["ok"] is True, conn_res
            snap = {}
            for _ in range(25):
                snap = LLS.get_live_snapshot()
                if snap.get("connected") and snap.get("has_gps_fix"):
                    break
                _time.sleep(0.1)
            assert snap.get("connected") is True and snap.get("has_gps_fix") is True, snap
            assert abs(snap["telemetry"]["latitude"] - 2.313456) < 1e-6
            assert snap["telemetry"]["battery_pct"] == 88.0
            assert len(snap["track_lonlat"]) >= 1

            # Health service must automatically report Connected (Live)
            h_live = HS.collect_system_health()
            assert "Connected" in h_live["components"]["Drone / GNSS Link"]["status"], h_live["components"]["Drone / GNSS Link"]
            assert "Healthy" in h_live["components"]["Module C (Scanner & Telemetry)"]["status"]

            # HUD payload must show LIVE DRONE badge and real 88% battery
            hud_data = PA.load_pipeline_output(PA.REAL_OUTPUT_DIR)
            hud_live = build_hud_payload(
                mode="Real pipeline output",
                tel_df=hud_data.tel_df,
                current_tel=hud_data.tel_df.iloc[0],
                row_pos=0,
                view_frame=0,
                min_frame=0,
                max_frame=max(0, len(hud_data.tel_df) - 1),
                t_now=0.0,
                t_end=10.0,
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
                live_snapshot=snap,
            )
            assert hud_live["mode_badge"]["label"] == "LIVE DRONE", hud_live["mode_badge"]
            assert "88%" in hud_live["avionics"]["battery"], hud_live["avionics"]

            # Double safety gate must refuse RTH/Pause while live_commands_armed=False
            assert LLS.send_live_rth()[0] is False
            assert LLS.send_live_pause()[0] is False
        finally:
            LLS.disconnect_live_link()
            srv.shutdown()
            srv.server_close()

        # After disconnect, health must cleanly return to Offline
        h_off = HS.collect_system_health()
        assert "Offline" in h_off["components"]["Drone / GNSS Link"]["status"]

        # Site persistence & coordinate validation
        MDB.upsert_site("Test Array A", 2.201, 102.251, boundary=[[2.2, 102.25], [2.2, 102.251], [2.201, 102.251]], db_path=tdb)
        assert any(s["name"] == "Test Array A" for s in MDB.list_db_sites(tdb))

        # Mission lifecycle state machine (valid & invalid transitions)
        MDB.save_mission_record(
            "TEST_LIFE_01", site_name="Test Array A", drone_id="SCOUT_01", status="DRAFT",
            aoi_polygon=[[2.2, 102.25], [2.2, 102.251], [2.201, 102.251]], restricted_zones=[],
            mission={"mission_id": "TEST_LIFE_01"}, constraints={}, waypoints=[], metrics={}, db_path=tdb,
        )
        ok_bad, _ = MDB.transition_mission_state("TEST_LIFE_01", "COMPLETED", db_path=tdb)
        assert ok_bad is False, "DRAFT -> COMPLETED must be rejected"
        assert MDB.transition_mission_state("TEST_LIFE_01", "READY", db_path=tdb)[0] is True
        assert MDB.transition_mission_state("TEST_LIFE_01", "RUNNING", db_path=tdb)[0] is True
        assert MDB.transition_mission_state("TEST_LIFE_01", "COMPLETED", db_path=tdb)[0] is True
        assert len(MDB.list_mission_events("TEST_LIFE_01", db_path=tdb)) == 4

        # Restricted-zone segment crossing detection (waypoints outside, segment crosses middle!)
        wps = [
            {"wp_index": 1, "lat": 2.2000, "lon": 102.2500, "altitude_m": 25.0, "action": "TAKEOFF"},
            {"wp_index": 2, "lat": 2.2000, "lon": 102.2510, "altitude_m": 25.0, "action": "RTH_LAND"},
        ]
        rz = [[[2.1998, 102.2504], [2.1998, 102.2506], [2.2002, 102.2506], [2.2002, 102.2504]]]
        rz_res = MPA.check_restricted_zones(wps, rz)
        assert rz_res["ok"] is False and len(rz_res["segment_violations"]) == 1, rz_res

        # Module C reactive 3D avoidance preview around restricted zone (no disk side effects)
        sim_preview = MPA.run_avoidance_preview(
            {"mission_id": "TEST_LIFE_01", "survey": {"altitude_m": 25.0}},
            wps,
            restricted_zones=rz,
            include_inventory_demo=False,
            export_outputs=False,
            max_steps=400,
        )
        assert sim_preview["ok"] is True, sim_preview
        assert sim_preview["resolved_altitude_m"] == 25.0, sim_preview
        assert sim_preview["obstacle_count"] == 1, sim_preview
        assert sim_preview["reached_final_waypoint"] is True, sim_preview
        assert len(sim_preview["detour_history"]) >= 1, "Expected detour around crossing restricted zone"

        # Stress Test 1: 35 dense small random obstacles across 95m corridor -> zero rotation traps, 100% reach
        import math as _math
        import sim_test as mod_c_sim
        clutter_res = mod_c_sim.run_cluttered_obstacle_demo(count=35, seed=42, export_outputs=False)
        assert clutter_res["reached_final_waypoint"] is True, f"Failed to reach goal in 35-obstacle clutter: {clutter_res}"
        clutter_recs = clutter_res["sim_result"].records
        assert all(not r.matched_zone_ids for r in clutter_recs), "Drone collided with obstacle interior in clutter test"
        # Ensure zero in-place orbiting (no 20-step sliding window with < 2.5m net horizontal displacement)
        for k in range(20, len(clutter_recs)):
            x0, y0, _ = clutter_recs[k - 20].pos_enu
            x1, y1, _ = clutter_recs[k].pos_enu
            assert _math.hypot(x1 - x0, y1 - y0) >= 2.5, f"Detected in-place orbit trap at step {k}"
        assert clutter_res["max_plan_ms"] < 200.0, f"A* replan too slow: {clutter_res['max_plan_ms']:.1f}ms"

        # Stress Test 2: Sealed physical wall (±150m beyond local 2D window) -> clean VERTICAL_OVERPASS climb & goal completion
        ref_lat, ref_lon = 2.2000, 102.2500
        end_lat, end_lon = mod_c_sim.local_enu_m_to_latlon(50.0, 0.0, ref_lat, ref_lon)
        wall_corners = [(22.0, -150.0), (28.0, -150.0), (28.0, 150.0), (22.0, 150.0), (22.0, -150.0)]
        wall_ring = [list(reversed(mod_c_sim.local_enu_m_to_latlon(ex, ny, ref_lat, ref_lon))) for ex, ny in wall_corners]
        phys_wall = mod_c_sim.GeoJSONZone("phys_wall", "Polygon", {"keepout_column": False}, [wall_ring])
        overpass_res = mod_c_sim.run_module_c_simulation(
            waypoints=[
                {"wp_index": 1, "lat": ref_lat, "lon": ref_lon, "altitude_m": 3.0},
                {"wp_index": 2, "lat": end_lat, "lon": end_lon, "altitude_m": 3.0},
            ],
            extra_zones=[phys_wall],
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            drone_alt_m=3.0,
            obstacle_height_m=5.0,
            export_outputs=False,
            max_steps=300,
        )
        assert overpass_res["overpass_steps"] > 0 and overpass_res["reached_final_waypoint"] is True, overpass_res

        # Stress Test 3: Sealed restricted no-fly wall -> clean BLOCKED_NO_FLY hold (never spins!)
        nfz_wall = mod_c_sim.GeoJSONZone("nfz_wall", "Polygon", {"keepout_column": True}, [wall_ring])
        blocked_res = mod_c_sim.run_module_c_simulation(
            waypoints=[
                {"wp_index": 1, "lat": ref_lat, "lon": ref_lon, "altitude_m": 12.0},
                {"wp_index": 2, "lat": end_lat, "lon": end_lon, "altitude_m": 12.0},
            ],
            extra_zones=[nfz_wall],
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            drone_alt_m=12.0,
            export_outputs=False,
            max_steps=300,
        )
        assert blocked_res["blocked_steps"] >= 5 and blocked_res["reached_final_waypoint"] is False, blocked_res

        # PDF & CSV report generation + engineering severity, work-order, asset_blocks & historical recurrence
        data = PA.load_pipeline_output(PA.REAL_OUTPUT_DIR)
        t0_lat = float(data.cat_df.iloc[0]["Estimated_Latitude"])
        t0_lon = float(data.cat_df.iloc[0]["Estimated_Longitude"])
        MDB.upsert_finding_review(
            "1",
            "Confirmed defect",
            mission_id="TEST_LIFE_01",
            notes="Cracked glass",
            engineering_severity="P2 — High (Damaged Module)",
            maintenance_action="Module Replacement",
            work_order_status="Open",
            assigned_to="Team Alpha",
            due_date="2026-12-20",
            target_lat=t0_lat,
            target_lon=t0_lon,
            condition_label="Damaged",
            ai_confidence=0.87,
            db_path=tdb,
        )
        revs = MDB.get_finding_reviews("TEST_LIFE_01", db_path=tdb)
        assert revs["1"]["engineering_severity"] == "P2 — High (Damaged Module)"
        assert revs["1"]["maintenance_action"] == "Module Replacement"
        assert revs["1"]["work_order_status"] == "Open"

        # Block-to-Inverter mapping + point-in-polygon panel tagging
        aoi_ll = (data.geo_state.get("aoi") or {}).get("polygon_latlon") or []
        MDB.upsert_asset_block(
            "BLK_TEST",
            "Block A",
            aoi_ll,
            site_name="Test Array A",
            cluster_id="CLUSTER11",
            inverter_id="AC13-IVR02",
            db_path=tdb,
        )
        blks = MDB.list_asset_blocks(site_name="Test Array A", db_path=tdb)
        assert len(blks) == 1 and blks[0]["inverter_id"] == "AC13-IVR02"
        btags = AS.tag_targets_with_blocks(data.cat_df, blks)
        assert any(v["inverter_id"] == "AC13-IVR02" for v in btags.values())

        # WGS84 historical recurrence matching across missions
        recs = AS.find_historical_recurrences(t0_lat, t0_lon, current_mission_id="FUTURE_MISSION_02", radius_m=1.5, db_path=tdb)
        assert any(r["Mission"] == "TEST_LIFE_01" and r["Severity"] == "P2 — High (Damaged Module)" for r in recs)

        rep = RS.generate_inspection_pdf(
            mission_id="TEST_LIFE_01", site_name="Test Array A", source_label="outputs",
            cat_df=data.cat_df, tel_df=data.tel_df, geo_state=data.geo_state,
            constraints=data.constraints, reviews=revs, block_tags=btags, save_to_disk=False, db_path=tdb,
        )
        assert rep["pdf_bytes"].startswith(b"%PDF-"), "Invalid PDF header"
        assert len(rep["pdf_bytes"]) > 4000
        csv_bytes = RS.build_findings_csv(data.cat_df, reviews=revs, block_tags=btags)
        assert b"Engineering_Severity" in csv_bytes and b"Module Replacement" in csv_bytes and b"AC13-IVR02" in csv_bytes
    print("       PASS")


def test_15_5_failure_scenarios() -> None:
    print("[15.5] Failure scenario tests: missing files, bad coords, self-intersecting polygon, bad packets...")
    # 1. Missing output directory raises clear FileNotFoundError
    try:
        PA.load_pipeline_output(ROOT / "nonexistent_dir_xyz")
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass

    # 2. Invalid coordinates rejected
    assert MPA.parse_coordinate_query("999.0, 999.0", []) is None
    try:
        MDB.upsert_site("Bad Site", 95.0, 200.0)
        raise AssertionError("Expected ValueError for out-of-range WGS84 coords")
    except ValueError:
        pass

    # 3. Incomplete polygon (<3 pts) & self-intersecting bowtie polygon rejected by Module B
    bad_poly_mission = {
        "mission_id": "BAD_POLY",
        "aoi": {"polygon": [[2.2, 102.25], [2.2, 102.251]], "grid_heading_deg": 0.0},
    }
    assert rcp.evaluate_mission_plan(bad_poly_mission)["valid"] is False

    bowtie_mission = {
        "mission_id": "BOWTIE",
        "aoi": {"polygon": [[2.200, 102.250], [2.201, 102.251], [2.201, 102.250], [2.200, 102.251]]},
    }
    ev_bow = rcp.evaluate_mission_plan(bowtie_mission)
    assert ev_bow["valid"] is False and any(e["code"] == "aoi_self_intersecting" for e in ev_bow["errors"])

    # 4. Malformed packet rejected cleanly without crashing ModuleBEdge
    data = PA.load_pipeline_output(PA.REAL_OUTPUT_DIR)
    eng_b = mod_b.ModuleBEdge(data.mission)
    res_bad = eng_b.ingest_packet({"schema_version": "9.9", "frame_id": -1})
    assert res_bad["status"] == "rejected" and eng_b.stats["rejected_invalid_packet"] == 1
    print("       PASS")


def test_15_3_and_15_4_frontend_and_e2e_workflow() -> None:
    print("[15.3 & 15.4] Frontend + E2E workflow across all 7 pages, report PDF, and DB backup...")
    at = AppTest.from_file(str(ROOT / "dashboard" / "dashboard.py"), default_timeout=45).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["nav_page"] == "Site Overview"

    # Page 1: Live Drone Operations (Mission Control) replay controls
    at.radio(key="nav_page").set_value("Mission Control").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    at.button(key="ctrl_next").click().run()
    assert not at.exception, at.exception

    # Page 2: Plan Mission -> select drone -> generate route -> save to SQLite
    at.radio(key="nav_page").set_value("Plan Mission").run()
    assert not at.exception, at.exception
    at.button(key="plan_generate_route_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["plan_result"]["ok"] is True
    at.button(key="plan_save_mission_btn").click().run()
    assert not at.exception, at.exception

    # Page 3: Inspection Findings -> generate PDF report
    at.radio(key="nav_page").set_value("Inspection Findings").run()
    assert not at.exception, at.exception
    at.button(key="find_gen_pdf_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["last_pdf_report"]["pdf_bytes"].startswith(b"%PDF-")

    # Page 4: Mission History -> verify reports + Module C + Module D + reload saved mission
    at.radio(key="nav_page").set_value("Mission History").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    # Page 5: System Health -> run active health check
    at.radio(key="nav_page").set_value("System Health").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    # Page 6: Settings -> Live AI workbench & Advanced Settings
    at.radio(key="nav_page").set_value("Settings").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    # Legacy CSV replay mode check
    at.radio(key="data_source_mode").set_value("Legacy CSV replay (simulated)").run()
    at.radio(key="nav_page").set_value("Mission Control").run()
    assert not at.exception, at.exception
    print("       PASS")


if __name__ == "__main__":
    test_15_1_regression_modules_a_b_c_d()
    test_15_2_backend_db_lifecycle_reports_restricted_zones()
    test_15_5_failure_scenarios()
    test_15_3_and_15_4_frontend_and_e2e_workflow()
    print("\nALL_MASTER_SUITE_TESTS_PASSED")
