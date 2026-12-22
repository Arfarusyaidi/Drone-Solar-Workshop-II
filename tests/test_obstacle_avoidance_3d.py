#!/usr/bin/env python3
"""
tests/test_obstacle_avoidance_3d.py — Verification Suite for Universal 3D XYZ Obstacle Avoidance
=================================================================================================
Verifies:
  1. Pure Python 3.10+ stdlib purity of `module_c/reactive_avoidance.py`, `sim_test.py`, `drone_hal.py`.
  2. Anisotropic `SafetyEnvelope3D` (velocity braking, tighter `rz_up` vs downwash `rz_down`, tall-pole buffer).
  3. Tall ultra-thin pole dead-center (radius 0.08 m, height 35 m) -> horizontal sidestep, zero climbing, zero collision.
  4. Thin-pole gauntlet + small unknown clutter vs. sealed low physical wall (`VERTICAL_OVERPASS`).
  5. Universal sensor-agnostic perception adapters (`obstacle_perception_3d.py`):
     - Synthetic 640x480 depth frame with 2-pixel-wide pole at 5 m + 1-pixel random salt noise
     - 3D LiDAR point cloud, 2D LiDAR laser scan, rangefinder/radar ring, monocular RGB depth + edge-hole booster
  6. Dual autopilot MAVLink proximity bridge (`OBSTACLE_DISTANCE_3D` BODY_FRD atomic batch + PX4 min-distance `OBSTACLE_DISTANCE`).

Run: python tests/test_obstacle_avoidance_3d.py
"""

from __future__ import annotations

import ast
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "module_b", ROOT / "module_c", ROOT / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import drone_hal as DH  # noqa: E402
import obstacle_perception_3d as OP3D  # noqa: E402
import reactive_avoidance as RA  # noqa: E402
import sim_test as ST  # noqa: E402


def test_1_stdlib_purity_module_c() -> None:
    print("[1/6] Checking pure Python 3.10+ stdlib purity for module_c/ files...")
    allowed_local = {"sim_test", "reactive_avoidance", "module_b_edge", "pymavlink"}
    for fname in ("reactive_avoidance.py", "sim_test.py", "drone_hal.py"):
        tree = ast.parse((ROOT / "module_c" / fname).read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(n.name.split(".")[0] for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        bad = imports - sys.stdlib_module_names - allowed_local
        assert not bad, f"Non-stdlib import in module_c/{fname}: {bad}"
    print("       PASS")


def test_2_anisotropic_safety_envelope_3d() -> None:
    print("[2/6] Checking SafetyEnvelope3D anisotropic geometry (braking, downwash, tall-pole margin)...")
    env = RA.SafetyEnvelope3D(
        rx_base_m=1.2,
        ry_base_m=1.2,
        rz_up_m=0.6,
        rz_down_m=1.0,
        max_brake_decel_mps2=2.5,
        latency_s=0.15,
        tall_pole_extra_xy_m=0.25,
    )
    # Velocity braking expands forward axis only
    rx_0 = env.effective_rx_fwd(0.0)
    rx_4 = env.effective_rx_fwd(4.0)
    assert abs(rx_0 - 1.2) < 1e-6
    assert rx_4 > rx_0 + 3.0, f"Expected significant forward braking extension at 4 m/s, got {rx_4}"

    # Obstacle 2.5 m ahead: safe at hover, hard intrusion at 4 m/s forward!
    d_hover = env.anisotropic_distance((0.0, 0.0, 10.0), (2.5, 0.0, 10.0), heading_xy=(1.0, 0.0), speed_mps=0.0)
    d_fast = env.anisotropic_distance((0.0, 0.0, 10.0), (2.5, 0.0, 10.0), heading_xy=(1.0, 0.0), speed_mps=4.0)
    assert d_hover > 1.0 and d_fast < 1.0, f"Expected braking intrusion: hover={d_hover}, fast={d_fast}"

    # Asymmetric Z: 0.8 m above is clear (> rz_up=0.6), 0.8 m below is hard intrusion (< rz_down=1.0)
    d_above = env.anisotropic_distance((0.0, 0.0, 10.0), (0.0, 0.0, 10.8))
    d_below = env.anisotropic_distance((0.0, 0.0, 10.0), (0.0, 0.0, 9.2))
    assert d_above > 1.0 and d_below < 1.0, f"Expected downwash asymmetry: above={d_above}, below={d_below}"

    # Tall pole extra horizontal buffer
    d_pt = env.anisotropic_distance((0.0, 0.0, 10.0), (0.0, 1.35, 10.0), is_tall_pole=False)
    d_pole = env.anisotropic_distance((0.0, 0.0, 10.0), (0.0, 1.35, 10.0), is_tall_pole=True)
    assert d_pt > 1.0 and d_pole < 1.0, f"Expected tall-pole buffer intrusion: pt={d_pt}, pole={d_pole}"
    print("       PASS")


def test_3_tall_thin_pole_dead_center_sidestep() -> None:
    print("[3/6] Checking dead-center tall ultra-thin pole (r=0.08m, h=35m) -> horizontal sidestep, zero climb...")
    obs_map = RA.LocalObstacleMap3D()
    pole = obs_map.add_pole(15.0, 0.0, 0.0, 35.0, radius_m=0.08, top_unknown=True, obstacle_id="thin_utility_pole")
    env = RA.SafetyEnvelope3D(rx_base_m=1.2, ry_base_m=1.2, rz_up_m=0.6, rz_down_m=1.0, tall_pole_extra_xy_m=0.25)

    planner = RA.ReactiveGeoJsonPlanner(
        ref_lat=2.2000,
        ref_lon=102.2500,
        orb_radius_m=1.2,
        safety_margin_m=0.25,
        grid_res_m=0.75,
        envelope_3d=env,
        obstacle_map_3d=obs_map,
        cruise_speed_mps=2.5,
    )

    pos = (0.0, 0.0, 10.0)
    goal = (30.0, 0.0, 10.0)
    min_surf_m = float("inf")
    max_dz = 0.0
    reached = False
    y_signs: list[int] = []

    for _ in range(120):
        pos, mode, _, _ = planner.plan_step(pos, goal, step_m=0.8, seg_start=(0.0, 0.0, 10.0))
        d_surf = pole.surface_distance_to(pos)
        min_surf_m = min(min_surf_m, d_surf)
        max_dz = max(max_dz, abs(pos[2] - 10.0))
        if abs(pos[1]) > 0.4:
            y_signs.append(1 if pos[1] > 0 else -1)
        if math.dist(pos, goal) <= 0.9:
            reached = True
            break

    assert reached, f"Drone failed to reach goal around thin pole (final pos={pos})"
    assert min_surf_m >= 1.15, f"Pole clearance violated: min_surf={min_surf_m:.3f}m < 1.15m"
    assert max_dz < 0.25, f"Drone climbed unnecessarily around tall thin pole: max_dz={max_dz:.3f}m"
    # Verify zero left/right oscillation (consistent sidestep sign)
    sign_flips = sum(1 for i in range(1, len(y_signs)) if y_signs[i] != y_signs[i - 1])
    assert sign_flips == 0, f"Detected left/right oscillation around pole: flips={sign_flips}"

    # Also test coupled 3D rollout directly when approaching pole head-on
    roll_next, roll_lbl = planner.plan_3d_rollout_step((12.0, 0.0, 10.0), goal, step_m=0.8)
    assert "SIDESTEP" in roll_lbl and abs(roll_next[2] - 10.0) < 1e-6, f"Expected horizontal sidestep, got {roll_lbl} {roll_next}"
    print(f"       PASS (min_clearance={min_surf_m:.2f}m, max_dz={max_dz:.2f}m, flips={sign_flips})")


def test_4_thin_pole_gauntlet_and_low_wall_overpass() -> None:
    print("[4/6] Checking thin-pole gauntlet + small unknown clutter & sealed low wall overpass...")
    res = ST.run_thin_pole_gauntlet_demo(export_outputs=False)
    assert res["reached_final_waypoint"] is True, res
    assert res["min_3d_surface_clearance_m"] is not None and res["min_3d_surface_clearance_m"] >= 1.0, res
    assert res["max_alt_deviation_m"] < 0.5, f"Unexpected climb in thin-pole gauntlet: {res['max_alt_deviation_m']}"

    # Sealed finite low wall (box 4 m tall across corridor) -> climbs cleanly via VERTICAL_OVERPASS
    wall_map = RA.LocalObstacleMap3D()
    wall_map.add_box(12.0, 0.0, half_x_m=1.0, half_y_m=80.0, z_min=0.0, z_max=4.0, top_unknown=False, obstacle_id="low_wall")
    planner = RA.ReactiveGeoJsonPlanner(
        ref_lat=2.2000,
        ref_lon=102.2500,
        obstacle_height_m=4.0,
        orb_radius_m=1.2,
        safety_margin_m=0.3,
        envelope_3d=RA.SafetyEnvelope3D(),
        obstacle_map_3d=wall_map,
    )
    pos = (0.0, 0.0, 3.0)
    goal = (24.0, 0.0, 3.0)
    saw_overpass = False
    reached = False
    for _ in range(120):
        pos, mode, _, _ = planner.plan_step(pos, goal, step_m=0.8, seg_start=(0.0, 0.0, 3.0))
        if mode == "VERTICAL_OVERPASS":
            saw_overpass = True
        if math.dist(pos, goal) <= 0.9:
            reached = True
            break
    assert saw_overpass and reached, f"Expected VERTICAL_OVERPASS over sealed 4m wall (saw={saw_overpass}, reached={reached})"
    print(f"       PASS (gauntlet min_clearance={res['min_3d_surface_clearance_m']}m, low_wall_overpass=True)")


def test_5_universal_multi_sensor_perception_adapters() -> None:
    print("[5/6] Checking all 5 universal sensor adapters (depth 2-px pole + salt noise, 3D/2D LiDAR, radar, mono RGB)...")
    t0 = 1_700_000_000.0
    drone_pos = (0.0, 0.0, 10.0)

    # A. Synthetic 480x640 depth frame: 30 m background + 2-pixel-wide tall pole at 5.0 m (cols 320..321, rows 0..380)
    #    + 200 isolated 1-pixel salt-and-pepper noise spikes at 1.5 m
    depth = np.full((480, 640), 30.0, dtype=np.float32)
    depth[0:380, 320:322] = 5.0  # 2-pixel-wide tall pole hitting top of FOV!
    rng = np.random.default_rng(7)
    noise_ys = rng.integers(10, 470, size=200)
    noise_xs = rng.integers(10, 300, size=200)  # left half only (clear of pole)
    depth[noise_ys, noise_xs] = 1.5

    obs_map = RA.LocalObstacleMap3D(ttl_s=2.0)
    ingestor = OP3D.UniversalObstacleIngestor(obs_map)
    n_depth = ingestor.ingest_depth(
        depth,
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
        drone_pos_enu=drone_pos,
        alt_agl_m=10.0,
        yaw_deg=90.0,  # facing +East (+X_enu)
        tile_px=4,
        max_range_m=12.0,
        timestamp_s=t0,
    )
    assert n_depth > 0, "2-pixel-wide pole at 5 m must NOT be lost during depth pooling!"
    # Verify auto-promotion to tall pole with top_unknown=True
    poles = [o for o in obs_map.all_obstacles() if o.kind == "pole"]
    assert len(poles) >= 1, f"Expected vertical depth pole auto-promotion, got {len(obs_map)} obstacles"
    assert any(p.top_unknown for p in poles), "Expected top_clipped pole to carry top_unknown=True"
    # Verify pole ENU position is ~5.0 m East (x ≈ 5.0, y ≈ 0.0) and NO 1.5 m salt-noise false alarms survived
    for o in obs_map.all_obstacles():
        assert o.x > 4.2, f"Isolated 1-px noise leaked into map at x={o.x:.2f}m!"

    # B. RGB vertical-edge + stereo invalid-hole booster
    depth_hole = np.full((240, 320), 20.0, dtype=np.float32)
    depth_hole[0:200, 160:162] = 0.0  # stereo failed on thin pole!
    rgb = np.full((240, 320, 3), 210, dtype=np.uint8)
    rgb[0:200, 160:162, :] = 20  # dark vertical pole against bright sky/background
    hole_obs = OP3D.extract_from_depth_image(
        depth_hole,
        fx=300.0,
        fy=300.0,
        cx=160.0,
        cy=120.0,
        drone_pos_enu=drone_pos,
        alt_agl_m=10.0,
        yaw_deg=90.0,
        rgb_bgr=rgb,
        timestamp_s=t0,
    )
    assert any(o["source"] == "rgb_edge_hole_caution" for o in hole_obs), "Expected RGB edge+hole booster cue"

    # C. 3D LiDAR point cloud + ground rejection
    cloud_frd = np.array(
        [
            [6.0, 0.0, 0.0],    # obstacle straight ahead at flight alt (keep)
            [4.0, 0.0, 9.9],    # ground return 9.9 m below drone at 10 m AGL (reject!)
        ],
        dtype=np.float64,
    )
    obs_3d = OP3D.extract_from_pointcloud_3d(cloud_frd, drone_pos_enu=drone_pos, alt_agl_m=10.0, yaw_deg=90.0, timestamp_s=t0)
    assert len(obs_3d) == 1 and abs(obs_3d[0]["x"] - 6.0) < 1e-6, obs_3d

    # D. 2D LiDAR laser scan (single-beam thin pole)
    obs_2d = OP3D.extract_from_2d_laserscan([0.0, 0.5], [4.5, 25.0], drone_pos_enu=drone_pos, alt_agl_m=10.0, yaw_deg=0.0, timestamp_s=t0)
    assert len(obs_2d) == 1 and abs(obs_2d[0]["y"] - 4.5) < 1e-6 and obs_2d[0]["top_clipped"] is True, obs_2d

    # E. Rangefinder / Radar ring
    obs_ring = OP3D.extract_from_range_sectors([(90.0, 0.0, 3.2)], drone_pos_enu=drone_pos, alt_agl_m=10.0, yaw_deg=0.0, timestamp_s=t0)
    assert len(obs_ring) == 1 and abs(obs_ring[0]["x"] - 3.2) < 1e-6, obs_ring

    # F. Monocular RGB depth (adds scale uncertainty safety margin)
    mono_d = np.full((120, 160), 20.0, dtype=np.float32)
    mono_d[20:100, 78:84] = 4.0
    obs_mono = OP3D.extract_from_monocular_depth(
        mono_d, fx=200.0, fy=200.0, cx=80.0, cy=60.0, drone_pos_enu=drone_pos, alt_agl_m=10.0, yaw_deg=90.0, timestamp_s=t0
    )
    assert len(obs_mono) > 0 and all(o["radius_m"] >= 0.45 for o in obs_mono), "Expected monocular scale uncertainty inflation"
    print("       PASS")


def test_6_dual_autopilot_mavlink_proximity_bridge() -> None:
    print("[6/6] Checking ArduPilot OBSTACLE_DISTANCE_3D (BODY_FRD atomic batch) & PX4 OBSTACLE_DISTANCE (min-sector)...")
    obs_map = RA.LocalObstacleMap3D()
    obs_map.add_pole(8.0, 0.0, 0.0, 30.0, radius_m=0.08, top_unknown=True, obstacle_id="ahead_pole")
    obs_map.add_box(12.0, 5.0, 1.0, 1.0, 0.0, 12.0, obstacle_id="side_box")

    # Drone at origin facing East (yaw=90°): pole at (8,0) is +8.0 m forward in BODY_FRD!
    frd_batch = obs_map.export_prioritized_body_frd((0.0, 0.0, 10.0), drone_yaw_deg=90.0, max_items=32)
    assert 1 <= len(frd_batch) <= 32
    assert any(abs(item["x"] - 8.0) < 0.2 and abs(item["y"]) < 0.2 for item in frd_batch), frd_batch

    # PX4 72-sector strict min-distance export (sector 0 = straight ahead)
    sectors_cm = obs_map.export_horizontal_sectors_cm((0.0, 0.0, 10.0), drone_yaw_deg=90.0, num_sectors=72)
    assert len(sectors_cm) == 72
    assert 750 <= sectors_cm[0] <= 810, f"Expected ~792 cm ahead for thin pole, got {sectors_cm[0]}"

    # Test MavlinkTransport safety gate + BODY_FRD atomic time_boot_ms emission + incoming parsing
    tr = DH.MavlinkTransport("udp:127.0.0.1:14550", auto_start=False, live_commands_armed=False)
    sent_3d: list[tuple] = []
    sent_2d: list[tuple] = []

    class _FakeMav:
        def obstacle_distance_3d_send(self, *args):
            sent_3d.append(args)

        def obstacle_distance_send(self, *args):
            sent_2d.append(args)

    tr._conn = SimpleNamespace(mav=_FakeMav(), target_system=1, target_component=1)
    tr._tel.heartbeat_ts = time.time()

    # Blocked when live_commands_armed=False
    ok_blk, _ = tr.send_obstacle_distance_3d_batch(frd_batch)
    assert ok_blk is False and len(sent_3d) == 0

    # Allowed when armed & connected -> all packets share identical time_boot_ms & MAV_FRAME_BODY_FRD (12)
    tr.live_commands_armed = True
    ok_3d, _ = tr.send_obstacle_distance_3d_batch(frd_batch, time_boot_ms=123456)
    assert ok_3d is True and len(sent_3d) == len(frd_batch)
    assert all(pkt[0] == 123456 and pkt[2] == 12 for pkt in sent_3d), "Must use atomic time_boot_ms & BODY_FRD (12)"

    ok_2d, _ = tr.send_obstacle_distance_2d(sectors_cm)
    assert ok_2d is True and len(sent_2d) == 1 and len(sent_2d[0][2]) == 72 and sent_2d[0][8] == 12

    # Incoming OBSTACLE_DISTANCE_3D parsing (BODY_FRD kept, non-BODY_FRD ignored)
    msg_bad = SimpleNamespace(get_type=lambda: "OBSTACLE_DISTANCE_3D", frame=1, x=1.0, y=2.0, z=0.0, obstacle_id=1)
    msg_ok = SimpleNamespace(get_type=lambda: "OBSTACLE_DISTANCE_3D", frame=12, x=4.2, y=-0.5, z=0.1, obstacle_id=7)
    tr._handle_mavlink_message(msg_bad, now=time.time())
    assert len(tr.latest_proximity_obstacles()) == 0
    tr._handle_mavlink_message(msg_ok, now=time.time())
    prox = tr.latest_proximity_obstacles()
    assert len(prox) == 1 and abs(prox[0]["x"] - 4.2) < 1e-6
    print("       PASS")


def test_7_streamlit_live_3d_envelope_and_pole_preview_ui() -> None:
    print("[7/7] Checking Streamlit Mission Control 3D XYZ Envelope & Thin-Pole 3D Demo UI...")
    from streamlit.testing.v1 import AppTest

    mode_live_telemetry = "Live drone telemetry (real-time)"

    at = AppTest.from_file(str(ROOT / "dashboard" / "dashboard.py"), default_timeout=45).run()
    assert not at.exception, at.exception
    at.radio(key="nav_page").set_value("Mission Control").run()
    at.radio(key="data_source_mode").set_value(mode_live_telemetry).run()
    assert not at.exception, at.exception

    # Enable Thin-Pole 3D Demo overlay in Tactical 3D HUD
    at.toggle(key="mc_live_show_envelope").set_value(True).run()
    at.toggle(key="mc_live_show_pole_demo").set_value(True).run()
    assert not at.exception, at.exception
    assert any("Thin-Pole Gauntlet" in s.value for s in at.success), "Expected thin-pole preview summary banner"

    # Switch to Classic 2D Operations with 3D envelope & thin poles visible
    at.segmented_control(key="mc_view_mode").set_value("Classic 2D Operations").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    print("       PASS")


if __name__ == "__main__":
    test_1_stdlib_purity_module_c()
    test_2_anisotropic_safety_envelope_3d()
    test_3_tall_thin_pole_dead_center_sidestep()
    test_4_thin_pole_gauntlet_and_low_wall_overpass()
    test_5_universal_multi_sensor_perception_adapters()
    test_6_dual_autopilot_mavlink_proximity_bridge()
    test_7_streamlit_live_3d_envelope_and_pole_preview_ui()
    print("\nALL_3D_OBSTACLE_AVOIDANCE_TESTS_PASSED")
