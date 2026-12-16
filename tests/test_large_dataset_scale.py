#!/usr/bin/env python3
"""
test_large_dataset_scale.py — Large-Dataset End-to-End & UI Latency Verification Suite
======================================================================================
Verifies that both large dataset profiles (`large_synthetic_1800` with ~1,785 panels / ~1,428 frames /
100k+ raw detections, and `public_web_solar` with real public UAV/aerial imagery through YOLO26n)
validate cleanly and render across all 6 Streamlit pages with zero errors and responsive latency.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DASH = ROOT / "dashboard"
for _p in (
    ROOT,
    ROOT / "pipeline",
    ROOT / "module_a",
    ROOT / "module_b",
    ROOT / "module_c",
    ROOT / "module_d",
    DASH,
    DASH / "components",
    DASH / "services",
    DASH / "views",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mission_db as MDB
import module_b_edge as mod_b
import pipeline_adapter as PA
from streamlit.testing.v1 import AppTest
from views.helpers import build_frame_timestamp_map, build_map_targets
from views.state_manager import build_hud_payload, compute_route_distances


def main() -> int:
    print("[1/4] Verifying dataset profile discovery & RFC 7946 GeoJSON integrity...")
    profiles = PA.list_output_profiles()
    prof_ids = {p["id"]: p for p in profiles}
    print(f"      Discovered profiles: {list(prof_ids.keys())}")
    assert "default" in prof_ids, "Baseline default profile missing"
    assert "large_synthetic_1800" in prof_ids, "large_synthetic_1800 profile missing"
    assert "public_web_solar" in prof_ids, "public_web_solar profile missing"

    for pid in ("large_synthetic_1800", "public_web_solar"):
        pdir = PA.resolve_output_dir(pid)
        assert not PA.missing_outputs(pdir), f"{pid} missing outputs: {PA.missing_outputs(pdir)}"
        probs = mod_b.validate_geojson(pdir / "module_b_inventory.geojson")
        assert probs == [], f"{pid} GeoJSON RFC 7946 problems: {probs}"

    print("[2/4] Benchmarking adapter & O(N) UI helper throughput on 1,800-panel / 1,428-frame dataset...")
    t0 = time.perf_counter()
    syn_data = PA.load_pipeline_output(PA.resolve_output_dir("large_synthetic_1800"))
    load_s = time.perf_counter() - t0
    n_frames = len(syn_data.tel_df)
    n_panels = len(syn_data.cat_df)
    n_dets = len(syn_data.det_df)
    print(f"      Loaded large_synthetic_1800 in {load_s:.2f}s: {n_frames} frames, {n_panels} panels, {n_dets} raw detections")
    assert n_frames >= 1200, f"Expected >=1200 frames, got {n_frames}"
    assert n_panels >= 1700, f"Expected >=1700 cataloged panels, got {n_panels}"
    assert n_dets >= 50000, f"Expected >=50000 raw detections, got {n_dets}"

    # O(1) packet lookup check
    mid_fid = int(syn_data.tel_df.iloc[n_frames // 2]["Frame_Index"])
    t_pk0 = time.perf_counter()
    for _ in range(500):
        pk = PA.frame_packet(syn_data, mid_fid)
    pk_ms = (time.perf_counter() - t_pk0) * 1000.0
    assert pk is not None and pk["frame_id"] == mid_fid
    assert pk_ms < 25.0, f"500 packet lookups took {pk_ms:.2f} ms (expected O(1) < 25 ms)"

    # Vectorized route distance + timestamp map + HUD payload decimation check
    t_rd0 = time.perf_counter()
    rdist = compute_route_distances(syn_data.tel_df, mid_fid)
    rd_ms = (time.perf_counter() - t_rd0) * 1000.0
    assert rdist["total_m"] > 400.0 and rd_ms < 50.0, f"Route distance took {rd_ms:.2f} ms: {rdist}"

    t_ts0 = time.perf_counter()
    ts_map = build_frame_timestamp_map(syn_data.tel_df)
    ts_ms = (time.perf_counter() - t_ts0) * 1000.0
    assert len(ts_map) == n_frames and ts_ms < 50.0

    targets = build_map_targets(syn_data.cat_df, syn_data.polygons, frame_idx=n_frames, real=True, target_filter="All targets")
    assert len(targets) == n_panels
    cur_tel = syn_data.tel_df.iloc[n_frames // 2]
    hud = build_hud_payload(
        mode="Real pipeline output",
        tel_df=syn_data.tel_df,
        current_tel=cur_tel,
        row_pos=n_frames // 2,
        view_frame=mid_fid,
        min_frame=0,
        max_frame=n_frames - 1,
        t_now=float(cur_tel["Timestamp_s"]),
        t_end=float(syn_data.tel_df["Timestamp_s"].max()),
        progress_pct=50.0,
        playing=False,
        drone_connected=False,
        route_dist=rdist,
        targets=targets,
        defect_cnt=300,
        selected_target_id=1,
        aoi_poly_latlon=((syn_data.geo_state.get("aoi") or {}).get("polygon_latlon") or []),
        restricted_zones_latlon=[],
        planned_waypoints=[],
        source_badge="SYNTHETIC BENCHMARK",
    )
    assert hud["mode_badge"]["label"] == "SYNTHETIC BENCHMARK"
    assert hud["mode_badge"]["tone"] == "orange"
    assert len(hud["completed_path"]) <= 600 and len(hud["remaining_path"]) <= 600
    assert len(hud["targets"]) == n_panels
    print(
        f"      Micro-benchmarks PASS: 500x packet_lookup={pk_ms:.2f}ms, "
        f"route_dist={rd_ms:.2f}ms, ts_map={ts_ms:.2f}ms, decimated_paths=({len(hud['completed_path'])}, {len(hud['remaining_path'])})"
    )

    print("[3/4] Verifying public_web_solar real YOLO26n -> Module B dataset outputs...")
    web_data = PA.load_pipeline_output(PA.resolve_output_dir("public_web_solar"))
    web_bm = json.loads((PA.resolve_output_dir("public_web_solar") / "benchmark_metrics.json").read_text(encoding="utf-8"))
    print(
        f"      public_web_solar: {web_bm['unique_downloaded_images']} real web photos, "
        f"{len(web_data.tel_df)} YOLO26n frames, {len(web_data.det_df)} detections, {len(web_data.cat_df)} georeferenced features"
    )
    assert web_bm["unique_downloaded_images"] >= 10, "Expected >=10 downloaded public web solar images"
    assert len(web_data.tel_df) >= 50, "Expected >=50 processed YOLO26n frames"
    assert len(web_data.cat_df) >= 10, "Expected >=10 YOLO26n->ModuleB georeferenced solar detections on real web imagery"

    print("[4/4] Stress-testing all 6 Streamlit pages via AppTest under 1,800-panel & public-web datasets...")
    at = AppTest.from_file(str(DASH / "dashboard.py"), default_timeout=45)
    at.run()
    assert not at.error and not at.exception

    # Switch to large_synthetic_1800 via sidebar selectbox (starts on Site Overview default landing page)
    t_ov0 = time.perf_counter()
    at.selectbox(key="active_dataset_profile").set_value("large_synthetic_1800").run()
    ov_s = time.perf_counter() - t_ov0
    assert not at.error and not at.exception

    # Switch to Mission Control and jump to final frame so all 1,785 panels are visible simultaneously
    at.radio(key="nav_page").set_value("Mission Control").run()
    assert not at.error and not at.exception
    at.session_state["frame_slider"] = n_frames - 1
    t_p0 = time.perf_counter()
    at.run()
    mc_hud_s = time.perf_counter() - t_p0
    assert not at.error and not at.exception

    # Switch Mission Control to Classic 2D Operations with all 1,785 panels visible
    t_p0 = time.perf_counter()
    at.segmented_control(key="mc_view_mode").set_value("Classic 2D Operations").run()
    mc_2d_s = time.perf_counter() - t_p0
    assert not at.error and not at.exception

    # Switch back to Tactical 3D HUD
    at.segmented_control(key="mc_view_mode").set_value("Tactical 3D HUD").run()
    assert not at.error and not at.exception

    # Visit all remaining 5 pages and measure render latency under 1,785-panel load
    page_times = {
        "Site Overview (1800 panels)": round(ov_s, 3),
        "Live Drone Ops (3D HUD)": round(mc_hud_s, 3),
        "Live Drone Ops (Classic 2D)": round(mc_2d_s, 3),
    }
    created_pdf_path = None
    for page_name in (
        "Plan Mission",
        "Inspection Findings",
        "Mission History",
        "System Health",
        "Settings",
    ):
        tp = time.perf_counter()
        at.radio(key="nav_page").set_value(page_name).run()
        dt = time.perf_counter() - tp
        page_times[page_name] = round(dt, 3)
        assert not at.error, f"st.error on {page_name}: {[e.value for e in at.error]}"
        assert not at.exception, f"Exception on {page_name}: {[e.value for e in at.exception]}"

        if page_name == "Inspection Findings":
            # Select a target near the end of the 1,785-item selectbox & generate a PDF report
            opts = at.selectbox(key="findings_select_box").options
            assert len(opts) >= 1700, f"Expected >=1700 findings options, got {len(opts)}"
            last_cid = int(syn_data.cat_df.iloc[-1]["Catalog_ID"])
            tp_sel = time.perf_counter()
            at.selectbox(key="findings_select_box").select(last_cid).run()
            page_times["Findings Selectbox Change"] = round(time.perf_counter() - tp_sel, 3)
            assert not at.error and not at.exception

            tp_pdf = time.perf_counter()
            at.button(key="find_gen_pdf_btn").click().run()
            page_times["Findings 1800-Panel PDF Export"] = round(time.perf_counter() - tp_pdf, 3)
            assert not at.error and not at.exception
            rep_info = at.session_state["last_pdf_report"]
            created_pdf_path = rep_info.get("file_path")
            assert rep_info["summary"]["total_targets"] == n_panels

    # Switch to public_web_solar dataset and verify Site Overview, Mission Control & Inspection Findings (with Original RGB)
    at.radio(key="nav_page").set_value("Site Overview").run()
    at.selectbox(key="active_dataset_profile").set_value("public_web_solar").run()
    assert not at.error and not at.exception
    at.radio(key="nav_page").set_value("Mission Control").run()
    assert not at.error and not at.exception
    at.radio(key="nav_page").set_value("Inspection Findings").run()
    assert not at.error and not at.exception
    assert len(at.image) >= 1, "Expected side-by-side Original RGB image on public_web_solar Inspection Review"

    # Clean up temporary benchmark PDF report record so reports archive stays tidy
    if created_pdf_path:
        p_pdf = Path(created_pdf_path)
        p_pdf.unlink(missing_ok=True)
        con = sqlite3.connect(MDB.DB_PATH)
        con.execute("DELETE FROM reports WHERE file_path = ?", (str(created_pdf_path),))
        con.commit()
        con.close()

    print("      6-Page AppTest Latency under 1,785-panel / 1,428-frame load:")
    for k, v in page_times.items():
        print(f"        - {k:<32}: {v:.3f} s")

    print("\nALL_LARGE_DATASET_SCALE_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
