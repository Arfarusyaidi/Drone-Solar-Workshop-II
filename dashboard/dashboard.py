"""
Solar Farm Mission Control — Premium Industrial Drone Inspection Dashboard (Module D Entry Point)
==================================================================================================
Run:  streamlit run dashboard/dashboard.py

Connects all four existing completed modules (A, B, C, D) through a Daylight Engineering,
map-first industrial interface without modifying or rebuilding any core module logic:

  1. Mission Control     - Operational KPIs, satellite map, drone telemetry, mission progress & alerts
  2. Plan Mission        - Interactive satellite mission planner -> Module B/C constraints & route preview
  3. Inspection Findings - Unified Module A + Module B findings explorer, visual evidence & PDF/CSV reports
  4. Mission History     - Searchable mission archive, saved reports, Module C & Module D historical views
  5. System Health       - Live component health diagnostics, SQLite backups & lifecycle audit log
  6. Settings            - 7 structured operator configuration sections (incl. live AI workbench & health)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

# Compatibility shim for Python 3.10 / JetPack 6.1 (Streamlit 1.65.0 lacks st.grid)
if not hasattr(st, "grid"):
    st.grid = lambda cols=2, *, gap="small", **kw: st.container(horizontal=True, gap=gap)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (
    HERE,
    HERE / "components",
    HERE / "services",
    HERE / "views",
    ROOT,
    ROOT / "pipeline",
    ROOT / "module_a",
    ROOT / "module_b",
    ROOT / "module_c",
    ROOT / "module_d",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import health_service as HS
import live_link_service as LLS
import mission_control_view as MC
import mission_db as MDB
import module_a_pipeline as mod_a
import pages_views as PV
import pipeline_adapter as PA
from views.design_system import (
    MODE_LEGACY,
    MODE_LIVE,
    MODE_LIVE_TELEMETRY,
    MODE_REAL,
    NAV_PAGES,
    PAGE_CONTROL,
    PAGE_FINDINGS,
    PAGE_HEALTH,
    PAGE_HISTORY,
    PAGE_OVERVIEW,
    PAGE_PLAN,
    PAGE_SETTINGS,
    inject_precision_styles,
)
from views.helpers import is_defect_class
from views.state_manager import (
    build_operational_alerts,
    compute_route_distances,
    get_cached_health,
    init_app_state,
    invalidate_health_cache,
    summarize_health,
)
from views.ui_components import (
    render_global_header,
    render_sidebar_navigation,
)

st.set_page_config(
    page_title="Solar Farm Mission Control",
    page_icon=":material/solar_power:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_precision_styles()

TELEMETRY_CSV = ROOT / "module_c" / "data" / "2_drone_telemetry_per_frame.csv"
LEGACY_DATA_DIR = HERE / "legacy_data"


# --------------------------------------------------------------------------- #
# Cached data & model loaders (existing completed modules)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def _load_real(out_dir_str: str, signature):
    _ = signature
    return PA.load_pipeline_output(Path(out_dir_str))


@st.cache_data(show_spinner=False, max_entries=2)
def _load_legacy():
    return PA.load_legacy_csv(LEGACY_DATA_DIR, telemetry_csv=TELEMETRY_CSV)


@st.cache_resource(show_spinner="Loading Module A YOLO26n models...")
def _module_a_engine():
    return mod_a.ModuleAInference()


def _on_real_updated():
    _load_real.clear()
    invalidate_health_cache()
    st.session_state.pop("_gen_error", None)


def _initial_mission_seed():
    mp = PA.REAL_OUTPUT_DIR / "mission.json"
    if mp.is_file():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


init_app_state(TELEMETRY_CSV, mission_seed=_initial_mission_seed())


def _rerun_real_pipeline():
    import run_current_pipeline

    cfg = MC.collect_user_config()
    img_sz = (int(st.session_state.get("mc_image_w", 640)), int(st.session_state.get("mc_image_h", 640)))
    try:
        run_current_pipeline.run(image_size=img_sz, **cfg["runner_kwargs"])
        _on_real_updated()
        st.session_state.pop("_gen_error", None)
        st.toast("Module A → Module B pipeline completed.")
    except Exception as exc:
        st.session_state["_gen_error"] = str(exc)


def _open_finding_cb(catalog_id: Any) -> None:
    st.session_state["findings_selected_id"] = catalog_id
    st.session_state["nav_page"] = PAGE_FINDINGS
    st.session_state["playing"] = False


def _navigate_cb(target_page: str) -> None:
    if target_page in NAV_PAGES:
        st.session_state["nav_page"] = target_page
        if target_page != PAGE_CONTROL:
            st.session_state["playing"] = False


def _load_saved_plan_cb(record: Dict[str, Any]) -> None:
    mission = record.get("mission") or {}
    MC.apply_mission_json_to_state(mission)
    bnd = record.get("aoi_polygon") or (mission.get("aoi") or {}).get("polygon") or []
    wps = list(record.get("waypoints") or [])
    st.session_state["plan_boundary"] = list(bnd)
    st.session_state["planned_waypoints"] = wps
    st.session_state["plan_site_name"] = record.get("site_name") or record.get("mission_id") or "Loaded mission"
    if bnd:
        st.session_state["plan_center_lat"] = sum(p[0] for p in bnd) / len(bnd)
        st.session_state["plan_center_lon"] = sum(p[1] for p in bnd) / len(bnd)
        st.session_state["plan_focus_seq"] = int(st.session_state.get("plan_focus_seq", 0)) + 1
    st.session_state["plan_result"] = {
        "ok": True,
        "errors": [],
        "warnings": [],
        "mission": mission,
        "constraints": record.get("constraints"),
        "waypoints": wps,
        "metrics": record.get("metrics") or {},
        "aoi_polygon": bnd,
    }
    st.session_state["plan_sync_rev"] = int(st.session_state.get("plan_sync_rev", 0)) + 1
    st.session_state["plan_wp_ver"] = int(st.session_state.get("plan_wp_ver", 0)) + 1
    st.session_state["nav_page"] = PAGE_PLAN


# --------------------------------------------------------------------------- #
# Cached System Health & Shared Sidebar Navigation
# --------------------------------------------------------------------------- #
health = get_cached_health(int(st.session_state.get("health_refresh_nonce", 0)))
health_summary = summarize_health(health)
last_updated = str(health.get("latest_output_update") or health.get("checked_at") or "Not available")
site_name = str(st.session_state.get("plan_site_name") or "UTeM Solar Farm")

# Apply deferred mode/page switches before sidebar widgets are instantiated
_pending_mode = st.session_state.pop("_pending_data_source_mode", None)
if _pending_mode in (MODE_REAL, MODE_LIVE_TELEMETRY, MODE_LIVE, MODE_LEGACY):
    st.session_state["data_source_mode"] = _pending_mode
_pending_page = st.session_state.pop("_pending_nav_page", None)
if _pending_page in NAV_PAGES:
    st.session_state["nav_page"] = _pending_page
    if _pending_page != PAGE_CONTROL:
        st.session_state["playing"] = False

page, mode = render_sidebar_navigation(last_updated=last_updated, site_name=site_name)

# --------------------------------------------------------------------------- #
# Resolve active dataset cleanly (never silently mixes real vs simulated data)
# --------------------------------------------------------------------------- #
ctx = None
legacy = None
data_ready = True
data_missing_msg: Optional[str] = None
active_out_dir: Optional[Path] = None

if mode == MODE_LIVE_TELEMETRY:
    # Real-time vehicle telemetry mode operates cleanly with or without outputs/ on disk
    active_out_dir = PA.resolve_output_dir(st.session_state.get("active_dataset_profile"))
    if st.session_state.get("mc_live_show_detections", False) and not PA.missing_outputs(active_out_dir):
        try:
            ctx = _load_real(str(active_out_dir), PA.output_signature(active_out_dir))
        except Exception:
            ctx = None
    data_ready = True
elif mode == MODE_REAL:
    active_out_dir = PA.resolve_output_dir(st.session_state.get("active_dataset_profile"))
    missing = PA.missing_outputs(active_out_dir)
    if missing:
        data_ready = False
        data_missing_msg = f"{active_out_dir.name}/ is missing: {', '.join(missing)}."
    else:
        try:
            ctx = _load_real(str(active_out_dir), PA.output_signature(active_out_dir))
        except Exception as exc:
            data_ready = False
            data_missing_msg = f"Could not load {active_out_dir.name}/: {exc}"
elif mode == MODE_LIVE:
    ctx = st.session_state.get("live_data")
    if ctx is None:
        data_ready = False
        data_missing_msg = "Upload aerial images below and run YOLO26n (Module A) → Module B to view live results."
else:
    try:
        legacy = _load_legacy()
    except FileNotFoundError as exc:
        data_ready = False
        data_missing_msg = f"Missing legacy CSV file: {exc.filename}"

# Build frame tables when active dataset is loaded
if mode == MODE_LIVE_TELEMETRY:
    gt_df = ctx.gt_df if ctx is not None else pd.DataFrame()
    tel_df = pd.DataFrame()
    det_df = ctx.det_df if ctx is not None else pd.DataFrame()
    cat_df = ctx.cat_df if ctx is not None else pd.DataFrame()
    real = ctx is not None
    polygons = ctx.polygons if ctx is not None else None
    geo_state = ctx.geo_state if ctx is not None else None
    summary = ctx.summary if ctx is not None else None
    constraints = ctx.constraints if ctx is not None else None
    geojson_raw = ctx.geojson_raw if ctx is not None else None
    events = ctx.events if ctx is not None else []
    images = ctx.images if ctx is not None else {}
    image_size = ctx.image_size if ctx is not None else None
    frames_with_imagery = sorted({int(p["frame_id"]) for p in ctx.packets}) if ctx is not None else []
    min_frame = max_frame = view_frame = row_pos = 0
    progress_pct = t_now = t_end = 0.0
    current_tel = pd.Series(dtype="float64")
    cur_packet = None
    source_label = "Real-time MAVLink / HTTP vehicle link"
    source_badge, source_color = "LIVE TELEMETRY", "green"
    route_distances = {"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0}
    latest_drone_pos = None
elif data_ready:
    if legacy is not None:
        gt_df, tel_df, det_df, cat_df = legacy
        real = False
        polygons = geo_state = summary = constraints = geojson_raw = None
        events, images, image_size = [], {}, None
        frames_with_imagery = sorted(det_df["Frame_Index"].unique().tolist())
        source_label = "Legacy CSV replay (simulated data)"
        source_badge, source_color = "SIMULATION", "orange"
    else:
        assert ctx is not None
        gt_df, tel_df, det_df, cat_df = ctx.gt_df, ctx.tel_df, ctx.det_df, ctx.cat_df
        real = True
        polygons, geo_state, summary = ctx.polygons, ctx.geo_state, ctx.summary
        constraints, geojson_raw = ctx.constraints, ctx.geojson_raw
        events, images, image_size = ctx.events, ctx.images, ctx.image_size
        frames_with_imagery = sorted({int(p["frame_id"]) for p in ctx.packets})
        source_label = ctx.source
        dkind = str((ctx.summary or {}).get("dataset_kind") or "real_pipeline")
        if mode == MODE_LIVE:
            source_badge, source_color = "LIVE INFERENCE", "blue"
        elif dkind == "synthetic_benchmark":
            source_badge, source_color = "SYNTHETIC BENCHMARK", "orange"
        else:
            source_badge, source_color = "REAL PIPELINE", "green"

    min_frame, max_frame = int(tel_df["Frame_Index"].min()), int(tel_df["Frame_Index"].max())
    st.session_state.setdefault("frame_slider", min_frame)
    if st.session_state.pop("_advance", False):
        st.session_state["frame_slider"] = min(max_frame, int(st.session_state["frame_slider"]) + 1)
    st.session_state["frame_slider"] = max(min_frame, min(max_frame, int(st.session_state["frame_slider"])))

    frame_idx = int(st.session_state["frame_slider"])
    st.session_state["frame_idx"] = frame_idx
    row_pos = int((tel_df["Frame_Index"] - frame_idx).abs().to_numpy().argmin())
    current_tel: pd.Series = tel_df.iloc[row_pos].copy()
    view_frame = int(float(current_tel["Frame_Index"]))
    total_frames = max(1, max_frame - min_frame + 1)
    progress_pct = 100.0 * (view_frame - min_frame + 1) / total_frames
    t_now = float(current_tel["Timestamp_s"])
    t_end = float(pd.to_numeric(tel_df["Timestamp_s"], errors="coerce").max())
    cur_packet = PA.frame_packet(ctx, view_frame) if ctx is not None else None
    route_distances = compute_route_distances(tel_df, view_frame)
    latest_drone_pos = {
        "lat": float(current_tel["Telemetry_Lat"]),
        "lon": float(current_tel["Telemetry_Lon"]),
        "alt": float(current_tel["Telemetry_Alt_AGL_m"]),
        "yaw": float(current_tel["Drone_Yaw_deg"]),
    }
else:
    gt_df = tel_df = det_df = cat_df = pd.DataFrame()
    real = False
    polygons = geo_state = summary = constraints = geojson_raw = cur_packet = None
    events, images, image_size, frames_with_imagery = [], {}, None, []
    min_frame = max_frame = view_frame = row_pos = 0
    progress_pct = t_now = t_end = 0.0
    current_tel = pd.Series(dtype="float64")
    source_label, source_badge, source_color = "Not loaded", "Awaiting Input", "gray"
    route_distances = {"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0}
    latest_drone_pos = None

# Expose lightweight read-only operational context in session_state for cross-page access
live_snap = LLS.get_live_snapshot()

mission_id = str((geo_state or {}).get("mission_id") or st.session_state.get("mc_mission_id") or "REAL_001")
playing = bool(st.session_state.get("playing", False))
live_link_state = str(live_snap.get("link_state") or "OFFLINE")
mission_status = (
    "Waiting for data"
    if not data_ready
    else (
        f"LIVE ({(live_snap.get('telemetry') or {}).get('flight_mode', live_link_state)})"
        if mode == MODE_LIVE_TELEMETRY and live_snap.get("active")
        else ("Standby (Live Map)" if mode == MODE_LIVE_TELEMETRY else ("Playing" if playing else ("Completed" if view_frame >= max_frame and max_frame > min_frame else "Ready")))
    )
)
drone_comp_status = str(((health.get("components") or {}).get("Drone / GNSS Link") or {}).get("status", "Offline"))
drone_connected = (live_link_state == "LIVE") or bool(live_snap.get("connected")) or (
    "connected" in drone_comp_status.lower() or "online" in drone_comp_status.lower()
)

# When a real live drone link has a valid GPS fix, override active drone telemetry & location honestly
if live_snap.get("active") and live_snap.get("has_gps_fix") and live_link_state in ("LIVE", "STALE"):
    lt = live_snap.get("telemetry") or {}
    live_lat = float(lt["latitude"])
    live_lon = float(lt["longitude"])
    live_alt = float(live_snap.get("effective_agl_m", lt.get("altitude_m") or 0.0))
    live_yaw = float(lt.get("yaw", 0.0))
    live_gpitch = float(lt.get("gimbal_pitch", -90.0))
    if current_tel.empty:
        current_tel = pd.Series(
            {
                "Telemetry_Lat": live_lat,
                "Telemetry_Lon": live_lon,
                "Telemetry_Alt_AGL_m": live_alt,
                "Drone_Yaw_deg": live_yaw,
                "Gimbal_Pitch_deg": live_gpitch,
            }
        )
    else:
        current_tel = current_tel.copy()
        current_tel["Telemetry_Lat"] = live_lat
        current_tel["Telemetry_Lon"] = live_lon
        current_tel["Telemetry_Alt_AGL_m"] = live_alt
        current_tel["Drone_Yaw_deg"] = live_yaw
        current_tel["Gimbal_Pitch_deg"] = live_gpitch
    latest_drone_pos = {
        "lat": live_lat,
        "lon": live_lon,
        "alt": live_alt,
        "yaw": live_yaw,
    }
    if live_link_state == "LIVE":
        mission_status = f"LIVE ({lt.get('flight_mode', 'CONNECTED')})"
        source_badge, source_color = "LIVE DRONE", "green"
    else:
        mission_status = f"STALE ({live_snap.get('heartbeat_age_s', '?')}s)"
        source_badge, source_color = "LINK STALE", "orange"
elif mode == MODE_LIVE_TELEMETRY:
    if live_link_state == "LINK_LOST":
        source_badge, source_color = "LINK LOST", "red"
        mission_status = "LINK LOST"
    elif live_link_state == "AWAITING_HEARTBEAT":
        source_badge, source_color = "LISTENING", "blue"
        mission_status = "Awaiting Heartbeat"
    elif live_snap.get("active") and not live_snap.get("has_gps_fix"):
        source_badge, source_color = "NO GPS FIX", "orange"
        mission_status = "Waiting 3D GPS Fix"

alerts = build_operational_alerts(
    mode=mode,
    data_ready=data_ready,
    data_missing_msg=data_missing_msg,
    cat_df=cat_df,
    view_frame=view_frame,
    real=real,
    geo_state=geo_state,
    pipeline_warnings=(ctx.warnings if ctx is not None else []),
    health=health,
    live_snapshot=live_snap,
)

st.session_state["_ctx_health"] = health
st.session_state["_ctx_alerts"] = alerts
st.session_state["_ctx_route_distances"] = route_distances
st.session_state["_ctx_last_updated"] = last_updated
st.session_state["_ctx_drone_connected"] = drone_connected
st.session_state["_ctx_latest_drone_pos"] = latest_drone_pos
st.session_state["_ctx_live_snapshot"] = live_snap
st.session_state["_ctx_live_commands_armed"] = bool(live_snap.get("live_commands_armed", False))

# --------------------------------------------------------------------------- #
# Single-Row Global Instrument Rail (consistent across pages)
# --------------------------------------------------------------------------- #
needs_review_cnt = 0
if cat_df is not None and not cat_df.empty:
    try:
        _wf_reviews = MDB.get_finding_reviews(mission_id)
    except Exception:
        _wf_reviews = {}
    for _row in cat_df.to_dict("records"):
        _cid_s = str(_row.get("Catalog_ID"))
        _is_anom = is_defect_class(_row.get("Class_Name"), _row.get("Panel_Condition"))
        _rev_status = str((_wf_reviews.get(_cid_s) or {}).get("review_status") or "Pending review")
        if _is_anom and _rev_status == "Pending review":
            needs_review_cnt += 1

dataset_kind = str(((summary or {}).get("dataset_kind")) or "real_pipeline")
render_global_header(
    page=page,
    site_name=site_name,
    mission_id=mission_id,
    mode=mode,
    source_label=source_label,
    mission_status=mission_status,
    drone_connected=drone_connected,
    health_summary=health_summary,
    alerts=alerts,
    playing=playing,
    last_updated=last_updated,
    dataset_kind=dataset_kind,
    on_navigate=_navigate_cb,
    needs_review_cnt=needs_review_cnt,
)


def _go(delta: int = 0, to: int | None = None) -> None:
    cur = int(st.session_state.get("frame_slider", min_frame))
    new = to if to is not None else cur + delta
    st.session_state["frame_slider"] = max(min_frame, min(max_frame, new))
    if to is not None or (delta and new <= min_frame):
        st.session_state["playing"] = False


def _next_image() -> None:
    nxt = [f for f in frames_with_imagery if f > int(st.session_state.get("frame_slider", min_frame))]
    st.session_state["frame_slider"] = nxt[0] if nxt else (frames_with_imagery[0] if frames_with_imagery else min_frame)
    st.session_state["playing"] = False


def _toggle_play() -> None:
    if int(st.session_state.get("frame_slider", min_frame)) >= max_frame:
        st.session_state["frame_slider"] = min_frame
    now_playing = not bool(st.session_state.get("playing", False))
    st.session_state["playing"] = now_playing
    if now_playing:
        st.session_state["_ticker_skip_first"] = True


# --------------------------------------------------------------------------- #
# Page Routing
# --------------------------------------------------------------------------- #
if page == PAGE_PLAN:
    PV.render_plan_mission_page(
        default_telemetry_path=TELEMETRY_CSV,
        on_real_updated=_on_real_updated,
    )

elif page == PAGE_HEALTH:
    PV.render_system_health_page()

elif page == PAGE_SETTINGS:
    PV.render_settings_page(
        default_telemetry_path=TELEMETRY_CSV,
        engine_getter=_module_a_engine,
        on_real_updated=_on_real_updated,
    )

elif not data_ready:
    st.warning(data_missing_msg or "Active data source is not ready.", title="Data source awaiting input")
    if mode == MODE_LIVE:
        try:
            tel_rows = mod_a.load_telemetry(TELEMETRY_CSV)
        except Exception:
            tel_rows = []
        if tel_rows:
            MC._render_live_panel(tel_rows, engine_getter=_module_a_engine, on_real_updated=_on_real_updated)
    elif mode == MODE_REAL:
        st.button(
            "Generate outputs/ now (Module A → Module B)",
            type="primary",
            icon=":material/play_arrow:",
            on_click=_rerun_real_pipeline,
            key="dash_gen_now_btn",
        )

elif page == PAGE_OVERVIEW:
    PV.render_site_overview_page(
        site_name=site_name,
        mission_id=mission_id,
        source_label=source_label,
        source_badge=source_badge,
        mission_status=mission_status,
        drone_connected=drone_connected,
        real=real,
        tel_df=tel_df,
        cat_df=cat_df,
        polygons=polygons,
        geo_state=geo_state,
        mission=(ctx.mission if ctx is not None else None),
        current_tel=current_tel,
        view_frame=view_frame,
        on_open_finding=_open_finding_cb,
        on_navigate=_navigate_cb,
        images=images,
        det_df=det_df,
    )

elif page == PAGE_CONTROL:
    if ctx is not None:
        for w in ctx.warnings:
            st.warning(w)
    PV.render_mission_control_page(
        mode=mode,
        source_badge=source_badge,
        source_color=source_color,
        source_label=source_label,
        real=real,
        tel_df=tel_df,
        det_df=det_df,
        cat_df=cat_df,
        polygons=polygons,
        geo_state=geo_state,
        mission=(ctx.mission if ctx is not None else None),
        site_name=site_name,
        view_frame=view_frame,
        min_frame=min_frame,
        max_frame=max_frame,
        current_tel=current_tel,
        row_pos=row_pos,
        t_now=t_now,
        t_end=t_end,
        progress_pct=progress_pct,
        playing=playing,
        frames_with_imagery=frames_with_imagery,
        on_go=_go,
        on_toggle_play=_toggle_play,
        on_next_image=_next_image,
        on_rerun_pipeline=_rerun_real_pipeline,
        on_open_finding=_open_finding_cb,
    )

elif page == PAGE_FINDINGS:
    PV.render_findings_page(
        real=real,
        source_label=source_label,
        site_name=site_name,
        active_out_dir=active_out_dir,
        cat_df=cat_df,
        det_df=det_df,
        gt_df=gt_df,
        tel_df=tel_df,
        polygons=polygons,
        geo_state=geo_state,
        events=events,
        summary=summary,
        constraints=constraints,
        geojson_raw=geojson_raw,
        images=images,
        image_size=image_size,
        view_frame=view_frame,
        cur_packet=cur_packet,
    )

elif page == PAGE_HISTORY:
    PV.render_history_page(
        tel_df=tel_df,
        cat_df=cat_df,
        view_frame=view_frame,
        summary=summary,
        geojson_raw=geojson_raw,
        constraints=constraints,
        on_load_saved_plan=_load_saved_plan_cb,
    )

# --------------------------------------------------------------------------- #
# Non-blocking Replay Autoplay Fragment (replaces blocking time.sleep loop)
# --------------------------------------------------------------------------- #
if data_ready and page == PAGE_CONTROL and st.session_state.get("playing"):
    _delay_s = max(0.2, float(st.session_state.get("playback_delay", 0.6)))

    @st.fragment(run_every=_delay_s)
    def _replay_autoplay_ticker() -> None:
        if not st.session_state.get("playing"):
            return
        if st.session_state.pop("_ticker_skip_first", False):
            return
        if int(st.session_state.get("frame_slider", min_frame)) < max_frame:
            st.session_state["_advance"] = True
            st.session_state["_ticker_skip_first"] = True
            st.rerun(scope="app")
        else:
            st.session_state["playing"] = False
            st.rerun(scope="app")

    _replay_autoplay_ticker()

# --------------------------------------------------------------------------- #
# Non-blocking Live Drone Telemetry 1 Hz Ticker (only outside Mission Control's
# dedicated scoped @st.fragment live viewport, so the live map never flickers)
# --------------------------------------------------------------------------- #
_mc_owns_live_fragment = (page == PAGE_CONTROL and mode == MODE_LIVE_TELEMETRY)
if (
    live_snap.get("active")
    and st.session_state.get("hal_live_auto_refresh", True)
    and not st.session_state.get("playing")
    and not _mc_owns_live_fragment
):
    @st.fragment(run_every=1.0)
    def _live_telemetry_ticker() -> None:
        if st.session_state.pop("_live_tick_skip_first", False):
            return
        snap_now = LLS.get_live_snapshot()
        if snap_now.get("active"):
            st.session_state["_live_tick_skip_first"] = True
            st.rerun(scope="app")

    _live_telemetry_ticker()
