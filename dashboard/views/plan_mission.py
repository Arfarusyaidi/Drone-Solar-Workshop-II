"""Page 2: Plan Mission — Map-led industrial aerial survey planner backed by Module B & Module C."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping

import pandas as pd
import streamlit as st

import geo_map_component as GMAP
import live_link_service as LLS
import mission_control_view as MC
import mission_db as MDB
import mission_planner_adapter as MPA
import run_current_pipeline as rcp
import weather_service as WS
from views.design_system import MODE_LIVE_TELEMETRY, PAGE_CONTROL, active_theme_type
from views.helpers import fmt_duration
from views.ui_components import render_mission_summary_grid


_WEATHER_OFFLINE_COOLDOWN_S = 60.0
_WEATHER_ONLINE_TTL_S = 600.0


def _get_site_weather_safe(lat: float, lon: float, *, force_refresh: bool = False) -> Dict[str, Any]:
    """Fetch Open-Meteo site weather with session-level offline cooldown so UI never stalls."""
    now = time.time()
    site_key = (round(float(lat), 3), round(float(lon), 3))
    cache = st.session_state.get("_plan_weather_cache")
    if (
        not force_refresh
        and isinstance(cache, Mapping)
        and cache.get("key") == site_key
        and isinstance(cache.get("data"), Mapping)
    ):
        ttl = _WEATHER_ONLINE_TTL_S if cache["data"].get("ok") else _WEATHER_OFFLINE_COOLDOWN_S
        if (now - float(cache.get("ts") or 0.0)) <= ttl:
            return dict(cache["data"])

    try:
        wx = WS.fetch_site_weather(
            float(lat),
            float(lon),
            timeout_s=2.0,
            ttl_s=_WEATHER_ONLINE_TTL_S,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        wx = {
            "ok": False,
            "status": "OFFLINE",
            "reason": f"Weather service error: {exc}",
            "wind_speed_mps": None,
            "wind_gust_mps": None,
            "precipitation_mm": None,
            "cloud_cover_pct": None,
            "shortwave_radiation_wm2": None,
            "temperature_c": None,
            "fetched_at": now,
            "cached": False,
            "source": "open-meteo",
        }

    st.session_state["_plan_weather_cache"] = {"key": site_key, "ts": now, "data": dict(wx)}
    return dict(wx)


def _weather_status_color(status: str) -> str:
    st_u = str(status or "OFFLINE").strip().upper()
    if st_u == "GO":
        return "green"
    if st_u == "CAUTION":
        return "orange"
    if st_u == "NO-GO":
        return "red"
    return "gray"


def _checklist_item_color(status: str) -> str:
    st_u = str(status or "OFFLINE").strip().upper()
    if st_u == "PASS":
        return "green"
    if st_u == "WARN":
        return "orange"
    if st_u == "FAIL":
        return "red"
    return "gray"


def _init_planner_state(default_telemetry_path: Path) -> None:
    if st.session_state.get("_planner_initialized"):
        return
    sites = MPA.load_saved_sites(default_telemetry_path)
    s0 = sites[0]
    st.session_state.setdefault("plan_site_name", s0["name"])
    st.session_state.setdefault("plan_center_lat", float(s0["lat"]))
    st.session_state.setdefault("plan_center_lon", float(s0["lon"]))
    st.session_state.setdefault("plan_zoom", int(s0.get("zoom", 18)))
    st.session_state.setdefault("plan_focus_seq", 0)
    st.session_state.setdefault("plan_sync_rev", 0)
    st.session_state.setdefault("plan_boundary", list(s0.get("default_boundary") or []))
    st.session_state.setdefault("plan_restricted_zones", [])
    st.session_state.setdefault("planned_waypoints", [])
    st.session_state.setdefault("plan_result", None)
    st.session_state.setdefault("plan_wp_ver", 0)
    st.session_state.setdefault("plan_drone_id", "SCOUT_01")
    st.session_state.setdefault("plan_mission_pattern", "lawnmower")
    st.session_state.setdefault("plan_hold_time_s", 3.0)
    st.session_state.setdefault("plan_accept_radius_m", 0.5)
    st.session_state.setdefault("plan_panels_per_stop", 4)
    st.session_state.setdefault("plan_enable_roi", False)
    st.session_state.setdefault("plan_defects_only", True)
    st.session_state["_planner_initialized"] = True


def _execute_planned_pipeline(plan_res: Mapping[str, Any], on_real_updated: Callable[[], None]) -> None:
    """Save mission plan, transition SQLite lifecycle, and execute Module A -> Module B pipeline."""
    mid = str(plan_res["mission"]["mission_id"])
    MPA.save_mission_plan(
        plan_res,
        site_name=st.session_state["plan_site_name"],
        drone_id=st.session_state.get("plan_drone_id", "SCOUT_01"),
        restricted_zones=st.session_state.get("plan_restricted_zones", []),
        status="READY",
    )
    MDB.transition_mission_state(mid, "RUNNING", message="Started Module A -> Module B pipeline from Mission Planner")
    try:
        cfg = MC.collect_user_config()
        kw = dict(cfg["runner_kwargs"])
        kw["mission_overrides"] = dict(plan_res["mission"])
        img_sz = (int(st.session_state.get("mc_image_w", 640)), int(st.session_state.get("mc_image_h", 640)))
        with st.status("Executing planned mission through Module A → Module B...", expanded=True) as status:
            summary = rcp.run(image_size=img_sz, **kw)
            status.update(
                label=f"Mission complete: {summary['geojson_features']} targets georeferenced.",
                state="complete",
                expanded=False,
            )
        on_real_updated()
        MDB.transition_mission_state(
            mid,
            "COMPLETED",
            message=f"Georeferenced {summary['geojson_features']} targets",
        )
        st.session_state["_plan_last_feedback"] = (
            "success",
            f"Mission '{mid}' completed: {summary['geojson_features']} targets georeferenced "
            f"({summary['rejected_invalid_packet']} invalid packets).",
        )
        st.toast(f"Mission '{mid}' completed ({summary['geojson_features']} targets).")
    except Exception as exc:
        MDB.transition_mission_state(mid, "FAILED", message=str(exc))
        st.session_state["_plan_last_feedback"] = ("error", f"Pipeline execution failed: {exc}")


@st.dialog("Mission Preview")
def _mission_preview_dialog(plan_res: Mapping[str, Any], site_name: str, drone_id: str) -> None:
    mission = plan_res.get("mission") or {}
    m = plan_res.get("metrics") or {}
    rz_ok = bool((plan_res.get("restricted_check") or {}).get("ok", True))

    st.markdown(f"**Mission `{mission.get('mission_id', 'N/A')}`** · Site: **{site_name}** · Drone: `{drone_id}`")
    if rz_ok:
        st.badge("Safety checks passed", icon=":material/verified:", color="green")
    else:
        st.badge("Restricted-zone conflict", icon=":material/warning:", color="red")

    render_mission_summary_grid(m)

    if m.get("takeoff") and m.get("rth"):
        st.caption(
            f"Takeoff (H): `{m['takeoff'][0]:.6f}, {m['takeoff'][1]:.6f}` · "
            f"Return to Home (L): `{m['rth'][0]:.6f}, {m['rth'][1]:.6f}`"
        )
    wps = plan_res.get("waypoints") or []
    if wps:
        preview_df = pd.DataFrame(wps)
        cols = [c for c in ("wp_index", "action", "lat", "lon", "altitude_m", "hold_time_s", "accept_radius_m") if c in preview_df.columns]
        st.dataframe(
            preview_df[cols],
            hide_index=True,
            alt="Preview table of generated mission waypoints and hover dwell parameters",
        )
    if st.button("Close preview", width="stretch", key="dlg_close_preview"):
        st.rerun()


@st.dialog("Confirm Mission Action")
def _confirm_mission_action_dialog(
    action: str,
    plan_res: Mapping[str, Any],
    on_real_updated: Callable[[], None],
) -> None:
    mid = str((plan_res.get("mission") or {}).get("mission_id", "MISSION"))
    drone_connected = bool(st.session_state.get("_ctx_drone_connected", False))
    m = plan_res.get("metrics") or {}

    if action == "start":
        st.markdown(f"Start inspection mission **`{mid}`**?")
        st.caption(
            f"{m.get('waypoint_count', 0)} waypoints · {m.get('estimated_route_distance_m', 0):,.0f} m · "
            f"Est. {fmt_duration(m.get('estimated_duration_s', 0))} at {m.get('altitude_agl_m', 'N/A')} m AGL."
        )
        if not drone_connected:
            st.info(
                "Live Module C autopilot is currently disconnected. Confirming will persist this mission as READY, "
                "transition SQLite lifecycle state, and execute the Module A → Module B inspection pipeline on recorded/active data.",
                icon=":material/info:",
            )
        c1, c2 = st.columns(2)
        if c1.button("Confirm & start", type="primary", icon=":material/play_arrow:", width="stretch", key="dlg_confirm_start"):
            _execute_planned_pipeline(plan_res, on_real_updated)
            st.rerun()
        if c2.button("Cancel", width="stretch", key="dlg_cancel_start"):
            st.rerun()

    elif action == "pause":
        st.markdown(f"Pause active mission **`{mid}`**?")
        if not drone_connected:
            st.warning(
                "No live drone autopilot is connected. Confirming will pause local dashboard replay and record a "
                "pause note in the mission lifecycle log.",
                icon=":material/pause_circle:",
            )
        c1, c2 = st.columns(2)
        if c1.button("Confirm pause", type="primary", icon=":material/pause:", width="stretch", key="dlg_confirm_pause"):
            st.session_state["playing"] = False
            MDB.transition_mission_state(mid, "ABORTED", message="Operator requested mission pause (ground-station mode)")
            st.session_state["_plan_last_feedback"] = ("info", f"Mission '{mid}' paused (ground-station replay stopped).")
            st.rerun()
        if c2.button("Cancel", width="stretch", key="dlg_cancel_pause"):
            st.rerun()

    elif action == "rth":
        st.markdown(f"Command **Return to Home (RTH)** for mission **`{mid}`**?")
        rth = m.get("rth") or m.get("takeoff")
        if rth:
            st.caption(f"Configured RTH coordinate: `{rth[0]:.6f}, {rth[1]:.6f}`")
        if not drone_connected:
            st.warning(
                "Module C flight controller link is disconnected — no RF/MAVLink command can be transmitted to hardware. "
                "Confirming will halt local mission replay and log an operator RTH safety request.",
                icon=":material/home:",
            )
        c1, c2 = st.columns(2)
        if c1.button("Confirm Return to Home", type="primary", icon=":material/home:", width="stretch", key="dlg_confirm_rth"):
            st.session_state["playing"] = False
            MDB.transition_mission_state(mid, "RETURNING", message="Operator commanded Return to Home")
            st.session_state["_plan_last_feedback"] = (
                "warning",
                f"Return to Home logged for '{mid}' (hardware autopilot offline; replay stopped).",
            )
            st.rerun()
        if c2.button("Cancel", width="stretch", key="dlg_cancel_rth"):
            st.rerun()


def render_plan_mission_page(
    *,
    default_telemetry_path: Path,
    on_real_updated: Callable[[], None],
) -> None:
    _init_planner_state(default_telemetry_path)
    sites = MPA.load_saved_sites(default_telemetry_path)
    site_names = [s["name"] for s in sites]
    drone_connected = bool(st.session_state.get("_ctx_drone_connected", False))

    # Surface feedback from confirmation dialogs cleanly
    last_fb = st.session_state.pop("_plan_last_feedback", None)
    if last_fb:
        lvl, msg = last_fb
        if lvl == "success":
            st.success(msg, icon=":material/check_circle:")
        elif lvl == "error":
            st.error(msg, title="Mission execution error")
        elif lvl == "warning":
            st.warning(msg, icon=":material/warning:")
        else:
            st.info(msg, icon=":material/info:")

    # ----------------------------------------------------------------------- #
    # Top Bar: Saved Solar Farm Sites & Location Search
    # ----------------------------------------------------------------------- #
    with st.container(border=True):
        c_site, c_search, c_go, c_save = st.columns([1.6, 1.6, 0.75, 0.85], vertical_alignment="bottom")
        chosen_site = c_site.selectbox(
            "Saved solar farm site",
            options=site_names,
            index=site_names.index(st.session_state["plan_site_name"]) if st.session_state["plan_site_name"] in site_names else 0,
            key="plan_site_select",
        )
        if chosen_site != st.session_state["plan_site_name"]:
            site_obj = next((s for s in sites if s["name"] == chosen_site), sites[0])
            st.session_state["plan_site_name"] = site_obj["name"]
            st.session_state["plan_center_lat"] = float(site_obj["lat"])
            st.session_state["plan_center_lon"] = float(site_obj["lon"])
            st.session_state["plan_zoom"] = int(site_obj.get("zoom", 18))
            st.session_state["plan_focus_seq"] += 1
            if site_obj.get("default_boundary"):
                st.session_state["plan_boundary"] = list(site_obj["default_boundary"])
                st.session_state["plan_sync_rev"] += 1
            st.rerun()

        query = c_search.text_input(
            "Search site or coordinates (lat, lon)",
            placeholder="e.g. 2.2000, 102.2500",
            key="plan_coord_search",
        )
        if c_go.button("Locate", icon=":material/search:", width="stretch", key="plan_locate_btn"):
            found = MPA.parse_coordinate_query(query, sites)
            if found:
                st.session_state["plan_center_lat"] = float(found["lat"])
                st.session_state["plan_center_lon"] = float(found["lon"])
                st.session_state["plan_zoom"] = int(found.get("zoom", 18))
                st.session_state["plan_focus_seq"] += 1
                st.toast(f"Map centered on {found['name']}")
                st.rerun()
            else:
                st.warning("Enter valid WGS84 coordinates as 'lat, lon' (e.g. 2.2000, 102.2500) or a saved site name.")

        with c_save.popover("Save site", icon=":material/bookmark_add:", width="stretch"):
            new_site_name = st.text_input("New site name", placeholder="e.g. Block B East Array", key="plan_new_site_name")
            if st.button("Save location & boundary", type="primary", width="stretch", key="plan_save_site_confirm"):
                try:
                    bnd = st.session_state.get("plan_boundary") or []
                    lat_c = sum(p[0] for p in bnd) / len(bnd) if bnd else st.session_state["plan_center_lat"]
                    lon_c = sum(p[1] for p in bnd) / len(bnd) if bnd else st.session_state["plan_center_lon"]
                    MPA.save_site(new_site_name, lat_c, lon_c, boundary=bnd)
                    st.session_state["plan_site_name"] = new_site_name.strip()
                    st.success(f"Saved site '{new_site_name.strip()}'.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    # ----------------------------------------------------------------------- #
    # Main Map-Led Workspace (Map ~68% + Mission Parameters & Summary ~32%)
    # ----------------------------------------------------------------------- #
    col_map, col_panel = st.columns([2.15, 1.0], gap="medium")

    with col_map:
        map_res = GMAP.render_geographical_map(
            mode="plan",
            height=600,
            center_lat=st.session_state["plan_center_lat"],
            center_lon=st.session_state["plan_center_lon"],
            zoom=st.session_state["plan_zoom"],
            drone=st.session_state.get("_ctx_latest_drone_pos"),
            aoi_polygon=st.session_state["plan_boundary"],
            restricted_zones=st.session_state["plan_restricted_zones"],
            waypoints=st.session_state["planned_waypoints"],
            focus_seq=st.session_state["plan_focus_seq"],
            sync_rev=st.session_state["plan_sync_rev"],
            default_alt_m=float(st.session_state.get("mc_altitude_m", 25.0)),
            theme_type=active_theme_type(),
            default_layer=str(st.session_state.get("map_default_layer", "satellite")),
            key="plan_mission_map",
        )

        if map_res and getattr(map_res, "boundary", None):
            ev = map_res.boundary
            if isinstance(ev, Mapping) and ev.get("ts") != st.session_state.get("_last_bnd_ts"):
                st.session_state["_last_bnd_ts"] = ev.get("ts")
                st.session_state["plan_boundary"] = list(ev.get("polygon") or [])
                st.session_state["plan_restricted_zones"] = list(ev.get("restricted") or [])
                if ev.get("action") == "clear":
                    st.session_state["planned_waypoints"] = []
                    st.session_state["plan_result"] = None
                st.toast(f"Inspection boundary updated ({len(st.session_state['plan_boundary'])} vertices).")
                st.rerun()

        if map_res and getattr(map_res, "waypoints", None):
            ev_w = map_res.waypoints
            if isinstance(ev_w, Mapping) and ev_w.get("ts") != st.session_state.get("_last_wp_ts"):
                st.session_state["_last_wp_ts"] = ev_w.get("ts")
                new_wps = list(ev_w.get("waypoints") or [])
                st.session_state["planned_waypoints"] = new_wps
                st.session_state["plan_wp_ver"] = int(st.session_state.get("plan_wp_ver", 0)) + 1
                pr = st.session_state.get("plan_result")
                if pr and pr.get("ok"):
                    pr["waypoints"] = new_wps
                    pr["restricted_check"] = MPA.check_restricted_zones(
                        new_wps, st.session_state.get("plan_restricted_zones", [])
                    )
                    cur_d = next((d for d in MDB.list_drones() if d["drone_id"] == st.session_state.get("plan_drone_id")), None)
                    pr["metrics"] = MPA.compute_waypoint_metrics(
                        new_wps,
                        aoi_area_m2=float((pr.get("constraints") or {}).get("aoi", {}).get("area_m2", 0.0)),
                        speed_mps=float(st.session_state.get("mc_speed_mps", 3.0)),
                        constraints=pr.get("constraints"),
                        mission_pattern=str(pr.get("mission_pattern") or st.session_state.get("plan_mission_pattern", "lawnmower")),
                        max_flight_time_min=float(cur_d["max_flight_time_min"]) if (cur_d and cur_d.get("max_flight_time_min")) else None,
                    )
                st.rerun()

        bnd_pts = st.session_state.get("plan_boundary") or []
        rz_cnt = len(st.session_state.get("plan_restricted_zones") or [])
        st.caption(
            f"Boundary vertices: **{len(bnd_pts)}** · Restricted zones: **{rz_cnt}** · "
            "Use the map toolbar to draw the inspection boundary, add/edit/remove waypoints, add restricted zones, undo/redo, and save."
        )

    with col_panel:
        with st.container(border=True):
            st.markdown("**:material/tune: Survey setup & flight path**")
            drones = MDB.list_drones()
            drone_ids = [d["drone_id"] for d in drones]
            drone_labels = {d["drone_id"]: f"{d['name']} ({d['focal_length_mm']}mm)" for d in drones}
            cur_did = st.session_state.get("plan_drone_id", drone_ids[0] if drone_ids else "SCOUT_01")
            sel_drone = st.selectbox(
                "Drone & camera profile",
                options=drone_ids,
                index=drone_ids.index(cur_did) if cur_did in drone_ids else 0,
                format_func=lambda did: drone_labels.get(did, did),
                key="plan_drone_select",
            )
            if sel_drone != st.session_state.get("plan_drone_id"):
                st.session_state["plan_drone_id"] = sel_drone
                d_obj = next((d for d in drones if d["drone_id"] == sel_drone), None)
                if d_obj:
                    st.session_state["mc_focal_mm"] = float(d_obj["focal_length_mm"])
                    st.session_state["mc_sensor_w_mm"] = float(d_obj["sensor_width_mm"])
                    st.session_state["mc_sensor_h_mm"] = float(d_obj["sensor_height_mm"])
                    st.session_state["mc_gimbal_yaw_abs"] = bool(d_obj["gimbal_yaw_is_absolute"])
                st.rerun()

            sel_d_obj = next((d for d in drones if d["drone_id"] == sel_drone), None)
            if sel_d_obj:
                st.caption(
                    f"Protocol: `{sel_d_obj.get('protocol', 'mavlink_v2')}` · "
                    f"Native export: `{sel_d_obj.get('export_format', 'qgc_plan')}` · "
                    f"Sensor: `{sel_d_obj.get('sensor_width_mm')}×{sel_d_obj.get('sensor_height_mm')} mm` · "
                    f"Max endurance: **{sel_d_obj.get('max_flight_time_min', 25)} min** · "
                    f"RTK: **{'Yes' if sel_d_obj.get('has_rtk') else 'No'}**"
                )

            st.text_input("Mission name / ID", key="mc_mission_id", persist_state="session")

            pattern_labels = {
                "lawnmower": "Lawnmower",
                "stop_and_scan_grid": "Stop & scan (grid)",
                "stop_and_scan_targets": "Stop & scan (targets)",
            }
            raw_pattern = st.segmented_control(
                "Flight pattern",
                options=list(pattern_labels.keys()),
                format_func=lambda k: pattern_labels.get(k, k),
                key="plan_mission_pattern",
                persist_state="session",
            )
            active_pattern = str(raw_pattern or "lawnmower")

            if active_pattern in ("stop_and_scan_grid", "stop_and_scan_targets"):
                ss1, ss2, ss3 = st.columns([1.0, 1.25, 1.0])
                ss1.number_input(
                    "Hover dwell (s)",
                    min_value=0.5,
                    max_value=30.0,
                    step=0.5,
                    format="%.1f",
                    key="plan_hold_time_s",
                    persist_state="session",
                )
                cluster_labels = {
                    4: "2×2 panels (4)",
                    9: "3×3 panels (9)",
                    16: "4×4 panels (16)",
                    1: "Single panel (1)",
                }
                ss2.selectbox(
                    "Cluster size",
                    options=[4, 9, 16, 1],
                    format_func=lambda n: cluster_labels.get(int(n), f"{n} panels"),
                    key="plan_panels_per_stop",
                    persist_state="session",
                )
                ss3.number_input(
                    "Accept radius (m)",
                    min_value=0.1,
                    max_value=5.0,
                    step=0.1,
                    format="%.1f",
                    key="plan_accept_radius_m",
                    persist_state="session",
                )
                st.toggle(
                    "Point gimbal / yaw ROI at cluster centroid",
                    key="plan_enable_roi",
                    persist_state="session",
                    help="Emits MAV_CMD_DO_SET_ROI_LOCATION (195) per hover cluster and clears with ROI_NONE (197) before RTL.",
                )
                if active_pattern == "stop_and_scan_targets":
                    st.toggle(
                        "Flagged or defective panels only",
                        key="plan_defects_only",
                        persist_state="session",
                        help="Prioritize damaged, soiled, or operator-flagged panels inside AOI (falls back to all cataloged panels if none are flagged).",
                    )
            alt_mode = st.segmented_control(
                "Altitude mode", [MC.ALT_FIXED, MC.ALT_GSD], key="mc_alt_mode", persist_state="session"
            )
            if alt_mode == MC.ALT_GSD:
                st.number_input(
                    "Target ground sampling distance (cm/px)",
                    min_value=0.1,
                    max_value=25.0,
                    step=0.1,
                    format="%.2f",
                    key="mc_target_gsd_cm_px",
                    persist_state="session",
                )
            else:
                st.number_input(
                    "Flight altitude AGL (m)",
                    min_value=2.0,
                    max_value=300.0,
                    step=1.0,
                    format="%.1f",
                    key="mc_altitude_m",
                    persist_state="session",
                )

            sp1, sp2 = st.columns(2)
            sp1.number_input("Survey speed (m/s)", min_value=0.5, max_value=25.0, step=0.5, key="mc_speed_mps", persist_state="session")
            sp2.number_input("Route heading (°)", min_value=0.0, max_value=359.0, step=5.0, key="mc_grid_heading_deg", persist_state="session")
            ov1, ov2 = st.columns(2)
            ov1.slider("Forward overlap", 0.20, 0.95, step=0.05, key="mc_fwd_overlap", persist_state="session")
            ov2.slider("Side overlap", 0.20, 0.95, step=0.05, key="mc_side_overlap", persist_state="session")

            gen_clicked = st.button(
                "GENERATE FLIGHT PATH",
                type="primary",
                icon=":material/route:",
                width="stretch",
                disabled=len(bnd_pts) < 3,
                key="plan_generate_route_btn",
            )
            if len(bnd_pts) < 3:
                st.caption("Draw at least 3 boundary vertices on the map and click **Save boundary** to enable route generation.")

            if gen_clicked:
                cfg = MC.collect_user_config()
                mission_dict: Dict[str, Any] = dict(cfg["standalone_mission"])
                mission_dict["aoi"] = {
                    "target_lat": None,
                    "target_lon": None,
                    "area_width_m": None,
                    "area_length_m": None,
                    "grid_heading_deg": float(st.session_state.get("mc_grid_heading_deg", 0.0)),
                    "polygon": list(bnd_pts),
                }
                res = MPA.generate_route_from_constraints(
                    mission_dict,
                    restricted_zones=st.session_state.get("plan_restricted_zones", []),
                    mission_pattern=active_pattern,
                    hold_time_s=float(st.session_state.get("plan_hold_time_s", 3.0)),
                    accept_radius_m=float(st.session_state.get("plan_accept_radius_m", 0.5)),
                    panels_per_stop=int(st.session_state.get("plan_panels_per_stop", 4)),
                    enable_roi=bool(st.session_state.get("plan_enable_roi", False)),
                    defects_only=bool(st.session_state.get("plan_defects_only", True)),
                    max_flight_time_min=float(sel_d_obj["max_flight_time_min"])
                    if (sel_d_obj and sel_d_obj.get("max_flight_time_min"))
                    else None,
                )
                st.session_state["plan_result"] = res
                if res["ok"]:
                    st.session_state["planned_waypoints"] = res["waypoints"]
                    st.session_state["plan_sync_rev"] += 1
                    st.session_state["plan_wp_ver"] += 1
                    st.session_state["mc_aoi_mode"] = MC.AOI_POLYGON
                    st.session_state["mc_poly_seed"] = pd.DataFrame([{"latitude": p[0], "longitude": p[1]} for p in bnd_pts])
                    st.session_state["mc_poly_ver"] = int(st.session_state.get("mc_poly_ver", 0)) + 1
                    st.toast(f"Route generation completed ({len(res['waypoints'])} waypoints).")
                    st.rerun()

        # Live Weather & Pre-Flight Gate + 1-Click Live Ops Handoff
        plan_res = st.session_state.get("plan_result")
        planned_wps = st.session_state.get("planned_waypoints") or []
        with st.container(border=True):
            wx_hdr, wx_btn_col = st.columns([1.65, 1.0], vertical_alignment="center")
            wx_hdr.markdown("**:material/cloud: Live Weather & Pre-Flight Gate**")
            force_wx = wx_btn_col.button(
                "Refresh weather",
                icon=":material/refresh:",
                width="stretch",
                key="plan_weather_refresh_btn",
            )

            wx_lat = float(st.session_state.get("plan_center_lat", 2.3138))
            wx_lon = float(st.session_state.get("plan_center_lon", 102.3190))
            wx = _get_site_weather_safe(wx_lat, wx_lon, force_refresh=bool(force_wx))
            wx_status = str(wx.get("status") or "OFFLINE").upper()
            wx_color = _weather_status_color(wx_status)

            rz_ok_gate = True
            if isinstance(plan_res, Mapping) and isinstance(plan_res.get("restricted_check"), Mapping):
                rz_ok_gate = bool(plan_res["restricted_check"].get("ok", True))
            elif planned_wps and st.session_state.get("plan_restricted_zones"):
                rz_ok_gate = bool(
                    MPA.check_restricted_zones(
                        planned_wps, st.session_state.get("plan_restricted_zones", [])
                    ).get("ok", True)
                )

            live_snap = LLS.get_live_snapshot()
            pf = LLS.build_preflight_checklist(live_snap, wx, restricted_ok=rz_ok_gate)
            pf_overall = str(pf.get("overall") or "CAUTION").upper()
            pf_items = list(pf.get("items") or [])

            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"Weather: {wx_status}", icon=":material/air:", color=wx_color)
                st.badge(
                    f"Pre-flight: {pf_overall}",
                    icon=":material/checklist:",
                    color=_weather_status_color(pf_overall),
                )

            wind_v = wx.get("wind_speed_mps")
            gust_v = wx.get("wind_gust_mps")
            precip_v = wx.get("precipitation_mm")
            irr_v = wx.get("shortwave_radiation_wm2")

            wm1, wm2 = st.columns(2)
            wm1.metric("Wind speed", f"{float(wind_v):.1f} m/s" if wind_v is not None else "—")
            wm2.metric("Wind gusts", f"{float(gust_v):.1f} m/s" if gust_v is not None else "—")
            wm3, wm4 = st.columns(2)
            wm3.metric("Precipitation", f"{float(precip_v):.2f} mm" if precip_v is not None else "—")
            wm4.metric("Solar irradiance", f"{float(irr_v):.0f} W/m²" if irr_v is not None else "—")

            wx_reason = str(wx.get("reason") or "Weather telemetry unavailable (offline).")
            wx_src_tag = "cached" if wx.get("cached") else ("live" if wx.get("ok") else "offline")
            st.caption(f"{wx_reason} (`open-meteo`, {wx_src_tag})")

            pass_cnt = sum(1 for it in pf_items if str(it.get("status", "")).upper() == "PASS")
            with st.expander(
                f"Pre-flight checklist ({pass_cnt}/{len(pf_items)} pass)",
                icon=":material/fact_check:",
                expanded=False,
            ):
                for item in pf_items:
                    it_status = str(item.get("status") or "OFFLINE").upper()
                    it_color = _checklist_item_color(it_status)
                    st.markdown(
                        f"- **{item.get('name', 'Gate')}** :{it_color}-badge[{it_status}] — {item.get('detail', '')}"
                    )

            if st.button(
                "Launch in Live Drone Operations",
                type="primary",
                icon=":material/flight_takeoff:",
                width="stretch",
                disabled=not bool(planned_wps),
                key="plan_launch_live_ops_btn",
                help="Switch to Mission Control in Live Drone Telemetry mode with the generated waypoints ready.",
            ):
                st.session_state["_pending_nav_page"] = PAGE_CONTROL
                st.session_state["_pending_data_source_mode"] = MODE_LIVE_TELEMETRY
                st.rerun()

        # Route Summary & Mission Controls
        if plan_res is not None:
            with st.container(border=True):
                st.markdown("**:material/fact_check: Route summary (Module B validated)**")
                if not plan_res["ok"]:
                    for err in plan_res["errors"]:
                        st.error(f"`{err['code']}` — {err['message']}", title="Mission validation failed")
                else:
                    for w in plan_res.get("warnings", []):
                        st.warning(f"`{w['code']}` — {w['message']}", title="Survey advisory")

                    m = plan_res["metrics"]
                    render_mission_summary_grid(m)

                    st.caption(
                        f"GSD: **{m.get('gsd_cm_px')} cm/px** · Line spacing: **{m.get('line_spacing_m')} m** · "
                        f"Trigger: **{m.get('trigger_spacing_m')} m** · "
                        f"Overlap: **{int((m.get('forward_overlap') or 0) * 100)}% / {int((m.get('side_overlap') or 0) * 100)}%**"
                    )
                    if int(m.get("hover_stop_count") or 0) > 0 or m.get("battery_usage_pct") is not None:
                        batt_str = (
                            f" · Battery budget: **{m['battery_usage_pct']:.0f}%** of {m.get('max_flight_time_min', 0):.0f} min"
                            if m.get("battery_usage_pct") is not None
                            else ""
                        )
                        st.caption(
                            f"Pattern: **`{m.get('mission_pattern', 'lawnmower')}`** · "
                            f"Hover stops: **{m.get('hover_stop_count', 0)}** · "
                            f"Dwell + settle: **{fmt_duration(float(m.get('hover_dwell_total_s') or 0.0))}**"
                            f"{batt_str}"
                        )
                    if m.get("takeoff") and m.get("rth"):
                        st.caption(
                            f"Takeoff (H): `{m['takeoff'][0]:.6f}, {m['takeoff'][1]:.6f}` · "
                            f"RTH (L): `{m['rth'][0]:.6f}, {m['rth'][1]:.6f}`"
                        )

                    rz_ok = bool((plan_res.get("restricted_check") or {}).get("ok", True))
                    if not rz_ok:
                        st.error(
                            "Restricted-zone violation detected: edit waypoints or clear the conflicting zone before launching.",
                            title="Safety gate blocked",
                        )

                    st.space("small")
                    st.markdown("**:material/flight_takeoff: Mission controls**")

                    # Row 1: Validate / Preview / Save
                    mc1, mc2, mc3 = st.columns(3)
                    if mc1.button("Validate", icon=":material/verified:", width="stretch", key="plan_validate_btn"):
                        rz_chk = MPA.check_restricted_zones(
                            st.session_state.get("planned_waypoints", []),
                            st.session_state.get("plan_restricted_zones", []),
                        )
                        ev = rcp.evaluate_mission_plan(plan_res["mission"])
                        if ev["valid"] and rz_chk["ok"]:
                            st.success("Mission validation passed (AOI, survey constraints & restricted zones OK).")
                        else:
                            st.warning("Mission validation flagged issues — review boundary and restricted zones.")

                    if mc2.button("Preview", icon=":material/visibility:", width="stretch", key="plan_preview_btn"):
                        _mission_preview_dialog(
                            plan_res,
                            st.session_state["plan_site_name"],
                            st.session_state.get("plan_drone_id", "SCOUT_01"),
                        )

                    if mc3.button("Save mission", icon=":material/save:", width="stretch", key="plan_save_mission_btn"):
                        saved_path = MPA.save_mission_plan(
                            plan_res,
                            site_name=st.session_state["plan_site_name"],
                            drone_id=st.session_state.get("plan_drone_id", "SCOUT_01"),
                            restricted_zones=st.session_state.get("plan_restricted_zones", []),
                            status="READY" if rz_ok else "DRAFT",
                        )
                        st.success(f"Mission saved successfully ({saved_path.name}).")
                        st.toast("Mission saved to SQLite & Mission History.")

                    # Row 2: Start / Pause / Return to Home (with confirmation dialogs)
                    op1, op2, op3 = st.columns(3)
                    if op1.button(
                        "Start mission",
                        type="primary",
                        icon=":material/play_arrow:",
                        disabled=not rz_ok,
                        width="stretch",
                        key="plan_run_pipeline_btn",
                    ):
                        if st.session_state.get("pref_confirm_actions", True):
                            _confirm_mission_action_dialog("start", plan_res, on_real_updated)
                        else:
                            _execute_planned_pipeline(plan_res, on_real_updated)
                            st.rerun()

                    if op2.button("Pause", icon=":material/pause:", width="stretch", key="plan_pause_btn"):
                        _confirm_mission_action_dialog("pause", plan_res, on_real_updated)

                    if op3.button("Return to Home", icon=":material/home:", width="stretch", key="plan_rth_btn"):
                        _confirm_mission_action_dialog("rth", plan_res, on_real_updated)

                    # Module C — Opt-in 3D Reactive Obstacle Avoidance Preview
                    with st.expander("Module C: 3D Reactive Obstacle Avoidance Preview", icon=":material/alt_route:", expanded=False):
                        rz_list = st.session_state.get("plan_restricted_zones", [])
                        inv_demo = st.checkbox(
                            "Demo mode: also treat detected inventory polygons as vertical obstacles",
                            value=False,
                            help="By default, avoidance routes around drawn restricted no-fly zones only (solar panels are flown over).",
                            key="plan_avoidance_inv_demo",
                        )
                        if st.button(
                            "Run 3D Avoidance Preview",
                            icon=":material/route:",
                            width="stretch",
                            key="plan_run_avoidance_btn",
                        ):
                            sim_res = MPA.run_avoidance_preview(
                                plan_res["mission"],
                                st.session_state.get("planned_waypoints", plan_res["waypoints"]),
                                restricted_zones=rz_list,
                                include_inventory_demo=inv_demo,
                                export_outputs=True,
                            )
                            st.session_state["plan_avoidance_sim"] = sim_res
                            if sim_res.get("ok"):
                                st.toast(
                                    f"3D avoidance preview complete: {len(sim_res.get('detour_history', []))} detour(s), "
                                    f"{len(sim_res.get('telemetry_rows', []))} steps."
                                )
                            else:
                                st.warning(f"3D avoidance preview did not complete: {sim_res.get('error', 'unknown')}")

                        sim_prev = st.session_state.get("plan_avoidance_sim")
                        if isinstance(sim_prev, dict) and sim_prev.get("ok"):
                            st.caption(
                                f"Obstacles evaluated: **{sim_prev.get('obstacle_count', 0)}** · "
                                f"Detours triggered: **{len(sim_prev.get('detour_history', []))}** · "
                                f"Bypass points: **{len(sim_prev.get('detour_waypoints_ll', []))}** · "
                                f"Sim steps: **{len(sim_prev.get('telemetry_rows', []))}** · "
                                f"Altitude: **{sim_prev.get('resolved_altitude_m', 0):.1f} m AGL**"
                            )
                            st.caption("Simulated telemetry saved to `outputs/sim_3d_telemetry_per_frame.csv` — toggle it in **Mission History → Module C**.")

                    if not drone_connected:
                        st.caption(
                            "Autopilot status: **Disconnected** — Start runs Module A → B pipeline; "
                            "export `.plan`/`.kmz`/`.kml`/`.csv` below or connect a live link in **Settings → Drone Configuration**."
                        )
                    else:
                        live_armed_plan = bool(st.session_state.get("_ctx_live_commands_armed", False))
                        if st.button(
                            "Upload Waypoints to Live Drone (MAVLink)",
                            icon=":material/cloud_upload:",
                            disabled=not (rz_ok and live_armed_plan and bool(st.session_state.get("planned_waypoints"))),
                            width="stretch",
                            help="Requires safe restricted-zone check, live heartbeat, AND Safety Override armed in Settings.",
                            key="plan_upload_live_mavlink_btn",
                        ):
                            up_ok, up_msg = LLS.upload_live_mission(st.session_state.get("planned_waypoints", []))
                            (st.success if up_ok else st.error)(up_msg)

                    # Export buttons — Universal multi-vendor mission formats
                    mid_str = str(plan_res["mission"]["mission_id"])
                    wps_export = st.session_state.get("planned_waypoints", [])
                    spd_export = float(st.session_state.get("mc_speed_mps", 3.0))
                    rz_export = st.session_state.get("plan_restricted_zones", [])
                    qgc = MPA.export_qgc_plan(
                        mid_str,
                        wps_export,
                        speed_mps=spd_export,
                        restricted_zones=rz_export,
                    )
                    dji_kmz = MPA.export_dji_wpml_kmz(
                        mid_str,
                        wps_export,
                        speed_mps=spd_export,
                        drone_model="M3E",
                    )
                    kml_txt = MPA.export_kml_plan(mid_str, wps_export, restricted_zones=rz_export)
                    csv_txt = MPA.export_waypoint_csv(wps_export, speed_mps=spd_export)

                    ex1, ex2, ex3 = st.columns(3)
                    ex1.download_button(
                        "QGC .plan",
                        icon=":material/download:",
                        data=json.dumps(qgc, indent=2).encode("utf-8"),
                        file_name=f"{mid_str}.plan",
                        mime="application/json",
                        width="stretch",
                        key="plan_dl_qgc_btn",
                    )
                    ex2.download_button(
                        "DJI .kmz",
                        icon=":material/flight:",
                        data=dji_kmz,
                        file_name=f"{mid_str}_dji_wpml.kmz",
                        mime="application/vnd.google-earth.kmz",
                        width="stretch",
                        key="plan_dl_dji_kmz_btn",
                    )
                    ex3.download_button(
                        "Autel / GIS .kml",
                        icon=":material/map:",
                        data=kml_txt.encode("utf-8"),
                        file_name=f"{mid_str}.kml",
                        mime="application/vnd.google-earth.kml+xml",
                        width="stretch",
                        key="plan_dl_kml_btn",
                    )

                    ex4, ex5, ex6 = st.columns(3)
                    ex4.download_button(
                        "Waypoints .csv",
                        icon=":material/table_view:",
                        data=csv_txt.encode("utf-8"),
                        file_name=f"{mid_str}_waypoints.csv",
                        mime="text/csv",
                        width="stretch",
                        key="plan_dl_csv_btn",
                    )
                    ex5.download_button(
                        "mission.json",
                        icon=":material/description:",
                        data=json.dumps(plan_res["mission"], indent=2).encode("utf-8"),
                        file_name="mission_target.json",
                        mime="application/json",
                        width="stretch",
                        key="plan_dl_mission_btn",
                    )
                    ex6.download_button(
                        "constraints",
                        icon=":material/tune:",
                        data=json.dumps(plan_res["constraints"], indent=2).encode("utf-8"),
                        file_name="module_b_mission_constraints.json",
                        mime="application/json",
                        width="stretch",
                        key="plan_dl_constraints_btn",
                    )

    # ----------------------------------------------------------------------- #
    # Editable Waypoint Table (lazy-rendered when collapsed)
    # ----------------------------------------------------------------------- #
    wps = st.session_state.get("planned_waypoints") or []
    exp_wp = st.expander(
        f"Edit flight path waypoints ({len(wps)} waypoints)",
        expanded=bool(wps),
        icon=":material/alt_route:",
        on_change="rerun",
    )
    if exp_wp.open:
        with exp_wp:
            if not wps:
                st.caption("Generate a flight path above or click **Add waypoint** on the map to build waypoints.")
            else:
                wp_df = pd.DataFrame(
                    [
                        {
                            "wp_index": i + 1,
                            "lat": float(w["lat"]),
                            "lon": float(w["lon"]),
                            "altitude_m": float(w.get("altitude_m", 25.0)),
                            "hold_time_s": float(w.get("hold_time_s", 0.0) or 0.0),
                            "action": str(w.get("action", "WAYPOINT")),
                        }
                        for i, w in enumerate(wps)
                    ]
                )
                edited_wps = st.data_editor(
                    wp_df,
                    key=f"plan_wp_editor_{st.session_state.get('plan_wp_ver', 0)}",
                    num_rows="dynamic",
                    hide_index=True,
                    column_config={
                        "wp_index": st.column_config.NumberColumn("WP #", disabled=True),
                        "lat": st.column_config.NumberColumn("Latitude (°)", min_value=-90.0, max_value=90.0, format="%.7f", required=True),
                        "lon": st.column_config.NumberColumn("Longitude (°)", min_value=-180.0, max_value=180.0, format="%.7f", required=True),
                        "altitude_m": st.column_config.NumberColumn("Altitude AGL (m)", min_value=2.0, max_value=300.0, format="%.1f", required=True),
                        "hold_time_s": st.column_config.NumberColumn("Hold (s)", min_value=0.0, max_value=120.0, format="%.1f", required=False),
                        "action": st.column_config.SelectboxColumn("Action", options=["TAKEOFF", "WAYPOINT", "HOVER_SCAN", "RTH_LAND"]),
                    },
                    alt="Editable flight path waypoints with latitude, longitude, altitude, hover dwell seconds, and action",
                )
                if st.button("Apply waypoint changes to map & summary", icon=":material/check:", key="plan_apply_wp_btn"):
                    clean_wps = []
                    for idx, r in enumerate(edited_wps.itertuples()):
                        if pd.notna(r.lat) and pd.notna(r.lon):
                            prev_w = wps[idx] if idx < len(wps) else {}
                            act_str = str(r.action or "WAYPOINT")
                            hold_v = round(float(r.hold_time_s if pd.notna(r.hold_time_s) else 0.0), 2)
                            entry: Dict[str, Any] = {
                                "wp_index": len(clean_wps) + 1,
                                "lat": round(float(r.lat), 7),
                                "lon": round(float(r.lon), 7),
                                "altitude_m": round(float(r.altitude_m if pd.notna(r.altitude_m) else 25.0), 2),
                                "action": act_str,
                            }
                            if hold_v > 0.0 or act_str == "HOVER_SCAN" or "hold_time_s" in prev_w:
                                entry["hold_time_s"] = hold_v
                                entry["accept_radius_m"] = float(
                                    prev_w.get("accept_radius_m", st.session_state.get("plan_accept_radius_m", 0.5))
                                )
                                entry["camera_mode"] = "NADIR" if act_str == "HOVER_SCAN" else str(prev_w.get("camera_mode", "FRONT"))
                            if prev_w.get("roi_lat") is not None and prev_w.get("roi_lon") is not None:
                                entry["roi_lat"] = entry["lat"]
                                entry["roi_lon"] = entry["lon"]
                                entry["roi_alt_m"] = float(prev_w.get("roi_alt_m", 0.0))
                            elif act_str == "HOVER_SCAN" and st.session_state.get("plan_enable_roi"):
                                entry["roi_lat"] = entry["lat"]
                                entry["roi_lon"] = entry["lon"]
                                entry["roi_alt_m"] = 0.0
                            clean_wps.append(entry)
                    st.session_state["planned_waypoints"] = clean_wps
                    st.session_state["plan_sync_rev"] += 1
                    st.session_state["plan_wp_ver"] += 1
                    pr = st.session_state.get("plan_result")
                    if pr and pr.get("ok"):
                        pr["waypoints"] = clean_wps
                        pr["restricted_check"] = MPA.check_restricted_zones(
                            clean_wps, st.session_state.get("plan_restricted_zones", [])
                        )
                        cur_d = next((d for d in MDB.list_drones() if d["drone_id"] == st.session_state.get("plan_drone_id")), None)
                        pr["metrics"] = MPA.compute_waypoint_metrics(
                            clean_wps,
                            aoi_area_m2=float((pr.get("constraints") or {}).get("aoi", {}).get("area_m2", 0.0)),
                            speed_mps=float(st.session_state.get("mc_speed_mps", 3.0)),
                            constraints=pr.get("constraints"),
                            mission_pattern=str(pr.get("mission_pattern") or st.session_state.get("plan_mission_pattern", "lawnmower")),
                            max_flight_time_min=float(cur_d["max_flight_time_min"]) if (cur_d and cur_d.get("max_flight_time_min")) else None,
                        )
                    st.toast("Waypoints updated.")
                    st.rerun()
