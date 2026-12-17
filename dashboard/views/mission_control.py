"""Page 1: Mission Control — Tactical 3D UAV HUD & Classic 2D operations dashboard."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import live_link_service as LLS
import mission_db as MDB
import tactical_hud_component as THUD
from views.design_system import active_theme_type
from views.helpers import build_map_targets, compute_ground_speed, condition_label, fmt_duration, is_defect_class
from views.state_manager import build_hud_payload, decimate_coord_path
from views.ui_components import render_alerts_panel, render_kpi_strip, status_badge_color


def _extract_trigger(comp_state: Any, field: str) -> Any:
    """Safely read a CCv2 trigger field from a BidiComponentResult or dict."""
    if comp_state is None:
        return None
    if isinstance(comp_state, Mapping):
        return comp_state.get(field)
    return getattr(comp_state, field, None)


def _dedupe_ts(state_key: str, ev: Any) -> bool:
    """Return True if trigger event has a new timestamp (or no ts); record ts to prevent duplicate runs."""
    if not isinstance(ev, Mapping):
        return False
    ts = ev.get("ts")
    if ts is not None:
        if st.session_state.get(state_key) == ts:
            return False
        st.session_state[state_key] = ts
    return True


def handle_hud_target_select(ev: Any) -> bool:
    """Handle panel/target click from Tactical 3D HUD (deduplicated by timestamp)."""
    if not _dedupe_ts("_last_hud_target_select_ts", ev):
        return False
    cid = ev.get("catalog_id")
    if cid is not None:
        st.session_state["mc_selected_catalog_id"] = cid
        return True
    return False


def handle_hud_frame_jump(ev: Any, *, min_frame: int, max_frame: int) -> bool:
    """Handle waypoint rail / beacon click from Tactical 3D HUD (clamped & pauses playback)."""
    if not _dedupe_ts("_last_hud_frame_jump_ts", ev):
        return False
    raw_idx = ev.get("frame_index")
    if raw_idx is None:
        return False
    try:
        target = int(round(float(raw_idx)))
    except Exception:
        return False
    clamped = max(int(min_frame), min(int(max_frame), target))
    st.session_state["frame_slider"] = clamped
    st.session_state["playing"] = False
    return True


def handle_hud_play_toggle(ev: Any, on_toggle_play: Callable[[], None]) -> bool:
    """Handle HUD play/pause icon button (deduplicated by timestamp)."""
    if not _dedupe_ts("_last_hud_play_toggle_ts", ev):
        return False
    on_toggle_play()
    return True


def handle_hud_theme_change(ev: Any) -> bool:
    """Handle HUD-only Dark/Light theme toggle (never mutates whole-app theme)."""
    if not _dedupe_ts("_last_hud_theme_change_ts", ev):
        return False
    theme = str(ev.get("theme", "")).strip().lower()
    if theme in ("dark", "light"):
        st.session_state["hud_theme"] = theme
        return True
    return False


def _render_transport_bar(
    *,
    mode: str,
    min_frame: int,
    max_frame: int,
    playing: bool,
    frames_with_imagery: Sequence[int],
    on_go: Callable[..., None],
    on_toggle_play: Callable[[], None],
    on_next_image: Callable[[], None],
    on_rerun_pipeline: Callable[[], None],
) -> None:
    """Shared replay transport bar with preserved widget keys across HUD and Classic modes."""
    with st.container(border=True):
        t1, t2, t3, t4, t5, t6 = st.columns([0.55, 0.55, 0.75, 0.55, 2.3, 1.3], vertical_alignment="center")
        t1.button(
            "",
            icon=":material/first_page:",
            help="Reset to start",
            on_click=on_go,
            kwargs={"to": min_frame},
            width="stretch",
            key="ctrl_first",
        )
        t2.button(
            "",
            icon=":material/chevron_left:",
            help="Previous frame",
            on_click=on_go,
            kwargs={"delta": -1},
            width="stretch",
            key="ctrl_prev",
        )
        t3.button(
            "Pause" if playing else "Play",
            icon=":material/pause:" if playing else ":material/play_arrow:",
            help="Play / Pause mission replay",
            on_click=on_toggle_play,
            width="stretch",
            type="primary",
            key="ctrl_play",
        )
        t4.button(
            "",
            icon=":material/chevron_right:",
            help="Next frame",
            on_click=on_go,
            kwargs={"delta": 1},
            width="stretch",
            key="ctrl_next",
        )
        with t5:
            if max_frame > min_frame:
                st.slider(
                    "Mission frame",
                    min_value=min_frame,
                    max_value=max_frame,
                    key="frame_slider",
                    label_visibility="collapsed",
                )
            else:
                st.caption(f"Single frame loaded (frame {min_frame})")
        img_preview = (
            f"{list(frames_with_imagery)}"
            if len(frames_with_imagery) <= 10
            else f"{len(frames_with_imagery)} frames: {list(frames_with_imagery[:6])}…"
        )
        t6.button(
            "Next imagery",
            icon=":material/photo_library:",
            on_click=on_next_image,
            width="stretch",
            help=f"Jump to next frame with Module A imagery ({img_preview})",
            key="ctrl_next_img",
        )

        sub_l, sub_r = st.columns([1.8, 1.2], vertical_alignment="center")
        with sub_l:
            st.slider(
                "Replay step interval (seconds / frame)",
                0.2,
                2.0,
                step=0.1,
                key="playback_delay",
            )
        with sub_r:
            if mode == "Real pipeline output":
                st.button(
                    "Re-run Module A → B",
                    icon=":material/refresh:",
                    on_click=on_rerun_pipeline,
                    width="stretch",
                    key="ctrl_rerun_ab",
                )


def _render_target_inspector(
    cat_df: pd.DataFrame,
    on_open_finding: Callable[[Any], None],
    *,
    show_empty_hint: bool = False,
) -> None:
    """Selected solar panel inspector card (rendered when a panel is clicked on the map/HUD)."""
    sel_id = st.session_state.get("mc_selected_catalog_id")
    if sel_id is not None and not cat_df.empty:
        matches = cat_df[cat_df["Catalog_ID"].astype(str) == str(sel_id)]
        if not matches.empty:
            tr = matches.iloc[0].to_dict()
            cond = condition_label(tr)
            badge_col = "red" if cond == "Damaged" else ("orange" if cond == "Dirty or soiled" else "green")
            dec = int(st.session_state.get("pref_coord_decimals", 6))
            with st.container(border=True):
                h1, h2 = st.columns([2.2, 1], vertical_alignment="center")
                h1.markdown(
                    f"**Selected target #{tr['Catalog_ID']}** :{badge_col}-badge[{cond}] · "
                    f"Verification: `{tr.get('Verification_State', 'N/A')}`"
                )
                h2.button(
                    "Inspect in Findings",
                    icon=":material/open_in_new:",
                    width="stretch",
                    on_click=on_open_finding,
                    args=(tr["Catalog_ID"],),
                    key="mc_jump_finding_btn",
                )
                i1, i2, i3, i4 = st.columns(4)
                i1.metric(
                    "Coordinates",
                    f"{float(tr['Estimated_Latitude']):.{min(dec, 5)}f}, {float(tr['Estimated_Longitude']):.{min(dec, 5)}f}",
                )
                conf_v = pd.to_numeric(tr.get("Confidence"), errors="coerce")
                i2.metric("Confidence", f"{float(conf_v) * 100:.0f}%" if pd.notna(conf_v) else "Not available")
                w_m = pd.to_numeric(tr.get("Width_m"), errors="coerce")
                l_m = pd.to_numeric(tr.get("Length_m"), errors="coerce")
                i3.metric(
                    "Dimensions",
                    f"{float(w_m):.2f} × {float(l_m):.2f} m" if (pd.notna(w_m) and pd.notna(l_m)) else "Not available",
                )
                sig_v = pd.to_numeric(tr.get("Position_Sigma_cm"), errors="coerce")
                i4.metric("1σ uncertainty", f"±{float(sig_v):.1f} cm" if pd.notna(sig_v) else "Not available")
            return

    if show_empty_hint:
        with st.container(border=True):
            st.markdown("**:material/ads_click: Selected Target Inspector**")
            st.caption(
                "Click any geolocated solar panel footprint or marker on the 3D HUD to inspect its Module B "
                "coordinates, dimensions, confidence, and 1σ position uncertainty — or jump straight to Inspection Findings."
            )


def _render_hardware_controls(drone_connected: bool) -> None:
    """Lazy-expanded Module C hardware flight controls (double-gated: heartbeat + safety override)."""
    live_armed = bool(st.session_state.get("_ctx_live_commands_armed", False))
    can_cmd = bool(drone_connected and live_armed)
    exp_fc = st.expander(
        "Hardware flight controls (Module C)",
        expanded=False,
        icon=":material/flight:",
        on_change="rerun",
    )
    if exp_fc.open:
        with exp_fc:
            if not drone_connected:
                st.info(
                    "No live drone autopilot is connected. Connect in **Settings → Drone Configuration** "
                    "to stream live telemetry or unlock hardware controls.",
                    icon=":material/info:",
                )
            elif not live_armed:
                st.warning(
                    "Live telemetry connected in **read-only mode**. Enable **Live Flight Commands (Safety Override)** "
                    "in **Settings → Drone Configuration** to unlock Pause / RTH.",
                    icon=":material/lock:",
                )
            else:
                st.success(
                    "Live hardware link connected and flight commands ARMED. Commands transmit immediately to autopilot.",
                    icon=":material/verified:",
                )

            fc1, fc2 = st.columns(2)
            if fc1.button(
                "Return to Home",
                icon=":material/home:",
                disabled=not can_cmd,
                width="stretch",
                help="Requires live heartbeat AND Safety Override armed in Settings",
                key="ctrl_rth_live_btn",
            ):
                ok, msg = LLS.send_live_rth()
                (st.success if ok else st.error)(msg)
            if fc2.button(
                "Pause / Hold",
                icon=":material/pause_circle:",
                disabled=not can_cmd,
                width="stretch",
                help="Requires live heartbeat AND Safety Override armed in Settings",
                key="ctrl_pause_live_btn",
            ):
                ok, msg = LLS.send_live_pause()
                (st.success if ok else st.error)(msg)


def render_mission_control_page(
    *,
    mode: str,
    source_badge: str,
    source_color: str,
    source_label: str,
    real: bool,
    tel_df: pd.DataFrame,
    det_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    geo_state: Optional[Mapping[str, Any]],
    view_frame: int,
    min_frame: int,
    max_frame: int,
    current_tel: pd.Series,
    row_pos: int,
    t_now: float,
    t_end: float,
    progress_pct: float,
    playing: bool,
    frames_with_imagery: Sequence[int],
    on_go: Callable[..., None],
    on_toggle_play: Callable[[], None],
    on_next_image: Callable[[], None],
    on_rerun_pipeline: Callable[[], None],
    on_open_finding: Callable[[Any], None],
    mission: Optional[Mapping[str, Any]] = None,
    site_name: str = "",
) -> None:
    _ = det_df
    mission_id = str((geo_state or {}).get("mission_id") or st.session_state.get("mc_mission_id", "REAL_001"))
    drone_connected = bool(st.session_state.get("_ctx_drone_connected", False))
    route_dist = st.session_state.get("_ctx_route_distances") or {"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0}
    alerts = st.session_state.get("_ctx_alerts") or []
    last_updated = str(st.session_state.get("_ctx_last_updated") or "Not available")

    state_word = "Playing" if playing else ("Completed" if view_frame >= max_frame and max_frame > min_frame else "Paused")
    speed_mps = compute_ground_speed(tel_df, row_pos)
    visible_cat = (
        cat_df[pd.to_numeric(cat_df["First_Frame"], errors="coerce") <= view_frame]
        if (real and not cat_df.empty and "First_Frame" in cat_df.columns)
        else cat_df
    )
    defect_cnt = (
        int(sum(is_defect_class(r.get("Class_Name"), r.get("Panel_Condition")) for r in visible_cat.to_dict("records")))
        if not visible_cat.empty
        else 0
    )

    # Seed Mission Control view mode from Settings default (defaults to Tactical 3D HUD)
    if "mc_view_mode" not in st.session_state:
        st.session_state["mc_view_mode"] = str(st.session_state.get("hud_view_mode", "Tactical 3D HUD"))

    # Top Workspace Toolbar: View Switcher + Map Filter Controls
    with st.container(horizontal=True, vertical_alignment="center"):
        view_mode = st.segmented_control(
            "Mission Control view",
            ["Tactical 3D HUD", "Classic 2D Operations"],
            required=True,
            key="mc_view_mode",
            label_visibility="collapsed",
        )
        target_filter = st.segmented_control(
            "Map targets",
            ["All targets", "Defects & soiled only", "Normal panels only"],
            default="All targets",
            required=True,
            key="mc_map_target_filter",
            label_visibility="collapsed",
        )
        follow_drone = st.toggle("Center on drone", value=False, key="mc_follow_drone")
        show_coverage = st.toggle(
            "Coverage",
            value=bool(st.session_state.get("map_show_coverage", True)),
            key="mc_show_coverage",
        )
        show_planned = st.toggle(
            "Planned route",
            value=bool(st.session_state.get("planned_waypoints")),
            key="mc_show_planned_overlay",
        )

    # Shared geospatial slices (exact Module B / telemetry coordinates)
    show_aoi = bool(st.session_state.get("map_show_aoi", True))
    show_rz = bool(st.session_state.get("map_show_restricted", True))
    aoi_poly = (((geo_state or {}).get("aoi") or {}).get("polygon_latlon") or []) if show_aoi else []
    rz_list = st.session_state.get("plan_restricted_zones", []) if show_rz else []
    targets = build_map_targets(cat_df, polygons, frame_idx=view_frame, real=real, target_filter=target_filter)
    planned_wps = st.session_state.get("planned_waypoints", []) if show_planned else []
    default_zoom = int(st.session_state.get("map_default_zoom", 19))
    default_layer = str(st.session_state.get("map_default_layer", "satellite"))

    # ----------------------------------------------------------------------- #
    # MODE A: TACTICAL 3D HUD (Default — KPI strip hidden since HUD displays telemetry)
    # ----------------------------------------------------------------------- #
    if view_mode == "Tactical 3D HUD":
        hud_key = "mission_control_hud"
        hud_payload = build_hud_payload(
            mode=mode,
            tel_df=tel_df,
            current_tel=current_tel,
            row_pos=row_pos,
            view_frame=view_frame,
            min_frame=min_frame,
            max_frame=max_frame,
            t_now=t_now,
            t_end=t_end,
            progress_pct=progress_pct,
            playing=playing,
            drone_connected=drone_connected,
            route_dist=route_dist,
            targets=targets,
            defect_cnt=defect_cnt,
            selected_target_id=st.session_state.get("mc_selected_catalog_id"),
            aoi_poly_latlon=aoi_poly,
            restricted_zones_latlon=rz_list,
            planned_waypoints=planned_wps,
            aircraft_id=str(st.session_state.get("plan_drone_id", "SCOUT_01")),
            hud_theme=str(st.session_state.get("hud_theme", "light")),
            view3d=bool(st.session_state.get("hud_3d_enabled", True)),
            exaggeration=float(st.session_state.get("hud_terrain_exaggeration", 1.3)),
            default_layer=default_layer,
            default_zoom=default_zoom,
            follow_drone=follow_drone or bool((st.session_state.get("_ctx_live_snapshot") or {}).get("has_gps_fix")),
            source_badge=source_badge,
            live_snapshot=st.session_state.get("_ctx_live_snapshot"),
        )

        def _cb_target_select() -> None:
            handle_hud_target_select(_extract_trigger(st.session_state.get(hud_key), "target_select"))

        def _cb_frame_jump() -> None:
            handle_hud_frame_jump(
                _extract_trigger(st.session_state.get(hud_key), "frame_jump"),
                min_frame=min_frame,
                max_frame=max_frame,
            )

        def _cb_play_toggle() -> None:
            handle_hud_play_toggle(_extract_trigger(st.session_state.get(hud_key), "play_toggle"), on_toggle_play)

        def _cb_hud_theme_change() -> None:
            handle_hud_theme_change(_extract_trigger(st.session_state.get(hud_key), "hud_theme_change"))

        hud_res = THUD.render_tactical_hud(
            payload=hud_payload,
            height=760,
            key=hud_key,
            on_target_select_change=_cb_target_select,
            on_frame_jump_change=_cb_frame_jump,
            on_play_toggle_change=_cb_play_toggle,
            on_hud_theme_change_change=_cb_hud_theme_change,
        )
        # Safe inline guard for target selection (deduplicated by ts)
        if hud_res is not None:
            handle_hud_target_select(_extract_trigger(hud_res, "target_select"))

        st.caption(
            f"Source: {source_label} · 3D Tactical HUD renders exact Module B geospatial coordinates over "
            f"Esri World Imagery + AWS Terrarium DEM · Updated `{last_updated}`"
        )

        # Replay Transport Bar directly beneath the 3D HUD (all widget keys preserved)
        _render_transport_bar(
            mode=mode,
            min_frame=min_frame,
            max_frame=max_frame,
            playing=playing,
            frames_with_imagery=frames_with_imagery,
            on_go=on_go,
            on_toggle_play=on_toggle_play,
            on_next_image=on_next_image,
            on_rerun_pipeline=on_rerun_pipeline,
        )

        # Clean 2-column operational detail row below the transport bar
        det_col, alert_col = st.columns([1.25, 1.0], gap="medium")
        with det_col:
            _render_target_inspector(cat_df, on_open_finding, show_empty_hint=True)
            _render_hardware_controls(drone_connected)
        with alert_col:
            render_alerts_panel(alerts, max_items=5, key_prefix="mc_alerts")
        return

    # ----------------------------------------------------------------------- #
    # MODE B: CLASSIC 2D OPERATIONS (Full KPI strip + Leaflet Map + Side Panels)
    # ----------------------------------------------------------------------- #
    render_kpi_strip(
        [
            {
                "label": "Drone connection",
                "value": "Connected" if drone_connected else "Disconnected",
                "delta": "Live MAVLink" if drone_connected else "Ground-station replay",
                "delta_color": "normal" if drone_connected else "off",
                "help": "Hardware autopilot link reported by health_service.py.",
            },
            {
                "label": "Battery level",
                "value": "Not available",
                "delta": "No SoC channel",
                "delta_color": "off",
                "help": "Recorded telemetry logs pose and gimbal angles without battery voltage/SoC.",
            },
            {
                "label": "Mission progress",
                "value": f"{progress_pct:.0f}%",
                "delta": f"Frame {view_frame} / {max_frame}",
                "delta_color": "off",
                "help": "Percentage of recorded telemetry frames inspected so far.",
            },
            {
                "label": "Current flight status",
                "value": state_word,
                "delta": source_badge,
                "delta_color": "off",
                "help": f"Active stream: {source_label}",
            },
            {
                "label": "Detected targets",
                "value": f"{len(visible_cat)}",
                "delta": "Module A → B catalog",
                "delta_color": "off",
                "help": "Unique deduplicated solar panels & targets detected up to the current frame.",
            },
            {
                "label": "Potential anomalies",
                "value": f"{defect_cnt}",
                "delta": "RGB review needed" if defect_cnt > 0 else "None flagged",
                "delta_color": "inverse" if defect_cnt > 0 else "off",
                "help": "Damaged or soiled candidates flagged by Module A RGB classification.",
            },
        ],
        columns=6,
    )

    st.space("small")

    col_map, col_side = st.columns([2.35, 1.0], gap="medium")

    with col_map:
        completed_sub = tel_df[tel_df["Frame_Index"] <= view_frame]
        remaining_sub = tel_df[tel_df["Frame_Index"] >= view_frame]
        completed_path = decimate_coord_path(
            [[float(r.Telemetry_Lat), float(r.Telemetry_Lon)] for r in completed_sub.itertuples()],
            max_pts=600,
        )
        remaining_path = decimate_coord_path(
            [[float(r.Telemetry_Lat), float(r.Telemetry_Lon)] for r in remaining_sub.itertuples()],
            max_pts=600,
        )

        drone_info = {
            "lat": float(current_tel["Telemetry_Lat"]),
            "lon": float(current_tel["Telemetry_Lon"]),
            "alt": float(current_tel["Telemetry_Alt_AGL_m"]),
            "yaw": float(current_tel["Drone_Yaw_deg"]),
        }

        cov_polys = AS.compute_coverage_footprints(completed_sub, mission, max_polys=60) if (show_coverage and real) else []
        asset_blocks = MDB.list_asset_blocks(site_name=site_name or None) if st.session_state.get("map_show_blocks", True) else []

        map_res = GMAP.render_geographical_map(
            mode="monitor",
            height=560,
            center_lat=drone_info["lat"],
            center_lon=drone_info["lon"],
            zoom=default_zoom,
            drone=drone_info,
            completed_path=completed_path,
            remaining_path=remaining_path,
            aoi_polygon=aoi_poly,
            restricted_zones=rz_list,
            coverage_polygons=cov_polys,
            asset_blocks=asset_blocks,
            waypoints=planned_wps,
            targets=targets,
            selected_target_id=st.session_state.get("mc_selected_catalog_id"),
            follow_drone=follow_drone,
            theme_type=active_theme_type(),
            default_layer=default_layer,
            key="mission_control_map",
        )
        if map_res and getattr(map_res, "target_select", None):
            sel_ev = map_res.target_select
            if isinstance(sel_ev, Mapping) and sel_ev.get("catalog_id") is not None:
                st.session_state["mc_selected_catalog_id"] = sel_ev["catalog_id"]

        st.caption(
            f"Source: {source_label} · Plotted directly from Module B geospatial output (no frontend reprojection). "
            "Click any panel footprint or marker to inspect details."
        )

        _render_transport_bar(
            mode=mode,
            min_frame=min_frame,
            max_frame=max_frame,
            playing=playing,
            frames_with_imagery=frames_with_imagery,
            on_go=on_go,
            on_toggle_play=on_toggle_play,
            on_next_image=on_next_image,
            on_rerun_pipeline=on_rerun_pipeline,
        )

        _render_target_inspector(cat_df, on_open_finding, show_empty_hint=False)

    with col_side:
        # 1. Drone Telemetry Panel
        with st.container(border=True):
            st.markdown("**:material/sensors: Drone telemetry**")
            live_snap = st.session_state.get("_ctx_live_snapshot") or {}
            live_tel = (live_snap.get("telemetry") or {}) if live_snap.get("connected") else {}
            if live_snap.get("connected"):
                sats = live_tel.get("satellites_visible")
                fix = live_tel.get("gps_fix_type")
                if live_snap.get("has_gps_fix"):
                    fix_lbl = "RTK Fixed" if fix == 6 else ("RTK Float" if fix == 5 else "3D GPS Fix")
                    gps_quality = f"{fix_lbl} ({sats} sats)" if sats is not None else fix_lbl
                else:
                    gps_quality = f"Waiting GPS ({sats or 0} sats)"
                flight_mode = f"LIVE: {live_tel.get('flight_mode', 'CONNECTED')}"
                batt_val = (
                    f"{float(live_tel['battery_pct']):.0f}%"
                    if live_tel.get("battery_pct") is not None
                    else "Not reported"
                )
            else:
                gps_quality = "Recorded WGS84" if real else "Simulated WGS84"
                flight_mode = (
                    "Recorded Survey Replay"
                    if (real and mode == "Real pipeline output")
                    else ("Live Image Inference" if real else "Simulated CSV Replay")
                )
                batt_val = "Not available"
            with st.grid(2, gap="small"):
                st.metric("Altitude AGL", f"{float(current_tel['Telemetry_Alt_AGL_m']):.1f} m", border=True)
                st.metric("Ground speed", f"{speed_mps:.1f} m/s", border=True)
                st.metric("Heading (yaw)", f"{float(current_tel['Drone_Yaw_deg']):.0f}°", border=True)
                st.metric("Battery", batt_val, border=True)
                st.metric("GPS quality", gps_quality, border=True)
                st.metric("Gimbal pitch", f"{float(current_tel['Gimbal_Pitch_deg']):.0f}°", border=True)

            st.caption(
                f"Flight mode: **{flight_mode}**  \n"
                f"Current waypoint / frame: **Frame {view_frame} of {max_frame}**  \n"
                f"Last telemetry timestamp: `t = {t_now:.1f}s` · Updated `{last_updated}`"
            )

        # 2. Mission Progress Panel
        with st.container(border=True):
            m_badge_col = status_badge_color(state_word)
            st.markdown(f"**:material/route: Mission progress**  :{m_badge_col}-badge[{state_word}]")
            st.caption(f"Current mission: `{mission_id}`")
            st.progress(
                min(1.0, max(0.0, progress_pct / 100.0)),
                text=f"{progress_pct:.1f}% complete · {fmt_duration(t_now)} / {fmt_duration(t_end)}",
            )
            with st.grid(2, gap="small"):
                st.metric("Completed route", f"{route_dist['completed_m']:,.1f} m", border=True)
                st.metric("Remaining route", f"{route_dist['remaining_m']:,.1f} m", border=True)
                st.metric("Mission duration", f"{fmt_duration(t_now)} / {fmt_duration(t_end)}", border=True)
                st.metric("Total track", f"{route_dist['total_m']:,.1f} m", border=True)

        # 3. Recent Alerts Panel
        render_alerts_panel(alerts, max_items=5, key_prefix="mc_alerts")

        # 4. Hardware Flight Controls (lazy-expanded)
        _render_hardware_controls(drone_connected)
