"""Page 1: Mission Control — Tactical 3D UAV HUD & Classic 2D operations dashboard."""

from __future__ import annotations

import html
import math
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import live_link_service as LLS
import live_vision_service as LVS
import mission_db as MDB
import tactical_hud_component as THUD
import weather_service as WS
from views.design_system import MODE_LIVE_TELEMETRY, active_theme_type
from views.helpers import build_map_targets, compute_ground_speed, condition_label, fmt_duration, is_defect_class
from views.state_manager import (
    build_circle_ring_latlon,
    build_hud_payload,
    build_operational_alerts,
    build_safety_envelope_polygon_latlon,
    decimate_coord_path,
)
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


_VIS_SOURCE_LABELS: dict[str, str] = {
    "demo_fallback": "Offline Exhibition Demo",
    "companion_http": "Companion HTTP (:8765)",
    "rtsp": "Direct RTSP",
    "usb": "USB / Webcam",
}

_VIS_SOURCE_DEFAULTS: dict[str, str] = {
    "demo_fallback": "",
    "companion_http": "http://127.0.0.1:8765",
    "rtsp": "rtsp://127.0.0.1:8554/cam",
    "usb": "0",
}

_VIS_SOURCE_PLACEHOLDERS: dict[str, str] = {
    "demo_fallback": "Auto sample solar frames (or local .mp4 / folder path)",
    "companion_http": "http://192.168.1.50:8765",
    "rtsp": "rtsp://192.168.1.51:8554/cam",
    "usb": "0 (default webcam) or /dev/video0",
}

_VIS_MODE_LABELS: dict[str, str] = {
    "direct_stage2": "Close-Up Bench (Direct Stage-2)",
    "cascade": "Aerial 2-Stage",
}

_VIS_CAL_LABELS: dict[str, str] = {
    "calibrated_spdd3k": "Calibrated SPDD-3K (T=0.5)",
    "conservative_ood": "Conservative OOD (T=1.0, thr=0.50)",
}


@st.cache_data(ttl="5m", max_entries=8, show_spinner=False)
def _cached_live_site_weather(lat_r: float, lon_r: float, refresh_nonce: int = 0) -> dict[str, Any]:
    """Offline-safe cached wrapper so Open-Meteo lookups never stall the 1 Hz live fragment."""
    _ = refresh_nonce
    return WS.fetch_site_weather(lat_r, lon_r, timeout_s=1.5, ttl_s=600.0)


def _resolve_roi_target(
    cat_df: Optional[pd.DataFrame],
    fallback_center: tuple[float, float],
) -> tuple[float, float, str]:
    """Resolve active ROI coordinates from selected panel catalog ID, first defect/panel, or site center."""
    sel_id = st.session_state.get("mc_selected_catalog_id")
    if cat_df is not None and not cat_df.empty and {"Catalog_ID", "Estimated_Latitude", "Estimated_Longitude"}.issubset(cat_df.columns):
        row_dict: Optional[dict[str, Any]] = None
        if sel_id is not None:
            matches = cat_df[cat_df["Catalog_ID"].astype(str) == str(sel_id)]
            if not matches.empty:
                row_dict = matches.iloc[0].to_dict()
        if row_dict is None:
            for rec in cat_df.to_dict("records"):
                if is_defect_class(rec.get("Class_Name"), rec.get("Panel_Condition")):
                    row_dict = rec
                    break
        if row_dict is None:
            row_dict = cat_df.iloc[0].to_dict()
        try:
            lat_f = float(row_dict["Estimated_Latitude"])
            lon_f = float(row_dict["Estimated_Longitude"])
            if math.isfinite(lat_f) and math.isfinite(lon_f):
                return (lat_f, lon_f, f"Panel #{row_dict['Catalog_ID']}")
        except (TypeError, ValueError, KeyError):
            pass
    return (float(fallback_center[0]), float(fallback_center[1]), "Site reference")


def _render_hardware_controls(
    drone_connected: bool,
    *,
    live_commands_armed: Optional[bool] = None,
    link_state: Optional[str] = None,
    live_snap: Optional[Mapping[str, Any]] = None,
    weather: Optional[Mapping[str, Any]] = None,
    planned_wps: Optional[Sequence[Mapping[str, Any]]] = None,
    cat_df: Optional[pd.DataFrame] = None,
    fallback_center: Optional[tuple[float, float]] = None,
    indoor_bench: bool = False,
    has_gps: Optional[bool] = None,
    key_prefix: str = "ctrl",
) -> None:
    """Module C hardware flight controls + Pre-Flight Go/No-Go pill (double-gated: LIVE heartbeat + safety override)."""
    live_armed = (
        bool(live_commands_armed)
        if live_commands_armed is not None
        else bool(st.session_state.get("_ctx_live_commands_armed", False))
    )
    fresh_live = (link_state == "LIVE") if link_state is not None else bool(drone_connected)
    can_cmd = bool(fresh_live and live_armed)
    real_has_gps = (
        bool(has_gps)
        if has_gps is not None
        else bool((live_snap or {}).get("has_gps_fix", False))
    )
    fb_center = fallback_center or (
        float(st.session_state.get("plan_center_lat", 2.2000) or 2.2000),
        float(st.session_state.get("plan_center_lon", 102.2500) or 102.2500),
    )
    wps_list = list(planned_wps) if planned_wps is not None else list(st.session_state.get("planned_waypoints") or [])

    # Compact Pre-Flight Go/No-Go Pill + Expandable Checklist (shown in Live Operations)
    if live_snap is not None:
        plan_res = st.session_state.get("plan_result")
        restricted_ok = True
        if isinstance(plan_res, Mapping) and plan_res.get("ok"):
            rz_check = plan_res.get("restricted_check") or {}
            if rz_check.get("ok") is False:
                restricted_ok = False
        pf = LLS.build_preflight_checklist(
            live_snap,
            weather,
            restricted_ok=restricted_ok,
            indoor_bench=indoor_bench,
        )
        overall = str(pf.get("overall") or "CAUTION")
        pf_color = "green" if overall == "GO" else ("red" if overall == "NO-GO" else "orange")
        pf_icon = (
            ":material/check_circle:"
            if overall == "GO"
            else (":material/cancel:" if overall == "NO-GO" else ":material/warning:")
        )
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**:material/fact_check: Pre-flight readiness**")
                st.badge(f"PRE-FLIGHT: {overall}", icon=pf_icon, color=pf_color)
                if weather and weather.get("ok"):
                    w_mps = weather.get("wind_speed_mps")
                    w_lbl = f"Wind {float(w_mps):.1f} m/s" if w_mps is not None else "Weather OK"
                    st.badge(w_lbl, icon=":material/air:", color="blue")
                else:
                    st.badge("Weather offline", icon=":material/cloud_off:", color="gray")
            exp_pf = st.expander(
                f"Pre-flight checklist details ({overall})",
                expanded=False,
                icon=":material/checklist:",
                on_change="rerun",
            )
            if exp_pf.open:
                with exp_pf:
                    for item in pf.get("items") or []:
                        ist = str(item.get("status") or "OFFLINE")
                        icol = (
                            "green"
                            if ist == "PASS"
                            else ("red" if ist == "FAIL" else ("orange" if ist == "WARN" else "gray"))
                        )
                        st.markdown(f":{icol}-badge[{ist}] **{item.get('name', '')}** — {item.get('detail', '')}")
                    if st.button(
                        "Refresh site weather",
                        icon=":material/refresh:",
                        key=f"{key_prefix}_pf_wx_refresh_btn",
                    ):
                        WS.clear_weather_cache()
                        st.session_state["_mc_weather_nonce"] = int(st.session_state.get("_mc_weather_nonce", 0)) + 1
                        st.rerun()

    exp_fc = st.expander(
        "Hardware flight controls (Module C)",
        expanded=False,
        icon=":material/flight:",
        on_change="rerun",
    )
    if exp_fc.open:
        with exp_fc:
            if not fresh_live:
                if link_state in ("STALE", "LINK_LOST"):
                    st.error(
                        f"Link state is **{link_state}**. Flight commands stay locked until fresh heartbeats (≤ 3 s) resume.",
                        title="Commands locked — stale link",
                        icon=":material/signal_disconnected:",
                    )
                else:
                    st.info(
                        "No live drone autopilot is connected. Connect via the Quick-Connect panel or **Settings → Drone Configuration** "
                        "to stream live telemetry or unlock hardware controls.",
                        icon=":material/info:",
                    )
            elif not live_armed:
                st.warning(
                    "Live telemetry connected in **read-only mode**. Enable **Live Flight Commands (Safety Override)** "
                    "to unlock Mission Upload, Gimbal ROI, Camera Mode, Local Origin, Pause, and RTH.",
                    icon=":material/lock:",
                )
            else:
                st.success(
                    "Live hardware link connected and flight commands ARMED. Commands transmit immediately to autopilot.",
                    icon=":material/verified:",
                )

            roi_lat, roi_lon, roi_label = _resolve_roi_target(cat_df, fb_center)
            can_upload_mission = bool(can_cmd and bool(wps_list) and real_has_gps)

            if live_snap is not None:
                st.caption(
                    f"ROI target: **{roi_label}** (`{roi_lat:.5f}, {roi_lon:.5f}`) · "
                    f"Planned waypoints: `{len(wps_list)}` · "
                    f"3D GPS: `{'LOCKED' if real_has_gps else 'NO FIX'}`"
                )
                with st.grid(2, gap="small"):
                    if st.button(
                        "Upload Planned Mission",
                        icon=":material/upload:",
                        disabled=not can_upload_mission,
                        width="stretch",
                        help="Requires fresh LIVE heartbeat (≤ 3 s), Safety Override armed, valid 3D GPS lock, and a generated planned route.",
                        key=f"{key_prefix}_upload_mission_live_btn",
                    ):
                        ok, msg = LLS.upload_live_mission(wps_list)
                        (st.success if ok else st.error)(msg)
                    if st.button(
                        "Set Indoor Origin",
                        icon=":material/my_location:",
                        disabled=not can_cmd,
                        width="stretch",
                        help=f"Transmit SET_GPS_GLOBAL_ORIGIN ({fb_center[0]:.5f}, {fb_center[1]:.5f}, 0.0 m). Requires LIVE heartbeat + Safety Override.",
                        key=f"{key_prefix}_set_origin_live_btn",
                    ):
                        ok, msg = LLS.set_live_gps_global_origin(fb_center[0], fb_center[1], 0.0)
                        (st.success if ok else st.error)(msg)
                    if st.button(
                        "Point Gimbal at Panel (ROI)",
                        icon=":material/center_focus_strong:",
                        disabled=not can_cmd,
                        width="stretch",
                        help=f"Point gimbal/yaw ROI at {roi_label} ({roi_lat:.5f}, {roi_lon:.5f}). Requires LIVE heartbeat + Safety Override.",
                        key=f"{key_prefix}_roi_panel_live_btn",
                    ):
                        ok, msg = LLS.send_live_roi_location(roi_lat, roi_lon, 0.0)
                        (st.success if ok else st.error)(msg)
                    if st.button(
                        "Clear ROI",
                        icon=":material/filter_center_focus:",
                        disabled=not can_cmd,
                        width="stretch",
                        help="Clear active MAVLink region of interest. Requires LIVE heartbeat + Safety Override.",
                        key=f"{key_prefix}_roi_clear_live_btn",
                    ):
                        ok, msg = LLS.send_live_roi_none()
                        (st.success if ok else st.error)(msg)
                    if st.button(
                        "Cam: NADIR",
                        icon=":material/arrow_downward:",
                        disabled=not can_cmd,
                        width="stretch",
                        help="Pitch gimbal downward (-90° nadir survey mode). Requires LIVE heartbeat + Safety Override.",
                        key=f"{key_prefix}_cam_nadir_live_btn",
                    ):
                        ok, msg = LLS.set_live_camera_mode("NADIR")
                        (st.success if ok else st.error)(msg)
                    if st.button(
                        "Cam: FORWARD",
                        icon=":material/arrow_forward:",
                        disabled=not can_cmd,
                        width="stretch",
                        help="Pitch gimbal forward (horizon / close-up inspection mode). Requires LIVE heartbeat + Safety Override.",
                        key=f"{key_prefix}_cam_forward_live_btn",
                    ):
                        ok, msg = LLS.set_live_camera_mode("FORWARD")
                        (st.success if ok else st.error)(msg)

            with st.grid(2, gap="small"):
                if st.button(
                    "Pause / Hold",
                    icon=":material/pause_circle:",
                    disabled=not can_cmd,
                    width="stretch",
                    help="Requires fresh LIVE heartbeat (≤ 3 s) AND Safety Override armed",
                    key=f"{key_prefix}_pause_live_btn",
                ):
                    ok, msg = LLS.send_live_pause()
                    (st.success if ok else st.error)(msg)
                if st.button(
                    "Return to Home",
                    icon=":material/home:",
                    disabled=not can_cmd,
                    width="stretch",
                    help="Requires fresh LIVE heartbeat (≤ 3 s) AND Safety Override armed",
                    key=f"{key_prefix}_rth_live_btn",
                ):
                    ok, msg = LLS.send_live_rth()
                    (st.success if ok else st.error)(msg)


def _resolve_live_fallback_center(
    aoi_poly: Sequence[Sequence[float]],
    planned_wps: Sequence[Mapping[str, Any]],
) -> tuple[float, float]:
    """Compute a sensible site center when waiting for a 3D GPS fix (never (0, 0))."""
    if planned_wps:
        pts = [
            (float(w["lat"]), float(w["lon"]))
            for w in planned_wps
            if isinstance(w, Mapping) and w.get("lat") is not None and w.get("lon") is not None
        ]
        if pts:
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    if aoi_poly:
        pts = [(float(p[0]), float(p[1])) for p in aoi_poly if len(p) >= 2]
        if pts:
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    lat = float(st.session_state.get("plan_center_lat", 2.2000) or 2.2000)
    lon = float(st.session_state.get("plan_center_lon", 102.2500) or 102.2500)
    return (lat, lon)


def _render_live_quick_connect(live_snap: Mapping[str, Any]) -> None:
    """Inline Quick-Connect controls kept outside the 1 Hz fragment so inputs never flicker."""
    is_active = bool(live_snap.get("active", False))

    def _body() -> None:
        detected_ports = LLS.list_detected_endpoints()
        q1, q2, q3 = st.columns([1.0, 1.5, 0.8])
        qc_proto = q1.selectbox(
            "Link protocol",
            options=["mavlink_v2", "http_json"],
            index=0,
            key="live_qc_protocol",
        )
        qc_pick = q2.selectbox(
            "Detected port / endpoint",
            options=["(Custom)"] + detected_ports,
            index=detected_ports.index("udp:0.0.0.0:14550") + 1 if "udp:0.0.0.0:14550" in detected_ports else (1 if detected_ports else 0),
            key="live_qc_port_pick",
        )
        qc_baud = int(
            q3.number_input("Baud", min_value=9600, max_value=1500000, value=115200, step=9600, key="live_qc_baud")
        )

        default_ep = qc_pick if qc_pick != "(Custom)" else str(live_snap.get("endpoint") or "udp:0.0.0.0:14550")
        qc_ep = st.text_input(
            "Active endpoint (UDP / Serial / HTTP)",
            value=default_ep,
            placeholder="udp:0.0.0.0:14550 or COM4 or /dev/ttyUSB0",
            key="live_qc_endpoint",
        )

        b1, b2, b3 = st.columns(3)
        if b1.button("Connect Live Stream", type="primary", icon=":material/link:", width="stretch", key="live_qc_connect_btn"):
            res = LLS.connect_live_link(
                qc_proto,
                qc_ep,
                baud=qc_baud,
                live_commands_armed=bool(st.session_state.get("pref_live_flight_commands_armed", False)),
            )
            (st.success if res.get("ok") else st.error)(res.get("detail", ""))
            st.rerun()
        if b2.button(
            "Disconnect",
            icon=":material/link_off:",
            disabled=not is_active,
            width="stretch",
            key="live_qc_disconnect_btn",
        ):
            LLS.disconnect_live_link()
            st.info("Live hardware link disconnected.")
            st.rerun()
        if b3.button("Probe / Test link", icon=":material/sensors:", width="stretch", key="live_qc_probe_btn"):
            import drone_hal as DH

            pr = DH.probe_endpoint(qc_proto, qc_ep, baud=qc_baud, timeout_s=2.0)
            (st.success if pr.get("connected") else st.info)(pr.get("detail", ""))

        armed = st.toggle(
            "Enable live flight commands (Safety Override — Upload / Pause / RTH)",
            value=bool(live_snap.get("live_commands_armed", False)),
            key="live_qc_safety_override",
            help="Double safety gate: commands also require a fresh LIVE heartbeat (≤ 3 s).",
        )
        LLS.set_live_commands_armed(bool(armed))
        st.session_state["_ctx_live_commands_armed"] = bool(armed)

    if not is_active:
        with st.container(border=True):
            st.markdown("**:material/settings_input_antenna: Connect live drone telemetry**")
            st.caption(
                "Connect a real MAVLink 2.0 drone (USB `COMx`, mLRS/SiK dongle, RDK X5 / Jetson `udp:0.0.0.0:14550`) "
                "or run `python pipeline/mavlink_sim_bridge.py --target udpout:127.0.0.1:14550 --rate 5.0 --emit-rangefinder --emit-optflow --loop`."
            )
            _body()
    else:
        exp = st.expander(
            f"Live link connection & safety gate (`{live_snap.get('endpoint', '')}`)",
            expanded=False,
            icon=":material/settings_input_antenna:",
            on_change="rerun",
        )
        if exp.open:
            with exp:
                _body()


@st.cache_data(show_spinner=False, max_entries=2)
def _cached_thin_pole_gauntlet_preview() -> dict[str, Any]:
    """Cached pure-stdlib 3D thin-pole gauntlet simulation for instant visual inspection."""
    import reactive_avoidance as RA
    import sim_test as ST

    res = ST.run_thin_pole_gauntlet_demo(export_outputs=False)
    ref_lat, ref_lon = 2.2000, 102.2500
    env = RA.SafetyEnvelope3D(rx_base_m=1.2, ry_base_m=1.2, rz_up_m=0.6, rz_down_m=1.0, tall_pole_extra_xy_m=0.25)
    raw_obs = [
        ("tall_pole_center", "pole", 16.0, 0.0, 0.0, 35.0, 0.08, True),
        ("tall_pole_left", "pole", 28.0, 1.4, 0.0, 30.0, 0.10, True),
        ("tall_pole_right", "pole", 38.0, -1.2, 0.0, 32.0, 0.09, True),
        ("small_clutter_1", "point", 47.0, 0.3, 9.85, 10.15, 0.15, False),
        ("small_clutter_2", "point", 51.0, -0.4, 9.85, 10.15, 0.12, False),
    ]
    obs_vis: list[dict[str, Any]] = []
    for oid, kind, ex, ey, z0, z1, rad, top_u in raw_obs:
        olat, olon = ST.local_enu_m_to_latlon(ex, ey, ref_lat, ref_lon)
        keepout = rad + env.ry_base_m + (env.tall_pole_extra_xy_m if kind == "pole" else 0.0)
        obs_vis.append(
            {
                "id": oid,
                "kind": kind,
                "lat": olat,
                "lon": olon,
                "radius_m": rad,
                "z_min": z0,
                "z_max": z1,
                "top_unknown": top_u,
                "ring_latlon": build_circle_ring_latlon(olat, olon, keepout),
            }
        )
    track_latlon = [[float(r["Telemetry_Lat"]), float(r["Telemetry_Lon"])] for r in res["telemetry_rows"]]
    track_lonlat = [[p[1], p[0]] for p in track_latlon]
    mid_idx = min(len(res["telemetry_rows"]) - 1, max(0, len(res["telemetry_rows"]) // 3))
    mid_row = res["telemetry_rows"][mid_idx] if res["telemetry_rows"] else {"Telemetry_Lat": ref_lat, "Telemetry_Lon": ref_lon, "Telemetry_Alt_AGL_m": 10.0, "Drone_Yaw_deg": 90.0}
    env_poly = build_safety_envelope_polygon_latlon(
        float(mid_row["Telemetry_Lat"]),
        float(mid_row["Telemetry_Lon"]),
        yaw_deg=float(mid_row.get("Drone_Yaw_deg", 90.0)),
        rx_fwd_m=env.effective_rx_fwd(2.5),
        rx_back_m=env.rx_base_m,
        ry_m=env.ry_base_m,
    )
    return {
        "obstacles_3d": obs_vis,
        "track_latlon": track_latlon,
        "track_lonlat": track_lonlat,
        "drone": {
            "lat": float(mid_row["Telemetry_Lat"]),
            "lon": float(mid_row["Telemetry_Lon"]),
            "alt": float(mid_row.get("Telemetry_Alt_AGL_m", 10.0)),
            "yaw": float(mid_row.get("Drone_Yaw_deg", 90.0)),
            "stale": False,
        },
        "home_latlon": track_latlon[0] if track_latlon else [ref_lat, ref_lon],
        "envelope_poly": env_poly,
        "envelope_meta": {
            "rx_fwd_m": round(env.effective_rx_fwd(2.5), 2),
            "ry_m": env.ry_base_m,
            "rz_up_m": env.rz_up_m,
            "rz_down_m": env.rz_down_m,
        },
        "min_clearance_m": res.get("min_3d_surface_clearance_m"),
        "max_alt_dev_m": res.get("max_alt_deviation_m"),
        "reached": bool(res.get("reached_final_waypoint")),
        "max_plan_ms": float(res.get("max_plan_ms", 0.0)),
    }


def _compute_live_verdict_meta(
    vsnap: Mapping[str, Any],
    *,
    dark: bool,
) -> dict[str, Any]:
    """Compute poster-scale Live Vision verdict styling, top calibrated confidence, and compact metadata."""
    counts = vsnap.get("counts") or {}
    n_norm = int(counts.get("Normal", 0) or 0)
    n_dirty = int(counts.get("Dirty or soiled", 0) or 0)
    n_dmg = int(counts.get("Damaged", 0) or 0)
    dets = vsnap.get("detections") or []
    f_cond = str(vsnap.get("frame_condition") or "").strip()

    if f_cond == "Damaged" or n_dmg > 0:
        verdict = "DAMAGED"
        target_cond: Optional[str] = "Damaged"
        accent = "#F87171" if dark else "#DC2626"
        tint = "rgba(220, 38, 38, 0.16)" if dark else "#FEF2F2"
        bar = "#DC2626"
    elif f_cond == "Dirty or soiled" or n_dirty > 0:
        verdict = "DIRTY OR SOILED"
        target_cond = "Dirty or soiled"
        accent = "#FBBF24" if dark else "#D97706"
        tint = "rgba(217, 119, 6, 0.16)" if dark else "#FFFBEB"
        bar = "#D97706"
    elif f_cond == "Normal" or n_norm > 0:
        verdict = "NORMAL"
        target_cond = "Normal"
        accent = "#4ADE80" if dark else "#16A34A"
        tint = "rgba(22, 163, 74, 0.16)" if dark else "#F0FDF4"
        bar = "#16A34A"
    else:
        verdict = "SCANNING — NO DEFECT"
        target_cond = None
        accent = "#CBD5E1" if dark else "#475569"
        tint = "rgba(71, 85, 105, 0.22)" if dark else "#F8FAFC"
        bar = "#64748B" if dark else "#475569"

    top_conf: Optional[float] = None
    fallback_conf: Optional[float] = None
    for d in dets:
        if not isinstance(d, Mapping):
            continue
        raw_c = d.get("calibrated_confidence", d.get("confidence"))
        try:
            c_val = float(raw_c) if raw_c is not None else None
        except (TypeError, ValueError):
            c_val = None
        if c_val is None or not math.isfinite(c_val):
            continue
        if fallback_conf is None or c_val > fallback_conf:
            fallback_conf = c_val
        d_cond = str(d.get("panel_condition") or d.get("condition") or "").strip()
        if target_cond is not None and d_cond == target_cond:
            if top_conf is None or c_val > top_conf:
                top_conf = c_val
    eff_conf = top_conf if top_conf is not None else fallback_conf

    v_src_type = str(vsnap.get("source_type") or "offline")
    if v_src_type == "companion_http":
        rep_m = str(vsnap.get("companion_reported_mode") or "AWAITING").strip().upper()
        mode_short = f"COMPANION · {rep_m}"
        cal_short = "ONBOARD CAL"
    else:
        vm = str(vsnap.get("vision_mode") or "direct_stage2")
        mode_short = "CLOSE-UP STAGE-2" if vm == "direct_stage2" else "AERIAL 2-STAGE"
        cal_key = str(vsnap.get("calibration_profile") or "calibrated_spdd3k")
        cal_short = "OOD T=1.0" if cal_key == "conservative_ood" else "CAL T=0.5"

    return {
        "verdict": verdict,
        "conf_pct": f"{eff_conf * 100:.0f}%" if eff_conf is not None else "",
        "accent": accent,
        "tint": tint,
        "bar": bar,
        "mode_short": mode_short,
        "cal_short": cal_short,
        "n_norm": n_norm,
        "n_dirty": n_dirty,
        "n_dmg": n_dmg,
        "fps": float(vsnap.get("fps") or 0.0),
        "latency_ms": float(vsnap.get("latency_ms") or 0.0),
        "status": str(vsnap.get("status") or "OFFLINE").upper(),
    }


def _render_live_verdict_banner(vsnap: Mapping[str, Any]) -> str:
    """Render poster-scale live verdict banner above the active camera frame; returns verdict text."""
    dark = active_theme_type() == "dark"
    meta = _compute_live_verdict_meta(vsnap, dark=dark)
    surface = "#0F172A" if dark else "#FFFFFF"
    border_c = "#334155" if dark else "#0B192C"
    muted = "#94A3B8" if dark else "#475569"
    pill_bg = "rgba(148, 163, 184, 0.14)" if dark else "#F1F5F9"
    pill_fg = "#E2E8F0" if dark else "#0B192C"

    conf_html = ""
    if meta["conf_pct"]:
        conf_html = (
            f'<span style="display:inline-block;margin-left:10px;padding:2px 8px;'
            f'border:1px solid {meta["bar"]};border-radius:2px;background:{meta["tint"]};'
            f'color:{meta["accent"]};font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;'
            f'font-size:20px;font-weight:800;line-height:1.15;vertical-align:middle;'
            f'font-variant-numeric:tabular-nums;">{html.escape(meta["conf_pct"])}</span>'
        )

    st_txt = html.escape(meta["status"])
    verdict_html = html.escape(meta["verdict"])
    mode_html = html.escape(meta["mode_short"])
    cal_html = html.escape(meta["cal_short"])
    perf_html = html.escape(f'{meta["fps"]:.1f} FPS · {meta["latency_ms"]:.0f} ms')
    counts_html = html.escape(
        f'DMG {meta["n_dmg"]} · SOILED {meta["n_dirty"]} · NORM {meta["n_norm"]}'
    )

    st.html(
        f"""
        <div role="status" aria-live="polite" style="
            display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px 16px;
            padding:10px 14px;margin-bottom:8px;
            background:{surface};border:1px solid {border_c};border-left:5px solid {meta["bar"]};
            border-radius:2px;font-variant-numeric:tabular-nums;
        ">
          <div style="min-width:0;">
            <div style="
                font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
                font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;
                color:{muted};margin-bottom:3px;
            ">
              VISION {st_txt} &nbsp;·&nbsp; {counts_html}
            </div>
            <div style="
                font-size:clamp(1.75rem, 2.2vw, 2rem);font-weight:800;line-height:1.08;
                letter-spacing:-0.02em;color:{meta["accent"]};display:flex;flex-wrap:wrap;align-items:center;
            ">
              <span>{verdict_html}</span>{conf_html}
            </div>
          </div>
          <div style="
              text-align:right;margin-left:auto;
              font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
              font-size:12px;line-height:1.45;color:{pill_fg};font-variant-numeric:tabular-nums;
          ">
            <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end;margin-bottom:3px;">
              <span style="padding:2px 6px;border:1px solid {border_c};border-radius:2px;background:{pill_bg};font-weight:700;">{mode_html}</span>
              <span style="padding:2px 6px;border:1px solid {border_c};border-radius:2px;background:{pill_bg};font-weight:700;">{cal_html}</span>
            </div>
            <div style="color:{muted};font-weight:600;">{perf_html}</div>
          </div>
        </div>
        """
    )
    return str(meta["verdict"])


def _render_indoor_bench_stamp(
    *,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    gpitch_deg: float,
    batt_pct: Optional[float],
    sats: Optional[int],
) -> None:
    """Compact ~36px single-line high-contrast 0-GPS indoor bench telemetry stamp."""
    dark = active_theme_type() == "dark"
    bg = "#1C1917" if dark else "#FFFBEB"
    border_c = "#D97706" if dark else "#92400E"
    tag_fg = "#FBBF24" if dark else "#92400E"
    val_fg = "#F8FAFC" if dark else "#0B192C"
    batt_txt = f"{float(batt_pct):.0f}%" if batt_pct is not None else "N/A"
    sats_i = int(sats or 0)
    telemetry_line = (
        f"ROLL {roll_deg:+.1f}° / PITCH {pitch_deg:+.1f}° / YAW {yaw_deg:.0f}° / "
        f"GIMBAL {gpitch_deg:.0f}° / BATT {batt_txt} / {sats_i} SATS"
    )
    st.html(
        f"""
        <div role="status" aria-live="polite" style="
            min-height:36px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;
            gap:6px 14px;padding:6px 12px;margin-bottom:8px;
            background:{bg};border:1px solid {border_c};border-left:4px solid #D97706;
            border-radius:2px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
            font-size:12px;line-height:1.3;font-variant-numeric:tabular-nums;
        ">
          <span style="font-weight:800;letter-spacing:0.05em;color:{tag_fg};">
            INDOOR BENCH ANCHOR (0-GPS)
          </span>
          <span style="font-weight:600;color:{val_fg};">
            {html.escape(telemetry_line)}
          </span>
        </div>
        """
    )


def _render_live_vision_panel() -> None:
    """Split-screen Live Camera Vision panel: static controls outside a 0.5 s scoped fragment."""
    st.session_state.setdefault("live_vis_source_type", "demo_fallback")
    st.session_state.setdefault("live_vis_source_val", "")
    st.session_state.setdefault("live_vis_mode", "direct_stage2")
    st.session_state.setdefault("live_vis_cal_profile", "calibrated_spdd3k")

    vis_snap_outer = LVS.get_vision_snapshot()
    vision_active = bool(vis_snap_outer.get("active", False))
    vision_frozen = bool(vis_snap_outer.get("frozen", False))

    def _on_vis_source_type_change() -> None:
        new_src = str(st.session_state.get("live_vis_source_type", "demo_fallback"))
        cur_val = str(st.session_state.get("live_vis_source_val", "")).strip()
        if cur_val in ("", *_VIS_SOURCE_DEFAULTS.values()):
            st.session_state["live_vis_source_val"] = _VIS_SOURCE_DEFAULTS.get(new_src, "")

    def _render_setup_inputs() -> tuple[str, str, str, str]:
        vis_source_type = str(
            st.selectbox(
                "Video source",
                options=["demo_fallback", "companion_http", "rtsp", "usb"],
                format_func=lambda s: _VIS_SOURCE_LABELS.get(s, s),
                key="live_vis_source_type",
                on_change=_on_vis_source_type_change,
            )
            or "demo_fallback"
        )
        vis_source_val = st.text_input(
            "Source endpoint / camera index",
            placeholder=_VIS_SOURCE_PLACEHOLDERS.get(vis_source_type, ""),
            key="live_vis_source_val",
        )

        is_companion = vis_source_type == "companion_http"
        if is_companion:
            rep_mode = vis_snap_outer.get("companion_reported_mode")
            rep_lbl = str(rep_mode) if rep_mode else "Awaiting companion report"
            st.markdown(f"**Companion vision mode (read-only):** :blue-badge[{rep_lbl}]")
            st.caption("Inference runs onboard the companion edge computer; mode is reported live to avoid silent mismatch.")
            vis_mode = str(st.session_state.get("live_vis_mode", "direct_stage2"))
        else:
            vis_mode = str(
                st.segmented_control(
                    "Vision mode",
                    options=["direct_stage2", "cascade"],
                    format_func=lambda m: _VIS_MODE_LABELS.get(m, m),
                    required=True,
                    key="live_vis_mode",
                )
                or "direct_stage2"
            )

        vis_cal_profile = str(
            st.selectbox(
                "Calibration profile",
                options=["calibrated_spdd3k", "conservative_ood"],
                format_func=lambda p: _VIS_CAL_LABELS.get(p, p),
                disabled=is_companion,
                key="live_vis_cal_profile",
                help="Production SPDD-3K calibration (T=0.5) stays frozen. Select Conservative OOD (T=1.0, thr=0.50) for stricter indoor lighting confidence.",
            )
            or "calibrated_spdd3k"
        )

        # Hot-sync local inference options without restarting the camera thread
        if vision_active and vis_snap_outer.get("source_type") != "companion_http":
            if (
                vis_snap_outer.get("vision_mode") != vis_mode
                or vis_snap_outer.get("calibration_profile") != vis_cal_profile
            ):
                LVS.update_vision_options(
                    vision_mode=vis_mode,
                    calibration_profile=vis_cal_profile,
                )
        return vis_source_type, vis_source_val, vis_mode, vis_cal_profile

    def _start_or_restart_stream(
        vis_source_type: str,
        vis_source_val: str,
        vis_mode: str,
        vis_cal_profile: str,
    ) -> None:
        effective_val = vis_source_val.strip() or _VIS_SOURCE_DEFAULTS.get(vis_source_type, "")
        res = LVS.start_live_vision(
            vis_source_type,
            effective_val,
            vision_mode=vis_mode,
            calibration_profile=vis_cal_profile,
        )
        if res.get("ok"):
            st.toast(str(res.get("detail") or "Live vision started."))
            st.rerun()
        else:
            st.error(str(res.get("detail") or "Failed to start live vision."), title="Live vision error")

    # Controls OUTSIDE the 0.5 s fragment so inputs never flicker
    snap_feedback: Optional[tuple[bool, str]] = None
    if not vision_active:
        with st.container(border=True):
            st.markdown("**:material/videocam: Live solar camera vision**")
            vis_source_type, vis_source_val, vis_mode, vis_cal_profile = _render_setup_inputs()
            if st.button(
                "Start Live Vision",
                type="primary",
                icon=":material/play_circle:",
                width="stretch",
                key="live_vis_start_btn",
            ):
                _start_or_restart_stream(vis_source_type, vis_source_val, vis_mode, vis_cal_profile)
    else:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            with st.popover("Camera & AI setup", icon=":material/tune:"):
                vis_source_type, vis_source_val, vis_mode, vis_cal_profile = _render_setup_inputs()
                if st.button(
                    "Apply & Restart Vision",
                    type="primary",
                    icon=":material/restart_alt:",
                    width="stretch",
                    key="live_vis_start_btn",
                ):
                    _start_or_restart_stream(vis_source_type, vis_source_val, vis_mode, vis_cal_profile)

            if st.button(
                "Resume" if vision_frozen else "Freeze",
                icon=":material/play_arrow:" if vision_frozen else ":material/pause:",
                key="live_vis_freeze_btn",
            ):
                if vision_frozen:
                    LVS.unfreeze_live_vision()
                else:
                    LVS.freeze_live_vision()
                st.rerun()

            if st.button(
                "Save Snapshot",
                icon=":material/photo_camera:",
                key="live_vis_snap_btn",
            ):
                snap_res = LVS.save_live_snapshot()
                snap_feedback = (
                    bool(snap_res.get("ok")),
                    str(
                        snap_res.get("detail")
                        or ("Live snapshot saved." if snap_res.get("ok") else "No live frame available to save.")
                    ),
                )

            if st.button(
                "Stop",
                icon=":material/stop_circle:",
                key="live_vis_stop_btn",
            ):
                LVS.stop_live_vision()
                st.toast("Live vision stopped.")
                st.rerun()

        if snap_feedback is not None:
            (st.success if snap_feedback[0] else st.warning)(snap_feedback[1])

    # Scoped 0.5 s streaming fragment (ZERO background threads started when stopped)
    @st.fragment(run_every=0.5 if vision_active else None)
    def _live_vision_viewport() -> None:
        vsnap = LVS.get_vision_snapshot()
        v_active = bool(vsnap.get("active", False))
        v_status = str(vsnap.get("status") or "OFFLINE").upper()
        v_src_type = str(vsnap.get("source_type") or "offline")

        if not v_active:
            with st.container(border=True):
                st.badge("VISION: OFFLINE", icon=":material/videocam_off:", color="gray")
                st.markdown("**:material/photo_camera_front: Live vision standby**")
                st.caption(
                    "Zero camera or YOLO26n background threads are running. Select a video source above "
                    "(**Offline Exhibition Demo** works 100% offline without hardware) and click **Start Live Vision**."
                )
            return

        # Poster-scale high-contrast verdict banner directly above the optical reticle frame
        verdict_label = _render_live_verdict_banner(vsnap)

        if vsnap.get("last_error") and v_status in ("RECONNECTING", "STALE"):
            st.warning(
                str(vsnap["last_error"]),
                title=f"Live vision {v_status.lower()}",
                icon=":material/wifi_off:",
            )

        dark = active_theme_type() == "dark"
        reticle_border = "#475569" if dark else "#0B192C"
        reticle_bg = "#020617" if dark else "#0B192C"
        tick_c = "#F59E0B"
        st.html(
            f"""
            <style>
            .st-key-mc_live_reticle_frame {{
                border: 1px solid {reticle_border};
                border-radius: 2px;
                background:
                    linear-gradient(to right, {tick_c} 12px, transparent 12px) 0 0,
                    linear-gradient(to bottom, {tick_c} 12px, transparent 12px) 0 0,
                    linear-gradient(to left, {tick_c} 12px, transparent 12px) 100% 0,
                    linear-gradient(to bottom, {tick_c} 12px, transparent 12px) 100% 0,
                    linear-gradient(to right, {tick_c} 12px, transparent 12px) 0 100%,
                    linear-gradient(to top, {tick_c} 12px, transparent 12px) 0 100%,
                    linear-gradient(to left, {tick_c} 12px, transparent 12px) 100% 100%,
                    linear-gradient(to top, {tick_c} 12px, transparent 12px) 100% 100%,
                    {reticle_bg};
                background-repeat: no-repeat;
                background-size: 12px 2px, 2px 12px, 12px 2px, 2px 12px, 12px 2px, 2px 12px, 12px 2px, 2px 12px, auto;
                padding: 4px;
            }}
            </style>
            """
        )

        frame_jpeg = vsnap.get("frame_jpeg")
        src_lbl = str(vsnap.get("source_label") or v_src_type)
        if frame_jpeg:
            with st.container(key="mc_live_reticle_frame"):
                st.image(
                    frame_jpeg,
                    alt=f"Live annotated solar panel camera feed from {src_lbl} — {verdict_label}",
                    width="stretch",
                )
            age_s = vsnap.get("frame_age_s")
            age_txt = f"{float(age_s):.1f}s ago" if age_s is not None else "n/a"
            f_cond = str(vsnap.get("frame_condition") or "No panel detected")
            st.caption(f"Source: `{src_lbl}` · Frame condition: **{f_cond}** · Updated: `{age_txt}`")
        else:
            st.info(
                f"Waiting for first frame from `{src_lbl}`…",
                title="Connecting live vision stream",
                icon=":material/hourglass_top:",
            )

        dets = vsnap.get("detections") or []
        if dets:
            det_rows = []
            for idx, d in enumerate(dets[:12], start=1):
                bbox = d.get("bbox_xyxy") or d.get("bounding_box") or []
                bbox_txt = (
                    f"[{int(round(float(bbox[0])))}, {int(round(float(bbox[1])))}, "
                    f"{int(round(float(bbox[2])))}, {int(round(float(bbox[3])))}]"
                    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4
                    else "n/a"
                )
                conf_v = d.get("calibrated_confidence", d.get("confidence"))
                try:
                    conf_txt = f"{float(conf_v) * 100:.0f}%" if conf_v is not None else "n/a"
                except (TypeError, ValueError):
                    conf_txt = "n/a"
                det_rows.append(
                    {
                        "#": idx,
                        "Condition": str(d.get("panel_condition") or d.get("condition") or "Uncertain"),
                        "Raw class": str(d.get("raw_class") or d.get("class_name") or "n/a"),
                        "Conf": conf_txt,
                        "BBox (px)": bbox_txt,
                    }
                )
            st.dataframe(
                pd.DataFrame(det_rows),
                width="stretch",
                hide_index=True,
                height=min(210, 38 + 35 * len(det_rows)),
                alt="Live camera solar panel detections showing condition, raw class, confidence, and bounding box",
            )
        else:
            st.caption("No solar panels or anomalies detected in the current frame.")

    _live_vision_viewport()


def _render_live_telemetry_workspace(
    *,
    cat_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    geo_state: Optional[Mapping[str, Any]],
    site_name: str,
    on_open_finding: Callable[[Any], None],
) -> None:
    """Dedicated real-time MAVLink / HTTP live map + split-screen live vision workspace."""
    if "mc_view_mode" not in st.session_state:
        st.session_state["mc_view_mode"] = str(st.session_state.get("hud_view_mode", "Tactical 3D HUD"))
    st.session_state.setdefault("mc_live_show_camera", True)
    st.session_state.setdefault("mc_live_indoor_bench", False)
    st.session_state.setdefault("mc_live_follow_drone", True)
    st.session_state.setdefault("mc_live_show_planned", bool(st.session_state.get("planned_waypoints")))
    st.session_state.setdefault("mc_live_show_detections", False)
    st.session_state.setdefault("mc_live_show_envelope", True)
    st.session_state.setdefault("mc_live_show_pole_demo", False)
    st.session_state.setdefault("hal_live_auto_refresh", True)

    live_snap_outer = LLS.get_live_snapshot()
    live_active = bool(live_snap_outer.get("active", False))

    # Content-first compact toolbar outside the 1 Hz fragment (Modern Web Guidance)
    with st.container(horizontal=True, vertical_alignment="center"):
        view_mode = st.segmented_control(
            "Mission Control view",
            ["Tactical 3D HUD", "Classic 2D Operations"],
            required=True,
            key="mc_view_mode",
            label_visibility="collapsed",
        )
        show_camera = st.toggle(
            "Live camera vision",
            key="mc_live_show_camera",
            help="Show split-screen live YOLO26n solar camera vision beside the telemetry map.",
        )
        split_layout = "50 / 50"
        if show_camera:
            split_layout = str(
                st.segmented_control(
                    "Viewport focus",
                    ["HUD 70%", "50 / 50", "Camera 75%"],
                    default="50 / 50",
                    required=True,
                    key="mc_live_split_layout",
                    label_visibility="collapsed",
                )
                or "50 / 50"
            )
        indoor_bench = st.toggle(
            "Indoor bench anchor (0-GPS)",
            key="mc_live_indoor_bench",
            help="When indoors with 0 GPS satellites, anchor the 3D HUD marker at the Solar Farm reference while displaying real MAVLink attitude, gimbal, and battery.",
        )
        with st.popover("Map layers & advanced", icon=":material/layers:"):
            follow_drone = st.toggle("Center on drone", key="mc_live_follow_drone")
            show_planned = st.toggle("Planned route", key="mc_live_show_planned")
            show_synced = st.toggle(
                "Synced detections",
                key="mc_live_show_detections",
                help="Overlay geolocated solar panel detections from outputs/ on top of the live map.",
            )
            show_envelope = st.toggle(
                "3D XYZ envelope",
                key="mc_live_show_envelope",
                help="Draw the drone's anisotropic XYZ safety ellipsoid (velocity braking + downwash) and detected 3D obstacles.",
            )
            show_pole_demo = st.toggle(
                "Thin-pole 3D demo",
                key="mc_live_show_pole_demo",
                help="Preview the 3D tall thin-pole gauntlet (0.08 m poles + small clutter + horizontal sidestep path).",
            )
            auto_refresh = st.toggle("Auto-refresh (1 Hz)", key="hal_live_auto_refresh")
            if st.button("Clear track", icon=":material/delete_sweep:", width="stretch", key="mc_live_clear_track_btn"):
                LLS.clear_live_track()
                st.toast("Live breadcrumb trail cleared.")

    _render_live_quick_connect(live_snap_outer)

    # Static overlays prepared once per full-app run
    show_aoi = bool(st.session_state.get("map_show_aoi", True))
    show_rz = bool(st.session_state.get("map_show_restricted", True))
    aoi_poly = list(st.session_state.get("plan_boundary") or []) if show_aoi else []
    if not aoi_poly and show_aoi and geo_state:
        aoi_poly = list(((geo_state.get("aoi") or {}).get("polygon_latlon") or []))
    rz_list = list(st.session_state.get("plan_restricted_zones") or []) if show_rz else []
    all_planned_wps = list(st.session_state.get("planned_waypoints") or [])
    planned_wps = all_planned_wps if show_planned else []
    synced_targets = (
        build_map_targets(cat_df, polygons, frame_idx=0, real=False, target_filter="All targets")
        if (show_synced and cat_df is not None and not cat_df.empty)
        else []
    )
    defect_cnt = (
        int(sum(is_defect_class(r.get("Class_Name"), r.get("Panel_Condition")) for r in cat_df.to_dict("records")))
        if (show_synced and cat_df is not None and not cat_df.empty)
        else 0
    )
    default_zoom = int(st.session_state.get("map_default_zoom", 19))
    default_layer = str(st.session_state.get("map_default_layer", "satellite"))
    fallback_center = _resolve_live_fallback_center(aoi_poly, all_planned_wps)
    asset_blocks = MDB.list_asset_blocks(site_name=site_name or None) if st.session_state.get("map_show_blocks", True) else []
    weather_snap = _cached_live_site_weather(
        round(fallback_center[0], 3),
        round(fallback_center[1], 3),
        int(st.session_state.get("_mc_weather_nonce", 0)),
    )

    pole_demo_data = _cached_thin_pole_gauntlet_preview() if show_pole_demo else None
    if pole_demo_data is not None:
        st.success(
            f"3D Thin-Pole Gauntlet active (`{len(pole_demo_data['obstacles_3d'])}` poles & small obstacles) · "
            f"Reached goal: **{pole_demo_data['reached']}** · "
            f"Min 3D clearance: **`{pole_demo_data['min_clearance_m']} m`** · "
            f"Max altitude climb: **`{pole_demo_data['max_alt_dev_m']} m`** (pure horizontal sidestep) · "
            f"Plan time: `{pole_demo_data['max_plan_ms']:.1f} ms`",
            title="3D XYZ Safety Envelope & Thin-Pole Avoidance Preview",
            icon=":material/shield:",
        )

    # Scoped 1 Hz streaming fragment (per Streamlit Start/Stop Streaming Fragment pattern)
    run_every = 1.0 if (live_active and auto_refresh) else None

    @st.fragment(run_every=run_every)
    def _live_map_viewport() -> None:
        import module_b_edge as mod_b
        import reactive_avoidance as RA

        snap = LLS.get_live_snapshot()
        link_state = str(snap.get("link_state") or "OFFLINE")
        hb_age = snap.get("heartbeat_age_s")
        has_gps = bool(snap.get("has_gps_fix", False))
        indoor_anchor_active = bool(indoor_bench and link_state in ("LIVE", "STALE") and not has_gps)
        tel = snap.get("telemetry") or {}
        stack_lbl = str(tel.get("autopilot_type") or "MAVLink")
        flight_mode = str(tel.get("flight_mode") or link_state)
        cam_mode = str(tel.get("camera_mode") or "NADIR")
        eff_agl = float(snap.get("effective_agl_m", tel.get("altitude_m") or 0.0))
        rf_agl = tel.get("rangefinder_agl_m")
        of_qual = tel.get("optical_flow_quality")
        spd_mps = float(tel.get("ground_speed_mps") or 0.0)
        vspd_mps = float(tel.get("vertical_speed_mps") or 0.0)
        yaw_deg = float(tel.get("yaw") or 0.0)
        roll_deg = float(tel.get("roll") or 0.0)
        pitch_deg = float(tel.get("pitch") or 0.0)
        gpitch_deg = float(tel.get("gimbal_pitch", -90.0))
        sats = tel.get("satellites_visible")
        fix = tel.get("gps_fix_type")
        batt_pct = tel.get("battery_pct")
        batt_v = tel.get("battery_voltage_v")
        flown_m = float(snap.get("distance_flown_m", 0.0))
        elapsed_s = float(snap.get("session_elapsed_s", 0.0))
        track_latlon = decimate_coord_path(list(snap.get("track_latlon") or []), max_pts=600)
        home_latlon = snap.get("home_latlon")

        # Truthful link / GPS / Indoor Bench status banners
        if not snap.get("active"):
            st.info(
                "No live drone link active. Use the Quick-Connect panel above to connect via MAVLink UDP/Serial or HTTP.",
                title="Live telemetry standby",
                icon=":material/sensors_off:",
            )
        elif link_state == "AWAITING_HEARTBEAT":
            st.info(
                f"Listening on `{snap.get('endpoint', '')}` ({snap.get('protocol', 'mavlink_v2')}) — waiting for autopilot HEARTBEAT packets.",
                title="Awaiting vehicle heartbeat",
                icon=":material/wifi_tethering:",
            )
        elif link_state == "LINK_LOST":
            st.error(
                f"No heartbeat received for `{hb_age:.1f}s` on `{snap.get('endpoint', '')}`. "
                "Vehicle marker is frozen at its last valid GPS fix and flight commands are locked.",
                title="Communication lost",
                icon=":material/signal_disconnected:",
            )
        else:
            if link_state == "STALE":
                st.warning(
                    f"Last heartbeat was `{hb_age:.1f}s` ago (> 3 s). Flight commands are locked until fresh telemetry resumes.",
                    title="Telemetry link stale",
                    icon=":material/warning:",
                )
            if indoor_anchor_active:
                _render_indoor_bench_stamp(
                    roll_deg=roll_deg,
                    pitch_deg=pitch_deg,
                    yaw_deg=yaw_deg,
                    gpitch_deg=gpitch_deg,
                    batt_pct=batt_pct,
                    sats=sats,
                )
            elif not has_gps:
                st.warning(
                    f"Connected to `{stack_lbl}` (`{flight_mode}`) · Sats: `{sats if sats is not None else 0}` · Fix type: `{fix if fix is not None else 0}`. "
                    "Vehicle marker is suppressed until a valid 3D GPS lock arrives (never plots `(0, 0)`).",
                    title="Waiting for 3D GPS fix",
                    icon=":material/gps_not_fixed:",
                )

        live_alerts = build_operational_alerts(
            mode=MODE_LIVE_TELEMETRY,
            data_ready=True,
            data_missing_msg=None,
            cat_df=cat_df if show_synced else pd.DataFrame(),
            view_frame=0,
            real=show_synced,
            geo_state=geo_state if show_synced else None,
            pipeline_warnings=[],
            health=st.session_state.get("_ctx_health"),
            live_snapshot=snap,
        )

        # Build real-time 3D XYZ safety envelope & detected 3D obstacle overlays
        env_cfg = RA.SafetyEnvelope3D()
        env_poly_latlon: list[list[float]] = []
        env_meta: dict[str, Any] = {
            "rx_fwd_m": round(env_cfg.effective_rx_fwd(spd_mps), 2),
            "ry_m": env_cfg.ry_base_m,
            "rz_up_m": env_cfg.rz_up_m,
            "rz_down_m": env_cfg.rz_down_m,
        }
        obs_3d_vis: list[dict[str, Any]] = []
        if pole_demo_data is not None:
            obs_3d_vis = list(pole_demo_data["obstacles_3d"])
            if show_envelope:
                env_poly_latlon = list(pole_demo_data["envelope_poly"])
                env_meta = dict(pole_demo_data["envelope_meta"])
        elif show_envelope and has_gps and link_state in ("LIVE", "STALE"):
            d_lat, d_lon = float(tel["latitude"]), float(tel["longitude"])
            env_poly_latlon = build_safety_envelope_polygon_latlon(
                d_lat,
                d_lon,
                yaw_deg=yaw_deg,
                rx_fwd_m=env_cfg.effective_rx_fwd(spd_mps),
                rx_back_m=env_cfg.rx_base_m,
                ry_m=env_cfg.ry_base_m,
            )
            # Project any live incoming MAVLink OBSTACLE_DISTANCE_3D / OBSTACLE_DISTANCE points to WGS84
            prox_list = snap.get("proximity_obstacles") or []
            if prox_list:
                lf = mod_b.LocalFrame(d_lat, d_lon)
                yr = math.radians(yaw_deg)
                fn, fe = math.cos(yr), math.sin(yr)
                rn, re = -math.sin(yr), math.cos(yr)
                for p_idx, pr in enumerate(prox_list[-32:]):
                    xf, yr_m, zd = float(pr.get("x", 0.0)), float(pr.get("y", 0.0)), float(pr.get("z", 0.0))
                    n_m = xf * fn + yr_m * rn
                    e_m = xf * fe + yr_m * re
                    olat, olon = lf.to_ll(n_m, e_m)
                    rad = 0.12
                    obs_3d_vis.append(
                        {
                            "id": f"prox_{pr.get('obstacle_id', p_idx)}",
                            "kind": str(pr.get("kind", "point")),
                            "lat": olat,
                            "lon": olon,
                            "radius_m": rad,
                            "z_min": max(0.0, eff_agl - zd - 0.5),
                            "z_max": max(0.5, eff_agl - zd + 0.5),
                            "top_unknown": False,
                            "ring_latlon": build_circle_ring_latlon(olat, olon, rad + env_cfg.ry_base_m),
                        }
                    )

        # ---- LIVE TACTICAL 3D HUD ----
        if view_mode == "Tactical 3D HUD":
            hud_key = "mission_control_live_hud"
            hud_snap = snap
            if indoor_anchor_active:
                anchored_tel = dict(tel)
                anchored_tel["latitude"] = float(fallback_center[0])
                anchored_tel["longitude"] = float(fallback_center[1])
                anchored_tel["yaw"] = yaw_deg
                anchored_tel["roll"] = roll_deg
                anchored_tel["pitch"] = pitch_deg
                anchored_tel["gimbal_pitch"] = gpitch_deg
                if batt_pct is not None:
                    anchored_tel["battery_pct"] = batt_pct
                anchored_tel["flight_mode"] = flight_mode
                hud_snap = {
                    **snap,
                    "has_gps_fix": True,
                    "telemetry": anchored_tel,
                }
            elif pole_demo_data is not None and not (has_gps and link_state in ("LIVE", "STALE")):
                hud_snap = {
                    **snap,
                    "active": True,
                    "connected": True,
                    "link_state": "LIVE",
                    "has_gps_fix": True,
                    "track_lonlat": pole_demo_data["track_lonlat"],
                    "track_alt_m": [10.0] * len(pole_demo_data["track_lonlat"]),
                    "distance_flown_m": 60.0,
                    "effective_agl_m": 10.0,
                    "telemetry": {
                        "latitude": pole_demo_data["drone"]["lat"],
                        "longitude": pole_demo_data["drone"]["lon"],
                        "altitude_m": 10.0,
                        "yaw": pole_demo_data["drone"]["yaw"],
                        "gimbal_pitch": -90.0,
                        "ground_speed_mps": 2.5,
                        "flight_mode": "3D_POLE_DEMO",
                        "autopilot_type": "SIM_3D",
                    },
                }
            hud_payload = build_hud_payload(
                mode=MODE_LIVE_TELEMETRY,
                tel_df=pd.DataFrame(),
                current_tel=pd.Series(dtype="float64"),
                row_pos=0,
                view_frame=0,
                min_frame=0,
                max_frame=0,
                t_now=elapsed_s,
                t_end=elapsed_s,
                progress_pct=100.0 if (link_state == "LIVE" and has_gps) else 0.0,
                playing=False,
                drone_connected=(link_state == "LIVE") or (pole_demo_data is not None),
                route_dist={"completed_m": flown_m, "remaining_m": 0.0, "total_m": flown_m},
                targets=synced_targets,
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
                follow_drone=follow_drone,
                source_badge="INDOOR BENCH (0-GPS)" if indoor_anchor_active else "LIVE TELEMETRY",
                live_snapshot=hud_snap,
                live_only=True,
                fallback_center=fallback_center,
                safety_envelope_latlon=env_poly_latlon,
                obstacles_3d=obs_3d_vis,
            )

            def _cb_live_target() -> None:
                handle_hud_target_select(_extract_trigger(st.session_state.get(hud_key), "target_select"))

            def _cb_live_theme() -> None:
                handle_hud_theme_change(_extract_trigger(st.session_state.get(hud_key), "hud_theme_change"))

            hud_height = (
                560
                if (show_camera and split_layout == "Camera 75%")
                else (660 if (show_camera and split_layout == "HUD 70%") else (640 if show_camera else 740))
            )
            hud_res = THUD.render_tactical_hud(
                payload=hud_payload,
                height=hud_height,
                key=hud_key,
                on_target_select_change=_cb_live_target,
                on_hud_theme_change_change=_cb_live_theme,
            )
            if hud_res is not None:
                handle_hud_target_select(_extract_trigger(hud_res, "target_select"))

            hb_txt = f"{hb_age:.1f}s ago" if hb_age is not None else "n/a"
            rf_txt = f" · Rangefinder: {float(rf_agl):.2f} m" if rf_agl is not None else ""
            of_txt = f" · OptFlow Q: {of_qual}" if of_qual is not None else ""
            bench_txt = (
                f" · Bench 0-GPS (R {roll_deg:+.1f}° / P {pitch_deg:+.1f}° / Y {yaw_deg:.0f}° · {int(sats or 0)} sats)"
                if indoor_anchor_active
                else ""
            )
            st.caption(
                f"Live stream: `{snap.get('endpoint') or 'disconnected'}` · Stack: `{stack_lbl}` · "
                f"Link: `{link_state}` (heartbeat {hb_txt}) · Cam: `{cam_mode}`{rf_txt}{of_txt}{bench_txt} · "
                f"Trail: `{len(track_latlon)} pts` ({flown_m:,.1f} m)"
            )

            if show_camera:
                if show_synced:
                    _render_target_inspector(cat_df, on_open_finding, show_empty_hint=True)
                _render_hardware_controls(
                    link_state == "LIVE",
                    live_commands_armed=bool(snap.get("live_commands_armed", False)),
                    link_state=link_state,
                    live_snap=snap,
                    weather=weather_snap,
                    planned_wps=all_planned_wps,
                    cat_df=cat_df,
                    fallback_center=fallback_center,
                    indoor_bench=indoor_bench,
                    has_gps=has_gps,
                    key_prefix="live_hud",
                )
                render_alerts_panel(live_alerts, max_items=5, key_prefix="mc_live_alerts")
            else:
                det_col, alert_col = st.columns([1.25, 1.0], gap="medium")
                with det_col:
                    if show_synced:
                        _render_target_inspector(cat_df, on_open_finding, show_empty_hint=True)
                    _render_hardware_controls(
                        link_state == "LIVE",
                        live_commands_armed=bool(snap.get("live_commands_armed", False)),
                        link_state=link_state,
                        live_snap=snap,
                        weather=weather_snap,
                        planned_wps=all_planned_wps,
                        cat_df=cat_df,
                        fallback_center=fallback_center,
                        indoor_bench=indoor_bench,
                        has_gps=has_gps,
                        key_prefix="live_hud",
                    )
                with alert_col:
                    render_alerts_panel(live_alerts, max_items=5, key_prefix="mc_live_alerts")
            return

        # ---- LIVE CLASSIC 2D OPERATIONS ----
        if batt_pct is not None and batt_v is not None:
            batt_str, batt_delta = f"{float(batt_pct):.0f}%", f"{float(batt_v):.1f} V"
        elif batt_pct is not None:
            batt_str, batt_delta = f"{float(batt_pct):.0f}%", "Live SoC"
        else:
            batt_str, batt_delta = "Not reported", "No SoC frame"

        if has_gps:
            fix_lbl = "RTK Fixed" if fix == 6 else ("RTK Float" if fix == 5 else "3D GPS Fix")
            gps_val = fix_lbl
            gps_delta = f"{sats} sats" if sats is not None else "Locked"
        elif indoor_anchor_active:
            gps_val = "0-GPS (Bench)"
            gps_delta = f"{int(sats or 0)} sats"
        else:
            gps_val = "No 3D Fix"
            gps_delta = f"{sats or 0} sats"

        alt_src = "Rangefinder AGL" if rf_agl is not None else "Baro relative AGL"
        link_delta = f"{stack_lbl} · {hb_age:.1f}s ago" if hb_age is not None else (snap.get("endpoint") or "Disconnected")

        render_kpi_strip(
            [
                {
                    "label": "Link status",
                    "value": link_state.replace("_", " "),
                    "delta": link_delta,
                    "delta_color": "normal" if link_state == "LIVE" else ("inverse" if link_state == "LINK_LOST" else "off"),
                    "help": "Real-time MAVLink / HTTP heartbeat freshness (LIVE ≤ 3 s, STALE ≤ 10 s, LINK LOST > 10 s).",
                },
                {
                    "label": "Battery",
                    "value": batt_str,
                    "delta": batt_delta,
                    "delta_color": "off",
                    "help": "Live autopilot SYS_STATUS battery percentage and pack voltage.",
                },
                {
                    "label": "Altitude AGL",
                    "value": f"{eff_agl:.1f} m",
                    "delta": alt_src,
                    "delta_color": "off",
                    "help": "Prefers downward DISTANCE_SENSOR rangefinder AGL (0.3–40 m) over barometer.",
                },
                {
                    "label": "Ground speed",
                    "value": f"{spd_mps:.1f} m/s",
                    "delta": f"Climb {vspd_mps:+.1f} m/s",
                    "delta_color": "off",
                    "help": "Live horizontal ground speed and vertical climb/descent rate.",
                },
                {
                    "label": "GPS lock",
                    "value": gps_val,
                    "delta": gps_delta,
                    "delta_color": "normal" if has_gps else "off",
                    "help": "GNSS 3D/RTK fix status and visible satellite count (always truthful in 0-GPS bench mode).",
                },
                {
                    "label": "Flown distance",
                    "value": f"{flown_m:,.1f} m",
                    "delta": fmt_duration(elapsed_s),
                    "delta_color": "off",
                    "help": "Cumulative distance flown along the live breadcrumb trail during this session.",
                },
            ],
            columns=2 if (show_camera and split_layout == "Camera 75%") else (3 if show_camera else 6),
        )

        st.space("small")

        if has_gps and link_state in ("LIVE", "STALE"):
            live_drone: Optional[dict[str, Any]] = {
                "lat": float(tel["latitude"]),
                "lon": float(tel["longitude"]),
                "alt": eff_agl,
                "yaw": yaw_deg,
                "stale": link_state != "LIVE",
            }
            c_lat, c_lon = live_drone["lat"], live_drone["lon"]
            active_track_2d = track_latlon
            active_home_2d = home_latlon
        elif indoor_anchor_active:
            live_drone = {
                "lat": float(fallback_center[0]),
                "lon": float(fallback_center[1]),
                "alt": eff_agl,
                "yaw": yaw_deg,
                "stale": link_state != "LIVE",
            }
            c_lat, c_lon = fallback_center
            active_track_2d = track_latlon
            active_home_2d = home_latlon
        elif pole_demo_data is not None:
            live_drone = dict(pole_demo_data["drone"])
            c_lat, c_lon = live_drone["lat"], live_drone["lon"]
            active_track_2d = list(pole_demo_data["track_latlon"])
            active_home_2d = list(pole_demo_data["home_latlon"])
        else:
            live_drone = None
            c_lat, c_lon = fallback_center
            active_track_2d = track_latlon
            active_home_2d = home_latlon

        def _render_2d_map_block() -> None:
            map_res = GMAP.render_geographical_map(
                mode="monitor",
                height=520 if show_camera else 580,
                center_lat=c_lat,
                center_lon=c_lon,
                zoom=default_zoom,
                drone=live_drone,
                home_point=active_home_2d,
                safety_envelope_poly=env_poly_latlon,
                safety_envelope_meta=env_meta,
                obstacles_3d=obs_3d_vis,
                completed_path=active_track_2d,
                remaining_path=[],
                aoi_polygon=aoi_poly,
                restricted_zones=rz_list,
                coverage_polygons=[],
                asset_blocks=asset_blocks,
                waypoints=planned_wps,
                targets=synced_targets,
                selected_target_id=st.session_state.get("mc_selected_catalog_id"),
                follow_drone=follow_drone,
                theme_type=active_theme_type(),
                default_layer=default_layer,
                key="mission_control_live_map",
            )
            if map_res and getattr(map_res, "target_select", None):
                sel_ev = map_res.target_select
                if isinstance(sel_ev, Mapping) and sel_ev.get("catalog_id") is not None:
                    st.session_state["mc_selected_catalog_id"] = sel_ev["catalog_id"]

            st.caption(
                f"Live map · Trail: `{len(track_latlon)} pts` ({flown_m:,.1f} m) · "
                "Drag the map freely to inspect without auto-pan snap-back; click **Drone** to re-center."
            )
            if show_synced:
                _render_target_inspector(cat_df, on_open_finding, show_empty_hint=False)

        def _render_2d_side_block() -> None:
            with st.container(border=True):
                st.markdown("**:material/sensors: Live avionics & sensor fusion**")
                with st.grid(2, gap="small"):
                    st.metric("Flight mode", flight_mode, border=True)
                    st.metric("Heading (yaw)", f"{yaw_deg:.0f}°", border=True)
                    st.metric(
                        "Rangefinder AGL",
                        f"{float(rf_agl):.2f} m" if rf_agl is not None else "N/A",
                        border=True,
                    )
                    st.metric(
                        "Optical flow Q",
                        f"{int(of_qual)}" if of_qual is not None else "N/A",
                        border=True,
                    )
                    st.metric("Camera mode", cam_mode, border=True)
                    st.metric("Gimbal pitch", f"{gpitch_deg:.0f}°", border=True)

                dec = int(st.session_state.get("pref_coord_decimals", 6))
                if has_gps:
                    coord_txt = f"`{float(tel['latitude']):.{dec}f}, {float(tel['longitude']):.{dec}f}`"
                elif indoor_anchor_active:
                    coord_txt = f"`Bench anchor {fallback_center[0]:.{dec}f}, {fallback_center[1]:.{dec}f} (0-GPS)`"
                else:
                    coord_txt = "`Waiting for 3D GPS fix`"
                hb_caption = f"`{hb_age:.1f}s ago`" if hb_age is not None else "`No heartbeat yet`"
                st.caption(
                    f"Coordinates: {coord_txt}  \n"
                    f"Attitude: `Roll {roll_deg:+.1f}° · Pitch {pitch_deg:+.1f}°`  \n"
                    f"Autopilot stack: **{stack_lbl}** · Last heartbeat: {hb_caption}"
                )

            _render_hardware_controls(
                link_state == "LIVE",
                live_commands_armed=bool(snap.get("live_commands_armed", False)),
                link_state=link_state,
                live_snap=snap,
                weather=weather_snap,
                planned_wps=all_planned_wps,
                cat_df=cat_df,
                fallback_center=fallback_center,
                indoor_bench=indoor_bench,
                has_gps=has_gps,
                key_prefix="live_2d",
            )
            render_alerts_panel(live_alerts, max_items=5, key_prefix="mc_live_alerts_2d")

        if show_camera:
            _render_2d_map_block()
            _render_2d_side_block()
        else:
            col_map_2d, col_side_2d = st.columns([2.35, 1.0], gap="medium")
            with col_map_2d:
                _render_2d_map_block()
            with col_side_2d:
                _render_2d_side_block()

    if show_camera:
        if split_layout == "HUD 70%":
            col_map, col_cam = st.columns([2.3, 1.0], gap="medium")
            with col_map:
                _live_map_viewport()
            with col_cam:
                _render_live_vision_panel()
        elif split_layout == "Camera 75%":
            col_cam, col_map = st.columns([2.6, 1.0], gap="medium")
            with col_cam:
                _render_live_vision_panel()
            with col_map:
                _live_map_viewport()
        else:
            col_map, col_cam = st.columns([1.2, 1.0], gap="medium")
            with col_map:
                _live_map_viewport()
            with col_cam:
                _render_live_vision_panel()
    else:
        _live_map_viewport()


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
    if mode == MODE_LIVE_TELEMETRY:
        _render_live_telemetry_workspace(
            cat_df=cat_df,
            polygons=polygons,
            geo_state=geo_state,
            site_name=site_name,
            on_open_finding=on_open_finding,
        )
        return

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
    _live_snap_2d = st.session_state.get("_ctx_live_snapshot") or {}
    _live_tel_2d = (_live_snap_2d.get("telemetry") or {}) if _live_snap_2d.get("connected") else {}
    _kpi_batt_val = (
        f"{float(_live_tel_2d['battery_pct']):.0f}%"
        if _live_tel_2d.get("battery_pct") is not None
        else "Not available"
    )
    _kpi_batt_delta = (
        f"{float(_live_tel_2d['battery_voltage_v']):.1f} V"
        if _live_tel_2d.get("battery_voltage_v") is not None
        else ("Live SoC" if _live_tel_2d.get("battery_pct") is not None else "No SoC channel")
    )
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
                "value": _kpi_batt_val,
                "delta": _kpi_batt_delta,
                "delta_color": "off",
                "help": "Live MAVLink SYS_STATUS battery when connected; recorded CSV telemetry has no SoC channel.",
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
