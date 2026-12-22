"""Page 1: Mission Control — Tactical 3D UAV HUD & Classic 2D operations dashboard."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import live_link_service as LLS
import mission_db as MDB
import tactical_hud_component as THUD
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


def _render_hardware_controls(
    drone_connected: bool,
    *,
    live_commands_armed: Optional[bool] = None,
    link_state: Optional[str] = None,
    key_prefix: str = "ctrl",
) -> None:
    """Lazy-expanded Module C hardware flight controls (double-gated: fresh LIVE heartbeat + safety override)."""
    live_armed = (
        bool(live_commands_armed)
        if live_commands_armed is not None
        else bool(st.session_state.get("_ctx_live_commands_armed", False))
    )
    fresh_live = (link_state == "LIVE") if link_state is not None else bool(drone_connected)
    can_cmd = bool(fresh_live and live_armed)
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
                    "to unlock Pause / RTH.",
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
                help="Requires fresh LIVE heartbeat (≤ 3 s) AND Safety Override armed",
                key=f"{key_prefix}_rth_live_btn",
            ):
                ok, msg = LLS.send_live_rth()
                (st.success if ok else st.error)(msg)
            if fc2.button(
                "Pause / Hold",
                icon=":material/pause_circle:",
                disabled=not can_cmd,
                width="stretch",
                help="Requires fresh LIVE heartbeat (≤ 3 s) AND Safety Override armed",
                key=f"{key_prefix}_pause_live_btn",
            ):
                ok, msg = LLS.send_live_pause()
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


def _render_live_telemetry_workspace(
    *,
    cat_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    geo_state: Optional[Mapping[str, Any]],
    site_name: str,
    on_open_finding: Callable[[Any], None],
) -> None:
    """Dedicated real-time MAVLink / HTTP live map workspace (anti-flicker @st.fragment at 1 Hz)."""
    if "mc_view_mode" not in st.session_state:
        st.session_state["mc_view_mode"] = str(st.session_state.get("hud_view_mode", "Tactical 3D HUD"))
    if "mc_live_follow_drone" not in st.session_state:
        st.session_state["mc_live_follow_drone"] = True

    live_snap_outer = LLS.get_live_snapshot()
    live_active = bool(live_snap_outer.get("active", False))

    # Static toolbar outside the 1 Hz fragment (never flickers on ticks)
    with st.container(horizontal=True, vertical_alignment="center"):
        view_mode = st.segmented_control(
            "Mission Control view",
            ["Tactical 3D HUD", "Classic 2D Operations"],
            required=True,
            key="mc_view_mode",
            label_visibility="collapsed",
        )
        follow_drone = st.toggle("Center on drone", key="mc_live_follow_drone")
        show_planned = st.toggle(
            "Planned route",
            value=bool(st.session_state.get("planned_waypoints")),
            key="mc_live_show_planned",
        )
        show_synced = st.toggle(
            "Synced detections",
            value=bool(st.session_state.get("mc_live_show_detections", False)),
            key="mc_live_show_detections",
            help="Optional: overlay geolocated solar panel detections from outputs/ on top of the live map.",
        )
        show_envelope = st.toggle(
            "3D XYZ envelope",
            value=bool(st.session_state.get("mc_live_show_envelope", True)),
            key="mc_live_show_envelope",
            help="Draw the drone's anisotropic XYZ safety ellipsoid (velocity braking + downwash) and detected 3D obstacles.",
        )
        show_pole_demo = st.toggle(
            "Thin-pole 3D demo",
            value=bool(st.session_state.get("mc_live_show_pole_demo", False)),
            key="mc_live_show_pole_demo",
            help="Preview the 3D tall thin-pole gauntlet (0.08 m poles + small clutter + horizontal sidestep path).",
        )
        auto_refresh = st.toggle(
            "Auto-refresh (1 Hz)",
            value=bool(st.session_state.get("hal_live_auto_refresh", True)),
            key="hal_live_auto_refresh",
        )
        if st.button("Clear track", icon=":material/delete_sweep:", key="mc_live_clear_track_btn"):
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
    planned_wps = list(st.session_state.get("planned_waypoints") or []) if show_planned else []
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
    fallback_center = _resolve_live_fallback_center(aoi_poly, planned_wps)
    asset_blocks = MDB.list_asset_blocks(site_name=site_name or None) if st.session_state.get("map_show_blocks", True) else []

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
        gpitch_deg = float(tel.get("gimbal_pitch", -90.0))
        sats = tel.get("satellites_visible")
        fix = tel.get("gps_fix_type")
        batt_pct = tel.get("battery_pct")
        batt_v = tel.get("battery_voltage_v")
        flown_m = float(snap.get("distance_flown_m", 0.0))
        elapsed_s = float(snap.get("session_elapsed_s", 0.0))
        track_latlon = decimate_coord_path(list(snap.get("track_latlon") or []), max_pts=600)
        home_latlon = snap.get("home_latlon")

        # Truthful link / GPS status banners (QGC & Mission Planner standard)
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
        elif link_state == "STALE":
            st.warning(
                f"Last heartbeat was `{hb_age:.1f}s` ago (> 3 s). Flight commands are locked until fresh telemetry resumes.",
                title="Telemetry link stale",
                icon=":material/warning:",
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
            if pole_demo_data is not None and not (has_gps and link_state in ("LIVE", "STALE")):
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
                source_badge="LIVE TELEMETRY",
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

            hud_res = THUD.render_tactical_hud(
                payload=hud_payload,
                height=740,
                key=hud_key,
                on_target_select_change=_cb_live_target,
                on_hud_theme_change_change=_cb_live_theme,
            )
            if hud_res is not None:
                handle_hud_target_select(_extract_trigger(hud_res, "target_select"))

            hb_txt = f"{hb_age:.1f}s ago" if hb_age is not None else "n/a"
            rf_txt = f" · Rangefinder: {float(rf_agl):.2f} m" if rf_agl is not None else ""
            of_txt = f" · OptFlow Q: {of_qual}" if of_qual is not None else ""
            st.caption(
                f"Live stream: `{snap.get('endpoint') or 'disconnected'}` · Stack: `{stack_lbl}` · "
                f"Link: `{link_state}` (heartbeat {hb_txt}) · Cam: `{cam_mode}`{rf_txt}{of_txt} · "
                f"Trail: `{len(track_latlon)} pts` ({flown_m:,.1f} m)"
            )

            det_col, alert_col = st.columns([1.25, 1.0], gap="medium")
            with det_col:
                if show_synced:
                    _render_target_inspector(cat_df, on_open_finding, show_empty_hint=True)
                _render_hardware_controls(
                    link_state == "LIVE",
                    live_commands_armed=bool(snap.get("live_commands_armed", False)),
                    link_state=link_state,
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
                    "help": "GNSS 3D/RTK fix status and visible satellite count.",
                },
                {
                    "label": "Flown distance",
                    "value": f"{flown_m:,.1f} m",
                    "delta": fmt_duration(elapsed_s),
                    "delta_color": "off",
                    "help": "Cumulative distance flown along the live breadcrumb trail during this session.",
                },
            ],
            columns=6,
        )

        st.space("small")

        col_map, col_side = st.columns([2.35, 1.0], gap="medium")
        with col_map:
            if has_gps and link_state in ("LIVE", "STALE"):
                live_drone = {
                    "lat": float(tel["latitude"]),
                    "lon": float(tel["longitude"]),
                    "alt": eff_agl,
                    "yaw": yaw_deg,
                    "stale": link_state != "LIVE",
                }
                c_lat, c_lon = live_drone["lat"], live_drone["lon"]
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

            map_res = GMAP.render_geographical_map(
                mode="monitor",
                height=580,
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

        with col_side:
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
                coord_txt = (
                    f"`{float(tel['latitude']):.{dec}f}, {float(tel['longitude']):.{dec}f}`"
                    if has_gps
                    else "`Waiting for 3D GPS fix`"
                )
                hb_caption = f"`{hb_age:.1f}s ago`" if hb_age is not None else "`No heartbeat yet`"
                st.caption(
                    f"Coordinates: {coord_txt}  \n"
                    f"Autopilot stack: **{stack_lbl}** · Last heartbeat: {hb_caption}"
                )

            render_alerts_panel(live_alerts, max_items=5, key_prefix="mc_live_alerts_2d")
            _render_hardware_controls(
                link_state == "LIVE",
                live_commands_armed=bool(snap.get("live_commands_armed", False)),
                link_state=link_state,
                key_prefix="live_2d",
            )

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
