"""Page 5: Settings — 7 structured operator-friendly configuration sections & System Health."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

import mission_control_view as MC
import mission_db as MDB
import mission_planner_adapter as MPA
import module_a_pipeline as mod_a
import pipeline_adapter as PA
from views.design_system import MODE_LIVE_TELEMETRY, PAGE_CONTROL, active_theme_type
from views.state_manager import get_cached_health, invalidate_health_cache
from views.ui_components import render_system_health_panel


def render_settings_page(
    *,
    default_telemetry_path: Path,
    engine_getter: Callable[[], Any],
    on_real_updated: Callable[[], None],
) -> None:
    tabs = st.tabs(
        [
            ":material/database: Data Sources",
            ":material/flight: Drone Configuration",
            ":material/psychology: AI Configuration",
            ":material/photo_camera: Camera Configuration",
            ":material/map: Map Configuration",
            ":material/tune: System Preferences",
            ":material/monitor_heart: System Health",
        ],
        on_change="rerun",
    )
    tab_src, tab_drone, tab_ai, tab_cam, tab_map, tab_pref, tab_health = tabs

    # ----------------------------------------------------------------------- #
    # 1. Data Sources (incl. Live YOLO26n Image Inference Workbench)
    # ----------------------------------------------------------------------- #
    if tab_src.open:
        with tab_src:
            st.subheader("Active data sources & live image workbench", icon=":material/database:")
            profiles = PA.list_output_profiles()
            active_prof = str(st.session_state.get("active_dataset_profile", "default"))
            active_dir = PA.resolve_output_dir(active_prof)
            with st.container(border=True):
                d1, d2 = st.columns(2)
                d1.markdown("**Active pipeline output directory**")
                d1.caption(f"`{active_dir}`")
                missing = PA.missing_outputs(active_dir)
                if missing:
                    d1.badge(f"Missing {len(missing)} file(s)", color="orange", icon=":material/warning:")
                else:
                    d1.badge("Output files verified", color="green", icon=":material/verified:")

                d2.markdown("**Recorded flight telemetry file**")
                d2.caption(f"`{default_telemetry_path}`")
                if default_telemetry_path.is_file():
                    d2.badge("Telemetry CSV available", color="green", icon=":material/check_circle:")
                else:
                    d2.badge("Telemetry CSV missing", color="red", icon=":material/error:")

                if len(profiles) > 1:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Profile ID": p["id"],
                                    "Dataset Label": p["label"],
                                    "Provenance": p["dataset_kind"],
                                    "Directory": str(p["path"]),
                                }
                                for p in profiles
                            ]
                        ),
                        hide_index=True,
                        alt="Available pipeline and large-scale benchmark dataset profiles",
                    )

            st.space("small")
            try:
                tel_rows = mod_a.load_telemetry(default_telemetry_path)
            except Exception:
                tel_rows = []
            if tel_rows:
                MC._render_live_panel(tel_rows, engine_getter=engine_getter, on_real_updated=on_real_updated)
            else:
                st.warning("Recorded telemetry CSV could not be loaded for live image pose pairing.")

    # ----------------------------------------------------------------------- #
    # 2. Drone Configuration
    # ----------------------------------------------------------------------- #
    if tab_drone.open:
        with tab_drone:
            st.subheader("Drone fleet & flight envelope configuration", icon=":material/flight:")
            drones = MDB.list_drones()
            if drones:
                st.markdown("**Registered aircraft profiles (SQLite)**")
                st.dataframe(
                    pd.DataFrame(drones),
                    hide_index=True,
                    alt="Registered drone and camera calibration profiles stored in SQLite",
                )

            with st.container(border=True):
                st.markdown("**Operational flight limits & gimbal reference**")
                c1, c2, c3 = st.columns(3)
                c1.number_input(
                    "Default survey altitude AGL (m)",
                    min_value=2.0,
                    max_value=300.0,
                    step=1.0,
                    format="%.1f",
                    key="mc_altitude_m",
                    persist_state="session",
                )
                c2.number_input(
                    "Minimum safe altitude AGL (m)",
                    min_value=1.0,
                    max_value=200.0,
                    step=1.0,
                    format="%.1f",
                    key="mc_alt_min_m",
                    persist_state="session",
                )
                c3.number_input(
                    "Maximum regulatory altitude AGL (m)",
                    min_value=5.0,
                    max_value=400.0,
                    step=5.0,
                    format="%.1f",
                    key="mc_alt_max_m",
                    persist_state="session",
                )

                c4, c5, c6 = st.columns(3)
                c4.number_input(
                    "Default survey cruise speed (m/s)",
                    min_value=0.5,
                    max_value=25.0,
                    step=0.5,
                    format="%.1f",
                    key="mc_speed_mps",
                    persist_state="session",
                )
                c5.number_input(
                    "Minimum gimbal pitch angle (°)",
                    min_value=-90.0,
                    max_value=0.0,
                    step=1.0,
                    format="%.1f",
                    key="mc_min_gimbal_pitch",
                    persist_state="session",
                    help="Frames pitched shallower than this angle are gated by Module B.",
                )
                c6.number_input(
                    "AOI safety margin buffer (m)",
                    min_value=0.0,
                    max_value=200.0,
                    step=5.0,
                    format="%.1f",
                    key="mc_aoi_margin_m",
                    persist_state="session",
                )

                st.toggle(
                    "Gimbal yaw reported in absolute compass degrees (north-referenced)",
                    key="mc_gimbal_yaw_abs",
                    persist_state="session",
                    help="Enable if telemetry logs absolute compass gimbal yaw instead of yaw relative to airframe heading.",
                )

            with st.container(border=True):
                st.markdown("**:material/settings_input_antenna: Live drone hardware link & safety gate**")
                st.caption(
                    "Connect any MAVLink 2.0 drone (Pixhawk/ArduPilot/PX4/Parrot/SIYI via USB, UART, SiK radio, or UDP) "
                    "or an HTTP/JSON companion bridge. Live GPS/battery streams at 1 Hz on Mission Control once connected; "
                    "flight commands stay locked until a real heartbeat is verified AND you enable the Safety Override."
                )
                import live_link_service as LLS

                live_snap = LLS.get_live_snapshot()
                detected_ports = LLS.list_detected_endpoints()

                l1, l2, l3 = st.columns([1.1, 1.5, 0.9])
                hal_proto = l1.selectbox(
                    "Link protocol",
                    options=["mavlink_v2", "http_json", "offline"],
                    index=0,
                    key="hal_link_protocol",
                )
                picked_port = l2.selectbox(
                    "Detected port / endpoint",
                    options=["(Custom)"] + detected_ports,
                    index=1 if detected_ports else 0,
                    key="hal_detected_port_pick",
                )
                hal_baud = int(
                    l3.number_input("Baud", min_value=9600, max_value=1500000, value=57600, step=9600, key="hal_link_baud")
                )

                default_ep = (
                    picked_port
                    if picked_port != "(Custom)"
                    else st.session_state.get("hal_link_endpoint", "udp:0.0.0.0:14550")
                )
                hal_endpoint = st.text_input(
                    "Active endpoint (Serial / UDP / URL)",
                    value=default_ep,
                    placeholder="udp:0.0.0.0:14550 or /dev/ttyACM0 or /dev/ttyTHS1 or COM4",
                    key="hal_link_endpoint_custom",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("Connect Live Stream", type="primary", icon=":material/link:", width="stretch", key="hal_connect_btn"):
                    res_conn = LLS.connect_live_link(
                        hal_proto,
                        hal_endpoint,
                        baud=hal_baud,
                        live_commands_armed=bool(st.session_state.get("pref_live_flight_commands_armed", False)),
                    )
                    if res_conn.get("ok"):
                        st.session_state["_pending_data_source_mode"] = MODE_LIVE_TELEMETRY
                        st.session_state["playing"] = False
                        st.success(res_conn.get("detail", ""))
                    else:
                        st.error(res_conn.get("detail", ""))
                    st.rerun()

                if b2.button(
                    "Disconnect",
                    icon=":material/link_off:",
                    disabled=not live_snap.get("active"),
                    width="stretch",
                    key="hal_disconnect_btn",
                ):
                    LLS.disconnect_live_link()
                    st.info("Live hardware link disconnected.")
                    st.rerun()

                if b3.button("Probe / Test link", icon=":material/sensors:", width="stretch", key="hal_probe_btn"):
                    import drone_hal as DH

                    probe_res = DH.probe_endpoint(hal_proto, hal_endpoint, baud=hal_baud, timeout_s=2.0)
                    st.session_state["hal_last_probe"] = probe_res
                    if probe_res.get("connected"):
                        st.success(probe_res["detail"])
                    else:
                        st.info(probe_res["detail"])

                t1, t2 = st.columns(2)
                armed_toggle = t1.toggle(
                    "Enable live flight commands (Safety Override — Upload / Pause / RTH)",
                    value=bool(live_snap.get("live_commands_armed", False)),
                    key="pref_live_flight_commands_armed",
                    help="Double safety gate: commands still require an active live MAVLink heartbeat.",
                )
                LLS.set_live_commands_armed(bool(armed_toggle))
                t2.toggle(
                    "Auto-refresh dashboard at 1 Hz while connected",
                    value=True,
                    key="hal_live_auto_refresh",
                )

                if live_snap.get("active"):
                    tel = live_snap.get("telemetry") or {}
                    status_lbl = "CONNECTED (LIVE)" if live_snap.get("connected") else "LISTENING (AWAITING HEARTBEAT)"
                    gps_txt = (
                        f"{tel['latitude']:.6f}, {tel['longitude']:.6f} ({tel.get('altitude_m', 0):.1f}m AGL)"
                        if live_snap.get("has_gps_fix")
                        else "Waiting for 3D GPS fix"
                    )
                    rf_txt = (
                        f" · Rangefinder: `{tel['rangefinder_agl_m']:.2f}m`"
                        if tel.get("rangefinder_agl_m") is not None
                        else ""
                    )
                    of_txt = (
                        f" · OptFlow Q: `{tel['optical_flow_quality']}`"
                        if tel.get("optical_flow_quality") is not None
                        else ""
                    )
                    st.info(
                        f"**{status_lbl}** on `{live_snap.get('endpoint')}` · "
                        f"Stack: `{tel.get('autopilot_type', 'UNKNOWN')}` · Mode: `{tel.get('flight_mode', 'N/A')}` · "
                        f"GPS: `{gps_txt}`{rf_txt}{of_txt} · "
                        f"Cam: `{tel.get('camera_mode', 'NADIR')}` · "
                        f"Battery: `{tel.get('battery_pct') if tel.get('battery_pct') is not None else 'N/A'}%` · "
                        f"Sats: `{tel.get('satellites_visible') if tel.get('satellites_visible') is not None else 'N/A'}`"
                    )
                    if st.button("Open Live Telemetry Map", icon=":material/map:", key="hal_open_live_map_btn"):
                        st.session_state["_pending_data_source_mode"] = MODE_LIVE_TELEMETRY
                        st.session_state["_pending_nav_page"] = PAGE_CONTROL
                        st.rerun()
                else:
                    last_probe = st.session_state.get("hal_last_probe")
                    if isinstance(last_probe, dict) and last_probe.get("telemetry"):
                        tel = last_probe["telemetry"]
                        st.caption(
                            f"Last probe: **{'Connected' if last_probe.get('connected') else 'Offline'}** · "
                            f"Mode: `{tel.get('flight_mode', 'N/A')}` · "
                            f"Battery: `{tel.get('battery_pct') if tel.get('battery_pct') is not None else 'N/A'}%` · "
                            f"Sats: `{tel.get('satellites_visible') if tel.get('satellites_visible') is not None else 'N/A'}`"
                        )

            with st.expander("Register or edit custom drone hardware profile", icon=":material/add_circle:", expanded=False):
                with st.form("custom_drone_profile_form", clear_on_submit=False):
                    f1, f2, f3 = st.columns(3)
                    cd_id = f1.text_input("Drone ID (unique)", value="CUSTOM_UAV_01")
                    cd_name = f2.text_input("Display Name", value="Custom Inspection Quad")
                    cd_mfg = f3.text_input("Manufacturer", value="Custom / Lab Build")

                    f4, f5, f6 = st.columns(3)
                    cd_model = f4.text_input("Airframe / Camera Model", value="Pixhawk 6C + Jetson Orin Nano")
                    cd_proto = f5.selectbox("Protocol", ["mavlink_v2", "dji_wpml", "dji_exif_csv", "autel_kml", "http_json"])
                    cd_exp = f6.selectbox("Default Export Format", ["qgc_plan", "dji_kmz", "kml", "waypoint_csv"])

                    f7, f8, f9 = st.columns(3)
                    cd_fl = f7.number_input("Focal length (mm)", min_value=1.0, max_value=200.0, value=6.0, step=0.1)
                    cd_sw = f8.number_input("Sensor width (mm)", min_value=1.0, max_value=60.0, value=7.6, step=0.1)
                    cd_sh = f9.number_input("Sensor height (mm)", min_value=1.0, max_value=60.0, value=5.7, step=0.1)

                    f10, f11, f12 = st.columns(3)
                    cd_w = int(f10.number_input("Image width (px)", min_value=320, max_value=16000, value=3840, step=16))
                    cd_h = int(f11.number_input("Image height (px)", min_value=240, max_value=12000, value=2160, step=16))
                    cd_vid = f12.selectbox("Video source", ["csi_gstreamer", "rtsp", "usb_uvc", "sd_card"])

                    f13, f14, f15 = st.columns(3)
                    cd_spd = f13.number_input("Max cruise speed (m/s)", min_value=1.0, max_value=30.0, value=12.0, step=0.5)
                    cd_alt = f14.number_input("Max altitude AGL (m)", min_value=10.0, max_value=500.0, value=120.0, step=5.0)
                    cd_min = int(f15.number_input("Flight endurance (min)", min_value=5, max_value=180, value=25, step=1))

                    f16, f17, f18 = st.columns(3)
                    cd_gabs = f16.checkbox("Absolute compass gimbal yaw", value=False)
                    cd_rtk = f17.checkbox("RTK GNSS equipped", value=False)
                    cd_ir = f18.checkbox("Thermal payload (metadata only)", value=False)

                    cd_ep = st.text_input("Default telemetry endpoint", value="/dev/ttyTHS1")
                    cd_notes = st.text_input("Notes", value="Registered via Settings")

                    if st.form_submit_button("Save drone profile to SQLite", type="primary", width="stretch"):
                        try:
                            saved = MDB.upsert_drone_profile(
                                cd_id,
                                name=cd_name,
                                model=cd_model,
                                manufacturer=cd_mfg,
                                protocol=cd_proto,
                                export_format=cd_exp,
                                video_source=cd_vid,
                                focal_length_mm=cd_fl,
                                sensor_width_mm=cd_sw,
                                sensor_height_mm=cd_sh,
                                image_w=cd_w,
                                image_h=cd_h,
                                gimbal_yaw_is_absolute=cd_gabs,
                                max_speed_mps=cd_spd,
                                max_alt_m=cd_alt,
                                max_flight_time_min=cd_min,
                                has_rtk=cd_rtk,
                                has_thermal=cd_ir,
                                default_endpoint=cd_ep,
                                notes=cd_notes,
                            )
                            st.success(f"Saved drone profile `{saved['drone_id']}` ({saved['name']}).")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not save drone profile: {exc}")

    # ----------------------------------------------------------------------- #
    # 3. AI Configuration (YOLO26n & Module B Tracking Thresholds)
    # ----------------------------------------------------------------------- #
    if tab_ai.open:
        with tab_ai:
            st.subheader("AI detection & tracking thresholds (Module A & Module B)", icon=":material/psychology:")
            with st.container(border=True):
                st.markdown("**Module A — YOLO26n visual detection thresholds**")
                a1, a2 = st.columns(2)
                a1.slider(
                    "Solar panel detection confidence threshold",
                    0.05,
                    0.95,
                    step=0.05,
                    key="mc_model1_conf",
                    persist_state="session",
                    help="Minimum confidence score required for Stage-1 YOLO26n panel localization.",
                )
                a2.slider(
                    "Surface condition classification threshold",
                    0.05,
                    0.95,
                    step=0.05,
                    key="mc_cond_conf",
                    persist_state="session",
                    help="Minimum confidence required for Stage-2 YOLO26n condition classification (normal, soiled, damaged).",
                )

            with st.container(border=True):
                st.markdown("**Module B — Geolocation verification & multi-frame tracking**")
                b1, b2 = st.columns(2)
                b1.slider(
                    "Minimum packet detection confidence gate",
                    0.05,
                    0.95,
                    step=0.05,
                    key="mc_min_det_conf",
                    persist_state="session",
                    help="Detections below this confidence are filtered before spatial deduplication.",
                )
                b2.slider(
                    "Minimum scene verification confidence",
                    0.05,
                    0.95,
                    step=0.05,
                    key="mc_min_scene_conf",
                    persist_state="session",
                    help="Minimum aggregate confidence to mark a geolocated panel as verified.",
                )

                b3, b4 = st.columns(2)
                b3.selectbox(
                    "Multi-frame tracker mode",
                    options=["auto", "stationary", "moving"],
                    key="mc_tracker_mode",
                    persist_state="session",
                    help="Selects how Module B associates panel observations across consecutive frames.",
                )
                b4.toggle(
                    "Pre-gate detections before tracking",
                    key="mc_pre_gate",
                    persist_state="session",
                    help="Discard low-confidence packets prior to track association.",
                )

                o1, o2 = st.columns(2)
                o1.toggle(
                    "Override minimum multi-frame confirmation hits",
                    key="mc_override_min_hits",
                    persist_state="session",
                )
                o2.number_input(
                    "Minimum track confirmation frames",
                    min_value=1,
                    max_value=20,
                    step=1,
                    disabled=not bool(st.session_state.get("mc_override_min_hits", False)),
                    key="mc_min_hits",
                    persist_state="session",
                )

            st.caption(
                "Changes apply immediately to subsequent pipeline executions and mission evaluations without triggering automatic AI reruns."
            )

    # ----------------------------------------------------------------------- #
    # 4. Camera Configuration (Sensor, Optics, Solar Array & Georef Probe)
    # ----------------------------------------------------------------------- #
    if tab_cam.open:
        with tab_cam:
            st.subheader("Camera optics, shutter & solar array geometry", icon=":material/photo_camera:")
            with st.container(border=True):
                st.markdown("**Camera sensor & lens calibration**")
                cm1, cm2, cm3 = st.columns(3)
                cm1.number_input(
                    "Lens focal length (mm)",
                    min_value=1.0,
                    max_value=200.0,
                    step=0.5,
                    format="%.2f",
                    key="mc_focal_mm",
                    persist_state="session",
                )
                cm2.number_input(
                    "Sensor physical width (mm)",
                    min_value=1.0,
                    max_value=50.0,
                    step=0.1,
                    format="%.2f",
                    key="mc_sensor_w_mm",
                    persist_state="session",
                )
                cm3.number_input(
                    "Sensor physical height (mm)",
                    min_value=1.0,
                    max_value=50.0,
                    step=0.1,
                    format="%.2f",
                    disabled=bool(st.session_state.get("mc_lock_square_px", True)),
                    key="mc_sensor_h_mm",
                    persist_state="session",
                )

                r1, r2, r3 = st.columns(3)
                r1.number_input("Image width (px)", min_value=64, max_value=12000, step=64, key="mc_image_w", persist_state="session")
                r2.number_input("Image height (px)", min_value=64, max_value=12000, step=64, key="mc_image_h", persist_state="session")
                r3.number_input("Capture frame rate (FPS)", min_value=0.5, max_value=120.0, step=0.5, key="mc_fps", persist_state="session")

                r4, r5, r6 = st.columns(3)
                r4.number_input(
                    "Shutter exposure time (ms)",
                    min_value=0.05,
                    max_value=50.0,
                    step=0.1,
                    format="%.2f",
                    key="mc_exposure_ms",
                    persist_state="session",
                )
                r5.number_input(
                    "Max motion blur allowance (px)",
                    min_value=0.1,
                    max_value=5.0,
                    step=0.1,
                    format="%.2f",
                    key="mc_max_blur_px",
                    persist_state="session",
                )
                r6.number_input(
                    "Minimum visible panel size (px)",
                    min_value=5,
                    max_value=500,
                    step=5,
                    key="mc_min_panel_px",
                    persist_state="session",
                )

                t1, t2 = st.columns(2)
                t1.toggle("Lock square camera pixels", key="mc_lock_square_px", persist_state="session")
                t2.toggle("Image X-axis aligned across flight track", key="mc_img_x_across", persist_state="session")

            with st.container(border=True):
                st.markdown("**Solar module reference dimensions**")
                s1, s2, s3 = st.columns(3)
                s1.number_input("Panel width (m)", min_value=0.2, max_value=5.0, step=0.05, key="mc_panel_w_m", persist_state="session")
                s2.number_input("Panel length (m)", min_value=0.2, max_value=5.0, step=0.05, key="mc_panel_l_m", persist_state="session")
                s3.number_input("Mounting height AGL (m)", min_value=0.0, max_value=10.0, step=0.1, key="mc_mount_h_m", persist_state="session")

                s4, s5, s6 = st.columns(3)
                s4.number_input("Row pitch X (m)", min_value=0.2, max_value=10.0, step=0.05, key="mc_pitch_x_m", persist_state="session")
                s5.number_input("Row pitch Y (m)", min_value=0.2, max_value=10.0, step=0.05, key="mc_pitch_y_m", persist_state="session")
                s6.number_input(
                    "Panel tilt angle (°)",
                    min_value=0.0,
                    max_value=60.0,
                    step=1.0,
                    disabled=not bool(st.session_state.get("mc_use_tilt", False)),
                    key="mc_tilt_deg",
                    persist_state="session",
                )
                st.toggle("Account for tilted panel plane in projection", key="mc_use_tilt", persist_state="session")

            exp_probe = st.expander(
                "Full mission JSON editor & single-pixel georeference probe",
                expanded=False,
                icon=":material/engineering:",
                on_change="rerun",
            )
            if exp_probe.open:
                with exp_probe:
                    MC.render_mission_control_section(
                        default_telemetry_path=default_telemetry_path,
                        engine_getter=engine_getter,
                        on_real_updated=on_real_updated,
                        focus_live_first=False,
                        include_live_panel=False,
                    )

    # ----------------------------------------------------------------------- #
    # 5. Map Configuration
    # ----------------------------------------------------------------------- #
    if tab_map.open:
        with tab_map:
            st.subheader("Geospatial map layers & saved solar farm sites", icon=":material/map:")
            with st.container(border=True):
                m1, m2 = st.columns(2)
                layer_labels = {
                    "satellite": "Satellite imagery (Esri World Imagery)",
                    "osm": "Standard street map (OpenStreetMap)",
                    "terrain": "Topographic terrain (OpenTopoMap)",
                }
                m1.selectbox(
                    "Default map basemap layer",
                    options=["satellite", "osm", "terrain"],
                    format_func=lambda k: layer_labels.get(k, k),
                    key="map_default_layer",
                )
                m2.slider(
                    "Default map zoom level",
                    min_value=15,
                    max_value=21,
                    step=1,
                    key="map_default_zoom",
                )
                o1, o2 = st.columns(2)
                o1.toggle("Display inspection boundary overlay (AOI)", key="map_show_aoi")
                o2.toggle("Display restricted no-fly zone overlays", key="map_show_restricted")

            with st.container(border=True):
                st.markdown("**:material/view_in_ar: Tactical 3D UAV HUD preferences**")
                st.caption(
                    "Controls defaults for the Mission Control 3D Tactical HUD (MapLibre GL + AWS Terrarium 3D terrain + Three.js). "
                    "The HUD Dark/Light preference styles only the HUD viewport and does not alter the app-wide theme."
                )

                def _sync_mc_view_mode() -> None:
                    st.session_state["mc_view_mode"] = st.session_state["hud_view_mode"]

                h1, h2 = st.columns(2)
                h1.selectbox(
                    "Default Mission Control view",
                    options=["Tactical 3D HUD", "Classic 2D Operations"],
                    key="hud_view_mode",
                    on_change=_sync_mc_view_mode,
                    help="Choose whether Mission Control opens in the full-bleed Tactical 3D HUD or the classic 2D Leaflet layout.",
                )
                hud_theme_labels = {
                    "dark": "Tactical Dark (Glassmorphic HUD)",
                    "light": "Daylight Light (Outdoor Field HUD)",
                }
                h2.selectbox(
                    "Default HUD color theme (HUD only)",
                    options=["dark", "light"],
                    format_func=lambda k: hud_theme_labels.get(k, k),
                    key="hud_theme",
                    help="Initial color theme for the Tactical 3D HUD. Can also be toggled live inside the HUD top-left bar.",
                )
                h3, h4 = st.columns(2, vertical_alignment="center")
                h3.toggle(
                    "Start HUD in 3D terrain perspective",
                    key="hud_3d_enabled",
                    help="Enables 62° pitch and AWS Terrarium 3D terrain mesh by default; toggleable to top-down 2D inside the HUD.",
                )
                h4.slider(
                    "3D terrain elevation exaggeration",
                    min_value=1.0,
                    max_value=2.0,
                    step=0.1,
                    key="hud_terrain_exaggeration",
                    help="Vertical exaggeration factor applied to AWS Terrarium elevation tiles in 3D mode (1.0 = true elevation).",
                )

            sites = MPA.load_saved_sites(default_telemetry_path)
            st.markdown(f"**Saved solar farm locations ({len(sites)})**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Site Name": s.get("name"),
                            "Latitude": s.get("lat"),
                            "Longitude": s.get("lon"),
                            "Zoom": s.get("zoom", 18),
                            "Notes": s.get("note", ""),
                        }
                        for s in sites
                    ]
                ),
                hide_index=True,
                alt="Saved solar farm locations available in the interactive mission planner",
            )

    # ----------------------------------------------------------------------- #
    # 6. System Preferences
    # ----------------------------------------------------------------------- #
    if tab_pref.open:
        with tab_pref:
            st.subheader("Operator interface & display preferences", icon=":material/tune:")
            cur_theme = active_theme_type()
            with st.container(border=True):
                st.markdown(f"**Display theme**  :{'blue' if cur_theme == 'dark' else 'orange'}-badge[{'Dark Mode' if cur_theme == 'dark' else 'Daylight Engineering'}]")
                st.caption(
                    "Daylight Engineering (`#F5F7FA` canvas, `#FFFFFF` surface, `#172B45` high-contrast text, solar amber actions) "
                    "is configured as the default theme for outdoor field readability. "
                    "To switch to **Dark Mode**, open the top-right menu (`⋮`) → **Settings** → **Choose app theme** → **Dark**."
                )

            with st.container(border=True):
                p1, p2 = st.columns(2)
                p1.slider(
                    "Default replay playback interval (seconds / frame)",
                    0.2,
                    2.0,
                    step=0.1,
                    key="playback_delay",
                )
                p2.selectbox(
                    "Coordinate display decimal precision",
                    options=[5, 6, 7],
                    key="pref_coord_decimals",
                    help="Number of decimal places displayed for WGS84 coordinates across telemetry and findings cards.",
                )
                st.toggle(
                    "Require confirmation dialogs for mission start, pause, and Return to Home actions",
                    key="pref_confirm_actions",
                )

    # ----------------------------------------------------------------------- #
    # 7. System Health (shared reusable diagnostics component)
    # ----------------------------------------------------------------------- #
    if tab_health.open:
        with tab_health:
            health = st.session_state.get("_ctx_health") or get_cached_health(
                int(st.session_state.get("health_refresh_nonce", 0))
            )
            render_system_health_panel(
                health=health,
                on_refresh=invalidate_health_cache,
                key_prefix="settings_health",
            )
