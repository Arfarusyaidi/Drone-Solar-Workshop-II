import json
import pandas as pd
import pydeck as pdk
import streamlit as st

NORMAL_CLASSES = {"panel", "solar_panel", "normal", "clean"}


def _is_anomaly(class_name) -> bool:
    """Anything that is not a plain healthy panel (hotspot in legacy CSV; dirty / damaged in real Module A output)."""
    return str(class_name).strip().lower() not in NORMAL_CLASSES


def render_module_b_section(
    cat_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    tel_df: pd.DataFrame,
    frame_idx: int,
    map_filter: str = "All Catalog Targets",
    polygons: pd.DataFrame | None = None,
    geo_state: dict | None = None,
    events: list | None = None,
    summary: dict | None = None,
    constraints: dict | None = None,
    geojson_raw: dict | None = None,
):
    """Module B view. ``polygons`` / ``geo_state`` / ``events`` / ``summary`` / ``constraints`` are supplied for real Module B output."""
    st.subheader("Module B: video tracking, geolocation & spatial array analysis")
    real = polygons is not None

    current_tel = tel_df[tel_df["Frame_Index"] == frame_idx].iloc[0]
    flight_path_df = tel_df[tel_df["Frame_Index"] <= frame_idx][
        ["Telemetry_Lon", "Telemetry_Lat"]
    ].rename(columns={"Telemetry_Lon": "lon", "Telemetry_Lat": "lat"})

    cat_plot = cat_df.copy()
    cat_plot["lat"] = pd.to_numeric(cat_plot["Estimated_Latitude"], errors="coerce")
    cat_plot["lon"] = pd.to_numeric(cat_plot["Estimated_Longitude"], errors="coerce")
    cat_plot["is_hotspot"] = cat_plot["Class_Name"].map(_is_anomaly)
    if real:                                    # progressive discovery: only what Module B has seen so far
        cat_plot = cat_plot[pd.to_numeric(cat_plot["First_Frame"], errors="coerce") <= frame_idx]

    if map_filter == "Hotspots / Anomalies Only":
        cat_plot = cat_plot[cat_plot["is_hotspot"]]
    elif map_filter == "Panels Only":
        cat_plot = cat_plot[~cat_plot["is_hotspot"]]

    cat_plot["color"] = cat_plot["is_hotspot"].apply(
        lambda h: [220, 38, 38, 220] if h else [37, 99, 235, 190]
    )
    cat_plot["label"] = cat_plot.get("Matched_Truth_Target", "")
    if "Severity" not in cat_plot.columns:
        cat_plot["Severity"] = ""

    drone_pos_df = pd.DataFrame([
        {
            "lat": float(current_tel["Telemetry_Lat"]),
            "lon": float(current_tel["Telemetry_Lon"]),
            "label": f"Drone @ Frame {frame_idx}",
            "Class_Name": "drone",
            "Severity": "",
            "Matched_Truth_Target": "",
        }
    ])

    layers = []
    if real:
        poly = polygons[pd.to_numeric(polygons["First_Frame"], errors="coerce") <= frame_idx].copy()
        poly["_anom"] = poly["Class_Name"].map(_is_anomaly)
        if map_filter == "Hotspots / Anomalies Only":
            poly = poly[poly["_anom"]]
        elif map_filter == "Panels Only":
            poly = poly[~poly["_anom"]]
        if not poly.empty:
            layers.append(pdk.Layer(
                "PolygonLayer", data=poly.drop(columns=["_anom"]), get_polygon="polygon", get_fill_color="color",
                get_line_color=[255, 255, 255, 220], line_width_min_pixels=1, stroked=True, filled=True, pickable=True,
            ))
        aoi = (geo_state or {}).get("aoi", {}).get("polygon_closed_geojson_lonlat")
        if aoi:
            layers.append(pdk.Layer("PathLayer", data=pd.DataFrame([{"path": aoi}]), get_path="path",
                                    get_color=[250, 204, 21, 200], width_min_pixels=2))
    else:
        layers.append(pdk.Layer("ScatterplotLayer", data=cat_plot, get_position="[lon, lat]", get_fill_color="color",
                                get_radius=1.2, pickable=True))
    layers.append(pdk.Layer("ScatterplotLayer", data=drone_pos_df, get_position="[lon, lat]",
                            get_fill_color=[16, 185, 129, 240], get_radius=1.6, pickable=True))

    if len(flight_path_df) >= 2:
        path_coords = flight_path_df[["lon", "lat"]].values.tolist()
        layers.append(pdk.Layer("PathLayer", data=pd.DataFrame([{"path": path_coords}]), get_path="path",
                                get_color=[16, 185, 129, 200], width_scale=1, width_min_pixels=3))

    if real and not cat_df.empty:
        centre_lat = float(cat_plot["lat"].mean()) if len(cat_plot) else float(current_tel["Telemetry_Lat"])
        centre_lon = float(cat_plot["lon"].mean()) if len(cat_plot) else float(current_tel["Telemetry_Lon"])
    else:
        centre_lat, centre_lon = float(current_tel["Telemetry_Lat"]), float(current_tel["Telemetry_Lon"])
    view_state = pdk.ViewState(latitude=centre_lat, longitude=centre_lon, zoom=19, pitch=0)

    col_map, col_info = st.columns([1.6, 1])

    with col_map:
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=view_state,
                tooltip={"text": "{label}\nClass: {Class_Name}\nSeverity: {Severity}\n{Matched_Truth_Target}"},
            ),
            width="stretch",
            alt="Georeferenced solar panel footprints, mission AOI boundary, and drone trajectory",
        )
        if real:
            st.caption("Green = Drone & flight path | Yellow = Mission AOI | Footprints: Blue = normal · Amber = dirty · Red = damaged "
                       "(georeferenced polygons from module_b)")
        else:
            st.caption("Green = Drone & Flight Path | Red = Hotspot | Blue = Solar Panel")

    with col_info:
        st.markdown("**Current frame telemetry**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Metric": ["Frame_Index", "Timestamp_s", "Telemetry_Lat", "Telemetry_Lon", "Telemetry_Alt_AGL_m",
                               "Drone_Yaw_deg", "Drone_Pitch_deg", "Drone_Roll_deg", "Gimbal_Pitch_deg"],
                    "Value": [
                        float(int(current_tel["Frame_Index"])),
                        round(float(current_tel["Timestamp_s"]), 2),
                        round(float(current_tel["Telemetry_Lat"]), 6),
                        round(float(current_tel["Telemetry_Lon"]), 6),
                        round(float(current_tel["Telemetry_Alt_AGL_m"]), 3),
                        round(float(current_tel["Drone_Yaw_deg"]), 2),
                        round(float(current_tel["Drone_Pitch_deg"]), 2),
                        round(float(current_tel["Drone_Roll_deg"]), 2),
                        round(float(current_tel["Gimbal_Pitch_deg"]), 2),
                    ],
                }
            ),
            hide_index=True,
            alt="Drone position and attitude telemetry for the active frame",
        )

    if real:
        _render_real_analysis(cat_df, geo_state or {}, events or [], summary or {}, constraints or {}, frame_idx)

    st.divider()
    st.markdown("**Tracked & projected inventory catalog**")
    tracked_in_frame = cat_df[
        (pd.to_numeric(cat_df["First_Frame"], errors="coerce") <= frame_idx)
        & (pd.to_numeric(cat_df["Last_Frame"], errors="coerce") >= frame_idx)
    ]
    st.caption(f"Active track span in frame {frame_idx}: {len(tracked_in_frame)} cataloged targets")
    st.dataframe(cat_df, hide_index=True, alt="Catalog of georeferenced solar panels and defects tracked by Module B")

    with st.container(horizontal=True):
        csv_export = cat_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download catalog CSV",
            icon=":material/download:",
            data=csv_export,
            file_name="module_b_catalog_report.csv",
            mime="text/csv",
            key="mod_b_download_csv",
        )
        if geojson_raw:
            st.download_button(
                label="Download GeoJSON inventory",
                icon=":material/map:",
                data=json.dumps(geojson_raw, indent=2).encode("utf-8"),
                file_name="module_b_inventory.geojson",
                mime="application/geo+json",
                key="mod_b_download_geojson",
            )
        if constraints:
            st.download_button(
                label="Download mission constraints JSON",
                icon=":material/tune:",
                data=json.dumps(constraints, indent=2).encode("utf-8"),
                file_name="module_b_mission_constraints.json",
                mime="application/json",
                key="mod_b_download_constraints",
            )

    with st.expander("View ground truth targets" if not real else "Ground truth note"):
        st.dataframe(gt_df, hide_index=True, alt="Ground truth reference table or availability note")


def _render_real_analysis(cat_df: pd.DataFrame, geo_state: dict, events: list, summary: dict,
                          constraints: dict, frame_idx: int):
    """Verification, coverage, grid analysis, constraints, rejected-frame counters and event log from module_b."""
    st.divider()
    inv = geo_state.get("inventory_summary", {})
    cov = geo_state.get("coverage", {})
    proc = (geo_state.get("statistics") or {}).get("processing", {})
    by_state = inv.get("by_verification_state", {})
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cataloged objects", inv.get("objects", len(cat_df)))
    k2.metric("Verified / prov. / tent.",
              f"{by_state.get('verified', 0)} / {by_state.get('provisional', 0)} / {by_state.get('tentative', 0)}")
    k3.metric("AOI covered", f"{100 * float(cov.get('covered_fraction', 0.0)):.1f} %")
    k4.metric("Frames used / invalid", f"{proc.get('frames_processed', 0)}/{proc.get('frames_received', 0)} · {proc.get('rejected_invalid_packet', 0)} bad")

    grid = geo_state.get("solar_grid", {})
    cands = geo_state.get("missing_panel_candidates", [])
    a, b = st.columns(2)
    with a:
        st.markdown("**Solar-grid analysis (RANSAC / DBSCAN)**")
        st.markdown(f"Status: `{grid.get('status', 'n/a')}`")
        if grid.get("reason"):
            st.caption(grid["reason"])
        if cands:
            st.markdown("Missing-panel **candidates** (not confirmed):")
            st.dataframe(pd.DataFrame(cands), hide_index=True,
                         alt="Candidate missing solar panel positions inferred from lattice analysis")
        else:
            st.caption("No missing-panel candidates (requires reliable grid geometry and >= 3 covering frames per cell).")
    with b:
        st.markdown("**Frames skipped by Module B gates**")
        gates = geo_state.get("gate_counters", {})
        st.dataframe(
            pd.DataFrame({"gate": list(gates), "count": list(gates.values())}),
            hide_index=True,
            alt="Counts of frames skipped by each Module B validation or AOI gate",
        )
        anomalies = geo_state.get("spatial_anomalies", {})
        st.caption("Spatial anomalies: " + ", ".join(f"{k}={len(v)}" for k, v in anomalies.items()))

    if constraints and constraints.get("survey"):
        sv = constraints["survey"]
        pv = constraints.get("panel_visibility", {})
        with st.expander("Active mission constraints (computed by module_b for Module C)"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Altitude / GSD", f"{sv.get('altitude_agl_m', 0):.1f} m · {sv.get('gsd_cm_px', 0):.2f} cm/px")
            c2.metric("Footprint (across × along)", f"{sv.get('footprint_across_m', 0):.1f} × {sv.get('footprint_along_m', 0):.1f} m")
            c3.metric("Line / trigger spacing", f"{sv.get('line_spacing_m', 0):.2f} m · {sv.get('trigger_spacing_m', 0):.2f} m")
            c4.metric("Panel min side", f"{pv.get('min_side_px', 0):.1f} px")
            est = sv.get("estimate", {})
            st.caption(
                f"Estimated flight lines: {est.get('flight_lines', 'n/a')} · "
                f"Route distance: {est.get('distance_m', 0):.0f} m · "
                f"Duration: {est.get('duration_s', 0):.0f} s · "
                f"Max speed (overlap / blur): {sv.get('max_speed_for_forward_overlap_mps', 0):.2f} / "
                f"{sv.get('max_speed_for_motion_blur_mps', 0):.2f} m/s"
            )

    if summary.get("tracker"):
        with st.expander("Pipeline configuration & honest limits"):
            st.json({k: summary[k] for k in ("module_a_source", "image_size", "image_size_source", "tracker",
                                              "telemetry_pairing", "timestamps", "pre_gate_should_capture_or_detect",
                                              "camera_note", "mission_warnings")
                     if k in summary})
    with st.expander(f"Module B event log ({len(events)} events)"):
        st.dataframe(pd.DataFrame(events[-300:]), hide_index=True, alt="Recent Module B tracking and verification events")
