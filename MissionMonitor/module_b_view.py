import pandas as pd
import pydeck as pdk
import streamlit as st


def render_module_b_section(
    cat_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    tel_df: pd.DataFrame,
    frame_idx: int,
    map_filter: str = "All Catalog Targets",
):
    st.subheader("🧭 Module B: Video Tracking, Geolocation & Dimensional Projection")

    current_tel = tel_df[tel_df["Frame_Index"] == frame_idx].iloc[0]
    flight_path_df = tel_df[tel_df["Frame_Index"] <= frame_idx][
        ["Telemetry_Lon", "Telemetry_Lat"]
    ].rename(columns={"Telemetry_Lon": "lon", "Telemetry_Lat": "lat"})

    cat_plot = cat_df.copy()
    cat_plot["lat"] = pd.to_numeric(cat_plot["Estimated_Latitude"], errors="coerce")
    cat_plot["lon"] = pd.to_numeric(cat_plot["Estimated_Longitude"], errors="coerce")
    cat_plot["is_hotspot"] = cat_plot["Class_Name"].astype(str).str.lower() == "hotspot"

    if map_filter == "Hotspots / Anomalies Only":
        cat_plot = cat_plot[cat_plot["is_hotspot"]]
    elif map_filter == "Panels Only":
        cat_plot = cat_plot[~cat_plot["is_hotspot"]]

    cat_plot["color"] = cat_plot["is_hotspot"].apply(
        lambda h: [220, 38, 38, 220] if h else [37, 99, 235, 190]
    )

    drone_pos_df = pd.DataFrame([
        {
            "lat": float(current_tel["Telemetry_Lat"]),
            "lon": float(current_tel["Telemetry_Lon"]),
            "label": f"Drone @ Frame {frame_idx}",
        }
    ])

    layers = [
        pdk.Layer(
            "ScatterplotLayer",
            data=cat_plot,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius=1.2,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=drone_pos_df,
            get_position="[lon, lat]",
            get_fill_color=[16, 185, 129, 240],
            get_radius=1.6,
            pickable=True,
        ),
    ]

    if len(flight_path_df) >= 2:
        path_coords = flight_path_df[["lon", "lat"]].values.tolist()
        path_data = pd.DataFrame([{"path": path_coords}])
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=path_data,
                get_path="path",
                get_color=[16, 185, 129, 200],
                width_scale=1,
                width_min_pixels=3,
            )
        )

    view_state = pdk.ViewState(
        latitude=float(current_tel["Telemetry_Lat"]),
        longitude=float(current_tel["Telemetry_Lon"]),
        zoom=19,
        pitch=0,
    )

    col_map, col_info = st.columns([1.6, 1])

    with col_map:
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=view_state,
                tooltip={
                    "text": "{Matched_Truth_Target} {label}\nClass: {Class_Name}\nSeverity: {Severity}"
                },
            ),
            use_container_width=True,
        )
        st.caption("🟢 Green = Drone & Flight Path | 🔴 Red = Hotspot | 🔵 Blue = Solar Panel")

    with col_info:
        st.markdown("**Current Frame Telemetry**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Metric": [
                        "Frame_Index",
                        "Timestamp_s",
                        "Telemetry_Lat",
                        "Telemetry_Lon",
                        "Telemetry_Alt_AGL_m",
                        "Drone_Yaw_deg",
                        "Drone_Pitch_deg",
                        "Drone_Roll_deg",
                        "Gimbal_Pitch_deg",
                    ],
                    "Value": [
                        int(current_tel["Frame_Index"]),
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
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown("**Tracked & Projected Inventory Catalog (`4_master_inventory_catalog.csv`)**")
    tracked_in_frame = cat_df[
        (pd.to_numeric(cat_df["First_Frame"], errors="coerce") <= frame_idx)
        & (pd.to_numeric(cat_df["Last_Frame"], errors="coerce") >= frame_idx)
    ]
    st.caption(f"Active track span in Frame {frame_idx}: {len(tracked_in_frame)} cataloged targets")
    st.dataframe(cat_df, use_container_width=True)

    csv_export = cat_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Catalog Report (CSV)",
        data=csv_export,
        file_name="module_b_catalog_report.csv",
        mime="text/csv",
        key="mod_b_download_csv",
    )

    with st.expander("View Ground Truth Targets (`1_ground_truth_targets.csv`)"):
        st.dataframe(gt_df, use_container_width=True)