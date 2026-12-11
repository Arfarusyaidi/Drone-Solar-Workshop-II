import numpy as np
import pandas as pd
import streamlit as st


def _compute_cumulative_distance_m(tel_df: pd.DataFrame, up_to_frame: int) -> float:
    sub = tel_df[tel_df["Frame_Index"] <= up_to_frame].sort_values("Frame_Index")
    if len(sub) < 2:
        return 0.0
    lat1 = np.radians(sub["Telemetry_Lat"].iloc[:-1].to_numpy(dtype=float))
    lon1 = np.radians(sub["Telemetry_Lon"].iloc[:-1].to_numpy(dtype=float))
    lat2 = np.radians(sub["Telemetry_Lat"].iloc[1:].to_numpy(dtype=float))
    lon2 = np.radians(sub["Telemetry_Lon"].iloc[1:].to_numpy(dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    seg_m = 2.0 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(np.sum(seg_m))


def render_module_c_section(tel_df: pd.DataFrame, frame_idx: int):
    st.subheader("🛸 Module C: Area Scanner, Flight Telemetry & Attitude")

    ordered = tel_df.sort_values("Frame_Index").reset_index(drop=True)
    current = ordered[ordered["Frame_Index"] == frame_idx].iloc[0]

    dist_m = _compute_cumulative_distance_m(ordered, frame_idx)
    elapsed_s = float(current["Timestamp_s"]) - float(ordered["Timestamp_s"].iloc[0])
    avg_speed_mps = (dist_m / elapsed_s) if elapsed_s > 0 else 0.0
    alt_err_m = float(current["Telemetry_Alt_AGL_m"]) - float(current["True_Alt_AGL_m"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scan Distance Traveled", f"{dist_m:.2f} m")
    m2.metric("Avg Ground Speed", f"{avg_speed_mps:.2f} m/s")
    m3.metric("Altitude AGL", f"{float(current['Telemetry_Alt_AGL_m']):.2f} m", delta=f"{alt_err_m:+.3f} m vs True")
    m4.metric("Gimbal Pitch", f"{float(current['Gimbal_Pitch_deg']):.1f}°", delta=f"Yaw {float(current['Drone_Yaw_deg']):.1f}°")

    col_att, col_alt = st.columns([1, 1.4])

    with col_att:
        st.markdown("**Drone Attitude & Gimbal State**")
        att_df = pd.DataFrame(
            {
                "Channel": [
                    "Scan Mode",
                    "Telemetry Lat",
                    "Telemetry Lon",
                    "True Lat / Lon",
                    "Drone Yaw (deg)",
                    "Drone Pitch (deg)",
                    "Drone Roll (deg)",
                    "Gimbal Yaw / Pitch / Roll",
                ],
                "Reading": [
                    "Autonomous Area Scan (Replay)",
                    f"{float(current['Telemetry_Lat']):.6f}",
                    f"{float(current['Telemetry_Lon']):.6f}",
                    f"{float(current['True_Lat']):.6f}, {float(current['True_Lon']):.6f}",
                    f"{float(current['Drone_Yaw_deg']):.3f}°",
                    f"{float(current['Drone_Pitch_deg']):.3f}°",
                    f"{float(current['Drone_Roll_deg']):.3f}°",
                    f"{float(current['Gimbal_Yaw_deg']):.1f}° / {float(current['Gimbal_Pitch_deg']):.1f}° / {float(current['Gimbal_Roll_deg']):.1f}°",
                ],
            }
        )
        st.dataframe(att_df, hide_index=True, use_container_width=True)

    with col_alt:
        st.markdown("**Altitude Profile Up to Current Frame (AGL)**")
        chart_df = ordered[ordered["Frame_Index"] <= frame_idx][
            ["Frame_Index", "Telemetry_Alt_AGL_m", "True_Alt_AGL_m"]
        ].set_index("Frame_Index")
        st.line_chart(chart_df, use_container_width=True)

    with st.expander("View Full Telemetry Log (`2_drone_telemetry_per_frame.csv`)"):
        st.dataframe(ordered, use_container_width=True)